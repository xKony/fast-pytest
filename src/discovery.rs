mod analysis;
mod collect_ignore;
mod conftest;
mod fixture_groups;
mod k_filter;
mod paths;
mod resolver;
#[cfg(test)]
mod tests;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub(crate) use analysis::analyze_python_source;
use conftest::add_ancestor_conftest_gui_imports;
pub(crate) use conftest::{
    analyze_conftest, analyze_conftest_with_imports, find_nearest_conftest, has_ancestor_in,
    ConftestIgnoreRules, ConftestMetadata,
};
pub use k_filter::{extract_simple_k_terms, filter_tests_by_k_terms};
pub(crate) use paths::{
    dir_is_pruned_from_root, matches_python_files, relative_to_root, split_node_id_target,
};
pub use paths::{
    normalize_rel_path, read_python_source, resolve_walk_targets, walk_files, wildcard_match,
};
use resolver::{prewarm_transitive_local_modules, LocalModuleResolver};

use crate::imports::expand_affinity_and_gui_imports;
use crate::pytest_config::{load_pytest_config_with_overrides, PytestConfig, PytestOverrides};

/// Return the cached logical CPU count reported by `std::thread::available_parallelism()`.
pub(crate) fn available_cores() -> usize {
    static CORES: OnceLock<usize> = OnceLock::new();
    *CORES.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    })
}

/// Minimum file count before spawning scoped worker threads for parallel reads and analysis.
pub(crate) const PARALLEL_READ_THRESHOLD: usize = 16;

/// Process `items` sequentially below `threshold`, or across bounded worker threads using
/// `std::thread::scope` when the batch is large enough to amortize thread spawn overhead.
pub(crate) fn map_maybe_parallel<'a, T, R, F>(items: &'a [T], threshold: usize, f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&'a T) -> R + Sync,
{
    let len = items.len();
    if len < threshold {
        return items.iter().map(&f).collect();
    }
    let available = available_cores();
    let num_threads = available.min(8).min(len.div_ceil(8)).max(1);
    if num_threads <= 1 {
        return items.iter().map(&f).collect();
    }
    let chunk_size = len.div_ceil(num_threads);
    std::thread::scope(|scope| {
        let handles: Vec<_> = items
            .chunks(chunk_size)
            .map(|chunk| {
                let f = &f;
                scope.spawn(move || chunk.iter().map(f).collect::<Vec<R>>())
            })
            .collect();

        let mut results = Vec::with_capacity(len);
        for handle in handles {
            match handle.join() {
                Ok(mut chunk_results) => results.append(&mut chunk_results),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        results
    })
}

/// Metadata collected for a single Python test file without executing Python.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestFile {
    /// Forward-slash relative path from repository root (used as stable cache key).
    pub key: String,
    /// Top-level non-stdlib imported module names (used for import-affinity clustering).
    pub affinity_imports: BTreeSet<String>,
    /// Direct and transitive GUI / desktop-focus toolkit module names (including stdlib `tkinter`/`turtle`).
    pub gui_imports: BTreeSet<String>,
    /// True if auto-assigned to the dedicated single-process GUI lane due to live-display conflicts.
    pub is_gui_serial: bool,
    /// Nearest ancestor directory containing a `conftest.py`, relative to root.
    pub conftest_dir: String,
    /// True if marked `@pytest.mark.serial` or matched by `--serial-pattern`.
    pub is_serial: bool,
    /// Statically discovered base pytest node IDs in this file (e.g. `file.py::test_a`).
    pub test_nodes: BTreeSet<String>,
    /// Groups of >= 2 test node IDs sharing a `scope="module"` or `scope="class"` fixture
    /// that must remain in the same pytest invocation when splitting this file.
    pub fixture_groups: Vec<Vec<String>>,
    /// True if this file is safe to split into individual test node IDs.
    pub split_safe: bool,
    /// Sum of literal integer counts from `parametrize(..., range(N))` decorators
    /// used only to improve cold-start duration estimation.
    pub parametrize_range_hint: usize,
    /// General cold-start cost hint (milliseconds) from static slow-runtime cues (#192).
    pub cold_cost_hint_ms: u32,
}

/// Discover test files under `root` using forwarded pytest CLI config overrides.
pub fn discover_test_files_with_overrides(
    root: &Path,
    search_paths: &[PathBuf],
    serial_patterns: &[String],
    cached_pyproject: Option<&str>,
    overrides: &PytestOverrides,
) -> Result<Vec<TestFile>, String> {
    let pytest_cfg = load_pytest_config_with_overrides(root, cached_pyproject, overrides);
    discover_test_files_with_config(root, search_paths, serial_patterns, &pytest_cfg)
}

/// Discover test files using a pre-loaded `PytestConfig`.
pub fn discover_test_files_with_config(
    root: &Path,
    search_paths: &[PathBuf],
    serial_patterns: &[String],
    pytest_cfg: &PytestConfig,
) -> Result<Vec<TestFile>, String> {
    let mut conftest_dirs = BTreeSet::new();
    let mut conftest_files: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut discovered: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut explicit_files: BTreeSet<String> = BTreeSet::new();
    let mut node_targets: BTreeMap<String, String> = BTreeMap::new();
    let roots_to_walk = resolve_walk_targets(root, search_paths, pytest_cfg)?;
    let norecursedirs = pytest_cfg.effective_norecursedirs();
    let python_files = pytest_cfg.effective_python_files();
    let explicit_dirs: BTreeSet<String> = if search_paths.is_empty() {
        BTreeSet::new()
    } else {
        roots_to_walk
            .iter()
            .map(|(p, _)| p)
            .filter(|p| p.is_dir())
            .filter_map(|p| relative_to_root(root, p).map(|rel| normalize_rel_path(&rel)))
            .collect()
    };

    for (walk_root, node_suffix) in &roots_to_walk {
        if walk_root.is_file() {
            let rel = relative_to_root(root, walk_root).unwrap_or(Cow::Borrowed(walk_root));
            let key = normalize_rel_path(&rel);
            explicit_files.insert(key.clone());
            if let Some(node_suffix) = node_suffix {
                node_targets.insert(key.clone(), format!("{key}{node_suffix}"));
            }
            discovered.entry(key).or_insert_with(|| walk_root.clone());
            continue;
        }
        walk_files(root, walk_root, &norecursedirs, &mut |path, name| {
            if name == "conftest.py" {
                if let Some(dir) = path.parent() {
                    if let Some(rel_dir) = relative_to_root(root, dir) {
                        let norm_dir = normalize_rel_path(&rel_dir);
                        conftest_dirs.insert(norm_dir.clone());
                        conftest_files
                            .entry(norm_dir)
                            .or_insert_with(|| path.to_path_buf());
                    }
                }
            } else if let Some(rel) = relative_to_root(root, path) {
                let key = normalize_rel_path(&rel);
                if matches_python_files(&python_files, name, &key) {
                    discovered.entry(key).or_insert_with(|| path.to_path_buf());
                }
            }
        })?;
    }

    // Also check ancestor conftest.py files when search_paths points into a subdirectory.
    let mut checked_ancestor_dirs: HashSet<&Path> = HashSet::new();
    for key in discovered.keys() {
        let mut cursor = Path::new(key).parent();
        while let Some(dir) = cursor {
            if !checked_ancestor_dirs.insert(dir) {
                break;
            }
            let conftest_path = root.join(dir).join("conftest.py");
            if conftest_path.is_file() {
                let norm_dir = normalize_rel_path(dir);
                conftest_dirs.insert(norm_dir.clone());
                conftest_files.entry(norm_dir).or_insert(conftest_path);
            }
            cursor = dir.parent();
        }
    }

    let conftest_entries: Vec<(String, PathBuf)> = conftest_files.into_iter().collect();
    let conftest_checks = map_maybe_parallel(
        &conftest_entries,
        PARALLEL_READ_THRESHOLD,
        |(norm_dir, conftest_path)| {
            let conftest_key = if norm_dir.is_empty() {
                "conftest.py".to_string()
            } else {
                format!("{norm_dir}/conftest.py")
            };
            read_python_source(conftest_path).map(|source| {
                let (meta, import_targets) = analyze_conftest_with_imports(&source, &conftest_key);
                (norm_dir.as_str(), meta, import_targets)
            })
        },
    );
    let mut blocked_conftest_dirs = BTreeSet::new();
    let mut conftest_gui_imports: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut conftest_import_targets: Vec<(String, BTreeSet<String>)> = Vec::new();
    let mut ignore_rules = ConftestIgnoreRules::default();
    for check in conftest_checks {
        let (norm_dir, meta, import_targets) = check?;
        if meta.blocks_splitting {
            blocked_conftest_dirs.insert(norm_dir.to_string());
        }
        ignore_rules.push(norm_dir, &meta.collect_ignore, &meta.collect_ignore_glob);
        if !meta.gui_imports.is_empty() {
            conftest_gui_imports.insert(norm_dir.to_string(), meta.gui_imports);
        }
        if !import_targets.is_empty() {
            conftest_import_targets.push((norm_dir.to_string(), import_targets));
        }
    }

    let discovered_entries: Vec<(String, PathBuf)> = discovered
        .into_iter()
        .filter(|(key, _)| {
            explicit_files.contains(key)
                || !ignore_rules.is_ignored_with_bypass(key, &explicit_dirs)
        })
        .collect();
    let file_results = map_maybe_parallel(
        &discovered_entries,
        PARALLEL_READ_THRESHOLD,
        |(key, full_path)| {
            let source = read_python_source(full_path)?;
            let pattern_serial = serial_patterns.iter().any(|pat| wildcard_match(pat, key));
            let analysis = analyze_python_source(&source, key, pattern_serial);
            let conftest_dir = find_nearest_conftest(key, &conftest_dirs);
            let split_safe = analysis.split_safe && !has_ancestor_in(key, &blocked_conftest_dirs);
            let mut gui_imports = BTreeSet::new();
            if analysis.uses_qt_fixture {
                gui_imports.insert("pytestqt".to_string());
            }

            Ok::<(TestFile, BTreeSet<String>), String>((
                TestFile {
                    key: key.clone(),
                    affinity_imports: BTreeSet::new(),
                    gui_imports,
                    is_gui_serial: false,
                    conftest_dir,
                    is_serial: analysis.is_serial,
                    test_nodes: analysis.test_nodes,
                    fixture_groups: analysis.fixture_groups,
                    split_safe,
                    parametrize_range_hint: analysis.parametrize_range_hint,
                    cold_cost_hint_ms: analysis.cold_cost_hint_ms,
                },
                analysis.import_targets,
            ))
        },
    );

    let mut resolver = LocalModuleResolver::new(root, &norecursedirs);
    let mut results = Vec::with_capacity(file_results.len());
    let mut analyzed_entries: Vec<(TestFile, BTreeSet<String>)> =
        Vec::with_capacity(file_results.len());
    for res in file_results {
        let (test, import_targets) = res?;
        analyzed_entries.push((test, import_targets));
    }

    {
        let mut seed_targets: Vec<&BTreeSet<String>> =
            Vec::with_capacity(analyzed_entries.len() + conftest_import_targets.len());
        seed_targets.extend(analyzed_entries.iter().map(|(_, targets)| targets));
        seed_targets.extend(conftest_import_targets.iter().map(|(_, targets)| targets));
        prewarm_transitive_local_modules(&mut resolver, &seed_targets);
    }

    for (norm_dir, targets) in &conftest_import_targets {
        let (_, expanded_gui) =
            expand_affinity_and_gui_imports(targets, |target| resolver.lookup(target));
        if !expanded_gui.is_empty() {
            conftest_gui_imports
                .entry(norm_dir.clone())
                .or_default()
                .extend(expanded_gui);
        }
    }

    for (mut test, import_targets) in analyzed_entries {
        let (affinity_imports, expanded_gui) =
            expand_affinity_and_gui_imports(&import_targets, |target| resolver.lookup(target));
        test.affinity_imports = affinity_imports;
        test.gui_imports.extend(expanded_gui);
        add_ancestor_conftest_gui_imports(&test.key, &conftest_gui_imports, &mut test.gui_imports);
        if let Some(target) = node_targets.get(&test.key) {
            test.key = target.clone();
            test.split_safe = false;
        }
        results.push(test);
    }

    Ok(results)
}

/// Detect top-level local test package directory names (such as `"tests"` or `"test"`)
/// that hold discovered test files and are not mirrored under `src/`, so import-cost
/// attribution skips them while preserving intra-suite affinity credits (#190).
pub fn detect_local_test_packages(root: &Path, tests: &[TestFile]) -> BTreeSet<String> {
    let mut excluded = BTreeSet::new();
    for test in tests {
        let Some((top, _)) = test.key.split_once('/') else {
            continue;
        };
        if !(top.eq_ignore_ascii_case("tests") || top.eq_ignore_ascii_case("test")) {
            continue;
        }
        if excluded.contains(top) {
            continue;
        }
        if root.join(top).is_dir() && !root.join("src").join(top).exists() {
            excluded.insert(top.to_string());
        }
    }
    excluded
}
