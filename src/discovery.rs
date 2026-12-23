use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, OnceLock};

#[cfg(test)]
use crate::imports::for_each_logical_code_line;
use crate::imports::{
    expand_affinity_and_gui_imports, extract_import_targets,
    for_each_logical_code_line_with_all_strings, ImportTargetExtractor,
};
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

/// Collect every local module target reachable within the same transitive depth budget as
/// [`crate::imports::expand_affinity_and_gui_imports`], probing and reading uncached modules
/// in parallel batches. The resolver cache is filled before expansion so the serial BFS
/// becomes pure in-memory pointer-chasing.
fn prewarm_transitive_local_modules(
    resolver: &mut LocalModuleResolver<'_>,
    seed_targets: &[&BTreeSet<String>],
) {
    let mut frontier: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for targets in seed_targets {
        for target in *targets {
            if resolver.is_cached(target) || !seen.insert(target.clone()) {
                continue;
            }
            frontier.push(target.clone());
        }
    }

    for depth in 0..crate::imports::MAX_TRANSITIVE_IMPORT_DEPTH {
        if frontier.is_empty() {
            break;
        }
        let mut pending: Vec<(String, PathBuf, String)> = Vec::new();
        for target in frontier.drain(..) {
            if resolver.is_cached(&target) {
                continue;
            }
            if let Some((path, key)) = resolver.probe_candidate_path(&target) {
                pending.push((target, path, key));
            } else {
                resolver.seed_module_imports(&target, None);
            }
        }
        if pending.is_empty() {
            continue;
        }
        let parsed =
            map_maybe_parallel(&pending, PARALLEL_READ_THRESHOLD, |(target, path, key)| {
                let imports = read_python_source(path)
                    .ok()
                    .map(|source| extract_import_targets(&source, key));
                (target.as_str(), imports)
            });
        let enqueue_children = depth + 1 < crate::imports::MAX_TRANSITIVE_IMPORT_DEPTH;
        for (target, imports) in parsed {
            if enqueue_children {
                if let Some(imports) = &imports {
                    for child in imports.iter() {
                        if !resolver.is_cached(child) && seen.insert(child.clone()) {
                            frontier.push(child.clone());
                        }
                    }
                }
            }
            resolver.seed_module_imports(target, imports);
        }
    }
}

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
    /// True if this file is safe to split into individual test node IDs.
    pub split_safe: bool,
}

/// Normalize a relative path to forward slashes so cache keys are cross-platform.
pub fn normalize_rel_path(path: &Path) -> String {
    let mut parts = Vec::new();
    for comp in path.components() {
        match comp {
            Component::Normal(os) => parts.push(os.to_string_lossy().into_owned()),
            Component::ParentDir => {
                parts.pop();
            }
            Component::CurDir | Component::RootDir | Component::Prefix(_) => {}
        }
    }
    parts.join("/")
}

/// Read a Python source file as text, falling back to lossy UTF-8 decoding so files
/// with legacy encodings (e.g. latin-1) or non-UTF-8 fixture bytes do not fail discovery.
pub fn read_python_source(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    Ok(match String::from_utf8(bytes) {
        Ok(s) => s,
        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
    })
}

/// Match a pytest `fnmatch_ex`-style pattern against a file name and root-relative
/// `/`-separated path. Patterns without separators match the basename; patterns with
/// separators match the full path (relative to root or under any directory).
pub(crate) fn path_matches_pattern(pattern: &str, name: &str, rel_key: &str) -> bool {
    if pattern.contains(['/', '\\']) {
        let normalized = pattern.replace('\\', "/");
        if wildcard_match(&normalized, rel_key) {
            return true;
        }
        let prefixed = format!("*/{normalized}");
        wildcard_match(&prefixed, rel_key)
    } else {
        wildcard_match(pattern, name)
    }
}

/// Returns true if a test filename/path matches any configured `python_files` pattern.
pub(crate) fn matches_python_files(patterns: &[String], name: &str, rel_key: &str) -> bool {
    patterns
        .iter()
        .any(|pattern| path_matches_pattern(pattern, name, rel_key))
}

fn is_virtualenv_dir(dir: &Path) -> bool {
    dir.join("pyvenv.cfg").is_file() || dir.join("conda-meta").join("history").is_file()
}

/// Decide whether pytest would skip a directory during collection.
pub(crate) fn should_skip_dir(
    root: &Path,
    dir: &Path,
    name: &str,
    norecursedirs: &[String],
) -> bool {
    if name == "__pycache__" {
        return true;
    }
    if is_virtualenv_dir(dir) {
        return true;
    }
    let rel = relative_to_root(root, dir).unwrap_or(Cow::Borrowed(dir));
    let rel_key = normalize_rel_path(&rel);
    norecursedirs
        .iter()
        .any(|pattern| path_matches_pattern(pattern, name, &rel_key))
}

/// Returns true if `dir` (or any directory between `root` and `dir`, inclusive) would be
/// pruned by `norecursedirs` when walking from `root`.
pub(crate) fn dir_is_pruned_from_root(root: &Path, dir: &Path, norecursedirs: &[String]) -> bool {
    let Some(rel) = relative_to_root(root, dir) else {
        return false;
    };
    let mut current = root.to_path_buf();
    for component in rel.components() {
        current.push(component.as_os_str());
        let Some(name) = current.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if should_skip_dir(root, &current, name, norecursedirs) {
            return true;
        }
    }
    false
}

/// Recursively walk `dir`, invoking `on_file` for each file entry while skipping
/// pytest's `norecursedirs` and virtualenv roots, and never following directory symlinks.
pub fn walk_files(
    root: &Path,
    dir: &Path,
    norecursedirs: &[String],
    on_file: &mut impl FnMut(&Path, &str),
) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;

    for entry in entries {
        let entry = entry.map_err(|e| format!("failed to read dir entry: {e}"))?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|e| format!("failed to read file type for {}: {e}", path.display()))?;
        let file_name = entry.file_name();
        let name = file_name.to_string_lossy();

        if file_type.is_dir() {
            if should_skip_dir(root, &path, &name, norecursedirs) {
                continue;
            }
            walk_files(root, &path, norecursedirs, on_file)?;
        } else if file_type.is_file() || (file_type.is_symlink() && path.is_file()) {
            on_file(&path, &name);
        }
    }

    Ok(())
}

/// Resolve the directories/files to walk based on explicit `search_paths` or `pytest_cfg.testpaths`.
#[allow(dead_code)]
pub fn resolve_walk_roots(
    root: &Path,
    search_paths: &[PathBuf],
    pytest_cfg: &PytestConfig,
) -> Result<Vec<PathBuf>, String> {
    Ok(resolve_walk_targets(root, search_paths, pytest_cfg)?
        .into_iter()
        .map(|(path, _)| path)
        .collect())
}

/// Like [`resolve_walk_roots`], but preserves any pytest `::node` suffix attached to an
/// explicit positional file target.
pub fn resolve_walk_targets(
    root: &Path,
    search_paths: &[PathBuf],
    pytest_cfg: &PytestConfig,
) -> Result<Vec<(PathBuf, Option<String>)>, String> {
    if search_paths.is_empty() {
        let configured: Vec<(PathBuf, Option<String>)> = pytest_cfg
            .testpaths
            .iter()
            .map(|p| root.join(p))
            .filter(|p| p.exists())
            .map(|p| (p, None))
            .collect();
        if configured.is_empty() {
            Ok(vec![(root.to_path_buf(), None)])
        } else {
            Ok(configured)
        }
    } else {
        let mut explicit = Vec::with_capacity(search_paths.len());
        for p in search_paths {
            let raw = p.to_string_lossy();
            let (path_part, node_suffix) = split_node_id_target(&raw);
            let path = Path::new(path_part);
            let full = if path.is_absolute() {
                path.to_path_buf()
            } else {
                root.join(path)
            };
            if !full.exists() {
                return Err(format!("search path does not exist: {}", p.display()));
            }
            if !path_is_within_root(root, &full) {
                return Err(format!("search path is outside --root: {}", p.display()));
            }
            let full = rebase_path_under_root(root, &full);
            explicit.push((full, node_suffix.map(str::to_string)));
        }
        Ok(explicit)
    }
}

/// Discover test files under `root` (restricted to `search_paths` if non-empty,
/// or pytest's configured `testpaths` when present).
#[cfg(test)]
pub fn discover_test_files(
    root: &Path,
    search_paths: &[PathBuf],
    serial_patterns: &[String],
) -> Result<Vec<TestFile>, String> {
    discover_test_files_with_cached_pyproject(root, search_paths, serial_patterns, None, None)
}

/// Discover test files under `root`, reusing `cached_pyproject` when `pyproject.toml`
/// was already read while loading `[tool.fast-pytest]`.
#[cfg(test)]
pub fn discover_test_files_with_cached_pyproject(
    root: &Path,
    search_paths: &[PathBuf],
    serial_patterns: &[String],
    cached_pyproject: Option<&str>,
    cli_norecursedirs: Option<&[String]>,
) -> Result<Vec<TestFile>, String> {
    let overrides = PytestOverrides {
        norecursedirs: cli_norecursedirs.map(|cli| cli.to_vec()),
        ..Default::default()
    };
    discover_test_files_with_overrides(
        root,
        search_paths,
        serial_patterns,
        cached_pyproject,
        &overrides,
    )
}

fn lexical_path_is_within_root(root: &Path, full: &Path) -> bool {
    let Ok(rel) = full.strip_prefix(root) else {
        return false;
    };
    let mut depth = 0i32;
    for component in rel.components() {
        match component {
            Component::Normal(_) => depth += 1,
            Component::ParentDir => {
                depth -= 1;
                if depth < 0 {
                    return false;
                }
            }
            Component::CurDir | Component::RootDir | Component::Prefix(_) => {}
        }
    }
    true
}

/// True when `full` is `root` or lies beneath it. Existing paths are compared after
/// canonicalization so symlink aliases (e.g. macOS `/var` vs `/private/var`) match; when
/// either path cannot be canonicalized, fall back to a lexical comparison.
fn path_is_within_root(root: &Path, full: &Path) -> bool {
    if let (Ok(canon_root), Ok(canon_full)) = (fs::canonicalize(root), fs::canonicalize(full)) {
        return lexical_path_is_within_root(&canon_root, &canon_full);
    }
    lexical_path_is_within_root(root, full)
}

/// Compute `path` relative to `root`, resolving symlink/canonicalization differences
/// (such as macOS `/var` vs `/private/var`) when lexical stripping fails.
pub(crate) fn relative_to_root<'a>(root: &Path, path: &'a Path) -> Option<Cow<'a, Path>> {
    if let Ok(rel) = path.strip_prefix(root) {
        return Some(Cow::Borrowed(rel));
    }
    let canon_root = fs::canonicalize(root).ok()?;
    let canon_path = fs::canonicalize(path).ok()?;
    canon_path
        .strip_prefix(&canon_root)
        .ok()
        .map(|rel| Cow::Owned(rel.to_path_buf()))
}

/// Re-express `full` under `root`'s spelling after validation so downstream
/// `strip_prefix(root)` and `root.join(...)` stay consistent across symlink aliases.
fn rebase_path_under_root(root: &Path, full: &Path) -> PathBuf {
    match relative_to_root(root, full) {
        Some(rel) => root.join(rel.as_ref()),
        None => full.to_path_buf(),
    }
}

/// Split a positional pytest target into `(filesystem_part, node_suffix)` when it is a
/// node ID such as `tests/test_a.py::test_ok` or `tests/test_a.py::TestX::test_y`.
pub(crate) fn split_node_id_target(raw: &str) -> (&str, Option<&str>) {
    match raw.split_once("::") {
        Some((path_part, node_part)) if !path_part.is_empty() && !node_part.is_empty() => {
            (path_part, Some(&raw[path_part.len()..]))
        }
        _ => (raw, None),
    }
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
            read_python_source(conftest_path)
                .map(|source| (norm_dir.as_str(), analyze_conftest(&source)))
        },
    );
    let mut blocked_conftest_dirs = BTreeSet::new();
    let mut conftest_gui_imports: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut ignore_rules = ConftestIgnoreRules::default();
    for check in conftest_checks {
        let (norm_dir, meta) = check?;
        if meta.blocks_splitting {
            blocked_conftest_dirs.insert(norm_dir.to_string());
        }
        if !meta.gui_imports.is_empty() {
            conftest_gui_imports.insert(norm_dir.to_string(), meta.gui_imports.clone());
        }
        ignore_rules.push(norm_dir, &meta.collect_ignore, &meta.collect_ignore_glob);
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

            Ok::<(TestFile, BTreeSet<String>), String>((
                TestFile {
                    key: key.clone(),
                    affinity_imports: BTreeSet::new(),
                    gui_imports: BTreeSet::new(),
                    is_gui_serial: false,
                    conftest_dir,
                    is_serial: analysis.is_serial,
                    test_nodes: analysis.test_nodes,
                    split_safe,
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
        let seed_targets: Vec<&BTreeSet<String>> = analyzed_entries
            .iter()
            .map(|(_, targets)| targets)
            .collect();
        prewarm_transitive_local_modules(&mut resolver, &seed_targets);
    }

    for (mut test, import_targets) in analyzed_entries {
        let (affinity_imports, gui_imports) =
            expand_affinity_and_gui_imports(&import_targets, |target| resolver.lookup(target));
        test.affinity_imports = affinity_imports;
        test.gui_imports = gui_imports;
        add_ancestor_conftest_gui_imports(&test.key, &conftest_gui_imports, &mut test.gui_imports);
        if let Some(target) = node_targets.get(&test.key) {
            test.key = target.clone();
            test.split_safe = false;
        }
        results.push(test);
    }

    Ok(results)
}

fn add_ancestor_conftest_gui_imports(
    file_key: &str,
    conftest_gui_imports: &BTreeMap<String, BTreeSet<String>>,
    target: &mut BTreeSet<String>,
) {
    if conftest_gui_imports.is_empty() {
        return;
    }
    let file_key = file_key.split("::").next().unwrap_or(file_key);
    let mut cursor = Path::new(file_key).parent();
    while let Some(dir) = cursor {
        let norm_dir = normalize_rel_path(dir);
        if let Some(imports) = conftest_gui_imports.get(&norm_dir) {
            target.extend(imports.iter().cloned());
        }
        cursor = dir.parent();
    }
}

const TOP_PKG_ROOT_FILE: u8 = 1 << 0;
const TOP_PKG_ROOT_DIR: u8 = 1 << 1;
const TOP_PKG_SRC_FILE: u8 = 1 << 2;
const TOP_PKG_SRC_DIR: u8 = 1 << 3;

/// Cached entries of a single directory scanned on demand by [`LocalModuleResolver`].
struct DirListing {
    /// Stems of `.py` files in this directory (e.g. `"foo"` for `foo.py`, `"__init__"` for `__init__.py`).
    py_stems: HashSet<String>,
    /// Non-ignored subdirectory names in this directory.
    subdirs: HashSet<String>,
}

/// Demand-driven, memoized resolver for local Python module imports.
///
/// Indexes top-level entries of `root` and `root/src` once up front so third-party
/// imports require zero `stat()` syscalls, then lazily caches `read_dir()` listings
/// per traversed package directory so probing non-module imported symbols (functions,
/// classes, constants) requires zero filesystem syscalls.
pub(crate) struct LocalModuleResolver<'a> {
    root: &'a Path,
    norecursedirs: &'a [String],
    top_pkgs: HashMap<String, u8>,
    dir_cache: HashMap<String, Option<DirListing>>,
    module_imports: HashMap<String, Option<Arc<BTreeSet<String>>>>,
}

impl<'a> LocalModuleResolver<'a> {
    pub(crate) fn new(root: &'a Path, norecursedirs: &'a [String]) -> Self {
        let mut top_pkgs: HashMap<String, u8> = HashMap::new();
        let mut dir_cache: HashMap<String, Option<DirListing>> = HashMap::new();

        if let Some(root_listing) = Self::read_dir_listing(root, root, norecursedirs) {
            Self::record_top_pkgs(
                &mut top_pkgs,
                &root_listing,
                TOP_PKG_ROOT_FILE,
                TOP_PKG_ROOT_DIR,
            );
            dir_cache.insert(String::new(), Some(root_listing));
        } else {
            dir_cache.insert(String::new(), None);
        }

        if let Some(src_listing) = Self::read_dir_listing(root, &root.join("src"), norecursedirs) {
            Self::record_top_pkgs(
                &mut top_pkgs,
                &src_listing,
                TOP_PKG_SRC_FILE,
                TOP_PKG_SRC_DIR,
            );
            dir_cache.insert("src".to_string(), Some(src_listing));
        } else {
            dir_cache.insert("src".to_string(), None);
        }

        Self {
            root,
            norecursedirs,
            top_pkgs,
            dir_cache,
            module_imports: HashMap::new(),
        }
    }

    fn record_top_pkgs(
        top_pkgs: &mut HashMap<String, u8>,
        listing: &DirListing,
        file_bit: u8,
        dir_bit: u8,
    ) {
        for dir_name in &listing.subdirs {
            *top_pkgs.entry(dir_name.clone()).or_insert(0) |= dir_bit;
        }
        for stem in &listing.py_stems {
            *top_pkgs.entry(stem.clone()).or_insert(0) |= file_bit;
        }
    }

    fn read_dir_listing(root: &Path, dir: &Path, norecursedirs: &[String]) -> Option<DirListing> {
        let entries = fs::read_dir(dir).ok()?;
        let mut py_stems = HashSet::new();
        let mut subdirs = HashSet::new();
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            let file_name = entry.file_name();
            let name = file_name.to_string_lossy();
            if ft.is_dir() {
                if !should_skip_dir(root, &entry.path(), &name, norecursedirs) {
                    subdirs.insert(name.into_owned());
                }
            } else if ft.is_file() || (ft.is_symlink() && entry.path().is_file()) {
                if let Some(stem) = name.strip_suffix(".py") {
                    if !stem.is_empty() {
                        py_stems.insert(stem.to_string());
                    }
                }
            }
        }
        Some(DirListing { py_stems, subdirs })
    }

    fn get_dir_listing(&mut self, rel_dir: &str) -> Option<&DirListing> {
        if !self.dir_cache.contains_key(rel_dir) {
            let full_dir = if rel_dir.is_empty() {
                self.root.to_path_buf()
            } else {
                self.root.join(rel_dir)
            };
            let listing = Self::read_dir_listing(self.root, &full_dir, self.norecursedirs);
            self.dir_cache.insert(rel_dir.to_string(), listing);
        }
        self.dir_cache.get(rel_dir).and_then(Option::as_ref)
    }

    fn probe_in_base(&mut self, base_prefix: &str, parts: &[&str]) -> Option<(PathBuf, String)> {
        let (&last, parents) = parts.split_last()?;
        let mut dir_key = String::from(base_prefix);
        for &seg in parents {
            let has_subdir = self
                .get_dir_listing(&dir_key)
                .is_some_and(|listing| listing.subdirs.contains(seg));
            if !has_subdir {
                return None;
            }
            if !dir_key.is_empty() {
                dir_key.push('/');
            }
            dir_key.push_str(seg);
        }

        let listing = self.get_dir_listing(&dir_key)?;
        let (has_py, has_subdir) = (
            listing.py_stems.contains(last),
            listing.subdirs.contains(last),
        );

        if has_py {
            let rel_key = if dir_key.is_empty() {
                format!("{last}.py")
            } else {
                format!("{dir_key}/{last}.py")
            };
            let full_path = self.root.join(&rel_key);
            return Some((full_path, rel_key));
        }

        if has_subdir {
            let sub_dir_key = if dir_key.is_empty() {
                last.to_string()
            } else {
                format!("{dir_key}/{last}")
            };
            let has_init = self
                .get_dir_listing(&sub_dir_key)
                .is_some_and(|listing| listing.py_stems.contains("__init__"));
            if has_init {
                let rel_key = format!("{sub_dir_key}/__init__.py");
                let full_path = self.root.join(&rel_key);
                return Some((full_path, rel_key));
            }
        }

        None
    }

    /// Probe candidate `.py` / `__init__.py` paths for `target` under `root` and
    /// `root/src` using cached per-directory listings.
    pub(crate) fn probe_candidate_path(&mut self, target: &str) -> Option<(PathBuf, String)> {
        let parts: Vec<&str> = target.split('.').collect();
        let &top = parts.first()?;
        let &mask = self.top_pkgs.get(top)?;
        if parts
            .iter()
            .any(|p| p.is_empty() || *p == "." || *p == ".." || p.contains(['/', '\\']))
        {
            return None;
        }

        let check_root = if parts.len() == 1 {
            mask & (TOP_PKG_ROOT_FILE | TOP_PKG_ROOT_DIR) != 0
        } else {
            mask & TOP_PKG_ROOT_DIR != 0
        };
        if check_root {
            if let Some(found) = self.probe_in_base("", &parts) {
                return Some(found);
            }
        }

        let check_src = if parts.len() == 1 {
            mask & (TOP_PKG_SRC_FILE | TOP_PKG_SRC_DIR) != 0
        } else {
            mask & TOP_PKG_SRC_DIR != 0
        };
        if check_src {
            if let Some(found) = self.probe_in_base("src", &parts) {
                return Some(found);
            }
        }

        None
    }

    pub(crate) fn is_cached(&self, target: &str) -> bool {
        self.module_imports.contains_key(target)
    }

    pub(crate) fn seed_module_imports(&mut self, target: &str, imports: Option<BTreeSet<String>>) {
        self.module_imports
            .insert(target.to_string(), imports.map(Arc::new));
    }

    pub(crate) fn lookup(&mut self, target: &str) -> Option<Arc<BTreeSet<String>>> {
        let top = target.split('.').next()?;
        if !self.top_pkgs.contains_key(top) {
            return None;
        }
        if let Some(cached) = self.module_imports.get(target) {
            return cached.as_ref().map(Arc::clone);
        }
        let parsed = self.probe_candidate_path(target).and_then(|(path, key)| {
            let source = read_python_source(&path).ok()?;
            Some(Arc::new(extract_import_targets(&source, &key)))
        });
        let result = parsed.as_ref().map(Arc::clone);
        self.module_imports.insert(target.to_string(), parsed);
        result
    }
}

pub(crate) fn find_nearest_conftest(key: &str, conftest_dirs: &BTreeSet<String>) -> String {
    let mut cursor = key;
    while let Some(slash) = cursor.rfind('/') {
        let dir = &cursor[..slash];
        if conftest_dirs.contains(dir) {
            return dir.to_string();
        }
        cursor = dir;
    }
    String::new()
}

pub(crate) fn has_ancestor_in(key: &str, dirs: &BTreeSet<String>) -> bool {
    if dirs.is_empty() {
        return false;
    }
    let mut cursor = key;
    while let Some(slash) = cursor.rfind('/') {
        let dir = &cursor[..slash];
        if dirs.contains(dir) {
            return true;
        }
        cursor = dir;
    }
    dirs.contains("")
}

/// Combined output from a single-pass lexical analysis of a Python test file.
pub(crate) struct AnalyzedPythonFile {
    pub(crate) import_targets: BTreeSet<String>,
    pub(crate) is_serial: bool,
    pub(crate) test_nodes: BTreeSet<String>,
    pub(crate) split_safe: bool,
}

/// Analyze imports, serial marker, fixture scopes, and split-safe test nodes in a single lexer pass.
pub(crate) fn analyze_python_source(
    source: &str,
    file_key: &str,
    serial_pattern_matched: bool,
) -> AnalyzedPythonFile {
    analyze_python_source_inner(source, file_key, serial_pattern_matched, true)
}

/// Analyze serial marker, fixture scopes, and split-safe test nodes without extracting
/// import targets.
#[cfg(test)]
pub(crate) fn analyze_python_test_metadata(
    source: &str,
    file_key: &str,
    serial_pattern_matched: bool,
) -> AnalyzedPythonFile {
    analyze_python_source_inner(source, file_key, serial_pattern_matched, false)
}

fn analyze_python_source_inner(
    source: &str,
    file_key: &str,
    serial_pattern_matched: bool,
    extract_imports: bool,
) -> AnalyzedPythonFile {
    let mut import_extractor = extract_imports.then(|| ImportTargetExtractor::new(file_key));
    let check_test_serial = !serial_pattern_matched
        && (source.contains("mark.serial")
            || source.contains("from pytest import")
            || source.contains("import pytest"));
    let check_test_scope = !serial_pattern_matched && source.contains("scope");
    let mut split_analyzer = (!serial_pattern_matched).then(|| SplitAnalyzer::new(file_key));

    let mut found_serial = serial_pattern_matched;
    let found_non_function_scope = std::cell::Cell::new(false);
    let mut serial_aliases = SerialAliases::default();

    let record_scope = |code_before: &str, content: &str| {
        if check_test_scope
            && !found_non_function_scope.get()
            && is_fixture_scope_assignment(code_before, content, FixtureScopeCheck::AnyNonFunction)
        {
            found_non_function_scope.set(true);
        }
    };
    for_each_logical_code_line_with_all_strings(
        source,
        |line| {
            if let Some(extractor) = import_extractor.as_mut() {
                extractor.process_line(line);
            }
            serial_aliases.observe_line(line);
            if check_test_serial && !found_serial && line_has_serial_marker(line, &serial_aliases) {
                found_serial = true;
            }
            if !found_serial {
                if let Some(analyzer) = split_analyzer.as_mut() {
                    analyzer.process_line(line);
                }
            }
        },
        |code_before, content| record_scope(code_before, content),
        |code_before, content| record_scope(code_before, content),
    );

    let found_non_function_scope = found_non_function_scope.get();
    let (test_nodes, split_safe) = if found_serial {
        (BTreeSet::new(), false)
    } else if let Some(analyzer) = split_analyzer {
        let (nodes, safe) = analyzer.finish();
        (nodes, safe && !found_non_function_scope)
    } else {
        (BTreeSet::new(), false)
    };

    AnalyzedPythonFile {
        import_targets: import_extractor
            .map(ImportTargetExtractor::finish)
            .unwrap_or_default(),
        is_serial: found_serial,
        test_nodes,
        split_safe,
    }
}

#[derive(Debug, Default)]
struct SerialAliases {
    pytest_names: BTreeSet<String>,
    mark_names: BTreeSet<String>,
}

impl SerialAliases {
    fn observe_line(&mut self, line: &str) {
        let trimmed = line.trim();
        for statement in split_unquoted_semicolons(trimmed) {
            let statement = statement.trim();
            if let Some(rest) = statement.strip_prefix("import ") {
                for part in rest.split(',') {
                    let mut tokens = part.split_whitespace();
                    let Some(module) = tokens.next() else {
                        continue;
                    };
                    if module == "pytest" {
                        let alias = match tokens.next() {
                            Some("as") => tokens.next(),
                            _ => None,
                        };
                        self.pytest_names
                            .insert(alias.unwrap_or("pytest").to_string());
                    }
                }
            } else if let Some(rest) = statement.strip_prefix("from ") {
                if let Some((module, names)) = rest.split_once(" import ") {
                    if module.trim() == "pytest" {
                        for part in names.split(',') {
                            let mut tokens = part.split_whitespace();
                            let Some(name) = tokens.next() else {
                                continue;
                            };
                            let alias = match tokens.next() {
                                Some("as") => tokens.next(),
                                _ => None,
                            };
                            match name {
                                "mark" => {
                                    self.mark_names.insert(alias.unwrap_or("mark").to_string());
                                }
                                "pytest" => {
                                    self.pytest_names
                                        .insert(alias.unwrap_or("pytest").to_string());
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }
}

fn line_has_serial_marker(line: &str, aliases: &SerialAliases) -> bool {
    fn contains_ident_path(line: &str, needle: &str) -> bool {
        let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        let bytes = line.as_bytes();
        let mut start = 0;
        while let Some(rel) = line[start..].find(needle) {
            let idx = start + rel;
            let before_ok = idx == 0 || !is_ident(bytes[idx - 1]);
            let after_idx = idx + needle.len();
            let after_ok = after_idx == bytes.len() || !is_ident(bytes[after_idx]);
            if before_ok && after_ok {
                return true;
            }
            start = idx + 1;
        }
        false
    }

    if contains_ident_path(line, "pytest.mark.serial") {
        return true;
    }
    for pytest_name in &aliases.pytest_names {
        if contains_ident_path(line, &format!("{pytest_name}.mark.serial")) {
            return true;
        }
    }
    for mark_name in &aliases.mark_names {
        if contains_ident_path(line, &format!("{mark_name}.serial")) {
            return true;
        }
    }
    false
}

/// Returns true if a test file opts into serial execution via `@pytest.mark.serial`
/// or `pytestmark = pytest.mark.serial`, ignoring comments, strings, and prefix matches
/// like `pytest.mark.serializer`. Also recognizes aliased `pytest` and `mark` imports.
#[cfg(test)]
pub fn has_serial_marker(source: &str) -> bool {
    if !source.contains("mark.serial")
        && !source.contains("from pytest import")
        && !source.contains("import pytest")
    {
        return false;
    }
    let mut aliases = SerialAliases::default();
    let mut found = false;
    for_each_logical_code_line(source, |line| {
        if !found {
            aliases.observe_line(line);
            if line_has_serial_marker(line, &aliases) {
                found = true;
            }
        }
    });
    found
}

#[derive(Debug, PartialEq, Eq)]
enum ScopeKind {
    TestClass(String),
    Other,
}

struct SplitAnalyzer<'a> {
    file_key: &'a str,
    scope_stack: Vec<(usize, ScopeKind)>,
    test_nodes: BTreeSet<String>,
    split_safe: bool,
}

impl<'a> SplitAnalyzer<'a> {
    fn new(file_key: &'a str) -> Self {
        Self {
            file_key,
            scope_stack: Vec::new(),
            test_nodes: BTreeSet::new(),
            split_safe: true,
        }
    }

    fn process_line(&mut self, raw_line: &str) {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            return;
        }

        let indent = leading_indent_width(raw_line);
        // Closing delimiters from multiline expressions should not pop enclosing scopes.
        let is_closing_delim = matches!(trimmed.as_bytes()[0], b')' | b']' | b'}');
        if !is_closing_delim {
            while let Some(&(top_indent, _)) = self.scope_stack.last() {
                if indent <= top_indent {
                    self.scope_stack.pop();
                } else {
                    break;
                }
            }
        }

        if contains_dynamic_test_hook(trimmed) {
            self.split_safe = false;
        }

        if let Some(rest) = trimmed.strip_prefix("class ") {
            if let Some((class_name, bases)) = parse_class_header(rest) {
                let in_other = self
                    .scope_stack
                    .iter()
                    .any(|(_, k)| matches!(k, ScopeKind::Other));
                if !in_other && class_name.starts_with("Test") {
                    if has_custom_base_class(bases) || class_header_has_unclosed_base_list(rest) {
                        self.split_safe = false;
                    }
                    self.scope_stack
                        .push((indent, ScopeKind::TestClass(class_name.to_string())));
                } else {
                    self.scope_stack.push((indent, ScopeKind::Other));
                }
            }
            return;
        }

        let fn_rest = trimmed
            .strip_prefix("async def ")
            .or_else(|| trimmed.strip_prefix("def "));
        if let Some(rest) = fn_rest {
            if let Some(fn_name) = parse_python_ident(rest) {
                if is_scoped_lifecycle_hook(fn_name) {
                    self.split_safe = false;
                }

                let in_other = self
                    .scope_stack
                    .iter()
                    .any(|(_, k)| matches!(k, ScopeKind::Other));
                if !in_other {
                    if fn_name == "__init__" && !self.scope_stack.is_empty() {
                        self.split_safe = false;
                    } else if fn_name.starts_with("test") {
                        let mut node_id =
                            String::with_capacity(self.file_key.len() + fn_name.len() + 8);
                        node_id.push_str(self.file_key);
                        for (_, kind) in &self.scope_stack {
                            if let ScopeKind::TestClass(cls) = kind {
                                node_id.push_str("::");
                                node_id.push_str(cls);
                            }
                        }
                        node_id.push_str("::");
                        node_id.push_str(fn_name);
                        self.test_nodes.insert(node_id);
                    }
                }
            }
            self.scope_stack.push((indent, ScopeKind::Other));
        }
    }

    fn finish(self) -> (BTreeSet<String>, bool) {
        (self.test_nodes, self.split_safe)
    }
}

/// Statically extract base pytest node IDs from Python test source and determine whether
/// the file is safe to split across workers.
///
/// A file is marked unsafe to split when:
/// - It is already `is_serial`.
/// - It defines module/class/session/package-scoped fixtures or module/class setup/teardown hooks.
/// - It defines `pytest_generate_tests` or dynamic code generation (`exec`, `globals()[`, `setattr`).
/// - A `Test*` class inherits from a custom base class (which may supply inherited test methods)
///   or defines `__init__`.
#[cfg(test)]
pub fn analyze_test_file_for_splitting(
    source: &str,
    file_key: &str,
    is_serial: bool,
) -> (BTreeSet<String>, bool) {
    if is_serial {
        return (BTreeSet::new(), false);
    }

    let check_scope = source.contains("scope");
    let found_non_function_scope = std::cell::Cell::new(false);
    let mut analyzer = SplitAnalyzer::new(file_key);

    let record_scope = |code_before: &str, content: &str| {
        if check_scope
            && !found_non_function_scope.get()
            && is_fixture_scope_assignment(code_before, content, FixtureScopeCheck::AnyNonFunction)
        {
            found_non_function_scope.set(true);
        }
    };
    for_each_logical_code_line_with_all_strings(
        source,
        |line| analyzer.process_line(line),
        |code_before, content| record_scope(code_before, content),
        |code_before, content| record_scope(code_before, content),
    );

    let (test_nodes, split_safe) = analyzer.finish();
    (test_nodes, split_safe && !found_non_function_scope.get())
}

fn leading_indent_width(line: &str) -> usize {
    let mut width = 0;
    for b in line.bytes() {
        match b {
            b' ' => width += 1,
            b'\t' => width += 4,
            _ => break,
        }
    }
    width
}

fn parse_python_ident(s: &str) -> Option<&str> {
    let s = s.trim_start();
    let end = s
        .char_indices()
        .find(|&(_, c)| !(c.is_alphanumeric() || c == '_'))
        .map_or(s.len(), |(idx, _)| idx);
    if end == 0 {
        None
    } else {
        Some(&s[..end])
    }
}

fn parse_class_header(rest: &str) -> Option<(&str, &str)> {
    let name = parse_python_ident(rest)?;
    let after_name = rest.trim_start()[name.len()..].trim_start();
    if let Some(in_parens) = after_name.strip_prefix('(') {
        let bases = in_parens.split(')').next().unwrap_or("");
        Some((name, bases))
    } else {
        Some((name, ""))
    }
}

fn class_header_has_unclosed_base_list(rest: &str) -> bool {
    let Some(name) = parse_python_ident(rest) else {
        return false;
    };
    let after_name = rest.trim_start()[name.len()..].trim_start();
    after_name
        .strip_prefix('(')
        .is_some_and(|in_parens| !in_parens.contains(')'))
}

fn has_custom_base_class(bases: &str) -> bool {
    bases
        .split(',')
        .map(str::trim)
        .filter(|b| !b.is_empty())
        .any(|b| !matches!(b, "object" | "TestCase" | "unittest.TestCase"))
}

fn is_scoped_lifecycle_hook(fn_name: &str) -> bool {
    matches!(
        fn_name,
        "setup_module"
            | "teardown_module"
            | "setup_class"
            | "teardown_class"
            | "setUpModule"
            | "tearDownModule"
            | "setUpClass"
            | "tearDownClass"
            | "pytest_generate_tests"
    )
}

fn contains_call_token(line: &str, needle: &str) -> bool {
    let bytes = line.as_bytes();
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut offset = 0;
    while let Some(rel) = line[offset..].find(needle) {
        let idx = offset + rel;
        if idx == 0 || !is_ident(bytes[idx - 1]) {
            return true;
        }
        offset = idx + 1;
    }
    false
}

fn contains_dynamic_test_hook(line: &str) -> bool {
    line.contains("pytest_generate_tests")
        || line.contains("globals()[")
        || contains_call_token(line, "exec(")
        || contains_call_token(line, "setattr(")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FixtureScopeCheck {
    /// Match `module`, `class`, `session`, and `package` (used for test files).
    AnyNonFunction,
    /// Match `module`, `class`, and `package` (used for ancestor `conftest.py` files;
    /// `session` fixtures already execute once per worker shard).
    ConftestNonSession,
}

/// Statically extracted metadata from a `conftest.py` file.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct ConftestMetadata {
    pub(crate) blocks_splitting: bool,
    pub(crate) collect_ignore: Vec<String>,
    pub(crate) collect_ignore_glob: Vec<String>,
    pub(crate) gui_imports: BTreeSet<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ConftestIgnoreRule {
    /// Conftest directory relative to root (`""` for root).
    conftest_dir: String,
    /// Normalized root-relative path or glob.
    pattern: String,
}

/// Normalized `collect_ignore` and `collect_ignore_glob` rules collected from `conftest.py` files.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct ConftestIgnoreRules {
    paths: Vec<ConftestIgnoreRule>,
    globs: Vec<ConftestIgnoreRule>,
}

impl ConftestIgnoreRules {
    pub(crate) fn push(
        &mut self,
        conftest_dir: &str,
        collect_ignore: &[String],
        collect_ignore_glob: &[String],
    ) {
        for raw in collect_ignore {
            let norm = normalize_conftest_entry(conftest_dir, raw);
            if !norm.is_empty() {
                self.paths.push(ConftestIgnoreRule {
                    conftest_dir: conftest_dir.to_string(),
                    pattern: norm,
                });
            }
        }
        for raw in collect_ignore_glob {
            let norm = normalize_conftest_entry(conftest_dir, raw);
            if !norm.is_empty() {
                self.globs.push(ConftestIgnoreRule {
                    conftest_dir: conftest_dir.to_string(),
                    pattern: norm,
                });
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn is_ignored(&self, file_key: &str) -> bool {
        self.is_ignored_with_bypass(file_key, &BTreeSet::new())
    }

    /// Like [`Self::is_ignored`], but directory-pattern rules that would prune an explicitly
    /// targeted initial directory are bypassed for files under that directory, matching
    /// pytest's `Session.isinitpath` handling.
    pub(crate) fn is_ignored_with_bypass(
        &self,
        file_key: &str,
        initial_dirs: &BTreeSet<String>,
    ) -> bool {
        if self.paths.is_empty() && self.globs.is_empty() {
            return false;
        }
        let bypassed = |dir: &str| {
            initial_dirs
                .iter()
                .any(|initial| path_is_within(initial, dir) && path_is_within(file_key, initial))
        };
        // `initial_dirs` contains root-relative slash-separated keys of explicitly passed dirs.
        for rule in &self.paths {
            if !path_is_within(file_key, &rule.conftest_dir) {
                continue;
            }
            if file_key == rule.pattern {
                return true;
            }
            if file_key
                .strip_prefix(rule.pattern.as_str())
                .is_some_and(|rest| rest.starts_with('/'))
                && !bypassed(&rule.pattern)
            {
                return true;
            }
        }
        for rule in &self.globs {
            if !path_is_within(file_key, &rule.conftest_dir) {
                continue;
            }
            if wildcard_match(&rule.pattern, file_key) {
                return true;
            }
            let mut cursor = file_key;
            while let Some(slash) = cursor.rfind('/') {
                let dir = &cursor[..slash];
                if wildcard_match(&rule.pattern, dir) && !bypassed(dir) {
                    return true;
                }
                cursor = dir;
            }
        }
        false
    }
}

/// True when `key` is `dir` itself or a descendant path of `dir` (`""` = repository root).
fn path_is_within(key: &str, dir: &str) -> bool {
    if dir.is_empty() {
        return true;
    }
    key == dir
        || key
            .strip_prefix(dir)
            .is_some_and(|rest| rest.starts_with('/'))
}

fn normalize_conftest_entry(conftest_dir: &str, entry: &str) -> String {
    let trimmed = entry.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let normalized_entry = trimmed.replace('\\', "/");
    let joined = if conftest_dir.is_empty() {
        PathBuf::from(normalized_entry)
    } else {
        Path::new(conftest_dir).join(normalized_entry)
    };
    normalize_rel_path(&joined)
}

/// Extract split-blocking fixture scope and top-level literal `collect_ignore` /
/// `collect_ignore_glob` entries from a `conftest.py` source file.
pub(crate) fn analyze_conftest(source: &str) -> ConftestMetadata {
    let (collect_ignore, collect_ignore_glob) = parse_conftest_collect_ignores(source);
    let gui_imports = extract_import_targets(source, "conftest.py")
        .iter()
        .filter_map(|target| target.split('.').next())
        .filter(|top| crate::gui::classify_gui_module(top).is_some())
        .map(String::from)
        .collect();
    ConftestMetadata {
        blocks_splitting: has_conftest_split_blocking_scope(source),
        collect_ignore,
        collect_ignore_glob,
        gui_imports,
    }
}

fn taint_collect_ignore_line(
    line: &str,
    scopes: &[CollectIgnoreScope],
    ignore: &mut Vec<String>,
    ignore_glob: &mut Vec<String>,
    ignore_tainted: &mut bool,
    glob_tainted: &mut bool,
) -> bool {
    scan_collect_ignore_line(line, scopes.last().copied(), |is_glob| {
        if is_glob {
            ignore_glob.clear();
            *glob_tainted = true;
        } else {
            ignore.clear();
            *ignore_tainted = true;
        }
    })
}

/// Statically parse top-level literal `collect_ignore` and `collect_ignore_glob`
/// definitions from `conftest.py`.
///
/// Only literal top-level assignments and literal top-level `+=` / `.append(...)`
/// updates are kept. Conditional or dynamic mutations, item mutations, and non-literal
/// updates conservatively disable static filtering for that variable so pytest's runtime
/// hook remains authoritative. Function-local plain reassignments do not clear the
/// module-level list.
pub(crate) fn parse_conftest_collect_ignores(source: &str) -> (Vec<String>, Vec<String>) {
    if !source.contains("collect_ignore") {
        return (Vec::new(), Vec::new());
    }

    let mut ignore = Vec::new();
    let mut ignore_glob = Vec::new();
    let mut ignore_tainted = false;
    let mut glob_tainted = false;
    let mut scopes: Vec<CollectIgnoreScope> = Vec::new();

    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        // Skip leading blank lines and comments while tracking line-start column.
        let line_start = i;
        while i < len && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        let indent = i - line_start;
        if i >= len {
            break;
        }
        if bytes[i] == b'\r' || bytes[i] == b'\n' {
            i += 1;
            continue;
        }
        if bytes[i] == b'#' {
            i = skip_to_eol(bytes, i);
            continue;
        }
        pop_collect_ignore_scopes(&mut scopes, indent);
        let line_end = find_eol(bytes, i);
        let line = &source[i..line_end];
        let trimmed = line.trim();
        if try_skip_triple_string(bytes, i).is_some() {
            i = skip_statement_lines(bytes, i);
            continue;
        }

        if is_global_collect_ignore_declaration(trimmed) {
            mark_global_collect_ignore_declaration(trimmed, &mut scopes);
            i = skip_statement_lines(bytes, i);
            continue;
        }

        // Check for column-0 assignments / updates to `collect_ignore` or `collect_ignore_glob`.
        if indent == 0 {
            if let Some((is_glob, after_name)) = match_collect_ignore_var(source, i) {
                let target = if is_glob {
                    &mut ignore_glob
                } else {
                    &mut ignore
                };
                let tainted = if is_glob {
                    &mut glob_tainted
                } else {
                    &mut ignore_tainted
                };
                let mut p = skip_inline_ws(bytes, after_name);

                // Optional simple type annotation, e.g. `collect_ignore: list[str] = [...]`.
                if p < len && bytes[p] == b':' {
                    p = skip_type_annotation_to_eq(bytes, p + 1);
                }

                if p < len && bytes[p] == b'=' && bytes.get(p + 1) != Some(&b'=') {
                    p += 1;
                    if let Some((items, end_pos)) = parse_py_string_sequence(source, p) {
                        if !*tainted {
                            *target = items;
                        }
                        i = end_pos;
                        continue;
                    }
                    // Dynamic top-level reassignment replaces any earlier static list.
                    target.clear();
                    *tainted = true;
                    i = skip_statement_lines(bytes, p);
                    continue;
                } else if p + 1 < len && bytes[p] == b'+' && bytes[p + 1] == b'=' {
                    p += 2;
                    if let Some((items, end_pos)) = parse_py_string_sequence(source, p) {
                        if !*tainted {
                            target.extend(items);
                        }
                        i = end_pos;
                        continue;
                    }
                    target.clear();
                    *tainted = true;
                    i = skip_statement_lines(bytes, p);
                    continue;
                } else if source[p..].starts_with(".append(") {
                    let arg_start = p + ".append(".len();
                    if let Some((item, end_pos)) = parse_single_append_string(source, arg_start) {
                        if !*tainted {
                            target.push(item);
                        }
                        i = end_pos;
                        continue;
                    }
                    target.clear();
                    *tainted = true;
                    i = skip_statement_lines(bytes, p);
                    continue;
                } else if has_mutating_collect_ignore_op(&source[p..]) {
                    target.clear();
                    *tainted = true;
                    i = skip_statement_lines(bytes, i);
                    continue;
                }
            }
        }

        if !is_scope_header_line(trimmed)
            && taint_collect_ignore_line(
                line,
                &scopes,
                &mut ignore,
                &mut ignore_glob,
                &mut ignore_tainted,
                &mut glob_tainted,
            )
        {
            i = skip_statement_lines(bytes, i);
            continue;
        }

        if is_function_header(trimmed) {
            scopes.push(CollectIgnoreScope {
                indent,
                kind: CollectIgnoreScopeKind::Function,
                global_ignore: false,
                global_ignore_glob: false,
            });
        } else if trimmed.starts_with("class ") {
            scopes.push(CollectIgnoreScope {
                indent,
                kind: CollectIgnoreScopeKind::Class,
                global_ignore: false,
                global_ignore_glob: false,
            });
        }
        i = skip_statement_lines(bytes, i);
    }

    (ignore, ignore_glob)
}

#[derive(Debug, Clone, Copy)]
enum CollectIgnoreScopeKind {
    Function,
    Class,
}

#[derive(Debug, Clone, Copy)]
struct CollectIgnoreScope {
    indent: usize,
    kind: CollectIgnoreScopeKind,
    global_ignore: bool,
    global_ignore_glob: bool,
}

fn pop_collect_ignore_scopes(scopes: &mut Vec<CollectIgnoreScope>, indent: usize) {
    while let Some(top) = scopes.last() {
        if indent <= top.indent {
            scopes.pop();
        } else {
            break;
        }
    }
}

fn is_scope_header_line(trimmed: &str) -> bool {
    is_function_header(trimmed) || trimmed.starts_with("class ")
}

fn is_function_header(trimmed: &str) -> bool {
    trimmed.starts_with("def ") || trimmed.starts_with("async def ")
}

fn is_global_collect_ignore_declaration(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix("global ") else {
        return false;
    };
    rest.split([',', ' ', '\t'])
        .map(str::trim)
        .any(|name| name == "collect_ignore" || name == "collect_ignore_glob")
}

fn split_unquoted_semicolons(line: &str) -> Vec<&str> {
    let bytes = line.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0;
    let mut i = 0;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        if let Some(q) = quote {
            if bytes[i] == b'\\' {
                i = (i + 2).min(bytes.len());
                continue;
            }
            if bytes[i] == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        match bytes[i] {
            b'\'' | b'"' => {
                quote = Some(bytes[i]);
                i += 1;
            }
            b';' => {
                parts.push(&line[start..i]);
                start = i + 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    parts.push(&line[start..]);
    parts
}

fn mark_global_collect_ignore_declaration(trimmed: &str, scopes: &mut [CollectIgnoreScope]) {
    let Some(scope) = scopes
        .iter_mut()
        .rev()
        .find(|scope| matches!(scope.kind, CollectIgnoreScopeKind::Function))
    else {
        return;
    };
    let Some(rest) = trimmed.strip_prefix("global ") else {
        return;
    };
    for name in rest.split([',', ' ', '\t']).map(str::trim) {
        match name {
            "collect_ignore" => scope.global_ignore = true,
            "collect_ignore_glob" => scope.global_ignore_glob = true,
            _ => {}
        }
    }
}

/// Returns true if `line` taints at least one collect-ignore variable, invoking `taint`.
fn scan_collect_ignore_line(
    line: &str,
    local_scope: Option<CollectIgnoreScope>,
    mut taint: impl FnMut(bool),
) -> bool {
    let mut any_tainted = false;
    for (is_glob, start, after) in find_collect_ignore_occurrences(line) {
        if collect_ignore_occurrence_taints(line, start, after, is_glob, local_scope) {
            taint(is_glob);
            any_tainted = true;
        }
    }
    any_tainted
}

fn collect_ignore_occurrence_taints(
    line: &str,
    start: usize,
    after: &str,
    is_glob: bool,
    local_scope: Option<CollectIgnoreScope>,
) -> bool {
    let code_before = line[..start].trim_end();
    let before_trim = code_before.trim_start();

    // `del collect_ignore` / `del collect_ignore[...]`
    let is_del = before_trim.strip_suffix("del").is_some_and(|prefix| {
        prefix.is_empty()
            || prefix
                .chars()
                .next_back()
                .is_none_or(|c| !(c.is_alphanumeric() || c == '_'))
    });
    let statement_boundary = before_trim.is_empty()
        || matches!(before_trim.chars().next_back(), Some(':' | ';'))
        || is_del;
    if !statement_boundary {
        return false;
    }

    let after = after.trim_start();
    let local_binding = match local_scope {
        Some(scope) => match scope.kind {
            CollectIgnoreScopeKind::Function => {
                if is_glob {
                    !scope.global_ignore_glob
                } else {
                    !scope.global_ignore
                }
            }
            CollectIgnoreScopeKind::Class => true,
        },
        None => false,
    };

    if is_del {
        return !matches!(
            local_scope.map(|scope| scope.kind),
            Some(CollectIgnoreScopeKind::Class)
        );
    }

    let is_plain_assignment =
        after.starts_with('=') && !after.starts_with("==") && !after.starts_with("=>");
    let is_augmented_assignment = starts_with_augmented_assignment(after);
    if is_plain_assignment || is_augmented_assignment {
        return !local_binding;
    }

    if after.starts_with('[') {
        return collect_ignore_subscript_assigns(after);
    }

    if let Some(after_dot) = after.strip_prefix('.') {
        let method_len = after_dot
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .map(char::len_utf8)
            .sum::<usize>();
        let method = &after_dot[..method_len];
        let rest = after_dot[method_len..].trim_start();
        if rest.starts_with('(') && is_mutating_collect_ignore_method(method) {
            return true;
        }
    }

    false
}

fn starts_with_augmented_assignment(after: &str) -> bool {
    const OPERATORS: &[&str] = &[
        "+=", "-=", "*=", "/=", "//=", "%=", "**=", "@=", "&=", "|=", "^=", "<<=", ">>=",
    ];
    OPERATORS.iter().any(|op| after.starts_with(op))
}

fn collect_ignore_subscript_assigns(after: &str) -> bool {
    let mut depth = 0usize;
    let chars = after.char_indices();
    for (idx, ch) in chars {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    let rest = after[idx + ch.len_utf8()..].trim_start();
                    return (rest.starts_with('=') && !rest.starts_with("=="))
                        || starts_with_augmented_assignment(rest);
                }
            }
            _ => {}
        }
    }
    false
}

fn is_mutating_collect_ignore_method(method: &str) -> bool {
    matches!(
        method,
        "append"
            | "extend"
            | "insert"
            | "remove"
            | "clear"
            | "pop"
            | "discard"
            | "add"
            | "update"
            | "difference_update"
            | "intersection_update"
            | "symmetric_difference_update"
            | "sort"
            | "reverse"
            | "__setitem__"
            | "__delitem__"
            | "__iadd__"
            | "__imul__"
    )
}

fn find_collect_ignore_occurrences(line: &str) -> Vec<(bool, usize, &str)> {
    let mut occurrences = Vec::new();
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut quote: Option<u8> = None;
    while i < len {
        if let Some(q) = quote {
            if bytes[i] == b'\\' {
                i = (i + 2).min(len);
                continue;
            }
            if bytes[i] == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if bytes[i] == b'#' {
            break;
        }
        if matches!(bytes[i], b'"' | b'\'') {
            quote = Some(bytes[i]);
            i += 1;
            continue;
        }
        if bytes[i] == b'c' {
            for (name, is_glob) in [("collect_ignore_glob", true), ("collect_ignore", false)] {
                if bytes[i..].starts_with(name.as_bytes()) {
                    let end = i + name.len();
                    let before_ok = i == 0
                        || !line[..i]
                            .chars()
                            .next_back()
                            .is_some_and(|c| c.is_alphanumeric() || c == '_');
                    let after_ok = end == len
                        || !line[end..]
                            .chars()
                            .next()
                            .is_some_and(|c| c.is_alphanumeric() || c == '_');
                    if before_ok && after_ok {
                        occurrences.push((is_glob, i, &line[end..]));
                        i = end;
                        break;
                    }
                }
            }
            if i < len && bytes[i] == b'c' {
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    occurrences
}

fn match_collect_ignore_var(source: &str, start: usize) -> Option<(bool, usize)> {
    let rest = &source[start..];
    for (name, is_glob) in [("collect_ignore_glob", true), ("collect_ignore", false)] {
        if let Some(after) = rest.strip_prefix(name) {
            if !after
                .chars()
                .next()
                .is_some_and(|c| c.is_alphanumeric() || c == '_')
            {
                return Some((is_glob, start + name.len()));
            }
        }
    }
    None
}

fn has_mutating_collect_ignore_op(after: &str) -> bool {
    after.starts_with(".remove(")
        || after.starts_with(".clear(")
        || after.starts_with(".pop(")
        || after.starts_with(".discard(")
}

fn find_eol(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
        i += 1;
    }
    i
}

fn skip_to_eol(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i] != b'\n' {
        i += 1;
    }
    if i < bytes.len() {
        i + 1
    } else {
        i
    }
}

fn skip_inline_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    i
}

fn skip_ws_and_comments(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            b'#' => i = skip_to_eol(bytes, i),
            _ => break,
        }
    }
    i
}

fn try_skip_triple_string(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    // Allow optional string prefix like `r"""` or `u"""`.
    while i < bytes.len() && matches!(bytes[i], b'r' | b'R' | b'u' | b'U') {
        i += 1;
    }
    if i + 2 >= bytes.len() {
        return None;
    }
    let q = bytes[i];
    if !matches!(q, b'"' | b'\'') || bytes[i + 1] != q || bytes[i + 2] != q {
        return None;
    }
    i += 3;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i = (i + 2).min(bytes.len());
            continue;
        }
        if i + 2 < bytes.len() && bytes[i] == q && bytes[i + 1] == q && bytes[i + 2] == q {
            return Some(i + 3);
        }
        i += 1;
    }
    Some(bytes.len())
}

fn skip_statement_lines(bytes: &[u8], mut i: usize) -> usize {
    let mut depth = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'#' => {
                i = skip_to_eol(bytes, i);
                if depth == 0 {
                    return i;
                }
            }
            b'"' | b'\'' => {
                if let Some(end) = try_skip_triple_string(bytes, i) {
                    i = end;
                } else {
                    let q = bytes[i];
                    i += 1;
                    while i < bytes.len() && bytes[i] != b'\n' {
                        if bytes[i] == b'\\' {
                            i = (i + 2).min(bytes.len());
                            continue;
                        }
                        if bytes[i] == q {
                            i += 1;
                            break;
                        }
                        i += 1;
                    }
                }
            }
            b'(' | b'[' | b'{' => {
                depth += 1;
                i += 1;
            }
            b')' | b']' | b'}' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'\n' => {
                i += 1;
                if depth == 0 {
                    return i;
                }
            }
            _ => i += 1,
        }
    }
    i
}

fn skip_type_annotation_to_eq(bytes: &[u8], mut i: usize) -> usize {
    let mut depth = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\n' | b'\r' | b'#' if depth == 0 => return i,
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b'=' if depth == 0 => return i,
            _ => {}
        }
        i += 1;
    }
    i
}

fn parse_py_string_literal(source: &str, start: usize) -> Option<(String, usize)> {
    let bytes = source.as_bytes();
    let mut i = start;
    let mut is_raw = false;
    while i < bytes.len() && matches!(bytes[i], b'r' | b'R' | b'u' | b'U') {
        if matches!(bytes[i], b'r' | b'R') {
            is_raw = true;
        }
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    let q = bytes[i];
    if !matches!(q, b'"' | b'\'') {
        return None;
    }
    // Reject triple-quoted strings here so only simple single-line literal entries match.
    if i + 2 < bytes.len() && bytes[i + 1] == q && bytes[i + 2] == q {
        return None;
    }
    i += 1;
    let mut out = String::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' || b == b'\r' {
            return None;
        }
        if b == b'\\' {
            if is_raw {
                let next = bytes.get(i + 1)?;
                if *next == q || *next == b'\\' {
                    out.push('\\');
                    out.push(*next as char);
                    i += 2;
                    continue;
                }
                out.push('\\');
                i += 1;
                continue;
            }
            let next = source[i + 1..].chars().next()?;
            match next {
                '\\' => out.push('\\'),
                '"' => out.push('"'),
                '\'' => out.push('\''),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                _ => return None,
            }
            i += 1 + next.len_utf8();
            continue;
        }
        if b == q {
            return Some((out, i + 1));
        }
        let ch = source[i..].chars().next()?;
        out.push(ch);
        i += ch.len_utf8();
    }
    None
}

fn parse_py_string_sequence(source: &str, start: usize) -> Option<(Vec<String>, usize)> {
    let bytes = source.as_bytes();
    let mut i = skip_inline_ws(bytes, start);
    let close = match bytes.get(i)? {
        b'[' => b']',
        b'(' => b')',
        b'{' => b'}',
        _ => return None,
    };
    i += 1;
    let mut items = Vec::new();
    loop {
        i = skip_ws_and_comments(bytes, i);
        if i >= bytes.len() {
            return None;
        }
        if bytes[i] == close {
            i += 1;
            break;
        }
        let (item, next_i) = parse_py_string_literal(source, i)?;
        items.push(item);
        i = skip_ws_and_comments(bytes, next_i);
        if i >= bytes.len() {
            return None;
        }
        if bytes[i] == b',' {
            i += 1;
        } else if bytes[i] == close {
            i += 1;
            break;
        } else {
            // Reject implicit concatenation, inline `if`, comprehensions, or `+` expressions.
            return None;
        }
    }
    // Require only whitespace or a trailing comment after the closing delimiter.
    let tail = skip_inline_ws(bytes, i);
    if tail < bytes.len() && !matches!(bytes[tail], b'\r' | b'\n' | b'#') {
        return None;
    }
    Some((items, skip_to_eol(bytes, tail)))
}

fn parse_single_append_string(source: &str, start: usize) -> Option<(String, usize)> {
    let bytes = source.as_bytes();
    let i = skip_ws_and_comments(bytes, start);
    let (item, next_i) = parse_py_string_literal(source, i)?;
    let mut p = skip_ws_and_comments(bytes, next_i);
    if bytes.get(p) != Some(&b')') {
        return None;
    }
    p = skip_inline_ws(bytes, p + 1);
    if p < bytes.len() && !matches!(bytes[p], b'\r' | b'\n' | b'#') {
        return None;
    }
    Some((item, skip_to_eol(bytes, p)))
}

/// Returns true if an ancestor `conftest.py` defines a `module`, `class`, or `package`
/// scoped fixture that would run repeatedly if a test file under it were split.
pub(crate) fn has_conftest_split_blocking_scope(source: &str) -> bool {
    has_fixture_scope(source, FixtureScopeCheck::ConftestNonSession)
}

/// Returns true if `source` contains a non-function fixture scope (`module`, `class`,
/// `session`, or `package`) in code outside comments and triple-quoted docstrings.
#[cfg(test)]
fn has_non_function_fixture_scope(source: &str) -> bool {
    has_fixture_scope(source, FixtureScopeCheck::AnyNonFunction)
}

fn has_fixture_scope(source: &str, check: FixtureScopeCheck) -> bool {
    if !source.contains("scope") {
        return false;
    }

    let found = std::cell::Cell::new(false);
    let check_value = |code_before: &str, content: &str| {
        if !found.get() && is_fixture_scope_assignment(code_before, content, check) {
            found.set(true);
        }
    };
    for_each_logical_code_line_with_all_strings(
        source,
        |_| {},
        |code_before, content| check_value(code_before, content),
        |code_before, content| check_value(code_before, content),
    );
    found.get()
}

fn is_fixture_scope_assignment(
    code_before: &str,
    string_content: &str,
    check: FixtureScopeCheck,
) -> bool {
    let matches_value = match check {
        FixtureScopeCheck::AnyNonFunction => {
            matches!(string_content, "module" | "class" | "session" | "package")
        }
        FixtureScopeCheck::ConftestNonSession => {
            matches!(string_content, "module" | "class" | "package")
        }
    };
    if !matches_value {
        return false;
    }

    let Some(before_eq) = code_before.trim_end().strip_suffix('=') else {
        return false;
    };
    let Some(before_scope) = before_eq.trim_end().strip_suffix("scope") else {
        return false;
    };
    !before_scope
        .chars()
        .next_back()
        .is_some_and(|c| c.is_alphanumeric() || c == '_')
}

/// Glob matcher matching Python `fnmatch` semantics: `*`, `?`, and `[...]` character
/// classes (including ranges and `!` negation). Matching is case-insensitive on Windows
/// to mirror `os.path.normcase`.
pub fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    wildcard_match_chars(&p, &t)
}

fn char_eq(pattern: char, text: char) -> bool {
    if cfg!(windows) {
        pattern.eq_ignore_ascii_case(&text)
    } else {
        pattern == text
    }
}

fn char_in_range(text: char, start: char, end: char) -> bool {
    if cfg!(windows) {
        let text = text.to_ascii_lowercase();
        start.to_ascii_lowercase() <= text && text <= end.to_ascii_lowercase()
    } else {
        start <= text && text <= end
    }
}

/// Returns `Some(next_pattern_index)` if `pattern[start..]` starts with a valid
/// `[...]` class that matches `text`, else `None`.
fn match_char_class(pattern: &[char], start: usize, text: char) -> Option<usize> {
    if pattern.get(start) != Some(&'[') {
        return None;
    }
    let mut j = start + 1;
    let mut negated = false;
    if pattern.get(j) == Some(&'!') {
        negated = true;
        j += 1;
    }
    if pattern.get(j) == Some(&']') {
        j += 1;
    }
    while j < pattern.len() && pattern[j] != ']' {
        j += 1;
    }
    if j >= pattern.len() {
        return None;
    }
    let content = &pattern[start + 1 + usize::from(negated)..j];
    let mut matched = false;
    let mut i = 0;
    while i < content.len() {
        if i + 2 < content.len() && content[i + 1] == '-' {
            if char_in_range(text, content[i], content[i + 2]) {
                matched = true;
                break;
            }
            i += 3;
        } else {
            if char_eq(content[i], text) {
                matched = true;
                break;
            }
            i += 1;
        }
    }
    if matched != negated {
        Some(j + 1)
    } else {
        None
    }
}

fn wildcard_match_chars(pattern: &[char], text: &[char]) -> bool {
    if pattern.is_empty() {
        return text.is_empty();
    }
    match pattern[0] {
        '*' => {
            let mut rest = &pattern[1..];
            while rest.first() == Some(&'*') {
                rest = &rest[1..];
            }
            if rest.is_empty() {
                return true;
            }
            (0..=text.len()).any(|skip| wildcard_match_chars(rest, &text[skip..]))
        }
        '?' => !text.is_empty() && wildcard_match_chars(&pattern[1..], &text[1..]),
        '[' => {
            if let Some(next) = text
                .first()
                .and_then(|&tc| match_char_class(pattern, 0, tc))
            {
                wildcard_match_chars(&pattern[next..], &text[1..])
            } else {
                !text.is_empty()
                    && pattern[0] == text[0]
                    && wildcard_match_chars(&pattern[1..], &text[1..])
            }
        }
        pc => {
            !text.is_empty()
                && char_eq(pc, text[0])
                && wildcard_match_chars(&pattern[1..], &text[1..])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contains_dynamic_test_hook_should_match_non_ident_boundaries() {
        assert!(contains_dynamic_test_hook("exec('def test_a(): pass')"));
        assert!(contains_dynamic_test_hook("(exec('x'))"));
        assert!(contains_dynamic_test_hook("x=setattr(cls, 'test_a', fn)"));
        assert!(contains_dynamic_test_hook("globals()['test_a'] = fn"));
        assert!(!contains_dynamic_test_hook("cursor.execute('SELECT 1')"));
        assert!(!contains_dynamic_test_hook("my_exec('foo')"));
        assert!(!contains_dynamic_test_hook("custom_setattr(a, b, c)"));
    }

    #[test]
    fn has_serial_marker_should_detect_decorator_and_pytestmark() {
        assert!(has_serial_marker(
            "@pytest.mark.serial\ndef test_excel(): pass"
        ));
        assert!(has_serial_marker("pytestmark = pytest.mark.serial"));
        assert!(has_serial_marker("pytestmark = [pytest.mark.serial]"));
        assert!(has_serial_marker(
            "@pytest.mark.serial()\ndef test_x(): pass"
        ));
        assert!(!has_serial_marker("def test_fast(): pass"));
    }

    #[test]
    fn has_serial_marker_should_ignore_comments_docstrings_and_longer_names() {
        assert!(!has_serial_marker(
            "# @pytest.mark.serial\ndef test_a(): pass"
        ));
        assert!(!has_serial_marker(
            "\"\"\"@pytest.mark.serial\"\"\"\ndef test_b(): pass"
        ));
        assert!(!has_serial_marker(
            "msg = 'pytest.mark.serial'\ndef test_c(): pass"
        ));
        assert!(!has_serial_marker(
            "@pytest.mark.serializer\ndef test_d(): pass"
        ));
        assert!(!has_serial_marker(
            "custom_pytest.mark.serial = True\ndef test_e(): pass"
        ));
    }

    #[test]
    fn wildcard_match_should_match_glob_patterns() {
        assert!(wildcard_match(
            "*excel*",
            "tests/reports/test_excel_export.py"
        ));
        assert!(wildcard_match(
            "tests/db/*.py",
            "tests/db/test_migrations.py"
        ));
        assert!(!wildcard_match("tests/db/*.py", "tests/unit/test_math.py"));
    }

    #[test]
    fn wildcard_match_should_support_fnmatch_character_classes_and_path_patterns() {
        assert!(wildcard_match("env[12]", "env1"));
        assert!(wildcard_match("env[12]", "env2"));
        assert!(!wildcard_match("env[12]", "env3"));
        assert!(!wildcard_match("[!a]bc", "d/bc"));
        assert!(wildcard_match("[!a]bc", "dbc"));
        assert!(wildcard_match("[a-c]x", "bx"));
        assert!(wildcard_match("[]a]", "]"));
        assert!(wildcard_match("[", "["));

        assert!(path_matches_pattern("tests/skip", "skip", "tests/skip"));
        assert!(!path_matches_pattern(
            "tests/skip",
            "test_a.py",
            "tests/test_a.py"
        ));
        assert!(path_matches_pattern("*/skip", "skip", "tests/skip"));
        assert!(path_matches_pattern("env[12]", "env1", "pkg/env1"));
        assert!(!path_matches_pattern("env[12]", "env3", "pkg/env3"));
        assert!(path_matches_pattern(
            "tests/skip",
            "skip",
            "other/tests/skip"
        ));
    }

    #[test]
    fn discover_test_files_should_honor_python_files_and_fnmatch_norecursedirs() {
        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let root = tmp.path();
        fs::write(
            root.join("pytest.ini"),
            "[pytest]\npython_files = check_*.py\nnorecursedirs = env[12]\n",
        )
        .unwrap();
        fs::create_dir_all(root.join("env1")).unwrap();
        fs::create_dir_all(root.join("env3")).unwrap();
        fs::write(root.join("check_x.py"), "def test_x(): pass\n").unwrap();
        fs::write(root.join("test_y.py"), "def test_y(): pass\n").unwrap();
        fs::write(root.join("env1/check_a.py"), "def test_a(): pass\n").unwrap();
        fs::write(root.join("env3/check_b.py"), "def test_b(): pass\n").unwrap();

        let keys: Vec<String> = discover_test_files(root, &[], &[])
            .expect("discover with python_files and char-class norecursedirs")
            .into_iter()
            .map(|t| t.key)
            .collect();
        assert_eq!(
            keys,
            vec!["check_x.py".to_string(), "env3/check_b.py".to_string()]
        );
    }

    #[test]
    fn conftest_ignore_rules_should_scope_to_conftest_dir_and_bypass_explicit_dir_pruning() {
        let mut rules = ConftestIgnoreRules::default();
        rules.push("tests", &["../other/test_x.py".to_string()], &[]);
        assert!(!rules.is_ignored("other/test_x.py"));
        assert!(!rules.is_ignored("tests/test_a.py"));

        let mut rules = ConftestIgnoreRules::default();
        rules.push("", &["ignored_dir".to_string()], &[]);
        assert!(rules.is_ignored("ignored_dir/test_x.py"));
        let initial_dirs: BTreeSet<String> = ["ignored_dir".to_string()].into_iter().collect();
        assert!(!rules.is_ignored_with_bypass("ignored_dir/test_x.py", &initial_dirs));
        assert!(rules.is_ignored_with_bypass("ignored_dir/test_x.py", &BTreeSet::new()));
    }

    #[test]
    fn discover_test_files_should_not_apply_collect_ignore_to_explicitly_passed_files() {
        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let root = tmp.path();
        fs::create_dir_all(root.join("tests")).unwrap();
        fs::write(
            root.join("tests/conftest.py"),
            "collect_ignore = [\"test_ig.py\"]\n",
        )
        .unwrap();
        fs::write(root.join("tests/test_ig.py"), "def test_ig(): pass\n").unwrap();
        fs::write(root.join("tests/test_ok.py"), "def test_ok(): pass\n").unwrap();

        let root_keys: Vec<String> = discover_test_files(root, &[], &[])
            .expect("discover root")
            .into_iter()
            .map(|t| t.key)
            .collect();
        assert_eq!(root_keys, vec!["tests/test_ok.py".to_string()]);

        let explicit_keys: Vec<String> =
            discover_test_files(root, &[PathBuf::from("tests/test_ig.py")], &[])
                .expect("discover explicit ignored file")
                .into_iter()
                .map(|t| t.key)
                .collect();
        assert_eq!(explicit_keys, vec!["tests/test_ig.py".to_string()]);

        // Explicit directory still applies its own conftest's file ignores.
        let dir_keys: Vec<String> = discover_test_files(root, &[PathBuf::from("tests")], &[])
            .expect("discover explicit dir")
            .into_iter()
            .map(|t| t.key)
            .collect();
        assert_eq!(dir_keys, vec!["tests/test_ok.py".to_string()]);
    }

    #[test]
    fn discover_test_files_should_skip_symlink_directory_cycles() {
        let dir = crate::process::TempDir::create().expect("create temp dir");
        let tests_dir = dir.path().join("tests");
        fs::create_dir_all(&tests_dir).unwrap();
        fs::write(tests_dir.join("test_ok.py"), "def test_ok(): pass\n").unwrap();

        let link_path = tests_dir.join("loop_to_root");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(dir.path(), &link_path).expect("create directory symlink");
        }
        #[cfg(windows)]
        {
            if std::os::windows::fs::symlink_dir(dir.path(), &link_path).is_err() {
                let status = std::process::Command::new("cmd")
                    .args([
                        "/C",
                        "mklink",
                        "/J",
                        &link_path.to_string_lossy(),
                        &dir.path().to_string_lossy(),
                    ])
                    .output()
                    .expect("run mklink /J");
                assert!(
                    status.status.success(),
                    "failed to create junction: {}",
                    String::from_utf8_lossy(&status.stderr)
                );
            }
        }

        let found = discover_test_files(dir.path(), &[], &[]).expect("discover without cycle");
        let keys: Vec<String> = found.into_iter().map(|t| t.key).collect();

        // Remove the directory link explicitly before Drop runs remove_dir_all.
        let _ = fs::remove_dir(&link_path);
        assert_eq!(keys, vec!["tests/test_ok.py".to_string()]);
    }

    #[test]
    fn discover_test_files_should_respect_ignored_dirs_and_norecursedirs_with_search_paths() {
        let dir = crate::process::TempDir::create().expect("create temp dir");
        fs::write(
            dir.path().join("pytest.ini"),
            "[pytest]\nnorecursedirs = .pytest_cache node_modules custom_skip\n",
        )
        .unwrap();
        fs::create_dir_all(dir.path().join("tests/__pycache__")).unwrap();
        fs::create_dir_all(dir.path().join("tests/.pytest_cache")).unwrap();
        fs::create_dir_all(dir.path().join("tests/node_modules")).unwrap();
        fs::create_dir_all(dir.path().join("tests/custom_skip")).unwrap();

        fs::write(
            dir.path().join("tests/test_real.py"),
            "def test_a(): pass\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("tests/__pycache__/test_cached.py"),
            "def test_b(): pass\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("tests/.pytest_cache/test_stale.py"),
            "def test_c(): pass\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("tests/node_modules/test_js.py"),
            "def test_d(): pass\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("tests/custom_skip/test_skip.py"),
            "def test_e(): pass\n",
        )
        .unwrap();

        let found = discover_test_files(dir.path(), &[PathBuf::from("tests")], &[])
            .expect("discover with explicit search_paths");
        let keys: Vec<String> = found.into_iter().map(|t| t.key).collect();

        assert_eq!(keys, vec!["tests/test_real.py".to_string()]);
    }

    #[test]
    fn discover_test_files_should_handle_non_utf8_python_files() {
        let dir = crate::process::TempDir::create().expect("create temp dir");
        fs::create_dir_all(dir.path().join("tests")).unwrap();
        fs::write(
            dir.path().join("tests/test_latin1.py"),
            b"# -*- coding: latin-1 -*-\nimport numpy\n# caf\xe9\ndef test_ok(): pass\n",
        )
        .unwrap();

        let found = discover_test_files(dir.path(), &[], &[]).expect("discover latin-1 file");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].key, "tests/test_latin1.py");
        assert!(found[0].affinity_imports.contains("numpy"));
    }

    #[test]
    fn discover_test_files_should_deduplicate_normalized_search_paths() {
        let dir = crate::process::TempDir::create().expect("create temp dir");
        fs::create_dir_all(dir.path().join("tests/sub")).unwrap();
        fs::write(dir.path().join("tests/test_a.py"), "def test_a(): pass\n").unwrap();

        let found = discover_test_files(
            dir.path(),
            &[
                PathBuf::from("tests/test_a.py"),
                PathBuf::from("./tests/test_a.py"),
                PathBuf::from("tests/sub/../test_a.py"),
                PathBuf::from("tests"),
            ],
            &[],
        )
        .expect("discover deduplicated paths");
        let keys: Vec<String> = found.into_iter().map(|t| t.key).collect();

        assert_eq!(keys, vec!["tests/test_a.py".to_string()]);
    }

    #[test]
    fn discover_test_files_should_error_on_missing_search_path() {
        let dir = crate::process::TempDir::create().expect("create temp dir");
        let err = discover_test_files(dir.path(), &[PathBuf::from("tests/nonexistent.py")], &[])
            .expect_err("missing search path should fail");
        assert!(
            err.contains("search path does not exist"),
            "unexpected error message: {err}"
        );
    }

    #[test]
    fn analyze_test_file_for_splitting_should_extract_functions_async_and_class_methods() {
        let src = r#"
import pytest

@pytest.mark.parametrize("x", [1, 2, 3])
def test_param(x):
    assert x > 0

async def test_async_case():
    assert True

class TestMath:
    def helper(self):
        return 1

    def test_add(self):
        def test_nested_ignored():
            pass
        assert True

    async def test_sub(self):
        assert True

class HelperClass:
    def test_not_collected(self):
        pass
"#;
        let (nodes, safe) = analyze_test_file_for_splitting(src, "tests/test_sample.py", false);
        assert!(safe);
        let expected: BTreeSet<String> = [
            "tests/test_sample.py::test_param",
            "tests/test_sample.py::test_async_case",
            "tests/test_sample.py::TestMath::test_add",
            "tests/test_sample.py::TestMath::test_sub",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        assert_eq!(nodes, expected);
    }

    #[test]
    fn analyze_test_file_for_splitting_should_disable_split_for_scoped_fixtures_and_hooks() {
        let module_fixture = r#"
import pytest

@pytest.fixture(scope="module")
def shared_db():
    return object()

def test_one(shared_db): pass
def test_two(shared_db): pass
"#;
        assert!(!analyze_test_file_for_splitting(module_fixture, "tests/t.py", false).1);

        let class_fixture = "@pytest.fixture(scope='class')\ndef cls_fix(): pass\ndef test_a(): pass\ndef test_b(): pass\n";
        assert!(!analyze_test_file_for_splitting(class_fixture, "tests/t.py", false).1);

        let session_fixture = "@pytest.fixture(scope = \"session\")\ndef sess_fix(): pass\ndef test_a(): pass\ndef test_b(): pass\n";
        assert!(!analyze_test_file_for_splitting(session_fixture, "tests/t.py", false).1);

        let setup_module = "def setup_module(): pass\ndef test_a(): pass\ndef test_b(): pass\n";
        assert!(!analyze_test_file_for_splitting(setup_module, "tests/t.py", false).1);

        let func_fixture = "@pytest.fixture(scope=\"function\")\ndef f(): pass\ndef test_a(): pass\ndef test_b(): pass\n";
        assert!(analyze_test_file_for_splitting(func_fixture, "tests/t.py", false).1);
    }

    #[test]
    fn analyze_test_file_for_splitting_should_ignore_scope_strings_in_comments_and_docstrings() {
        let src = r#"
"""
Example: @pytest.fixture(scope="module")
"""
# scope="session"
msg = 'scope="class"'

def test_a():
    assert msg

def test_b():
    assert True
"#;
        let (nodes, safe) = analyze_test_file_for_splitting(src, "tests/test_doc.py", false);
        assert!(safe);
        assert_eq!(nodes.len(), 2);
    }

    #[test]
    fn analyze_test_file_for_splitting_should_disable_split_for_serial_and_custom_base_classes() {
        let simple = "def test_a(): pass\ndef test_b(): pass\n";
        assert!(!analyze_test_file_for_splitting(simple, "tests/t.py", true).1);

        let inherited = "class TestSub(BaseTestMixin):\n    def test_a(self): pass\n    def test_b(self): pass\n";
        assert!(!analyze_test_file_for_splitting(inherited, "tests/t.py", false).1);

        let unittest_ok = "class TestUnit(unittest.TestCase):\n    def test_a(self): pass\n    def test_b(self): pass\n";
        assert!(analyze_test_file_for_splitting(unittest_ok, "tests/t.py", false).1);
    }

    #[test]
    fn has_non_function_fixture_scope_should_handle_non_ascii_identifiers_without_panicking() {
        let safe_non_ascii = r#"
# mentions scope in a comment
π = 3.14
caféscope = "module"

def test_café():
    assert π > 3

def test_naïve():
    assert caféscope == "module"
"#;
        assert!(!has_non_function_fixture_scope(safe_non_ascii));
        assert!(analyze_test_file_for_splitting(safe_non_ascii, "tests/test_utf8.py", false).1);

        let scoped_non_ascii = r#"
π = 3.14

@pytest.fixture(scope="module")
def shared_café():
    return π

def test_café(shared_café):
    assert shared_café > 3
"#;
        assert!(has_non_function_fixture_scope(scoped_non_ascii));
        assert!(!analyze_test_file_for_splitting(scoped_non_ascii, "tests/test_utf8.py", false).1);
    }

    #[test]
    fn discover_test_files_should_disable_split_for_scoped_ancestor_conftest() {
        let dir = crate::process::TempDir::create().expect("create temp dir");
        let root = dir.path();

        fs::create_dir_all(root.join("tests/scoped/nested")).unwrap();
        fs::create_dir_all(root.join("tests/session_only")).unwrap();
        fs::create_dir_all(root.join("tests/func_only")).unwrap();

        fs::write(
            root.join("tests/scoped/conftest.py"),
            "import pytest\n@pytest.fixture(scope=\"module\")\ndef shared(): return 1\n",
        )
        .unwrap();
        fs::write(
            root.join("tests/scoped/nested/conftest.py"),
            "import pytest\n@pytest.fixture(scope=\"function\")\ndef local(): return 2\n",
        )
        .unwrap();
        fs::write(
            root.join("tests/scoped/nested/test_blocked.py"),
            "def test_a(): pass\ndef test_b(): pass\n",
        )
        .unwrap();
        fs::write(
            root.join("tests/session_only/conftest.py"),
            "import pytest\n@pytest.fixture(scope=\"session\")\ndef sess(): return 3\n",
        )
        .unwrap();
        fs::write(
            root.join("tests/session_only/test_splittable.py"),
            "def test_a(): pass\ndef test_b(): pass\n",
        )
        .unwrap();
        fs::write(
            root.join("tests/func_only/conftest.py"),
            "import pytest\n@pytest.fixture\ndef helper(): return 4\n",
        )
        .unwrap();
        fs::write(
            root.join("tests/func_only/test_splittable.py"),
            "def test_a(): pass\ndef test_b(): pass\n",
        )
        .unwrap();

        let tests = discover_test_files_with_config(root, &[], &[], &PytestConfig::default())
            .expect("discover tests");
        let by_key: BTreeMap<&str, bool> = tests
            .iter()
            .map(|t| (t.key.as_str(), t.split_safe))
            .collect();

        assert_eq!(
            by_key.get("tests/scoped/nested/test_blocked.py"),
            Some(&false)
        );
        assert_eq!(
            by_key.get("tests/session_only/test_splittable.py"),
            Some(&true)
        );
        assert_eq!(
            by_key.get("tests/func_only/test_splittable.py"),
            Some(&true)
        );

        // Explicit subdirectory search path must still inspect ancestor conftest.py.
        let sub_tests = discover_test_files_with_config(
            root,
            &[root.join("tests/scoped/nested")],
            &[],
            &PytestConfig::default(),
        )
        .expect("discover nested tests");
        assert_eq!(sub_tests.len(), 1);
        assert!(!sub_tests[0].split_safe);
    }

    #[test]
    fn has_conftest_split_blocking_scope_should_allow_session_and_block_module_class_package() {
        assert!(!has_conftest_split_blocking_scope(
            "@pytest.fixture(scope='session')\ndef db(): pass\n"
        ));
        assert!(!has_conftest_split_blocking_scope(
            "@pytest.fixture(scope='function')\ndef tmp(): pass\n"
        ));
        assert!(has_conftest_split_blocking_scope(
            "@pytest.fixture(scope='module')\ndef mod(): pass\n"
        ));
        assert!(has_conftest_split_blocking_scope(
            "@pytest.fixture(scope=\"class\")\ndef cls(): pass\n"
        ));
        assert!(has_conftest_split_blocking_scope(
            "@pytest.fixture(scope=\"package\")\ndef pkg(): pass\n"
        ));
        assert!(!has_conftest_split_blocking_scope(
            "# scope='module'\n\"\"\"scope='package'\"\"\"\n"
        ));
    }

    #[test]
    fn parse_python_ident_and_class_header_should_preserve_unicode_names_and_bases() {
        assert_eq!(parse_python_ident("test_café():"), Some("test_café"));
        assert_eq!(
            parse_class_header("TestCafé(CustomMixin):"),
            Some(("TestCafé", "CustomMixin"))
        );

        let src = r#"
def test_café():
    pass

class TestCafé(CustomMixin):
    def test_über(self):
        pass
"#;
        let (nodes, split_safe) = analyze_test_file_for_splitting(src, "test_utf8.py", false);
        assert!(!split_safe, "custom base class must block splitting");
        assert!(nodes.contains("test_utf8.py::test_café"));
        assert!(nodes.contains("test_utf8.py::TestCafé::test_über"));
    }

    #[test]
    fn parse_conftest_collect_ignores_should_handle_literals_and_skip_dynamic_cases() {
        let src = r#"
"""Docstring mentioning collect_ignore = ['not_real.py']"""
# collect_ignore = ["commented.py"]
collect_ignore: list[str] = [
    "test_ig_1.py",  # ignored file
    'sub/test_ig_2.py',
]
collect_ignore += ["ignored_dir"]
collect_ignore.append("test_extra.py")
collect_ignore_glob = ["*_slow.py", r"legacy/*"]
"#;
        let (ignore, ignore_glob) = parse_conftest_collect_ignores(src);
        assert_eq!(
            ignore,
            vec![
                "test_ig_1.py",
                "sub/test_ig_2.py",
                "ignored_dir",
                "test_extra.py"
            ]
        );
        assert_eq!(ignore_glob, vec!["*_slow.py", "legacy/*"]);

        // Conditional assignment (with or without prior top-level assignment) is conservative.
        let conditional_only = r#"
if sys.platform == "win32":
    collect_ignore = ["test_posix.py"]
"#;
        assert!(parse_conftest_collect_ignores(conditional_only)
            .0
            .is_empty());

        let conditional_overwrite = r#"
collect_ignore = ["test_ig_1.py"]
if sys.platform == "win32":
    collect_ignore = ["test_posix.py"]
"#;
        assert!(parse_conftest_collect_ignores(conditional_overwrite)
            .0
            .is_empty());

        // Dynamic/tainted assignment must not produce stale static exclusions.
        let dynamic_src = r#"
collect_ignore = ["test_a.py"]
collect_ignore = [get_ignored()]
"#;
        assert!(parse_conftest_collect_ignores(dynamic_src).0.is_empty());

        let conditional_remove = r#"
collect_ignore = ["test_a.py"]
if keep_a:
    collect_ignore.remove("test_a.py")
"#;
        assert!(parse_conftest_collect_ignores(conditional_remove)
            .0
            .is_empty());

        let mut rules = ConftestIgnoreRules::default();
        rules.push("tests", &ignore, &ignore_glob);
        assert!(rules.is_ignored("tests/test_ig_1.py"));
        assert!(rules.is_ignored("tests/sub/test_ig_2.py"));
        assert!(rules.is_ignored("tests/ignored_dir/nested/test_x.py"));
        assert!(rules.is_ignored("tests/test_extra.py"));
        assert!(rules.is_ignored("tests/unit/test_db_slow.py"));
        assert!(rules.is_ignored("tests/legacy/test_old.py"));
        assert!(!rules.is_ignored("tests/test_real.py"));
        assert!(!rules.is_ignored("other/test_ig_1.py"));
    }

    #[test]
    fn discover_test_files_should_exclude_conftest_collect_ignore_files() {
        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let root = tmp.path();
        fs::create_dir_all(root.join("tests/ignored_sub")).unwrap();
        fs::write(
            root.join("tests/conftest.py"),
            "collect_ignore = [\"test_ig.py\", \"ignored_sub\"]\ncollect_ignore_glob = [\"*_skip.py\"]\n",
        )
        .unwrap();
        fs::write(
            root.join("tests/test_ig.py"),
            "def test_a(): assert False\n",
        )
        .unwrap();
        fs::write(
            root.join("tests/ignored_sub/test_nested.py"),
            "def test_b(): assert False\n",
        )
        .unwrap();
        fs::write(
            root.join("tests/test_auto_skip.py"),
            "def test_c(): assert False\n",
        )
        .unwrap();
        fs::write(root.join("tests/test_real.py"), "def test_ok(): pass\n").unwrap();

        let tests = discover_test_files_with_config(root, &[], &[], &PytestConfig::default())
            .expect("discover tests");
        let keys: Vec<&str> = tests.iter().map(|t| t.key.as_str()).collect();
        assert_eq!(keys, vec!["tests/test_real.py"]);
    }

    #[test]
    fn analyze_python_source_should_match_individual_analyzers_in_single_pass() {
        let src = r#"
import numpy as np
from pkg.sub import helper

@pytest.fixture(scope="module")
def db():
    return object()

def test_one(db):
    assert np is not None

class TestGroup:
    def test_two(self):
        assert helper()
"#;
        let analyzed = analyze_python_source(src, "tests/test_single.py", false);
        assert_eq!(
            analyzed.import_targets,
            crate::imports::extract_import_targets(src, "tests/test_single.py")
        );
        assert_eq!(analyzed.is_serial, has_serial_marker(src));
        let (nodes, safe) =
            analyze_test_file_for_splitting(src, "tests/test_single.py", analyzed.is_serial);
        assert_eq!(analyzed.test_nodes, nodes);
        assert_eq!(analyzed.split_safe, safe);
        assert!(!analyzed.split_safe);
        assert_eq!(analyzed.test_nodes.len(), 2);

        let serial_src = "import pandas\n@pytest.mark.serial\ndef test_s(): pass\n";
        let serial_analyzed = analyze_python_source(serial_src, "tests/test_s.py", false);
        assert!(serial_analyzed.is_serial);
        assert!(!serial_analyzed.split_safe);
        assert!(serial_analyzed.test_nodes.is_empty());
        assert!(serial_analyzed.import_targets.contains("pandas"));
    }

    #[test]
    fn map_maybe_parallel_should_preserve_order_below_and_above_threshold() {
        let small: Vec<usize> = (0..5).collect();
        assert_eq!(
            map_maybe_parallel(&small, PARALLEL_READ_THRESHOLD, |x| x * 2),
            vec![0, 2, 4, 6, 8]
        );

        let large: Vec<usize> = (0..64).collect();
        let expected: Vec<usize> = large.iter().map(|x| x * 3 + 1).collect();
        assert_eq!(
            map_maybe_parallel(&large, PARALLEL_READ_THRESHOLD, |x| x * 3 + 1),
            expected
        );
    }

    #[test]
    fn discover_test_files_should_propagate_transitive_third_party_imports() {
        let guard = crate::process::TempDir::create().expect("create temp dir");
        let root = guard.path();
        fs::create_dir_all(root.join("bizapp")).unwrap();
        fs::create_dir_all(root.join("tests")).unwrap();
        fs::create_dir_all(root.join("src/srclib")).unwrap();

        fs::write(root.join("bizapp/__init__.py"), "import pandas\n").unwrap();
        fs::write(
            root.join("bizapp/excel_verifier.py"),
            "from . import helper\n",
        )
        .unwrap();
        fs::write(root.join("bizapp/helper.py"), "import openpyxl\n").unwrap();
        fs::write(root.join("bizapp/rules.py"), "import math\n").unwrap();
        fs::write(root.join("src/srclib/__init__.py"), "").unwrap();
        fs::write(root.join("src/srclib/db.py"), "import sqlalchemy\n").unwrap();

        fs::write(
            root.join("tests/test_ref.py"),
            "from bizapp.excel_verifier import diff_workbooks\ndef test_r(): pass\n",
        )
        .unwrap();
        fs::write(
            root.join("tests/test_rules.py"),
            "from bizapp.rules import calc\ndef test_u(): pass\n",
        )
        .unwrap();
        fs::write(
            root.join("tests/test_src.py"),
            "from srclib.db import connect\ndef test_s(): pass\n",
        )
        .unwrap();

        let tests = discover_test_files_with_config(root, &[], &[], &PytestConfig::default())
            .expect("discover tests");
        let by_key: BTreeMap<&str, &BTreeSet<String>> = tests
            .iter()
            .map(|t| (t.key.as_str(), &t.affinity_imports))
            .collect();

        let ref_aff = by_key["tests/test_ref.py"];
        assert!(ref_aff.contains("openpyxl"));
        assert!(!ref_aff.contains("pandas"));

        let rules_aff = by_key["tests/test_rules.py"];
        assert!(!rules_aff.contains("openpyxl"));
        assert!(!rules_aff.contains("pandas"));

        let src_aff = by_key["tests/test_src.py"];
        assert!(src_aff.contains("sqlalchemy"));
    }

    #[test]
    fn prewarm_transitive_local_modules_should_match_serial_expansion_across_parallel_bfs_levels() {
        let guard = crate::process::TempDir::create().expect("create temp dir");
        let root = guard.path();
        // 24 direct modules each chaining through 2 more hops to 72 local files, so the
        // BFS level batches cross PARALLEL_READ_THRESHOLD (16) and run on worker threads.
        fs::create_dir_all(root.join("pkg")).unwrap();
        for i in 0..24 {
            let direct = format!("pkg.d{i}");
            let mid = format!("pkg.m{i}");
            let leaf = format!("pkg.l{i}");
            fs::write(root.join(format!("pkg/d{i}.py")), format!("import {mid}\n")).unwrap();
            fs::write(
                root.join(format!("pkg/m{i}.py")),
                format!("import {leaf}\n"),
            )
            .unwrap();
            fs::write(
                root.join(format!("pkg/l{i}.py")),
                format!("import heavy_{i}\nfrom pkg import shared\n"),
            )
            .unwrap();
            let _ = (direct, leaf);
        }
        fs::write(root.join("pkg/__init__.py"), "import shared_top\n").unwrap();

        fs::create_dir_all(root.join("tests")).unwrap();
        for i in 0..24 {
            fs::write(
                root.join(format!("tests/test_{i}.py")),
                format!("import pkg.d{i}\ndef test_{i}(): pass\n"),
            )
            .unwrap();
        }

        // Serial oracle expansion using a fresh resolver with no prewarm.
        let seeds: Vec<BTreeSet<String>> = (0..24)
            .map(|i| BTreeSet::from([format!("pkg.d{i}")]))
            .collect();
        let mut serial_resolver = LocalModuleResolver::new(root, &[]);
        let serial_results: Vec<(BTreeSet<String>, BTreeSet<String>)> = seeds
            .iter()
            .map(|seed| {
                expand_affinity_and_gui_imports(seed, |target| serial_resolver.lookup(target))
            })
            .collect();

        let norecursedirs: Vec<String> = Vec::new();
        let mut prewarm_resolver = LocalModuleResolver::new(root, &norecursedirs);
        let seed_sets: Vec<BTreeSet<String>> = seeds;
        let seed_refs: Vec<&BTreeSet<String>> = seed_sets.iter().collect();
        prewarm_transitive_local_modules(&mut prewarm_resolver, &seed_refs);
        let parallel_results: Vec<(BTreeSet<String>, BTreeSet<String>)> = seed_sets
            .iter()
            .map(|seed| {
                expand_affinity_and_gui_imports(seed, |target| prewarm_resolver.lookup(target))
            })
            .collect();

        assert_eq!(parallel_results, serial_results);
        for (i, (affinity, gui)) in parallel_results.iter().enumerate() {
            assert!(
                affinity.contains(&format!("heavy_{i}")),
                "missing transitive third-party import for {i}: {affinity:?}"
            );
            assert!(!affinity.contains(&format!("heavy_{}", (i + 1) % 24)));
            assert!(gui.is_empty());
        }
    }

    #[test]
    fn local_module_resolver_should_respect_norecursedirs_and_probe_directly() {
        let guard = crate::process::TempDir::create().expect("create temp dir");
        let root = guard.path();
        fs::create_dir_all(root.join("ignored_pkg")).unwrap();
        fs::create_dir_all(root.join("pkg/sub_ignored")).unwrap();
        fs::create_dir_all(root.join("pkg/valid")).unwrap();
        fs::create_dir_all(root.join("src")).unwrap();

        fs::write(root.join("ignored_pkg/__init__.py"), "import polars\n").unwrap();
        fs::write(root.join("pkg/sub_ignored/mod.py"), "import duckdb\n").unwrap();
        fs::write(root.join("pkg/valid/mod.py"), "import openpyxl\n").unwrap();
        fs::write(root.join("shadow.py"), "import pandas\n").unwrap();
        fs::write(root.join("src/shadow.py"), "import numpy\n").unwrap();

        let norecursedirs = vec!["ignored_pkg".to_string(), "sub_ignored".to_string()];
        let mut resolver = LocalModuleResolver::new(root, &norecursedirs);

        assert!(resolver.lookup("ignored_pkg").is_none());
        assert!(resolver.lookup("pkg.sub_ignored.mod").is_none());
        let valid = resolver.lookup("pkg.valid.mod").expect("valid module");
        assert!(valid.contains("openpyxl"));

        // Non-module symbol returns None and caches miss.
        assert!(resolver.lookup("pkg.valid.mod.some_func").is_none());
        assert!(resolver.is_cached("pkg.valid.mod.some_func"));
        // Probing a symbol under a `.py` file never inserts a dir_cache entry for `pkg/valid/mod`.
        assert!(!resolver.dir_cache.contains_key("pkg/valid/mod"));
        assert!(resolver.dir_cache.contains_key("pkg/valid"));

        // Root module takes precedence over src/ module of the same name.
        let shadow = resolver.lookup("shadow").expect("shadow module");
        assert!(shadow.contains("pandas"));
        assert!(!shadow.contains("numpy"));
    }

    #[test]
    fn analyze_python_test_metadata_should_skip_import_extraction_and_keep_metadata() {
        let src = "\
import pandas
import openpyxl

def test_one():
    pass

def test_two():
    pass
";
        let meta = analyze_python_test_metadata(src, "tests/test_meta.py", false);
        assert!(meta.import_targets.is_empty());
        assert!(!meta.is_serial);
        assert!(meta.split_safe);
        assert_eq!(meta.test_nodes.len(), 2);
    }

    #[test]
    fn discover_test_files_should_skip_dot_dirs_by_default_and_allow_explicit_targeting() {
        let guard = crate::process::TempDir::create().expect("create temp dir");
        let root = guard.path();
        fs::create_dir_all(root.join("tests")).unwrap();
        fs::create_dir_all(root.join(".claude/worktrees/feat")).unwrap();
        fs::create_dir_all(root.join(".worktrees/other")).unwrap();
        fs::write(root.join("tests/test_main.py"), "def test_ok(): pass\n").unwrap();
        fs::write(
            root.join(".claude/worktrees/feat/test_stale.py"),
            "def test_stale(): pass\n",
        )
        .unwrap();
        fs::write(
            root.join(".worktrees/other/test_other.py"),
            "def test_other(): pass\n",
        )
        .unwrap();

        let keys: Vec<String> = discover_test_files(root, &[], &[])
            .expect("discover from root")
            .into_iter()
            .map(|t| t.key)
            .collect();
        assert_eq!(keys, vec!["tests/test_main.py".to_string()]);

        // Explicitly targeting a hidden worktree directory still works.
        let targeted: Vec<String> =
            discover_test_files(root, &[PathBuf::from(".claude/worktrees/feat")], &[])
                .expect("discover explicit hidden worktree")
                .into_iter()
                .map(|t| t.key)
                .collect();
        assert_eq!(
            targeted,
            vec![".claude/worktrees/feat/test_stale.py".to_string()]
        );
    }

    #[test]
    fn discover_test_files_should_honor_config_and_cli_norecursedirs_overrides() {
        let guard = crate::process::TempDir::create().expect("create temp dir");
        let root = guard.path();
        fs::write(
            root.join("pytest.ini"),
            "[pytest]\nnorecursedirs = custom_skip\n",
        )
        .unwrap();
        fs::create_dir_all(root.join(".hidden")).unwrap();
        fs::create_dir_all(root.join("worktrees/feat")).unwrap();
        fs::create_dir_all(root.join("custom_skip")).unwrap();
        fs::write(root.join("test_root.py"), "def test_r(): pass\n").unwrap();
        fs::write(root.join(".hidden/test_h.py"), "def test_h(): pass\n").unwrap();
        fs::write(
            root.join("worktrees/feat/test_wt.py"),
            "def test_wt(): pass\n",
        )
        .unwrap();
        fs::write(root.join("custom_skip/test_cs.py"), "def test_cs(): pass\n").unwrap();

        // Explicit pytest.ini norecursedirs without `.*` replaces defaults, matching pytest.
        let from_ini: Vec<String> = discover_test_files(root, &[], &[])
            .expect("discover with pytest.ini override")
            .into_iter()
            .map(|t| t.key)
            .collect();
        assert_eq!(
            from_ini,
            vec![
                ".hidden/test_h.py".to_string(),
                "test_root.py".to_string(),
                "worktrees/feat/test_wt.py".to_string(),
            ]
        );

        // CLI override replaces pytest.ini norecursedirs.
        let cli = vec![".*".to_string(), "worktrees".to_string()];
        let from_cli: Vec<String> =
            discover_test_files_with_cached_pyproject(root, &[], &[], None, Some(&cli))
                .expect("discover with CLI override")
                .into_iter()
                .map(|t| t.key)
                .collect();
        assert_eq!(
            from_cli,
            vec![
                "custom_skip/test_cs.py".to_string(),
                "test_root.py".to_string(),
            ]
        );
    }

    #[test]
    fn collect_ignore_dynamic_conditional_append_and_item_mutations_should_taint() {
        let dynamic_append = r#"
collect_ignore = ["test_a.py"]
collect_ignore.append(name)
"#;
        assert!(parse_conftest_collect_ignores(dynamic_append).0.is_empty());

        let conditional_append = r#"
collect_ignore = ["test_a.py"]
if True:
    collect_ignore.append("test_b.py")
"#;
        assert!(parse_conftest_collect_ignores(conditional_append)
            .0
            .is_empty());

        let conditional_inline =
            "collect_ignore = ['test_a.py']\nif True: collect_ignore.append('test_b.py')\n";
        assert!(parse_conftest_collect_ignores(conditional_inline)
            .0
            .is_empty());

        let del_item = "collect_ignore = ['test_a.py']\ndel collect_ignore[0]\n";
        assert!(parse_conftest_collect_ignores(del_item).0.is_empty());

        let assign_item = "collect_ignore = ['test_a.py']\ncollect_ignore[0] = 'test_b.py'\n";
        assert!(parse_conftest_collect_ignores(assign_item).0.is_empty());

        let non_literal_iadd =
            "collect_ignore = ['test_a.py']\nEXTRA = ['test_b.py']\ncollect_ignore += EXTRA\n";
        assert!(parse_conftest_collect_ignores(non_literal_iadd)
            .0
            .is_empty());
    }

    #[test]
    fn collect_ignore_function_local_reassignment_should_not_clear_module_list() {
        let src = r#"
collect_ignore = ["test_a.py"]
def helper():
    collect_ignore = ["local"]
"#;
        let (ignore, _) = parse_conftest_collect_ignores(src);
        assert_eq!(ignore, vec!["test_a.py".to_string()]);

        let with_global = r#"
collect_ignore = ["test_a.py"]
def helper():
    global collect_ignore
    collect_ignore = ["local"]
"#;
        assert!(parse_conftest_collect_ignores(with_global).0.is_empty());
    }

    #[test]
    fn fixture_scope_should_detect_triple_quoted_scope_strings() {
        let single_line = "@pytest.fixture(scope=\"\"\"module\"\"\" )\ndef db(): pass\ndef test_a(): pass\ndef test_b(): pass\n";
        assert!(!analyze_test_file_for_splitting(single_line, "tests/t.py", false).1);
        assert!(has_conftest_split_blocking_scope(single_line));

        let multiline = "@pytest.fixture(\n    scope=\"\"\"class\"\"\"\n)\ndef db(): pass\n";
        assert!(has_conftest_split_blocking_scope(multiline));

        // Triple-quoted docstrings mentioning scope remain ignored.
        let docstring = "\"\"\"\nExample: @pytest.fixture(scope=\"\"\"module\"\"\")\n\"\"\"\ndef test_a(): pass\ndef test_b(): pass\n";
        assert!(analyze_test_file_for_splitting(docstring, "tests/t.py", false).1);
    }

    #[test]
    fn serial_marker_should_detect_aliased_pytest_and_mark_imports() {
        assert!(has_serial_marker(
            "from pytest import mark\n@mark.serial\ndef test_a(): pass\n"
        ));
        assert!(has_serial_marker(
            "import pytest as pt\n@pytestmark_marker\n"
                .replace("@pytestmark_marker", "@pt.mark.serial")
                .as_str()
        ));
        assert!(has_serial_marker(
            "from pytest import mark as m\n@m.serial\ndef test_a(): pass\n"
        ));
        assert!(!has_serial_marker(
            "from pytest import mark\n@mark.serializer\ndef test_a(): pass\n"
        ));
    }

    #[test]
    fn split_analyzer_should_recognize_pytest_default_test_prefix_and_multiline_class_bases() {
        let src = "def testfoo(): pass\ndef test_bar(): pass\nclass Tests:\n    def testmethod(self): pass\n";
        let (nodes, safe) = analyze_test_file_for_splitting(src, "tests/test_p.py", false);
        assert!(safe);
        assert!(nodes.contains("tests/test_p.py::testfoo"));
        assert!(nodes.contains("tests/test_p.py::test_bar"));
        assert!(nodes.contains("tests/test_p.py::Tests::testmethod"));

        let multiline_bases = "class TestExample(\n    BaseMixin,\n):\n    def test_a(self): pass\n    def test_b(self): pass\n";
        let (_, safe) = analyze_test_file_for_splitting(multiline_bases, "tests/test_p.py", false);
        assert!(!safe);
    }

    #[test]
    fn discover_should_support_positional_node_ids_and_reject_outside_root_paths() {
        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let root = tmp.path().join("proj");
        fs::create_dir_all(root.join("tests")).unwrap();
        fs::write(root.join("tests/test_a.py"), "def test_ok(): pass\n").unwrap();
        fs::write(root.join("tests/test_b.py"), "def test_other(): pass\n").unwrap();

        let target = root.join("tests/test_a.py::test_ok");
        let tests = discover_test_files_with_config(
            &root,
            std::slice::from_ref(&target),
            &[],
            &PytestConfig::default(),
        )
        .expect("discover node target");
        assert_eq!(tests.len(), 1);
        assert_eq!(tests[0].key, "tests/test_a.py::test_ok");
        assert!(!tests[0].split_safe);

        let outside = tmp.path().join("outside.py");
        fs::write(&outside, "def test_x(): pass\n").unwrap();
        let err = discover_test_files_with_config(
            &root,
            std::slice::from_ref(&outside),
            &[],
            &PytestConfig::default(),
        )
        .expect_err("outside-root path should error");
        assert!(err.contains("outside --root"), "unexpected error: {err}");
        let escaped = root.join("tests/../../outside.py");
        let err = discover_test_files_with_config(
            &root,
            std::slice::from_ref(&escaped),
            &[],
            &PytestConfig::default(),
        )
        .expect_err("escaped path should error");
        assert!(err.contains("outside --root"), "unexpected error: {err}");
    }

    #[cfg(unix)]
    #[test]
    fn discover_should_accept_absolute_target_through_symlinked_root_alias() {
        use std::os::unix::fs::symlink;

        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let root = tmp.path().join("real-proj");
        fs::create_dir_all(root.join("tests")).unwrap();
        fs::write(root.join("tests/test_a.py"), "def test_ok(): pass\n").unwrap();
        let alias = tmp.path().join("alias-proj");
        symlink(&root, &alias).unwrap();

        let alias_target = alias.join("tests/test_a.py");
        assert!(path_is_within_root(&root, &alias_target));

        let tests = discover_test_files_with_config(
            &root,
            std::slice::from_ref(&alias_target),
            &[],
            &PytestConfig::default(),
        )
        .expect("discover via symlinked root alias");
        assert_eq!(tests.len(), 1);
        assert_eq!(tests[0].key, "tests/test_a.py");

        let reverse_alias = discover_test_files_with_config(
            &alias,
            &[root.join("tests/test_a.py")],
            &[],
            &PytestConfig::default(),
        )
        .expect("discover with symlinked root and real target");
        assert_eq!(reverse_alias.len(), 1);
        assert_eq!(reverse_alias[0].key, "tests/test_a.py");
    }

    #[test]
    fn discover_should_propagate_ancestor_conftest_gui_imports() {
        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let root = tmp.path();
        fs::create_dir_all(root.join("tests")).unwrap();
        fs::write(
            root.join("tests/conftest.py"),
            "import pytest\nimport PySide6\n@pytest.fixture\ndef qapp():\n    return PySide6\n",
        )
        .unwrap();
        fs::write(root.join("tests/test_a.py"), "def test_a(qapp): pass\n").unwrap();
        fs::write(root.join("tests/test_b.py"), "def test_b(qapp): pass\n").unwrap();

        let tests = discover_test_files_with_config(root, &[], &[], &PytestConfig::default())
            .expect("discover tests");
        assert_eq!(tests.len(), 2);
        for test in &tests {
            assert!(
                test.gui_imports.contains("PySide6"),
                "{:?}",
                test.gui_imports
            );
        }
    }
}
