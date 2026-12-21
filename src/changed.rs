use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::discovery::{
    analyze_conftest, analyze_python_test_metadata, discover_test_files_with_config,
    find_nearest_conftest, has_ancestor_in, is_test_filename, map_maybe_parallel,
    normalize_rel_path, read_python_source, resolve_walk_roots, walk_files, wildcard_match,
    ConftestIgnoreRules, TestFile, PARALLEL_READ_THRESHOLD,
};
use crate::imports::{expand_affinity_and_gui_imports, extract_import_targets, ModulePath};
use crate::pytest_config::load_pytest_config_with_cached_pyproject;

/// Root-level config/fixture files whose modification conservatively triggers all tests.
const FULL_RUN_TRIGGERS: &[&str] = &[
    "pyproject.toml",
    "pytest.ini",
    "tox.ini",
    "setup.cfg",
    "conftest.py",
];

/// String interner mapping normalized relative file keys to compact `usize` IDs.
#[derive(Default)]
struct FileInterner {
    keys: Vec<String>,
    key_to_id: HashMap<String, usize>,
}

impl FileInterner {
    fn intern(&mut self, key: String) -> usize {
        if let Some(&id) = self.key_to_id.get(&key) {
            return id;
        }
        let id = self.keys.len();
        self.key_to_id.insert(key.clone(), id);
        self.keys.push(key);
        id
    }

    fn key(&self, id: usize) -> &str {
        &self.keys[id]
    }
}

/// Discover test files affected by changed files in Git in a single repository scan.
///
/// Collects Git changes *before* walking the repo so clean trees return immediately
/// with zero file reads. Otherwise loads `PytestConfig` once and combines test discovery
/// with reverse-import-graph construction so every `.py` file is read and parsed at most once.
#[cfg(test)]
pub fn discover_changed_tests(
    root: &Path,
    search_paths: &[PathBuf],
    serial_patterns: &[String],
    base_ref: Option<&str>,
    cache_file: &Path,
) -> Result<Vec<TestFile>, String> {
    discover_changed_tests_with_cached_pyproject(
        root,
        search_paths,
        serial_patterns,
        base_ref,
        cache_file,
        None,
    )
}

/// Discover test files affected by changed files in Git, reusing `cached_pyproject`
/// when `pyproject.toml` was already read while loading `[tool.fast-pytest]`.
pub fn discover_changed_tests_with_cached_pyproject(
    root: &Path,
    search_paths: &[PathBuf],
    serial_patterns: &[String],
    base_ref: Option<&str>,
    cache_file: &Path,
    cached_pyproject: Option<&str>,
) -> Result<Vec<TestFile>, String> {
    let ignored_cache_key = cache_file
        .strip_prefix(root)
        .ok()
        .map(normalize_rel_path)
        .filter(|s| !s.is_empty());

    let changed_files = collect_git_changed_files(root, base_ref, ignored_cache_key.as_deref())?;
    if changed_files.is_empty() {
        return Ok(Vec::new());
    }

    let pytest_cfg = load_pytest_config_with_cached_pyproject(root, cached_pyproject);

    if changed_files
        .iter()
        .any(|f| FULL_RUN_TRIGGERS.contains(&f.as_str()))
    {
        return discover_test_files_with_config(root, search_paths, serial_patterns, &pytest_cfg);
    }

    let roots_to_walk = resolve_walk_roots(root, search_paths, &pytest_cfg)?;
    let mut explicit_file_keys: HashSet<String> = HashSet::new();
    let mut dir_prefixes: Vec<String> = Vec::new();
    let mut walk_all_dirs = false;
    for r in &roots_to_walk {
        let rel = r.strip_prefix(root).unwrap_or(r);
        let norm = normalize_rel_path(rel);
        if r.is_file() {
            explicit_file_keys.insert(norm);
        } else if norm.is_empty() {
            walk_all_dirs = true;
        } else {
            dir_prefixes.push(format!("{norm}/"));
        }
    }

    struct PyCandidate {
        key: String,
        path: PathBuf,
        is_test_in_scope: bool,
    }

    let mut interner = FileInterner::default();
    let mut target_to_importers: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut conftest_dirs: BTreeSet<String> = BTreeSet::new();
    let mut conftest_paths: HashMap<String, PathBuf> = HashMap::new();
    let mut candidates: Vec<PyCandidate> = Vec::new();

    let mut unique_exts: Vec<String> = Vec::new();
    let mut ext_to_idx: HashMap<String, usize> = HashMap::new();
    let mut changed_data_files: Vec<ChangedDataFile> = Vec::new();
    for f in &changed_files {
        if let Some(mut df) = ChangedDataFile::from_changed_path(f) {
            if let Some(ext) = &df.ext {
                let idx = if let Some(&idx) = ext_to_idx.get(ext) {
                    idx
                } else {
                    let idx = unique_exts.len();
                    unique_exts.push(ext.clone());
                    ext_to_idx.insert(ext.clone(), idx);
                    idx
                };
                df.ext_idx = Some(idx);
            }
            changed_data_files.push(df);
        }
    }
    let mut data_direct_matches: Vec<Vec<usize>> = vec![Vec::new(); changed_data_files.len()];
    let mut data_dir_matches: Vec<Vec<usize>> = vec![Vec::new(); changed_data_files.len()];
    let has_direct_match: Vec<AtomicBool> = (0..changed_data_files.len())
        .map(|_| AtomicBool::new(false))
        .collect();

    walk_files(root, &pytest_cfg.norecursedirs, &mut |path, name| {
        let is_conftest = name == "conftest.py";
        if is_conftest {
            if let Some(dir) = path.parent() {
                if let Ok(rel_dir) = dir.strip_prefix(root) {
                    let norm_dir = normalize_rel_path(rel_dir);
                    conftest_dirs.insert(norm_dir.clone());
                    conftest_paths
                        .entry(norm_dir)
                        .or_insert_with(|| path.to_path_buf());
                }
            }
        }
        if !name.ends_with(".py") {
            return;
        }
        let Ok(rel) = path.strip_prefix(root) else {
            return;
        };
        let key = normalize_rel_path(rel);
        let is_explicit_file = explicit_file_keys.contains(&key);
        let in_dir_scope = is_test_filename(name)
            && (walk_all_dirs || dir_prefixes.iter().any(|p| key.starts_with(p)));
        candidates.push(PyCandidate {
            key,
            path: path.to_path_buf(),
            is_test_in_scope: is_explicit_file || in_dir_scope,
        });
    })?;

    // Phase 1: repo-wide pass extracts only import targets and matches changed data files.
    // Split/serial/fixture analysis and transitive affinity expansion run in Phase 2 exclusively
    // for the selected affected tests.
    let analyzed = map_maybe_parallel(&candidates, PARALLEL_READ_THRESHOLD, |cand| {
        let src = read_python_source(&cand.path)?;
        let import_targets = extract_import_targets(&src, &cand.key);

        let mut direct_hits = Vec::new();
        let mut dir_hits = Vec::new();
        if !changed_data_files.is_empty() {
            let mut ext_present: Vec<Option<bool>> = vec![None; unique_exts.len()];
            let mut has_dir_scan: Option<bool> = None;

            for (idx, data_file) in changed_data_files.iter().enumerate() {
                let has_ext_in_src = match data_file.ext_idx {
                    Some(i) => *ext_present[i].get_or_insert_with(|| src.contains(&unique_exts[i])),
                    None => false,
                };
                let can_match_direct = data_file.ext_idx.is_none() || has_ext_in_src;
                if can_match_direct && data_file.matches_direct_with_ext(&src, has_ext_in_src) {
                    has_direct_match[idx].store(true, Ordering::Relaxed);
                    direct_hits.push(idx);
                } else if !has_direct_match[idx].load(Ordering::Relaxed)
                    && data_file.parent_dir_name.is_some()
                    && (has_ext_in_src
                        || *has_dir_scan.get_or_insert_with(|| {
                            DIR_SCAN_MARKERS.iter().any(|m| src.contains(m))
                        }))
                    && data_file.matches_parent_dir_token(&src)
                {
                    dir_hits.push(idx);
                }
            }
        }

        Ok::<_, String>((import_targets, direct_hits, dir_hits))
    });

    let mut all_test_ids: Vec<usize> = Vec::new();
    let mut test_files: HashMap<usize, (PathBuf, Rc<BTreeSet<String>>)> = HashMap::new();
    let mut module_imports: HashMap<String, (u8, Rc<BTreeSet<String>>)> = HashMap::new();
    for (cand, entry) in candidates.into_iter().zip(analyzed) {
        let (import_targets, direct_hits, dir_hits) = entry?;
        let is_test_in_scope = cand.is_test_in_scope;
        let path = cand.path;
        let imports_rc = Rc::new(import_targets);
        let mod_rank = module_precedence(&cand.key);
        let canonical_mod = ModulePath::from_file_key(&cand.key).map(|m| m.canonical());
        let file_id = interner.intern(cand.key);

        for target in imports_rc.iter() {
            if let Some(importers) = target_to_importers.get_mut(target) {
                importers.push(file_id);
            } else {
                target_to_importers.insert(target.clone(), vec![file_id]);
            }
        }

        if let Some(canonical) = canonical_mod {
            match module_imports.get_mut(&canonical) {
                Some((existing_rank, existing_rc)) => {
                    if mod_rank < *existing_rank {
                        *existing_rank = mod_rank;
                        *existing_rc = Rc::clone(&imports_rc);
                    }
                }
                None => {
                    module_imports.insert(canonical, (mod_rank, Rc::clone(&imports_rc)));
                }
            }
        }

        for idx in direct_hits {
            data_direct_matches[idx].push(file_id);
        }
        for idx in dir_hits {
            if data_direct_matches[idx].is_empty() {
                data_dir_matches[idx].push(file_id);
            }
        }

        if is_test_in_scope && test_files.insert(file_id, (path, imports_rc)).is_none() {
            all_test_ids.push(file_id);
        }
    }

    let mut extra_affected_ids: Vec<usize> = Vec::new();
    for idx in 0..changed_data_files.len() {
        if !data_direct_matches[idx].is_empty() {
            extra_affected_ids.extend_from_slice(&data_direct_matches[idx]);
        } else {
            extra_affected_ids.extend_from_slice(&data_dir_matches[idx]);
        }
    }

    let affected_ids = select_affected_tests(
        &all_test_ids,
        &changed_files,
        &extra_affected_ids,
        &mut interner,
        &target_to_importers,
    );
    if affected_ids.is_empty() {
        return Ok(Vec::new());
    }

    let mut selected_ids: Vec<usize> = affected_ids
        .into_iter()
        .filter(|id| test_files.contains_key(id))
        .collect();
    selected_ids.sort_by(|a, b| interner.key(*a).cmp(interner.key(*b)));

    let mut selected_entries: Vec<(String, PathBuf)> = Vec::with_capacity(selected_ids.len());
    let mut selected_imports: Vec<Rc<BTreeSet<String>>> = Vec::with_capacity(selected_ids.len());
    for id in selected_ids {
        if let Some((path, imports)) = test_files.remove(&id) {
            selected_entries.push((interner.key(id).to_string(), path));
            selected_imports.push(imports);
        }
    }

    // Phase 2: check only ancestor conftests of selected tests for split-blocking scopes.
    let mut ancestor_conftests: Vec<(String, PathBuf)> = Vec::new();
    let mut checked_dirs: HashSet<String> = HashSet::new();
    for (key, _) in &selected_entries {
        let mut cursor = Path::new(key).parent();
        while let Some(dir) = cursor {
            let norm_dir = normalize_rel_path(dir);
            if !checked_dirs.insert(norm_dir.clone()) {
                break;
            }
            if let Some(path) = conftest_paths.get(&norm_dir) {
                ancestor_conftests.push((norm_dir, path.clone()));
            }
            cursor = dir.parent();
        }
    }

    let conftest_checks = map_maybe_parallel(
        &ancestor_conftests,
        PARALLEL_READ_THRESHOLD,
        |(norm_dir, path)| {
            let src = read_python_source(path)?;
            Ok::<_, String>((norm_dir.as_str(), analyze_conftest(&src)))
        },
    );
    let mut blocked_conftest_dirs: BTreeSet<String> = BTreeSet::new();
    let mut ignore_rules = ConftestIgnoreRules::default();
    for entry in conftest_checks {
        let (norm_dir, meta) = entry?;
        if meta.blocks_splitting {
            blocked_conftest_dirs.insert(norm_dir.to_string());
        }
        ignore_rules.push(norm_dir, &meta.collect_ignore, &meta.collect_ignore_glob);
    }

    let (selected_entries, selected_imports): (Vec<_>, Vec<_>) = selected_entries
        .into_iter()
        .zip(selected_imports)
        .filter(|((key, _), _)| !ignore_rules.is_ignored(key))
        .unzip();

    // Reuse Phase 1 import targets and local module graph so Phase 2 skips re-parsing
    // imports and performs zero directory re-walks or local-module disk reads.
    let selected_analyzed =
        map_maybe_parallel(&selected_entries, PARALLEL_READ_THRESHOLD, |(key, path)| {
            let src = read_python_source(path)?;
            let pattern_serial = serial_patterns.iter().any(|pat| wildcard_match(pat, key));
            let analysis = analyze_python_test_metadata(&src, key, pattern_serial);
            let conftest_dir = find_nearest_conftest(key, &conftest_dirs);
            let split_safe = analysis.split_safe && !has_ancestor_in(key, &blocked_conftest_dirs);
            Ok::<_, String>(TestFile {
                key: key.clone(),
                affinity_imports: BTreeSet::new(),
                gui_imports: BTreeSet::new(),
                is_gui_serial: false,
                conftest_dir,
                is_serial: analysis.is_serial,
                test_nodes: analysis.test_nodes,
                split_safe,
            })
        });

    let mut results = Vec::with_capacity(selected_analyzed.len());
    for (entry, import_targets) in selected_analyzed.into_iter().zip(selected_imports) {
        let mut test = entry?;
        let (affinity_imports, gui_imports) =
            expand_affinity_and_gui_imports(&import_targets, |target| {
                module_imports.get(target).map(|(_, rc)| Rc::clone(rc))
            });
        test.affinity_imports = affinity_imports;
        test.gui_imports = gui_imports;
        results.push(test);
    }

    Ok(results)
}

/// Precedence rank matching `LocalModuleResolver`:
/// `root/<mod>.py` (0) < `root/<pkg>/...` (1) < `root/src/<mod>.py` (2) < `root/src/<pkg>/...` (3).
fn module_precedence(key: &str) -> u8 {
    if let Some(rest) = key.strip_prefix("src/") {
        if rest.contains('/') {
            3
        } else {
            2
        }
    } else if key.contains('/') {
        1
    } else {
        0
    }
}

/// Propagate changed files through the interned reverse dotted-import graph and select affected test IDs.
fn select_affected_tests(
    all_test_ids: &[usize],
    changed_files: &BTreeSet<String>,
    extra_affected_ids: &[usize],
    interner: &mut FileInterner,
    target_to_importers: &BTreeMap<String, Vec<usize>>,
) -> Vec<usize> {
    let mut affected_ids: HashSet<usize> = HashSet::new();
    let mut changed_conftest_prefixes: BTreeSet<String> = BTreeSet::new();
    let mut queue: VecDeque<usize> = VecDeque::new();

    for changed in changed_files {
        let id = interner.intern(changed.clone());
        if affected_ids.insert(id) {
            queue.push_back(id);
        }
    }
    for &id in extra_affected_ids {
        if affected_ids.insert(id) {
            queue.push_back(id);
        }
    }

    while let Some(file_id) = queue.pop_front() {
        let file_key = interner.key(file_id);
        // Any direct or transitive dependency on root `conftest.py` affects all tests.
        if file_key == "conftest.py" {
            return all_test_ids.to_vec();
        }
        if let Some(dir) = file_key.strip_suffix("/conftest.py") {
            changed_conftest_prefixes.insert(format!("{dir}/"));
        }

        let Some(module_path) = ModulePath::from_file_key(file_key) else {
            continue;
        };
        let canonical_mod = module_path.canonical();

        if let Some(importers) = target_to_importers.get(&canonical_mod) {
            enqueue_importers(importers, &mut affected_ids, &mut queue);
        }

        // Editing a package's `__init__.py` affects any file importing `pkg.*` as well.
        if module_path.is_init {
            let prefix = format!("{canonical_mod}.");
            for (_, importers) in target_to_importers
                .range::<str, _>((
                    std::ops::Bound::Included(prefix.as_str()),
                    std::ops::Bound::Unbounded,
                ))
                .take_while(|(k, _)| k.starts_with(&prefix))
            {
                enqueue_importers(importers, &mut affected_ids, &mut queue);
            }
        }
    }

    all_test_ids
        .iter()
        .copied()
        .filter(|id| {
            affected_ids.contains(id)
                || changed_conftest_prefixes
                    .iter()
                    .any(|prefix| interner.key(*id).starts_with(prefix))
        })
        .collect()
}

fn enqueue_importers(
    importers: &[usize],
    affected_ids: &mut HashSet<usize>,
    queue: &mut VecDeque<usize>,
) {
    for &importer in importers {
        if affected_ids.insert(importer) {
            queue.push_back(importer);
        }
    }
}

/// Validates a user-supplied `--base` Git revision before passing it to `git diff`.
pub(crate) fn validate_base_ref(base: &str) -> Result<(), String> {
    if base.trim().is_empty() {
        return Err("invalid --base ref: value cannot be empty".to_string());
    }
    if base.starts_with('-') {
        return Err(format!(
            "invalid --base ref '{base}': must not start with '-'"
        ));
    }
    if base.chars().any(char::is_control) {
        return Err("invalid --base ref: must not contain control characters".to_string());
    }
    Ok(())
}

fn collect_git_changed_files(
    root: &Path,
    base_ref: Option<&str>,
    ignored_cache_key: Option<&str>,
) -> Result<BTreeSet<String>, String> {
    if let Some(base) = base_ref {
        validate_base_ref(base)?;
    }

    // Run independent git subprocesses concurrently; git spawn overhead dominates on Windows.
    let (prefix_res, status_res, diff_res) = std::thread::scope(|s| {
        let prefix_handle = s.spawn(|| git_repo_prefix(root));
        let diff_handle = base_ref.map(|base| s.spawn(move || git_diff_output(root, base)));
        let status_res = git_status_output(root);

        let prefix_res = prefix_handle
            .join()
            .unwrap_or_else(|_| Err("git rev-parse thread panicked".to_string()));
        let diff_res = diff_handle.map(|h| {
            h.join()
                .unwrap_or_else(|_| Err("git diff thread panicked".to_string()))
        });
        (prefix_res, status_res, diff_res)
    });

    let repo_prefix = prefix_res?;
    let status_stdout = status_res?;
    let diff_stdout = diff_res.transpose()?;

    let mut changed = BTreeSet::new();
    // Unstaged + staged + untracked files (NUL-delimited, expanding untracked directories).
    parse_porcelain_z(
        &status_stdout,
        &repo_prefix,
        ignored_cache_key,
        &mut changed,
    );

    // Committed changes since base_ref, if provided (--no-renames reports both old & new paths).
    if let Some(stdout) = diff_stdout {
        parse_nul_paths(&stdout, &repo_prefix, ignored_cache_key, &mut changed);
    }

    Ok(changed)
}

fn run_git(root: &Path, args: &[&str], spawn_err: &str, exit_err: &str) -> Result<Vec<u8>, String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .map_err(|e| format!("{spawn_err}: {e}"))?;

    if !out.status.success() {
        return Err(format!(
            "{exit_err}: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }

    Ok(out.stdout)
}

/// Returns `root`'s path relative to the Git repository root with a trailing `/` (or `""` at root).
fn git_repo_prefix(root: &Path) -> Result<String, String> {
    let stdout = run_git(
        root,
        &["rev-parse", "--show-prefix"],
        "failed to run git rev-parse",
        "git rev-parse --show-prefix failed",
    )?;
    Ok(String::from_utf8_lossy(&stdout)
        .trim_end_matches(['\r', '\n'])
        .replace('\\', "/"))
}

fn git_status_output(root: &Path) -> Result<Vec<u8>, String> {
    run_git(
        root,
        &["status", "--porcelain", "-z", "-uall"],
        "failed to run git status",
        "git status failed",
    )
}

fn git_diff_output(root: &Path, base: &str) -> Result<Vec<u8>, String> {
    let range = format!("{base}...HEAD");
    run_git(
        root,
        &["diff", "--name-only", "--no-renames", "-z", &range, "--"],
        "failed to run git diff",
        &format!("git diff against {base} failed"),
    )
}

fn parse_porcelain_z(
    stdout: &[u8],
    repo_prefix: &str,
    ignored_cache_key: Option<&str>,
    out: &mut BTreeSet<String>,
) {
    let mut entries = stdout.split(|&b| b == 0);
    while let Some(entry) = entries.next() {
        if entry.len() <= 3 {
            continue;
        }
        let x = entry[0];
        let y = entry[1];
        let path = String::from_utf8_lossy(&entry[3..]).replace('\\', "/");
        insert_if_relevant(&path, repo_prefix, ignored_cache_key, out);

        // In `git status --porcelain -z`, rename ('R') and copy ('C') records are followed
        // by a second NUL-terminated path containing the original path.
        if matches!(x, b'R' | b'C') || matches!(y, b'R' | b'C') {
            if let Some(orig) = entries.next() {
                if !orig.is_empty() {
                    let orig_path = String::from_utf8_lossy(orig).replace('\\', "/");
                    insert_if_relevant(&orig_path, repo_prefix, ignored_cache_key, out);
                }
            }
        }
    }
}

fn parse_nul_paths(
    stdout: &[u8],
    repo_prefix: &str,
    ignored_cache_key: Option<&str>,
    out: &mut BTreeSet<String>,
) {
    for entry in stdout.split(|&b| b == 0) {
        if entry.is_empty() {
            continue;
        }
        let path = String::from_utf8_lossy(entry).replace('\\', "/");
        insert_if_relevant(&path, repo_prefix, ignored_cache_key, out);
    }
}

fn insert_if_relevant(
    git_path: &str,
    repo_prefix: &str,
    ignored_cache_key: Option<&str>,
    out: &mut BTreeSet<String>,
) {
    let Some(rel) = strip_repo_prefix(git_path, repo_prefix) else {
        return;
    };
    if !rel.is_empty() && !is_ignored_changed_file(rel, ignored_cache_key) {
        out.insert(rel.to_string());
    }
}

fn strip_repo_prefix<'a>(git_path: &'a str, repo_prefix: &str) -> Option<&'a str> {
    if repo_prefix.is_empty() {
        Some(git_path)
    } else {
        git_path.strip_prefix(repo_prefix)
    }
}

fn is_ignored_changed_file(path: &str, ignored_cache_key: Option<&str>) -> bool {
    path == ".fast-pytest-cache.json"
        || path.ends_with("/.fast-pytest-cache.json")
        || ignored_cache_key.is_some_and(|key| path == key)
}

/// Generic directory names excluded from parent-directory fallback matching for non-Python files.
const GENERIC_PARENT_DIRS: &[&str] = &[
    "tests", "test", "src", "app", "docs", ".github", "scripts", "bench",
];

/// Directory-listing API calls that indicate a Python file dynamically loads files from a directory.
const DIR_SCAN_MARKERS: &[&str] = &[
    "glob(", "rglob(", "iterdir(", "listdir(", "scandir(", "os.walk(",
];

/// Precomputed match patterns for a changed non-Python data/fixture/reference file
/// (e.g. `.xlsx`, `.csv`, `.json`, `.yaml`, `.sql`, golden snapshots).
struct ChangedDataFile {
    file_name: String,
    ext: Option<String>,
    ext_idx: Option<usize>,
    template_prefixes: Vec<String>,
    parent_dir_name: Option<String>,
}

impl ChangedDataFile {
    fn from_changed_path(changed_path: &str) -> Option<Self> {
        if changed_path.ends_with(".py") {
            return None;
        }
        let path = Path::new(changed_path);
        let file_name = path.file_name()?.to_str()?.to_string();
        if file_name.is_empty() {
            return None;
        }

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .filter(|e| !e.is_empty())
            .map(|e| format!(".{e}"));

        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&file_name);
        let template_prefixes = extract_template_prefixes(stem);

        let parent_dir_name = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .filter(|name| {
                name.len() >= 3
                    && !GENERIC_PARENT_DIRS
                        .iter()
                        .any(|g| g.eq_ignore_ascii_case(name))
            })
            .map(ToString::to_string);

        Some(Self {
            file_name,
            ext,
            ext_idx: None,
            template_prefixes,
            parent_dir_name,
        })
    }

    /// True if `src` directly references this file by exact filename or by a dynamic
    /// filename template (e.g. `f"ref_sales_q{quarter}.xlsx"`, `f"ledger_{entity}.xlsx"`).
    #[cfg(test)]
    fn matches_direct(&self, src: &str) -> bool {
        let has_ext = self.ext.as_deref().is_some_and(|ext| src.contains(ext));
        if self.ext.is_some() && !has_ext {
            return false;
        }
        self.matches_direct_with_ext(src, has_ext)
    }

    fn matches_direct_with_ext(&self, src: &str, has_ext_in_src: bool) -> bool {
        if contains_filename_token(src, &self.file_name) {
            return true;
        }
        if self.template_prefixes.is_empty() {
            return false;
        }
        if self.ext.is_some() && !has_ext_in_src {
            return false;
        }
        self.template_prefixes
            .iter()
            .any(|pfx| contains_template_prefix(src, pfx))
    }

    /// Fallback match when no Python file references this file's name directly:
    /// true if `src` references its parent directory name as a path/quoted token AND
    /// mentions either this file's extension or a directory-scanning call (`glob`, `iterdir`, etc.).
    #[cfg(test)]
    fn matches_parent_dir(&self, src: &str) -> bool {
        if !self.matches_parent_dir_token(src) {
            return false;
        }
        if let Some(ext) = &self.ext {
            if src.contains(ext.as_str()) {
                return true;
            }
        }
        DIR_SCAN_MARKERS.iter().any(|m| src.contains(m))
    }

    fn matches_parent_dir_token(&self, src: &str) -> bool {
        self.parent_dir_name
            .as_deref()
            .is_some_and(|dir| contains_dir_token(src, dir))
    }
}

fn extract_template_prefixes(stem: &str) -> Vec<String> {
    let mut prefixes = Vec::new();
    let trimmed_digits = stem.trim_end_matches(|c: char| c.is_ascii_digit());
    if trimmed_digits.len() != stem.len() && trimmed_digits.len() >= 3 {
        prefixes.push(trimmed_digits.to_string());
    }
    let base = if trimmed_digits.len() >= 3 {
        trimmed_digits.trim_end_matches(['_', '-'])
    } else {
        stem
    };
    if let Some(sep_idx) = base.rfind(['_', '-']) {
        let pfx = &base[..=sep_idx];
        if pfx.len() >= 3 && !prefixes.iter().any(|p| p == pfx) {
            prefixes.push(pfx.to_string());
        }
    }
    prefixes
}

fn is_filename_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

/// Advance `idx` past the UTF-8 character starting at `idx` in `src`.
fn next_char_offset(src: &str, idx: usize) -> usize {
    idx + src[idx..].chars().next().map_or(1, char::len_utf8)
}

fn contains_filename_token(src: &str, file_name: &str) -> bool {
    let bytes = src.as_bytes();
    let mut offset = 0;
    while let Some(rel) = src[offset..].find(file_name) {
        let start = offset + rel;
        let end = start + file_name.len();
        let start_ok = start == 0 || !is_filename_word_byte(bytes[start - 1]);
        let end_ok =
            end == bytes.len() || !(is_filename_word_byte(bytes[end]) || bytes[end] == b'.');
        if start_ok && end_ok {
            return true;
        }
        offset = next_char_offset(src, start);
    }
    false
}

fn contains_template_prefix(src: &str, prefix: &str) -> bool {
    let bytes = src.as_bytes();
    let mut offset = 0;
    while let Some(rel) = src[offset..].find(prefix) {
        let start = offset + rel;
        let end = start + prefix.len();
        let start_ok = start == 0 || !is_filename_word_byte(bytes[start - 1]);
        let next_ok = end < bytes.len() && matches!(bytes[end], b'{' | b'%' | b'\'' | b'"');
        if start_ok && next_ok {
            return true;
        }
        offset = next_char_offset(src, start);
    }
    false
}

fn contains_dir_token(src: &str, dir_name: &str) -> bool {
    let bytes = src.as_bytes();
    let is_delim = |b: u8| matches!(b, b'\'' | b'"' | b'/' | b'\\');
    let mut offset = 0;
    while let Some(rel) = src[offset..].find(dir_name) {
        let start = offset + rel;
        let end = start + dir_name.len();
        let start_ok = start > 0 && is_delim(bytes[start - 1]);
        let end_ok = end < bytes.len() && is_delim(bytes[end]);
        if start_ok && end_ok {
            return true;
        }
        offset = next_char_offset(src, start);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn build_interned_graph(
        edges: &[(&str, &[&str])],
    ) -> (FileInterner, BTreeMap<String, Vec<usize>>) {
        let mut interner = FileInterner::default();
        let mut graph: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (target, importers) in edges {
            let ids = importers
                .iter()
                .map(|imp| interner.intern((*imp).to_string()))
                .collect();
            graph.insert((*target).to_string(), ids);
        }
        (interner, graph)
    }

    #[test]
    fn select_affected_tests_should_propagate_through_init_prefix_and_conftest() {
        let (mut interner, target_to_importers) = build_interned_graph(&[
            ("pkg.helpers", &["tests/test_pkg_sub.py"]),
            ("other.mod", &["tests/test_unrelated.py"]),
        ]);
        let test_ids = [
            interner.intern("tests/test_pkg_sub.py".to_string()),
            interner.intern("tests/sub/test_fixture.py".to_string()),
            interner.intern("tests/test_unrelated.py".to_string()),
        ];

        let changed = BTreeSet::from([
            "src/pkg/__init__.py".to_string(),
            "tests/sub/conftest.py".to_string(),
        ]);

        let selected: Vec<String> = select_affected_tests(
            &test_ids,
            &changed,
            &[],
            &mut interner,
            &target_to_importers,
        )
        .into_iter()
        .map(|id| interner.key(id).to_string())
        .collect();

        assert_eq!(
            selected,
            vec![
                "tests/test_pkg_sub.py".to_string(),
                "tests/sub/test_fixture.py".to_string(),
            ]
        );
    }

    #[test]
    fn select_affected_tests_should_propagate_transitively_through_nested_conftest() {
        let (mut interner, target_to_importers) =
            build_interned_graph(&[("pkg.fixtures", &["tests/sub/conftest.py"])]);
        let test_ids = [
            interner.intern("tests/sub/deep/test_uses_fixture.py".to_string()),
            interner.intern("tests/test_unrelated.py".to_string()),
        ];

        let changed = BTreeSet::from(["src/pkg/fixtures.py".to_string()]);
        let selected: Vec<String> = select_affected_tests(
            &test_ids,
            &changed,
            &[],
            &mut interner,
            &target_to_importers,
        )
        .into_iter()
        .map(|id| interner.key(id).to_string())
        .collect();

        assert_eq!(
            selected,
            vec!["tests/sub/deep/test_uses_fixture.py".to_string()]
        );
    }

    #[test]
    fn select_affected_tests_should_trigger_full_run_for_transitive_root_conftest() {
        let (mut interner, target_to_importers) =
            build_interned_graph(&[("pkg.fixtures", &["conftest.py"])]);
        let test_ids = [
            interner.intern("tests/test_a.py".to_string()),
            interner.intern("tests/sub/test_b.py".to_string()),
        ];

        let changed = BTreeSet::from(["src/pkg/fixtures.py".to_string()]);
        let selected: Vec<String> = select_affected_tests(
            &test_ids,
            &changed,
            &[],
            &mut interner,
            &target_to_importers,
        )
        .into_iter()
        .map(|id| interner.key(id).to_string())
        .collect();

        assert_eq!(
            selected,
            vec![
                "tests/test_a.py".to_string(),
                "tests/sub/test_b.py".to_string(),
            ]
        );
    }

    #[test]
    fn parse_porcelain_z_should_handle_renames_spaces_unicode_and_monorepo_prefix() {
        let raw = concat!(
            "R  backend/src/new_mod.py\0backend/src/old_mod.py\0",
            "?? backend/tests/my test.py\0",
            " M backend/src/caf\u{00e9}.py\0",
            " M frontend/app.ts\0",
            "?? backend/.fast-pytest-cache.json\0",
        );
        let mut out = BTreeSet::new();
        parse_porcelain_z(raw.as_bytes(), "backend/", None, &mut out);

        assert_eq!(
            out,
            BTreeSet::from([
                "src/caf\u{00e9}.py".to_string(),
                "src/new_mod.py".to_string(),
                "src/old_mod.py".to_string(),
                "tests/my test.py".to_string(),
            ])
        );
    }

    #[test]
    fn collect_git_changed_files_should_work_in_monorepo_subdir_with_untracked_dirs_and_renames() {
        let _guard = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = _guard.path().to_path_buf();
        let backend = repo_root.join("backend");
        fs::create_dir_all(backend.join("src")).unwrap();
        fs::create_dir_all(repo_root.join("frontend")).unwrap();

        let run_git = |args: &[&str]| {
            let out = Command::new("git")
                .args(args)
                .current_dir(&repo_root)
                .output()
                .expect("run git");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };

        run_git(&["init", "-q"]);
        run_git(&["config", "user.email", "test@example.com"]);
        run_git(&["config", "user.name", "Test"]);

        fs::write(backend.join("src/old_mod.py"), "x = 1\n").unwrap();
        fs::write(repo_root.join("frontend/index.ts"), "export {};\n").unwrap();
        run_git(&["add", "."]);
        run_git(&["commit", "-q", "-m", "initial"]);

        // 1. Staged rename inside backend/
        run_git(&["mv", "backend/src/old_mod.py", "backend/src/new_mod.py"]);
        // 2. Untracked nested directory with spaces inside backend/
        fs::create_dir_all(backend.join("tests/new feature")).unwrap();
        fs::write(
            backend.join("tests/new feature/test_added.py"),
            "def test_ok(): pass\n",
        )
        .unwrap();
        // 3. Unrelated change outside backend/
        fs::write(repo_root.join("frontend/index.ts"), "export const v = 2;\n").unwrap();

        let changed = collect_git_changed_files(&backend, None, None).unwrap();
        assert_eq!(
            changed,
            BTreeSet::from([
                "src/new_mod.py".to_string(),
                "src/old_mod.py".to_string(),
                "tests/new feature/test_added.py".to_string(),
            ])
        );
    }

    #[test]
    fn filter_changed_tests_should_handle_non_utf8_python_files() {
        let _guard = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = _guard.path().to_path_buf();
        fs::create_dir_all(repo_root.join("src/pkg")).unwrap();
        fs::create_dir_all(repo_root.join("tests")).unwrap();

        let run_git = |args: &[&str]| {
            let out = Command::new("git")
                .args(args)
                .current_dir(&repo_root)
                .output()
                .expect("run git");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };

        run_git(&["init", "-q"]);
        run_git(&["config", "user.email", "test@example.com"]);
        run_git(&["config", "user.name", "Test"]);

        fs::write(
            repo_root.join("src/pkg/helper.py"),
            b"# -*- coding: latin-1 -*-\n# caf\xe9\nVALUE = 1\n",
        )
        .unwrap();
        fs::write(
            repo_root.join("tests/test_latin1.py"),
            b"# -*- coding: latin-1 -*-\nfrom pkg import helper\n# r\xe9sum\xe9\ndef test_ok(): pass\n",
        )
        .unwrap();
        fs::write(
            repo_root.join("tests/test_unrelated.py"),
            b"def test_other(): pass\n",
        )
        .unwrap();
        run_git(&["add", "."]);
        run_git(&["commit", "-q", "-m", "initial"]);

        // Clean working tree should short-circuit before walking/validating search paths.
        let clean_selected = discover_changed_tests(
            &repo_root,
            &[PathBuf::from("nonexistent_should_not_be_checked")],
            &[],
            None,
            &repo_root.join(".fast-pytest-cache.json"),
        )
        .expect("clean tree should return immediately without walking");
        assert!(clean_selected.is_empty());

        // Modify the latin-1 helper module.
        fs::write(
            repo_root.join("src/pkg/helper.py"),
            b"# -*- coding: latin-1 -*-\n# caf\xe9\nVALUE = 2\n",
        )
        .unwrap();

        let selected_tests = discover_changed_tests(
            &repo_root,
            &[],
            &[],
            None,
            &repo_root.join(".fast-pytest-cache.json"),
        )
        .expect("discover changed tests with latin-1 files");
        let selected: Vec<String> = selected_tests.iter().map(|t| t.key.clone()).collect();

        assert_eq!(selected, vec!["tests/test_latin1.py".to_string()]);
        assert!(selected_tests[0].affinity_imports.contains("pkg"));
    }

    #[test]
    fn changed_data_file_should_match_exact_template_and_directory_fallback() {
        let sales = ChangedDataFile::from_changed_path("data/inputs/sales_q2.xlsx").unwrap();
        assert!(sales.matches_direct("df = load(inputs_dir / 'sales_q2.xlsx')"));
        assert!(sales.matches_direct("df = load(inputs_dir / f'sales_q{quarter}.xlsx')"));
        // Boundary check: `sales_q2.xlsx` must NOT match `ref_sales_q{quarter}.xlsx`.
        assert!(!sales.matches_direct("df = load(refs_dir / f'ref_sales_q{quarter}.xlsx')"));
        assert!(!sales.matches_direct("def test_unit(): assert 1 + 1 == 2"));

        let ledger = ChangedDataFile::from_changed_path("data/inputs/ledger_eu.xlsx").unwrap();
        assert!(ledger.matches_direct("p = inputs_dir / f'ledger_{entity}.xlsx'"));
        assert!(!ledger.matches_direct("p = refs_dir / f'ref_ledger_{entity}.xlsx'"));

        let globbed =
            ChangedDataFile::from_changed_path("data/golden_sheets/new_case.xlsx").unwrap();
        assert!(!globbed.matches_direct("for p in (ROOT / 'golden_sheets').glob('*.xlsx'): pass"));
        assert!(
            globbed.matches_parent_dir("for p in (ROOT / 'golden_sheets').glob('*.xlsx'): pass")
        );
        assert!(!globbed.matches_parent_dir("def test_unit(): assert True"));
    }

    #[test]
    fn discover_changed_tests_should_select_tests_for_excel_and_reference_files() {
        let _guard = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = _guard.path().to_path_buf();
        fs::create_dir_all(repo_root.join("app")).unwrap();
        fs::create_dir_all(repo_root.join("data/inputs")).unwrap();
        fs::create_dir_all(repo_root.join("data/golden_sheets")).unwrap();
        fs::create_dir_all(repo_root.join("tests")).unwrap();

        let run_git = |args: &[&str]| {
            let out = Command::new("git")
                .args(args)
                .current_dir(&repo_root)
                .output()
                .expect("run git");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };

        run_git(&["init", "-q"]);
        run_git(&["config", "user.email", "test@example.com"]);
        run_git(&["config", "user.name", "Test"]);

        fs::write(repo_root.join("README.md"), "# Demo\n").unwrap();
        fs::write(repo_root.join("data/inputs/sales_q1.xlsx"), b"v1").unwrap();
        fs::write(repo_root.join("data/inputs/ledger_eu.xlsx"), b"v1").unwrap();
        fs::write(repo_root.join("data/golden_sheets/case_a.xlsx"), b"v1").unwrap();
        fs::write(
            repo_root.join("app/loader.py"),
            "def load_sales(): return 'sales_q1.xlsx'\n",
        )
        .unwrap();
        fs::write(
            repo_root.join("tests/test_via_helper.py"),
            "from app.loader import load_sales\ndef test_s(): assert load_sales()\n",
        )
        .unwrap();
        fs::write(
            repo_root.join("tests/test_ledger_param.py"),
            "def test_l(entity='eu'): return f'ledger_{entity}.xlsx'\n",
        )
        .unwrap();
        fs::write(
            repo_root.join("tests/test_golden_glob.py"),
            "from pathlib import Path\ndef test_g(): return list(Path('data/golden_sheets').glob('*.xlsx'))\n",
        )
        .unwrap();
        fs::write(
            repo_root.join("tests/test_pure_unit.py"),
            "def test_u(): assert 2 + 2 == 4\n",
        )
        .unwrap();
        run_git(&["add", "."]);
        run_git(&["commit", "-q", "-m", "initial"]);

        let cache = repo_root.join(".fast-pytest-cache.json");

        // 1. Editing README.md should select 0 tests.
        fs::write(repo_root.join("README.md"), "# Demo updated\n").unwrap();
        let selected = discover_changed_tests(&repo_root, &[], &[], None, &cache).unwrap();
        assert!(selected.is_empty());
        run_git(&["checkout", "--", "README.md"]);

        // 2. Editing sales_q1.xlsx referenced in app/loader.py propagates to tests/test_via_helper.py.
        fs::write(repo_root.join("data/inputs/sales_q1.xlsx"), b"v2").unwrap();
        let selected: Vec<String> = discover_changed_tests(&repo_root, &[], &[], None, &cache)
            .unwrap()
            .into_iter()
            .map(|t| t.key)
            .collect();
        assert_eq!(selected, vec!["tests/test_via_helper.py".to_string()]);
        run_git(&["checkout", "--", "data/inputs/sales_q1.xlsx"]);

        // 3. Editing ledger_eu.xlsx matches parametrized f'ledger_{entity}.xlsx'.
        fs::write(repo_root.join("data/inputs/ledger_eu.xlsx"), b"v2").unwrap();
        let selected: Vec<String> = discover_changed_tests(&repo_root, &[], &[], None, &cache)
            .unwrap()
            .into_iter()
            .map(|t| t.key)
            .collect();
        assert_eq!(selected, vec!["tests/test_ledger_param.py".to_string()]);
        run_git(&["checkout", "--", "data/inputs/ledger_eu.xlsx"]);

        // 4. Editing a glob-loaded golden sheet triggers only the globbing test via directory fallback.
        fs::write(repo_root.join("data/golden_sheets/case_a.xlsx"), b"v2").unwrap();
        let selected: Vec<String> = discover_changed_tests(&repo_root, &[], &[], None, &cache)
            .unwrap()
            .into_iter()
            .map(|t| t.key)
            .collect();
        assert_eq!(selected, vec!["tests/test_golden_glob.py".to_string()]);
    }

    #[test]
    fn token_matchers_should_handle_non_ascii_filenames_prefixes_and_dirs_without_panicking() {
        // Rejected first occurrence forces advancing past a multi-byte UTF-8 character (`ü`).
        assert!(!contains_filename_token(
            "load('prefix_über.csv')",
            "über.csv"
        ));
        assert!(contains_filename_token(
            "load('prefix_über.csv', 'über.csv')",
            "über.csv"
        ));

        assert!(!contains_template_prefix("name = 'x_über_foo'", "über_"));
        assert!(contains_template_prefix(
            "a = 'x_über_foo'; b = f'über_{region}.csv'",
            "über_"
        ));

        assert!(!contains_dir_token(
            "path = 'données_backup/a.csv'",
            "données"
        ));
        assert!(contains_dir_token(
            "a = 'données_backup'; b = 'data/données/a.csv'",
            "données"
        ));
    }

    #[test]
    fn validate_base_ref_should_accept_valid_revisions() {
        for rev in [
            "main",
            "origin/main",
            "HEAD~3",
            "abc1234",
            "v1.0.0",
            "main^1",
        ] {
            assert!(
                validate_base_ref(rev).is_ok(),
                "expected valid base ref '{rev}', got {:?}",
                validate_base_ref(rev)
            );
        }
    }

    #[test]
    fn validate_base_ref_should_reject_empty_value() {
        let err = validate_base_ref("   ").unwrap_err();
        assert!(err.contains("cannot be empty"), "unexpected error: {err}");
    }

    #[test]
    fn validate_base_ref_should_reject_leading_dash_values() {
        for bad in ["-p", "--output=/tmp/pwn", "--exec=id"] {
            let err = validate_base_ref(bad).unwrap_err();
            assert!(
                err.contains("must not start with '-'"),
                "unexpected error for '{bad}': {err}"
            );
        }
    }

    #[test]
    fn validate_base_ref_should_reject_control_characters() {
        for bad in ["main\0extra", "main\nHEAD", "main\r", "main\x1b[31m"] {
            let err = validate_base_ref(bad).unwrap_err();
            assert!(
                err.contains("control characters"),
                "unexpected error for '{bad:?}': {err}"
            );
        }
    }

    #[test]
    fn collect_git_changed_files_should_reject_leading_dash_base_ref_before_git() {
        let err = collect_git_changed_files(
            &std::env::temp_dir(),
            Some("--output=/tmp/should-not-run"),
            None,
        )
        .unwrap_err();
        assert!(
            err.contains("must not start with '-'"),
            "expected validation error before git invocation, got: {err}"
        );
    }

    #[test]
    fn collect_git_changed_files_should_diff_against_valid_base_ref() {
        let _guard = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = _guard.path().to_path_buf();
        fs::create_dir_all(repo_root.join("src")).unwrap();

        let run_git = |args: &[&str]| {
            let out = Command::new("git")
                .args(args)
                .current_dir(&repo_root)
                .output()
                .expect("run git");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };

        run_git(&["init", "-q"]);
        run_git(&["config", "user.email", "test@example.com"]);
        run_git(&["config", "user.name", "Test"]);

        fs::write(repo_root.join("src/a.py"), "x = 1\n").unwrap();
        run_git(&["add", "."]);
        run_git(&["commit", "-q", "-m", "base"]);
        run_git(&["tag", "base-tag"]);

        fs::write(repo_root.join("src/a.py"), "x = 2\n").unwrap();
        run_git(&["add", "."]);
        run_git(&["commit", "-q", "-m", "head change"]);

        let changed = collect_git_changed_files(&repo_root, Some("base-tag"), None).unwrap();
        assert_eq!(changed, BTreeSet::from(["src/a.py".to_string()]));
    }

    #[test]
    fn discover_changed_tests_should_disable_split_for_scoped_ancestor_conftest() {
        let _guard = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = _guard.path().to_path_buf();
        fs::create_dir_all(repo_root.join("tests/scoped/nested")).unwrap();
        fs::create_dir_all(repo_root.join("tests/func_only")).unwrap();

        let run_git = |args: &[&str]| {
            let out = Command::new("git")
                .args(args)
                .current_dir(&repo_root)
                .output()
                .expect("run git");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };

        run_git(&["init", "-q"]);
        run_git(&["config", "user.email", "test@example.com"]);
        run_git(&["config", "user.name", "Test"]);

        fs::write(
            repo_root.join("tests/scoped/conftest.py"),
            "import pytest\n@pytest.fixture(scope=\"package\")\ndef pkg_res(): return 1\n",
        )
        .unwrap();
        fs::write(
            repo_root.join("tests/scoped/nested/test_a.py"),
            "def test_1(): pass\ndef test_2(): pass\n",
        )
        .unwrap();
        fs::write(
            repo_root.join("tests/func_only/conftest.py"),
            "import pytest\n@pytest.fixture(scope=\"function\")\ndef fn_res(): return 2\n",
        )
        .unwrap();
        fs::write(
            repo_root.join("tests/func_only/test_b.py"),
            "def test_1(): pass\ndef test_2(): pass\n",
        )
        .unwrap();
        run_git(&["add", "."]);
        run_git(&["commit", "-q", "-m", "init"]);

        // Modify only the test files so we exercise the single-pass `--changed` path.
        fs::write(
            repo_root.join("tests/scoped/nested/test_a.py"),
            "def test_1(): pass\ndef test_2(): pass\n# changed\n",
        )
        .unwrap();
        fs::write(
            repo_root.join("tests/func_only/test_b.py"),
            "def test_1(): pass\ndef test_2(): pass\n# changed\n",
        )
        .unwrap();

        let cache_file = repo_root.join(".fast-pytest-cache.json");
        let tests =
            discover_changed_tests(&repo_root, &[], &[], None, &cache_file).expect("changed tests");
        let by_key: BTreeMap<&str, bool> = tests
            .iter()
            .map(|t| (t.key.as_str(), t.split_safe))
            .collect();

        assert_eq!(by_key.get("tests/scoped/nested/test_a.py"), Some(&false));
        assert_eq!(by_key.get("tests/func_only/test_b.py"), Some(&true));
    }

    #[test]
    fn discover_changed_tests_should_propagate_transitive_affinity_imports() {
        let repo = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = repo.path().to_path_buf();

        let run_git = |args: &[&str]| {
            let status = Command::new("git")
                .args(args)
                .current_dir(&repo_root)
                .status()
                .expect("run git");
            assert!(status.success(), "git {args:?} failed");
        };

        run_git(&["init", "-q"]);
        run_git(&["config", "user.name", "Test User"]);
        run_git(&["config", "user.email", "test@example.com"]);

        fs::create_dir_all(repo_root.join("bizapp")).unwrap();
        fs::create_dir_all(repo_root.join("tests")).unwrap();
        fs::write(repo_root.join("bizapp/__init__.py"), "import polars\n").unwrap();
        fs::write(
            repo_root.join("bizapp/excel_verifier.py"),
            "import openpyxl\n",
        )
        .unwrap();
        fs::write(repo_root.join("bizapp/rules.py"), "import math\n").unwrap();
        fs::write(
            repo_root.join("tests/test_ref.py"),
            "from bizapp.excel_verifier import check\ndef test_r(): pass\n",
        )
        .unwrap();
        fs::write(
            repo_root.join("tests/test_rules.py"),
            "from bizapp.rules import calc\ndef test_u(): pass\n",
        )
        .unwrap();
        run_git(&["add", "."]);
        run_git(&["commit", "-q", "-m", "init"]);

        fs::write(
            repo_root.join("bizapp/excel_verifier.py"),
            "import openpyxl\n# changed\n",
        )
        .unwrap();

        let cache_file = repo_root.join(".fast-pytest-cache.json");
        let tests =
            discover_changed_tests(&repo_root, &[], &[], None, &cache_file).expect("changed tests");
        assert_eq!(tests.len(), 1);
        assert_eq!(tests[0].key, "tests/test_ref.py");
        assert!(tests[0].affinity_imports.contains("openpyxl"));
        assert!(!tests[0].affinity_imports.contains("polars"));
    }

    #[test]
    fn discover_changed_tests_should_propagate_file_read_errors() {
        let repo = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = repo.path().to_path_buf();

        let run_git = |args: &[&str]| {
            let status = Command::new("git")
                .args(args)
                .current_dir(&repo_root)
                .status()
                .expect("run git");
            assert!(status.success(), "git {args:?} failed");
        };

        run_git(&["init", "-q"]);
        run_git(&["config", "user.name", "Test User"]);
        run_git(&["config", "user.email", "test@example.com"]);

        fs::create_dir_all(repo_root.join("tests")).unwrap();
        let conftest_path = repo_root.join("tests/conftest.py");
        let test_path = repo_root.join("tests/test_sample.py");
        fs::write(&conftest_path, "import pytest\n").unwrap();
        fs::write(&test_path, "def test_ok(): pass\n").unwrap();
        run_git(&["add", "."]);
        run_git(&["commit", "-q", "-m", "init"]);

        fs::write(&test_path, "def test_ok(): pass\n# changed\n").unwrap();

        let cache_file = repo_root.join(".fast-pytest-cache.json");

        #[cfg(windows)]
        let _lock = {
            use std::os::windows::fs::OpenOptionsExt;
            fs::OpenOptions::new()
                .read(true)
                .write(true)
                .share_mode(0)
                .open(&conftest_path)
                .expect("open conftest with exclusive lock")
        };

        #[cfg(unix)]
        let restore_perms = {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&conftest_path, fs::Permissions::from_mode(0o000))
                .expect("chmod 000 conftest");
            // Root ignores 0o000 permissions, so skip assertion if still readable.
            if fs::read(&conftest_path).is_ok() {
                let _ = fs::set_permissions(&conftest_path, fs::Permissions::from_mode(0o644));
                return;
            }
            true
        };

        let result = discover_changed_tests(&repo_root, &[], &[], None, &cache_file);

        #[cfg(unix)]
        if restore_perms {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&conftest_path, fs::Permissions::from_mode(0o644));
        }

        let err = result.expect_err("read error on conftest.py must be propagated");
        assert!(
            err.contains("failed to read") && err.contains("conftest.py"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn discover_changed_tests_should_reuse_phase1_imports_with_root_precedence() {
        let repo = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = repo.path().to_path_buf();

        let run_git = |args: &[&str]| {
            let status = Command::new("git")
                .args(args)
                .env(
                    "GIT_CONFIG_GLOBAL",
                    if cfg!(windows) { "NUL" } else { "/dev/null" },
                )
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .current_dir(&repo_root)
                .status()
                .expect("run git");
            assert!(status.success(), "git {args:?} failed");
        };

        run_git(&["init", "-q"]);
        run_git(&["config", "user.name", "Test User"]);
        run_git(&["config", "user.email", "test@example.com"]);

        fs::create_dir_all(repo_root.join("src")).unwrap();
        fs::create_dir_all(repo_root.join("tests")).unwrap();
        fs::write(repo_root.join("shared.py"), "import openpyxl\n").unwrap();
        fs::write(repo_root.join("src/shared.py"), "import polars\n").unwrap();
        fs::write(
            repo_root.join("tests/test_shared.py"),
            "import shared\nimport tkinter\ndef test_a(): pass\ndef test_b(): pass\n",
        )
        .unwrap();
        run_git(&["add", "."]);
        run_git(&["commit", "-q", "-m", "init"]);

        // Modify root shared.py so test_shared.py is selected.
        fs::write(repo_root.join("shared.py"), "import openpyxl\n# touch\n").unwrap();

        let cache_file = repo_root.join(".fast-pytest-cache.json");
        let tests = discover_changed_tests(&repo_root, &[], &[], None, &cache_file)
            .expect("discover changed tests");
        assert_eq!(tests.len(), 1);
        let test = &tests[0];
        assert_eq!(test.key, "tests/test_shared.py");
        assert!(test.affinity_imports.contains("openpyxl"));
        assert!(!test.affinity_imports.contains("polars"));
        assert!(test.gui_imports.contains("tkinter"));
        assert!(test.split_safe);
        assert_eq!(test.test_nodes.len(), 2);
    }
}
