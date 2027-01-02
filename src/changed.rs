mod data_matcher;
mod git;
mod graph_cache;
#[cfg(test)]
mod tests;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use data_matcher::ChangedDataMatcher;
use git::collect_git_changed_files;
pub(crate) use git::validate_base_ref;
use graph_cache::{
    changed_graph_cache_path, file_stamp, load_changed_graph_cache, save_changed_graph_cache,
    CachedTestMeta, ChangedGraphFileEntry,
};

use crate::discovery::{
    analyze_conftest, analyze_python_source, dir_is_pruned_from_root,
    discover_test_files_with_config, find_nearest_conftest, has_ancestor_in, map_maybe_parallel,
    matches_python_files, normalize_rel_path, read_python_source, relative_to_root,
    resolve_walk_targets, walk_files, wildcard_match, ConftestIgnoreRules, ConftestMetadata,
    TestFile, PARALLEL_READ_THRESHOLD,
};
use crate::imports::{expand_affinity_and_gui_imports, extract_import_targets, ModulePath};
use crate::pytest_config::{load_pytest_config_with_overrides, PytestOverrides};

/// Root-level config/fixture files whose modification conservatively triggers all tests.
const FULL_RUN_TRIGGERS: &[&str] = &[
    "pyproject.toml",
    "pytest.toml",
    ".pytest.toml",
    "pytest.ini",
    ".pytest.ini",
    "tox.ini",
    "setup.cfg",
    "conftest.py",
];

/// Options controlling `--changed` / `--base` test discovery.
pub struct ChangedDiscoveryOptions<'a> {
    pub root: &'a Path,
    pub search_paths: &'a [PathBuf],
    pub serial_patterns: &'a [String],
    pub base_ref: Option<&'a str>,
    pub cache_file: &'a Path,
    pub cached_pyproject: Option<&'a str>,
    pub overrides: &'a PytestOverrides,
    pub use_persistent_cache: bool,
    /// When true, populate [`ChangedDiscovery::selection`] with per-test selection
    /// provenance (the reason and dependency chain) for `-v --changed` output.
    pub explain: bool,
}

/// Why a changed file caused a test file to be selected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChangedReason {
    /// The test file itself was modified, added, or deleted.
    Direct,
    /// A test file was selected because it (transitively) imports a changed module.
    Import,
    /// A test file was selected because an ancestor `conftest.py` changed.
    Conftest,
    /// A non-Python data/fixture file was referenced directly by the test or its imports.
    DataDirect,
    /// A non-Python data/fixture file was matched via directory-glob fallback.
    DataDirGlob,
    /// A changed file triggered a full-suite run (e.g. root `conftest.py`).
    FullRunTrigger,
}

impl ChangedReason {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Import => "import",
            Self::Conftest => "conftest",
            Self::DataDirect => "data (exact)",
            Self::DataDirGlob => "data (dir-glob fallback)",
            Self::FullRunTrigger => "full-run trigger",
        }
    }
}

/// Selection provenance for one test file in `--changed` mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChangedSelection {
    pub test_key: String,
    pub reason: ChangedReason,
    /// Dependency chain from the changed file to the selected test file, e.g.
    /// `["app/gui/window.py", "app/gui/__init__.py", "tests/test_export.py"]`.
    pub chain: Vec<String>,
}

/// Result of `--changed` discovery, including optional verbose selection explanations.
#[derive(Debug, Default)]
pub struct ChangedDiscovery {
    pub tests: Vec<TestFile>,
    /// Sorted by test key; empty unless `ChangedDiscoveryOptions::explain` was true.
    pub selection: Vec<ChangedSelection>,
    /// Changed files reported by Git, in deterministic order (empty unless `explain`).
    pub changed_files: Vec<String>,
    /// The changed path that triggered a full-suite run, if any (only when `explain`).
    pub full_run_trigger: Option<String>,
    /// Import chain to a root `conftest.py` reached transitively (only when `explain`).
    pub full_run_chain: Vec<String>,
}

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

struct PyCandidate {
    key: String,
    path: PathBuf,
    is_test_in_scope: bool,
    conftest_dir: Option<String>,
}

struct AnalyzedCandidate {
    import_targets: BTreeSet<String>,
    test_meta: Option<CachedTestMeta>,
    conftest_meta: Option<ConftestMetadata>,
    direct_hits: Vec<usize>,
    dir_hits: Vec<usize>,
    cache_entry: Option<ChangedGraphFileEntry>,
}

fn analyze_candidate(
    cand: &PyCandidate,
    cached_graph: &HashMap<String, ChangedGraphFileEntry>,
    serial_patterns: &[String],
    data_matcher: &ChangedDataMatcher,
) -> Result<AnalyzedCandidate, String> {
    let stamp = file_stamp(&cand.path);
    let cached = stamp.and_then(|(size, mtime_ns)| {
        cached_graph
            .get(&cand.key)
            .filter(|entry| entry.size == size && entry.mtime_ns == mtime_ns)
    });
    let pattern_serial = cand.is_test_in_scope
        && serial_patterns
            .iter()
            .any(|pat| wildcard_match(pat, &cand.key));
    let cached_imports = cached.map(|entry| entry.imports.clone());
    let cached_test_meta = cached.and_then(|entry| entry.test_meta.clone());
    let cached_conftest_meta = cached.and_then(|entry| entry.conftest_meta.clone());

    let needs_imports = cached_imports.is_none();
    let needs_test_meta = cand.is_test_in_scope && cached_test_meta.is_none();
    let needs_conftest_meta = cand.conftest_dir.is_some() && cached_conftest_meta.is_none();
    let needs_source =
        needs_imports || needs_test_meta || needs_conftest_meta || !data_matcher.is_empty();

    let mut direct_hits = Vec::new();
    let mut dir_hits = Vec::new();
    let parsed = if needs_source {
        let src = read_python_source(&cand.path)?;
        let mut import_targets = None;
        let mut test_meta_parsed = None;
        let mut conftest_meta = None;
        if needs_imports || needs_test_meta {
            if cand.is_test_in_scope {
                let analysis = analyze_python_source(&src, &cand.key, false);
                import_targets = Some(analysis.import_targets);
                test_meta_parsed = Some(CachedTestMeta {
                    is_serial: analysis.is_serial,
                    test_nodes: analysis.test_nodes,
                    fixture_groups: analysis.fixture_groups,
                    split_safe: analysis.split_safe,
                    uses_qt_fixture: analysis.uses_qt_fixture,
                    parametrize_range_hint: analysis.parametrize_range_hint,
                    cold_cost_hint_ms: analysis.cold_cost_hint_ms,
                });
            } else if needs_imports {
                import_targets = Some(extract_import_targets(&src, &cand.key));
            }
        }
        if needs_conftest_meta {
            conftest_meta = Some(analyze_conftest(&src, &cand.key));
        }
        if !data_matcher.is_empty() {
            data_matcher.match_source(&src, &mut direct_hits, &mut dir_hits);
        }
        (import_targets, test_meta_parsed, conftest_meta)
    } else {
        (None, None, None)
    };

    let (import_targets, raw_test_meta, mut conftest_meta) = match parsed {
        (Some(imports), Some(test_meta), conftest_meta) => {
            (imports, Some(test_meta), conftest_meta)
        }
        (Some(imports), None, conftest_meta) => (imports, cached_test_meta, conftest_meta),
        (None, Some(test_meta), conftest_meta) => {
            let imports = cached_imports.unwrap_or_default();
            (imports, Some(test_meta), conftest_meta)
        }
        (None, None, conftest_meta) => {
            let imports = cached_imports.unwrap_or_default();
            (imports, cached_test_meta, conftest_meta)
        }
    };
    if conftest_meta.is_none() {
        conftest_meta = cached_conftest_meta;
    }
    let test_meta = if !cand.is_test_in_scope {
        None
    } else if pattern_serial {
        Some(CachedTestMeta {
            is_serial: true,
            test_nodes: BTreeSet::new(),
            fixture_groups: Vec::new(),
            split_safe: false,
            uses_qt_fixture: raw_test_meta.as_ref().is_some_and(|m| m.uses_qt_fixture),
            parametrize_range_hint: raw_test_meta
                .as_ref()
                .map_or(0, |m| m.parametrize_range_hint),
            cold_cost_hint_ms: raw_test_meta.as_ref().map_or(0, |m| m.cold_cost_hint_ms),
        })
    } else {
        raw_test_meta.clone()
    };

    let cache_entry = stamp.map(|(size, mtime_ns)| ChangedGraphFileEntry {
        size,
        mtime_ns,
        imports: import_targets.clone(),
        test_meta: raw_test_meta,
        conftest_meta: conftest_meta.clone(),
    });

    Ok(AnalyzedCandidate {
        import_targets,
        test_meta,
        conftest_meta,
        direct_hits,
        dir_hits,
        cache_entry,
    })
}

/// Discover changed test files in a single repository scan, optionally reusing the
/// persistent reverse-import-graph sidecar cache derived from `opts.cache_file`.
#[cfg(test)]
pub fn discover_changed_tests(opts: &ChangedDiscoveryOptions<'_>) -> Result<Vec<TestFile>, String> {
    Ok(discover_changed_tests_detailed(opts)?.tests)
}

/// Like [`discover_changed_tests`], also returning per-test selection provenance when
/// `opts.explain` is true (used by `-v --changed` / `--dry-run -v --changed`).
pub fn discover_changed_tests_detailed(
    opts: &ChangedDiscoveryOptions<'_>,
) -> Result<ChangedDiscovery, String> {
    let root = opts.root;
    let ignored_cache_keys = relative_to_root(root, opts.cache_file)
        .map(|rel| normalize_rel_path(&rel))
        .filter(|s| !s.is_empty())
        .map(|key| {
            let mut graph = key.clone();
            graph.push_str(".changed-graph");
            vec![key, graph]
        })
        .unwrap_or_default();

    let changed_files = collect_git_changed_files(root, opts.base_ref, &ignored_cache_keys)?;
    if changed_files.is_empty() {
        return Ok(ChangedDiscovery::default());
    }
    let changed_files_vec: Vec<String> = if opts.explain {
        changed_files.iter().cloned().collect()
    } else {
        Vec::new()
    };

    let pytest_cfg = load_pytest_config_with_overrides(root, opts.cached_pyproject, opts.overrides);

    if changed_files
        .iter()
        .any(|f| FULL_RUN_TRIGGERS.contains(&f.as_str()))
    {
        let trigger = changed_files
            .iter()
            .find(|f| FULL_RUN_TRIGGERS.contains(&f.as_str()))
            .cloned();
        let tests = discover_test_files_with_config(
            root,
            opts.search_paths,
            opts.serial_patterns,
            &pytest_cfg,
        )?;
        let selection = if opts.explain {
            tests
                .iter()
                .map(|t| ChangedSelection {
                    test_key: t.key.clone(),
                    reason: ChangedReason::FullRunTrigger,
                    chain: trigger.iter().cloned().collect(),
                })
                .collect()
        } else {
            Vec::new()
        };
        return Ok(ChangedDiscovery {
            tests,
            selection,
            changed_files: changed_files_vec,
            full_run_trigger: trigger,
            full_run_chain: Vec::new(),
        });
    }

    let roots_to_walk = resolve_walk_targets(root, opts.search_paths, &pytest_cfg)?;
    let mut explicit_file_keys: HashSet<String> = HashSet::new();
    let mut explicit_dir_roots: Vec<PathBuf> = Vec::new();
    let mut explicit_dir_keys: BTreeSet<String> = BTreeSet::new();
    let mut dir_prefixes: Vec<String> = Vec::new();
    let mut node_targets: BTreeMap<String, String> = BTreeMap::new();
    let mut walk_all_dirs = false;
    let explicit_dirs_allowed = !opts.search_paths.is_empty();
    for (r, node_suffix) in &roots_to_walk {
        let rel = relative_to_root(root, r).unwrap_or(Cow::Borrowed(r.as_path()));
        let norm = normalize_rel_path(&rel);
        if r.is_file() {
            explicit_file_keys.insert(norm.clone());
            if let Some(node_suffix) = node_suffix {
                node_targets.insert(norm.clone(), format!("{norm}{node_suffix}"));
            }
        } else if norm.is_empty() {
            walk_all_dirs = true;
            if explicit_dirs_allowed {
                explicit_dir_keys.insert(norm);
            }
        } else {
            dir_prefixes.push(format!("{norm}/"));
            explicit_dir_roots.push(r.clone());
            if explicit_dirs_allowed {
                explicit_dir_keys.insert(norm);
            }
        }
    }

    let mut interner = FileInterner::default();
    let mut target_to_importers: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut conftest_dirs: BTreeSet<String> = BTreeSet::new();
    let mut conftest_meta_by_dir: HashMap<String, ConftestMetadata> = HashMap::new();
    let mut conftest_imports_by_dir: HashMap<String, Arc<BTreeSet<String>>> = HashMap::new();
    let mut candidates: Vec<PyCandidate> = Vec::new();
    let mut candidate_keys: HashSet<String> = HashSet::new();
    let graph_cache_path = changed_graph_cache_path(opts.cache_file);
    let cached_graph = if opts.use_persistent_cache {
        load_changed_graph_cache(&graph_cache_path)
            .map(|cache| cache.files)
            .unwrap_or_default()
    } else {
        HashMap::new()
    };

    let data_matcher = ChangedDataMatcher::from_changed_files(&changed_files);
    let data_changed_files: Vec<String> = if opts.explain {
        (0..data_matcher.len())
            .map(|idx| data_matcher.changed_file(idx).to_string())
            .collect()
    } else {
        Vec::new()
    };
    let mut data_direct_matches: Vec<Vec<usize>> = vec![Vec::new(); data_matcher.len()];
    let mut data_dir_matches: Vec<Vec<usize>> = vec![Vec::new(); data_matcher.len()];

    let norecursedirs = pytest_cfg.effective_norecursedirs();
    let python_files = pytest_cfg.effective_python_files();
    let mut push_candidate = |path: &Path, name: &str| {
        let mut conftest_dir = None;
        if name == "conftest.py" {
            if let Some(dir) = path.parent() {
                if let Some(rel_dir) = relative_to_root(root, dir) {
                    let norm_dir = normalize_rel_path(&rel_dir);
                    conftest_dirs.insert(norm_dir.clone());
                    conftest_dir = Some(norm_dir);
                }
            }
        }
        if !name.ends_with(".py") {
            return;
        }
        let Some(rel) = relative_to_root(root, path) else {
            return;
        };
        let key = normalize_rel_path(&rel);
        if !candidate_keys.insert(key.clone()) {
            return;
        }
        let is_explicit_file = explicit_file_keys.contains(&key);
        let in_dir_scope = name != "conftest.py"
            && matches_python_files(&python_files, name, &key)
            && (walk_all_dirs || dir_prefixes.iter().any(|p| key.starts_with(p)));
        candidates.push(PyCandidate {
            key,
            path: path.to_path_buf(),
            is_test_in_scope: is_explicit_file || in_dir_scope,
            conftest_dir,
        });
    };

    walk_files(root, root, &norecursedirs, &mut push_candidate)?;
    // Explicitly targeted files/directories under pruned dirs bypass `norecursedirs`
    // on the target itself, matching pytest's initial-path handling.
    for path in &explicit_file_keys {
        let full = root.join(path);
        if let Some(name) = full.file_name().and_then(|n| n.to_str()) {
            push_candidate(&full, name);
        }
    }
    for dir_root in &explicit_dir_roots {
        if dir_is_pruned_from_root(root, dir_root, &norecursedirs) {
            walk_files(root, dir_root, &norecursedirs, &mut push_candidate)?;
        }
    }

    // Phase 1: single repo-wide pass reusing cached (size, mtime) metadata when valid.
    let analyzed = map_maybe_parallel(&candidates, PARALLEL_READ_THRESHOLD, |cand| {
        analyze_candidate(cand, &cached_graph, opts.serial_patterns, &data_matcher)
    });

    let mut all_test_ids: Vec<usize> = Vec::new();
    let mut test_files: HashMap<usize, (CachedTestMeta, Arc<BTreeSet<String>>)> = HashMap::new();
    let mut module_imports: HashMap<String, (u8, Arc<BTreeSet<String>>)> = HashMap::new();
    let mut graph_cache_entries: BTreeMap<String, ChangedGraphFileEntry> = BTreeMap::new();
    for (cand, entry) in candidates.into_iter().zip(analyzed) {
        let entry = entry?;
        if let Some(cache_entry) = entry.cache_entry {
            graph_cache_entries.insert(cand.key.clone(), cache_entry);
        }
        let imports_rc = Arc::new(entry.import_targets);
        let mod_rank = module_precedence(&cand.key);
        let canonical_mod = ModulePath::from_file_key(&cand.key).map(|m| m.canonical());
        let file_id = interner.intern(cand.key);

        if let Some(norm_dir) = cand.conftest_dir {
            conftest_imports_by_dir
                .entry(norm_dir.clone())
                .or_insert_with(|| Arc::clone(&imports_rc));
            if let Some(meta) = entry.conftest_meta {
                conftest_meta_by_dir.entry(norm_dir).or_insert(meta);
            }
        }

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
                        *existing_rc = Arc::clone(&imports_rc);
                    }
                }
                None => {
                    module_imports.insert(canonical, (mod_rank, Arc::clone(&imports_rc)));
                }
            }
        }

        for idx in entry.direct_hits {
            data_direct_matches[idx].push(file_id);
        }
        for idx in entry.dir_hits {
            if data_direct_matches[idx].is_empty() {
                data_dir_matches[idx].push(file_id);
            }
        }

        if let Some(meta) = entry.test_meta {
            if test_files.insert(file_id, (meta, imports_rc)).is_none() {
                all_test_ids.push(file_id);
            }
        }
    }

    if opts.use_persistent_cache {
        let _ = save_changed_graph_cache(&graph_cache_path, &graph_cache_entries);
    }
    drop(cached_graph);

    let mut extra_affected_ids: Vec<usize> = Vec::new();
    let mut data_seed_info: HashMap<usize, (ChangedReason, String)> = HashMap::new();
    for idx in 0..data_matcher.len() {
        if !data_direct_matches[idx].is_empty() {
            if opts.explain {
                for &id in &data_direct_matches[idx] {
                    data_seed_info
                        .entry(id)
                        .or_insert((ChangedReason::DataDirect, data_changed_files[idx].clone()));
                }
            }
            extra_affected_ids.extend_from_slice(&data_direct_matches[idx]);
        } else {
            if opts.explain {
                for &id in &data_dir_matches[idx] {
                    data_seed_info
                        .entry(id)
                        .or_insert((ChangedReason::DataDirGlob, data_changed_files[idx].clone()));
                }
            }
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
        return Ok(ChangedDiscovery {
            tests: Vec::new(),
            selection: Vec::new(),
            changed_files: changed_files_vec,
            full_run_trigger: None,
            full_run_chain: Vec::new(),
        });
    }

    let mut selected_ids: Vec<usize> = affected_ids
        .into_iter()
        .filter(|id| test_files.contains_key(id))
        .collect();
    selected_ids.sort_by(|a, b| interner.key(*a).cmp(interner.key(*b)));

    // Phase 2: reuse Phase 1 conftest and test metadata with zero disk re-reads or re-lexing.
    let mut blocked_conftest_dirs: BTreeSet<String> = BTreeSet::new();
    let mut conftest_gui_imports: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut ignore_rules = ConftestIgnoreRules::default();
    let mut checked_dirs: HashSet<String> = HashSet::new();
    for &id in &selected_ids {
        let key = interner.key(id);
        let mut cursor = Path::new(key).parent();
        while let Some(dir) = cursor {
            let norm_dir = normalize_rel_path(dir);
            if !checked_dirs.insert(norm_dir.clone()) {
                break;
            }
            if let Some(meta) = conftest_meta_by_dir.get(&norm_dir) {
                if meta.blocks_splitting {
                    blocked_conftest_dirs.insert(norm_dir.clone());
                }
                if !meta.gui_imports.is_empty() {
                    conftest_gui_imports
                        .entry(norm_dir.clone())
                        .or_default()
                        .extend(meta.gui_imports.iter().cloned());
                }
                ignore_rules.push(&norm_dir, &meta.collect_ignore, &meta.collect_ignore_glob);
            }
            if let Some(conftest_targets) = conftest_imports_by_dir.get(&norm_dir) {
                let (_, expanded_gui) = expand_affinity_and_gui_imports(conftest_targets, |t| {
                    module_imports.get(t).map(|(_, rc)| Arc::clone(rc))
                });
                if !expanded_gui.is_empty() {
                    conftest_gui_imports
                        .entry(norm_dir.clone())
                        .or_default()
                        .extend(expanded_gui);
                }
            }
            cursor = dir.parent();
        }
    }

    struct PendingSelected {
        original_key: String,
        key: String,
        meta: CachedTestMeta,
        import_targets: Arc<BTreeSet<String>>,
        conftest_dir: String,
        split_safe: bool,
    }

    let mut pending: Vec<PendingSelected> = Vec::with_capacity(selected_ids.len());
    let mut kept_ids: Vec<usize> = if opts.explain {
        Vec::with_capacity(selected_ids.len())
    } else {
        Vec::new()
    };
    for &id in &selected_ids {
        let key = interner.key(id);
        if !explicit_file_keys.contains(key)
            && ignore_rules.is_ignored_with_bypass(key, &explicit_dir_keys)
        {
            continue;
        }
        let Some((meta, import_targets)) = test_files.remove(&id) else {
            continue;
        };
        let conftest_dir = find_nearest_conftest(key, &conftest_dirs);
        let split_safe = meta.split_safe
            && !has_ancestor_in(key, &blocked_conftest_dirs)
            && !node_targets.contains_key(key);
        let final_key = node_targets
            .get(key)
            .cloned()
            .unwrap_or_else(|| key.to_string());
        if opts.explain {
            kept_ids.push(id);
        }
        pending.push(PendingSelected {
            original_key: key.to_string(),
            key: final_key,
            meta,
            import_targets,
            conftest_dir,
            split_safe,
        });
    }

    let results = map_maybe_parallel(&pending, PARALLEL_READ_THRESHOLD, |item| {
        let (affinity_imports, mut gui_imports) =
            expand_affinity_and_gui_imports(&item.import_targets, |target| {
                module_imports.get(target).map(|(_, rc)| Arc::clone(rc))
            });
        if item.meta.uses_qt_fixture {
            gui_imports.insert("pytestqt".to_string());
        }
        let mut cursor = Path::new(&item.original_key).parent();
        while let Some(dir) = cursor {
            let norm_dir = normalize_rel_path(dir);
            if let Some(imports) = conftest_gui_imports.get(&norm_dir) {
                gui_imports.extend(imports.iter().cloned());
            }
            cursor = dir.parent();
        }
        TestFile {
            key: item.key.clone(),
            affinity_imports,
            gui_imports,
            is_gui_serial: false,
            conftest_dir: item.conftest_dir.clone(),
            is_serial: item.meta.is_serial,
            test_nodes: item.meta.test_nodes.clone(),
            fixture_groups: item.meta.fixture_groups.clone(),
            split_safe: item.split_safe,
            parametrize_range_hint: item.meta.parametrize_range_hint,
            cold_cost_hint_ms: item.meta.cold_cost_hint_ms,
        }
    });

    let (selection, full_run_chain) = if opts.explain {
        explain_selection(SelectionInputs {
            selected_ids: &kept_ids,
            changed_files: &changed_files,
            extra_affected_ids: &extra_affected_ids,
            interner: &interner,
            target_to_importers: &target_to_importers,
            data_seed_info: &data_seed_info,
        })
    } else {
        (Vec::new(), Vec::new())
    };
    let full_run_trigger = full_run_chain.last().cloned();
    Ok(ChangedDiscovery {
        tests: results,
        selection,
        changed_files: changed_files_vec,
        full_run_trigger,
        full_run_chain,
    })
}

/// Precedence rank matching `LocalModuleResolver::probe_in_base`, where `<mod>.py`
/// strictly beats `<mod>/__init__.py` within the same `root`/`src` tier:
/// `root/<mod>.py` (0) < `root/<pkg>.py` (1) < `root/<pkg>/__init__.py` (2)
/// < `root/src/<mod>.py` (3) < `root/src/<pkg>.py` (4) < `root/src/<pkg>/__init__.py` (5).
fn module_precedence(key: &str) -> u8 {
    let (in_src, rest) = match key.strip_prefix("src/") {
        Some(rest) => (true, rest),
        None => (false, key),
    };
    let tier_base = if in_src { 3 } else { 0 };
    let rank_within_tier = if rest.contains('/') {
        if rest.ends_with("/__init__.py") {
            2
        } else {
            1
        }
    } else {
        0
    };
    tier_base + rank_within_tier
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

struct SelectionInputs<'a> {
    selected_ids: &'a [usize],
    changed_files: &'a BTreeSet<String>,
    extra_affected_ids: &'a [usize],
    interner: &'a FileInterner,
    target_to_importers: &'a BTreeMap<String, Vec<usize>>,
    data_seed_info: &'a HashMap<usize, (ChangedReason, String)>,
}

/// A dependency edge into an affected file: the upstream file and whether the edge was
/// a direct change root, an import, or a conftest ancestor rule.
#[derive(Clone)]
struct ProvenanceParent {
    parent: Option<usize>,
    reason: ChangedReason,
}

/// Select the best (shortest) provenance chain for each selected test ID.
///
/// This mirrors `select_affected_tests` (same import and `__init__` prefix traversal,
/// conftest ancestor matching, data direct/glob attachment, and root-conftest full-run
/// rule) without changing the selected test set.
fn explain_selection(inputs: SelectionInputs<'_>) -> (Vec<ChangedSelection>, Vec<String>) {
    let SelectionInputs {
        selected_ids,
        changed_files,
        extra_affected_ids,
        interner,
        target_to_importers,
        data_seed_info,
    } = inputs;

    let mut parents: HashMap<usize, ProvenanceParent> = HashMap::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut reached_conftests: Vec<(String, usize)> = Vec::new();

    // Import-graph traversal mirrors `select_affected_tests` exactly, recording the first
    // (shortest) BFS predecessor that reaches each file.
    for changed in changed_files {
        if let Some(&id) = interner.key_to_id.get(changed) {
            if let std::collections::hash_map::Entry::Vacant(slot) = parents.entry(id) {
                slot.insert(ProvenanceParent {
                    parent: None,
                    reason: ChangedReason::Direct,
                });
                queue.push_back(id);
            }
        }
    }
    for &id in extra_affected_ids {
        if let std::collections::hash_map::Entry::Vacant(slot) = parents.entry(id) {
            let reason = data_seed_info
                .get(&id)
                .map(|(r, _)| r.clone())
                .unwrap_or(ChangedReason::Import);
            slot.insert(ProvenanceParent {
                parent: None,
                reason,
            });
            queue.push_back(id);
        }
    }

    while let Some(file_id) = queue.pop_front() {
        let file_key = interner.key(file_id);
        if file_key == "conftest.py" {
            continue;
        }
        if let Some(dir) = file_key.strip_suffix("/conftest.py") {
            reached_conftests.push((format!("{dir}/"), file_id));
        }
        let Some(module_path) = ModulePath::from_file_key(file_key) else {
            continue;
        };
        let canonical_mod = module_path.canonical();
        let mut mark = |importer: usize| {
            if let std::collections::hash_map::Entry::Vacant(slot) = parents.entry(importer) {
                slot.insert(ProvenanceParent {
                    parent: Some(file_id),
                    reason: if file_key.ends_with("/conftest.py") {
                        ChangedReason::Conftest
                    } else {
                        ChangedReason::Import
                    },
                });
                queue.push_back(importer);
            }
        };
        if let Some(importers) = target_to_importers.get(&canonical_mod) {
            for &importer in importers {
                mark(importer);
            }
        }
        if module_path.is_init {
            let prefix = format!("{canonical_mod}.");
            for (_, importers) in target_to_importers
                .range::<str, _>((
                    std::ops::Bound::Included(prefix.as_str()),
                    std::ops::Bound::Unbounded,
                ))
                .take_while(|(k, _)| k.starts_with(&prefix))
            {
                for &importer in importers {
                    mark(importer);
                }
            }
        }
    }

    if let Some(&root_conftest_id) = interner
        .key_to_id
        .get("conftest.py")
        .filter(|id| parents.contains_key(id))
    {
        let (chain, _) = trace_chain_with_data(
            root_conftest_id,
            interner,
            &parents,
            changed_files,
            data_seed_info,
        );
        let selection = selected_ids
            .iter()
            .map(|&id| ChangedSelection {
                test_key: interner.key(id).to_string(),
                reason: ChangedReason::FullRunTrigger,
                chain: chain.clone(),
            })
            .collect();
        return (selection, chain);
    }

    let mut selection: Vec<ChangedSelection> = Vec::with_capacity(selected_ids.len());
    for &test_id in selected_ids {
        let test_key = interner.key(test_id).to_string();
        if !parents.contains_key(&test_id) {
            // An ancestor `*/conftest.py` (directly changed, transitively imported, or
            // data-seeded) selected this test by directory prefix (#208). Prefer the
            // nearest matching ancestor (longest prefix), breaking ties alphabetically.
            let best_conftest = reached_conftests
                .iter()
                .filter(|(prefix, _)| test_key.starts_with(prefix))
                .max_by(|(p_a, _), (p_b, _)| p_a.len().cmp(&p_b.len()).then_with(|| p_b.cmp(p_a)))
                .map(|&(_, id)| id);
            if let Some(conftest_id) = best_conftest {
                let (chain, _) = trace_chain_with_data(
                    conftest_id,
                    interner,
                    &parents,
                    changed_files,
                    data_seed_info,
                );
                selection.push(ChangedSelection {
                    test_key,
                    reason: ChangedReason::Conftest,
                    chain,
                });
                continue;
            }
        }
        let mut reason = if let Some(info) = parents.get(&test_id) {
            info.reason.clone()
        } else {
            ChangedReason::Direct
        };
        let (chain, data_reason) =
            trace_chain_with_data(test_id, interner, &parents, changed_files, data_seed_info);
        if let Some(dr) = data_reason {
            reason = dr;
        }
        selection.push(ChangedSelection {
            test_key,
            reason,
            chain,
        });
    }
    (selection, Vec::new())
}

/// Trace BFS predecessors from `id` back to its change root and prepend any changed data
/// file that seeded that root.
fn trace_chain_with_data(
    id: usize,
    interner: &FileInterner,
    parents: &HashMap<usize, ProvenanceParent>,
    changed_files: &BTreeSet<String>,
    data_seed_info: &HashMap<usize, (ChangedReason, String)>,
) -> (Vec<String>, Option<ChangedReason>) {
    let mut chain = trace_chain(id, interner, parents);
    let mut data_reason = None;
    if let Some(root_id) = chain
        .first()
        .and_then(|root| interner.key_to_id.get(root).copied())
    {
        let root_is_direct_change = changed_files.contains(interner.key(root_id));
        if !root_is_direct_change {
            if let Some((dr, data_file)) = data_seed_info.get(&root_id) {
                chain.insert(0, data_file.clone());
                data_reason = Some(dr.clone());
            }
        }
    }
    (chain, data_reason)
}

/// Walk recorded BFS predecessors from `id` back to its change root, returning the chain
/// in root-to-target order.
fn trace_chain(
    id: usize,
    interner: &FileInterner,
    parents: &HashMap<usize, ProvenanceParent>,
) -> Vec<String> {
    let mut chain = Vec::new();
    let mut current = Some(id);
    while let Some(node) = current {
        chain.push(interner.key(node).to_string());
        current = parents.get(&node).and_then(|p| p.parent);
    }
    chain.reverse();
    chain
}
