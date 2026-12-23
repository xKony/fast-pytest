use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::cache::FlatJsonParser;
use crate::discovery::{
    analyze_conftest, analyze_python_source, discover_test_files_with_config,
    find_nearest_conftest, has_ancestor_in, map_maybe_parallel, matches_python_files,
    normalize_rel_path, read_python_source, resolve_walk_targets, walk_files, wildcard_match,
    ConftestIgnoreRules, ConftestMetadata, TestFile, PARALLEL_READ_THRESHOLD,
};
use crate::imports::{expand_affinity_and_gui_imports, extract_import_targets, ModulePath};
use crate::pytest_config::{load_pytest_config_with_overrides, PytestOverrides};
use crate::worker::push_json_string;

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

/// Sidecar cache path derived from the timing cache file so `--changed` can reuse
/// parsed per-file import/test metadata across invocations without external crates.
fn changed_graph_cache_path(cache_file: &Path) -> PathBuf {
    let mut os = cache_file.as_os_str().to_os_string();
    os.push(".changed-graph");
    PathBuf::from(os)
}

const CHANGED_GRAPH_CACHE_VERSION: u32 = 2;

#[derive(Clone)]
struct CachedTestMeta {
    is_serial: bool,
    test_nodes: BTreeSet<String>,
    split_safe: bool,
}

#[derive(Clone)]
struct CachedConftestMeta {
    blocks_splitting: bool,
    collect_ignore: Vec<String>,
    collect_ignore_glob: Vec<String>,
    gui_imports: BTreeSet<String>,
}

#[derive(Clone)]
struct ChangedGraphFileEntry {
    size: u64,
    mtime_ns: u128,
    imports: BTreeSet<String>,
    test_meta: Option<CachedTestMeta>,
    conftest_meta: Option<CachedConftestMeta>,
}

struct ChangedGraphCache {
    files: HashMap<String, ChangedGraphFileEntry>,
}

fn file_stamp(path: &Path) -> Option<(u64, u128)> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    Some((meta.len(), mtime_ns))
}

fn write_json_string(out: &mut String, s: &str) {
    push_json_string(out, s);
}

fn write_string_array(out: &mut String, values: impl IntoIterator<Item = String>) {
    out.push('[');
    for (idx, value) in values.into_iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_json_string(out, &value);
    }
    out.push(']');
}

fn write_string_slice_array(out: &mut String, values: &[String]) {
    out.push('[');
    for (idx, value) in values.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_json_string(out, value);
    }
    out.push(']');
}

fn serialize_changed_graph_cache(files: &BTreeMap<String, ChangedGraphFileEntry>) -> String {
    let mut out = String::with_capacity(files.len() * 128 + 64);
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"version\": {CHANGED_GRAPH_CACHE_VERSION},");
    out.push_str("  \"files\": {");
    for (idx, (key, entry)) in files.iter().enumerate() {
        if idx == 0 {
            out.push('\n');
        } else {
            out.push_str(",\n");
        }
        out.push_str("    ");
        write_json_string(&mut out, key);
        out.push_str(": {\"size\": ");
        let _ = write!(out, "{}", entry.size);
        out.push_str(", \"mtime_ns\": ");
        let _ = write!(out, "{}", entry.mtime_ns);
        out.push_str(", \"imports\": ");
        write_string_array(&mut out, entry.imports.iter().cloned());
        out.push_str(", \"test\": ");
        match &entry.test_meta {
            None => out.push_str("null"),
            Some(meta) => {
                out.push_str("{\"is_serial\": ");
                out.push_str(if meta.is_serial { "true" } else { "false" });
                out.push_str(", \"split_safe\": ");
                out.push_str(if meta.split_safe { "true" } else { "false" });
                out.push_str(", \"test_nodes\": ");
                write_string_array(&mut out, meta.test_nodes.iter().cloned());
                out.push('}');
            }
        }
        out.push_str(", \"conftest\": ");
        match &entry.conftest_meta {
            None => out.push_str("null"),
            Some(meta) => {
                out.push_str("{\"blocks_splitting\": ");
                out.push_str(if meta.blocks_splitting {
                    "true"
                } else {
                    "false"
                });
                out.push_str(", \"collect_ignore\": ");
                write_string_slice_array(&mut out, &meta.collect_ignore);
                out.push_str(", \"collect_ignore_glob\": ");
                write_string_slice_array(&mut out, &meta.collect_ignore_glob);
                out.push_str(", \"gui_imports\": ");
                write_string_array(&mut out, meta.gui_imports.iter().cloned());
                out.push('}');
            }
        }
        out.push('}');
    }
    if !files.is_empty() {
        out.push('\n');
    }
    out.push_str("  }\n}\n");
    out
}

fn parse_uint_token(parser: &mut FlatJsonParser<'_>) -> Option<u64> {
    let token = parser.parse_number_token();
    if token.is_empty() || !token.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    token.parse::<u64>().ok()
}

fn parse_bool(parser: &mut FlatJsonParser<'_>) -> Option<bool> {
    if parser.rest().starts_with("true") {
        for _ in 0..4 {
            parser.bump_byte()?;
        }
        Some(true)
    } else if parser.rest().starts_with("false") {
        for _ in 0..5 {
            parser.bump_byte()?;
        }
        Some(false)
    } else {
        None
    }
}

fn parse_string_vec(parser: &mut FlatJsonParser<'_>) -> Option<BTreeSet<String>> {
    parser.skip_ws();
    if parser.bump_byte()? != b'[' {
        return None;
    }
    let mut out = BTreeSet::new();
    parser.skip_ws();
    if parser.peek() == Some(b']') {
        parser.bump_byte();
        return Some(out);
    }
    loop {
        parser.skip_ws();
        out.insert(parser.parse_string()?);
        parser.skip_ws();
        match parser.bump_byte()? {
            b',' => continue,
            b']' => return Some(out),
            _ => return None,
        }
    }
}

fn parse_string_list(parser: &mut FlatJsonParser<'_>) -> Option<Vec<String>> {
    parser.skip_ws();
    if parser.bump_byte()? != b'[' {
        return None;
    }
    let mut out = Vec::new();
    parser.skip_ws();
    if parser.peek() == Some(b']') {
        parser.bump_byte();
        return Some(out);
    }
    loop {
        parser.skip_ws();
        out.push(parser.parse_string()?);
        parser.skip_ws();
        match parser.bump_byte()? {
            b',' => continue,
            b']' => return Some(out),
            _ => return None,
        }
    }
}

fn expect_json_colon(parser: &mut FlatJsonParser<'_>) -> Option<()> {
    parser.skip_ws();
    (parser.bump_byte()? == b':').then_some(())
}

fn parse_nullable_object(parser: &mut FlatJsonParser<'_>) -> Option<bool> {
    if parser.rest().starts_with("null") {
        for _ in 0..4 {
            parser.bump_byte()?;
        }
        Some(false)
    } else if parser.peek() == Some(b'{') {
        Some(true)
    } else {
        None
    }
}

fn parse_cached_test_meta(parser: &mut FlatJsonParser<'_>) -> Option<CachedTestMeta> {
    parser.skip_ws();
    if parser.bump_byte()? != b'{' {
        return None;
    }
    let mut is_serial = None;
    let mut split_safe = None;
    let mut test_nodes = None;
    loop {
        parser.skip_ws();
        match parser.peek()? {
            b'}' => {
                parser.bump_byte();
                break;
            }
            b'"' => {}
            _ => return None,
        }
        let field = parser.parse_string()?;
        expect_json_colon(parser)?;
        parser.skip_ws();
        match field.as_str() {
            "is_serial" => is_serial = Some(parse_bool(parser)?),
            "split_safe" => split_safe = Some(parse_bool(parser)?),
            "test_nodes" => test_nodes = Some(parse_string_vec(parser)?),
            _ => return None,
        }
        parser.skip_ws();
        match parser.bump_byte()? {
            b',' => continue,
            b'}' => break,
            _ => return None,
        }
    }
    Some(CachedTestMeta {
        is_serial: is_serial?,
        test_nodes: test_nodes?,
        split_safe: split_safe?,
    })
}

fn parse_cached_conftest_meta(parser: &mut FlatJsonParser<'_>) -> Option<CachedConftestMeta> {
    parser.skip_ws();
    if parser.bump_byte()? != b'{' {
        return None;
    }
    let mut blocks_splitting = None;
    let mut collect_ignore = None;
    let mut collect_ignore_glob = None;
    let mut gui_imports = None;
    loop {
        parser.skip_ws();
        match parser.peek()? {
            b'}' => {
                parser.bump_byte();
                break;
            }
            b'"' => {}
            _ => return None,
        }
        let field = parser.parse_string()?;
        expect_json_colon(parser)?;
        parser.skip_ws();
        match field.as_str() {
            "blocks_splitting" => blocks_splitting = Some(parse_bool(parser)?),
            "collect_ignore" => collect_ignore = Some(parse_string_list(parser)?),
            "collect_ignore_glob" => collect_ignore_glob = Some(parse_string_list(parser)?),
            "gui_imports" => {
                gui_imports = Some(parse_string_list(parser)?.into_iter().collect());
            }
            _ => return None,
        }
        parser.skip_ws();
        match parser.bump_byte()? {
            b',' => continue,
            b'}' => break,
            _ => return None,
        }
    }
    Some(CachedConftestMeta {
        blocks_splitting: blocks_splitting?,
        collect_ignore: collect_ignore?,
        collect_ignore_glob: collect_ignore_glob?,
        gui_imports: gui_imports?,
    })
}

fn parse_changed_graph_file_entry(
    parser: &mut FlatJsonParser<'_>,
) -> Option<ChangedGraphFileEntry> {
    parser.skip_ws();
    if parser.bump_byte()? != b'{' {
        return None;
    }
    let mut size = None;
    let mut mtime_ns = None;
    let mut imports = None;
    let mut test_meta = None;
    let mut conftest_meta = None;
    loop {
        parser.skip_ws();
        match parser.peek()? {
            b'}' => {
                parser.bump_byte();
                break;
            }
            b'"' => {}
            _ => return None,
        }
        let field = parser.parse_string()?;
        expect_json_colon(parser)?;
        parser.skip_ws();
        match field.as_str() {
            "size" => size = Some(parse_uint_token(parser)?),
            "mtime_ns" => mtime_ns = Some(parse_uint_token(parser)? as u128),
            "imports" => imports = Some(parse_string_vec(parser)?),
            "test" => {
                test_meta = if parse_nullable_object(parser)? {
                    Some(parse_cached_test_meta(parser)?)
                } else {
                    None
                }
            }
            "conftest" => {
                conftest_meta = if parse_nullable_object(parser)? {
                    Some(parse_cached_conftest_meta(parser)?)
                } else {
                    None
                }
            }
            _ => return None,
        }
        parser.skip_ws();
        match parser.bump_byte()? {
            b',' => continue,
            b'}' => break,
            _ => return None,
        }
    }
    Some(ChangedGraphFileEntry {
        size: size?,
        mtime_ns: mtime_ns?,
        imports: imports?,
        test_meta,
        conftest_meta,
    })
}

fn parse_changed_graph_cache(content: &str) -> Option<ChangedGraphCache> {
    let mut parser = FlatJsonParser::new(content);
    parser.skip_ws();
    if parser.bump_byte()? != b'{' {
        return None;
    }
    let mut version = None;
    let mut files = Some(HashMap::new());
    parser.skip_ws();
    if parser.peek() == Some(b'}') {
        return None;
    }
    loop {
        parser.skip_ws();
        if parser.peek()? != b'"' {
            return None;
        }
        let field = parser.parse_string()?;
        expect_json_colon(&mut parser)?;
        parser.skip_ws();
        match field.as_str() {
            "version" => version = Some(parse_uint_token(&mut parser)? as u32),
            "files" => {
                if parser.bump_byte()? != b'{' {
                    return None;
                }
                let files_map = files.as_mut()?;
                parser.skip_ws();
                if parser.peek() == Some(b'}') {
                    parser.bump_byte();
                } else {
                    loop {
                        parser.skip_ws();
                        let key = parser.parse_string()?;
                        expect_json_colon(&mut parser)?;
                        let entry = parse_changed_graph_file_entry(&mut parser)?;
                        files_map.insert(key, entry);
                        parser.skip_ws();
                        match parser.bump_byte()? {
                            b',' => continue,
                            b'}' => break,
                            _ => return None,
                        }
                    }
                }
            }
            _ => return None,
        }
        parser.skip_ws();
        match parser.bump_byte()? {
            b',' => continue,
            b'}' => break,
            _ => return None,
        }
    }
    parser.skip_ws();
    if !parser.rest().is_empty() || version? != CHANGED_GRAPH_CACHE_VERSION {
        return None;
    }
    Some(ChangedGraphCache {
        files: files.take()?,
    })
}

fn load_changed_graph_cache(path: &Path) -> Option<ChangedGraphCache> {
    let content = fs::read_to_string(path).ok()?;
    parse_changed_graph_cache(&content)
}

fn save_changed_graph_cache(
    path: &Path,
    files: &BTreeMap<String, ChangedGraphFileEntry>,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create changed-graph cache directory {}: {e}",
                    parent.display()
                )
            })?;
        }
    }
    let out = serialize_changed_graph_cache(files);
    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(".changed-graph");
    let tmp_name = format!(".{file_name}.tmp-{}-{nanos}-{seq}", std::process::id());
    let tmp_path = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    };
    fs::write(&tmp_path, out).map_err(|e| {
        format!(
            "failed to write temp changed-graph cache {}: {e}",
            tmp_path.display()
        )
    })?;
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to replace changed-graph cache {}: {e}",
            path.display()
        ));
    }
    Ok(())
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
        None,
    )
}

/// Discover test files affected by changed files in Git, reusing `cached_pyproject`
/// when `pyproject.toml` was already read while loading `[tool.fast-pytest]`.
#[cfg(test)]
pub fn discover_changed_tests_with_cached_pyproject(
    root: &Path,
    search_paths: &[PathBuf],
    serial_patterns: &[String],
    base_ref: Option<&str>,
    cache_file: &Path,
    cached_pyproject: Option<&str>,
    cli_norecursedirs: Option<&[String]>,
) -> Result<Vec<TestFile>, String> {
    let overrides = PytestOverrides {
        norecursedirs: cli_norecursedirs.map(|cli| cli.to_vec()),
        ..Default::default()
    };
    discover_changed_tests_with_overrides(
        root,
        search_paths,
        serial_patterns,
        base_ref,
        cache_file,
        cached_pyproject,
        &overrides,
    )
}

/// Discover changed test files using forwarded pytest CLI config overrides.
#[cfg(test)]
pub fn discover_changed_tests_with_overrides(
    root: &Path,
    search_paths: &[PathBuf],
    serial_patterns: &[String],
    base_ref: Option<&str>,
    cache_file: &Path,
    cached_pyproject: Option<&str>,
    overrides: &PytestOverrides,
) -> Result<Vec<TestFile>, String> {
    discover_changed_tests_with_overrides_and_cache(
        root,
        search_paths,
        serial_patterns,
        base_ref,
        cache_file,
        cached_pyproject,
        overrides,
        true,
    )
}

/// Discover changed test files, optionally reusing the persistent reverse-import-graph
/// sidecar cache derived from `cache_file`.
#[allow(clippy::too_many_arguments)]
pub fn discover_changed_tests_with_overrides_and_cache(
    root: &Path,
    search_paths: &[PathBuf],
    serial_patterns: &[String],
    base_ref: Option<&str>,
    cache_file: &Path,
    cached_pyproject: Option<&str>,
    overrides: &PytestOverrides,
    use_persistent_cache: bool,
) -> Result<Vec<TestFile>, String> {
    let ignored_cache_keys = relative_to_root(root, cache_file)
        .map(|rel| normalize_rel_path(&rel))
        .filter(|s| !s.is_empty())
        .map(|key| {
            let mut graph = key.clone();
            graph.push_str(".changed-graph");
            vec![key, graph]
        })
        .unwrap_or_default();

    let changed_files = collect_git_changed_files(root, base_ref, &ignored_cache_keys)?;
    if changed_files.is_empty() {
        return Ok(Vec::new());
    }

    let pytest_cfg = load_pytest_config_with_overrides(root, cached_pyproject, overrides);

    if changed_files
        .iter()
        .any(|f| FULL_RUN_TRIGGERS.contains(&f.as_str()))
    {
        return discover_test_files_with_config(root, search_paths, serial_patterns, &pytest_cfg);
    }

    let roots_to_walk = resolve_walk_targets(root, search_paths, &pytest_cfg)?;
    let mut explicit_file_keys: HashSet<String> = HashSet::new();
    let mut explicit_dir_roots: Vec<PathBuf> = Vec::new();
    let mut explicit_dir_keys: BTreeSet<String> = BTreeSet::new();
    let mut dir_prefixes: Vec<String> = Vec::new();
    let mut node_targets: BTreeMap<String, String> = BTreeMap::new();
    let mut walk_all_dirs = false;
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
            explicit_dir_keys.insert(norm);
        } else {
            dir_prefixes.push(format!("{norm}/"));
            explicit_dir_roots.push(r.clone());
            explicit_dir_keys.insert(norm);
        }
    }

    struct PyCandidate {
        key: String,
        path: PathBuf,
        is_test_in_scope: bool,
        conftest_dir: Option<String>,
    }

    #[derive(Clone)]
    struct TestMetadata {
        is_serial: bool,
        test_nodes: BTreeSet<String>,
        split_safe: bool,
    }

    let mut interner = FileInterner::default();
    let mut target_to_importers: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut conftest_dirs: BTreeSet<String> = BTreeSet::new();
    let mut conftest_meta_by_dir: HashMap<String, ConftestMetadata> = HashMap::new();
    let mut candidates: Vec<PyCandidate> = Vec::new();
    let mut candidate_keys: HashSet<String> = HashSet::new();
    let graph_cache_path = changed_graph_cache_path(cache_file);
    let cached_graph = if use_persistent_cache {
        load_changed_graph_cache(&graph_cache_path)
            .map(|cache| cache.files)
            .unwrap_or_default()
    } else {
        HashMap::new()
    };

    let data_matcher = ChangedDataMatcher::from_changed_files(&changed_files);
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
        let in_dir_scope = matches_python_files(&python_files, name, &key)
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
        if crate::discovery::dir_is_pruned_from_root(root, dir_root, &norecursedirs) {
            walk_files(root, dir_root, &norecursedirs, &mut push_candidate)?;
        }
    }

    // Phase 1: single repo-wide pass. Files whose (size, mtime) match the persistent
    // graph cache reuse their imports/test/conftest metadata without re-reading or
    // re-lexing; new/modified files are parsed and written back. Data-file matching still
    // reads source when non-Python files changed, but reuses cached parse metadata.
    let cached_graph_ref = &cached_graph;
    let analyzed = map_maybe_parallel(&candidates, PARALLEL_READ_THRESHOLD, |cand| {
        let stamp = file_stamp(&cand.path);
        let cached = stamp.and_then(|(size, mtime_ns)| {
            cached_graph_ref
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
                    test_meta_parsed = Some(TestMetadata {
                        is_serial: analysis.is_serial,
                        test_nodes: analysis.test_nodes,
                        split_safe: analysis.split_safe,
                    });
                } else if needs_imports {
                    import_targets = Some(extract_import_targets(&src, &cand.key));
                }
            }
            if needs_conftest_meta {
                conftest_meta = Some(analyze_conftest(&src));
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
            (Some(imports), None, conftest_meta) => {
                let test_meta = if cand.is_test_in_scope {
                    cached_test_meta.map(|meta| TestMetadata {
                        is_serial: meta.is_serial,
                        test_nodes: meta.test_nodes,
                        split_safe: meta.split_safe,
                    })
                } else {
                    None
                };
                (imports, test_meta, conftest_meta)
            }
            (None, Some(test_meta), conftest_meta) => {
                let imports = cached_imports.unwrap_or_default();
                (imports, Some(test_meta), conftest_meta)
            }
            (None, None, conftest_meta) => {
                let imports = cached_imports.unwrap_or_default();
                let test_meta = if cand.is_test_in_scope {
                    cached_test_meta.map(|meta| TestMetadata {
                        is_serial: meta.is_serial,
                        test_nodes: meta.test_nodes,
                        split_safe: meta.split_safe,
                    })
                } else {
                    None
                };
                (imports, test_meta, conftest_meta)
            }
        };
        if conftest_meta.is_none() {
            conftest_meta = cached_conftest_meta.map(|meta| ConftestMetadata {
                blocks_splitting: meta.blocks_splitting,
                collect_ignore: meta.collect_ignore,
                collect_ignore_glob: meta.collect_ignore_glob,
                gui_imports: meta.gui_imports,
            });
        }
        let test_meta = if cand.is_test_in_scope && pattern_serial {
            Some(TestMetadata {
                is_serial: true,
                test_nodes: BTreeSet::new(),
                split_safe: false,
            })
        } else {
            raw_test_meta.clone()
        };

        let cache_entry = stamp.map(|(size, mtime_ns)| ChangedGraphFileEntry {
            size,
            mtime_ns,
            imports: import_targets.clone(),
            test_meta: raw_test_meta.as_ref().map(|meta| CachedTestMeta {
                is_serial: meta.is_serial,
                test_nodes: meta.test_nodes.clone(),
                split_safe: meta.split_safe,
            }),
            conftest_meta: conftest_meta.as_ref().map(|meta| CachedConftestMeta {
                blocks_splitting: meta.blocks_splitting,
                collect_ignore: meta.collect_ignore.clone(),
                collect_ignore_glob: meta.collect_ignore_glob.clone(),
                gui_imports: meta.gui_imports.clone(),
            }),
        });

        Ok::<_, String>((
            import_targets,
            test_meta,
            conftest_meta,
            direct_hits,
            dir_hits,
            cache_entry,
        ))
    });

    let mut all_test_ids: Vec<usize> = Vec::new();
    let mut test_files: HashMap<usize, (TestMetadata, Arc<BTreeSet<String>>)> = HashMap::new();
    let mut module_imports: HashMap<String, (u8, Arc<BTreeSet<String>>)> = HashMap::new();
    let mut graph_cache_entries: BTreeMap<String, ChangedGraphFileEntry> = BTreeMap::new();
    for (cand, entry) in candidates.into_iter().zip(analyzed) {
        let (import_targets, test_meta, conftest_meta, direct_hits, dir_hits, cache_entry) = entry?;
        if let Some(cache_entry) = cache_entry {
            graph_cache_entries.insert(cand.key.clone(), cache_entry);
        }
        let imports_rc = Arc::new(import_targets);
        let mod_rank = module_precedence(&cand.key);
        let canonical_mod = ModulePath::from_file_key(&cand.key).map(|m| m.canonical());
        let file_id = interner.intern(cand.key);

        if let (Some(norm_dir), Some(meta)) = (cand.conftest_dir, conftest_meta) {
            conftest_meta_by_dir.entry(norm_dir).or_insert(meta);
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

        for idx in direct_hits {
            data_direct_matches[idx].push(file_id);
        }
        for idx in dir_hits {
            if data_direct_matches[idx].is_empty() {
                data_dir_matches[idx].push(file_id);
            }
        }

        if let Some(meta) = test_meta {
            if test_files.insert(file_id, (meta, imports_rc)).is_none() {
                all_test_ids.push(file_id);
            }
        }
    }

    if use_persistent_cache {
        let _ = save_changed_graph_cache(&graph_cache_path, &graph_cache_entries);
    }
    drop(cached_graph);

    let mut extra_affected_ids: Vec<usize> = Vec::new();
    for idx in 0..data_matcher.len() {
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

    // Phase 2: reuse Phase 1 conftest and test metadata with zero disk re-reads or re-lexing.
    // The reverse-import graph in `module_imports` is already complete, so expansion can run
    // in parallel across selected tests while preserving sorted deterministic output order.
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
                    conftest_gui_imports.insert(norm_dir.clone(), meta.gui_imports.clone());
                }
                ignore_rules.push(&norm_dir, &meta.collect_ignore, &meta.collect_ignore_glob);
            }
            cursor = dir.parent();
        }
    }
    struct PendingSelected {
        original_key: String,
        key: String,
        meta: TestMetadata,
        import_targets: Arc<BTreeSet<String>>,
        conftest_dir: String,
        split_safe: bool,
    }

    let mut pending: Vec<PendingSelected> = Vec::with_capacity(selected_ids.len());
    for id in selected_ids {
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
            split_safe: item.split_safe,
        }
    });

    Ok(results)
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
    ignored_cache_keys: &[String],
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
        ignored_cache_keys,
        &mut changed,
    );

    // Committed changes since base_ref, if provided (--no-renames reports both old & new paths).
    if let Some(stdout) = diff_stdout {
        parse_nul_paths(&stdout, &repo_prefix, ignored_cache_keys, &mut changed);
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
    ignored_cache_keys: &[String],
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
        insert_if_relevant(&path, repo_prefix, ignored_cache_keys, out);

        // In `git status --porcelain -z`, rename ('R') and copy ('C') records are followed
        // by a second NUL-terminated path containing the original path.
        if matches!(x, b'R' | b'C') || matches!(y, b'R' | b'C') {
            if let Some(orig) = entries.next() {
                if !orig.is_empty() {
                    let orig_path = String::from_utf8_lossy(orig).replace('\\', "/");
                    insert_if_relevant(&orig_path, repo_prefix, ignored_cache_keys, out);
                }
            }
        }
    }
}

fn parse_nul_paths(
    stdout: &[u8],
    repo_prefix: &str,
    ignored_cache_keys: &[String],
    out: &mut BTreeSet<String>,
) {
    for entry in stdout.split(|&b| b == 0) {
        if entry.is_empty() {
            continue;
        }
        let path = String::from_utf8_lossy(entry).replace('\\', "/");
        insert_if_relevant(&path, repo_prefix, ignored_cache_keys, out);
    }
}

fn insert_if_relevant(
    git_path: &str,
    repo_prefix: &str,
    ignored_cache_keys: &[String],
    out: &mut BTreeSet<String>,
) {
    let Some(rel) = strip_repo_prefix(git_path, repo_prefix) else {
        return;
    };
    if !rel.is_empty() && !is_ignored_changed_file(rel, ignored_cache_keys) {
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

fn is_ignored_changed_file(path: &str, ignored_cache_keys: &[String]) -> bool {
    path == ".fast-pytest-cache.json"
        || path.ends_with("/.fast-pytest-cache.json")
        || ignored_cache_keys.iter().any(|key| path == key)
}

/// Generic directory names excluded from parent-directory fallback matching for non-Python files.
const GENERIC_PARENT_DIRS: &[&str] = &[
    "tests", "test", "src", "app", "docs", ".github", "scripts", "bench",
];

/// Directory-listing API calls that indicate a Python file dynamically loads files from a directory.
const DIR_SCAN_MARKERS: &[&str] = &[
    "glob(", "rglob(", "iterdir(", "listdir(", "scandir(", "os.walk(",
];

/// Threshold above which multi-pattern hash scanning replaces per-item substring checks.
const LINEAR_SCAN_THRESHOLD: usize = 8;

/// Grouped, indexed matcher for changed non-Python data/fixture/reference files.
///
/// Groups entries by extension and unique parent directory and indexes ASCII word stems,
/// template prefixes, and directory tokens so scanning stays `O(|src|)` even when hundreds
/// of non-Python files change in a single branch.
struct ChangedDataMatcher {
    count: usize,
    has_direct_match: Vec<AtomicBool>,
    ext_groups: Vec<ExtGroup>,
    /// Trie over present-extension suffixes for a single scan per source file.
    ext_trie: Vec<ExtTrieNode>,
    extensionless: Vec<ExtensionlessEntry>,
    global_word_prefixes: HashMap<String, Vec<(usize, usize)>>,
    min_global_prefix_len: usize,
    max_global_prefix_len: usize,
    dir_groups: Vec<DirGroup>,
    dir_name_to_id: HashMap<Vec<u8>, usize>,
    min_dir_len: usize,
    max_dir_len: usize,
    fallback_dir_ids: Vec<usize>,
}

struct ExtTrieNode {
    children: Vec<(u8, usize)>,
    group: Option<usize>,
}

struct ExtGroup {
    ext: String,
    stem_to_ids: HashMap<String, Vec<usize>>,
    min_stem_len: usize,
    max_stem_len: usize,
    fallback_direct: Vec<(usize, String)>,
    small_word_prefixes: Vec<(String, Vec<usize>)>,
    has_large_word_prefixes: bool,
    fallback_prefixes: Vec<(String, Vec<usize>)>,
    dir_ids: Vec<usize>,
}

struct ExtensionlessEntry {
    idx: usize,
    file_name: String,
    template_prefixes: Vec<String>,
}

struct DirGroup {
    name: String,
    members: Vec<(usize, Option<usize>)>,
}

impl ChangedDataMatcher {
    fn from_changed_files(changed_files: &BTreeSet<String>) -> Self {
        let mut ext_to_idx: HashMap<String, usize> = HashMap::new();
        let mut ext_groups: Vec<ExtGroup> = Vec::new();
        let mut ext_word_prefixes: Vec<HashMap<String, Vec<usize>>> = Vec::new();
        let mut ext_fallback_prefixes: Vec<HashMap<String, Vec<usize>>> = Vec::new();
        let mut ext_dir_seen: Vec<HashSet<usize>> = Vec::new();
        let mut extensionless: Vec<ExtensionlessEntry> = Vec::new();

        let mut dir_to_id: HashMap<String, usize> = HashMap::new();
        let mut dir_groups: Vec<DirGroup> = Vec::new();
        let mut dir_name_to_id: HashMap<Vec<u8>, usize> = HashMap::new();
        let mut min_dir_len = usize::MAX;
        let mut max_dir_len = 0;
        let mut fallback_dir_ids: Vec<usize> = Vec::new();

        let mut count = 0usize;

        for changed in changed_files {
            let Some(df) = ChangedDataFile::from_changed_path(changed) else {
                continue;
            };
            let idx = count;
            count += 1;

            let ext_idx = df.ext.as_ref().map(|ext| {
                if let Some(&i) = ext_to_idx.get(ext) {
                    i
                } else {
                    let i = ext_groups.len();
                    ext_to_idx.insert(ext.clone(), i);
                    ext_groups.push(ExtGroup {
                        ext: ext.clone(),
                        stem_to_ids: HashMap::new(),
                        min_stem_len: usize::MAX,
                        max_stem_len: 0,
                        fallback_direct: Vec::new(),
                        small_word_prefixes: Vec::new(),
                        has_large_word_prefixes: false,
                        fallback_prefixes: Vec::new(),
                        dir_ids: Vec::new(),
                    });
                    ext_word_prefixes.push(HashMap::new());
                    ext_fallback_prefixes.push(HashMap::new());
                    ext_dir_seen.push(HashSet::new());
                    i
                }
            });

            if let Some(dir_name) = df.parent_dir_name {
                let dir_id = if let Some(&id) = dir_to_id.get(&dir_name) {
                    id
                } else {
                    let id = dir_groups.len();
                    if dir_name
                        .bytes()
                        .any(|b| matches!(b, b'\'' | b'"' | b'/' | b'\\'))
                    {
                        fallback_dir_ids.push(id);
                    } else {
                        min_dir_len = min_dir_len.min(dir_name.len());
                        max_dir_len = max_dir_len.max(dir_name.len());
                        dir_name_to_id.insert(dir_name.as_bytes().to_vec(), id);
                    }
                    dir_to_id.insert(dir_name.clone(), id);
                    dir_groups.push(DirGroup {
                        name: dir_name,
                        members: Vec::new(),
                    });
                    id
                };
                dir_groups[dir_id].members.push((idx, ext_idx));
                if let Some(i) = ext_idx {
                    if ext_dir_seen[i].insert(dir_id) {
                        ext_groups[i].dir_ids.push(dir_id);
                    }
                }
            }

            if let Some(i) = ext_idx {
                let group = &mut ext_groups[i];
                if let Some(stem) = df
                    .file_name
                    .strip_suffix(group.ext.as_str())
                    .filter(|s| !s.is_empty() && s.bytes().all(is_filename_word_byte))
                {
                    group.min_stem_len = group.min_stem_len.min(stem.len());
                    group.max_stem_len = group.max_stem_len.max(stem.len());
                    group
                        .stem_to_ids
                        .entry(stem.to_string())
                        .or_default()
                        .push(idx);
                } else {
                    group.fallback_direct.push((idx, df.file_name));
                }

                for pfx in df.template_prefixes {
                    if !pfx.is_empty() && pfx.bytes().all(is_filename_word_byte) {
                        ext_word_prefixes[i].entry(pfx).or_default().push(idx);
                    } else {
                        ext_fallback_prefixes[i].entry(pfx).or_default().push(idx);
                    }
                }
            } else {
                extensionless.push(ExtensionlessEntry {
                    idx,
                    file_name: df.file_name,
                    template_prefixes: df.template_prefixes,
                });
            }
        }

        let mut global_word_prefixes: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
        let mut min_global_prefix_len = usize::MAX;
        let mut max_global_prefix_len = 0;

        for (i, group) in ext_groups.iter_mut().enumerate() {
            let word_map = std::mem::take(&mut ext_word_prefixes[i]);
            if word_map.len() > LINEAR_SCAN_THRESHOLD {
                group.has_large_word_prefixes = true;
                for (pfx, ids) in word_map {
                    min_global_prefix_len = min_global_prefix_len.min(pfx.len());
                    max_global_prefix_len = max_global_prefix_len.max(pfx.len());
                    let entry = global_word_prefixes.entry(pfx).or_default();
                    for id in ids {
                        entry.push((id, i));
                    }
                }
            } else {
                group.small_word_prefixes = word_map.into_iter().collect();
            }
            group.fallback_prefixes = std::mem::take(&mut ext_fallback_prefixes[i])
                .into_iter()
                .collect();
        }

        let has_direct_match = (0..count).map(|_| AtomicBool::new(false)).collect();
        let ext_trie = build_ext_trie(&ext_groups);

        Self {
            count,
            has_direct_match,
            ext_groups,
            ext_trie,
            extensionless,
            global_word_prefixes,
            min_global_prefix_len,
            max_global_prefix_len,
            dir_groups,
            dir_name_to_id,
            min_dir_len,
            max_dir_len,
            fallback_dir_ids,
        }
    }

    fn len(&self) -> usize {
        self.count
    }

    fn is_empty(&self) -> bool {
        self.count == 0
    }

    fn mark_direct(&self, idx: usize, direct_hits: &mut Vec<usize>) {
        self.has_direct_match[idx].store(true, Ordering::Relaxed);
        direct_hits.push(idx);
    }

    fn dir_group_has_open_member(
        &self,
        dir_id: usize,
        has_dir_scan: bool,
        ext_present: &[bool],
    ) -> bool {
        self.dir_groups[dir_id]
            .members
            .iter()
            .any(|&(idx, ext_idx)| {
                !self.has_direct_match[idx].load(Ordering::Relaxed)
                    && (has_dir_scan || ext_idx.is_some_and(|i| ext_present[i]))
            })
    }

    fn emit_dir_hits(
        &self,
        dir_id: usize,
        has_dir_scan: bool,
        ext_present: &[bool],
        dir_hits: &mut Vec<usize>,
    ) {
        for &(idx, ext_idx) in &self.dir_groups[dir_id].members {
            if !self.has_direct_match[idx].load(Ordering::Relaxed)
                && (has_dir_scan || ext_idx.is_some_and(|i| ext_present[i]))
            {
                dir_hits.push(idx);
            }
        }
    }

    fn match_source(&self, src: &str, direct_hits: &mut Vec<usize>, dir_hits: &mut Vec<usize>) {
        MATCH_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            self.match_source_with_scratch(src, &mut scratch, direct_hits, dir_hits);
        });
    }

    fn match_source_with_scratch(
        &self,
        src: &str,
        scratch: &mut MatchScratch,
        direct_hits: &mut Vec<usize>,
        dir_hits: &mut Vec<usize>,
    ) {
        let bytes = src.as_bytes();
        scratch.ext_present.clear();
        scratch.ext_present.resize(self.ext_groups.len(), false);
        let mut any_ext_present = false;
        let mut need_global_prefix_scan = false;

        // 1. Single pass over source dot positions via the extension trie: mark every
        //    extension group present in `src` and record direct stem matches.
        for dot in 0..bytes.len() {
            if bytes[dot] != b'.' {
                continue;
            }
            let mut node = 0usize;
            for (offset, &b) in bytes[dot..].iter().enumerate() {
                let Some((_, child)) = self.ext_trie[node]
                    .children
                    .iter()
                    .find(|(edge, _)| *edge == b)
                else {
                    break;
                };
                node = *child;
                let Some(group_idx) = self.ext_trie[node].group else {
                    continue;
                };
                let group = &self.ext_groups[group_idx];
                scratch.ext_present[group_idx] = true;
                any_ext_present = true;
                if group.stem_to_ids.is_empty() {
                    continue;
                }
                let ext_start = dot;
                let ext_end = ext_start + group.ext.len();
                debug_assert_eq!(ext_end - dot, offset + 1);
                let end_ok = ext_end == bytes.len()
                    || !(is_filename_word_byte(bytes[ext_end]) || bytes[ext_end] == b'.');
                if end_ok {
                    let mut s = ext_start;
                    while s > 0 && is_filename_word_byte(bytes[s - 1]) {
                        s -= 1;
                    }
                    let stem_len = ext_start - s;
                    if stem_len >= group.min_stem_len && stem_len <= group.max_stem_len {
                        if let Some(ids) = group.stem_to_ids.get(&src[s..ext_start]) {
                            for &idx in ids {
                                self.mark_direct(idx, direct_hits);
                            }
                        }
                    }
                }
            }
        }

        // 1b. Direct fallback matches and template prefixes for extensions present in `src`.
        for (i, group) in self.ext_groups.iter().enumerate() {
            if !scratch.ext_present[i] {
                continue;
            }
            for (idx, file_name) in &group.fallback_direct {
                if contains_filename_token(src, file_name) {
                    self.mark_direct(*idx, direct_hits);
                }
            }

            if group.has_large_word_prefixes {
                need_global_prefix_scan = true;
            } else {
                for (pfx, ids) in &group.small_word_prefixes {
                    if contains_template_prefix(src, pfx) {
                        for &idx in ids {
                            self.mark_direct(idx, direct_hits);
                        }
                    }
                }
            }

            for (pfx, ids) in &group.fallback_prefixes {
                if contains_template_prefix(src, pfx) {
                    for &idx in ids {
                        self.mark_direct(idx, direct_hits);
                    }
                }
            }
        }

        // Single-pass scan for template prefixes when any active extension has many distinct prefixes.
        if need_global_prefix_scan {
            for (end, &b) in bytes.iter().enumerate() {
                if !matches!(b, b'{' | b'%' | b'\'' | b'"') {
                    continue;
                }
                let mut s = end;
                while s > 0 && is_filename_word_byte(bytes[s - 1]) {
                    s -= 1;
                }
                let len = end - s;
                if len >= self.min_global_prefix_len && len <= self.max_global_prefix_len {
                    if let Some(entries) = self.global_word_prefixes.get(&src[s..end]) {
                        for &(idx, ext_idx) in entries {
                            if scratch.ext_present[ext_idx] {
                                self.mark_direct(idx, direct_hits);
                            }
                        }
                    }
                }
            }
        }

        // 2. Extensionless files (typically rare).
        for entry in &self.extensionless {
            if contains_filename_token(src, &entry.file_name)
                || entry
                    .template_prefixes
                    .iter()
                    .any(|pfx| contains_template_prefix(src, pfx))
            {
                self.mark_direct(entry.idx, direct_hits);
            }
        }

        // 3. Parent-directory fallback matches (deduplicated per unique directory name).
        if self.dir_groups.is_empty() {
            return;
        }
        let has_dir_scan = DIR_SCAN_MARKERS.iter().any(|m| src.contains(m));
        if !has_dir_scan && !any_ext_present {
            return;
        }

        let mut use_linear_scan = false;
        scratch.candidate_dirs_small.clear();
        if has_dir_scan {
            if self.dir_groups.len() > LINEAR_SCAN_THRESHOLD {
                use_linear_scan = true;
            } else {
                for dir_id in 0..self.dir_groups.len() {
                    scratch.candidate_dirs_small.push(dir_id);
                }
            }
        } else {
            // Only consider directories linked to extensions actually present in `src`.
            for (i, group) in self.ext_groups.iter().enumerate() {
                if !scratch.ext_present[i] {
                    continue;
                }
                if scratch.candidate_dirs_small.len() + group.dir_ids.len() > LINEAR_SCAN_THRESHOLD
                {
                    use_linear_scan = true;
                    break;
                }
                for &dir_id in &group.dir_ids {
                    if !scratch.candidate_dirs_small.contains(&dir_id) {
                        scratch.candidate_dirs_small.push(dir_id);
                    }
                }
            }
        }

        if use_linear_scan {
            if !self.dir_name_to_id.is_empty() {
                scratch.matched_dirs.clear();
                let mut seg_start: Option<usize> = None;
                for (i, &b) in bytes.iter().enumerate() {
                    if matches!(b, b'\'' | b'"' | b'/' | b'\\') {
                        if let Some(start) = seg_start {
                            let len = i - start;
                            if len >= self.min_dir_len && len <= self.max_dir_len {
                                if let Some(&dir_id) = self.dir_name_to_id.get(&bytes[start..i]) {
                                    if scratch.matched_dirs.insert(dir_id) {
                                        self.emit_dir_hits(
                                            dir_id,
                                            has_dir_scan,
                                            &scratch.ext_present,
                                            dir_hits,
                                        );
                                    }
                                }
                            }
                        }
                        seg_start = Some(i + 1);
                    }
                }
            }
            for &dir_id in &self.fallback_dir_ids {
                if self.dir_group_has_open_member(dir_id, has_dir_scan, &scratch.ext_present)
                    && contains_dir_token(src, &self.dir_groups[dir_id].name)
                {
                    self.emit_dir_hits(dir_id, has_dir_scan, &scratch.ext_present, dir_hits);
                }
            }
        } else {
            for &dir_id in &scratch.candidate_dirs_small {
                if self.dir_group_has_open_member(dir_id, has_dir_scan, &scratch.ext_present)
                    && contains_dir_token(src, &self.dir_groups[dir_id].name)
                {
                    self.emit_dir_hits(dir_id, has_dir_scan, &scratch.ext_present, dir_hits);
                }
            }
        }
    }
}

#[derive(Default)]
struct MatchScratch {
    ext_present: Vec<bool>,
    candidate_dirs_small: Vec<usize>,
    matched_dirs: HashSet<usize>,
}

thread_local! {
    static MATCH_SCRATCH: RefCell<MatchScratch> = RefCell::new(MatchScratch::default());
}

fn build_ext_trie(ext_groups: &[ExtGroup]) -> Vec<ExtTrieNode> {
    let mut trie = vec![ExtTrieNode {
        children: Vec::new(),
        group: None,
    }];
    for (group_idx, group) in ext_groups.iter().enumerate() {
        let mut node = 0usize;
        for &b in group.ext.as_bytes() {
            let child = if let Some(&(_, child)) =
                trie[node].children.iter().find(|(edge, _)| *edge == b)
            {
                child
            } else {
                let child = trie.len();
                trie.push(ExtTrieNode {
                    children: Vec::new(),
                    group: None,
                });
                trie[node].children.push((b, child));
                child
            };
            node = child;
        }
        trie[node].group = Some(group_idx);
    }
    trie
}

/// Precomputed match patterns for a changed non-Python data/fixture/reference file
/// (e.g. `.xlsx`, `.csv`, `.json`, `.yaml`, `.sql`, golden snapshots).
struct ChangedDataFile {
    file_name: String,
    ext: Option<String>,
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
        if contains_filename_token(src, &self.file_name) {
            return true;
        }
        if self.template_prefixes.is_empty() {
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
        let dir_hit = self
            .parent_dir_name
            .as_deref()
            .is_some_and(|dir| contains_dir_token(src, dir));
        if !dir_hit {
            return false;
        }
        if let Some(ext) = &self.ext {
            if src.contains(ext.as_str()) {
                return true;
            }
        }
        DIR_SCAN_MARKERS.iter().any(|m| src.contains(m))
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

    fn run_test_git(cwd: &Path, args: &[&str]) {
        let out = Command::new("git")
            .args(args)
            .env(
                "GIT_CONFIG_GLOBAL",
                if cfg!(windows) { "NUL" } else { "/dev/null" },
            )
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .current_dir(cwd)
            .output()
            .expect("run git");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    }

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
        parse_porcelain_z(raw.as_bytes(), "backend/", &[], &mut out);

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

        run_test_git(&repo_root, &["init", "-q"]);
        run_test_git(&repo_root, &["config", "user.email", "test@example.com"]);
        run_test_git(&repo_root, &["config", "user.name", "Test"]);

        fs::write(backend.join("src/old_mod.py"), "x = 1\n").unwrap();
        fs::write(repo_root.join("frontend/index.ts"), "export {};\n").unwrap();
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "initial"]);

        // 1. Staged rename inside backend/
        run_test_git(
            &repo_root,
            &["mv", "backend/src/old_mod.py", "backend/src/new_mod.py"],
        );
        // 2. Untracked nested directory with spaces inside backend/
        fs::create_dir_all(backend.join("tests/new feature")).unwrap();
        fs::write(
            backend.join("tests/new feature/test_added.py"),
            "def test_ok(): pass\n",
        )
        .unwrap();
        // 3. Unrelated change outside backend/
        fs::write(repo_root.join("frontend/index.ts"), "export const v = 2;\n").unwrap();

        let changed = collect_git_changed_files(&backend, None, &[]).unwrap();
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

        run_test_git(&repo_root, &["init", "-q"]);
        run_test_git(&repo_root, &["config", "user.email", "test@example.com"]);
        run_test_git(&repo_root, &["config", "user.name", "Test"]);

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
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "initial"]);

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

        run_test_git(&repo_root, &["init", "-q"]);
        run_test_git(&repo_root, &["config", "user.email", "test@example.com"]);
        run_test_git(&repo_root, &["config", "user.name", "Test"]);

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
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "initial"]);

        let cache = repo_root.join(".fast-pytest-cache.json");

        // 1. Editing README.md should select 0 tests.
        fs::write(repo_root.join("README.md"), "# Demo updated\n").unwrap();
        let selected = discover_changed_tests(&repo_root, &[], &[], None, &cache).unwrap();
        assert!(selected.is_empty());
        run_test_git(&repo_root, &["checkout", "--", "README.md"]);

        // 2. Editing sales_q1.xlsx referenced in app/loader.py propagates to tests/test_via_helper.py.
        fs::write(repo_root.join("data/inputs/sales_q1.xlsx"), b"v2").unwrap();
        let selected: Vec<String> = discover_changed_tests(&repo_root, &[], &[], None, &cache)
            .unwrap()
            .into_iter()
            .map(|t| t.key)
            .collect();
        assert_eq!(selected, vec!["tests/test_via_helper.py".to_string()]);
        run_test_git(&repo_root, &["checkout", "--", "data/inputs/sales_q1.xlsx"]);

        // 3. Editing ledger_eu.xlsx matches parametrized f'ledger_{entity}.xlsx'.
        fs::write(repo_root.join("data/inputs/ledger_eu.xlsx"), b"v2").unwrap();
        let selected: Vec<String> = discover_changed_tests(&repo_root, &[], &[], None, &cache)
            .unwrap()
            .into_iter()
            .map(|t| t.key)
            .collect();
        assert_eq!(selected, vec!["tests/test_ledger_param.py".to_string()]);
        run_test_git(
            &repo_root,
            &["checkout", "--", "data/inputs/ledger_eu.xlsx"],
        );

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
            &[],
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

        run_test_git(&repo_root, &["init", "-q"]);
        run_test_git(&repo_root, &["config", "user.email", "test@example.com"]);
        run_test_git(&repo_root, &["config", "user.name", "Test"]);

        fs::write(repo_root.join("src/a.py"), "x = 1\n").unwrap();
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "base"]);
        run_test_git(&repo_root, &["tag", "base-tag"]);

        fs::write(repo_root.join("src/a.py"), "x = 2\n").unwrap();
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "head change"]);

        let changed = collect_git_changed_files(&repo_root, Some("base-tag"), &[]).unwrap();
        assert_eq!(changed, BTreeSet::from(["src/a.py".to_string()]));
    }

    #[test]
    fn discover_changed_tests_should_disable_split_for_scoped_ancestor_conftest() {
        let _guard = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = _guard.path().to_path_buf();
        fs::create_dir_all(repo_root.join("tests/scoped/nested")).unwrap();
        fs::create_dir_all(repo_root.join("tests/func_only")).unwrap();

        run_test_git(&repo_root, &["init", "-q"]);
        run_test_git(&repo_root, &["config", "user.email", "test@example.com"]);
        run_test_git(&repo_root, &["config", "user.name", "Test"]);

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
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "init"]);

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

        run_test_git(&repo_root, &["init", "-q"]);
        run_test_git(&repo_root, &["config", "user.name", "Test User"]);
        run_test_git(&repo_root, &["config", "user.email", "test@example.com"]);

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
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "init"]);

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

        run_test_git(&repo_root, &["init", "-q"]);
        run_test_git(&repo_root, &["config", "user.name", "Test User"]);
        run_test_git(&repo_root, &["config", "user.email", "test@example.com"]);

        fs::create_dir_all(repo_root.join("tests")).unwrap();
        let conftest_path = repo_root.join("tests/conftest.py");
        let test_path = repo_root.join("tests/test_sample.py");
        fs::write(&conftest_path, "import pytest\n").unwrap();
        fs::write(&test_path, "def test_ok(): pass\n").unwrap();
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "init"]);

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
    fn module_precedence_should_prefer_module_file_over_package_init() {
        // Matches `LocalModuleResolver::probe_in_base`: `<mod>.py` wins over
        // `<mod>/__init__.py` deterministically in both root and `src/` tiers.
        assert!(module_precedence("pkg/sub.py") < module_precedence("pkg/sub/__init__.py"));
        assert!(module_precedence("src/pkg/sub.py") < module_precedence("src/pkg/sub/__init__.py"));
        // Root tier still takes precedence over `src/`.
        assert!(module_precedence("pkg/sub/__init__.py") < module_precedence("src/pkg/sub.py"));
        // Top-level module beats root package `__init__.py`.
        assert!(module_precedence("pkg.py") < module_precedence("pkg/__init__.py"));
    }

    #[test]
    fn discover_changed_tests_should_prefer_module_file_over_package_init_for_imports() {
        let repo = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = repo.path().to_path_buf();

        run_test_git(&repo_root, &["init", "-q"]);
        run_test_git(&repo_root, &["config", "user.name", "Test User"]);
        run_test_git(&repo_root, &["config", "user.email", "test@example.com"]);

        fs::create_dir_all(repo_root.join("pkg/sub")).unwrap();
        fs::create_dir_all(repo_root.join("tests")).unwrap();
        fs::write(repo_root.join("pkg/__init__.py"), "").unwrap();
        fs::write(repo_root.join("pkg/sub.py"), "import openpyxl\n").unwrap();
        fs::write(repo_root.join("pkg/sub/__init__.py"), "import tkinter\n").unwrap();
        fs::write(
            repo_root.join("tests/test_sub.py"),
            "import pkg.sub\ndef test_a(): pass\n",
        )
        .unwrap();
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "init"]);

        fs::write(repo_root.join("pkg/sub.py"), "import openpyxl\n# touch\n").unwrap();

        let cache_file = repo_root.join(".fast-pytest-cache.json");
        let tests = discover_changed_tests(&repo_root, &[], &[], None, &cache_file)
            .expect("discover changed tests");
        assert_eq!(tests.len(), 1);
        assert!(tests[0].affinity_imports.contains("openpyxl"));
        assert!(
            !tests[0].gui_imports.contains("tkinter"),
            "`pkg/sub.py` must shadow `pkg/sub/__init__.py` in the import graph"
        );
    }

    #[test]
    fn discover_changed_tests_should_reuse_phase1_imports_with_root_precedence() {
        let repo = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = repo.path().to_path_buf();

        run_test_git(&repo_root, &["init", "-q"]);
        run_test_git(&repo_root, &["config", "user.name", "Test User"]);
        run_test_git(&repo_root, &["config", "user.email", "test@example.com"]);

        fs::create_dir_all(repo_root.join("src")).unwrap();
        fs::create_dir_all(repo_root.join("tests")).unwrap();
        fs::write(repo_root.join("shared.py"), "import openpyxl\n").unwrap();
        fs::write(repo_root.join("src/shared.py"), "import polars\n").unwrap();
        fs::write(
            repo_root.join("tests/test_shared.py"),
            "import shared\nimport tkinter\ndef test_a(): pass\ndef test_b(): pass\n",
        )
        .unwrap();
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "init"]);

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

    #[test]
    fn changed_data_matcher_should_match_large_sets_and_edge_cases() {
        let mut changed = BTreeSet::new();
        // > LINEAR_SCAN_THRESHOLD distinct stems, template prefixes, and directories.
        for i in 0..16 {
            changed.insert(format!("bundle_{i:02}/item{i:02}_v1.json"));
        }
        // Fallback direct cases: dot in stem, space, non-ASCII, extensionless.
        changed.insert("dotted_dir/a.b.csv".to_string());
        changed.insert("spaced_dir/my data.csv".to_string());
        changed.insert("donn\u{00e9}es/r\u{00e9}sum\u{00e9}.csv".to_string());
        changed.insert("raw_dir/Makefile".to_string());

        let matcher = ChangedDataMatcher::from_changed_files(&changed);

        let check = |src: &str| -> (Vec<usize>, Vec<usize>) {
            let mut direct = Vec::new();
            let mut dir = Vec::new();
            matcher.match_source(src, &mut direct, &mut dir);
            (direct, dir)
        };

        // 1. Exact filename with word boundary check (and `cfg.item05_v1.json` dot prefix).
        let (d, dir) = check("load('ref_item05_v1.json')");
        assert!(
            d.is_empty() && dir.is_empty(),
            "must not match prefixed stem"
        );
        let (d, _) = check("load(cfg.item05_v1.json)");
        assert_eq!(d.len(), 1, "expected exact match after attribute dot");

        // 2. Large-set template prefix match (triggers global_word_prefixes scan).
        let (d, _) = check("p = f'item12_{env}.json'");
        assert_eq!(d.len(), 1, "expected template prefix match");
        let (d, _) = check("p = f'ref_item12_{env}.json'");
        assert!(d.is_empty(), "must not match prefixed template");

        // 3. Large-set directory linear scan match (with ext or DIR_SCAN_MARKERS).
        let (d, dir) = check("for f in Path('bundle_09').glob('*'): pass");
        assert!(
            d.is_empty() && !dir.is_empty(),
            "expected dir fallback via glob"
        );

        // 4. Non-ASCII dir fallback match BEFORE direct match, then verify direct matches.
        let (_, dir) = check("list(Path('donn\u{00e9}es').iterdir())");
        assert!(!dir.is_empty(), "expected non-ASCII dir fallback match");
        let (d, _) = check("open('a.b.csv')");
        assert_eq!(d.len(), 1, "expected dotted-stem match");
        let (d, _) = check("open('my data.csv')");
        assert_eq!(d.len(), 1, "expected spaced-filename match");
        let (d, _) = check("open('r\u{00e9}sum\u{00e9}.csv')");
        assert_eq!(d.len(), 1, "expected non-ASCII filename match");
        let (d, _) = check("read('Makefile')");
        assert_eq!(d.len(), 1, "expected extensionless filename match");
        let (_, dir_after) = check("list(Path('donn\u{00e9}es').iterdir())");
        assert!(
            dir_after.is_empty(),
            "dir fallback must be skipped after direct match"
        );
    }

    #[test]
    fn changed_data_matcher_should_match_all_extension_groups_in_single_pass() {
        let mut changed = BTreeSet::new();
        for i in 0..4 {
            changed.insert(format!("data/input_{i}.csv"));
            changed.insert(format!("data/input_{i}.json"));
            changed.insert(format!("data/input_{i}.xlsx"));
        }
        // Mixed fallback-direct and template-prefix files across extensions.
        changed.insert("data/my report.csv".to_string());
        changed.insert("data/dotted.v2.json".to_string());
        changed.insert("data/a.b.xlsx".to_string());
        changed.insert("data/ledger_2024.csv".to_string());
        changed.insert("data/ledger_2024.json".to_string());

        let matcher = ChangedDataMatcher::from_changed_files(&changed);
        let mut direct = Vec::new();
        let mut dir = Vec::new();
        let src = concat!(
            "a = 'input_0.csv'; b = 'input_1.json'; c = 'input_2.xlsx'; ",
            "d = f'ledger_{year}.csv'; e = f'ledger_{year}.json'; ",
            "g = 'my report.csv'; h = 'dotted.v2.json'; i = 'a.b.xlsx'",
        );
        matcher.match_source(src, &mut direct, &mut dir);
        // Every single extension group must be marked present and its stems matched.
        for expected in [
            "data/input_0.csv",
            "data/input_1.json",
            "data/input_2.xlsx",
            "data/ledger_2024.csv",
            "data/ledger_2024.json",
            "data/my report.csv",
            "data/dotted.v2.json",
            "data/a.b.xlsx",
        ] {
            let idx = ChangedDataFile::from_changed_path(expected)
                .and_then(|df| {
                    changed
                        .iter()
                        .position(|path| *path == expected)
                        .map(|pos| (df, pos))
                })
                .map(|(_, pos)| pos)
                .expect("changed path");
            assert!(
                direct.contains(&idx),
                "single-pass matcher missed {expected}; direct={direct:?}, changed={changed:?}"
            );
        }
        assert!(dir.is_empty(), "no directory fallback expected: {dir:?}");
    }

    #[test]
    fn changed_data_matcher_should_skip_dir_fallback_once_direct_hit_exists() {
        let changed = BTreeSet::from(["golden_sheets/case_01.xlsx".to_string()]);
        let matcher = ChangedDataMatcher::from_changed_files(&changed);

        let mut direct = Vec::new();
        let mut dir = Vec::new();
        matcher.match_source("load('case_01.xlsx')", &mut direct, &mut dir);
        assert_eq!(direct, vec![0]);
        assert!(dir.is_empty());

        let mut direct2 = Vec::new();
        let mut dir2 = Vec::new();
        matcher.match_source(
            "list(Path('golden_sheets').glob('*.xlsx'))",
            &mut direct2,
            &mut dir2,
        );
        assert!(direct2.is_empty());
        assert!(dir2.is_empty());
    }

    #[test]
    fn discover_changed_tests_should_respect_conftest_collect_ignore_from_phase1() {
        let repo = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = repo.path().to_path_buf();

        run_test_git(&repo_root, &["init", "-q"]);
        run_test_git(&repo_root, &["config", "user.name", "Test User"]);
        run_test_git(&repo_root, &["config", "user.email", "test@example.com"]);

        fs::create_dir_all(repo_root.join("tests/suite")).unwrap();
        fs::write(
            repo_root.join("tests/suite/conftest.py"),
            "collect_ignore = ['test_ignored.py']\n",
        )
        .unwrap();
        fs::write(
            repo_root.join("tests/suite/test_ignored.py"),
            "def test_skip(): pass\n",
        )
        .unwrap();
        fs::write(
            repo_root.join("tests/suite/test_kept.py"),
            "def test_run(): pass\n",
        )
        .unwrap();
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "init"]);

        fs::write(
            repo_root.join("tests/suite/test_ignored.py"),
            "def test_skip(): pass\n# changed\n",
        )
        .unwrap();
        fs::write(
            repo_root.join("tests/suite/test_kept.py"),
            "def test_run(): pass\n# changed\n",
        )
        .unwrap();

        let cache = repo_root.join(".fast-pytest-cache.json");
        let tests = discover_changed_tests(&repo_root, &[], &[], None, &cache).unwrap();
        let keys: Vec<String> = tests.into_iter().map(|t| t.key).collect();
        assert_eq!(keys, vec!["tests/suite/test_kept.py".to_string()]);
    }

    #[test]
    fn changed_data_matcher_should_match_fallback_tokens_across_multiple_extensions() {
        let mut changed = BTreeSet::new();
        changed.insert("data/my report.csv".to_string());
        changed.insert("data/dotted.v2.json".to_string());
        changed.insert("data/a.b.xlsx".to_string());
        changed.insert("data/ledger_2024.csv".to_string());
        changed.insert("data/ledger_2024.json".to_string());
        changed.insert("data/other_2024.xlsx".to_string());
        let matcher = ChangedDataMatcher::from_changed_files(&changed);

        let mut direct = Vec::new();
        let mut dir = Vec::new();
        let src = concat!(
            "p1 = 'my report.csv'\np2 = 'dotted.v2.json'\np3 = 'a.b.xlsx'\n",
            "p4 = f'ledger_{year}.csv'\np5 = f'ledger_{year}.json'\n",
            "p6 = f'other_{year}.xlsx'\n",
        );
        matcher.match_source(src, &mut direct, &mut dir);
        direct.sort_unstable();
        direct.dedup();
        let expected: Vec<usize> = (0..changed.len()).collect();
        assert_eq!(direct, expected);
        assert!(dir.is_empty());
    }

    #[test]
    fn changed_graph_cache_should_roundtrip_parse_and_reject_corruption() {
        let mut cache_files = BTreeMap::new();
        cache_files.insert(
            "pkg/mod.py".to_string(),
            ChangedGraphFileEntry {
                size: 123,
                mtime_ns: 456,
                imports: BTreeSet::from(["pandas".to_string(), "pkg.helper".to_string()]),
                test_meta: Some(CachedTestMeta {
                    is_serial: true,
                    test_nodes: BTreeSet::from(["tests/test_x.py::test_a".to_string()]),
                    split_safe: false,
                }),
                conftest_meta: Some(CachedConftestMeta {
                    blocks_splitting: true,
                    collect_ignore: vec!["ignored.py".to_string()],
                    collect_ignore_glob: vec!["*_skip.py".to_string()],
                    gui_imports: BTreeSet::from(["tkinter".to_string()]),
                }),
            },
        );
        let serialized = serialize_changed_graph_cache(&cache_files);
        let parsed = parse_changed_graph_cache(&serialized).expect("valid cache");
        let entry = parsed.files.get("pkg/mod.py").expect("entry");
        assert_eq!(entry.size, 123);
        assert_eq!(entry.mtime_ns, 456);
        assert_eq!(
            entry.imports,
            BTreeSet::from(["pandas".to_string(), "pkg.helper".to_string()])
        );
        let test = entry.test_meta.as_ref().expect("test meta");
        assert!(test.is_serial);
        assert!(!test.split_safe);
        assert_eq!(
            test.test_nodes,
            BTreeSet::from(["tests/test_x.py::test_a".to_string()])
        );
        let conftest = entry.conftest_meta.as_ref().expect("conftest meta");
        assert!(conftest.blocks_splitting);
        assert_eq!(conftest.collect_ignore, vec!["ignored.py".to_string()]);
        assert_eq!(conftest.collect_ignore_glob, vec!["*_skip.py".to_string()]);

        for bad in [
            "",
            "{",
            "{\"version\":999,\"files\":{}}",
            "{\"version\":1,\"files\":{\"a.py\":{\"size\":1,\"mtime_ns\":2,\"imports\":[],\"test\":null,\"conftest\":{\"blocks_splitting\":true,\"collect_ignore\":[],\"collect_ignore_glob\":[],\"extra\":1}}}}",
            "{\"version\":1,\"files\":{\"a.py\":{\"size\":1,\"mtime_ns\":2,\"imports\":[\"x\"],\"test\":null}}} trailing",
        ] {
            assert!(
                parse_changed_graph_cache(bad).is_none(),
                "expected invalid cache to be rejected: {bad:?}"
            );
        }
        assert!(load_changed_graph_cache(Path::new("definitely-missing-changed-graph")).is_none());
    }

    #[test]
    fn discover_changed_tests_should_reuse_changed_graph_cache_and_invalidate_on_mtime_or_size() {
        let repo = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = repo.path().to_path_buf();
        run_test_git(&repo_root, &["init", "-q"]);
        run_test_git(&repo_root, &["config", "user.name", "Test User"]);
        run_test_git(&repo_root, &["config", "user.email", "test@example.com"]);

        fs::create_dir_all(repo_root.join("pkg")).unwrap();
        fs::create_dir_all(repo_root.join("tests")).unwrap();
        fs::write(repo_root.join("pkg/__init__.py"), "").unwrap();
        fs::write(repo_root.join("pkg/helper.py"), "VALUE = 1\n").unwrap();
        fs::write(
            repo_root.join("tests/test_helper.py"),
            "import pkg.helper\ndef test_h(): pass\n",
        )
        .unwrap();
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "init"]);

        fs::write(repo_root.join("pkg/helper.py"), "VALUE = 2\n").unwrap();
        let cache_file = repo_root.join(".fast-pytest-cache.json");
        let graph_path = changed_graph_cache_path(&cache_file);
        let prefs = PytestOverrides {
            norecursedirs: None,
            ..Default::default()
        };

        let first = discover_changed_tests_with_overrides_and_cache(
            &repo_root,
            &[],
            &[],
            None,
            &cache_file,
            None,
            &prefs,
            true,
        )
        .expect("first discovery");
        assert_eq!(first.len(), 1);
        assert!(first[0].affinity_imports.contains("pkg"));
        let first_cache = load_changed_graph_cache(&graph_path).expect("cache written");
        let first_entry = first_cache
            .files
            .get("pkg/helper.py")
            .expect("helper entry");
        let first_mtime = first_entry.mtime_ns;

        // Warm hit: unchanged file stamps reuse cache; result stays identical.
        let second = discover_changed_tests_with_overrides_and_cache(
            &repo_root,
            &[],
            &[],
            None,
            &cache_file,
            None,
            &prefs,
            true,
        )
        .expect("warm discovery");
        assert_eq!(
            first.iter().map(|t| &t.key).collect::<Vec<_>>(),
            second.iter().map(|t| &t.key).collect::<Vec<_>>()
        );
        assert_eq!(
            load_changed_graph_cache(&graph_path)
                .unwrap()
                .files
                .get("pkg/helper.py")
                .unwrap()
                .mtime_ns,
            first_mtime
        );

        // Touch with same content/size but new mtime -> cache entry refreshes (miss on stamp,
        // re-parse succeeds, second run uses the new stamp).
        fs::write(
            repo_root.join("pkg/helper.py"),
            "VALUE = 2 # timestamp bump\n",
        )
        .unwrap();
        let third = discover_changed_tests_with_overrides_and_cache(
            &repo_root,
            &[],
            &[],
            None,
            &cache_file,
            None,
            &prefs,
            true,
        )
        .expect("mtime-invalidated discovery");
        assert_eq!(third.len(), 1);
        let third_entry = load_changed_graph_cache(&graph_path)
            .unwrap()
            .files
            .get("pkg/helper.py")
            .cloned()
            .expect("updated helper entry");
        assert_ne!(third_entry.mtime_ns, first_mtime);

        // Corrupt the sidecar cache: --changed discovery must fall back to a full scan.
        fs::write(&graph_path, "{not valid json").unwrap();
        let fourth = discover_changed_tests_with_overrides_and_cache(
            &repo_root,
            &[],
            &[],
            None,
            &cache_file,
            None,
            &prefs,
            true,
        )
        .expect("corrupt cache fallback discovery");
        assert_eq!(fourth.len(), 1);
        assert!(load_changed_graph_cache(&graph_path).is_some());

        // Disabling persistent cache must neither read nor write the sidecar.
        fs::remove_file(&graph_path).unwrap();
        let _ = discover_changed_tests_with_overrides_and_cache(
            &repo_root,
            &[],
            &[],
            None,
            &cache_file,
            None,
            &prefs,
            false,
        )
        .expect("disabled cache discovery");
        assert!(!graph_path.exists());
    }

    #[test]
    fn changed_file_ignoring_should_skip_cache_and_graph_sidecar_paths() {
        let keys = vec![
            ".fast-pytest-cache.json".to_string(),
            ".fast-pytest-cache.json.changed-graph".to_string(),
        ];
        assert!(is_ignored_changed_file(".fast-pytest-cache.json", &keys));
        assert!(is_ignored_changed_file(
            ".fast-pytest-cache.json.changed-graph",
            &keys
        ));
        assert!(is_ignored_changed_file(
            "backend/.fast-pytest-cache.json",
            &keys
        ));
        assert!(!is_ignored_changed_file("src/module.py", &keys));
    }

    #[test]
    fn collect_git_changed_files_should_ignore_changed_graph_sidecar() {
        let repo = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = repo.path().to_path_buf();
        run_test_git(&repo_root, &["init", "-q"]);
        run_test_git(&repo_root, &["config", "user.name", "Test User"]);
        run_test_git(&repo_root, &["config", "user.email", "test@example.com"]);
        fs::write(repo_root.join("a.py"), "x = 1\n").unwrap();
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "init"]);
        let ignored = vec![
            ".fast-pytest-cache.json".to_string(),
            ".fast-pytest-cache.json.changed-graph".to_string(),
        ];
        fs::write(
            repo_root.join(".fast-pytest-cache.json.changed-graph"),
            "{}",
        )
        .unwrap();
        fs::write(repo_root.join(".fast-pytest-cache.json"), "{}").unwrap();
        let changed = collect_git_changed_files(&repo_root, None, &ignored).unwrap();
        assert!(changed.is_empty(), "sidecar must be ignored: {changed:?}");
    }

    #[test]
    fn discover_changed_tests_should_skip_default_and_cli_norecursedirs() {
        let repo = crate::process::TempDir::create().expect("create temp repo");
        let repo_root = repo.path().to_path_buf();

        run_test_git(&repo_root, &["init", "-q"]);
        run_test_git(&repo_root, &["config", "user.name", "Test User"]);
        run_test_git(&repo_root, &["config", "user.email", "test@example.com"]);

        fs::create_dir_all(repo_root.join("tests")).unwrap();
        fs::create_dir_all(repo_root.join(".worktrees/feat")).unwrap();
        fs::create_dir_all(repo_root.join("worktrees/feat")).unwrap();
        fs::write(repo_root.join("tests/test_real.py"), "def test_r(): pass\n").unwrap();
        fs::write(
            repo_root.join(".worktrees/feat/test_hidden.py"),
            "def test_h(): pass\n",
        )
        .unwrap();
        fs::write(
            repo_root.join("worktrees/feat/test_plain.py"),
            "def test_p(): pass\n",
        )
        .unwrap();
        run_test_git(&repo_root, &["add", "."]);
        run_test_git(&repo_root, &["commit", "-q", "-m", "init"]);

        fs::write(
            repo_root.join("tests/test_real.py"),
            "def test_r(): pass\n# changed\n",
        )
        .unwrap();
        fs::write(
            repo_root.join(".worktrees/feat/test_hidden.py"),
            "def test_h(): pass\n# changed\n",
        )
        .unwrap();
        fs::write(
            repo_root.join("worktrees/feat/test_plain.py"),
            "def test_p(): pass\n# changed\n",
        )
        .unwrap();

        let cache = repo_root.join(".fast-pytest-cache.json");
        let default_keys: Vec<String> = discover_changed_tests(&repo_root, &[], &[], None, &cache)
            .unwrap()
            .into_iter()
            .map(|t| t.key)
            .collect();
        assert_eq!(
            default_keys,
            vec![
                "tests/test_real.py".to_string(),
                "worktrees/feat/test_plain.py".to_string(),
            ]
        );

        let cli = vec![".*".to_string(), "worktrees".to_string()];
        let cli_keys: Vec<String> = discover_changed_tests_with_cached_pyproject(
            &repo_root,
            &[],
            &[],
            None,
            &cache,
            None,
            Some(&cli),
        )
        .unwrap()
        .into_iter()
        .map(|t| t.key)
        .collect();
        assert_eq!(cli_keys, vec!["tests/test_real.py".to_string()]);
    }
}
