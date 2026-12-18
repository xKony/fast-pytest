use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::imports::extract_affinity_imports;
use crate::pytest_config::{load_pytest_config, PytestConfig};

/// Directories skipped during recursive file discovery.
const IGNORED_DIRS: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".eggs",
    "target",
    "dist",
    "build",
    ".generated-suite",
];

/// Metadata collected for a single Python test file without executing Python.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestFile {
    /// Forward-slash relative path from repository root (used as stable cache key).
    pub key: String,
    /// Top-level non-stdlib imported module names (used for import-affinity clustering).
    pub affinity_imports: BTreeSet<String>,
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

/// Returns true if a filename matches pytest's default test file discovery rules.
pub fn is_test_filename(name: &str) -> bool {
    name.ends_with(".py") && (name.starts_with("test_") || name.ends_with("_test.py"))
}

/// Recursively walk `dir`, invoking `on_file` for each file entry while skipping
/// `IGNORED_DIRS`, pytest's `norecursedirs`, and directory symlinks (preventing cycles).
pub fn walk_files(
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
            if IGNORED_DIRS.contains(&name.as_ref())
                || norecursedirs.iter().any(|pat| wildcard_match(pat, &name))
            {
                continue;
            }
            walk_files(&path, norecursedirs, on_file)?;
        } else if file_type.is_file() || (file_type.is_symlink() && path.is_file()) {
            on_file(&path, &name);
        }
    }

    Ok(())
}

/// Resolve the directories/files to walk based on explicit `search_paths` or `pytest_cfg.testpaths`.
pub fn resolve_walk_roots(
    root: &Path,
    search_paths: &[PathBuf],
    pytest_cfg: &PytestConfig,
) -> Result<Vec<PathBuf>, String> {
    if search_paths.is_empty() {
        let configured: Vec<PathBuf> = pytest_cfg
            .testpaths
            .iter()
            .map(|p| root.join(p))
            .filter(|p| p.exists())
            .collect();
        if configured.is_empty() {
            Ok(vec![root.to_path_buf()])
        } else {
            Ok(configured)
        }
    } else {
        let mut explicit = Vec::with_capacity(search_paths.len());
        for p in search_paths {
            let full = if p.is_absolute() {
                p.clone()
            } else {
                root.join(p)
            };
            if !full.exists() {
                return Err(format!("search path does not exist: {}", p.display()));
            }
            explicit.push(full);
        }
        Ok(explicit)
    }
}

/// Discover test files under `root` (restricted to `search_paths` if non-empty,
/// or pytest's configured `testpaths` when present).
pub fn discover_test_files(
    root: &Path,
    search_paths: &[PathBuf],
    serial_patterns: &[String],
) -> Result<Vec<TestFile>, String> {
    let pytest_cfg = load_pytest_config(root);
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
    let roots_to_walk = resolve_walk_roots(root, search_paths, pytest_cfg)?;

    for walk_root in &roots_to_walk {
        if walk_root.is_file() {
            let rel = walk_root.strip_prefix(root).unwrap_or(walk_root);
            let key = normalize_rel_path(rel);
            discovered.entry(key).or_insert_with(|| walk_root.clone());
            continue;
        }
        walk_files(walk_root, &pytest_cfg.norecursedirs, &mut |path, name| {
            if name == "conftest.py" {
                if let Some(dir) = path.parent() {
                    if let Ok(rel_dir) = dir.strip_prefix(root) {
                        let norm_dir = normalize_rel_path(rel_dir);
                        conftest_dirs.insert(norm_dir.clone());
                        conftest_files
                            .entry(norm_dir)
                            .or_insert_with(|| path.to_path_buf());
                    }
                }
            } else if is_test_filename(name) {
                if let Ok(rel) = path.strip_prefix(root) {
                    let key = normalize_rel_path(rel);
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

    let mut blocked_conftest_dirs = BTreeSet::new();
    for (norm_dir, conftest_path) in &conftest_files {
        let source = read_python_source(conftest_path)?;
        if has_conftest_split_blocking_scope(&source) {
            blocked_conftest_dirs.insert(norm_dir.clone());
        }
    }

    let mut results = Vec::with_capacity(discovered.len());
    for (key, full_path) in discovered {
        let source = read_python_source(&full_path)?;
        let rel_path = Path::new(&key);

        let affinity_imports = extract_affinity_imports(&source, &key);
        let conftest_dir = find_nearest_conftest(rel_path, &conftest_dirs);
        let is_serial = has_serial_marker(&source)
            || serial_patterns.iter().any(|pat| wildcard_match(pat, &key));
        let (test_nodes, mut split_safe) =
            analyze_test_file_for_splitting(&source, &key, is_serial);
        if split_safe && has_ancestor_in(rel_path, &blocked_conftest_dirs) {
            split_safe = false;
        }

        results.push(TestFile {
            key,
            affinity_imports,
            conftest_dir,
            is_serial,
            test_nodes,
            split_safe,
        });
    }

    Ok(results)
}

pub(crate) fn find_nearest_conftest(rel_path: &Path, conftest_dirs: &BTreeSet<String>) -> String {
    let mut cursor = rel_path.parent();
    while let Some(dir) = cursor {
        let norm = normalize_rel_path(dir);
        if conftest_dirs.contains(&norm) {
            return norm;
        }
        cursor = dir.parent();
    }
    String::new()
}

pub(crate) fn has_ancestor_in(rel_path: &Path, dirs: &BTreeSet<String>) -> bool {
    if dirs.is_empty() {
        return false;
    }
    let mut cursor = rel_path.parent();
    while let Some(dir) = cursor {
        if dirs.contains(&normalize_rel_path(dir)) {
            return true;
        }
        cursor = dir.parent();
    }
    false
}

/// Returns true if a test file opts into serial execution via `@pytest.mark.serial`
/// or `pytestmark = pytest.mark.serial`, ignoring comments, strings, and prefix matches
/// like `pytest.mark.serializer`.
pub fn has_serial_marker(source: &str) -> bool {
    const NEEDLE: &str = "pytest.mark.serial";
    if !source.contains(NEEDLE) {
        return false;
    }
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut found = false;
    crate::imports::for_each_logical_code_line(source, |line| {
        if found {
            return;
        }
        let bytes = line.as_bytes();
        let mut start = 0;
        while let Some(rel) = line[start..].find(NEEDLE) {
            let idx = start + rel;
            let before_ok = idx == 0 || !is_ident(bytes[idx - 1]);
            let after_idx = idx + NEEDLE.len();
            let after_ok = after_idx == bytes.len() || !is_ident(bytes[after_idx]);
            if before_ok && after_ok {
                found = true;
                return;
            }
            start = idx + 1;
        }
    });
    found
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
pub fn analyze_test_file_for_splitting(
    source: &str,
    file_key: &str,
    is_serial: bool,
) -> (BTreeSet<String>, bool) {
    if is_serial {
        return (BTreeSet::new(), false);
    }

    let mut split_safe = !has_non_function_fixture_scope(source);
    let mut test_nodes = BTreeSet::new();

    #[derive(Debug, PartialEq, Eq)]
    enum ScopeKind {
        TestClass(String),
        Other,
    }

    let mut scope_stack: Vec<(usize, ScopeKind)> = Vec::new();

    crate::imports::for_each_logical_code_line(source, |raw_line| {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            return;
        }

        let indent = leading_indent_width(raw_line);
        // Closing delimiters from multiline expressions should not pop enclosing scopes.
        let is_closing_delim = matches!(trimmed.as_bytes()[0], b')' | b']' | b'}');
        if !is_closing_delim {
            while let Some(&(top_indent, _)) = scope_stack.last() {
                if indent <= top_indent {
                    scope_stack.pop();
                } else {
                    break;
                }
            }
        }

        if contains_dynamic_test_hook(trimmed) {
            split_safe = false;
        }

        if let Some(rest) = trimmed.strip_prefix("class ") {
            if let Some((class_name, bases)) = parse_class_header(rest) {
                let in_other = scope_stack
                    .iter()
                    .any(|(_, k)| matches!(k, ScopeKind::Other));
                if !in_other && class_name.starts_with("Test") {
                    if has_custom_base_class(bases) {
                        split_safe = false;
                    }
                    scope_stack.push((indent, ScopeKind::TestClass(class_name.to_string())));
                } else {
                    scope_stack.push((indent, ScopeKind::Other));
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
                    split_safe = false;
                }

                let in_other = scope_stack
                    .iter()
                    .any(|(_, k)| matches!(k, ScopeKind::Other));
                if !in_other {
                    if fn_name == "__init__" && !scope_stack.is_empty() {
                        split_safe = false;
                    } else if fn_name.starts_with("test_") {
                        let mut node_id = String::with_capacity(file_key.len() + fn_name.len() + 8);
                        node_id.push_str(file_key);
                        for (_, kind) in &scope_stack {
                            if let ScopeKind::TestClass(cls) = kind {
                                node_id.push_str("::");
                                node_id.push_str(cls);
                            }
                        }
                        node_id.push_str("::");
                        node_id.push_str(fn_name);
                        test_nodes.insert(node_id);
                    }
                }
            }
            scope_stack.push((indent, ScopeKind::Other));
        }
    });

    (test_nodes, split_safe)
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
        .bytes()
        .position(|b| !(b.is_ascii_alphanumeric() || b == b'_'))
        .unwrap_or(s.len());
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

fn contains_dynamic_test_hook(line: &str) -> bool {
    line.contains("pytest_generate_tests")
        || line.contains("globals()[")
        || line.starts_with("exec(")
        || line.contains(" exec(")
        || line.starts_with("setattr(")
        || line.contains(" setattr(")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FixtureScopeCheck {
    /// Match `module`, `class`, `session`, and `package` (used for test files).
    AnyNonFunction,
    /// Match `module`, `class`, and `package` (used for ancestor `conftest.py` files;
    /// `session` fixtures already execute once per worker shard).
    ConftestNonSession,
}

/// Returns true if an ancestor `conftest.py` defines a `module`, `class`, or `package`
/// scoped fixture that would run repeatedly if a test file under it were split.
pub(crate) fn has_conftest_split_blocking_scope(source: &str) -> bool {
    has_fixture_scope(source, FixtureScopeCheck::ConftestNonSession)
}

/// Returns true if `source` contains a non-function fixture scope (`module`, `class`,
/// `session`, or `package`) in code outside comments and triple-quoted docstrings.
fn has_non_function_fixture_scope(source: &str) -> bool {
    has_fixture_scope(source, FixtureScopeCheck::AnyNonFunction)
}

fn has_fixture_scope(source: &str, check: FixtureScopeCheck) -> bool {
    if !source.contains("scope") {
        return false;
    }

    let mut in_triple: Option<u8> = None;
    let is_ident_char = |c: char| c.is_alphanumeric() || c == '_';

    for raw_line in source.lines() {
        let bytes = raw_line.as_bytes();
        let len = bytes.len();
        let mut i = 0;

        while i < len {
            if let Some(q) = in_triple {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(len);
                    continue;
                }
                if i + 2 < len && bytes[i] == q && bytes[i + 1] == q && bytes[i + 2] == q {
                    in_triple = None;
                    i += 3;
                    continue;
                }
                i += 1;
                continue;
            }

            if bytes[i] == b'#' {
                break;
            }

            if (bytes[i] == b'"' || bytes[i] == b'\'')
                && i + 2 < len
                && bytes[i + 1] == bytes[i]
                && bytes[i + 2] == bytes[i]
            {
                in_triple = Some(bytes[i]);
                i += 3;
                continue;
            }

            // Match `scope = "<scoped>"` (single or double quotes).
            // Compare on bytes first so `i` and `i + 5` are guaranteed UTF-8 char boundaries.
            if bytes[i..].starts_with(b"scope")
                && !raw_line[..i].chars().next_back().is_some_and(is_ident_char)
                && !raw_line[i + 5..].chars().next().is_some_and(is_ident_char)
            {
                let after_scope = raw_line[i + 5..].trim_start();
                if let Some(after_eq) = after_scope.strip_prefix('=') {
                    let val = after_eq.trim_start();
                    if matches_scope_literal(val, check) {
                        return true;
                    }
                }
            }

            // Skip single-line string literals so `"scope='module'"` inside a string doesn't match.
            if bytes[i] == b'"' || bytes[i] == b'\'' {
                let q = bytes[i];
                i += 1;
                while i < len {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(len);
                        continue;
                    }
                    if bytes[i] == q {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                continue;
            }

            i += 1;
        }
    }

    false
}

fn matches_scope_literal(val: &str, check: FixtureScopeCheck) -> bool {
    let Some(quote) = val.bytes().next().filter(|&b| b == b'"' || b == b'\'') else {
        return false;
    };
    let rest = &val[1..];
    let Some(end) = rest.bytes().position(|b| b == quote) else {
        return false;
    };
    match check {
        FixtureScopeCheck::AnyNonFunction => {
            matches!(&rest[..end], "module" | "class" | "session" | "package")
        }
        FixtureScopeCheck::ConftestNonSession => {
            matches!(&rest[..end], "module" | "class" | "package")
        }
    }
}

/// Simple `*` and `?` glob matcher for `--serial-pattern` and `norecursedirs`.
/// Operates directly on `&str` slices without heap allocations.
pub fn wildcard_match(pattern: &str, text: &str) -> bool {
    let mut p = pattern;
    let mut t = text;
    let mut star: Option<(&str, &str)> = None;

    while let Some(tc) = t.chars().next() {
        if let Some(pc) = p.chars().next() {
            if pc == '?' || pc == tc {
                p = &p[pc.len_utf8()..];
                t = &t[tc.len_utf8()..];
                continue;
            }
            if pc == '*' {
                p = &p[1..];
                star = Some((p, t));
                continue;
            }
        }
        if let Some((sp, st)) = star {
            let next_st = &st[st.chars().next().map_or(0, char::len_utf8)..];
            p = sp;
            t = next_st;
            star = Some((sp, next_st));
        } else {
            return false;
        }
    }

    p.bytes().all(|b| b == b'*')
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "fast-pytest-discovery-{label}-{}-{nanos}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp test dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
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
    fn discover_test_files_should_skip_symlink_directory_cycles() {
        let dir = TempDirGuard::new("symlink-cycle");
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
        let dir = TempDirGuard::new("search-paths-ignore");
        fs::write(
            dir.path().join("pytest.ini"),
            "[pytest]\nnorecursedirs = custom_skip\n",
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
        let dir = TempDirGuard::new("non-utf8");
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
        let dir = TempDirGuard::new("dedup-paths");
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
        let dir = TempDirGuard::new("missing-search-path");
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
        let dir = TempDirGuard::new("ancestor-conftest-scope");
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
}
