use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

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

/// Python standard library modules excluded from third-party import affinity signatures.
const STDLIB_MODULES: &[&str] = &[
    "__future__",
    "abc",
    "argparse",
    "array",
    "ast",
    "asyncio",
    "atexit",
    "base64",
    "bdb",
    "binascii",
    "bisect",
    "builtins",
    "bz2",
    "calendar",
    "cmath",
    "cmd",
    "code",
    "codecs",
    "codeop",
    "collections",
    "colorsys",
    "compileall",
    "concurrent",
    "configparser",
    "contextlib",
    "contextvars",
    "copy",
    "copyreg",
    "cProfile",
    "csv",
    "ctypes",
    "curses",
    "dataclasses",
    "datetime",
    "dbm",
    "decimal",
    "difflib",
    "dis",
    "doctest",
    "email",
    "encodings",
    "enum",
    "errno",
    "faulthandler",
    "fcntl",
    "filecmp",
    "fileinput",
    "fnmatch",
    "fractions",
    "ftplib",
    "functools",
    "gc",
    "getopt",
    "getpass",
    "gettext",
    "glob",
    "graphlib",
    "grp",
    "gzip",
    "hashlib",
    "heapq",
    "hmac",
    "html",
    "http",
    "imaplib",
    "importlib",
    "inspect",
    "io",
    "ipaddress",
    "itertools",
    "json",
    "keyword",
    "linecache",
    "locale",
    "logging",
    "lzma",
    "mailbox",
    "marshal",
    "math",
    "mimetypes",
    "mmap",
    "modulefinder",
    "msvcrt",
    "multiprocessing",
    "netrc",
    "numbers",
    "operator",
    "optparse",
    "os",
    "pathlib",
    "pdb",
    "pickle",
    "pickletools",
    "pkgutil",
    "platform",
    "plistlib",
    "poplib",
    "posix",
    "posixpath",
    "pprint",
    "profile",
    "pstats",
    "pty",
    "pwd",
    "py_compile",
    "pyclbr",
    "pydoc",
    "pytest",
    "queue",
    "quopri",
    "random",
    "re",
    "readline",
    "reprlib",
    "resource",
    "rlcompleter",
    "runpy",
    "sched",
    "secrets",
    "select",
    "selectors",
    "shelve",
    "shlex",
    "shutil",
    "signal",
    "site",
    "smtplib",
    "socket",
    "socketserver",
    "sqlite3",
    "ssl",
    "stat",
    "statistics",
    "string",
    "stringprep",
    "struct",
    "subprocess",
    "symtable",
    "sys",
    "sysconfig",
    "syslog",
    "tabnanny",
    "tarfile",
    "tempfile",
    "termios",
    "textwrap",
    "threading",
    "time",
    "timeit",
    "tkinter",
    "token",
    "tokenize",
    "tomllib",
    "trace",
    "traceback",
    "tracemalloc",
    "tty",
    "turtle",
    "types",
    "typing",
    "unicodedata",
    "unittest",
    "urllib",
    "uuid",
    "venv",
    "warnings",
    "wave",
    "weakref",
    "webbrowser",
    "winreg",
    "winsound",
    "wsgiref",
    "xml",
    "xmlrpc",
    "zipapp",
    "zipfile",
    "zipimport",
    "zlib",
    "zoneinfo",
];

/// Pytest configuration values read from `pyproject.toml`, `pytest.ini`, `tox.ini`, or `setup.cfg`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PytestConfig {
    pub testpaths: Vec<String>,
    pub norecursedirs: Vec<String>,
}

/// Read `testpaths` and `norecursedirs` from standard pytest config files in precedence order.
pub fn load_pytest_config(root: &Path) -> PytestConfig {
    let pytest_ini = root.join("pytest.ini");
    if let Ok(text) = fs::read_to_string(&pytest_ini) {
        let cfg = parse_ini_pytest_config(&text, "pytest");
        if !cfg.testpaths.is_empty() || !cfg.norecursedirs.is_empty() {
            return cfg;
        }
    }

    let pyproject = root.join("pyproject.toml");
    if let Ok(text) = fs::read_to_string(&pyproject) {
        let cfg = parse_pyproject_pytest_config(&text);
        if !cfg.testpaths.is_empty() || !cfg.norecursedirs.is_empty() {
            return cfg;
        }
    }

    let tox_ini = root.join("tox.ini");
    if let Ok(text) = fs::read_to_string(&tox_ini) {
        let cfg = parse_ini_pytest_config(&text, "pytest");
        if !cfg.testpaths.is_empty() || !cfg.norecursedirs.is_empty() {
            return cfg;
        }
    }

    let setup_cfg = root.join("setup.cfg");
    if let Ok(text) = fs::read_to_string(&setup_cfg) {
        let cfg = parse_ini_pytest_config(&text, "tool:pytest");
        if !cfg.testpaths.is_empty() || !cfg.norecursedirs.is_empty() {
            return cfg;
        }
    }

    PytestConfig::default()
}

fn parse_pyproject_pytest_config(content: &str) -> PytestConfig {
    let mut cfg = PytestConfig::default();
    let mut in_section = false;
    let mut active_array_key: Option<&str> = None;
    let mut array_buf = String::new();

    for raw_line in content.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if let Some(key) = active_array_key {
            array_buf.push(' ');
            array_buf.push_str(line);
            if line.contains(']') {
                let values = parse_toml_string_list(&array_buf);
                assign_config_list(&mut cfg, key, values);
                active_array_key = None;
                array_buf.clear();
            }
            continue;
        }

        if line.starts_with('[') && line.ends_with(']') {
            let header = line[1..line.len() - 1].trim();
            in_section = header == "tool.pytest.ini_options";
            continue;
        }

        if !in_section {
            continue;
        }

        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        if key != "testpaths" && key != "norecursedirs" {
            continue;
        }
        let val = v.trim();
        if val.starts_with('[') {
            if val.contains(']') {
                let values = parse_toml_string_list(val);
                assign_config_list(&mut cfg, key, values);
            } else {
                active_array_key = Some(key);
                array_buf.clear();
                array_buf.push_str(val);
            }
        } else {
            let unquoted = val.trim_matches(|c| c == '"' || c == '\'');
            let values: Vec<String> = unquoted
                .split_whitespace()
                .map(|s| s.to_string())
                .collect();
            assign_config_list(&mut cfg, key, values);
        }
    }

    cfg
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_double => escaped = true,
            '"' if !in_single => in_double = !in_double,
            '\'' if !in_double => in_single = !in_single,
            '#' if !in_single && !in_double => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn parse_toml_string_list(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '"' || ch == '\'' {
            let quote = ch;
            let mut item = String::new();
            while let Some(c) = chars.next() {
                if c == '\\' && quote == '"' {
                    if let Some(next_c) = chars.next() {
                        item.push(next_c);
                    }
                } else if c == quote {
                    break;
                } else {
                    item.push(c);
                }
            }
            let trimmed = item.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
        }
    }
    out
}

fn parse_ini_pytest_config(content: &str, section_name: &str) -> PytestConfig {
    let mut cfg = PytestConfig::default();
    let mut in_section = false;
    let mut active_key: Option<&str> = None;

    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            let header = trimmed[1..trimmed.len() - 1].trim();
            in_section = header == section_name;
            active_key = None;
            continue;
        }
        if !in_section {
            continue;
        }

        let is_indented = raw_line.starts_with(' ') || raw_line.starts_with('\t');
        if is_indented {
            if let Some(key) = active_key {
                let extra: Vec<String> = trimmed.split_whitespace().map(String::from).collect();
                append_config_list(&mut cfg, key, extra);
            }
            continue;
        }

        active_key = None;
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        let key = k.trim();
        if key == "testpaths" || key == "norecursedirs" {
            let vals: Vec<String> = v.trim().split_whitespace().map(String::from).collect();
            assign_config_list(&mut cfg, key, vals);
            active_key = Some(key);
        }
    }

    cfg
}

fn assign_config_list(cfg: &mut PytestConfig, key: &str, values: Vec<String>) {
    match key {
        "testpaths" => cfg.testpaths = values,
        "norecursedirs" => cfg.norecursedirs = values,
        _ => {}
    }
}

fn append_config_list(cfg: &mut PytestConfig, key: &str, values: Vec<String>) {
    match key {
        "testpaths" => cfg.testpaths.extend(values),
        "norecursedirs" => cfg.norecursedirs.extend(values),
        _ => {}
    }
}

/// Metadata collected for a single Python test file without executing Python.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestFile {
    /// Forward-slash relative path from repository root (used as stable cache key).
    pub key: String,
    /// Top-level non-stdlib imported module names (used for import-affinity clustering).
    pub affinity_imports: BTreeSet<String>,
    /// All imported module prefixes (used for static dependency graph in `--changed`).
    pub all_imports: BTreeSet<String>,
    /// Nearest ancestor directory containing a `conftest.py`, relative to root.
    pub conftest_dir: String,
    /// True if marked `@pytest.mark.serial` or matched by `--serial-pattern`.
    pub is_serial: bool,
}

/// Normalize a relative path to forward slashes so cache keys are cross-platform.
pub fn normalize_rel_path(path: &Path) -> String {
    let mut parts = Vec::new();
    for comp in path.components() {
        if let Component::Normal(os) = comp {
            parts.push(os.to_string_lossy().into_owned());
        }
    }
    parts.join("/")
}

/// Returns true if a filename matches pytest's default test file discovery rules.
pub fn is_test_filename(name: &str) -> bool {
    name.ends_with(".py") && (name.starts_with("test_") || name.ends_with("_test.py"))
}

/// Discover test files under `root` (restricted to `search_paths` if non-empty,
/// or pytest's configured `testpaths` when present).
pub fn discover_test_files(
    root: &Path,
    search_paths: &[PathBuf],
    serial_patterns: &[String],
) -> Result<Vec<TestFile>, String> {
    let mut conftest_dirs = BTreeSet::new();
    let mut raw_test_paths = Vec::new();
    let pytest_cfg = load_pytest_config(root);

    let roots_to_walk: Vec<PathBuf> = if search_paths.is_empty() {
        let configured: Vec<PathBuf> = pytest_cfg
            .testpaths
            .iter()
            .map(|p| root.join(p))
            .filter(|p| p.exists())
            .collect();
        if configured.is_empty() {
            vec![root.to_path_buf()]
        } else {
            configured
        }
    } else {
        search_paths
            .iter()
            .map(|p| {
                if p.is_absolute() {
                    p.clone()
                } else {
                    root.join(p)
                }
            })
            .collect()
    };

    for walk_root in &roots_to_walk {
        if walk_root.is_file() {
            if let Ok(rel) = walk_root.strip_prefix(root) {
                raw_test_paths.push(rel.to_path_buf());
            } else {
                raw_test_paths.push(walk_root.clone());
            }
            continue;
        }
        walk_dir(
            root,
            walk_root,
            &mut conftest_dirs,
            &mut raw_test_paths,
            search_paths.is_empty(),
            &pytest_cfg.norecursedirs,
        )?;
    }

    // Also check ancestor conftest.py files when search_paths points into a subdirectory.
    for test_rel in &raw_test_paths {
        let mut cursor = test_rel.parent();
        while let Some(dir) = cursor {
            if root.join(dir).join("conftest.py").is_file() {
                conftest_dirs.insert(normalize_rel_path(dir));
            }
            cursor = dir.parent();
        }
    }

    raw_test_paths.sort();
    raw_test_paths.dedup();

    let mut results = Vec::with_capacity(raw_test_paths.len());
    for rel_path in raw_test_paths {
        let full_path = root.join(&rel_path);
        let source = fs::read_to_string(&full_path)
            .map_err(|e| format!("failed to read {}: {e}", full_path.display()))?;

        let key = normalize_rel_path(&rel_path);
        let all_imports = extract_imports(&source);
        let affinity_imports = all_imports
            .iter()
            .filter(|m| !is_stdlib(m))
            .cloned()
            .collect();

        let conftest_dir = find_nearest_conftest(&rel_path, &conftest_dirs);
        let is_serial = has_serial_marker(&source)
            || serial_patterns.iter().any(|pat| wildcard_match(pat, &key));

        results.push(TestFile {
            key,
            affinity_imports,
            all_imports,
            conftest_dir,
            is_serial,
        });
    }

    Ok(results)
}

fn walk_dir(
    root: &Path,
    dir: &Path,
    conftest_dirs: &mut BTreeSet<String>,
    test_paths: &mut Vec<PathBuf>,
    skip_ignored: bool,
    norecursedirs: &[String],
) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;

    for entry in entries {
        let entry = entry.map_err(|e| format!("failed to read dir entry: {e}"))?;
        let path = entry.path();
        let file_name = entry.file_name();
        let name = file_name.to_string_lossy();

        if path.is_dir() {
            if skip_ignored
                && (IGNORED_DIRS.contains(&name.as_ref())
                    || norecursedirs.iter().any(|pat| wildcard_match(pat, &name)))
            {
                continue;
            }
            walk_dir(
                root,
                &path,
                conftest_dirs,
                test_paths,
                skip_ignored,
                norecursedirs,
            )?;
        } else if name == "conftest.py" {
            if let Ok(rel_dir) = dir.strip_prefix(root) {
                conftest_dirs.insert(normalize_rel_path(rel_dir));
            }
        } else if is_test_filename(&name) {
            if let Ok(rel) = path.strip_prefix(root) {
                test_paths.push(rel.to_path_buf());
            }
        }
    }

    Ok(())
}

fn find_nearest_conftest(rel_path: &Path, conftest_dirs: &BTreeSet<String>) -> String {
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

fn is_stdlib(module: &str) -> bool {
    STDLIB_MODULES.contains(&module)
}

/// Extract top-level imported module names from Python source text.
pub fn extract_imports(source: &str) -> BTreeSet<String> {
    let mut modules = BTreeSet::new();
    for raw_line in source.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        if let Some(rest) = line.strip_prefix("import ") {
            let before_comment = rest.split('#').next().unwrap_or("");
            for part in before_comment.split(',') {
                let token = part.split_whitespace().next().unwrap_or("");
                if let Some(top) = token.split('.').next() {
                    if is_valid_ident(top) {
                        modules.insert(top.to_string());
                    }
                }
            }
        } else if let Some(rest) = line.strip_prefix("from ") {
            let before_import = rest.split(" import ").next().unwrap_or("").trim();
            // Skip relative imports (e.g. `from .utils import foo`) for top-level module names.
            if before_import.starts_with('.') {
                continue;
            }
            if let Some(top) = before_import.split('.').next() {
                if is_valid_ident(top) {
                    modules.insert(top.to_string());
                }
            }
        }
    }
    modules
}

fn is_valid_ident(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Returns true if a test file opts into serial execution via `@pytest.mark.serial`
/// or `pytestmark = pytest.mark.serial`.
pub fn has_serial_marker(source: &str) -> bool {
    source.contains("pytest.mark.serial")
}

/// Simple `*` and `?` glob matcher for `--serial-pattern`.
pub fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0, 0);
    let (mut star_pi, mut star_ti) = (None, 0);

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }

    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Extract full dotted import targets from Python source text, resolving relative imports
/// against `importer_file_key` (e.g. `"rich/progress.py"` -> package `"rich"`).
pub fn extract_import_targets(source: &str, importer_file_key: &str) -> BTreeSet<String> {
    let mut targets = BTreeSet::new();
    let pkg_parts = package_parts_for_file(importer_file_key);
    let mut active_from_base: Option<String> = None;

    for raw_line in source.lines() {
        let before_comment = raw_line.split('#').next().unwrap_or("").trim();
        if before_comment.is_empty() {
            continue;
        }

        if let Some(base) = active_from_base.clone() {
            let ended = before_comment.contains(')');
            let chunk = before_comment.trim_end_matches(')').trim();
            collect_from_imported_names(&base, chunk, &mut targets);
            if ended {
                active_from_base = None;
            }
            continue;
        }

        if let Some(rest) = before_comment.strip_prefix("import ") {
            for part in rest.split(',') {
                let token = part.split_whitespace().next().unwrap_or("");
                if is_valid_dotted_ident(token) {
                    targets.insert(token.to_string());
                }
            }
        } else if let Some(rest) = before_comment.strip_prefix("from ") {
            let Some((raw_mod, raw_names)) = rest.split_once(" import ") else {
                continue;
            };
            let raw_mod = raw_mod.trim();
            let resolved_base = if raw_mod.starts_with('.') {
                resolve_relative_module(&pkg_parts, raw_mod)
            } else if is_valid_dotted_ident(raw_mod) {
                Some(raw_mod.to_string())
            } else {
                None
            };

            let Some(base) = resolved_base else {
                continue;
            };

            if !base.is_empty() {
                targets.insert(base.clone());
            }

            let names_part = raw_names.trim();
            if let Some(after_open) = names_part.strip_prefix('(') {
                let ended = after_open.contains(')');
                let chunk = after_open.split(')').next().unwrap_or("").trim();
                collect_from_imported_names(&base, chunk, &mut targets);
                if !ended {
                    active_from_base = Some(base);
                }
            } else {
                collect_from_imported_names(&base, names_part, &mut targets);
            }
        }
    }

    targets
}

fn collect_from_imported_names(base: &str, names_chunk: &str, targets: &mut BTreeSet<String>) {
    for part in names_chunk.split(',') {
        let token = part.split_whitespace().next().unwrap_or("");
        if token == "*" || !is_valid_ident(token) {
            continue;
        }
        if base.is_empty() {
            targets.insert(token.to_string());
        } else {
            targets.insert(format!("{base}.{token}"));
        }
    }
}

fn package_parts_for_file(file_key: &str) -> Vec<String> {
    let trimmed = file_key.trim_end_matches(".py");
    let mut parts: Vec<&str> = trimmed.split('/').collect();
    if parts.first() == Some(&"src") {
        parts.remove(0);
    }
    if parts.last() == Some(&"__init__") {
        parts.pop();
    } else if !parts.is_empty() {
        // Regular module `a/b/c.py` belongs to package `a.b`.
        parts.pop();
    }
    parts.into_iter().map(String::from).collect()
}

fn resolve_relative_module(pkg_parts: &[String], raw_mod: &str) -> Option<String> {
    let dots = raw_mod.bytes().take_while(|&b| b == b'.').count();
    if dots == 0 {
        return None;
    }
    let up = dots - 1;
    if up > pkg_parts.len() {
        return None;
    }
    let mut base: Vec<&str> = pkg_parts[..pkg_parts.len() - up]
        .iter()
        .map(String::as_str)
        .collect();
    let remainder = &raw_mod[dots..];
    if !remainder.is_empty() {
        if !is_valid_dotted_ident(remainder) {
            return None;
        }
        base.extend(remainder.split('.'));
    }
    Some(base.join("."))
}

fn is_valid_dotted_ident(s: &str) -> bool {
    !s.is_empty() && s.split('.').all(is_valid_ident)
}

/// Filter discovered tests to only those affected by changed files in Git.
pub fn filter_changed_tests(
    root: &Path,
    all_tests: Vec<TestFile>,
    base_ref: Option<&str>,
) -> Result<Vec<TestFile>, String> {
    let changed_files = collect_git_changed_files(root, base_ref)?;
    if changed_files.is_empty() {
        return Ok(Vec::new());
    }

    // If pyproject.toml or root conftest.py changed, conservatively run all tests.
    if changed_files
        .iter()
        .any(|f| f == "pyproject.toml" || f == "pytest.ini" || f == "conftest.py")
    {
        return Ok(all_tests);
    }

    // Build reverse dependency map: dotted import target -> python files that import it.
    let mut all_py_files = Vec::new();
    collect_all_py_files(root, root, &mut all_py_files)?;

    let mut target_to_importers: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut all_importer_targets: Vec<(String, BTreeSet<String>)> = Vec::new();
    for rel in &all_py_files {
        let key = normalize_rel_path(rel);
        if let Ok(src) = fs::read_to_string(root.join(rel)) {
            let targets = extract_import_targets(&src, &key);
            for imp in &targets {
                target_to_importers
                    .entry(imp.clone())
                    .or_default()
                    .push(key.clone());
            }
            all_importer_targets.push((key, targets));
        }
    }

    // BFS from changed files through dotted imported module paths.
    let mut affected_files: BTreeSet<String> = BTreeSet::new();
    let mut changed_conftest_dirs: BTreeSet<String> = BTreeSet::new();
    let mut queue: VecDeque<String> = VecDeque::new();

    for changed in changed_files {
        if changed.ends_with("/conftest.py") {
            let dir = changed.trim_end_matches("/conftest.py").to_string();
            changed_conftest_dirs.insert(dir);
        }
        if affected_files.insert(changed.clone()) {
            queue.push_back(changed);
        }
    }

    while let Some(file_key) = queue.pop_front() {
        let Some((canonical_mod, is_package_init)) = canonical_module_for_file(&file_key) else {
            continue;
        };

        if let Some(importers) = target_to_importers.get(&canonical_mod) {
            for importer in importers {
                if affected_files.insert(importer.clone()) {
                    queue.push_back(importer.clone());
                }
            }
        }

        // Editing a package's `__init__.py` affects any file importing `pkg.*` as well.
        if is_package_init {
            let prefix = format!("{canonical_mod}.");
            for (importer, targets) in &all_importer_targets {
                if !affected_files.contains(importer)
                    && targets.iter().any(|t| t.starts_with(&prefix))
                    && affected_files.insert(importer.clone())
                {
                    queue.push_back(importer.clone());
                }
            }
        }
    }

    let selected = all_tests
        .into_iter()
        .filter(|t| {
            affected_files.contains(&t.key)
                || changed_conftest_dirs
                    .iter()
                    .any(|d| t.key.starts_with(&format!("{d}/")))
        })
        .collect();

    Ok(selected)
}

/// Map a Python file path to its canonical dotted module name and whether it is a package `__init__.py`.
pub fn canonical_module_for_file(file_key: &str) -> Option<(String, bool)> {
    if !file_key.ends_with(".py") {
        return None;
    }
    let trimmed = file_key.trim_end_matches(".py");
    let mut parts: Vec<&str> = trimmed.split('/').collect();
    if parts.first() == Some(&"src") && parts.len() > 1 {
        parts.remove(0);
    }
    let is_init = parts.last() == Some(&"__init__");
    if is_init {
        parts.pop();
    }
    if parts.is_empty() {
        return None;
    }
    Some((parts.join("."), is_init))
}

fn collect_all_py_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("failed to read dir entry: {e}"))?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if path.is_dir() {
            if IGNORED_DIRS.contains(&name_str.as_ref()) {
                continue;
            }
            collect_all_py_files(root, &path, out)?;
        } else if name_str.ends_with(".py") {
            if let Ok(rel) = path.strip_prefix(root) {
                out.push(rel.to_path_buf());
            }
        }
    }
    Ok(())
}

fn collect_git_changed_files(
    root: &Path,
    base_ref: Option<&str>,
) -> Result<BTreeSet<String>, String> {
    let mut changed = BTreeSet::new();

    // Unstaged + staged + untracked files.
    let status = Command::new("git")
        .args(["status", "--porcelain"])
        .current_dir(root)
        .output()
        .map_err(|e| format!("failed to run git status: {e}"))?;

    if !status.status.success() {
        return Err(format!(
            "git status failed: {}",
            String::from_utf8_lossy(&status.stderr)
        ));
    }

    for line in String::from_utf8_lossy(&status.stdout).lines() {
        if line.len() > 3 {
            let raw = line[3..].trim();
            let path = raw.rsplit(" -> ").next().unwrap_or(raw).replace('\\', "/");
            if is_ignored_changed_file(&path) {
                continue;
            }
            changed.insert(path);
        }
    }

    // Committed changes since base_ref, if provided.
    if let Some(base) = base_ref {
        let diff = Command::new("git")
            .args(["diff", "--name-only", &format!("{base}...HEAD")])
            .current_dir(root)
            .output()
            .map_err(|e| format!("failed to run git diff: {e}"))?;

        if !diff.status.success() {
            return Err(format!(
                "git diff against {base} failed: {}",
                String::from_utf8_lossy(&diff.stderr)
            ));
        }

        for line in String::from_utf8_lossy(&diff.stdout).lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                changed.insert(trimmed.replace('\\', "/"));
            }
        }
    }

    Ok(changed)
}

fn is_ignored_changed_file(path: &str) -> bool {
    path == ".fast-pytest-cache.json" || path.ends_with("/.fast-pytest-cache.json")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_imports_should_parse_standard_and_from_imports() {
        let src = r#"
import os, sys as system
import fastapi.routing
from sqlalchemy.orm import Session
from .local_helper import make_row
# import commented_out
"#;
        let imports = extract_imports(src);
        assert!(imports.contains("os"));
        assert!(imports.contains("sys"));
        assert!(imports.contains("fastapi"));
        assert!(imports.contains("sqlalchemy"));
        assert!(!imports.contains("commented_out"));
        assert!(!imports.contains("local_helper"));
    }

    #[test]
    fn extract_import_targets_should_preserve_dotted_and_relative_paths() {
        let src = r#"
import rich.bar
from rich.table import Table
from rich import (
    box,
    console as rich_console,
)
from .tag import TaggedJSONSerializer
from ..utils import helper
"#;
        let targets = extract_import_targets(src, "src/flask/json/provider.py");
        assert!(targets.contains("rich.bar"));
        assert!(targets.contains("rich.table"));
        assert!(targets.contains("rich.table.Table"));
        assert!(targets.contains("rich.box"));
        assert!(targets.contains("rich.console"));
        assert!(targets.contains("flask.json.tag"));
        assert!(targets.contains("flask.json.tag.TaggedJSONSerializer"));
        assert!(targets.contains("flask.utils"));
        assert!(targets.contains("flask.utils.helper"));
        // Must NOT collapse `rich.bar` into `"rich"`.
        assert!(!targets.contains("rich.other"));
    }

    #[test]
    fn canonical_module_for_file_should_distinguish_leaf_and_init_modules() {
        assert_eq!(
            canonical_module_for_file("rich/bar.py"),
            Some(("rich.bar".to_string(), false))
        );
        assert_eq!(
            canonical_module_for_file("src/flask/json/tag.py"),
            Some(("flask.json.tag".to_string(), false))
        );
        assert_eq!(
            canonical_module_for_file("src/flask/json/__init__.py"),
            Some(("flask.json".to_string(), true))
        );
        assert_eq!(
            canonical_module_for_file("tests/test_status.py"),
            Some(("tests.test_status".to_string(), false))
        );
    }

    #[test]
    fn parse_pyproject_pytest_config_should_extract_testpaths_and_norecursedirs() {
        let toml = r#"
[tool.pytest.ini_options]
testpaths = [
    "tests", # primary suite
    "integration_tests",
]
norecursedirs = ["examples", "build*"]
"#;
        let cfg = parse_pyproject_pytest_config(toml);
        assert_eq!(cfg.testpaths, vec!["tests", "integration_tests"]);
        assert_eq!(cfg.norecursedirs, vec!["examples", "build*"]);
    }

    #[test]
    fn parse_ini_pytest_config_should_extract_multiline_testpaths() {
        let ini = r#"
[pytest]
testpaths =
    tests
    extra_tests
norecursedirs = examples dist
"#;
        let cfg = parse_ini_pytest_config(ini, "pytest");
        assert_eq!(cfg.testpaths, vec!["tests", "extra_tests"]);
        assert_eq!(cfg.norecursedirs, vec!["examples", "dist"]);
    }

    #[test]
    fn has_serial_marker_should_detect_decorator_and_pytestmark() {
        assert!(has_serial_marker(
            "@pytest.mark.serial\ndef test_excel(): pass"
        ));
        assert!(has_serial_marker("pytestmark = pytest.mark.serial"));
        assert!(!has_serial_marker("def test_fast(): pass"));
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
}
