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
                        conftest_dirs.insert(normalize_rel_path(rel_dir));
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
            if root.join(dir).join("conftest.py").is_file() {
                conftest_dirs.insert(normalize_rel_path(dir));
            }
            cursor = dir.parent();
        }
    }

    let mut results = Vec::with_capacity(discovered.len());
    for (key, full_path) in discovered {
        let source = read_python_source(&full_path)?;

        let affinity_imports = extract_affinity_imports(&source, &key);
        let conftest_dir = find_nearest_conftest(Path::new(&key), &conftest_dirs);
        let is_serial = has_serial_marker(&source)
            || serial_patterns.iter().any(|pat| wildcard_match(pat, &key));

        results.push(TestFile {
            key,
            affinity_imports,
            conftest_dir,
            is_serial,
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
}
