use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::imports::extract_affinity_imports;
use crate::pytest_config::load_pytest_config;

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

/// Recursively walk `dir`, invoking `on_file` for each non-directory entry while respecting
/// `IGNORED_DIRS` and pytest's `norecursedirs` when `skip_ignored` is true.
pub fn walk_files(
    dir: &Path,
    skip_ignored: bool,
    norecursedirs: &[String],
    on_file: &mut impl FnMut(&Path, &str),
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
            walk_files(&path, skip_ignored, norecursedirs, on_file)?;
        } else {
            on_file(&path, &name);
        }
    }

    Ok(())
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
        walk_files(
            walk_root,
            search_paths.is_empty(),
            &pytest_cfg.norecursedirs,
            &mut |path, name| {
                if name == "conftest.py" {
                    if let Some(dir) = path.parent() {
                        if let Ok(rel_dir) = dir.strip_prefix(root) {
                            conftest_dirs.insert(normalize_rel_path(rel_dir));
                        }
                    }
                } else if is_test_filename(name) {
                    if let Ok(rel) = path.strip_prefix(root) {
                        raw_test_paths.push(rel.to_path_buf());
                    }
                }
            },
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
        let affinity_imports = extract_affinity_imports(&source, &key);
        let conftest_dir = find_nearest_conftest(&rel_path, &conftest_dirs);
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

/// Returns true if a test file opts into serial execution via `@pytest.mark.serial`
/// or `pytestmark = pytest.mark.serial`.
pub fn has_serial_marker(source: &str) -> bool {
    source.contains("pytest.mark.serial")
}

/// Simple `*` and `?` glob matcher for `--serial-pattern` and `norecursedirs`.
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

#[cfg(test)]
mod tests {
    use super::*;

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
