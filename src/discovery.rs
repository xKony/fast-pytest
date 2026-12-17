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
    "abc",
    "argparse",
    "asyncio",
    "base64",
    "collections",
    "concurrent",
    "contextlib",
    "copy",
    "csv",
    "dataclasses",
    "datetime",
    "decimal",
    "enum",
    "functools",
    "glob",
    "hashlib",
    "http",
    "importlib",
    "inspect",
    "io",
    "itertools",
    "json",
    "logging",
    "math",
    "multiprocessing",
    "operator",
    "os",
    "pathlib",
    "pickle",
    "platform",
    "queue",
    "random",
    "re",
    "shutil",
    "signal",
    "socket",
    "sqlite3",
    "ssl",
    "stat",
    "statistics",
    "string",
    "struct",
    "subprocess",
    "sys",
    "tempfile",
    "textwrap",
    "threading",
    "time",
    "traceback",
    "types",
    "typing",
    "unittest",
    "urllib",
    "uuid",
    "warnings",
    "weakref",
    "xml",
    "zipfile",
    "pytest",
    "__future__",
];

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

/// Discover test files under `root` (restricted to `search_paths` if non-empty).
pub fn discover_test_files(
    root: &Path,
    search_paths: &[PathBuf],
    serial_patterns: &[String],
) -> Result<Vec<TestFile>, String> {
    let mut conftest_dirs = BTreeSet::new();
    let mut raw_test_paths = Vec::new();

    let roots_to_walk: Vec<PathBuf> = if search_paths.is_empty() {
        vec![root.to_path_buf()]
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
) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;

    for entry in entries {
        let entry = entry.map_err(|e| format!("failed to read dir entry: {e}"))?;
        let path = entry.path();
        let file_name = entry.file_name();
        let name = file_name.to_string_lossy();

        if path.is_dir() {
            if skip_ignored && IGNORED_DIRS.contains(&name.as_ref()) {
                continue;
            }
            walk_dir(root, &path, conftest_dirs, test_paths, skip_ignored)?;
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

    // Build reverse dependency map: top-level module name -> python files that import it.
    let mut all_py_files = Vec::new();
    collect_all_py_files(root, root, &mut all_py_files)?;

    let mut module_to_importers: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for rel in &all_py_files {
        let key = normalize_rel_path(rel);
        if let Ok(src) = fs::read_to_string(root.join(rel)) {
            for imp in extract_imports(&src) {
                module_to_importers
                    .entry(imp)
                    .or_default()
                    .push(key.clone());
            }
        }
    }

    // BFS from changed files through imported module names.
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
        for candidate_mod in module_names_for_file(&file_key) {
            if let Some(importers) = module_to_importers.get(&candidate_mod) {
                for importer in importers {
                    if affected_files.insert(importer.clone()) {
                        queue.push_back(importer.clone());
                    }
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

fn module_names_for_file(file_key: &str) -> Vec<String> {
    let trimmed = file_key.trim_end_matches(".py");
    let parts: Vec<&str> = trimmed.split('/').collect();
    let mut names = Vec::new();
    if let Some(first) = parts.first() {
        if *first == "src" {
            if let Some(second) = parts.get(1) {
                names.push((*second).to_string());
            }
        } else {
            names.push((*first).to_string());
        }
    }
    if let Some(last) = parts.last() {
        if *last != "__init__" && !names.iter().any(|n| n == last) {
            names.push((*last).to_string());
        }
    }
    names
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
            let path = raw.rsplit(" -> ").next().unwrap_or(raw);
            changed.insert(path.replace('\\', "/"));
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
