use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::Path;
use std::process::Command;

use crate::discovery::{normalize_rel_path, walk_files, TestFile};
use crate::imports::{extract_import_targets, ModulePath};
use crate::pytest_config::load_pytest_config;

/// Root-level config/fixture files whose modification conservatively triggers all tests.
const FULL_RUN_TRIGGERS: &[&str] = &[
    "pyproject.toml",
    "pytest.ini",
    "tox.ini",
    "setup.cfg",
    "conftest.py",
];

/// Filter discovered tests to only those affected by changed files in Git.
pub fn filter_changed_tests(
    root: &Path,
    all_tests: Vec<TestFile>,
    base_ref: Option<&str>,
    cache_file: &Path,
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

    if changed_files
        .iter()
        .any(|f| FULL_RUN_TRIGGERS.contains(&f.as_str()))
    {
        return Ok(all_tests);
    }

    let pytest_cfg = load_pytest_config(root);
    let mut target_to_importers: BTreeMap<String, Vec<String>> = BTreeMap::new();

    walk_files(root, true, &pytest_cfg.norecursedirs, &mut |path, name| {
        if !name.ends_with(".py") {
            return;
        }
        let Ok(rel) = path.strip_prefix(root) else {
            return;
        };
        let key = normalize_rel_path(rel);
        if let Ok(src) = fs::read_to_string(path) {
            for target in extract_import_targets(&src, &key) {
                target_to_importers
                    .entry(target)
                    .or_default()
                    .push(key.clone());
            }
        }
    })?;

    Ok(select_affected_tests(
        all_tests,
        &changed_files,
        &target_to_importers,
    ))
}

/// Propagate changed files through the reverse dotted-import graph and select affected tests.
fn select_affected_tests(
    all_tests: Vec<TestFile>,
    changed_files: &BTreeSet<String>,
    target_to_importers: &BTreeMap<String, Vec<String>>,
) -> Vec<TestFile> {
    let mut affected_files: BTreeSet<String> = BTreeSet::new();
    let mut changed_conftest_dirs: BTreeSet<String> = BTreeSet::new();
    let mut queue: VecDeque<String> = VecDeque::new();

    for changed in changed_files {
        if let Some(dir) = changed.strip_suffix("/conftest.py") {
            changed_conftest_dirs.insert(dir.to_string());
        }
        if affected_files.insert(changed.clone()) {
            queue.push_back(changed.clone());
        }
    }

    while let Some(file_key) = queue.pop_front() {
        let Some(module_path) = ModulePath::from_file_key(&file_key) else {
            continue;
        };
        let canonical_mod = module_path.canonical();

        if let Some(importers) = target_to_importers.get(&canonical_mod) {
            enqueue_importers(importers, &mut affected_files, &mut queue);
        }

        // Editing a package's `__init__.py` affects any file importing `pkg.*` as well.
        if module_path.is_init {
            let prefix = format!("{canonical_mod}.");
            for (_, importers) in target_to_importers
                .range(prefix.clone()..)
                .take_while(|(k, _)| k.starts_with(&prefix))
            {
                enqueue_importers(importers, &mut affected_files, &mut queue);
            }
        }
    }

    all_tests
        .into_iter()
        .filter(|t| {
            affected_files.contains(&t.key)
                || changed_conftest_dirs
                    .iter()
                    .any(|d| t.key.starts_with(&format!("{d}/")))
        })
        .collect()
}

fn enqueue_importers(
    importers: &[String],
    affected_files: &mut BTreeSet<String>,
    queue: &mut VecDeque<String>,
) {
    for importer in importers {
        if affected_files.insert(importer.clone()) {
            queue.push_back(importer.clone());
        }
    }
}

fn collect_git_changed_files(
    root: &Path,
    base_ref: Option<&str>,
    ignored_cache_key: Option<&str>,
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
            if !is_ignored_changed_file(&path, ignored_cache_key) {
                changed.insert(path);
            }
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
                let path = trimmed.replace('\\', "/");
                if !is_ignored_changed_file(&path, ignored_cache_key) {
                    changed.insert(path);
                }
            }
        }
    }

    Ok(changed)
}

fn is_ignored_changed_file(path: &str, ignored_cache_key: Option<&str>) -> bool {
    path == ".fast-pytest-cache.json"
        || path.ends_with("/.fast-pytest-cache.json")
        || ignored_cache_key.is_some_and(|key| path == key)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_file(key: &str) -> TestFile {
        TestFile {
            key: key.to_string(),
            affinity_imports: BTreeSet::new(),
            conftest_dir: String::new(),
            is_serial: false,
        }
    }

    #[test]
    fn select_affected_tests_should_propagate_through_init_prefix_and_conftest() {
        let tests = vec![
            test_file("tests/test_pkg_sub.py"),
            test_file("tests/sub/test_fixture.py"),
            test_file("tests/test_unrelated.py"),
        ];

        let mut target_to_importers: BTreeMap<String, Vec<String>> = BTreeMap::new();
        target_to_importers.insert(
            "pkg.helpers".to_string(),
            vec!["tests/test_pkg_sub.py".to_string()],
        );
        target_to_importers.insert(
            "other.mod".to_string(),
            vec!["tests/test_unrelated.py".to_string()],
        );

        let changed = BTreeSet::from([
            "src/pkg/__init__.py".to_string(),
            "tests/sub/conftest.py".to_string(),
        ]);

        let selected: Vec<String> = select_affected_tests(tests, &changed, &target_to_importers)
            .into_iter()
            .map(|t| t.key)
            .collect();

        assert_eq!(
            selected,
            vec![
                "tests/test_pkg_sub.py".to_string(),
                "tests/sub/test_fixture.py".to_string(),
            ]
        );
    }
}
