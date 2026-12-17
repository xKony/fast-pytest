use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::discovery::{
    discover_test_files_with_config, find_nearest_conftest, has_serial_marker, is_test_filename,
    normalize_rel_path, read_python_source, resolve_walk_roots, walk_files, wildcard_match,
    TestFile,
};
use crate::imports::{affinity_imports_from_targets, extract_import_targets, ModulePath};
use crate::pytest_config::load_pytest_config;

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
pub fn discover_changed_tests(
    root: &Path,
    search_paths: &[PathBuf],
    serial_patterns: &[String],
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

    let pytest_cfg = load_pytest_config(root);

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

    let mut interner = FileInterner::default();
    let mut target_to_importers: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut conftest_dirs: BTreeSet<String> = BTreeSet::new();
    let mut discovered_tests: BTreeMap<String, TestFile> = BTreeMap::new();

    walk_files(root, &pytest_cfg.norecursedirs, &mut |path, name| {
        if name == "conftest.py" {
            if let Some(dir) = path.parent() {
                if let Ok(rel_dir) = dir.strip_prefix(root) {
                    conftest_dirs.insert(normalize_rel_path(rel_dir));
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
        let Ok(src) = read_python_source(path) else {
            return;
        };

        let file_id = interner.intern(key.clone());
        let import_targets = extract_import_targets(&src, &key);
        for target in &import_targets {
            target_to_importers
                .entry(target.clone())
                .or_default()
                .push(file_id);
        }

        let is_explicit_file = explicit_file_keys.contains(&key);
        let in_dir_scope = is_test_filename(name)
            && (walk_all_dirs || dir_prefixes.iter().any(|p| key.starts_with(p)));
        if is_explicit_file || in_dir_scope {
            let affinity_imports = affinity_imports_from_targets(&import_targets);
            let is_serial = has_serial_marker(&src)
                || serial_patterns.iter().any(|pat| wildcard_match(pat, &key));
            discovered_tests.entry(key.clone()).or_insert(TestFile {
                key,
                affinity_imports,
                conftest_dir: String::new(),
                is_serial,
            });
        }
    })?;

    let mut all_tests: Vec<TestFile> = discovered_tests.into_values().collect();
    for test in &mut all_tests {
        test.conftest_dir = find_nearest_conftest(Path::new(&test.key), &conftest_dirs);
    }

    Ok(select_affected_tests(
        all_tests,
        &changed_files,
        &mut interner,
        &target_to_importers,
    ))
}

/// Propagate changed files through the interned reverse dotted-import graph and select affected tests.
fn select_affected_tests(
    all_tests: Vec<TestFile>,
    changed_files: &BTreeSet<String>,
    interner: &mut FileInterner,
    target_to_importers: &BTreeMap<String, Vec<usize>>,
) -> Vec<TestFile> {
    let mut affected_ids: HashSet<usize> = HashSet::new();
    let mut changed_conftest_prefixes: BTreeSet<String> = BTreeSet::new();
    let mut queue: VecDeque<usize> = VecDeque::new();

    for changed in changed_files {
        let id = interner.intern(changed.clone());
        if affected_ids.insert(id) {
            queue.push_back(id);
        }
    }

    while let Some(file_id) = queue.pop_front() {
        let file_key = interner.key(file_id);
        // Any direct or transitive dependency on root `conftest.py` affects all tests.
        if file_key == "conftest.py" {
            return all_tests;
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
                .range(prefix.clone()..)
                .take_while(|(k, _)| k.starts_with(&prefix))
            {
                enqueue_importers(importers, &mut affected_ids, &mut queue);
            }
        }
    }

    all_tests
        .into_iter()
        .filter(|t| {
            interner
                .key_to_id
                .get(&t.key)
                .is_some_and(|id| affected_ids.contains(id))
                || changed_conftest_prefixes
                    .iter()
                    .any(|prefix| t.key.starts_with(prefix))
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

fn collect_git_changed_files(
    root: &Path,
    base_ref: Option<&str>,
    ignored_cache_key: Option<&str>,
) -> Result<BTreeSet<String>, String> {
    let repo_prefix = git_repo_prefix(root)?;
    let mut changed = BTreeSet::new();

    // Unstaged + staged + untracked files (NUL-delimited, expanding untracked directories).
    let status = Command::new("git")
        .args(["status", "--porcelain", "-z", "-uall"])
        .current_dir(root)
        .output()
        .map_err(|e| format!("failed to run git status: {e}"))?;

    if !status.status.success() {
        return Err(format!(
            "git status failed: {}",
            String::from_utf8_lossy(&status.stderr)
        ));
    }

    parse_porcelain_z(
        &status.stdout,
        &repo_prefix,
        ignored_cache_key,
        &mut changed,
    );

    // Committed changes since base_ref, if provided (--no-renames reports both old & new paths).
    if let Some(base) = base_ref {
        let diff = Command::new("git")
            .args([
                "diff",
                "--name-only",
                "--no-renames",
                "-z",
                &format!("{base}...HEAD"),
            ])
            .current_dir(root)
            .output()
            .map_err(|e| format!("failed to run git diff: {e}"))?;

        if !diff.status.success() {
            return Err(format!(
                "git diff against {base} failed: {}",
                String::from_utf8_lossy(&diff.stderr)
            ));
        }

        parse_nul_paths(&diff.stdout, &repo_prefix, ignored_cache_key, &mut changed);
    }

    Ok(changed)
}

/// Returns `root`'s path relative to the Git repository root with a trailing `/` (or `""` at root).
fn git_repo_prefix(root: &Path) -> Result<String, String> {
    let out = Command::new("git")
        .args(["rev-parse", "--show-prefix"])
        .current_dir(root)
        .output()
        .map_err(|e| format!("failed to run git rev-parse: {e}"))?;

    if !out.status.success() {
        return Err(format!(
            "git rev-parse --show-prefix failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }

    Ok(String::from_utf8_lossy(&out.stdout)
        .trim_end_matches(['\r', '\n'])
        .replace('\\', "/"))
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn test_file(key: &str) -> TestFile {
        TestFile {
            key: key.to_string(),
            affinity_imports: BTreeSet::new(),
            conftest_dir: String::new(),
            is_serial: false,
        }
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
        let tests = vec![
            test_file("tests/test_pkg_sub.py"),
            test_file("tests/sub/test_fixture.py"),
            test_file("tests/test_unrelated.py"),
        ];

        let (mut interner, target_to_importers) = build_interned_graph(&[
            ("pkg.helpers", &["tests/test_pkg_sub.py"]),
            ("other.mod", &["tests/test_unrelated.py"]),
        ]);

        let changed = BTreeSet::from([
            "src/pkg/__init__.py".to_string(),
            "tests/sub/conftest.py".to_string(),
        ]);

        let selected: Vec<String> =
            select_affected_tests(tests, &changed, &mut interner, &target_to_importers)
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

    #[test]
    fn select_affected_tests_should_propagate_transitively_through_nested_conftest() {
        let tests = vec![
            test_file("tests/sub/deep/test_uses_fixture.py"),
            test_file("tests/test_unrelated.py"),
        ];

        let (mut interner, target_to_importers) =
            build_interned_graph(&[("pkg.fixtures", &["tests/sub/conftest.py"])]);

        let changed = BTreeSet::from(["src/pkg/fixtures.py".to_string()]);
        let selected: Vec<String> =
            select_affected_tests(tests, &changed, &mut interner, &target_to_importers)
                .into_iter()
                .map(|t| t.key)
                .collect();

        assert_eq!(
            selected,
            vec!["tests/sub/deep/test_uses_fixture.py".to_string()]
        );
    }

    #[test]
    fn select_affected_tests_should_trigger_full_run_for_transitive_root_conftest() {
        let tests = vec![
            test_file("tests/test_a.py"),
            test_file("tests/sub/test_b.py"),
        ];

        let (mut interner, target_to_importers) =
            build_interned_graph(&[("pkg.fixtures", &["conftest.py"])]);

        let changed = BTreeSet::from(["src/pkg/fixtures.py".to_string()]);
        let selected: Vec<String> =
            select_affected_tests(tests, &changed, &mut interner, &target_to_importers)
                .into_iter()
                .map(|t| t.key)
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
        use std::path::PathBuf;
        use std::time::{SystemTime, UNIX_EPOCH};

        struct TempRepo(PathBuf);
        impl Drop for TempRepo {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let repo_root = std::env::temp_dir().join(format!(
            "fast-pytest-git-e2e-{}-{nanos}",
            std::process::id()
        ));
        let backend = repo_root.join("backend");
        fs::create_dir_all(backend.join("src")).unwrap();
        fs::create_dir_all(repo_root.join("frontend")).unwrap();
        let _guard = TempRepo(repo_root.clone());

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
        use std::path::PathBuf;
        use std::time::{SystemTime, UNIX_EPOCH};

        struct TempRepo(PathBuf);
        impl Drop for TempRepo {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let repo_root = std::env::temp_dir().join(format!(
            "fast-pytest-changed-latin1-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(repo_root.join("src/pkg")).unwrap();
        fs::create_dir_all(repo_root.join("tests")).unwrap();
        let _guard = TempRepo(repo_root.clone());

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
}
