use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use super::git::run_test_git;
use super::graph_cache::{changed_graph_cache_path, load_changed_graph_cache};
use super::{
    discover_changed_tests as run_discover_changed_tests, module_precedence, select_affected_tests,
    ChangedDiscoveryOptions, ChangedReason, FileInterner,
};
use crate::discovery::TestFile;
use crate::pytest_config::PytestOverrides;

fn discover_changed_tests(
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

fn discover_changed_tests_explained(root: &Path, cache_file: &Path) -> super::ChangedDiscovery {
    let overrides = PytestOverrides::default();
    super::discover_changed_tests_detailed(&ChangedDiscoveryOptions {
        root,
        search_paths: &[],
        serial_patterns: &[],
        base_ref: None,
        cache_file,
        cached_pyproject: None,
        overrides: &overrides,
        use_persistent_cache: true,
        explain: true,
    })
    .expect("detailed changed discovery")
}

fn discover_changed_tests_with_cached_pyproject(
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
    run_discover_changed_tests(&ChangedDiscoveryOptions {
        root,
        search_paths,
        serial_patterns,
        base_ref,
        cache_file,
        cached_pyproject,
        overrides: &overrides,
        use_persistent_cache: true,
        explain: false,
    })
}

fn init_test_repo(repo_root: &Path) {
    run_test_git(repo_root, &["init", "-q"]);
    run_test_git(repo_root, &["config", "user.name", "Test User"]);
    run_test_git(repo_root, &["config", "user.email", "test@example.com"]);
}

fn build_interned_graph(edges: &[(&str, &[&str])]) -> (FileInterner, BTreeMap<String, Vec<usize>>) {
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
fn filter_changed_tests_should_handle_non_utf8_python_files() {
    let _guard = crate::process::TempDir::create().expect("create temp repo");
    let repo_root = _guard.path().to_path_buf();
    fs::create_dir_all(repo_root.join("src/pkg")).unwrap();
    fs::create_dir_all(repo_root.join("tests")).unwrap();
    init_test_repo(&repo_root);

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
fn discover_changed_tests_should_select_tests_for_excel_and_reference_files() {
    let _guard = crate::process::TempDir::create().expect("create temp repo");
    let repo_root = _guard.path().to_path_buf();
    fs::create_dir_all(repo_root.join("app")).unwrap();
    fs::create_dir_all(repo_root.join("data/inputs")).unwrap();
    fs::create_dir_all(repo_root.join("data/golden_sheets")).unwrap();
    fs::create_dir_all(repo_root.join("tests")).unwrap();
    init_test_repo(&repo_root);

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
fn discover_changed_tests_should_disable_split_for_scoped_ancestor_conftest() {
    let _guard = crate::process::TempDir::create().expect("create temp repo");
    let repo_root = _guard.path().to_path_buf();
    fs::create_dir_all(repo_root.join("tests/scoped/nested")).unwrap();
    fs::create_dir_all(repo_root.join("tests/func_only")).unwrap();
    init_test_repo(&repo_root);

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
    init_test_repo(&repo_root);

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
    init_test_repo(&repo_root);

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
    init_test_repo(&repo_root);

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
    init_test_repo(&repo_root);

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
fn discover_changed_tests_should_respect_conftest_collect_ignore_from_phase1() {
    let repo = crate::process::TempDir::create().expect("create temp repo");
    let repo_root = repo.path().to_path_buf();
    init_test_repo(&repo_root);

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
fn discover_changed_tests_should_reuse_changed_graph_cache_and_invalidate_on_mtime_or_size() {
    let repo = crate::process::TempDir::create().expect("create temp repo");
    let repo_root = repo.path().to_path_buf();
    init_test_repo(&repo_root);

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

    let run = |use_persistent_cache: bool| {
        run_discover_changed_tests(&ChangedDiscoveryOptions {
            root: &repo_root,
            search_paths: &[],
            serial_patterns: &[],
            base_ref: None,
            cache_file: &cache_file,
            cached_pyproject: None,
            overrides: &prefs,
            use_persistent_cache,
            explain: false,
        })
    };

    let first = run(true).expect("first discovery");
    assert_eq!(first.len(), 1);
    assert!(first[0].affinity_imports.contains("pkg"));
    let first_cache = load_changed_graph_cache(&graph_path).expect("cache written");
    let first_entry = first_cache
        .files
        .get("pkg/helper.py")
        .expect("helper entry");
    let first_mtime = first_entry.mtime_ns;

    // Warm hit: unchanged file stamps reuse cache; result stays identical.
    let second = run(true).expect("warm discovery");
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

    // Touch with new content/mtime -> cache entry refreshes.
    fs::write(
        repo_root.join("pkg/helper.py"),
        "VALUE = 2 # timestamp bump\n",
    )
    .unwrap();
    let third = run(true).expect("mtime-invalidated discovery");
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
    let fourth = run(true).expect("corrupt cache fallback discovery");
    assert_eq!(fourth.len(), 1);
    assert!(load_changed_graph_cache(&graph_path).is_some());

    // Disabling persistent cache must neither read nor write the sidecar.
    fs::remove_file(&graph_path).unwrap();
    let _ = run(false).expect("disabled cache discovery");
    assert!(!graph_path.exists());
}

#[test]
fn discover_changed_tests_should_skip_default_and_cli_norecursedirs() {
    let repo = crate::process::TempDir::create().expect("create temp repo");
    let repo_root = repo.path().to_path_buf();
    init_test_repo(&repo_root);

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

#[test]
fn discover_changed_tests_should_be_subset_of_normal_discovery_for_collect_ignore_and_conftest() {
    use crate::discovery::discover_test_files_with_config;
    use crate::pytest_config::{load_pytest_config_with_overrides, PytestOverrides};

    let _guard = crate::process::TempDir::create().expect("create temp repo");
    let repo_root = _guard.path().to_path_buf();
    fs::create_dir_all(repo_root.join("tests/ignored_dir")).unwrap();
    init_test_repo(&repo_root);

    fs::write(
        repo_root.join("pyproject.toml"),
        "[tool.pytest.ini_options]\ntestpaths = [\"tests\"]\npython_files = [\"*.py\"]\n",
    )
    .unwrap();
    fs::write(
        repo_root.join("tests/conftest.py"),
        "collect_ignore = [\"ignored_dir\"]\n",
    )
    .unwrap();
    fs::write(
        repo_root.join("tests/ignored_dir/test_skip.py"),
        "def test_s(): pass\n",
    )
    .unwrap();
    fs::write(repo_root.join("tests/test_keep.py"), "def test_k(): pass\n").unwrap();
    run_test_git(&repo_root, &["add", "."]);
    run_test_git(&repo_root, &["commit", "-q", "-m", "init"]);

    // Modify both files (without touching pyproject.toml/conftest.py so full-run trigger is skipped).
    fs::write(
        repo_root.join("tests/ignored_dir/test_skip.py"),
        "def test_s(): pass\n# edit\n",
    )
    .unwrap();
    fs::write(
        repo_root.join("tests/test_keep.py"),
        "def test_k(): pass\n# edit\n",
    )
    .unwrap();

    let cfg = load_pytest_config_with_overrides(&repo_root, None, &PytestOverrides::default());
    let normal_keys: BTreeSet<String> = discover_test_files_with_config(&repo_root, &[], &[], &cfg)
        .unwrap()
        .into_iter()
        .map(|t| t.key)
        .collect();
    let cache = repo_root.join(".fast-pytest-cache.json");
    let changed_keys: BTreeSet<String> = discover_changed_tests(&repo_root, &[], &[], None, &cache)
        .unwrap()
        .into_iter()
        .map(|t| t.key)
        .collect();

    assert_eq!(normal_keys, ["tests/test_keep.py".to_string()].into());
    assert_eq!(changed_keys, normal_keys);
    assert!(changed_keys.is_subset(&normal_keys));

    // When the user explicitly passes tests/ignored_dir, both normal and --changed bypass
    // collect_ignore on the explicit dir target, while still excluding conftest.py.
    let explicit_paths = vec![repo_root.join("tests/ignored_dir")];
    let normal_explicit: BTreeSet<String> =
        discover_test_files_with_config(&repo_root, &explicit_paths, &[], &cfg)
            .unwrap()
            .into_iter()
            .map(|t| t.key)
            .collect();
    let changed_explicit: BTreeSet<String> =
        discover_changed_tests(&repo_root, &explicit_paths, &[], None, &cache)
            .unwrap()
            .into_iter()
            .map(|t| t.key)
            .collect();
    assert_eq!(
        normal_explicit,
        ["tests/ignored_dir/test_skip.py".to_string()].into()
    );
    assert_eq!(changed_explicit, normal_explicit);

    // Modifying tests/conftest.py under python_files = ["*.py"] must not select conftest.py.
    fs::write(
        repo_root.join("tests/conftest.py"),
        "collect_ignore = [\"ignored_dir\"]\n# comment\n",
    )
    .unwrap();
    let changed_with_conftest: BTreeSet<String> =
        discover_changed_tests(&repo_root, &[], &[], None, &cache)
            .unwrap()
            .into_iter()
            .map(|t| t.key)
            .collect();
    assert!(!changed_with_conftest.contains("tests/conftest.py"));
    assert!(changed_with_conftest.is_subset(&normal_keys));
}

#[test]
fn explained_changed_selection_should_report_import_chain_direct_and_conftest_reasons() {
    let repo = crate::process::TempDir::create().expect("create temp repo");
    let root = repo.path().to_path_buf();
    init_test_repo(&root);
    fs::create_dir_all(root.join("src/pkg")).unwrap();
    fs::create_dir_all(root.join("tests/sub")).unwrap();
    fs::write(
        root.join("src/pkg/__init__.py"),
        "from .window import render\n",
    )
    .unwrap();
    fs::write(
        root.join("src/pkg/window.py"),
        "def render():\n    return 1\n",
    )
    .unwrap();
    fs::write(root.join("src/pkg/other.py"), "VALUE = 1\n").unwrap();
    fs::write(
        root.join("src/pkg/user.py"),
        "from pkg import window\nrender = window.render\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/test_export.py"),
        "from pkg.user import render\ndef test_export():\n    assert render() == 1\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/test_direct.py"),
        "def test_direct():\n    assert True\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/sub/conftest.py"),
        "import pytest\n@pytest.fixture\ndef thing():\n    return 1\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/sub/test_fixture.py"),
        "def test_fixture(thing):\n    assert thing == 1\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/test_unrelated.py"),
        "def test_unrelated():\n    assert True\n",
    )
    .unwrap();
    run_test_git(&root, &["add", "."]);
    run_test_git(&root, &["commit", "-q", "-m", "init"]);

    fs::write(
        root.join("src/pkg/window.py"),
        "def render():\n    return 2\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/test_direct.py"),
        "def test_direct():\n    assert 2 == 2  # edited\n",
    )
    .unwrap();
    let cache = root.join(".fast-pytest-cache.json");
    let discovery = discover_changed_tests_explained(&root, &cache);
    let found: BTreeMap<&str, (&str, Vec<&str>)> = discovery
        .selection
        .iter()
        .map(|s| {
            (
                s.test_key.as_str(),
                (
                    s.reason.label(),
                    s.chain.iter().map(String::as_str).collect(),
                ),
            )
        })
        .collect();

    let (reason, chain) = found
        .get("tests/test_export.py")
        .expect("import explanation");
    assert_eq!(*reason, "import");
    assert_eq!(chain.first(), Some(&"src/pkg/window.py"));
    assert_eq!(chain.last(), Some(&"tests/test_export.py"));
    assert!(chain.contains(&"src/pkg/__init__.py") || chain.contains(&"src/pkg/user.py"));
    assert_eq!(found.get("tests/test_direct.py").unwrap().0, "direct");
    assert_eq!(
        found.get("tests/test_direct.py").unwrap().1,
        vec!["tests/test_direct.py"]
    );
    assert!(!found.contains_key("tests/test_unrelated.py"));

    fs::write(
        root.join("tests/sub/conftest.py"),
        "import pytest\n@pytest.fixture\ndef thing():\n    return 2\n",
    )
    .unwrap();
    let with_conftest = discover_changed_tests_explained(&root, &cache);
    let fixture = with_conftest
        .selection
        .iter()
        .find(|s| s.test_key == "tests/sub/test_fixture.py")
        .expect("conftest-selected test");
    assert_eq!(fixture.reason, ChangedReason::Conftest);
    assert_eq!(fixture.chain, vec!["tests/sub/conftest.py"]);
    assert!(with_conftest
        .selection
        .iter()
        .any(|s| s.test_key == "tests/test_export.py"));
}

#[test]
fn explained_changed_selection_should_report_data_exact_glob_and_full_run_trigger() {
    let repo = crate::process::TempDir::create().expect("create temp repo");
    let root = repo.path().to_path_buf();
    init_test_repo(&root);
    fs::create_dir_all(root.join("tests")).unwrap();
    fs::create_dir_all(root.join("data/golden")).unwrap();
    fs::write(
        root.join("tests/test_excel.py"),
        "# references data/book.xlsx\ndef test_exact():\n    pass\n",
    )
    .unwrap();
    fs::write(root.join("tests/test_glob.py"), "from pathlib import Path\np = Path('data/golden').glob('*.xlsx')\ndef test_glob():\n    pass\n").unwrap();
    fs::write(
        root.join("tests/test_keep.py"),
        "def test_keep():\n    pass\n",
    )
    .unwrap();
    fs::write(root.join("data/book.xlsx"), "0").unwrap();
    fs::write(root.join("data/golden/new_case.xlsx"), "0").unwrap();
    run_test_git(&root, &["add", "."]);
    run_test_git(&root, &["commit", "-q", "-m", "init"]);

    fs::write(root.join("data/book.xlsx"), "1").unwrap();
    fs::write(root.join("data/golden/new_case.xlsx"), "1").unwrap();
    let cache = root.join(".fast-pytest-cache.json");
    let discovery = discover_changed_tests_explained(&root, &cache);
    let excel = discovery
        .selection
        .iter()
        .find(|s| s.test_key == "tests/test_excel.py")
        .expect("exact data selection");
    assert_eq!(excel.reason, ChangedReason::DataDirect);
    assert_eq!(excel.chain, vec!["data/book.xlsx", "tests/test_excel.py"]);
    let glob = discovery
        .selection
        .iter()
        .find(|s| s.test_key == "tests/test_glob.py")
        .expect("glob data selection");
    assert_eq!(glob.reason, ChangedReason::DataDirGlob);
    assert_eq!(
        glob.chain,
        vec!["data/golden/new_case.xlsx", "tests/test_glob.py"]
    );
    assert!(!discovery
        .selection
        .iter()
        .any(|s| s.test_key == "tests/test_keep.py"));

    fs::write(root.join("pyproject.toml"), "[tool.pytest.ini_options]\n").unwrap();
    let full = discover_changed_tests_explained(&root, &cache);
    assert_eq!(full.full_run_trigger.as_deref(), Some("pyproject.toml"));
    assert!(full
        .selection
        .iter()
        .all(|s| s.reason == ChangedReason::FullRunTrigger));
    assert_eq!(full.selection.len(), full.tests.len());
}

#[test]
fn explained_changed_selection_should_report_transitive_root_conftest_full_run() {
    let repo = crate::process::TempDir::create().expect("create temp repo");
    let root = repo.path().to_path_buf();
    init_test_repo(&root);
    fs::create_dir_all(root.join("pkg")).unwrap();
    fs::create_dir_all(root.join("tests")).unwrap();
    fs::write(root.join("pkg/fixtures.py"), "VALUE = 1\n").unwrap();
    fs::write(root.join("conftest.py"), "from pkg.fixtures import VALUE\n").unwrap();
    fs::write(root.join("tests/test_a.py"), "def test_a():\n    pass\n").unwrap();
    fs::write(root.join("tests/test_b.py"), "def test_b():\n    pass\n").unwrap();
    run_test_git(&root, &["add", "."]);
    run_test_git(&root, &["commit", "-q", "-m", "init"]);

    fs::write(root.join("pkg/fixtures.py"), "VALUE = 2\n").unwrap();
    let cache = root.join(".fast-pytest-cache.json");
    let discovery = discover_changed_tests_explained(&root, &cache);
    assert_eq!(discovery.full_run_trigger.as_deref(), Some("conftest.py"));
    assert_eq!(
        discovery.full_run_chain,
        vec!["pkg/fixtures.py", "conftest.py"]
    );
    assert_eq!(discovery.selection.len(), discovery.tests.len());
    assert!(discovery
        .selection
        .iter()
        .all(|s| s.reason == ChangedReason::FullRunTrigger));
}

#[test]
fn explained_changed_selection_should_report_transitive_nested_and_data_seeded_conftest() {
    // Issue #208: transitive nested `*/conftest.py`, direct data-seeded root `conftest.py`,
    // and transitive `data -> module -> root conftest.py` must report accurate provenance.
    let repo = crate::process::TempDir::create().expect("create temp repo");
    let root = repo.path().to_path_buf();
    init_test_repo(&root);
    fs::create_dir_all(root.join("src/pkg")).unwrap();
    fs::create_dir_all(root.join("tests/sub")).unwrap();
    fs::create_dir_all(root.join("data")).unwrap();
    fs::write(root.join("src/pkg/__init__.py"), "").unwrap();
    fs::write(root.join("src/pkg/fixtures.py"), "VALUE = 1\n").unwrap();
    fs::write(
        root.join("tests/sub/conftest.py"),
        "from pkg.fixtures import VALUE\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/sub/test_fixture.py"),
        "def test_fixture():\n    pass\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/test_other.py"),
        "def test_other():\n    pass\n",
    )
    .unwrap();
    fs::write(root.join("data/book.xlsx"), "0").unwrap();
    run_test_git(&root, &["add", "."]);
    run_test_git(&root, &["commit", "-q", "-m", "init"]);

    // 1. Transitive nested conftest: src/pkg/fixtures.py -> tests/sub/conftest.py
    fs::write(root.join("src/pkg/fixtures.py"), "VALUE = 2\n").unwrap();
    let cache = root.join(".fast-pytest-cache.json");
    let discovery = discover_changed_tests_explained(&root, &cache);
    let sel = discovery
        .selection
        .iter()
        .find(|s| s.test_key == "tests/sub/test_fixture.py")
        .expect("nested conftest test selected");
    assert_eq!(sel.reason, ChangedReason::Conftest);
    assert_eq!(
        sel.chain,
        vec!["src/pkg/fixtures.py", "tests/sub/conftest.py"]
    );
    assert!(!discovery
        .selection
        .iter()
        .any(|s| s.test_key == "tests/test_other.py"));

    // 2. Direct data-seeded root conftest.py: data/book.xlsx -> conftest.py
    run_test_git(&root, &["checkout", "--", "src/pkg/fixtures.py"]);
    fs::write(root.join("conftest.py"), "# loads data/book.xlsx\n").unwrap();
    run_test_git(&root, &["add", "conftest.py"]);
    run_test_git(&root, &["commit", "-q", "-m", "add root conftest"]);
    fs::write(root.join("data/book.xlsx"), "1").unwrap();
    let direct_data = discover_changed_tests_explained(&root, &cache);
    assert_eq!(direct_data.full_run_trigger.as_deref(), Some("conftest.py"));
    assert_eq!(
        direct_data.full_run_chain,
        vec!["data/book.xlsx", "conftest.py"]
    );
    assert_eq!(direct_data.selection.len(), direct_data.tests.len());
    assert!(direct_data
        .selection
        .iter()
        .all(|s| s.reason == ChangedReason::FullRunTrigger));

    // 3. Transitive data -> module -> root conftest.py
    fs::write(
        root.join("src/pkg/fixtures.py"),
        "# loads data/book.xlsx\nVALUE = 1\n",
    )
    .unwrap();
    fs::write(root.join("conftest.py"), "from pkg.fixtures import VALUE\n").unwrap();
    run_test_git(
        &root,
        &[
            "add",
            "src/pkg/fixtures.py",
            "conftest.py",
            "data/book.xlsx",
        ],
    );
    run_test_git(
        &root,
        &["commit", "-q", "-m", "transitive data root conftest"],
    );
    fs::write(root.join("data/book.xlsx"), "2").unwrap();
    let trans_data = discover_changed_tests_explained(&root, &cache);
    assert_eq!(trans_data.full_run_trigger.as_deref(), Some("conftest.py"));
    assert_eq!(
        trans_data.full_run_chain,
        vec!["data/book.xlsx", "src/pkg/fixtures.py", "conftest.py"]
    );
    assert!(trans_data
        .selection
        .iter()
        .all(|s| s.reason == ChangedReason::FullRunTrigger));
}

#[test]
fn scoped_changed_should_preserve_cached_test_meta_and_parametrize_range_hint() {
    // Issue #228: a scoped `--changed` run must preserve previously cached `test_meta`
    // for out-of-scope test files in `.changed-graph`, and `parametrize_range_hint`
    // must roundtrip through the cache onto `TestFile`.
    let repo = crate::process::TempDir::create().expect("create temp repo");
    let root = repo.path().to_path_buf();
    init_test_repo(&root);
    fs::create_dir_all(root.join("tests/a")).unwrap();
    fs::create_dir_all(root.join("tests/b")).unwrap();
    fs::write(
        root.join("tests/a/test_alpha.py"),
        "import pytest\n\n@pytest.mark.parametrize('i', range(300))\ndef test_many(i):\n    assert i >= 0\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/b/test_beta.py"),
        "def test_beta():\n    assert True\n",
    )
    .unwrap();
    run_test_git(&root, &["add", "."]);
    run_test_git(&root, &["commit", "-q", "-m", "init"]);

    fs::write(
        root.join("tests/a/test_alpha.py"),
        "import pytest\n\n@pytest.mark.parametrize('i', range(300))\ndef test_many(i):\n    assert i >= 0  # changed\n",
    )
    .unwrap();
    let cache_path = root.join(".fast-pytest-cache.json");

    // 1. Unscoped run populates `.changed-graph` with `test_meta` for both test files
    // and populates `parametrize_range_hint` on `test_alpha.py`.
    let unscoped =
        discover_changed_tests(&root, &[], &[], None, &cache_path).expect("unscoped discovery");
    let alpha = unscoped
        .iter()
        .find(|t| t.key == "tests/a/test_alpha.py")
        .expect("alpha selected");
    assert_eq!(alpha.parametrize_range_hint, 300);

    // 2. Scoped run targeting only `tests/b` must NOT wipe `test_meta` for out-of-scope
    // `tests/a/test_alpha.py` in `.changed-graph`.
    let scoped_paths = vec![root.join("tests/b")];
    let _scoped = discover_changed_tests(&root, &scoped_paths, &[], None, &cache_path)
        .expect("scoped discovery");

    let graph = load_changed_graph_cache(&changed_graph_cache_path(&cache_path))
        .expect("changed-graph cache present");
    let alpha_entry = graph
        .files
        .get("tests/a/test_alpha.py")
        .expect("alpha entry preserved");
    let alpha_meta = alpha_entry
        .test_meta
        .as_ref()
        .expect("out-of-scope test_meta must be preserved across scoped runs");
    assert_eq!(alpha_meta.parametrize_range_hint, 300);
    assert!(alpha_meta
        .test_nodes
        .contains("tests/a/test_alpha.py::test_many"));
}
