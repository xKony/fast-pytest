use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use super::{
    discover_test_files_with_config, discover_test_files_with_overrides, map_maybe_parallel,
    TestFile, PARALLEL_READ_THRESHOLD,
};
use crate::pytest_config::{PytestConfig, PytestOverrides};

fn discover_test_files(
    root: &Path,
    search_paths: &[PathBuf],
    serial_patterns: &[String],
) -> Result<Vec<TestFile>, String> {
    discover_test_files_with_cached_pyproject(root, search_paths, serial_patterns, None, None)
}

fn discover_test_files_with_cached_pyproject(
    root: &Path,
    search_paths: &[PathBuf],
    serial_patterns: &[String],
    cached_pyproject: Option<&str>,
    cli_norecursedirs: Option<&[String]>,
) -> Result<Vec<TestFile>, String> {
    let overrides = PytestOverrides {
        norecursedirs: cli_norecursedirs.map(|cli| cli.to_vec()),
        ..Default::default()
    };
    discover_test_files_with_overrides(
        root,
        search_paths,
        serial_patterns,
        cached_pyproject,
        &overrides,
    )
}

#[test]
fn discover_test_files_should_honor_python_files_and_fnmatch_norecursedirs() {
    let tmp = crate::process::TempDir::create().expect("create temp dir");
    let root = tmp.path();
    fs::write(
        root.join("pytest.ini"),
        "[pytest]\npython_files = check_*.py\nnorecursedirs = env[12]\n",
    )
    .unwrap();
    fs::create_dir_all(root.join("env1")).unwrap();
    fs::create_dir_all(root.join("env3")).unwrap();
    fs::write(root.join("check_x.py"), "def test_x(): pass\n").unwrap();
    fs::write(root.join("test_y.py"), "def test_y(): pass\n").unwrap();
    fs::write(root.join("env1/check_a.py"), "def test_a(): pass\n").unwrap();
    fs::write(root.join("env3/check_b.py"), "def test_b(): pass\n").unwrap();

    let keys: Vec<String> = discover_test_files(root, &[], &[])
        .expect("discover with python_files and char-class norecursedirs")
        .into_iter()
        .map(|t| t.key)
        .collect();
    assert_eq!(
        keys,
        vec!["check_x.py".to_string(), "env3/check_b.py".to_string()]
    );
}

#[test]
fn discover_test_files_should_not_apply_collect_ignore_to_explicitly_passed_files() {
    let tmp = crate::process::TempDir::create().expect("create temp dir");
    let root = tmp.path();
    fs::create_dir_all(root.join("tests")).unwrap();
    fs::write(
        root.join("tests/conftest.py"),
        "collect_ignore = [\"test_ig.py\"]\n",
    )
    .unwrap();
    fs::write(root.join("tests/test_ig.py"), "def test_ig(): pass\n").unwrap();
    fs::write(root.join("tests/test_ok.py"), "def test_ok(): pass\n").unwrap();

    let root_keys: Vec<String> = discover_test_files(root, &[], &[])
        .expect("discover root")
        .into_iter()
        .map(|t| t.key)
        .collect();
    assert_eq!(root_keys, vec!["tests/test_ok.py".to_string()]);

    let explicit_keys: Vec<String> =
        discover_test_files(root, &[PathBuf::from("tests/test_ig.py")], &[])
            .expect("discover explicit ignored file")
            .into_iter()
            .map(|t| t.key)
            .collect();
    assert_eq!(explicit_keys, vec!["tests/test_ig.py".to_string()]);

    // Explicit directory still applies its own conftest's file ignores.
    let dir_keys: Vec<String> = discover_test_files(root, &[PathBuf::from("tests")], &[])
        .expect("discover explicit dir")
        .into_iter()
        .map(|t| t.key)
        .collect();
    assert_eq!(dir_keys, vec!["tests/test_ok.py".to_string()]);
}

#[test]
fn discover_test_files_should_skip_symlink_directory_cycles() {
    let dir = crate::process::TempDir::create().expect("create temp dir");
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
    let dir = crate::process::TempDir::create().expect("create temp dir");
    fs::write(
        dir.path().join("pytest.ini"),
        "[pytest]\nnorecursedirs = .pytest_cache node_modules custom_skip\n",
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
    let dir = crate::process::TempDir::create().expect("create temp dir");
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
    let dir = crate::process::TempDir::create().expect("create temp dir");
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
    let dir = crate::process::TempDir::create().expect("create temp dir");
    let err = discover_test_files(dir.path(), &[PathBuf::from("tests/nonexistent.py")], &[])
        .expect_err("missing search path should fail");
    assert!(
        err.contains("search path does not exist"),
        "unexpected error message: {err}"
    );
}

#[test]
fn discover_test_files_should_disable_split_for_scoped_ancestor_conftest() {
    let dir = crate::process::TempDir::create().expect("create temp dir");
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
fn discover_test_files_should_exclude_conftest_collect_ignore_files() {
    let tmp = crate::process::TempDir::create().expect("create temp dir");
    let root = tmp.path();
    fs::create_dir_all(root.join("tests/ignored_sub")).unwrap();
    fs::write(
        root.join("tests/conftest.py"),
        "collect_ignore = [\"test_ig.py\", \"ignored_sub\"]\ncollect_ignore_glob = [\"*_skip.py\"]\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/test_ig.py"),
        "def test_a(): assert False\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/ignored_sub/test_nested.py"),
        "def test_b(): assert False\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/test_auto_skip.py"),
        "def test_c(): assert False\n",
    )
    .unwrap();
    fs::write(root.join("tests/test_real.py"), "def test_ok(): pass\n").unwrap();

    let tests = discover_test_files_with_config(root, &[], &[], &PytestConfig::default())
        .expect("discover tests");
    let keys: Vec<&str> = tests.iter().map(|t| t.key.as_str()).collect();
    assert_eq!(keys, vec!["tests/test_real.py"]);
}

#[test]
fn map_maybe_parallel_should_preserve_order_below_and_above_threshold() {
    let small: Vec<usize> = (0..5).collect();
    assert_eq!(
        map_maybe_parallel(&small, PARALLEL_READ_THRESHOLD, |x| x * 2),
        vec![0, 2, 4, 6, 8]
    );

    let large: Vec<usize> = (0..64).collect();
    let expected: Vec<usize> = large.iter().map(|x| x * 3 + 1).collect();
    assert_eq!(
        map_maybe_parallel(&large, PARALLEL_READ_THRESHOLD, |x| x * 3 + 1),
        expected
    );
}

#[test]
fn discover_test_files_should_propagate_transitive_third_party_imports() {
    let guard = crate::process::TempDir::create().expect("create temp dir");
    let root = guard.path();
    fs::create_dir_all(root.join("bizapp")).unwrap();
    fs::create_dir_all(root.join("tests")).unwrap();
    fs::create_dir_all(root.join("src/srclib")).unwrap();

    fs::write(root.join("bizapp/__init__.py"), "import pandas\n").unwrap();
    fs::write(
        root.join("bizapp/excel_verifier.py"),
        "from . import helper\n",
    )
    .unwrap();
    fs::write(root.join("bizapp/helper.py"), "import openpyxl\n").unwrap();
    fs::write(root.join("bizapp/rules.py"), "import math\n").unwrap();
    fs::write(root.join("src/srclib/__init__.py"), "").unwrap();
    fs::write(root.join("src/srclib/db.py"), "import sqlalchemy\n").unwrap();

    fs::write(
        root.join("tests/test_ref.py"),
        "from bizapp.excel_verifier import diff_workbooks\ndef test_r(): pass\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/test_rules.py"),
        "from bizapp.rules import calc\ndef test_u(): pass\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/test_src.py"),
        "from srclib.db import connect\ndef test_s(): pass\n",
    )
    .unwrap();

    let tests = discover_test_files_with_config(root, &[], &[], &PytestConfig::default())
        .expect("discover tests");
    let by_key: BTreeMap<&str, &BTreeSet<String>> = tests
        .iter()
        .map(|t| (t.key.as_str(), &t.affinity_imports))
        .collect();

    let ref_aff = by_key["tests/test_ref.py"];
    assert!(ref_aff.contains("openpyxl"));
    assert!(!ref_aff.contains("pandas"));

    let rules_aff = by_key["tests/test_rules.py"];
    assert!(!rules_aff.contains("openpyxl"));
    assert!(!rules_aff.contains("pandas"));

    let src_aff = by_key["tests/test_src.py"];
    assert!(src_aff.contains("sqlalchemy"));
}

#[test]
fn discover_test_files_should_skip_dot_dirs_by_default_and_allow_explicit_targeting() {
    let guard = crate::process::TempDir::create().expect("create temp dir");
    let root = guard.path();
    fs::create_dir_all(root.join("tests")).unwrap();
    fs::create_dir_all(root.join(".claude/worktrees/feat")).unwrap();
    fs::create_dir_all(root.join(".worktrees/other")).unwrap();
    fs::write(root.join("tests/test_main.py"), "def test_ok(): pass\n").unwrap();
    fs::write(
        root.join(".claude/worktrees/feat/test_stale.py"),
        "def test_stale(): pass\n",
    )
    .unwrap();
    fs::write(
        root.join(".worktrees/other/test_other.py"),
        "def test_other(): pass\n",
    )
    .unwrap();

    let keys: Vec<String> = discover_test_files(root, &[], &[])
        .expect("discover from root")
        .into_iter()
        .map(|t| t.key)
        .collect();
    assert_eq!(keys, vec!["tests/test_main.py".to_string()]);

    // Explicitly targeting a hidden worktree directory still works.
    let targeted: Vec<String> =
        discover_test_files(root, &[PathBuf::from(".claude/worktrees/feat")], &[])
            .expect("discover explicit hidden worktree")
            .into_iter()
            .map(|t| t.key)
            .collect();
    assert_eq!(
        targeted,
        vec![".claude/worktrees/feat/test_stale.py".to_string()]
    );
}

#[test]
fn discover_test_files_should_honor_config_and_cli_norecursedirs_overrides() {
    let guard = crate::process::TempDir::create().expect("create temp dir");
    let root = guard.path();
    fs::write(
        root.join("pytest.ini"),
        "[pytest]\nnorecursedirs = custom_skip\n",
    )
    .unwrap();
    fs::create_dir_all(root.join(".hidden")).unwrap();
    fs::create_dir_all(root.join("worktrees/feat")).unwrap();
    fs::create_dir_all(root.join("custom_skip")).unwrap();
    fs::write(root.join("test_root.py"), "def test_r(): pass\n").unwrap();
    fs::write(root.join(".hidden/test_h.py"), "def test_h(): pass\n").unwrap();
    fs::write(
        root.join("worktrees/feat/test_wt.py"),
        "def test_wt(): pass\n",
    )
    .unwrap();
    fs::write(root.join("custom_skip/test_cs.py"), "def test_cs(): pass\n").unwrap();

    // Explicit pytest.ini norecursedirs without `.*` replaces defaults, matching pytest.
    let from_ini: Vec<String> = discover_test_files(root, &[], &[])
        .expect("discover with pytest.ini override")
        .into_iter()
        .map(|t| t.key)
        .collect();
    assert_eq!(
        from_ini,
        vec![
            ".hidden/test_h.py".to_string(),
            "test_root.py".to_string(),
            "worktrees/feat/test_wt.py".to_string(),
        ]
    );

    // CLI override replaces pytest.ini norecursedirs.
    let cli = vec![".*".to_string(), "worktrees".to_string()];
    let from_cli: Vec<String> =
        discover_test_files_with_cached_pyproject(root, &[], &[], None, Some(&cli))
            .expect("discover with CLI override")
            .into_iter()
            .map(|t| t.key)
            .collect();
    assert_eq!(
        from_cli,
        vec![
            "custom_skip/test_cs.py".to_string(),
            "test_root.py".to_string(),
        ]
    );
}

#[test]
fn discover_should_support_positional_node_ids_and_reject_outside_root_paths() {
    let tmp = crate::process::TempDir::create().expect("create temp dir");
    let root = tmp.path().join("proj");
    fs::create_dir_all(root.join("tests")).unwrap();
    fs::write(root.join("tests/test_a.py"), "def test_ok(): pass\n").unwrap();
    fs::write(root.join("tests/test_b.py"), "def test_other(): pass\n").unwrap();

    let target = root.join("tests/test_a.py::test_ok");
    let tests = discover_test_files_with_config(
        &root,
        std::slice::from_ref(&target),
        &[],
        &PytestConfig::default(),
    )
    .expect("discover node target");
    assert_eq!(tests.len(), 1);
    assert_eq!(tests[0].key, "tests/test_a.py::test_ok");
    assert!(!tests[0].split_safe);

    let outside = tmp.path().join("outside.py");
    fs::write(&outside, "def test_x(): pass\n").unwrap();
    let err = discover_test_files_with_config(
        &root,
        std::slice::from_ref(&outside),
        &[],
        &PytestConfig::default(),
    )
    .expect_err("outside-root path should error");
    assert!(err.contains("outside --root"), "unexpected error: {err}");
    let escaped = root.join("tests/../../outside.py");
    let err = discover_test_files_with_config(
        &root,
        std::slice::from_ref(&escaped),
        &[],
        &PytestConfig::default(),
    )
    .expect_err("escaped path should error");
    assert!(err.contains("outside --root"), "unexpected error: {err}");
}

#[cfg(unix)]
#[test]
fn discover_should_accept_absolute_target_through_symlinked_root_alias() {
    use std::os::unix::fs::symlink;

    let tmp = crate::process::TempDir::create().expect("create temp dir");
    let root = tmp.path().join("real-proj");
    fs::create_dir_all(root.join("tests")).unwrap();
    fs::write(root.join("tests/test_a.py"), "def test_ok(): pass\n").unwrap();
    let alias = tmp.path().join("alias-proj");
    symlink(&root, &alias).unwrap();

    let alias_target = alias.join("tests/test_a.py");
    assert!(super::paths::path_is_within_root(&root, &alias_target));

    let tests = discover_test_files_with_config(
        &root,
        std::slice::from_ref(&alias_target),
        &[],
        &PytestConfig::default(),
    )
    .expect("discover via symlinked root alias");
    assert_eq!(tests.len(), 1);
    assert_eq!(tests[0].key, "tests/test_a.py");

    let reverse_alias = discover_test_files_with_config(
        &alias,
        &[root.join("tests/test_a.py")],
        &[],
        &PytestConfig::default(),
    )
    .expect("discover with symlinked root and real target");
    assert_eq!(reverse_alias.len(), 1);
    assert_eq!(reverse_alias[0].key, "tests/test_a.py");
}

#[test]
fn discover_should_propagate_ancestor_conftest_gui_imports() {
    let tmp = crate::process::TempDir::create().expect("create temp dir");
    let root = tmp.path();
    fs::create_dir_all(root.join("tests")).unwrap();
    fs::write(
        root.join("tests/conftest.py"),
        "import pytest\nimport PySide6\n@pytest.fixture\ndef qapp():\n    return PySide6\n",
    )
    .unwrap();
    fs::write(root.join("tests/test_a.py"), "def test_a(qapp): pass\n").unwrap();
    fs::write(root.join("tests/test_b.py"), "def test_b(qapp): pass\n").unwrap();

    let tests = discover_test_files_with_config(root, &[], &[], &PytestConfig::default())
        .expect("discover tests");
    assert_eq!(tests.len(), 2);
    for test in &tests {
        assert!(
            test.gui_imports.contains("PySide6"),
            "{:?}",
            test.gui_imports
        );
    }
}

#[test]
fn discover_should_detect_transitive_conftest_tkinter_pil_imagetk_and_qt_fixtures() {
    let tmp = crate::process::TempDir::create().expect("create temp dir");
    let root = tmp.path();
    fs::create_dir_all(root.join("gui_pkg")).unwrap();
    fs::create_dir_all(root.join("tests/tk_suite")).unwrap();
    fs::write(root.join("gui_pkg/__init__.py"), "").unwrap();
    fs::write(root.join("gui_pkg/tk_wrapper.py"), "import _tkinter\n").unwrap();
    fs::write(
        root.join("tests/tk_suite/conftest.py"),
        "from gui_pkg.tk_wrapper import *\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/tk_suite/test_indirect.py"),
        "def test_indirect(): pass\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/test_imagetk.py"),
        "from PIL import ImageTk\ndef test_img(): pass\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/test_pil_headless.py"),
        "from PIL import Image\ndef test_headless(): pass\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/test_qt_fixture.py"),
        "def test_widget(qtbot, tmp_path):\n    assert qtbot is not None\n",
    )
    .unwrap();

    let tests = discover_test_files_with_config(root, &[], &[], &PytestConfig::default())
        .expect("discover tests");
    let by_key: std::collections::HashMap<&str, &TestFile> =
        tests.iter().map(|t| (t.key.as_str(), t)).collect();

    assert!(
        by_key["tests/tk_suite/test_indirect.py"]
            .gui_imports
            .contains("_tkinter"),
        "transitive conftest.py GUI import must propagate: {:?}",
        by_key["tests/tk_suite/test_indirect.py"].gui_imports
    );
    assert!(
        by_key["tests/test_imagetk.py"]
            .gui_imports
            .contains("PIL.ImageTk"),
        "PIL.ImageTk must be classified as GUI: {:?}",
        by_key["tests/test_imagetk.py"].gui_imports
    );
    assert!(
        by_key["tests/test_pil_headless.py"].gui_imports.is_empty(),
        "headless PIL.Image must stay non-GUI: {:?}",
        by_key["tests/test_pil_headless.py"].gui_imports
    );
    assert!(
        by_key["tests/test_qt_fixture.py"]
            .gui_imports
            .contains("pytestqt"),
        "qtbot fixture parameter must mark file as GUI: {:?}",
        by_key["tests/test_qt_fixture.py"].gui_imports
    );
}

#[test]
fn detect_local_test_packages_should_match_top_level_test_dirs_only() {
    let guard = crate::process::TempDir::create().expect("create temp dir");
    let root = guard.path();
    fs::create_dir_all(root.join("tests")).unwrap();
    fs::create_dir_all(root.join("rich")).unwrap();
    fs::create_dir_all(root.join("src/test")).unwrap();
    fs::create_dir_all(root.join("test")).unwrap();
    fs::write(root.join("tests/test_a.py"), "def test_a(): pass\n").unwrap();
    fs::write(root.join("rich/test_b.py"), "def test_b(): pass\n").unwrap();
    fs::write(root.join("test/test_c.py"), "def test_c(): pass\n").unwrap();

    let make = |key: &str| TestFile {
        key: key.to_string(),
        affinity_imports: BTreeSet::new(),
        gui_imports: BTreeSet::new(),
        is_gui_serial: false,
        conftest_dir: String::new(),
        is_serial: false,
        test_nodes: BTreeSet::new(),
        fixture_groups: Vec::new(),
        split_safe: true,
        parametrize_range_hint: 0,
        cold_cost_hint_ms: 0,
    };
    let excluded = super::detect_local_test_packages(
        root,
        &[
            make("tests/test_a.py"),
            make("rich/test_b.py"),
            make("test/test_c.py"),
            make("test_root.py"),
        ],
    );
    assert_eq!(excluded, BTreeSet::from(["tests".to_string()]));
}
