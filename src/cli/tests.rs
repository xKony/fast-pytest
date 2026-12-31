use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::planner::{Bucket, ExecutionPlan, JobsSource, WorkUnit};
use crate::scheduler::{SchedulerMode, SchedulerSelection};

use super::*;

fn make_temp_dir() -> crate::process::TempDir {
    crate::process::TempDir::create().expect("create test temp dir")
}

#[test]
fn resolve_path_should_absolutize_and_normalize_dot_segments() {
    let base = if cfg!(windows) {
        PathBuf::from(r"D:\workspace\repo\sub")
    } else {
        PathBuf::from("/workspace/repo/sub")
    };

    let resolved = resolve_path(Path::new("../backend/./tests/.."), &base);
    let expected = if cfg!(windows) {
        PathBuf::from(r"D:\workspace\repo\backend")
    } else {
        PathBuf::from("/workspace/repo/backend")
    };
    assert_eq!(resolved, expected);
    assert!(resolved.is_absolute());
    assert!(!resolved.to_string_lossy().starts_with(r"\\?\"));
}

#[test]
fn parse_args_from_should_normalize_relative_root_and_cache_file() {
    let tmp = make_temp_dir();
    let backend = tmp.path().join("backend");
    fs::create_dir_all(&backend).unwrap();

    let opts = parse_args_from(
        [
            "--root".to_string(),
            "./backend".to_string(),
            "--cache-file".to_string(),
            "backend/.custom-cache.json".to_string(),
        ],
        tmp.path(),
    )
    .unwrap()
    .expect("expected CliOptions");

    assert!(opts.root.is_absolute());
    assert_eq!(opts.root, resolve_path(Path::new("backend"), tmp.path()));
    assert!(opts.cache_file.is_absolute());
    assert_eq!(
        opts.cache_file.strip_prefix(&opts.root).unwrap(),
        Path::new(".custom-cache.json")
    );
}

#[test]
fn parse_args_from_should_reject_missing_root_directory() {
    let tmp = make_temp_dir();
    let err = parse_args_from(
        ["--root".to_string(), "does-not-exist".to_string()],
        tmp.path(),
    )
    .expect_err("expected error for missing --root");

    assert!(
        err.contains("root path does not exist or is not a directory"),
        "unexpected error: {err}"
    );
}

#[test]
fn parse_pytest_cmd_should_support_quoted_paths_with_spaces_and_direct_file_paths() {
    let cmd = parse_pytest_cmd(r#""C:\Program Files\Python312\python.exe" -m pytest"#)
        .expect("parse quoted Windows path");
    assert_eq!(
        cmd.program,
        PathBuf::from(r"C:\Program Files\Python312\python.exe")
    );
    assert_eq!(cmd.args, vec!["-m", "pytest"]);

    let single =
        parse_pytest_cmd("'/opt/my python/bin/python' -m pytest").expect("parse single quotes");
    assert_eq!(single.program, PathBuf::from("/opt/my python/bin/python"));
    assert_eq!(single.args, vec!["-m", "pytest"]);

    let tmp = make_temp_dir();
    let spaced_dir = tmp.path().join("Program Files").join("Python");
    fs::create_dir_all(&spaced_dir).unwrap();
    let exe = spaced_dir.join("pytest.exe");
    fs::write(&exe, "").unwrap();
    let direct =
        parse_pytest_cmd(&exe.to_string_lossy()).expect("parse existing unquoted file path");
    assert_eq!(direct.program, exe);
    assert!(direct.args.is_empty());
}

#[test]
fn parse_args_from_should_support_equals_and_compact_jobs_syntax() {
    let tmp = make_temp_dir();
    let backend = tmp.path().join("backend");
    fs::create_dir_all(&backend).unwrap();

    let opts = parse_args_from(
        [
            "--jobs=6".to_string(),
            "--root=backend".to_string(),
            "--base=main".to_string(),
            "--serial-pattern=*excel*".to_string(),
            "--cache-file=custom.json".to_string(),
            "--pytest=python -m pytest".to_string(),
        ],
        tmp.path(),
    )
    .unwrap()
    .expect("expected CliOptions");

    assert_eq!(opts.explicit_jobs, Some((6, JobsSource::Cli)));
    assert_eq!(opts.root, resolve_path(Path::new("backend"), tmp.path()));
    assert!(opts.changed);
    assert_eq!(opts.base_ref.as_deref(), Some("main"));
    assert_eq!(opts.serial_patterns, vec!["*excel*".to_string()]);
    assert_eq!(
        opts.cache_file,
        resolve_path(Path::new("custom.json"), tmp.path())
    );
    let cmd = opts.pytest_cmd.expect("expected pytest_cmd");
    assert_eq!(cmd.program, PathBuf::from("python"));
    assert_eq!(cmd.args, vec!["-m", "pytest"]);

    let compact = parse_args_from(["-j3".to_string()], tmp.path())
        .unwrap()
        .expect("expected CliOptions for -j3");
    assert_eq!(compact.explicit_jobs, Some((3, JobsSource::Cli)));

    for empty_flag in [
        "--root=",
        "--base=",
        "--serial-pattern=",
        "--cache-file=",
        "--pytest=",
        "--jobs=",
        "-j=",
    ] {
        let err = parse_args_from([empty_flag.to_string()], tmp.path())
            .expect_err(&format!("expected error for {empty_flag}"));
        assert!(
            err.contains("missing value") || err.contains("invalid --jobs"),
            "unexpected error for {empty_flag}: {err}"
        );
    }
    let err = parse_args_from(["--base=--output=/tmp/pwn".to_string()], tmp.path())
        .expect_err("expected leading-dash --base error");
    assert!(
        err.contains("must not start with '-'"),
        "unexpected error: {err}"
    );
}

#[test]
fn parse_args_from_should_apply_pyproject_config_and_allow_cli_overrides() {
    let tmp = make_temp_dir();
    let proj = tmp.path().join("proj");
    fs::create_dir_all(&proj).unwrap();
    fs::write(
        proj.join("pyproject.toml"),
        r#"
[tool.fast-pytest]
jobs = 3
serial_patterns = ["*excel*"]
cache_file = ".cache/timings.json"
no_cache = false
junitxml = "reports/junit.xml"
pytest = "python -m pytest"
"#,
    )
    .unwrap();

    // 1. Defaults come from [tool.fast-pytest].
    let opts = parse_args_from(["--root".to_string(), "proj".to_string()], tmp.path())
        .unwrap()
        .expect("expected CliOptions");
    assert_eq!(opts.explicit_jobs, Some((3, JobsSource::Config)));
    assert_eq!(opts.serial_patterns, vec!["*excel*"]);
    assert_eq!(
        opts.cache_file,
        resolve_path(Path::new("proj/.cache/timings.json"), tmp.path())
    );
    assert!(opts.use_cache);
    assert_eq!(
        opts.junit_output,
        Some(resolve_path(
            Path::new("proj/reports/junit.xml"),
            tmp.path()
        ))
    );
    let cmd = opts.pytest_cmd.expect("expected pytest_cmd from config");
    assert_eq!(cmd.program, PathBuf::from("python"));
    assert_eq!(cmd.args, vec!["-m", "pytest"]);

    // 2. CLI flags override scalar config options and append serial patterns.
    let opts2 = parse_args_from(
        [
            "--root=proj".to_string(),
            "-j5".to_string(),
            "--serial-pattern=tests/db/*".to_string(),
            "--no-cache".to_string(),
            "--junitxml=custom.xml".to_string(),
        ],
        tmp.path(),
    )
    .unwrap()
    .expect("expected overridden CliOptions");
    assert_eq!(opts2.explicit_jobs, Some((5, JobsSource::Cli)));
    assert_eq!(opts2.serial_patterns, vec!["*excel*", "tests/db/*"]);
    assert!(!opts2.use_cache);
    assert_eq!(
        opts2.junit_output,
        Some(resolve_path(Path::new("custom.xml"), tmp.path()))
    );
}

#[test]
fn parse_args_from_should_handle_version_flags() {
    let tmp = make_temp_dir();
    assert!(parse_args_from(["-V".to_string()], tmp.path())
        .unwrap()
        .is_none());
    assert!(parse_args_from(["--version".to_string()], tmp.path())
        .unwrap()
        .is_none());
    assert_eq!(
        version_string(),
        format!("fast-pytest {}", env!("CARGO_PKG_VERSION"))
    );

    let err = parse_args_from(["--version=1".to_string()], tmp.path())
        .expect_err("expected error for --version=1");
    assert!(err.contains("unknown option"), "unexpected error: {err}");
}

#[test]
fn parse_args_from_should_parse_scheduler_flags_and_config_override() {
    let tmp = make_temp_dir();
    let proj = tmp.path().join("proj");
    fs::create_dir_all(&proj).unwrap();
    fs::write(
        proj.join("pyproject.toml"),
        "[tool.fast-pytest]\nscheduler = \"static\"\n",
    )
    .unwrap();

    let from_cfg = parse_args_from(["--root=proj".to_string()], tmp.path())
        .unwrap()
        .expect("opts from config");
    assert_eq!(from_cfg.scheduler, SchedulerMode::Static);

    let cli_override = parse_args_from(
        ["--root=proj".to_string(), "--scheduler=dynamic".to_string()],
        tmp.path(),
    )
    .unwrap()
    .expect("opts overridden to dynamic");
    assert_eq!(cli_override.scheduler, SchedulerMode::Dynamic);

    let static_alias = parse_args_from(["--static".to_string()], tmp.path())
        .unwrap()
        .expect("opts with --static");
    assert_eq!(static_alias.scheduler, SchedulerMode::Static);

    let err = parse_args_from(["--scheduler=invalid".to_string()], tmp.path())
        .expect_err("expected error for invalid --scheduler");
    assert!(
        err.contains("invalid --scheduler"),
        "unexpected error: {err}"
    );
}

#[test]
fn take_flag_value_should_reject_missing_value_before_option_like_tokens() {
    let tmp = make_temp_dir();
    let cases = [
        ("--root", "--dry-run", "--root"),
        ("--jobs", "--dry-run", "--jobs"),
        ("-j", "--dry-run", "--jobs"),
        ("--base", "--dry-run", "--base"),
        ("--serial-pattern", "--dry-run", "--serial-pattern"),
        ("--serial-pattern", "--", "--serial-pattern"),
        ("--pytest", "--dry-run", "--pytest"),
        ("--cache-file", "--dry-run", "--cache-file"),
        ("--split-threshold", "--dry-run", "--split-threshold"),
        ("--scheduler", "-v", "--scheduler"),
        ("--junitxml", "--dry-run", "--junitxml"),
        ("--junitxml", "--changed", "--junitxml"),
        ("--junit-xml", "-v", "--junit-xml"),
    ];
    for (flag, next, label) in cases {
        let err = parse_args_from([flag.to_string(), next.to_string()], tmp.path())
            .expect_err(&format!("expected error for {flag} {next}"));
        assert_eq!(
            err,
            format!("missing value for {label}"),
            "unexpected error for {flag} {next}"
        );
    }
}

#[test]
fn take_flag_value_should_accept_inline_values_starting_with_dash() {
    let tmp = make_temp_dir();
    let opts = parse_args_from(["--serial-pattern=-weird".to_string()], tmp.path())
        .unwrap()
        .expect("expected CliOptions");
    assert_eq!(opts.serial_patterns, vec!["-weird".to_string()]);

    let err = parse_args_from(["--scheduler=-weird".to_string()], tmp.path())
        .expect_err("expected downstream scheduler validation error");
    assert!(
        err.contains("invalid --scheduler value: -weird"),
        "unexpected error: {err}"
    );

    let err = parse_args_from(["--split-threshold=-1".to_string()], tmp.path())
        .expect_err("expected downstream split-threshold validation error");
    assert!(
        err.contains("--split-threshold must be >= 1.0"),
        "unexpected error: {err}"
    );
}

#[test]
fn parse_pytest_cmd_should_reject_empty_program_tokens_but_keep_empty_args() {
    for raw in [r#""""#, "''", r#""   ""#, "'   '", "\"\" -q"] {
        let err =
            parse_pytest_cmd(raw).expect_err(&format!("expected empty program error for {raw:?}"));
        assert!(
            err.contains("--pytest command cannot be empty"),
            "unexpected error for {raw:?}: {err}"
        );
    }

    let cmd = parse_pytest_cmd(r#"python -c """#).expect("empty later argument allowed");
    assert_eq!(cmd.program, PathBuf::from("python"));
    assert_eq!(cmd.args, vec!["-c", ""]);
}

#[test]
fn parse_args_from_should_reject_empty_pytest_option_values() {
    let tmp = make_temp_dir();
    let cases = [
        vec!["--pytest".to_string(), String::new()],
        vec!["--pytest=".to_string()],
        vec!["--pytest".to_string(), r#""""#.to_string()],
        vec!["--pytest".to_string(), "''".to_string()],
        vec!["--pytest=\"\"".to_string()],
    ];
    for args in cases {
        let err = parse_args_from(args.clone(), tmp.path())
            .expect_err(&format!("expected error for {args:?}"));
        assert!(
            err.contains("missing value for --pytest")
                || err.contains("--pytest command cannot be empty"),
            "unexpected error for {args:?}: {err}"
        );
    }
}

#[test]
fn parse_args_from_should_validate_forwarded_junitxml_arguments() {
    let tmp = make_temp_dir();
    let cases: &[&[&str]] = &[
        &["--junitxml"],
        &["--junitxml", ""],
        &["--junitxml="],
        &["--junitxml", "--dry-run"],
        &["--junit-xml"],
        &["--junit-xml", "   "],
    ];
    for extra in cases {
        let mut args = vec!["--dry-run".to_string(), "--".to_string()];
        args.extend(extra.iter().map(|s| (*s).to_string()));
        let err = parse_args_from(args.clone(), tmp.path())
            .expect_err(&format!("expected error for {args:?}"));
        assert_eq!(
            err, "missing value for --junitxml",
            "unexpected error for {args:?}"
        );
    }
}

#[test]
fn parse_args_from_should_resolve_forwarded_junitxml_against_root() {
    let tmp = make_temp_dir();
    let proj = tmp.path().join("proj");
    fs::create_dir_all(&proj).unwrap();

    let opts = parse_args_from(
        [
            "--dry-run".to_string(),
            "--root=proj".to_string(),
            "--".to_string(),
            "--junitxml=forwarded.xml".to_string(),
            "-q".to_string(),
        ],
        tmp.path(),
    )
    .unwrap()
    .expect("expected CliOptions");
    assert_eq!(
        opts.junit_output,
        Some(resolve_path(Path::new("forwarded.xml"), &proj))
    );
    assert_eq!(opts.extra_pytest_args, vec!["-q".to_string()]);
}

#[test]
fn parse_args_from_os_should_return_clean_error_for_non_unicode_argv() {
    let tmp = make_temp_dir();
    let bad = non_unicode_arg();
    let err = parse_args_from_os([bad], tmp.path())
        .expect_err("expected clean non-Unicode argument error");
    assert!(
        err.contains("command-line argument is not valid Unicode"),
        "unexpected error: {err}"
    );
}

#[cfg(unix)]
fn non_unicode_arg() -> OsString {
    use std::os::unix::ffi::OsStringExt;
    OsString::from_vec(vec![0xff])
}

#[cfg(windows)]
fn non_unicode_arg() -> OsString {
    use std::os::windows::ffi::OsStringExt;
    OsString::from_wide(&[0xD800])
}

#[test]
fn parse_args_from_should_resolve_relative_positional_paths_against_cwd() {
    let tmp = make_temp_dir();
    let proj = tmp.path().join("sub");
    fs::create_dir_all(proj.join("tests")).unwrap();
    fs::write(proj.join("tests").join("test_a.py"), "def test_a(): pass\n").unwrap();

    let opts = parse_args_from(
        [
            "--root".to_string(),
            "sub".to_string(),
            "./sub/tests/../tests/test_a.py".to_string(),
        ],
        tmp.path(),
    )
    .unwrap()
    .expect("expected CliOptions");
    assert_eq!(opts.root, resolve_path(Path::new("sub"), tmp.path()));
    assert_eq!(
        opts.search_paths,
        vec![resolve_path(Path::new("sub/tests/test_a.py"), tmp.path())]
    );
    assert!(opts.search_paths[0].is_absolute());
}

fn make_sample_plan() -> ExecutionPlan {
    ExecutionPlan {
        parallel_buckets: vec![
            Bucket {
                id: 0,
                files: vec!["tests/test_a.py".to_string()],
                estimated_secs: 2.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec!["pandas".to_string()],
            },
            Bucket {
                id: 1,
                files: vec!["tests/test_b.py".to_string(), "tests/test_c.py".to_string()],
                estimated_secs: 1.5,
                import_overhead_secs: 0.0,
                affinity_groups: vec!["pure-unit".to_string()],
            },
        ],
        work_units: vec![
            WorkUnit {
                target: "tests/test_a.py".to_string(),
                grouped_targets: Vec::new(),
                estimated_secs: 2.0,
                affinity_imports: Arc::from(["pandas".to_string()]),
                conftest_dir: String::new(),
            },
            WorkUnit {
                target: "tests/test_b.py".to_string(),
                grouped_targets: Vec::new(),
                estimated_secs: 1.0,
                affinity_imports: Arc::from([]),
                conftest_dir: "tests".to_string(),
            },
            WorkUnit {
                target: "tests/test_c.py".to_string(),
                grouped_targets: Vec::new(),
                estimated_secs: 0.5,
                affinity_imports: Arc::from([]),
                conftest_dir: String::new(),
            },
        ],
        gui_files: Vec::new(),
        gui_folded_files: Vec::new(),
        serial_files: vec!["tests/test_serial.py".to_string()],
        serial_affinity_imports: Vec::new(),
        split_files: 0,
        split_test_count: 0,
        has_cold_estimates: false,
        expected_param_sets: std::collections::BTreeMap::new(),
    }
}

#[test]
fn format_scheduler_description_should_include_fallback_and_auto_reason() {
    let explicit_dyn = SchedulerSelection {
        mode: SchedulerMode::Dynamic,
        reason: "explicit".to_string(),
    };
    assert_eq!(
        format_scheduler_description(&explicit_dyn, None),
        "dynamic (explicit)"
    );
    assert_eq!(
        format_scheduler_description(&explicit_dyn, Some("non-Python pytest command")),
        "static (fallback from dynamic: non-Python pytest command)"
    );

    let auto_dyn = SchedulerSelection {
        mode: SchedulerMode::Dynamic,
        reason: "auto: 0/3 parallel files cached (<80%)".to_string(),
    };
    assert_eq!(
        format_scheduler_description(&auto_dyn, Some("only 1 parallel worker")),
        "static (fallback from dynamic: only 1 parallel worker; auto: 0/3 parallel files cached (<80%))"
    );
}

#[test]
fn format_plan_summary_and_details_should_show_work_queue_in_dynamic_mode() {
    let plan = make_sample_plan();
    let summary = format_plan_summary(4, &plan, true, 1.2);
    assert_eq!(
        summary,
        "fast-pytest: planned 4 test file(s) across 2 dynamic worker(s) + 1 serial file(s) in 1.2 ms"
    );

    let details = format_plan_details(&plan, true);
    assert!(details
        .contains("work queue (3 files across 2 dynamic workers, LPT order; pulled at runtime):"));
    assert!(details.contains("- tests/test_a.py (est 2.00s, affinity: pandas)"));
    assert!(details.contains("- tests/test_b.py (est 1.00s, affinity: conftest:tests)"));
    assert!(details.contains("- tests/test_c.py (est 0.50s, affinity: pure-unit)"));
    assert!(details.contains("serial (1 files):"));
    assert!(!details.contains("shard-0"));
}

#[test]
fn format_plan_summary_and_details_should_show_shards_in_static_mode() {
    let plan = make_sample_plan();
    let summary = format_plan_summary(4, &plan, false, 1.2);
    assert_eq!(
        summary,
        "fast-pytest: planned 4 test file(s) into 2 parallel shard(s) + 1 serial file(s) in 1.2 ms"
    );

    let details = format_plan_details(&plan, false);
    assert!(details.contains("shard-0 (1 files, est 2.00s, affinity: pandas):"));
    assert!(details.contains("shard-1 (2 files, est 1.50s, affinity: pure-unit):"));
    assert!(details.contains("serial (1 files):"));
    assert!(!details.contains("work queue"));
}

#[test]
fn format_plan_summary_and_details_should_label_folded_non_gui_files_separately() {
    let mut plan = make_sample_plan();
    plan.parallel_buckets.clear();
    plan.work_units.clear();
    plan.gui_files = vec!["tests/test_ui.py".to_string()];
    plan.gui_folded_files = vec![
        "tests/test_unit_a.py".to_string(),
        "tests/test_unit_b.py".to_string(),
    ];

    let summary = format_plan_summary(4, &plan, false, 1.2);
    assert_eq!(
        summary,
        "fast-pytest: planned 4 test file(s) into 1 gui lane (1 gui + 2 non-gui file(s)) + 1 serial file(s) in 1.2 ms"
    );

    let details = format_plan_details(&plan, false);
    assert!(
        details.contains("gui lane (1 gui + 2 non-gui file(s)):"),
        "{details}"
    );
    assert!(details.contains("- tests/test_ui.py\n"), "{details}");
    assert!(
        details.contains("- tests/test_unit_a.py (folded non-gui)\n"),
        "{details}"
    );
    assert!(
        details.contains("- tests/test_unit_b.py (folded non-gui)\n"),
        "{details}"
    );
}

#[test]
fn format_plan_summary_should_show_plain_gui_lane_when_nothing_folded() {
    let mut plan = make_sample_plan();
    plan.parallel_buckets.clear();
    plan.work_units.clear();
    plan.gui_files = vec!["tests/test_ui.py".to_string()];

    let summary = format_plan_summary(4, &plan, false, 1.2);
    assert_eq!(
        summary,
        "fast-pytest: planned 4 test file(s) into 1 gui lane (1 file(s)) + 1 serial file(s) in 1.2 ms"
    );

    let details = format_plan_details(&plan, false);
    assert!(details.contains("gui lane (1 file(s)):"), "{details}");
    assert!(!details.contains("folded non-gui"), "{details}");
}

#[test]
fn parse_args_should_accept_threads_per_worker_and_reject_invalid_values() {
    let dir = crate::process::TempDir::create().expect("create temp dir");
    let default_opts = parse_args_from(Vec::<String>::new(), dir.path())
        .expect("default parse")
        .expect("CliOptions");
    assert_eq!(
        default_opts.threads_per_worker,
        crate::worker::ThreadsPerWorker::Auto
    );

    let fixed_opts = parse_args_from(
        ["--threads-per-worker".to_string(), "3".to_string()],
        dir.path(),
    )
    .expect("fixed parse")
    .expect("CliOptions");
    assert_eq!(
        fixed_opts.threads_per_worker,
        crate::worker::ThreadsPerWorker::Fixed(3)
    );

    let off_opts = parse_args_from(["--threads-per-worker=off".to_string()], dir.path())
        .expect("off parse")
        .expect("CliOptions");
    assert_eq!(
        off_opts.threads_per_worker,
        crate::worker::ThreadsPerWorker::Unbounded
    );

    assert!(parse_args_from(
        ["--threads-per-worker".to_string(), "0".to_string()],
        dir.path(),
    )
    .is_err());
}

#[test]
fn format_plan_details_should_annotate_grouped_work_units() {
    let mut plan = make_sample_plan();
    plan.work_units[0].grouped_targets = vec![
        "tests/test_a.py::test_2".to_string(),
        "tests/test_a.py::test_3".to_string(),
    ];
    let details = format_plan_details(&plan, true);
    assert!(
        details.contains("tests/test_a.py (+2 grouped) (est 2.00s, affinity: pandas)"),
        "{details}"
    );
}
