use std::fs;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::planner::{Bucket, ExecutionPlan, WorkUnit};
use crate::process::TempDir;
use crate::scheduler::SchedulerMode;

use super::super::orchestrate::run_plan_with_options;
use super::super::shard::{run_shard_process, MAX_CMDLINE_LEN};
use super::super::{PytestCmd, RunConfig, RunContext, RunOutcome};
use super::{create_stub_pytest, find_test_python, work_unit};

#[test]
fn run_plan_should_stream_shards_and_capture_timings_only_for_passing_shards() {
    let tmp = TempDir::create().expect("create test temp dir");
    let pytest_cmd = create_stub_pytest(tmp.path());
    let plan = ExecutionPlan {
        parallel_buckets: vec![
            Bucket {
                id: 0,
                files: vec!["tests/test_a.py".to_string()],
                estimated_secs: 1.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec![],
            },
            Bucket {
                id: 1,
                files: vec!["tests/test_fail.py".to_string()],
                estimated_secs: 1.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec![],
            },
        ],
        work_units: vec![],
        gui_files: Vec::new(),
        gui_folded_files: Vec::new(),
        serial_files: vec!["tests/test_serial.py".to_string()],
        serial_affinity_imports: Vec::new(),
        split_files: 0,
        split_test_count: 0,
        has_cold_estimates: false,
        expected_param_sets: std::collections::BTreeMap::new(),
    };
    let config = RunConfig {
        root: tmp.path().to_path_buf(),
        pytest_cmd,
        extra_args: vec![],
        record_timings: true,
        junit_output: None,
        coverage: None,
        fail_fast: false,
        continue_on_collection_errors: false,
        scheduler: SchedulerMode::Static,
        explicit_files: Vec::new(),
        pytest_addopts_env: None,
        threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
        use_pool: false,
    };
    let cancel = AtomicBool::new(false);
    let mut streamed_labels = Vec::new();

    let summary = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, None, |sr| {
        streamed_labels.push(sr.label.clone());
    })
    .expect("run_plan_with_options");

    assert_eq!(streamed_labels.len(), 3);
    assert_eq!(streamed_labels.last().map(String::as_str), Some("serial"));
    assert_eq!(summary.outcome, RunOutcome::Failed);
    assert!(summary.updated_timings.contains_key("tests/test_a.py"));
    assert!(summary.updated_timings.contains_key("tests/test_serial.py"));
    assert!(
        summary.updated_timings.contains_key("tests/test_fail.py"),
        "completed non-fail-fast exit-1 shard must retain timings (#179): {:?}",
        summary.updated_timings
    );
}

#[test]
fn run_shard_process_should_split_chunks_and_retain_completed_exit1_timings_without_fail_fast() {
    let tmp = TempDir::create().expect("create test temp dir");
    let pytest_cmd = create_stub_pytest(tmp.path());
    let config = RunConfig {
        root: tmp.path().to_path_buf(),
        pytest_cmd,
        extra_args: vec![],
        record_timings: true,
        junit_output: None,
        coverage: None,
        fail_fast: false,
        continue_on_collection_errors: false,
        scheduler: SchedulerMode::Static,
        explicit_files: Vec::new(),
        pytest_addopts_env: None,
        threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
        use_pool: false,
    };
    let files = vec![
        "tests/test_pass.py".to_string(),
        "tests/test_fail.py".to_string(),
    ];
    let junit_path = tmp.path().join("junit-shard-0.xml");
    let cancel = AtomicBool::new(false);
    let abort = AtomicBool::new(false);
    let ctx = RunContext {
        config: &config,
        temp_dir: tmp.path(),
        max_cmdline_len: 1,
        cancel: &cancel,
        abort: &abort,
        static_plugin: None,
        affinity_by_file: None,
        serial_affinity_imports: None,
        param_guards_path: None,
        progress: None,
    };

    // Force 1 file per chunk with a tiny command-line budget.
    let sr = run_shard_process("shard-0".to_string(), "0", 1, &files, &junit_path, &ctx)
        .expect("run_shard_process");

    assert_eq!(sr.outcome, RunOutcome::Failed);
    assert!(!sr.incomplete_timings);
    assert!(sr.stdout.contains("ARG=tests/test_pass.py"));
    assert!(sr.stdout.contains("ARG=tests/test_fail.py"));
    assert!(
        sr.file_durations.contains_key("tests/test_pass.py")
            && sr.file_durations.contains_key("tests/test_fail.py"),
        "completed non-fail-fast exit-1 chunks must preserve timings (#179): {:?}",
        sr.file_durations
    );
}

#[test]
fn exit_code_has_complete_timings_should_drop_collection_errors_and_fail_fast_exit1() {
    use crate::runner::exit_code_has_complete_timings;
    assert!(exit_code_has_complete_timings(0, false));
    assert!(exit_code_has_complete_timings(0, true));
    assert!(exit_code_has_complete_timings(1, false));
    assert!(!exit_code_has_complete_timings(1, true));
    assert!(!exit_code_has_complete_timings(2, false));
    assert!(!exit_code_has_complete_timings(3, false));
    assert!(!exit_code_has_complete_timings(4, false));
    assert!(exit_code_has_complete_timings(5, false));
}

#[test]
fn run_shard_process_should_skip_junitxml_injection_when_user_supplies_it() {
    let tmp = TempDir::create().expect("create test temp dir");
    let pytest_cmd = create_stub_pytest(tmp.path());
    let user_xml = tmp.path().join("user-report.xml");
    let config = RunConfig {
        root: tmp.path().to_path_buf(),
        pytest_cmd,
        extra_args: vec![format!("--junitxml={}", user_xml.display())],
        record_timings: true,
        junit_output: None,
        coverage: None,
        fail_fast: false,
        continue_on_collection_errors: false,
        scheduler: SchedulerMode::Static,
        explicit_files: Vec::new(),
        pytest_addopts_env: None,
        threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
        use_pool: false,
    };
    let files = vec!["tests/test_a.py".to_string()];
    let junit_path = tmp.path().join("junit-shard-0.xml");
    let cancel = AtomicBool::new(false);
    let abort = AtomicBool::new(false);
    let ctx = RunContext {
        config: &config,
        temp_dir: tmp.path(),
        max_cmdline_len: MAX_CMDLINE_LEN,
        cancel: &cancel,
        abort: &abort,
        static_plugin: None,
        affinity_by_file: None,
        serial_affinity_imports: None,
        param_guards_path: None,
        progress: None,
    };

    let sr = run_shard_process("shard-0".to_string(), "0", 1, &files, &junit_path, &ctx)
        .expect("run_shard_process");

    assert_eq!(sr.outcome, RunOutcome::Passed);
    assert!(
        sr.stdout.contains("JUNIT_COUNT=1"),
        "expected only the user's --junitxml flag, got stdout:\n{}",
        sr.stdout
    );
    assert!(sr.file_durations.is_empty());
}

#[test]
fn run_plan_should_abort_when_cancelled() {
    let tmp = TempDir::create().expect("create test temp dir");
    let pytest_cmd = create_stub_pytest(tmp.path());
    let plan = ExecutionPlan {
        parallel_buckets: vec![Bucket {
            id: 0,
            files: vec!["tests/test_a.py".to_string()],
            estimated_secs: 1.0,
            import_overhead_secs: 0.0,
            affinity_groups: vec![],
        }],
        work_units: vec![],
        gui_files: Vec::new(),
        gui_folded_files: Vec::new(),
        serial_files: vec!["tests/test_serial.py".to_string()],
        serial_affinity_imports: Vec::new(),
        split_files: 0,
        split_test_count: 0,
        has_cold_estimates: false,
        expected_param_sets: std::collections::BTreeMap::new(),
    };
    let config = RunConfig {
        root: tmp.path().to_path_buf(),
        pytest_cmd,
        extra_args: vec![],
        record_timings: false,
        junit_output: None,
        coverage: None,
        fail_fast: false,
        continue_on_collection_errors: false,
        scheduler: SchedulerMode::Static,
        explicit_files: Vec::new(),
        pytest_addopts_env: None,
        threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
        use_pool: false,
    };
    let cancel = AtomicBool::new(true);
    let mut callbacks = 0;

    let err = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, None, |_| {
        callbacks += 1;
    })
    .expect_err("expected cancelled run to return Err");

    assert!(err.contains("interrupted"), "unexpected error: {err}");
    assert_eq!(callbacks, 0);
}

#[test]
fn run_plan_should_merge_junit_xml_and_skip_serial_lane_on_fail_fast() {
    let tmp = TempDir::create().expect("create test temp dir");
    let pytest_cmd = create_stub_pytest(tmp.path());
    let merged_xml = tmp.path().join("reports").join("merged.xml");
    let plan = ExecutionPlan {
        parallel_buckets: vec![
            Bucket {
                id: 0,
                files: vec!["tests/test_a.py".to_string()],
                estimated_secs: 1.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec![],
            },
            Bucket {
                id: 1,
                files: vec!["tests/test_fail.py".to_string()],
                estimated_secs: 1.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec![],
            },
        ],
        work_units: vec![],
        gui_files: Vec::new(),
        gui_folded_files: Vec::new(),
        serial_files: vec!["tests/test_serial.py".to_string()],
        serial_affinity_imports: Vec::new(),
        split_files: 0,
        split_test_count: 0,
        has_cold_estimates: false,
        expected_param_sets: std::collections::BTreeMap::new(),
    };
    let config = RunConfig {
        root: tmp.path().to_path_buf(),
        pytest_cmd,
        extra_args: vec![],
        record_timings: false,
        junit_output: Some(merged_xml.clone()),
        coverage: None,
        fail_fast: true,
        continue_on_collection_errors: false,
        scheduler: SchedulerMode::Static,
        explicit_files: Vec::new(),
        pytest_addopts_env: None,
        threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
        use_pool: false,
    };
    let cancel = AtomicBool::new(false);
    let mut streamed_labels = Vec::new();

    let summary = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, None, |sr| {
        streamed_labels.push(sr.label.clone());
    })
    .expect("run_plan_with_options with fail_fast + junit_output");

    assert_eq!(summary.outcome, RunOutcome::Failed);
    assert!(
        !streamed_labels.iter().any(|l| l == "serial"),
        "serial lane must be skipped when fail_fast triggers: {streamed_labels:?}"
    );
    let xml_text = fs::read_to_string(&merged_xml).expect("read merged JUnit XML");
    assert!(xml_text.contains("<testsuites name=\"fast-pytest\""));
    assert!(xml_text.contains("tests/test_fail.py"));
}

#[test]
fn run_plan_static_fail_fast_should_record_completed_chunks_of_aborted_shard() {
    let tmp = TempDir::create().expect("create test temp dir");
    let python = find_test_python();
    let stub_pytest = r#"import os
import pathlib
import time


def _junit_path(args):
    for arg in args:
        if arg.startswith("--junitxml="):
            return arg.split("=", 1)[1]
    return None


def main(args, plugins=None):
    target = args[-1]
    junit = _junit_path(args)
    if target.endswith("test_pass_first.py"):
        if junit:
            pathlib.Path(junit).write_text(
                '<testsuite name="pytest" tests="2" failures="0" errors="0" skipped="0" time="0.02">'
                '<testcase classname="stub" name="test_one" file="tests/test_pass_first.py" time="0.01"/>'
                '<testcase classname="stub" name="test_two" file="tests/test_pass_first.py" time="0.01"/>'
                '</testsuite>',
                encoding="utf-8",
            )
        print("=== 2 passed in 0.02s ===")
        pathlib.Path("chunk0_done.flag").write_text("ok", encoding="utf-8")
        return 0
    if target.endswith("test_hang_until_aborted.py"):
        pathlib.Path("hang_started.flag").write_text("ok", encoding="utf-8")
        time.sleep(30.0)
        return 0
    if target.endswith("test_fail_sibling.py"):
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not os.path.exists("chunk0_done.flag"):
            time.sleep(0.01)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not os.path.exists("hang_started.flag"):
            time.sleep(0.01)
        if junit:
            pathlib.Path(junit).write_text(
                '<testsuite name="pytest" tests="1" failures="1" errors="0" skipped="0" time="0.03">'
                '<testcase classname="stub" name="test_boom" file="tests/test_fail_sibling.py" time="0.03">'
                '<failure message="boom">boom</failure></testcase></testsuite>',
                encoding="utf-8",
            )
        print("=== 1 failed in 0.03s ===")
        return 1
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1:]))
"#;
    fs::write(tmp.path().join("pytest.py"), stub_pytest).expect("write stub pytest.py");

    let merged_xml = tmp.path().join("reports").join("merged.xml");
    let plan = ExecutionPlan {
        parallel_buckets: vec![
            Bucket {
                id: 0,
                files: vec![
                    "tests/test_pass_first.py".to_string(),
                    "tests/test_hang_until_aborted.py".to_string(),
                    "tests/test_never_third.py".to_string(),
                ],
                estimated_secs: 40.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec![],
            },
            Bucket {
                id: 1,
                files: vec!["tests/test_fail_sibling.py".to_string()],
                estimated_secs: 20.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec![],
            },
        ],
        work_units: vec![
            work_unit("tests/test_pass_first.py", 30.0),
            work_unit("tests/test_fail_sibling.py", 20.0),
            work_unit("tests/test_hang_until_aborted.py", 10.0),
            work_unit("tests/test_never_third.py", 5.0),
        ],
        gui_files: vec![],
        gui_folded_files: Vec::new(),
        serial_files: vec![],
        serial_affinity_imports: vec![],
        split_files: 0,
        split_test_count: 0,
        has_cold_estimates: false,
        expected_param_sets: std::collections::BTreeMap::new(),
    };
    let config = RunConfig {
        root: tmp.path().to_path_buf(),
        pytest_cmd: PytestCmd::new(python, vec!["-m".to_string(), "pytest".to_string()]),
        extra_args: vec![],
        record_timings: true,
        junit_output: Some(merged_xml.clone()),
        coverage: None,
        fail_fast: true,
        continue_on_collection_errors: false,
        scheduler: SchedulerMode::Static,
        explicit_files: Vec::new(),
        pytest_addopts_env: None,
        threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
        use_pool: false,
    };
    let cancel = AtomicBool::new(false);
    let mut reported = Vec::new();

    // A tiny command-line budget on the non-plugin wrapper path forces one file per
    // chunk so shard-0 completes a chunk before a sibling's fail-fast aborts it mid-flight.
    let summary = run_plan_with_options(&plan, &config, 1, &cancel, Some(None), |sr| {
        reported.push((
            sr.label.clone(),
            sr.aborted,
            sr.counts.passed,
            sr.counts.failed,
        ));
    })
    .expect("static fail-fast run");

    assert_eq!(summary.outcome, RunOutcome::Failed);
    assert_eq!(summary.counts.passed, 2);
    assert_eq!(summary.counts.failed, 1);
    assert!(
        reported
            .iter()
            .any(|(label, aborted, passed, _)| label == "shard-0" && *aborted && *passed == 2),
        "aborted multi-chunk shard must report completed chunk counts: {reported:?}"
    );
    assert!(
        summary.updated_timings.is_empty(),
        "aborted/failed shards must not record file timings: {:?}",
        summary.updated_timings
    );
    assert!(
        summary.updated_test_timings.is_empty(),
        "aborted/failed shards must not record test timings: {:?}",
        summary.updated_test_timings
    );

    let xml_text = fs::read_to_string(&merged_xml).expect("read merged JUnit XML");
    assert!(
        xml_text.contains("tests/test_pass_first.py"),
        "completed chunk from aborted shard must be present in merged JUnit XML:\n{xml_text}"
    );
    assert!(
        xml_text.contains("tests/test_fail_sibling.py"),
        "failing sibling suite must be present in merged JUnit XML:\n{xml_text}"
    );
    assert!(
        !xml_text.contains("tests/test_hang_until_aborted.py")
            && !xml_text.contains("tests/test_never_third.py"),
        "aborted/in-flight chunks must not appear in merged JUnit XML:\n{xml_text}"
    );
}

#[test]
fn run_plan_static_should_abort_sibling_shards_on_worker_error() {
    let tmp = TempDir::create().expect("create test temp dir");
    let python = find_test_python();
    let stub_pytest = r#"import time

def main(args):
    time.sleep(30.0)
    return 0
"#;
    fs::write(tmp.path().join("pytest.py"), stub_pytest).expect("write stub pytest.py");

    let plan = ExecutionPlan {
        parallel_buckets: vec![
            Bucket {
                id: 0,
                files: vec!["tests/test_hang.py".to_string()],
                estimated_secs: 30.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec![],
            },
            Bucket {
                id: 1,
                files: vec!["tests/test_bad\0name.py".to_string()],
                estimated_secs: 1.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec![],
            },
        ],
        work_units: vec![],
        gui_files: vec![],
        gui_folded_files: Vec::new(),
        serial_files: vec![],
        serial_affinity_imports: vec![],
        split_files: 0,
        split_test_count: 0,
        has_cold_estimates: false,
        expected_param_sets: std::collections::BTreeMap::new(),
    };
    let config = RunConfig {
        root: tmp.path().to_path_buf(),
        pytest_cmd: PytestCmd::new(python, vec!["-m".to_string(), "pytest".to_string()]),
        extra_args: vec![],
        record_timings: false,
        junit_output: None,
        coverage: None,
        fail_fast: false,
        continue_on_collection_errors: false,
        scheduler: SchedulerMode::Static,
        explicit_files: Vec::new(),
        pytest_addopts_env: None,
        threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
        use_pool: false,
    };
    let cancel = AtomicBool::new(false);
    let start = Instant::now();
    let res = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, None, |_| {});
    let elapsed = start.elapsed();

    assert!(res.is_err(), "expected spawn error, got {res:?}");
    assert!(
        elapsed < Duration::from_secs(5),
        "sibling shard was not aborted promptly on worker error (elapsed {elapsed:?})"
    );
}

#[test]
fn run_plan_static_should_use_timing_plugin_without_injecting_junitxml() {
    let tmp = TempDir::create().expect("create test temp dir");
    let python = find_test_python();
    let stub_pytest = r#"class _FakeReport:
    def __init__(self, nodeid, when, outcome, duration):
        self.nodeid = nodeid
        self.when = when
        self.outcome = outcome
        self.duration = duration


def main(args, plugins=None):
    assert plugins, "expected _TimingPlugin"
    assert not any(a.startswith("--junitxml") for a in args), f"unexpected junitxml arg: {args}"
    plugin = plugins[0]
    plugin.pytest_configure(None)
    plugin.pytest_sessionstart(None)
    plugin.pytest_collection_finish(None)
    plugin.pytest_runtest_logreport(_FakeReport("tests/test_a.py::test_one", "call", "passed", 0.25))
    plugin.pytest_runtest_logreport(_FakeReport("tests/test_a.py::test_two", "call", "skipped", 0.05))
    plugin.pytest_sessionfinish(None, 0)
    # Intentionally emit no pytest summary line so counts must come from _TimingPlugin.
    print("custom quiet output")
    return 0
"#;
    fs::write(tmp.path().join("pytest.py"), stub_pytest).expect("write stub pytest.py");

    let plan = ExecutionPlan {
        parallel_buckets: vec![Bucket {
            id: 0,
            files: vec!["tests/test_a.py".to_string()],
            estimated_secs: 0.3,
            import_overhead_secs: 0.0,
            affinity_groups: vec![],
        }],
        work_units: vec![WorkUnit {
            target: "tests/test_a.py".to_string(),
            grouped_targets: Vec::new(),
            estimated_secs: 0.3,
            affinity_imports: Arc::from(["pandas".to_string()]),
            conftest_dir: String::new(),
        }],
        gui_files: vec![],
        gui_folded_files: Vec::new(),
        serial_files: vec![],
        serial_affinity_imports: vec![],
        split_files: 0,
        split_test_count: 0,
        has_cold_estimates: false,
        expected_param_sets: std::collections::BTreeMap::new(),
    };
    let config = RunConfig {
        root: tmp.path().to_path_buf(),
        pytest_cmd: PytestCmd::new(python, vec!["-m".to_string(), "pytest".to_string()]),
        extra_args: vec![],
        record_timings: true,
        junit_output: None,
        coverage: None,
        fail_fast: false,
        continue_on_collection_errors: false,
        scheduler: SchedulerMode::Static,
        explicit_files: Vec::new(),
        pytest_addopts_env: None,
        threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
        use_pool: false,
    };
    let cancel = AtomicBool::new(false);

    let summary = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, None, |_| {})
        .expect("static timing plugin run");

    assert_eq!(summary.outcome, RunOutcome::Passed);
    assert_eq!(summary.counts.passed, 1);
    assert_eq!(summary.counts.skipped, 1);
    assert!((summary.updated_timings["tests/test_a.py"] - 0.30).abs() < 1e-6);
    assert!((summary.updated_test_timings["tests/test_a.py::test_one"] - 0.25).abs() < 1e-6);
    assert!(!summary.startup_overheads.is_empty());
    assert_eq!(summary.collection_samples.len(), 1);
    assert_eq!(summary.collection_samples[0].imports, vec!["pandas"]);
}

#[test]
fn run_plan_static_should_emit_collection_sample_for_serial_lane() {
    let tmp = TempDir::create().expect("create test temp dir");
    let python = find_test_python();
    let stub_pytest = r#"class _FakeReport:
    def __init__(self, nodeid, when, outcome, duration):
        self.nodeid = nodeid
        self.when = when
        self.outcome = outcome
        self.duration = duration


def main(args, plugins=None):
    assert plugins, "expected _TimingPlugin"
    plugin = plugins[0]
    plugin.pytest_configure(None)
    plugin.pytest_sessionstart(None)
    plugin.pytest_collection_finish(None)
    plugin.pytest_runtest_logreport(_FakeReport("tests/test_serial.py::test_one", "call", "passed", 0.12))
    plugin.pytest_sessionfinish(None, 0)
    return 0
"#;
    fs::write(tmp.path().join("pytest.py"), stub_pytest).expect("write stub pytest.py");

    let plan = ExecutionPlan {
        parallel_buckets: vec![],
        work_units: vec![],
        gui_files: vec![],
        gui_folded_files: Vec::new(),
        serial_files: vec!["tests/test_serial.py".to_string()],
        serial_affinity_imports: vec!["openpyxl".to_string()],
        split_files: 0,
        split_test_count: 0,
        has_cold_estimates: false,
        expected_param_sets: std::collections::BTreeMap::new(),
    };
    let config = RunConfig {
        root: tmp.path().to_path_buf(),
        pytest_cmd: PytestCmd::new(python, vec!["-m".to_string(), "pytest".to_string()]),
        extra_args: vec![],
        record_timings: true,
        junit_output: None,
        coverage: None,
        fail_fast: false,
        continue_on_collection_errors: false,
        scheduler: SchedulerMode::Static,
        explicit_files: Vec::new(),
        pytest_addopts_env: None,
        threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
        use_pool: false,
    };
    let cancel = AtomicBool::new(false);

    let summary = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, None, |_| {})
        .expect("static serial run");

    assert_eq!(summary.outcome, RunOutcome::Passed);
    assert_eq!(summary.collection_samples.len(), 1);
    assert_eq!(summary.collection_samples[0].imports, vec!["openpyxl"]);
}

#[test]
fn run_plan_static_should_use_args_file_without_chunking_on_small_cmdline_limit() {
    let python = find_test_python();
    let tmp = TempDir::create().expect("create test temp dir");
    let stub_pytest = r#"
class _FakeReport:
    def __init__(self, nodeid, when, outcome, duration):
        self.nodeid = nodeid
        self.when = when
        self.outcome = outcome
        self.duration = duration


def main(args, plugins=None):
    assert plugins, "expected _TimingPlugin"
    plugin = plugins[0]
    plugin.pytest_configure(None)
    plugin.pytest_sessionstart(None)
    plugin.pytest_collection_finish(None)
    targets = [a for a in args if a.endswith('.py') or '::' in a]
    print(f"INVOKED_COUNT={len(targets)}")
    for t in targets:
        print(f"TARGET={t}")
        plugin.pytest_runtest_logreport(_FakeReport(f"{t}::test_ok" if "::" not in t else t, "call", "passed", 0.05))
    plugin.pytest_sessionfinish(None, 0)
    return 0
"#;
    fs::write(tmp.path().join("pytest.py"), stub_pytest).expect("write stub pytest.py");

    let files = vec![
        "tests/test_make.py::test_a[0]".to_string(),
        "tests/test_make.py::test_a[1]".to_string(),
        "tests/test_make.py::test_a[2]".to_string(),
        "tests/test_other.py".to_string(),
    ];
    let plan = ExecutionPlan {
        parallel_buckets: vec![Bucket {
            id: 0,
            files,
            estimated_secs: 0.2,
            import_overhead_secs: 0.0,
            affinity_groups: vec![],
        }],
        work_units: vec![],
        gui_files: vec![],
        gui_folded_files: Vec::new(),
        serial_files: vec![],
        serial_affinity_imports: vec![],
        split_files: 0,
        split_test_count: 0,
        has_cold_estimates: false,
        expected_param_sets: std::collections::BTreeMap::new(),
    };
    let config = RunConfig {
        root: tmp.path().to_path_buf(),
        pytest_cmd: PytestCmd::new(python, vec!["-m".to_string(), "pytest".to_string()]),
        extra_args: vec![],
        record_timings: true,
        junit_output: None,
        coverage: None,
        fail_fast: false,
        continue_on_collection_errors: false,
        scheduler: SchedulerMode::Static,
        explicit_files: Vec::new(),
        pytest_addopts_env: None,
        threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
        use_pool: false,
    };
    let cancel = AtomicBool::new(false);
    let mut shard_outputs = Vec::new();
    let summary = run_plan_with_options(&plan, &config, 1, &cancel, None, |sr| {
        shard_outputs.push(sr.stdout.clone());
    })
    .expect("static args-file run");

    assert_eq!(summary.outcome, RunOutcome::Passed);
    assert_eq!(shard_outputs.len(), 1);
    assert!(
        shard_outputs[0].contains("INVOKED_COUNT=4"),
        "expected single Python invocation with all 4 targets (#196), got:\n{}",
        shard_outputs[0]
    );
}
