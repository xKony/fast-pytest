use std::fs;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::planner::{Bucket, ExecutionPlan, WorkUnit};
use crate::process::TempDir;
use crate::scheduler::SchedulerMode;

use super::super::orchestrate::run_plan_with_options;
use super::super::shard::MAX_CMDLINE_LEN;
use super::super::{PytestCmd, RunConfig, RunOutcome, RunSummary};
use super::{find_test_python, work_unit};

#[test]
fn run_plan_dynamic_fail_fast_should_preserve_completed_units_and_suppress_aborted_timings() {
    let tmp = TempDir::create().expect("create test temp dir");
    let python = find_test_python();
    let stub_pytest = r#"import os
import time


def _write_junit(args, target, failed):
    junit_path = None
    for arg in args:
        if arg.startswith("--junitxml="):
            junit_path = arg.split("=", 1)[1]
    if not junit_path:
        return
    if failed:
        body = (
            f'<testsuite name="pytest" tests="1" failures="1" errors="0" skipped="0" time="0.02">'
            f'<testcase classname="stub" name="test_boom" file="{target}" time="0.02">'
            f'<failure message="boom">boom</failure></testcase></testsuite>'
        )
    else:
        body = (
            f'<testsuite name="pytest" tests="2" failures="0" errors="0" skipped="0" time="0.02">'
            f'<testcase classname="stub" name="test_one" file="{target}" time="0.01"/>'
            f'<testcase classname="stub" name="test_two" file="{target}" time="0.01"/></testsuite>'
        )
    with open(junit_path, "w", encoding="utf-8") as fh:
        fh.write(body)


def _wait_for_files(paths, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all(os.path.exists(p) for p in paths):
            return
        time.sleep(0.01)


def main(args):
    target = args[-1]
    if target.endswith("test_pass_first.py"):
        _wait_for_files(["fail_started.flag"])
        _write_junit(args, target, failed=False)
        print("2 passed in 0.02s")
        with open("pass_done.flag", "w", encoding="utf-8") as fh:
            fh.write("ok")
        return 0
    if target.endswith("test_hang_until_aborted.py"):
        with open("hang_started.flag", "w", encoding="utf-8") as fh:
            fh.write("ok")
        time.sleep(30.0)
        return 0
    if target.endswith("test_fail_after_pass.py"):
        with open("fail_started.flag", "w", encoding="utf-8") as fh:
            fh.write("ok")
        _wait_for_files(["pass_done.flag", "hang_started.flag"])
        _write_junit(args, target, failed=True)
        print("1 failed in 0.02s")
        return 1
    return 0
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
                ],
                estimated_secs: 40.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec![],
            },
            Bucket {
                id: 1,
                files: vec!["tests/test_fail_after_pass.py".to_string()],
                estimated_secs: 20.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec![],
            },
        ],
        work_units: vec![
            work_unit("tests/test_pass_first.py", 30.0),
            work_unit("tests/test_fail_after_pass.py", 20.0),
            work_unit("tests/test_hang_until_aborted.py", 10.0),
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
        scheduler: SchedulerMode::Dynamic,
        explicit_files: Vec::new(),
        pytest_addopts_env: None,
        threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
        use_pool: false,
    };
    let cancel = AtomicBool::new(false);
    let mut reported = Vec::new();

    let summary = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, None, |sr| {
        reported.push((sr.label.clone(), sr.outcome, sr.aborted, sr.counts.passed));
    })
    .expect("dynamic fail-fast run");

    assert_eq!(summary.outcome, RunOutcome::Failed);
    assert_eq!(
        reported.len(),
        2,
        "both the failing worker and the aborted worker with completed units must be reported: {reported:?}"
    );
    assert!(
        reported
            .iter()
            .any(|(label, outcome, aborted, passed)| *aborted
                && *outcome == RunOutcome::Passed
                && *passed == 2
                && label.contains("aborted")),
        "expected aborted worker with 2 passing tests in reported shards: {reported:?}"
    );
    assert_eq!(summary.counts.passed, 2);
    assert_eq!(summary.counts.failed, 1);
    assert!(
        summary.updated_timings.is_empty(),
        "aborted/failed workers must not record file timings: {:?}",
        summary.updated_timings
    );
    assert!(
        summary.updated_test_timings.is_empty(),
        "aborted/failed workers must not record test timings: {:?}",
        summary.updated_test_timings
    );
    assert!(
        summary.worker_startups.is_empty(),
        "aborted/failed workers must not record worker startup: {:?}",
        summary.worker_startups
    );
    assert!(
        summary.startup_overheads.is_empty(),
        "aborted/failed workers must not record startup overhead: {:?}",
        summary.startup_overheads
    );

    let xml_text = fs::read_to_string(&merged_xml).expect("read merged JUnit XML");
    assert!(
        xml_text.contains("tests/test_pass_first.py"),
        "completed unit from aborted worker must be present in merged JUnit XML:\n{xml_text}"
    );
    assert!(
        xml_text.contains("tests/test_fail_after_pass.py"),
        "failing unit must be present in merged JUnit XML:\n{xml_text}"
    );
    assert!(
        !xml_text.contains("tests/test_hang_until_aborted.py"),
        "in-flight aborted unit must not appear in merged JUnit XML:\n{xml_text}"
    );
}

#[test]
fn run_plan_dynamic_fail_fast_should_omit_aborted_worker_with_zero_completed_units() {
    let tmp = TempDir::create().expect("create test temp dir");
    let python = find_test_python();
    let stub_pytest = r#"import os
import time


def _wait_for_file(path, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if os.path.exists(path):
            return
        time.sleep(0.01)


def main(args):
    target = args[-1]
    if target.endswith("test_hang_first.py"):
        with open("hang_started.flag", "w", encoding="utf-8") as fh:
            fh.write("ok")
        time.sleep(30.0)
        return 0
    if target.endswith("test_fail_fast.py"):
        _wait_for_file("hang_started.flag")
        print("1 failed in 0.01s")
        return 1
    return 0
"#;
    fs::write(tmp.path().join("pytest.py"), stub_pytest).expect("write stub pytest.py");

    let plan = ExecutionPlan {
        parallel_buckets: vec![
            Bucket {
                id: 0,
                files: vec![
                    "tests/test_hang_first.py".to_string(),
                    "tests/test_never_run.py".to_string(),
                ],
                estimated_secs: 40.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec![],
            },
            Bucket {
                id: 1,
                files: vec!["tests/test_fail_fast.py".to_string()],
                estimated_secs: 20.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec![],
            },
        ],
        work_units: vec![
            work_unit("tests/test_hang_first.py", 30.0),
            work_unit("tests/test_fail_fast.py", 20.0),
            work_unit("tests/test_never_run.py", 10.0),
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
        record_timings: false,
        junit_output: None,
        coverage: None,
        fail_fast: true,
        continue_on_collection_errors: false,
        scheduler: SchedulerMode::Dynamic,
        explicit_files: Vec::new(),
        pytest_addopts_env: None,
        threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
        use_pool: false,
    };
    let cancel = AtomicBool::new(false);
    let mut reported_count = 0usize;

    let summary = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, None, |_| {
        reported_count += 1;
    })
    .expect("dynamic fail-fast run with 0-unit aborted worker");

    assert_eq!(summary.outcome, RunOutcome::Failed);
    assert_eq!(reported_count, 1);
    assert_eq!(summary.counts.passed, 0);
    assert_eq!(summary.counts.failed, 1);
}

#[test]
fn run_plan_dynamic_should_abort_sibling_workers_on_worker_error() {
    let tmp = TempDir::create().expect("create test temp dir");
    let python = find_test_python();
    let stub_pytest = r#"import os
import time


def _wait_for_file(path, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if os.path.exists(path):
            return
        time.sleep(0.01)


def main(args):
    target = args[-1]
    if target.endswith("test_hang.py"):
        with open("hang_started.flag", "w", encoding="utf-8") as fh:
            fh.write("ok")
        time.sleep(30.0)
        return 0
    if target.endswith("test_crash.py"):
        _wait_for_file("hang_started.flag")
        os._exit(2)
    if target.endswith("test_never_run.py"):
        with open("never_run.flag", "w", encoding="utf-8") as fh:
            fh.write("ok")
        return 0
    return 0
"#;
    fs::write(tmp.path().join("pytest.py"), stub_pytest).expect("write stub pytest.py");

    let plan = ExecutionPlan {
        parallel_buckets: vec![
            Bucket {
                id: 0,
                files: vec![
                    "tests/test_hang.py".to_string(),
                    "tests/test_never_run.py".to_string(),
                ],
                estimated_secs: 40.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec![],
            },
            Bucket {
                id: 1,
                files: vec!["tests/test_crash.py".to_string()],
                estimated_secs: 20.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec![],
            },
        ],
        work_units: vec![
            work_unit("tests/test_hang.py", 30.0),
            work_unit("tests/test_crash.py", 20.0),
            work_unit("tests/test_never_run.py", 10.0),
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
        record_timings: false,
        junit_output: None,
        coverage: None,
        fail_fast: false,
        continue_on_collection_errors: false,
        scheduler: SchedulerMode::Dynamic,
        explicit_files: Vec::new(),
        pytest_addopts_env: None,
        threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
        use_pool: false,
    };
    let cancel = AtomicBool::new(false);
    let start = Instant::now();
    let res = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, None, |_| {});
    let elapsed = start.elapsed();

    assert!(res.is_err(), "expected worker crash error, got {res:?}");
    assert!(
        elapsed < Duration::from_secs(5),
        "sibling worker was not aborted promptly on worker error (elapsed {elapsed:?})"
    );
    assert!(
        !tmp.path().join("never_run.flag").exists(),
        "queued unit should not have been started after sibling worker error"
    );
}

fn run_warm_serial_handoff_fixture(scheduler: SchedulerMode) -> (RunSummary, String, String) {
    let python = find_test_python();
    let tmp = TempDir::create().expect("create temp dir");
    let stub_pytest = r#"import json
import os
import pathlib
import time


class _FakeReport:
    def __init__(self, nodeid, when, outcome, duration):
        self.nodeid = nodeid
        self.when = when
        self.outcome = outcome
        self.duration = duration


def main(args, plugins=None):
    target = args[-1]
    shard_id = os.environ.get("PYTEST_SHARD_ID")
    shard_count = os.environ.get("PYTEST_SHARD_COUNT")
    events_dir = pathlib.Path("events")
    events_dir.mkdir(exist_ok=True)
    if target.endswith("test_serial.py"):
        # Confirm both parallel workers already exited (wrote their done markers) and
        # wait is unnecessary since siblings must be gone before serial starts.
        record = {
            "pid": os.getpid(),
            "shard_id": shard_id,
            "shard_count": shard_count,
            "parallel_done": sorted(p.name for p in events_dir.glob("done-*.txt")),
        }
        pathlib.Path("serial_record.json").write_text(json.dumps(record), encoding="utf-8")
    else:
        time.sleep(0.25 if target.endswith("test_numpy.py") else 0.02)
        for t in args:
            if t.endswith(".py"):
                name = pathlib.Path(t).stem
                (events_dir / f"done-{name}.txt").write_text(str(os.getpid()), encoding="utf-8")
    if plugins:
        plugin = plugins[0]
        plugin.pytest_configure(None)
        plugin.pytest_sessionstart(None)
        plugin.pytest_collection_finish(None)
        for t in args:
            if t.endswith(".py"):
                plugin.pytest_runtest_logreport(
                    _FakeReport(f"{t}::test_ok", "call", "passed", 0.01)
                )
        plugin.pytest_sessionfinish(None, 0)
    return 0
"#;
    fs::write(tmp.path().join("pytest.py"), stub_pytest).expect("write stub pytest.py");

    let plan = ExecutionPlan {
        parallel_buckets: vec![
            Bucket {
                id: 0,
                files: vec!["tests/test_numpy.py".to_string()],
                estimated_secs: 3.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec!["numpy".to_string()],
            },
            Bucket {
                id: 1,
                files: vec![
                    "tests/test_polars_1.py".to_string(),
                    "tests/test_polars_2.py".to_string(),
                ],
                estimated_secs: 3.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec!["polars".to_string()],
            },
        ],
        work_units: vec![
            WorkUnit {
                target: "tests/test_numpy.py".to_string(),
                grouped_targets: Vec::new(),
                estimated_secs: 3.0,
                affinity_imports: Arc::from(["numpy".to_string()]),
                conftest_dir: String::new(),
            },
            WorkUnit {
                target: "tests/test_polars_1.py".to_string(),
                grouped_targets: Vec::new(),
                estimated_secs: 2.0,
                affinity_imports: Arc::from(["polars".to_string(), "openpyxl".to_string()]),
                conftest_dir: String::new(),
            },
            WorkUnit {
                target: "tests/test_polars_2.py".to_string(),
                grouped_targets: Vec::new(),
                estimated_secs: 1.0,
                affinity_imports: Arc::from(["polars".to_string(), "openpyxl".to_string()]),
                conftest_dir: String::new(),
            },
        ],
        gui_files: Vec::new(),
        gui_folded_files: Vec::new(),
        serial_files: vec!["tests/test_serial.py".to_string()],
        serial_affinity_imports: vec![
            "openpyxl".to_string(),
            "polars".to_string(),
            "sqlalchemy".to_string(),
        ],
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
        scheduler,
        explicit_files: Vec::new(),
        pytest_addopts_env: None,
        threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
        use_pool: false,
    };
    let cancel = AtomicBool::new(false);

    let summary = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, None, |_| {})
        .expect("run with warm serial handoff");

    let polars_pid = fs::read_to_string(tmp.path().join("events/done-test_polars_1.txt"))
        .expect("polars worker pid");
    let serial_json =
        fs::read_to_string(tmp.path().join("serial_record.json")).expect("serial record");
    (summary, polars_pid, serial_json)
}

#[test]
fn run_plan_dynamic_should_reuse_best_matching_warm_worker_for_serial_lane() {
    let (summary, polars_pid, serial_json) =
        run_warm_serial_handoff_fixture(SchedulerMode::Dynamic);

    assert_eq!(summary.outcome, RunOutcome::Passed);
    assert_eq!(summary.counts.passed, 4);
    assert_eq!(summary.worker_startups.len(), 2);
    assert!(
        serial_json.contains(&format!("\"pid\": {polars_pid}")),
        "expected serial to reuse polars worker pid {polars_pid}, got {serial_json}"
    );
    assert!(
        serial_json.contains("\"shard_id\": \"serial\""),
        "got {serial_json}"
    );
    assert!(
        serial_json.contains("\"shard_count\": \"1\""),
        "got {serial_json}"
    );
    assert!(
        serial_json.contains("done-test_numpy.txt")
            && serial_json.contains("done-test_polars_1.txt")
            && serial_json.contains("done-test_polars_2.txt"),
        "all parallel units must finish before serial starts: {serial_json}"
    );
    assert!(
        summary
            .collection_samples
            .iter()
            .any(|s| s.imports == vec!["sqlalchemy"]),
        "warm serial lane must emit only uncached serial imports: {:?}",
        summary.collection_samples
    );
}

#[test]
fn run_plan_static_should_reuse_best_matching_shard_worker_for_serial_lane() {
    let (summary, polars_pid, serial_json) = run_warm_serial_handoff_fixture(SchedulerMode::Static);

    assert_eq!(summary.outcome, RunOutcome::Passed);
    assert_eq!(summary.counts.passed, 4);
    assert_eq!(summary.worker_startups.len(), 1);
    assert_eq!(summary.startup_overheads.len(), 1);
    assert!(
        serial_json.contains(&format!("\"pid\": {polars_pid}")),
        "expected serial to reuse polars shard pid {polars_pid}, got {serial_json}"
    );
    assert!(
        serial_json.contains("\"shard_id\": \"serial\""),
        "got {serial_json}"
    );
    assert!(
        serial_json.contains("\"shard_count\": \"1\""),
        "got {serial_json}"
    );
    assert!(
        serial_json.contains("done-test_numpy.txt")
            && serial_json.contains("done-test_polars_1.txt")
            && serial_json.contains("done-test_polars_2.txt"),
        "all parallel shards must finish before serial starts: {serial_json}"
    );
    assert!(
        summary
            .collection_samples
            .iter()
            .any(|s| s.imports == vec!["sqlalchemy"]),
        "warm serial lane must emit only uncached serial imports: {:?}",
        summary.collection_samples
    );
}

#[test]
fn run_plan_dynamic_should_abort_when_gui_lane_fails_fast() {
    let python = find_test_python();
    let tmp = TempDir::create().expect("create temp dir");
    let stub_pytest = r#"import pathlib
import sys
import time


class _FakeReport:
    def __init__(self, nodeid, when, outcome, duration):
        self.nodeid = nodeid
        self.when = when
        self.outcome = outcome
        self.duration = duration


def main(args, plugins=None):
    target = args[-1]
    if target.endswith("test_gui.py"):
        time.sleep(0.05)
        if plugins:
            plugin = plugins[0]
            plugin.pytest_configure(None)
            plugin.pytest_sessionstart(None)
            plugin.pytest_collection_finish(None)
            plugin.pytest_runtest_logreport(
                _FakeReport(f"{target}::test_gui_fail", "call", "failed", 0.01)
            )
            plugin.pytest_sessionfinish(None, 1)
        return 1
    pathlib.Path("slow_started.txt").write_text("1", encoding="utf-8")
    time.sleep(5.0)
    pathlib.Path("slow_finished.txt").write_text("1", encoding="utf-8")
    return 0
"#;
    fs::write(tmp.path().join("pytest.py"), stub_pytest).expect("write stub pytest.py");

    let plan = ExecutionPlan {
        parallel_buckets: vec![Bucket {
            id: 0,
            files: vec!["tests/test_slow.py".to_string()],
            estimated_secs: 5.0,
            import_overhead_secs: 0.0,
            affinity_groups: vec![],
        }],
        work_units: vec![WorkUnit {
            target: "tests/test_slow.py".to_string(),
            grouped_targets: Vec::new(),
            estimated_secs: 5.0,
            affinity_imports: Arc::from([]),
            conftest_dir: String::new(),
        }],
        gui_files: vec!["tests/test_gui.py".to_string()],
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
        fail_fast: true,
        continue_on_collection_errors: false,
        scheduler: SchedulerMode::Dynamic,
        explicit_files: Vec::new(),
        pytest_addopts_env: None,
        threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
        use_pool: false,
    };
    let cancel = AtomicBool::new(false);
    let start = Instant::now();

    let summary = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, None, |_| {})
        .expect("dynamic run with failing gui lane");

    assert_eq!(summary.outcome, RunOutcome::Failed);
    assert!(
        !tmp.path().join("slow_finished.txt").exists(),
        "dynamic worker should be aborted before completing slow test"
    );
    assert!(
        start.elapsed() < Duration::from_secs(4),
        "expected prompt abort, took {:?}",
        start.elapsed()
    );
}
