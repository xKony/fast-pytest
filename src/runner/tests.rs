use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use crate::cache::CollectionSample;
use crate::planner::{Bucket, ExecutionPlan, WorkUnit};
use crate::reports::TestCounts;
use crate::scheduler::SchedulerMode;

use super::orchestrate::{should_abort_on_lane_result, RunAccumulator};
use super::{resolve_dynamic_dispatch, DynamicDispatch, PytestCmd, RunOutcome, ShardResult};

mod dynamic_lanes;
mod static_lanes;

/// Create a cross-platform stub "pytest" script in `dir` that:
/// - counts `--junitxml` flags and prints `JUNIT_COUNT=<n>`
/// - prints `SHARD=<PYTEST_SHARD_ID> FILE=<file>` for each `.py` arg
/// - writes a minimal JUnit XML file when `--junitxml=<path>` is provided
/// - exits 1 if any arg contains `fail`, otherwise 0
pub(super) fn create_stub_pytest(dir: &Path) -> PytestCmd {
    #[cfg(windows)]
    {
        let script = dir.join("fake_pytest.cmd");
        let body = r#"@echo off
setlocal enabledelayedexpansion
set "JUNIT="
set "JUNIT_COUNT=0"
set "EXIT_CODE=0"
set "FIRST_FILE="
:loop
if "%~1"=="" goto done
if "%~1"=="--junitxml" (
    set /a JUNIT_COUNT+=1
    set "JUNIT=%~2"
    shift
    shift
    goto loop
)
if "!FIRST_FILE!"=="" set "FIRST_FILE=%~1"
echo SHARD=%PYTEST_SHARD_ID% ARG=%~1
echo %~1 | findstr /I "fail" >nul && set "EXIT_CODE=1"
shift
goto loop
:done
echo JUNIT_COUNT=!JUNIT_COUNT!
if not "!JUNIT!"=="" (
    echo ^<testsuite^>^<testcase classname="stub" file="!FIRST_FILE!" time="1.25"/^>^</testsuite^>> "!JUNIT!"
)
exit /b !EXIT_CODE!
"#;
        std::fs::write(&script, body).expect("write fake_pytest.cmd");
        PytestCmd::new(
            "cmd",
            vec!["/C".to_string(), script.to_string_lossy().into_owned()],
        )
    }
    #[cfg(not(windows))]
    {
        let script = dir.join("fake_pytest.sh");
        let body = r#"#!/bin/sh
JUNIT=""
JUNIT_COUNT=0
EXIT_CODE=0
FIRST_FILE=""
for arg in "$@"; do
    case "$arg" in
        --junitxml=*)
            JUNIT_COUNT=$((JUNIT_COUNT + 1))
            JUNIT="${arg#--junitxml=}"
            ;;
        --junitxml)
            JUNIT_COUNT=$((JUNIT_COUNT + 1))
            ;;
        *)
            if [ -z "$FIRST_FILE" ]; then
                FIRST_FILE="$arg"
            fi
            echo "SHARD=$PYTEST_SHARD_ID ARG=$arg"
            case "$arg" in
                *fail*) EXIT_CODE=1 ;;
            esac
            ;;
    esac
done
echo "JUNIT_COUNT=$JUNIT_COUNT"
if [ -n "$JUNIT" ]; then
    printf '<testsuite><testcase classname="stub" file="%s" time="1.25"/></testsuite>\n' "$FIRST_FILE" > "$JUNIT"
fi
exit "$EXIT_CODE"
"#;
        std::fs::write(&script, body).expect("write fake_pytest.sh");
        PytestCmd::new("sh", vec![script.to_string_lossy().into_owned()])
    }
}

pub(super) fn find_test_python() -> PathBuf {
    let candidates = if cfg!(windows) {
        ["python", "python3"]
    } else {
        ["python3", "python"]
    };
    for cand in candidates {
        if Command::new(cand)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
        {
            return PathBuf::from(cand);
        }
    }
    panic!("python interpreter required to run dynamic worker tests");
}

pub(super) fn work_unit(target: &str, estimated_secs: f64) -> WorkUnit {
    WorkUnit {
        target: target.to_string(),
        grouped_targets: Vec::new(),
        estimated_secs,
        affinity_imports: Arc::from([]),
        conftest_dir: String::new(),
    }
}

#[test]
fn aggregate_should_allow_empty_shards_when_others_pass() {
    assert_eq!(
        RunOutcome::aggregate(&[
            RunOutcome::Passed,
            RunOutcome::NoTests,
            RunOutcome::NoTests,
            RunOutcome::Passed,
        ]),
        RunOutcome::Passed
    );
    assert_eq!(
        RunOutcome::aggregate(&[RunOutcome::NoTests, RunOutcome::Passed]),
        RunOutcome::Passed
    );
}

#[test]
fn aggregate_should_return_no_tests_when_all_shards_collect_nothing() {
    assert_eq!(
        RunOutcome::aggregate(&[
            RunOutcome::NoTests,
            RunOutcome::NoTests,
            RunOutcome::NoTests,
        ]),
        RunOutcome::NoTests
    );
    assert_eq!(RunOutcome::NoTests.exit_code(), 5);
}

#[test]
fn aggregate_should_fail_if_any_shard_fails() {
    assert_eq!(
        RunOutcome::aggregate(&[RunOutcome::Passed, RunOutcome::Failed, RunOutcome::NoTests]),
        RunOutcome::Failed
    );
    assert_eq!(
        RunOutcome::aggregate(&[RunOutcome::NoTests, RunOutcome::Failed]),
        RunOutcome::Failed
    );
}

#[test]
fn run_accumulator_should_skip_timings_for_aborted_shards_but_keep_counts_and_reports() {
    let mut acc = RunAccumulator::with_capacity(2);
    acc.record(ShardResult {
        label: "worker-0".to_string(),
        outcome: RunOutcome::Passed,
        elapsed: Duration::from_secs(1),
        stdout: String::new(),
        stderr: String::new(),
        counts: TestCounts {
            passed: 3,
            ..TestCounts::default()
        },
        aborted: false,
        collection_error: false,
        incomplete_timings: false,
        file_durations: BTreeMap::from([("tests/test_a.py".to_string(), 0.5)]),
        file_collect_durations: BTreeMap::new(),
        test_durations: BTreeMap::from([("tests/test_a.py::test_1".to_string(), 0.5)]),
        param_durations: BTreeMap::new(),
        invalidated_param_bases: std::collections::BTreeSet::new(),
        worker_startups: vec![0.15],
        startup_overheads: vec![0.1],
        collection_samples: Vec::new(),
        junit_xmls: vec!["<testsuite/>".to_string()],
        coverage_files: vec![PathBuf::from("cov-0")],
    });
    acc.record(ShardResult {
        label: "worker-1 (aborted)".to_string(),
        outcome: RunOutcome::Passed,
        elapsed: Duration::from_secs(1),
        stdout: String::new(),
        stderr: String::new(),
        counts: TestCounts {
            passed: 2,
            ..TestCounts::default()
        },
        aborted: true,
        collection_error: false,
        incomplete_timings: true,
        file_durations: BTreeMap::from([("tests/test_b.py".to_string(), 0.4)]),
        file_collect_durations: BTreeMap::new(),
        test_durations: BTreeMap::from([("tests/test_b.py::test_2".to_string(), 0.4)]),
        param_durations: BTreeMap::new(),
        invalidated_param_bases: std::collections::BTreeSet::new(),
        worker_startups: vec![0.25],
        startup_overheads: vec![0.2],
        collection_samples: vec![CollectionSample {
            imports: vec!["pandas".to_string()],
            secs: 1.0,
        }],
        junit_xmls: vec!["<testsuite/>".to_string()],
        coverage_files: vec![PathBuf::from("cov-1")],
    });

    assert_eq!(acc.counts.passed, 5);
    assert_eq!(acc.junit_xmls.len(), 2);
    assert_eq!(acc.coverage_files.len(), 2);
    assert!(acc.updated_timings.contains_key("tests/test_a.py"));
    assert!(!acc.updated_timings.contains_key("tests/test_b.py"));
    assert_eq!(acc.worker_startups, vec![0.15]);
    assert_eq!(acc.startup_overheads, vec![0.1]);
    assert!(acc.collection_samples.is_empty());
}

fn make_plan(parallel_workers: usize, unit_count: usize) -> ExecutionPlan {
    let work_units = (0..unit_count)
        .map(|i| work_unit(&format!("tests/test_{i}.py"), 1.0))
        .collect();
    let parallel_buckets = (0..parallel_workers)
        .map(|id| Bucket {
            id,
            files: vec![format!("tests/test_{id}.py")],
            estimated_secs: 1.0,
            import_overhead_secs: 0.0,
            affinity_groups: vec!["pure-unit".to_string()],
        })
        .collect();
    ExecutionPlan {
        parallel_buckets,
        work_units,
        gui_files: Vec::new(),
        gui_folded_files: Vec::new(),
        serial_files: Vec::new(),
        serial_affinity_imports: Vec::new(),
        split_files: 0,
        split_test_count: 0,
        has_cold_estimates: false,
        expected_param_sets: std::collections::BTreeMap::new(),
    }
}

#[test]
fn resolve_dynamic_dispatch_should_report_not_requested_for_static_mode() {
    let plan = make_plan(2, 4);
    let cmd = PytestCmd::new("python", vec!["-m".to_string(), "pytest".to_string()]);
    assert!(matches!(
        resolve_dynamic_dispatch(SchedulerMode::Static, &plan, &cmd),
        DynamicDispatch::NotRequested
    ));
}

#[test]
fn resolve_dynamic_dispatch_should_report_fallback_for_single_worker_or_few_units() {
    let cmd = PytestCmd::new("python", vec!["-m".to_string(), "pytest".to_string()]);

    let single_worker = make_plan(1, 4);
    assert!(matches!(
        resolve_dynamic_dispatch(SchedulerMode::Dynamic, &single_worker, &cmd),
        DynamicDispatch::Fallback("only 1 parallel worker")
    ));

    let one_unit_per_worker = make_plan(2, 2);
    assert!(matches!(
        resolve_dynamic_dispatch(SchedulerMode::Dynamic, &one_unit_per_worker, &cmd),
        DynamicDispatch::Fallback("at most 1 work unit per worker")
    ));
}

#[test]
fn resolve_dynamic_dispatch_should_report_fallback_for_non_python_wrapper() {
    let plan = make_plan(2, 4);
    let wrapper = PytestCmd::new("custom-pytest-wrapper", Vec::new());
    assert!(matches!(
        resolve_dynamic_dispatch(SchedulerMode::Dynamic, &plan, &wrapper),
        DynamicDispatch::Fallback("non-Python pytest command")
    ));
}

#[test]
fn resolve_dynamic_dispatch_should_enable_for_python_module_pytest() {
    let plan = make_plan(2, 4);
    let cmd = PytestCmd::new("python", vec!["-m".to_string(), "pytest".to_string()]);
    assert!(matches!(
        resolve_dynamic_dispatch(SchedulerMode::Dynamic, &plan, &cmd),
        DynamicDispatch::Enabled(py_cmd)
            if py_cmd.program == Path::new("python")
                && py_cmd.prefix_args.is_empty()
                && py_cmd.extra_pytest_args.is_empty()
    ));
}

#[test]
fn should_abort_on_lane_result_should_handle_errors_fail_fast_and_collection_errors() {
    let make_shard = |outcome, aborted, collection_error| ShardResult {
        label: "gui".to_string(),
        outcome,
        elapsed: Duration::from_millis(10),
        stdout: String::new(),
        stderr: String::new(),
        counts: TestCounts::default(),
        aborted,
        collection_error,
        incomplete_timings: aborted || collection_error,
        file_durations: BTreeMap::new(),
        file_collect_durations: BTreeMap::new(),
        test_durations: BTreeMap::new(),
        param_durations: BTreeMap::new(),
        invalidated_param_bases: std::collections::BTreeSet::new(),
        worker_startups: Vec::new(),
        startup_overheads: Vec::new(),
        collection_samples: Vec::new(),
        junit_xmls: Vec::new(),
        coverage_files: Vec::new(),
    };

    let err_res: Result<ShardResult, String> = Err("spawn failed".to_string());
    assert!(should_abort_on_lane_result(&err_res, false, false));
    assert!(should_abort_on_lane_result(&err_res, true, true));
    assert!(should_abort_on_lane_result(
        &Ok(make_shard(RunOutcome::Failed, false, false)),
        true,
        false
    ));
    assert!(!should_abort_on_lane_result(
        &Ok(make_shard(RunOutcome::Failed, false, false)),
        false,
        false
    ));
    assert!(!should_abort_on_lane_result(
        &Ok(make_shard(RunOutcome::Failed, true, false)),
        true,
        false
    ));
    assert!(!should_abort_on_lane_result(
        &Ok(make_shard(RunOutcome::Passed, false, false)),
        true,
        false
    ));
    assert!(should_abort_on_lane_result(
        &Ok(make_shard(RunOutcome::Failed, false, true)),
        false,
        false
    ));
    assert!(!should_abort_on_lane_result(
        &Ok(make_shard(RunOutcome::Failed, false, true)),
        false,
        true
    ));
    assert!(!should_abort_on_lane_result(
        &Ok(make_shard(RunOutcome::Failed, true, true)),
        false,
        false
    ));
}
