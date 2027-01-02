use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use crate::cache::{CollectionSample, TimingCache};
use crate::planner::ExecutionPlan;
use crate::progress::ProgressReporter;
use crate::reports::{CoverageConfig, TestCounts};
use crate::scheduler::SchedulerMode;
use crate::worker::{
    pytest_cmd_extra_args, resolve_python_worker_cmd, PythonWorkerCmd, ThreadsPerWorker,
    WorkerScript,
};

mod orchestrate;
mod pytest_args;
mod shard;

#[cfg(test)]
mod tests;

pub use orchestrate::run_plan;
pub use pytest_args::{has_continue_on_collection_errors_flag, has_fail_fast_flag};
pub(crate) use shard::{chunk_for_cmdline, MAX_CMDLINE_LEN};

/// Outcome of checking whether dynamic work-stealing can run for a plan and pytest command.
#[derive(Debug, PartialEq, Eq)]
pub enum DynamicDispatch {
    /// Dynamic work-stealing pool will run using the resolved Python command.
    Enabled(PythonWorkerCmd),
    /// Dynamic mode was selected, but degrades to static sharding for the given reason.
    Fallback(&'static str),
    /// Static sharding was selected directly.
    NotRequested,
}

/// Check plan-level preconditions for dynamic work-stealing before probing `pytest_cmd`.
pub fn dynamic_plan_fallback(plan: &ExecutionPlan) -> Option<&'static str> {
    let parallel_count = plan.parallel_buckets.len();
    if parallel_count <= 1 {
        Some("only 1 parallel worker")
    } else if plan.work_units.len() <= parallel_count {
        Some("at most 1 work unit per worker")
    } else {
        None
    }
}

/// Determine whether dynamic work-stealing will execute for `plan` and `pytest_cmd`,
/// returning a fallback reason when it must degrade to static sharding.
pub fn resolve_dynamic_dispatch(
    scheduler: SchedulerMode,
    plan: &ExecutionPlan,
    pytest_cmd: &PytestCmd,
) -> DynamicDispatch {
    if scheduler != SchedulerMode::Dynamic {
        return DynamicDispatch::NotRequested;
    }
    if let Some(reason) = dynamic_plan_fallback(plan) {
        return DynamicDispatch::Fallback(reason);
    }
    match resolve_python_worker_cmd(pytest_cmd) {
        Some(py_cmd) => DynamicDispatch::Enabled(py_cmd),
        None => DynamicDispatch::Fallback("non-Python pytest command"),
    }
}

/// Non-empty command specification for invoking pytest.
#[derive(Debug, Clone)]
pub struct PytestCmd {
    pub program: PathBuf,
    pub args: Vec<String>,
}

impl PytestCmd {
    pub fn new(program: impl Into<PathBuf>, args: Vec<String>) -> Self {
        Self {
            program: program.into(),
            args,
        }
    }
}

/// Typed outcome of a single pytest shard or an aggregated run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunOutcome {
    /// Tests ran and passed (pytest exit code 0).
    Passed,
    /// No tests were collected (pytest exit code 5, e.g. deselected by `-k` / `-m`).
    NoTests,
    /// At least one test failed or pytest errored.
    Failed,
}

impl RunOutcome {
    pub fn from_pytest_exit(code: i32) -> Self {
        match code {
            0 => Self::Passed,
            5 => Self::NoTests,
            _ => Self::Failed,
        }
    }

    /// Aggregate shard outcomes following pytest's conventions:
    ///
    /// - If any shard failed, the overall run fails.
    /// - If at least one shard passed and the rest passed or collected nothing, the run passes.
    /// - If every shard collected nothing, the overall run returns `NoTests` (exit code 5).
    pub fn aggregate(outcomes: &[Self]) -> Self {
        if outcomes.is_empty() {
            return Self::Passed;
        }
        let mut saw_pass = false;
        let mut saw_no_tests = false;
        for &outcome in outcomes {
            match outcome {
                Self::Passed => saw_pass = true,
                Self::NoTests => saw_no_tests = true,
                Self::Failed => return Self::Failed,
            }
        }
        if saw_pass {
            Self::Passed
        } else if saw_no_tests {
            Self::NoTests
        } else {
            Self::Passed
        }
    }

    pub fn exit_code(self) -> u8 {
        match self {
            Self::Passed => 0,
            Self::NoTests => 5,
            Self::Failed => 1,
        }
    }

    pub fn is_failure(self) -> bool {
        matches!(self, Self::Failed)
    }

    pub fn shard_label(self) -> &'static str {
        match self {
            Self::Passed => "PASS",
            Self::NoTests => "SKIP",
            Self::Failed => "FAIL",
        }
    }

    pub fn verdict(self) -> &'static str {
        match self {
            Self::Passed => "PASSED",
            Self::NoTests => "NO TESTS COLLECTED",
            Self::Failed => "FAILED",
        }
    }
}

/// Returns true when a pytest worker exit code represents a completed run whose
/// recorded per-file/per-test timings are safe to persist:
/// - `0` (`OK`): all tests passed.
/// - `1` (`TESTS_FAILED`): all tests ran to completion, unless `fail_fast` stopped early.
/// - `5` (`NO_TESTS_COLLECTED`): no tests matched; not an error or crash.
///
/// Exit codes `2` (`INTERRUPTED` / collection error), `3` (`INTERNAL_ERROR`), and `4`
/// (`USAGE_ERROR`) indicate incomplete execution whose partial timings must be discarded.
pub(crate) fn exit_code_has_complete_timings(exit_code: i32, fail_fast: bool) -> bool {
    matches!(exit_code, 0 | 5) || (exit_code == 1 && !fail_fast)
}

/// Returns true when a completed chunk/unit/shard result should trigger aborting
/// sibling workers and remaining work (`fail_fast` on any failure, or pytest exit
/// code `2` fatal collection error / interrupt unless `--continue-on-collection-errors`).
pub(crate) fn should_abort_for_outcome(
    outcome: RunOutcome,
    collection_error: bool,
    fail_fast: bool,
    continue_on_collection_errors: bool,
) -> bool {
    (fail_fast && outcome == RunOutcome::Failed)
        || (!continue_on_collection_errors && collection_error)
}

/// Runtime configuration for invoking pytest worker processes.
#[derive(Debug, Clone)]
pub struct RunConfig {
    pub root: PathBuf,
    pub pytest_cmd: PytestCmd,
    pub extra_args: Vec<String>,
    pub record_timings: bool,
    pub junit_output: Option<PathBuf>,
    pub coverage: Option<CoverageConfig>,
    pub fail_fast: bool,
    /// True when `--continue-on-collection-errors` is active (CLI, addopts, or env).
    pub continue_on_collection_errors: bool,
    pub scheduler: SchedulerMode,
    /// Absolute paths of explicit CLI file targets (bypass runtime ignore filtering, #152).
    pub explicit_files: Vec<String>,
    /// Sanitized `PYTEST_ADDOPTS` value for workers when the inherited environment
    /// contained coverage/JUnit flags that were stripped for shard isolation (#153).
    pub pytest_addopts_env: Option<String>,
    /// Policy for capping native thread-pool env vars on concurrent worker processes (#76).
    pub threads_per_worker: ThreadsPerWorker,
    /// Acquire pristine pre-warmed Python workers from the local standby pool when available.
    pub use_pool: bool,
}

/// Returns true if pytest arguments passed by `config` (forwarded args or embedded
/// `pytest_cmd` args) or an additional `PythonWorkerCmd.extra_pytest_args` source
/// already configure `--junitxml`.
pub(crate) fn config_has_user_junitxml_with_extra(
    config: &RunConfig,
    extra_pytest_args: &[String],
) -> bool {
    let cmd_args = pytest_cmd_extra_args(&config.pytest_cmd);
    pytest_args::has_junitxml_arg_in_sources([
        config.extra_args.as_slice(),
        cmd_args.as_slice(),
        extra_pytest_args,
    ])
}

/// Returns true if pytest arguments passed by `config` (forwarded args or embedded
/// `pytest_cmd` args) already configure `--junitxml`.
pub(super) fn config_has_user_junitxml(config: &RunConfig) -> bool {
    config_has_user_junitxml_with_extra(config, &[])
}

/// Output captured from a single shard (parallel bucket or serial lane).
#[derive(Debug)]
pub struct ShardResult {
    pub label: String,
    pub outcome: RunOutcome,
    pub elapsed: Duration,
    pub stdout: String,
    pub stderr: String,
    pub counts: TestCounts,
    pub aborted: bool,
    /// True when any chunk/unit exited with pytest exit code `2` (`INTERRUPTED` / fatal collection error).
    pub collection_error: bool,
    /// True when any chunk/unit exited abnormally (`exit >= 2`, or `exit == 1` under
    /// fail-fast) or was aborted, so its targets' timings must be discarded.
    pub incomplete_timings: bool,
    pub file_durations: BTreeMap<String, f64>,
    pub file_collect_durations: BTreeMap<String, f64>,
    pub test_durations: BTreeMap<String, f64>,
    pub param_durations: BTreeMap<String, f64>,
    /// Parametrized base nodes invalidated at runtime by param-set drift detection (#193).
    pub invalidated_param_bases: BTreeSet<String>,
    /// Dynamic worker spawn + `import pytest` startup times (seconds, up to `READY`).
    pub worker_startups: Vec<f64>,
    /// Static shard non-test overhead times (seconds, `chunk_elapsed - testcase_sum`).
    pub startup_overheads: Vec<f64>,
    /// Observed `(new_imports, collection_secs)` samples from `_TimingPlugin`.
    pub collection_samples: Vec<CollectionSample>,
    pub junit_xmls: Vec<String>,
    pub coverage_files: Vec<PathBuf>,
}

/// Aggregated result across all shards.
#[derive(Debug)]
pub struct RunSummary {
    pub wall_elapsed: Duration,
    pub outcome: RunOutcome,
    pub counts: TestCounts,
    pub updated_timings: TimingCache,
    pub updated_file_collect_timings: TimingCache,
    pub updated_test_timings: TimingCache,
    pub updated_param_timings: TimingCache,
    /// Parametrized base nodes invalidated at runtime by param-set drift detection (#193).
    pub invalidated_param_bases: BTreeSet<String>,
    /// Dynamic worker spawn + `import pytest` startup samples (seconds).
    pub worker_startups: Vec<f64>,
    /// Static shard non-test overhead samples (seconds).
    pub startup_overheads: Vec<f64>,
    /// Observed `(new_imports, collection_secs)` samples from `_TimingPlugin`.
    pub collection_samples: Vec<CollectionSample>,
}

/// Resolved Python interpreter and embedded plugin script for one-shot static shards.
pub(super) struct StaticPlugin<'a> {
    pub python_cmd: &'a PythonWorkerCmd,
    pub worker_script: &'a WorkerScript,
}

/// Shared execution context passed across static shards and dynamic workers.
pub(crate) struct RunContext<'a> {
    pub config: &'a RunConfig,
    pub temp_dir: &'a Path,
    pub max_cmdline_len: usize,
    pub cancel: &'a AtomicBool,
    pub abort: &'a AtomicBool,
    pub(super) static_plugin: Option<StaticPlugin<'a>>,
    pub affinity_by_file: Option<&'a std::collections::HashMap<&'a str, &'a [String]>>,
    pub serial_affinity_imports: Option<&'a [String]>,
    pub param_guards_path: Option<&'a Path>,
    pub progress: Option<&'a ProgressReporter>,
}
