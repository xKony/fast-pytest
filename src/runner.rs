use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use crate::cache::{
    parse_junit_durations, scan_pytest_short_flags, target_file_key, CollectionSample, TimingCache,
};
use crate::planner::{Bucket, ExecutionPlan};
use crate::process::{
    append_output, cancel_flag, install_signal_handler, run_child_cancellable, TempDir,
};
use crate::progress::{LiveCounts, ProgressReporter};
use crate::pytest_config::{
    extract_cli_ini_override, load_pytest_config_with_overrides, PytestOverrides,
};
use crate::reports::{
    finalize_coverage, parse_pytest_summary_counts, write_merged_junit_xml, CoverageConfig,
    TestCounts,
};
use crate::scheduler::{select_serial_bucket, SchedulerMode};
use crate::worker::{
    apply_explicit_files_env, parse_timing_payload_json, pytest_cmd_extra_args,
    record_filtered_durations, resolve_python_worker_cmd, run_dynamic_pool, run_static_bucket_warm,
    write_worker_script, DynamicPoolOptions, PythonWorkerCmd, WarmWorker,
};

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
    pub scheduler: SchedulerMode,
    /// Absolute paths of explicit CLI file targets (bypass runtime ignore filtering, #152).
    pub explicit_files: Vec<String>,
    /// Sanitized `PYTEST_ADDOPTS` value for workers when the inherited environment
    /// contained coverage/JUnit flags that were stripped for shard isolation (#153).
    pub pytest_addopts_env: Option<String>,
}

/// Returns true if pytest arguments passed by `config` (forwarded args or embedded
/// `pytest_cmd` args) or an additional `PythonWorkerCmd.extra_pytest_args` source
/// already configure `--junitxml`.
pub(crate) fn config_has_user_junitxml_with_extra(
    config: &RunConfig,
    extra_pytest_args: &[String],
) -> bool {
    let cmd_args = pytest_cmd_extra_args(&config.pytest_cmd);
    has_junitxml_arg_in_sources([
        config.extra_args.as_slice(),
        cmd_args.as_slice(),
        extra_pytest_args,
    ])
}

/// Returns true if pytest arguments passed by `config` (forwarded args or embedded
/// `pytest_cmd` args) already configure `--junitxml`.
pub(crate) fn config_has_user_junitxml(config: &RunConfig) -> bool {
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
    pub file_durations: BTreeMap<String, f64>,
    pub test_durations: BTreeMap<String, f64>,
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
    pub updated_test_timings: TimingCache,
    /// Dynamic worker spawn + `import pytest` startup samples (seconds).
    pub worker_startups: Vec<f64>,
    /// Static shard non-test overhead samples (seconds).
    pub startup_overheads: Vec<f64>,
    /// Observed `(new_imports, collection_secs)` samples from `_TimingPlugin`.
    pub collection_samples: Vec<CollectionSample>,
}

/// Resolved Python interpreter and embedded plugin script for one-shot static shards.
pub(crate) struct StaticPlugin<'a> {
    pub python_cmd: &'a PythonWorkerCmd,
    pub script_path: &'a Path,
}

/// Shared execution context passed across static shards and dynamic workers.
pub(crate) struct RunContext<'a> {
    pub config: &'a RunConfig,
    pub temp_dir: &'a Path,
    pub max_cmdline_len: usize,
    pub cancel: &'a AtomicBool,
    pub abort: &'a AtomicBool,
    pub static_plugin: Option<StaticPlugin<'a>>,
    pub affinity_by_file: Option<&'a std::collections::HashMap<&'a str, &'a [String]>>,
    pub serial_affinity_imports: Option<&'a [String]>,
    pub progress: Option<&'a ProgressReporter>,
}

/// Accumulates outcomes, test counts, timings, and report artifacts across all shards.
struct RunAccumulator {
    outcomes: Vec<RunOutcome>,
    counts: TestCounts,
    updated_timings: TimingCache,
    updated_test_timings: TimingCache,
    failed_files: HashSet<String>,
    worker_startups: Vec<f64>,
    startup_overheads: Vec<f64>,
    collection_samples: Vec<CollectionSample>,
    junit_xmls: Vec<String>,
    coverage_files: Vec<PathBuf>,
}

impl RunAccumulator {
    fn with_capacity(total_shards: usize) -> Self {
        Self {
            outcomes: Vec::with_capacity(total_shards),
            counts: TestCounts::default(),
            updated_timings: BTreeMap::new(),
            updated_test_timings: BTreeMap::new(),
            failed_files: HashSet::new(),
            worker_startups: Vec::new(),
            startup_overheads: Vec::new(),
            collection_samples: Vec::new(),
            junit_xmls: Vec::new(),
            coverage_files: Vec::new(),
        }
    }

    fn record(&mut self, sr: ShardResult) {
        self.outcomes.push(sr.outcome);
        self.counts.merge(&sr.counts);
        if !sr.aborted {
            for (k, v) in sr.file_durations {
                *self.updated_timings.entry(k).or_insert(0.0) += v;
            }
            for (k, v) in sr.test_durations {
                *self.updated_test_timings.entry(k).or_insert(0.0) += v;
            }
            self.worker_startups.extend(sr.worker_startups);
            self.startup_overheads.extend(sr.startup_overheads);
            self.collection_samples.extend(sr.collection_samples);
        }
        self.junit_xmls.extend(sr.junit_xmls);
        self.coverage_files.extend(sr.coverage_files);
    }

    fn merge(&mut self, mut other: RunAccumulator) {
        self.outcomes.append(&mut other.outcomes);
        self.counts.merge(&other.counts);
        for (k, v) in other.updated_timings {
            *self.updated_timings.entry(k).or_insert(0.0) += v;
        }
        for (k, v) in other.updated_test_timings {
            *self.updated_test_timings.entry(k).or_insert(0.0) += v;
        }
        self.failed_files.extend(other.failed_files);
        self.worker_startups.append(&mut other.worker_startups);
        self.startup_overheads.append(&mut other.startup_overheads);
        self.collection_samples
            .append(&mut other.collection_samples);
        self.junit_xmls.append(&mut other.junit_xmls);
        self.coverage_files.append(&mut other.coverage_files);
    }

    fn mark_failed_targets(&mut self, targets: &[String]) {
        for target in targets {
            self.failed_files
                .insert(target_file_key(target).to_string());
        }
    }

    /// Drop any partial timings for files that had a failed or aborted shard.
    fn drop_failed_timings(&mut self) {
        if !self.failed_files.is_empty() {
            self.updated_timings
                .retain(|k, _| !self.failed_files.contains(k));
            self.updated_test_timings
                .retain(|k, _| !self.failed_files.contains(target_file_key(k)));
        }
    }
}

/// Execute the planned parallel buckets concurrently, streaming each finished shard to
/// `on_shard_finish` as soon as it completes, followed by any serial lane.
pub fn run_plan<F>(
    plan: &ExecutionPlan,
    config: &RunConfig,
    dynamic_dispatch: Option<&DynamicDispatch>,
    progress: Option<&ProgressReporter>,
    on_shard_finish: F,
) -> Result<RunSummary, String>
where
    F: FnMut(&ShardResult),
{
    install_signal_handler();
    let pre_resolved_python = match dynamic_dispatch {
        Some(DynamicDispatch::Enabled(py_cmd)) => Some(Some(py_cmd.clone())),
        Some(DynamicDispatch::Fallback("non-Python pytest command")) => Some(None),
        _ => None,
    };
    run_plan_inner(
        plan,
        config,
        MAX_CMDLINE_LEN,
        cancel_flag(),
        pre_resolved_python,
        progress,
        on_shard_finish,
    )
}

#[cfg(test)]
fn run_plan_with_options<F>(
    plan: &ExecutionPlan,
    config: &RunConfig,
    max_cmdline_len: usize,
    cancel: &AtomicBool,
    pre_resolved_python: Option<Option<PythonWorkerCmd>>,
    on_shard_finish: F,
) -> Result<RunSummary, String>
where
    F: FnMut(&ShardResult),
{
    run_plan_inner(
        plan,
        config,
        max_cmdline_len,
        cancel,
        pre_resolved_python,
        None,
        on_shard_finish,
    )
}

fn run_plan_inner<F>(
    plan: &ExecutionPlan,
    config: &RunConfig,
    max_cmdline_len: usize,
    cancel: &AtomicBool,
    pre_resolved_python: Option<Option<PythonWorkerCmd>>,
    progress: Option<&ProgressReporter>,
    mut on_shard_finish: F,
) -> Result<RunSummary, String>
where
    F: FnMut(&ShardResult),
{
    let run_start = Instant::now();
    let temp_dir = TempDir::create()?;
    let fail_fast_triggered = AtomicBool::new(false);
    let parallel_count = plan.parallel_buckets.len();
    let has_gui_lane = plan.has_gui_lane();
    let gui_lane_files = plan.gui_lane_files();
    let gui_lane_files = gui_lane_files.as_slice();
    let lane_count = parallel_count + usize::from(has_gui_lane);
    let total_shards = lane_count + usize::from(!plan.serial_files.is_empty());
    let mut acc = RunAccumulator::with_capacity(total_shards);

    // When multiple pytest processes run concurrently against a fresh rootdir,
    // pytest's _make_cachedir creates temporary `pytest-cache-files-*` directories
    // that sibling workers can enumerate and fail to lstat() once renamed away (#104).
    // Pre-create the cache directory before launching concurrent workers, and execute
    // `--cache-clear` once here instead of letting workers race removing it.
    let adjusted_config;
    let config = if lane_count > 1 && !has_cacheprovider_disabled(&config.extra_args) {
        let (clear_cache, filtered_args) = strip_cache_clear_flag(&config.extra_args);
        prepare_pytest_cache_dir(&config.root, &filtered_args, clear_cache);
        if clear_cache {
            adjusted_config = RunConfig {
                extra_args: filtered_args,
                ..config.clone()
            };
            &adjusted_config
        } else {
            config
        }
    } else {
        config
    };

    let python_cmd = match pre_resolved_python {
        Some(resolved) => resolved,
        None => resolve_python_worker_cmd(&config.pytest_cmd),
    };
    let need_script = python_cmd.is_some() && (lane_count > 0 || !plan.serial_files.is_empty());
    let script_path = if need_script {
        Some(write_worker_script(temp_dir.path())?)
    } else {
        None
    };
    let static_plugin = python_cmd
        .as_ref()
        .zip(script_path.as_deref())
        .map(|(cmd, path)| StaticPlugin {
            python_cmd: cmd,
            script_path: path,
        });
    let mut affinity_by_file: std::collections::HashMap<&str, &[String]> =
        std::collections::HashMap::new();
    for unit in &plan.work_units {
        affinity_by_file
            .entry(target_file_key(&unit.target))
            .or_insert(&*unit.affinity_imports);
    }
    let ctx = RunContext {
        config,
        temp_dir: temp_dir.path(),
        max_cmdline_len,
        cancel,
        abort: &fail_fast_triggered,
        static_plugin,
        affinity_by_file: (!affinity_by_file.is_empty()).then_some(&affinity_by_file),
        serial_affinity_imports: (!plan.serial_files.is_empty())
            .then_some(plan.serial_affinity_imports.as_slice()),
        progress,
    };

    let mut serial_worker: Option<WarmWorker> = None;
    if lane_count > 0 {
        let use_dynamic = parallel_count > 0
            && config.scheduler == SchedulerMode::Dynamic
            && dynamic_plan_fallback(plan).is_none();
        if let (true, Some(py_cmd), Some(script)) =
            (use_dynamic, python_cmd.as_ref(), script_path.as_deref())
        {
            let serial_imports: HashSet<&str> = plan
                .serial_affinity_imports
                .iter()
                .map(String::as_str)
                .collect();
            let serial_imports_opt = (!plan.serial_files.is_empty()).then_some(&serial_imports);
            let mut gui_res: Option<Result<ShardResult, String>> = None;
            let mut dynamic_acc: Option<RunAccumulator> = None;
            let pool_res = thread::scope(|s| {
                let ctx_ref = &ctx;
                let gui_handle = has_gui_lane.then(|| {
                    s.spawn(move || {
                        let gui_junit = ctx_ref.temp_dir.join("junit-gui.xml");
                        let res = run_shard_process(
                            "gui".to_string(),
                            "gui",
                            lane_count,
                            gui_lane_files,
                            &gui_junit,
                            ctx_ref,
                        );
                        if should_abort_on_lane_result(&res, ctx_ref.config.fail_fast) {
                            ctx_ref.abort.store(true, Ordering::SeqCst);
                        }
                        res
                    })
                });

                // Record each worker result directly into the accumulator via the streaming
                // callback so captured stdout/stderr is dropped as workers finish instead of
                // being retained until pool completion (#163).
                let mut pool_acc = RunAccumulator::with_capacity(total_shards);
                let pool_res = {
                    let mut on_worker_finish = |sr: ShardResult| {
                        on_shard_finish(&sr);
                        pool_acc.record(sr);
                    };
                    run_dynamic_pool(
                        &plan.work_units,
                        parallel_count,
                        py_cmd,
                        script,
                        DynamicPoolOptions {
                            serial_imports: serial_imports_opt,
                            enable_cold_calibration: plan.has_cold_estimates,
                        },
                        ctx_ref,
                        &mut on_worker_finish,
                    )
                };
                dynamic_acc = Some(pool_acc);
                if pool_res.is_err() {
                    ctx_ref.abort.store(true, Ordering::SeqCst);
                }

                if let Some(handle) = gui_handle {
                    gui_res =
                        Some(handle.join().unwrap_or_else(|_| {
                            Err("gui lane worker thread panicked".to_string())
                        }));
                }
                pool_res
            });

            let pool = pool_res?;
            serial_worker = pool.serial_worker;
            acc.failed_files.extend(pool.failed_files);
            if let Some(pool_acc) = dynamic_acc {
                acc.merge(pool_acc);
            }
            if let Some(res) = gui_res {
                let mut first_err: Option<String> = None;
                record_lane_result(
                    res,
                    gui_lane_files,
                    &mut acc,
                    &ctx,
                    &mut first_err,
                    &mut on_shard_finish,
                );
                if let Some(err) = first_err {
                    if let Some(worker) = serial_worker.take() {
                        worker.shutdown();
                    }
                    return Err(err);
                }
            }
        } else {
            enum LaneId {
                Bucket(usize),
                Gui,
            }

            let serial_bucket_idx = if !plan.serial_files.is_empty() && ctx.static_plugin.is_some()
            {
                select_serial_bucket(
                    &plan.parallel_buckets,
                    ctx.affinity_by_file,
                    &plan.serial_affinity_imports,
                )
            } else {
                None
            };

            let mut first_err: Option<String> = None;
            thread::scope(|s| {
                let (tx, rx) =
                    mpsc::channel::<(LaneId, Result<(ShardResult, Option<WarmWorker>), String>)>();
                let ctx_ref = &ctx;

                for (bucket_idx, bucket) in plan.parallel_buckets.iter().enumerate() {
                    let tx_clone = tx.clone();
                    let keep_warm = serial_bucket_idx == Some(bucket_idx);
                    s.spawn(move || {
                        let res = if let (true, Some(plugin)) = (keep_warm, &ctx_ref.static_plugin)
                        {
                            let junit_path = ctx_ref
                                .temp_dir
                                .join(format!("junit-shard-{}.xml", bucket.id));
                            run_static_bucket_warm(
                                bucket.id,
                                lane_count,
                                &bucket.files,
                                &junit_path,
                                plugin.python_cmd,
                                plugin.script_path,
                                ctx_ref,
                            )
                        } else {
                            run_bucket(bucket, lane_count, ctx_ref).map(|sr| (sr, None))
                        };
                        let _ = tx_clone.send((LaneId::Bucket(bucket_idx), res));
                    });
                }
                if has_gui_lane {
                    let tx_clone = tx.clone();
                    s.spawn(move || {
                        let gui_junit = ctx_ref.temp_dir.join("junit-gui.xml");
                        let res = run_shard_process(
                            "gui".to_string(),
                            "gui",
                            lane_count,
                            gui_lane_files,
                            &gui_junit,
                            ctx_ref,
                        )
                        .map(|sr| (sr, None));
                        let _ = tx_clone.send((LaneId::Gui, res));
                    });
                }
                drop(tx);

                for (lane_id, res) in rx {
                    let targets = match lane_id {
                        LaneId::Bucket(bucket_idx) => {
                            plan.parallel_buckets[bucket_idx].files.as_slice()
                        }
                        LaneId::Gui => gui_lane_files,
                    };
                    let shard_res = match res {
                        Ok((sr, maybe_worker)) => {
                            if let Some(worker) = maybe_worker {
                                if first_err.is_some() || ctx.abort.load(Ordering::SeqCst) {
                                    worker.shutdown();
                                } else if let Some(prev) = serial_worker.replace(worker) {
                                    prev.shutdown();
                                }
                            }
                            Ok(sr)
                        }
                        Err(err) => Err(err),
                    };
                    record_lane_result(
                        shard_res,
                        targets,
                        &mut acc,
                        &ctx,
                        &mut first_err,
                        &mut on_shard_finish,
                    );
                }
            });

            if let Some(err) = first_err {
                if let Some(worker) = serial_worker.take() {
                    worker.shutdown();
                }
                return Err(err);
            }
        }
    }

    if cancel.load(Ordering::SeqCst) {
        if let Some(worker) = serial_worker.take() {
            worker.shutdown();
        }
        return Err("interrupted by signal".to_string());
    }

    if !plan.serial_files.is_empty() && !fail_fast_triggered.load(Ordering::SeqCst) {
        if let Some(p) = ctx.progress {
            p.enter_serial(plan.serial_files.len());
        }
        let serial_junit = temp_dir.path().join("junit-serial.xml");
        let res = if let Some(worker) = serial_worker.take() {
            worker.run_serial(
                &plan.serial_files,
                &plan.serial_affinity_imports,
                &serial_junit,
                &ctx,
            )?
        } else {
            run_shard_process(
                "serial".to_string(),
                "serial",
                1,
                &plan.serial_files,
                &serial_junit,
                &ctx,
            )?
        };
        if !res.aborted || has_recorded_shard_data(&res) {
            on_shard_finish(&res);
        }
        acc.record(res);
    } else if let Some(worker) = serial_worker.take() {
        worker.shutdown();
    }

    acc.drop_failed_timings();

    if let Some(ref junit_out) = config.junit_output {
        if let Some(p) = ctx.progress {
            p.enter_finalizing("junit");
        }
        write_merged_junit_xml(&acc.junit_xmls, junit_out)?;
    }

    let mut outcome = RunOutcome::aggregate(&acc.outcomes);
    if let Some(ref cov_cfg) = config.coverage {
        if cov_cfg.no_cov_on_fail && outcome == RunOutcome::Failed {
            // pytest-cov skips report generation and fail-under on test failure.
        } else {
            if let Some(p) = ctx.progress {
                p.enter_finalizing("coverage");
            }
            let cov_ok = finalize_coverage(
                cov_cfg,
                &acc.coverage_files,
                &config.root,
                &config.pytest_cmd,
                python_cmd.as_ref(),
                temp_dir.path(),
                cancel,
            )?;
            if !cov_ok && outcome != RunOutcome::Failed {
                outcome = RunOutcome::Failed;
            }
        }
    }

    Ok(RunSummary {
        wall_elapsed: run_start.elapsed(),
        outcome,
        counts: acc.counts,
        updated_timings: acc.updated_timings,
        updated_test_timings: acc.updated_test_timings,
        worker_startups: acc.worker_startups,
        startup_overheads: acc.startup_overheads,
        collection_samples: acc.collection_samples,
    })
}

fn has_recorded_shard_data(sr: &ShardResult) -> bool {
    sr.counts != TestCounts::default() || !sr.junit_xmls.is_empty() || !sr.coverage_files.is_empty()
}

fn should_abort_on_lane_result(res: &Result<ShardResult, String>, fail_fast: bool) -> bool {
    match res {
        Err(_) => true,
        Ok(sr) => fail_fast && !sr.aborted && sr.outcome == RunOutcome::Failed,
    }
}

fn record_lane_result(
    res: Result<ShardResult, String>,
    targets: &[String],
    acc: &mut RunAccumulator,
    ctx: &RunContext<'_>,
    first_err: &mut Option<String>,
    on_shard_finish: &mut impl FnMut(&ShardResult),
) {
    match res {
        Ok(sr) => {
            if sr.aborted || sr.outcome != RunOutcome::Passed {
                acc.mark_failed_targets(targets);
            }
            if !sr.aborted && ctx.config.fail_fast && sr.outcome == RunOutcome::Failed {
                ctx.abort.store(true, Ordering::SeqCst);
            }
            if !sr.aborted || has_recorded_shard_data(&sr) {
                on_shard_finish(&sr);
            }
            acc.record(sr);
        }
        Err(err) => {
            acc.mark_failed_targets(targets);
            if first_err.is_none() {
                *first_err = Some(err);
                ctx.abort.store(true, Ordering::SeqCst);
            }
        }
    }
}

fn run_bucket(
    bucket: &Bucket,
    total_shards: usize,
    ctx: &RunContext<'_>,
) -> Result<ShardResult, String> {
    let label = format!("shard-{}", bucket.id);
    let shard_id_str = bucket.id.to_string();
    let junit_path = ctx.temp_dir.join(format!("junit-shard-{}.xml", bucket.id));
    run_shard_process(
        label,
        &shard_id_str,
        total_shards,
        &bucket.files,
        &junit_path,
        ctx,
    )
}

/// Returns true if user-supplied pytest arguments already configure `--junitxml`.
pub fn has_junitxml_arg(extra_args: &[String]) -> bool {
    extra_args.iter().any(|arg| {
        matches!(arg.as_str(), "--junitxml" | "--junit-xml")
            || arg.starts_with("--junitxml=")
            || arg.starts_with("--junit-xml=")
    })
}

/// Returns true if any of the given pytest argument sources configures `--junitxml`.
pub fn has_junitxml_arg_in_sources<'a>(sources: impl IntoIterator<Item = &'a [String]>) -> bool {
    sources.into_iter().any(has_junitxml_arg)
}

/// Returns true if pytest `extra_args` request fail-fast behavior (`-x`, bundled short
/// flags such as `-qx`, `--exitfirst`, `--maxfail=1` / `--maxfail 1`, or stepwise
/// modes `--sw` / `--stepwise` / `--sw-reset` / `--stepwise-reset`).
pub fn has_fail_fast_flag(extra_args: &[String]) -> bool {
    let mut iter = extra_args.iter();
    while let Some(arg) = iter.next() {
        let s = arg.as_str();
        match s {
            "--" => break,
            "-x" | "--exitfirst" | "--maxfail=1" | "--sw" | "--stepwise" | "--sw-reset"
            | "--stepwise-reset" => return true,
            "--maxfail" => {
                if iter.next().map(String::as_str) == Some("1") {
                    return true;
                }
            }
            _ => {
                let scan = scan_pytest_short_flags(s);
                if scan.has_fail_fast {
                    return true;
                }
                if scan.consumes_next {
                    iter.next();
                }
            }
        }
    }
    false
}

/// Supporting files written inside `.pytest_cache` matching `_pytest.cacheprovider.CACHEDIR_FILES`.
const PYTEST_CACHEDIR_FILES: &[(&str, &[u8])] = &[
    (".gitignore", b"# Created by pytest automatically.\n*\n"),
    (
        "CACHEDIR.TAG",
        b"Signature: 8a477f597d28d172789f06886806bc55\n# This file is a cache directory tag created by pytest.\n# For information about cache directory tags, see:\n#\thttps://bford.io/cachedir/spec.html\n",
    ),
    (
        "README.md",
        b"# pytest cache directory #\n\nThis directory contains data from the pytest's cache plugin,\nwhich provides the `--lf` and `--ff` options, as well as the `cache` fixture.\n\n**Do not** commit this to version control.\n\nSee [the docs](https://docs.pytest.org/en/stable/how-to/cache.html) for more information.\n",
    ),
];

/// Returns true if pytest `extra_args` disable the built-in `cacheprovider` plugin.
fn has_cacheprovider_disabled(extra_args: &[String]) -> bool {
    let mut iter = extra_args.iter();
    while let Some(arg) = iter.next() {
        let s = arg.as_str();
        if s == "--" {
            break;
        }
        if s == "-p" {
            if iter.next().map(String::as_str) == Some("no:cacheprovider") {
                return true;
            }
            continue;
        }
        if s == "-pno:cacheprovider" {
            return true;
        }
        if scan_pytest_short_flags(s).consumes_next {
            iter.next();
        }
    }
    false
}

/// Extract the last CLI `-o cache_dir=...` / `--override-ini=cache_dir=...` override.
fn extract_cli_cache_dir(extra_args: &[String]) -> Option<String> {
    extract_cli_ini_override(extra_args, "cache_dir")
        .map(|val| val.trim().to_string())
        .filter(|val| !val.is_empty())
}

/// Remove `--cache-clear` (before `--`) so the coordinator can clear the cache once
/// before concurrent workers start.
fn strip_cache_clear_flag(extra_args: &[String]) -> (bool, Vec<String>) {
    let mut found = false;
    let mut filtered = Vec::with_capacity(extra_args.len());
    let mut iter = extra_args.iter();
    let mut after_double_dash = false;
    while let Some(arg) = iter.next() {
        if after_double_dash {
            filtered.push(arg.clone());
            continue;
        }
        let s = arg.as_str();
        if s == "--" {
            after_double_dash = true;
            filtered.push(arg.clone());
            continue;
        }
        if s == "--cache-clear" {
            found = true;
            continue;
        }
        let consumes_next = scan_pytest_short_flags(s).consumes_next;
        filtered.push(arg.clone());
        if consumes_next {
            if let Some(val) = iter.next() {
                filtered.push(val.clone());
            }
        }
    }
    (found, filtered)
}

/// Extract the last `--rootdir <path>` / `--rootdir=<path>` override before `--`.
fn extract_pytest_rootdir(extra_args: &[String]) -> Option<String> {
    let mut result = None;
    let mut iter = extra_args.iter();
    while let Some(arg) = iter.next() {
        let s = arg.as_str();
        if s == "--" {
            break;
        }
        if s == "--rootdir" {
            if let Some(value) = iter.next() {
                if !value.trim().is_empty() {
                    result = Some(value.clone());
                }
            }
            continue;
        }
        if let Some(value) = s.strip_prefix("--rootdir=") {
            if !value.trim().is_empty() {
                result = Some(value.to_string());
            }
            continue;
        }
        if s == "-o" || s == "--override-ini" {
            iter.next();
            continue;
        }
        if scan_pytest_short_flags(s).consumes_next {
            iter.next();
        }
    }
    result
}

/// Resolve pytest's effective rootdir path from an invocation root and `--rootdir` value.
fn resolve_pytest_rootdir(root: &Path, raw_rootdir: &str) -> PathBuf {
    let path = Path::new(raw_rootdir);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        root.join(path)
    }
}

/// Resolve the effective pytest cache directory matching `_pytest.cacheprovider.Cache`.
fn resolve_pytest_cache_dir(
    root: &Path,
    extra_args: &[String],
    configured_cache_dir: Option<&str>,
    tox_env_dir: Option<&Path>,
) -> PathBuf {
    let cli_override = extract_cli_cache_dir(extra_args);
    let raw = cli_override.as_deref().or(configured_cache_dir);
    if let Some(raw_path) = raw {
        let p = Path::new(raw_path);
        return if p.is_absolute() {
            p.to_path_buf()
        } else {
            root.join(p)
        };
    }
    if let Some(tox_dir) = tox_env_dir {
        tox_dir.join(".pytest_cache")
    } else {
        root.join(".pytest_cache")
    }
}

/// Best-effort pre-creation (and optional clearing) of pytest's cache directory before
/// spawning concurrent workers. Never creates a sibling temp dir in `root`.
fn prepare_pytest_cache_dir(root: &Path, extra_args: &[String], clear_cache: bool) {
    let configured = if extract_cli_cache_dir(extra_args).is_none() {
        let mut overrides = PytestOverrides::from_cli_args(extra_args);
        overrides.cache_dir = None;
        load_pytest_config_with_overrides(root, None, &overrides).cache_dir
    } else {
        None
    };
    let tox_env_dir = std::env::var_os("TOX_ENV_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let pytest_rootdir = extract_pytest_rootdir(extra_args)
        .map(|raw| resolve_pytest_rootdir(root, &raw))
        .unwrap_or_else(|| root.to_path_buf());
    let cache_dir = resolve_pytest_cache_dir(
        &pytest_rootdir,
        extra_args,
        configured.as_deref(),
        tox_env_dir.as_deref(),
    );

    if !cache_dir.is_dir() {
        if fs::create_dir_all(&cache_dir).is_ok() {
            for (name, content) in PYTEST_CACHEDIR_FILES {
                let file_path = cache_dir.join(name);
                if !file_path.exists() {
                    let _ = fs::write(file_path, content);
                }
            }
        }
    } else if clear_cache {
        for sub in ["d", "v"] {
            let sub_dir = cache_dir.join(sub);
            if sub_dir.is_dir() {
                let _ = fs::remove_dir_all(sub_dir);
            }
        }
    }
}

/// Conservative command-line length budget so invocations stay safely below Windows'
/// 8,191-char `.bat`/`.cmd` wrapper limit and 32,767-char `CreateProcessW` limit.
#[cfg(windows)]
pub(crate) const MAX_CMDLINE_LEN: usize = 7_000;
#[cfg(not(windows))]
pub(crate) const MAX_CMDLINE_LEN: usize = 100_000;

/// Split `items` into contiguous chunks so each process invocation stays within `max_cmdline_len`.
pub(crate) fn chunk_for_cmdline<T>(
    items: &[T],
    base_len: usize,
    max_cmdline_len: usize,
    item_len: impl Fn(&T) -> usize,
) -> Vec<&[T]> {
    if items.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut start = 0;
    let mut current_len = base_len;

    for (idx, item) in items.iter().enumerate() {
        // Account for space separator and potential quoting around the argument.
        let arg_cost = item_len(item) + 3;
        if idx > start && current_len + arg_cost > max_cmdline_len {
            chunks.push(&items[start..idx]);
            start = idx;
            current_len = base_len + arg_cost;
        } else {
            current_len += arg_cost;
        }
    }
    chunks.push(&items[start..]);
    chunks
}

/// Split `files` into contiguous chunks so each process invocation stays within `max_cmdline_len`.
#[cfg(test)]
fn chunk_files_for_cmdline(
    files: &[String],
    base_len: usize,
    max_cmdline_len: usize,
) -> Vec<&[String]> {
    chunk_for_cmdline(files, base_len, max_cmdline_len, String::len)
}

fn run_shard_process(
    label: String,
    shard_id: &str,
    shard_count: usize,
    files: &[String],
    junit_path: &Path,
    ctx: &RunContext<'_>,
) -> Result<ShardResult, String> {
    let config = ctx.config;
    let static_plugin = ctx.static_plugin.as_ref();
    let has_user_junit = match static_plugin {
        Some(plugin) => {
            config_has_user_junitxml_with_extra(config, &plugin.python_cmd.extra_pytest_args)
        }
        None => config_has_user_junitxml(config),
    };
    let inject_junit = if static_plugin.is_some() {
        config.junit_output.is_some() && !has_user_junit
    } else {
        (config.record_timings || config.junit_output.is_some()) && !has_user_junit
    };
    let summary_base_path = ctx.temp_dir.join(format!("summary-{shard_id}.json"));

    let base_len = if let Some(plugin) = static_plugin {
        plugin.python_cmd.program.as_os_str().len()
            + plugin
                .python_cmd
                .prefix_args
                .iter()
                .map(|a| a.len() + 3)
                .sum::<usize>()
            + plugin.script_path.as_os_str().len()
            + 3
            + 12 // "--oneshot"
            + summary_base_path.as_os_str().len()
            + 16 // room for "-chunk-N"
            + if config.record_timings { 0 } else { 15 } // "--no-timings"
            + 5 // "--"
            + plugin
                .python_cmd
                .extra_pytest_args
                .iter()
                .map(|a| a.len() + 3)
                .sum::<usize>()
    } else {
        config.pytest_cmd.program.as_os_str().len()
            + config
                .pytest_cmd
                .args
                .iter()
                .map(|a| a.len() + 3)
                .sum::<usize>()
    } + config.extra_args.iter().map(|a| a.len() + 3).sum::<usize>()
        + if inject_junit {
            junit_path.as_os_str().len() + 24
        } else {
            0
        };

    let chunks = chunk_for_cmdline(files, base_len, ctx.max_cmdline_len, String::len);
    let multi_chunk = chunks.len() > 1;

    let start = Instant::now();
    let mut outcomes = Vec::with_capacity(chunks.len());
    let mut combined_stdout = String::new();
    let mut combined_stderr = String::new();
    let mut total_counts = TestCounts::default();
    let mut file_durations = BTreeMap::new();
    let mut test_durations = BTreeMap::new();
    let mut startup_overheads = Vec::new();
    let mut collection_samples = Vec::new();
    let mut junit_xmls = Vec::new();
    let mut coverage_files = Vec::new();
    let mut aborted = false;

    for (chunk_idx, chunk_files) in chunks.into_iter().enumerate() {
        if ctx.cancel.load(Ordering::SeqCst) {
            return Err("interrupted by signal".to_string());
        }
        if ctx.abort.load(Ordering::SeqCst) {
            aborted = true;
            break;
        }

        let chunk_junit_path = if multi_chunk {
            let stem = junit_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("junit");
            junit_path.with_file_name(format!("{stem}-chunk-{chunk_idx}.xml"))
        } else {
            junit_path.to_path_buf()
        };
        let chunk_summary_path = static_plugin.map(|_| {
            if multi_chunk {
                ctx.temp_dir
                    .join(format!("summary-{shard_id}-chunk-{chunk_idx}.json"))
            } else {
                summary_base_path.clone()
            }
        });

        let (mut cmd, spawn_program) =
            if let (Some(plugin), Some(ref summary_path)) = (static_plugin, &chunk_summary_path) {
                let mut cmd = Command::new(&plugin.python_cmd.program);
                cmd.args(&plugin.python_cmd.prefix_args);
                cmd.arg(plugin.script_path);
                cmd.arg("--oneshot");
                cmd.arg(summary_path);
                if !config.record_timings {
                    cmd.arg("--no-timings");
                }
                cmd.arg("--");
                cmd.args(&plugin.python_cmd.extra_pytest_args);
                apply_explicit_files_env(&mut cmd, &config.explicit_files);
                (cmd, plugin.python_cmd.program.as_path())
            } else {
                let mut cmd = Command::new(&config.pytest_cmd.program);
                cmd.args(&config.pytest_cmd.args);
                (cmd, config.pytest_cmd.program.as_path())
            };

        cmd.current_dir(&config.root);
        cmd.env("PYTEST_SHARD_ID", shard_id);
        cmd.env("PYTEST_SHARD_COUNT", shard_count.to_string());
        cmd.env("PYTHONUTF8", "1");
        if let Some(addopts) = &config.pytest_addopts_env {
            cmd.env("PYTEST_ADDOPTS", addopts);
        }

        if config.coverage.is_some() {
            let cov_file = ctx
                .temp_dir
                .join(format!("coverage-{shard_id}-{chunk_idx}"));
            cmd.env("COVERAGE_FILE", &cov_file);
            coverage_files.push(cov_file);
        }

        if inject_junit {
            cmd.arg(format!("--junitxml={}", chunk_junit_path.display()));
        }

        cmd.args(&config.extra_args);
        cmd.args(chunk_files);

        if let Some(p) = ctx.progress {
            let task_label = match chunk_files {
                [] => label.clone(),
                [only] => only.clone(),
                [first, rest @ ..] => format!("{first} (+{} more)", rest.len()),
            };
            p.worker_start_task(&label, &task_label);
        }

        let chunk_start = Instant::now();
        let Some((status, stdout_bytes, stderr_bytes)) =
            run_child_cancellable(&mut cmd, &label, spawn_program, ctx.cancel, ctx.abort)?
        else {
            aborted = true;
            break;
        };
        let chunk_elapsed = chunk_start.elapsed().as_secs_f64();

        let chunk_outcome = RunOutcome::from_pytest_exit(status.code().unwrap_or(1));
        outcomes.push(chunk_outcome);

        let chunk_stdout = String::from_utf8_lossy(&stdout_bytes);
        append_output(&mut combined_stdout, &chunk_stdout);
        append_output(
            &mut combined_stderr,
            &String::from_utf8_lossy(&stderr_bytes),
        );

        let timing_payload = chunk_summary_path.as_deref().and_then(|summary_path| {
            let text = fs::read_to_string(summary_path).ok()?;
            let _ = fs::remove_file(summary_path);
            parse_timing_payload_json(&text)
        });

        let mut used_plugin_timings = false;
        if let Some(payload) = timing_payload {
            let has_plugin_counts = payload.counts.is_some();
            if let Some(counts) = payload.counts {
                total_counts.merge(&counts);
            } else {
                total_counts.merge(&parse_pytest_summary_counts(&chunk_stdout));
            }
            used_plugin_timings = true;
            if config.record_timings && chunk_outcome == RunOutcome::Passed {
                let mut chunk_files_dur = BTreeMap::new();
                let mut chunk_tests_dur = BTreeMap::new();
                record_filtered_durations(
                    chunk_files,
                    payload.file_durations,
                    payload.test_durations,
                    &mut chunk_files_dur,
                    &mut chunk_tests_dur,
                );
                if !chunk_files_dur.is_empty() {
                    let testcase_sum: f64 = chunk_files_dur.values().sum();
                    startup_overheads.push((chunk_elapsed - testcase_sum).max(0.0));
                    for (k, v) in chunk_files_dur {
                        *file_durations.entry(k).or_insert(0.0) += v;
                    }
                    for (k, v) in chunk_tests_dur {
                        *test_durations.entry(k).or_insert(0.0) += v;
                    }
                }
                if has_plugin_counts {
                    let chunk_imports: Option<Vec<String>> = if shard_id == "serial" {
                        // Only emit when all serial files ran in one invocation so the
                        // aggregated union matches the measured collection step.
                        ctx.serial_affinity_imports
                            .filter(|_| !multi_chunk)
                            .map(<[String]>::to_vec)
                    } else {
                        ctx.affinity_by_file.and_then(|affinity_map| {
                            (!chunk_files.is_empty()
                                && chunk_files
                                    .iter()
                                    .all(|t| affinity_map.contains_key(target_file_key(t))))
                            .then(|| {
                                let mut imports: Vec<String> = Vec::new();
                                for t in chunk_files {
                                    if let Some(&imps) = affinity_map.get(target_file_key(t)) {
                                        imports.extend(imps.iter().cloned());
                                    }
                                }
                                imports.sort_unstable();
                                imports.dedup();
                                imports
                            })
                        })
                    };
                    if let Some(imports) = chunk_imports {
                        collection_samples.push(CollectionSample {
                            imports,
                            secs: payload.collection_secs,
                        });
                    }
                }
            }
        } else {
            total_counts.merge(&parse_pytest_summary_counts(&chunk_stdout));
        }

        if inject_junit {
            if let Ok(xml) = fs::read_to_string(&chunk_junit_path) {
                if !used_plugin_timings
                    && config.record_timings
                    && chunk_outcome == RunOutcome::Passed
                {
                    let parsed = parse_junit_durations(&xml, chunk_files);
                    if !parsed.file_durations.is_empty() {
                        let testcase_sum: f64 = parsed.file_durations.values().sum();
                        startup_overheads.push((chunk_elapsed - testcase_sum).max(0.0));
                        for (k, v) in parsed.file_durations {
                            *file_durations.entry(k).or_insert(0.0) += v;
                        }
                        for (k, v) in parsed.test_durations {
                            *test_durations.entry(k).or_insert(0.0) += v;
                        }
                    }
                }
                if config.junit_output.is_some() {
                    junit_xmls.push(xml);
                }
            }
        }

        if config.fail_fast && chunk_outcome == RunOutcome::Failed {
            ctx.abort.store(true, Ordering::SeqCst);
            break;
        }
    }

    let elapsed = start.elapsed();
    let outcome = RunOutcome::aggregate(&outcomes);
    if let Some(p) = ctx.progress {
        let units_done = usize::from(shard_id != "serial" && !aborted);
        p.worker_finish_task(
            &label,
            units_done,
            LiveCounts::from_test_counts(&total_counts),
        );
    }
    if outcome != RunOutcome::Passed || aborted {
        file_durations.clear();
        test_durations.clear();
        startup_overheads.clear();
        collection_samples.clear();
    }

    Ok(ShardResult {
        label,
        outcome,
        elapsed,
        stdout: combined_stdout,
        stderr: combined_stderr,
        counts: total_counts,
        aborted,
        file_durations,
        test_durations,
        worker_startups: Vec::new(),
        startup_overheads,
        collection_samples,
        junit_xmls,
        coverage_files,
    })
}

#[cfg(test)]
mod tests {
    use std::process::Stdio;

    use super::*;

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
    fn has_junitxml_arg_in_sources_should_consider_multiple_sources() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let forwarded = to_vec(&["-q"]);
        let embedded = to_vec(&["--junitxml=user.xml"]);
        assert!(has_junitxml_arg_in_sources([
            forwarded.as_slice(),
            embedded.as_slice()
        ]));
        assert!(!has_junitxml_arg_in_sources([forwarded.as_slice()]));
    }

    #[test]
    fn config_has_user_junitxml_should_consider_python_worker_extra_args() {
        let tmp = TempDir::create().expect("create test temp dir");
        let config = RunConfig {
            root: tmp.path().to_path_buf(),
            pytest_cmd: PytestCmd::new("python", vec!["-m".to_string(), "pytest".to_string()]),
            extra_args: vec![],
            record_timings: false,
            junit_output: None,
            coverage: None,
            fail_fast: false,
            scheduler: SchedulerMode::Static,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
        };
        assert!(!config_has_user_junitxml(&config));
        assert!(config_has_user_junitxml_with_extra(
            &config,
            &["--junitxml=reports/user.xml".to_string()]
        ));
    }

    #[test]
    fn config_has_user_junitxml_should_consider_embedded_pytest_cmd_args() {
        let tmp = TempDir::create().expect("create test temp dir");
        let config = RunConfig {
            root: tmp.path().to_path_buf(),
            pytest_cmd: PytestCmd::new(
                "python",
                vec![
                    "-m".to_string(),
                    "pytest".to_string(),
                    "--junitxml=reports/user.xml".to_string(),
                ],
            ),
            extra_args: vec![],
            record_timings: false,
            junit_output: None,
            coverage: None,
            fail_fast: false,
            scheduler: SchedulerMode::Static,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
        };
        assert!(config_has_user_junitxml(&config));
    }

    #[test]
    fn has_junitxml_arg_should_detect_user_junit_flags() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        assert!(has_junitxml_arg(&to_vec(&["--junitxml=report.xml"])));
        assert!(has_junitxml_arg(&to_vec(&["--junitxml", "report.xml"])));
        assert!(has_junitxml_arg(&to_vec(&["--junit-xml=report.xml"])));
        assert!(!has_junitxml_arg(&to_vec(&["-q", "--tb=short"])));
    }

    #[test]
    fn chunk_files_for_cmdline_should_split_long_lists_within_budget() {
        let files: Vec<String> = (0..10)
            .map(|i| format!("tests/subdir/test_module_{i:02}.py"))
            .collect();
        // Each file is ~31 chars + 3 = 34 chars; base_len 20 + 2 files = 88 <= 100, 3 files = 122 > 100.
        let chunks = chunk_files_for_cmdline(&files, 20, 100);
        assert_eq!(chunks.len(), 5);
        assert!(chunks.iter().all(|c| c.len() == 2));
        assert_eq!(chunks.into_iter().flat_map(|c| c.iter()).count(), 10);
    }

    /// Create a cross-platform stub "pytest" script in `dir` that:
    /// - counts `--junitxml` flags and prints `JUNIT_COUNT=<n>`
    /// - prints `SHARD=<PYTEST_SHARD_ID> FILE=<file>` for each `.py` arg
    /// - writes a minimal JUnit XML file when `--junitxml=<path>` is provided
    /// - exits 1 if any arg contains `fail`, otherwise 0
    fn create_stub_pytest(dir: &Path) -> PytestCmd {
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
            fs::write(&script, body).expect("write fake_pytest.cmd");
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
            fs::write(&script, body).expect("write fake_pytest.sh");
            PytestCmd::new("sh", vec![script.to_string_lossy().into_owned()])
        }
    }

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
        };
        let config = RunConfig {
            root: tmp.path().to_path_buf(),
            pytest_cmd,
            extra_args: vec![],
            record_timings: true,
            junit_output: None,
            coverage: None,
            fail_fast: false,
            scheduler: SchedulerMode::Static,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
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
            !summary.updated_timings.contains_key("tests/test_fail.py"),
            "failed shard timings must not be recorded: {:?}",
            summary.updated_timings
        );
    }

    #[test]
    fn run_shard_process_should_split_chunks_and_clear_timings_when_a_chunk_fails() {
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
            scheduler: SchedulerMode::Static,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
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
            progress: None,
        };

        // Force 1 file per chunk with a tiny command-line budget.
        let sr = run_shard_process("shard-0".to_string(), "0", 1, &files, &junit_path, &ctx)
            .expect("run_shard_process");

        assert_eq!(sr.outcome, RunOutcome::Failed);
        assert!(sr.stdout.contains("ARG=tests/test_pass.py"));
        assert!(sr.stdout.contains("ARG=tests/test_fail.py"));
        assert!(
            sr.file_durations.is_empty(),
            "shard with a failing chunk must clear collected timings"
        );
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
            scheduler: SchedulerMode::Static,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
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
        };
        let config = RunConfig {
            root: tmp.path().to_path_buf(),
            pytest_cmd,
            extra_args: vec![],
            record_timings: false,
            junit_output: None,
            coverage: None,
            fail_fast: false,
            scheduler: SchedulerMode::Static,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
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
    fn has_fail_fast_flag_should_detect_exitfirst_and_maxfail_one() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        assert!(has_fail_fast_flag(&to_vec(&["-x"])));
        assert!(has_fail_fast_flag(&to_vec(&["-qx"])));
        assert!(has_fail_fast_flag(&to_vec(&["-qxs"])));
        assert!(has_fail_fast_flag(&to_vec(&["-o", "addopts=-q", "-qx"])));
        assert!(has_fail_fast_flag(&to_vec(&["--exitfirst"])));
        assert!(has_fail_fast_flag(&to_vec(&["--maxfail=1"])));
        assert!(has_fail_fast_flag(&to_vec(&["--maxfail", "1"])));
        assert!(has_fail_fast_flag(&to_vec(&["--sw"])));
        assert!(has_fail_fast_flag(&to_vec(&["--stepwise"])));
        assert!(has_fail_fast_flag(&to_vec(&["--sw-reset"])));
        assert!(has_fail_fast_flag(&to_vec(&["--stepwise-reset"])));
        assert!(!has_fail_fast_flag(&to_vec(&["--sw-skip"])));
        assert!(!has_fail_fast_flag(&to_vec(&["--stepwise-skip"])));
        assert!(!has_fail_fast_flag(&to_vec(&["--maxfail=2"])));
        assert!(!has_fail_fast_flag(&to_vec(&["-q", "--tb=short"])));
        assert!(!has_fail_fast_flag(&to_vec(&["-rx"])));
        assert!(!has_fail_fast_flag(&to_vec(&["-qrx"])));
        assert!(!has_fail_fast_flag(&to_vec(&["-k", "-x"])));
        assert!(!has_fail_fast_flag(&to_vec(&["-qmx"])));
        assert!(!has_fail_fast_flag(&to_vec(&["-o", "-x"])));
        assert!(!has_fail_fast_flag(&to_vec(&["-pno:xdist"])));
        assert!(!has_fail_fast_flag(&to_vec(&["-ctox.ini"])));
        assert!(!has_fail_fast_flag(&to_vec(&["--", "-x"])));
    }

    #[test]
    fn pytest_cache_dir_helpers_should_respect_overrides_and_cache_clear() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let tmp = TempDir::create().expect("create test temp dir");
        let root = tmp.path();

        assert!(has_cacheprovider_disabled(&to_vec(&[
            "-p",
            "no:cacheprovider"
        ])));
        assert!(has_cacheprovider_disabled(&to_vec(&["-pno:cacheprovider"])));
        assert!(!has_cacheprovider_disabled(&to_vec(&[
            "-p",
            "no:xdist",
            "--",
            "-p",
            "no:cacheprovider"
        ])));

        assert_eq!(
            resolve_pytest_cache_dir(root, &[], None, None),
            root.join(".pytest_cache")
        );
        assert_eq!(
            resolve_pytest_cache_dir(root, &[], Some(".custom_cache"), None),
            root.join(".custom_cache")
        );
        assert_eq!(
            resolve_pytest_cache_dir(
                root,
                &to_vec(&["-o", "cache_dir=.cli_a", "--override-ini=cache_dir=.cli_b"]),
                Some(".custom_cache"),
                None,
            ),
            root.join(".cli_b")
        );
        assert_eq!(
            resolve_pytest_cache_dir(root, &[], None, Some(Path::new("/tox/env"))),
            PathBuf::from("/tox/env/.pytest_cache")
        );

        let (cleared, remaining) =
            strip_cache_clear_flag(&to_vec(&["-q", "--cache-clear", "--", "--cache-clear"]));
        assert!(cleared);
        assert_eq!(remaining, to_vec(&["-q", "--", "--cache-clear"]));

        // prepare_pytest_cache_dir creates supporting files and clears d/v on clear_cache.
        prepare_pytest_cache_dir(root, &[], false);
        assert!(root.join(".pytest_cache/.gitignore").is_file());
        assert!(root.join(".pytest_cache/CACHEDIR.TAG").is_file());
        assert!(root.join(".pytest_cache/README.md").is_file());
        fs::create_dir_all(root.join(".pytest_cache/v/cache")).unwrap();
        fs::write(root.join(".pytest_cache/v/cache/lastfailed"), "{}").unwrap();
        prepare_pytest_cache_dir(root, &[], true);
        assert!(!root.join(".pytest_cache/v").exists());
        assert!(root.join(".pytest_cache/.gitignore").is_file());
    }

    #[test]
    fn prepare_pytest_cache_dir_should_honor_rootdir_override() {
        let tmp = TempDir::create().expect("create test temp dir");
        let root = tmp.path();
        fs::create_dir_all(root.join("tests")).unwrap();

        prepare_pytest_cache_dir(root, &["--rootdir".to_string(), "tests".to_string()], false);
        assert!(root.join("tests/.pytest_cache/CACHEDIR.TAG").is_file());
        assert!(
            !root.join(".pytest_cache").exists(),
            "must pre-create cache under overridden rootdir, not invocation root"
        );

        fs::create_dir_all(root.join("alt/.pytest_cache/v")).unwrap();
        prepare_pytest_cache_dir(root, &["--rootdir=alt".to_string()], true);
        assert!(!root.join("alt/.pytest_cache/v").exists());
    }

    #[test]
    fn prepare_pytest_cache_dir_should_honor_forwarded_custom_config_file() {
        let tmp = TempDir::create().expect("create test temp dir");
        let root = tmp.path();
        fs::write(
            root.join("custom.ini"),
            "[pytest]\ncache_dir = .customcache\n",
        )
        .unwrap();
        prepare_pytest_cache_dir(root, &["-c".to_string(), "custom.ini".to_string()], false);
        assert!(root.join(".customcache/CACHEDIR.TAG").is_file());
        assert!(
            !root.join(".pytest_cache").exists(),
            "must not create stray .pytest_cache"
        );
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
        };
        let config = RunConfig {
            root: tmp.path().to_path_buf(),
            pytest_cmd,
            extra_args: vec![],
            record_timings: false,
            junit_output: Some(merged_xml.clone()),
            coverage: None,
            fail_fast: true,
            scheduler: SchedulerMode::Static,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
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

    fn find_test_python() -> PathBuf {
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

    fn work_unit(target: &str, estimated_secs: f64) -> crate::planner::WorkUnit {
        crate::planner::WorkUnit {
            target: target.to_string(),
            estimated_secs,
            affinity_imports: std::sync::Arc::from([]),
            conftest_dir: String::new(),
        }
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
        };
        let config = RunConfig {
            root: tmp.path().to_path_buf(),
            pytest_cmd: PytestCmd::new(python, vec!["-m".to_string(), "pytest".to_string()]),
            extra_args: vec![],
            record_timings: true,
            junit_output: Some(merged_xml.clone()),
            coverage: None,
            fail_fast: true,
            scheduler: SchedulerMode::Static,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
        };
        let cancel = AtomicBool::new(false);
        let mut reported = Vec::new();

        // A tiny command-line budget forces one file per chunk so shard-0 completes a
        // chunk before a sibling's fail-fast aborts it mid-flight.
        let summary = run_plan_with_options(&plan, &config, 1, &cancel, None, |sr| {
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
        };
        let config = RunConfig {
            root: tmp.path().to_path_buf(),
            pytest_cmd: PytestCmd::new(python, vec!["-m".to_string(), "pytest".to_string()]),
            extra_args: vec![],
            record_timings: true,
            junit_output: Some(merged_xml.clone()),
            coverage: None,
            fail_fast: true,
            scheduler: SchedulerMode::Dynamic,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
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
        };
        let config = RunConfig {
            root: tmp.path().to_path_buf(),
            pytest_cmd: PytestCmd::new(python, vec!["-m".to_string(), "pytest".to_string()]),
            extra_args: vec![],
            record_timings: false,
            junit_output: None,
            coverage: None,
            fail_fast: true,
            scheduler: SchedulerMode::Dynamic,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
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
            file_durations: BTreeMap::from([("tests/test_a.py".to_string(), 0.5)]),
            test_durations: BTreeMap::from([("tests/test_a.py::test_1".to_string(), 0.5)]),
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
            file_durations: BTreeMap::from([("tests/test_b.py".to_string(), 0.4)]),
            test_durations: BTreeMap::from([("tests/test_b.py::test_2".to_string(), 0.4)]),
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
            .map(|i| crate::planner::WorkUnit {
                target: format!("tests/test_{i}.py"),
                estimated_secs: 1.0,
                affinity_imports: std::sync::Arc::from([]),
                conftest_dir: String::new(),
            })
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
        };
        let config = RunConfig {
            root: tmp.path().to_path_buf(),
            pytest_cmd: PytestCmd::new(python, vec!["-m".to_string(), "pytest".to_string()]),
            extra_args: vec![],
            record_timings: false,
            junit_output: None,
            coverage: None,
            fail_fast: false,
            scheduler: SchedulerMode::Static,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
        };
        let cancel = AtomicBool::new(false);
        let start = Instant::now();
        let res = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, None, |_| {});
        let elapsed = start.elapsed();

        assert!(res.is_err(), "expected spawn error, got {res:?}");
        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "sibling shard was not aborted promptly on worker error (elapsed {elapsed:?})"
        );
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
        };
        let config = RunConfig {
            root: tmp.path().to_path_buf(),
            pytest_cmd: PytestCmd::new(python, vec!["-m".to_string(), "pytest".to_string()]),
            extra_args: vec![],
            record_timings: false,
            junit_output: None,
            coverage: None,
            fail_fast: false,
            scheduler: SchedulerMode::Dynamic,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
        };
        let cancel = AtomicBool::new(false);
        let start = Instant::now();
        let res = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, None, |_| {});
        let elapsed = start.elapsed();

        assert!(res.is_err(), "expected worker crash error, got {res:?}");
        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "sibling worker was not aborted promptly on worker error (elapsed {elapsed:?})"
        );
        assert!(
            !tmp.path().join("never_run.flag").exists(),
            "queued unit should not have been started after sibling worker error"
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
            work_units: vec![crate::planner::WorkUnit {
                target: "tests/test_a.py".to_string(),
                estimated_secs: 0.3,
                affinity_imports: std::sync::Arc::from(["pandas".to_string()]),
                conftest_dir: String::new(),
            }],
            gui_files: vec![],
            gui_folded_files: Vec::new(),
            serial_files: vec![],
            serial_affinity_imports: vec![],
            split_files: 0,
            split_test_count: 0,
            has_cold_estimates: false,
        };
        let config = RunConfig {
            root: tmp.path().to_path_buf(),
            pytest_cmd: PytestCmd::new(python, vec!["-m".to_string(), "pytest".to_string()]),
            extra_args: vec![],
            record_timings: true,
            junit_output: None,
            coverage: None,
            fail_fast: false,
            scheduler: SchedulerMode::Static,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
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
                crate::planner::WorkUnit {
                    target: "tests/test_numpy.py".to_string(),
                    estimated_secs: 3.0,
                    affinity_imports: std::sync::Arc::from(["numpy".to_string()]),
                    conftest_dir: String::new(),
                },
                crate::planner::WorkUnit {
                    target: "tests/test_polars_1.py".to_string(),
                    estimated_secs: 2.0,
                    affinity_imports: std::sync::Arc::from([
                        "polars".to_string(),
                        "openpyxl".to_string(),
                    ]),
                    conftest_dir: String::new(),
                },
                crate::planner::WorkUnit {
                    target: "tests/test_polars_2.py".to_string(),
                    estimated_secs: 1.0,
                    affinity_imports: std::sync::Arc::from([
                        "polars".to_string(),
                        "openpyxl".to_string(),
                    ]),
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
        };
        let config = RunConfig {
            root: tmp.path().to_path_buf(),
            pytest_cmd: PytestCmd::new(python, vec!["-m".to_string(), "pytest".to_string()]),
            extra_args: vec![],
            record_timings: true,
            junit_output: None,
            coverage: None,
            fail_fast: false,
            scheduler,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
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
        let (summary, polars_pid, serial_json) =
            run_warm_serial_handoff_fixture(SchedulerMode::Static);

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
        };
        let config = RunConfig {
            root: tmp.path().to_path_buf(),
            pytest_cmd: PytestCmd::new(python, vec!["-m".to_string(), "pytest".to_string()]),
            extra_args: vec![],
            record_timings: true,
            junit_output: None,
            coverage: None,
            fail_fast: false,
            scheduler: SchedulerMode::Static,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
        };
        let cancel = AtomicBool::new(false);

        let summary = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, None, |_| {})
            .expect("static serial run");

        assert_eq!(summary.outcome, RunOutcome::Passed);
        assert_eq!(summary.collection_samples.len(), 1);
        assert_eq!(summary.collection_samples[0].imports, vec!["openpyxl"]);
    }

    #[test]
    fn should_abort_on_lane_result_should_handle_errors_and_fail_fast() {
        let make_shard = |outcome, aborted| ShardResult {
            label: "gui".to_string(),
            outcome,
            elapsed: std::time::Duration::from_millis(10),
            stdout: String::new(),
            stderr: String::new(),
            counts: TestCounts::default(),
            aborted,
            file_durations: BTreeMap::new(),
            test_durations: BTreeMap::new(),
            worker_startups: Vec::new(),
            startup_overheads: Vec::new(),
            collection_samples: Vec::new(),
            junit_xmls: Vec::new(),
            coverage_files: Vec::new(),
        };

        let err_res: Result<ShardResult, String> = Err("spawn failed".to_string());
        assert!(should_abort_on_lane_result(&err_res, false));
        assert!(should_abort_on_lane_result(&err_res, true));
        assert!(should_abort_on_lane_result(
            &Ok(make_shard(RunOutcome::Failed, false)),
            true
        ));
        assert!(!should_abort_on_lane_result(
            &Ok(make_shard(RunOutcome::Failed, false)),
            false
        ));
        assert!(!should_abort_on_lane_result(
            &Ok(make_shard(RunOutcome::Failed, true)),
            true
        ));
        assert!(!should_abort_on_lane_result(
            &Ok(make_shard(RunOutcome::Passed, false)),
            true
        ));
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
            work_units: vec![crate::planner::WorkUnit {
                target: "tests/test_slow.py".to_string(),
                estimated_secs: 5.0,
                affinity_imports: std::sync::Arc::from([]),
                conftest_dir: String::new(),
            }],
            gui_files: vec!["tests/test_gui.py".to_string()],
            gui_folded_files: Vec::new(),
            serial_files: vec![],
            serial_affinity_imports: vec![],
            split_files: 0,
            split_test_count: 0,
            has_cold_estimates: false,
        };
        let config = RunConfig {
            root: tmp.path().to_path_buf(),
            pytest_cmd: PytestCmd::new(python, vec!["-m".to_string(), "pytest".to_string()]),
            extra_args: vec![],
            record_timings: true,
            junit_output: None,
            coverage: None,
            fail_fast: true,
            scheduler: SchedulerMode::Dynamic,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
        };
        let cancel = AtomicBool::new(false);
        let start = std::time::Instant::now();

        let summary = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, None, |_| {})
            .expect("dynamic run with failing gui lane");

        assert_eq!(summary.outcome, RunOutcome::Failed);
        assert!(
            !tmp.path().join("slow_finished.txt").exists(),
            "dynamic worker should be aborted before completing slow test"
        );
        assert!(
            start.elapsed() < std::time::Duration::from_secs(4),
            "expected prompt abort, took {:?}",
            start.elapsed()
        );
    }
}
