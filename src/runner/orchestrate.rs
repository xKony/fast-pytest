use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use crate::cache::{target_file_key, CollectionSample, TimingCache};
use crate::json::push_json_string;
use crate::planner::{Bucket, ExecutionPlan};
use crate::process::{cancel_flag, install_signal_handler, TempDir};
use crate::progress::ProgressReporter;
use crate::reports::{finalize_coverage, write_merged_junit_xml, TestCounts};
use crate::scheduler::{select_serial_bucket, SchedulerMode};
use crate::worker::{
    resolve_python_worker_cmd, run_dynamic_pool, run_static_bucket_warm, write_worker_script,
    DynamicPoolOptions, PythonWorkerCmd, WarmWorker, WorkerScript,
};

use super::pytest_args::{
    has_cacheprovider_disabled, prepare_pytest_cache_dir, strip_cache_clear_flag,
};
use super::shard::{run_shard_process, MAX_CMDLINE_LEN};
use super::{
    dynamic_plan_fallback, DynamicDispatch, RunConfig, RunContext, RunOutcome, RunSummary,
    ShardResult, StaticPlugin,
};

/// Accumulates outcomes, test counts, timings, and report artifacts across all shards.
pub(super) struct RunAccumulator {
    pub(super) outcomes: Vec<RunOutcome>,
    pub(super) counts: TestCounts,
    pub(super) updated_timings: TimingCache,
    pub(super) updated_file_collect_timings: TimingCache,
    pub(super) updated_test_timings: TimingCache,
    pub(super) updated_param_timings: TimingCache,
    pub(super) invalidated_param_bases: BTreeSet<String>,
    pub(super) failed_files: HashSet<String>,
    pub(super) worker_startups: Vec<f64>,
    pub(super) startup_overheads: Vec<f64>,
    pub(super) collection_samples: Vec<CollectionSample>,
    pub(super) junit_xmls: Vec<String>,
    pub(super) coverage_files: Vec<PathBuf>,
}

impl RunAccumulator {
    pub(super) fn with_capacity(total_shards: usize) -> Self {
        Self {
            outcomes: Vec::with_capacity(total_shards),
            counts: TestCounts::default(),
            updated_timings: BTreeMap::new(),
            updated_file_collect_timings: BTreeMap::new(),
            updated_test_timings: BTreeMap::new(),
            updated_param_timings: BTreeMap::new(),
            invalidated_param_bases: BTreeSet::new(),
            failed_files: HashSet::new(),
            worker_startups: Vec::new(),
            startup_overheads: Vec::new(),
            collection_samples: Vec::new(),
            junit_xmls: Vec::new(),
            coverage_files: Vec::new(),
        }
    }

    pub(super) fn record(&mut self, sr: ShardResult) {
        self.outcomes.push(sr.outcome);
        self.counts.merge(&sr.counts);
        self.invalidated_param_bases
            .extend(sr.invalidated_param_bases);
        if !sr.aborted && !sr.incomplete_timings {
            for (k, v) in sr.file_durations {
                *self.updated_timings.entry(k).or_insert(0.0) += v;
            }
            for (k, v) in sr.file_collect_durations {
                self.updated_file_collect_timings.insert(k, v);
            }
            for (k, v) in sr.test_durations {
                *self.updated_test_timings.entry(k).or_insert(0.0) += v;
            }
            for (k, v) in sr.param_durations {
                *self.updated_param_timings.entry(k).or_insert(0.0) += v;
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
        for (k, v) in other.updated_file_collect_timings {
            self.updated_file_collect_timings.insert(k, v);
        }
        for (k, v) in other.updated_test_timings {
            *self.updated_test_timings.entry(k).or_insert(0.0) += v;
        }
        for (k, v) in other.updated_param_timings {
            *self.updated_param_timings.entry(k).or_insert(0.0) += v;
        }
        self.invalidated_param_bases
            .extend(other.invalidated_param_bases);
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
            self.updated_file_collect_timings
                .retain(|k, _| !self.failed_files.contains(k));
            self.updated_test_timings
                .retain(|k, _| !self.failed_files.contains(target_file_key(k)));
            self.updated_param_timings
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
pub(super) fn run_plan_with_options<F>(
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
    let worker_script = if need_script {
        Some(write_worker_script(temp_dir.path())?)
    } else {
        None
    };
    let static_plugin = python_cmd
        .as_ref()
        .zip(worker_script.as_ref())
        .map(|(cmd, script)| StaticPlugin {
            python_cmd: cmd,
            worker_script: script,
        });
    let param_guards_path = if need_script && !plan.expected_param_sets.is_empty() {
        Some(write_param_guards_file(
            temp_dir.path(),
            &plan.expected_param_sets,
        )?)
    } else {
        None
    };
    let mut affinity_by_file: HashMap<&str, &[String]> = HashMap::new();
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
        param_guards_path: param_guards_path.as_deref(),
        progress,
    };

    let mut serial_worker: Option<WarmWorker> = None;
    if lane_count > 0 {
        let use_dynamic = parallel_count > 0
            && config.scheduler == SchedulerMode::Dynamic
            && dynamic_plan_fallback(plan).is_none();
        if let (true, Some(py_cmd), Some(script)) =
            (use_dynamic, python_cmd.as_ref(), worker_script.as_ref())
        {
            serial_worker = run_dynamic_lanes(
                DynamicLaneArgs {
                    plan,
                    parallel_count,
                    lane_count,
                    total_shards,
                    has_gui_lane,
                    gui_lane_files,
                    py_cmd,
                    script,
                },
                &ctx,
                &mut acc,
                &mut on_shard_finish,
            )?;
        } else {
            serial_worker = run_static_lanes(
                plan,
                lane_count,
                has_gui_lane,
                gui_lane_files,
                &ctx,
                &mut acc,
                &mut on_shard_finish,
            )?;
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
        updated_file_collect_timings: acc.updated_file_collect_timings,
        updated_test_timings: acc.updated_test_timings,
        updated_param_timings: acc.updated_param_timings,
        invalidated_param_bases: acc.invalidated_param_bases,
        worker_startups: acc.worker_startups,
        startup_overheads: acc.startup_overheads,
        collection_samples: acc.collection_samples,
    })
}

fn write_param_guards_file(
    temp_dir: &Path,
    expected_param_sets: &BTreeMap<String, Vec<String>>,
) -> Result<PathBuf, String> {
    let mut json = String::from("{");
    for (i, (base_node, param_ids)) in expected_param_sets.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        push_json_string(&mut json, base_node);
        json.push_str(":[");
        for (j, pid) in param_ids.iter().enumerate() {
            if j > 0 {
                json.push(',');
            }
            push_json_string(&mut json, pid);
        }
        json.push(']');
    }
    json.push('}');
    let path = temp_dir.join("param_guards.json");
    fs::write(&path, json).map_err(|e| format!("failed to write param guards file: {e}"))?;
    Ok(path)
}

struct DynamicLaneArgs<'a> {
    plan: &'a ExecutionPlan,
    parallel_count: usize,
    lane_count: usize,
    total_shards: usize,
    has_gui_lane: bool,
    gui_lane_files: &'a [String],
    py_cmd: &'a PythonWorkerCmd,
    script: &'a WorkerScript,
}

fn run_dynamic_lanes(
    args: DynamicLaneArgs<'_>,
    ctx: &RunContext<'_>,
    acc: &mut RunAccumulator,
    on_shard_finish: &mut impl FnMut(&ShardResult),
) -> Result<Option<WarmWorker>, String> {
    let DynamicLaneArgs {
        plan,
        parallel_count,
        lane_count,
        total_shards,
        has_gui_lane,
        gui_lane_files,
        py_cmd,
        script,
    } = args;
    let serial_imports: HashSet<&str> = plan
        .serial_affinity_imports
        .iter()
        .map(String::as_str)
        .collect();
    let serial_imports_opt = (!plan.serial_files.is_empty()).then_some(&serial_imports);
    let mut gui_res: Option<Result<ShardResult, String>> = None;
    let mut dynamic_acc: Option<RunAccumulator> = None;
    let pool_res = thread::scope(|s| {
        let gui_handle = has_gui_lane.then(|| {
            s.spawn(move || {
                let gui_junit = ctx.temp_dir.join("junit-gui.xml");
                let res = run_shard_process(
                    "gui".to_string(),
                    "gui",
                    lane_count,
                    gui_lane_files,
                    &gui_junit,
                    ctx,
                );
                if should_abort_on_lane_result(
                    &res,
                    ctx.config.fail_fast,
                    ctx.config.continue_on_collection_errors,
                ) {
                    ctx.abort.store(true, Ordering::SeqCst);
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
                ctx,
                &mut on_worker_finish,
            )
        };
        dynamic_acc = Some(pool_acc);
        if pool_res.is_err() {
            ctx.abort.store(true, Ordering::SeqCst);
        }

        if let Some(handle) = gui_handle {
            gui_res = Some(
                handle
                    .join()
                    .unwrap_or_else(|_| Err("gui lane worker thread panicked".to_string())),
            );
        }
        pool_res
    });

    let pool = pool_res?;
    let mut serial_worker = pool.serial_worker;
    acc.failed_files.extend(pool.failed_files);
    if let Some(pool_acc) = dynamic_acc {
        acc.merge(pool_acc);
    }
    if let Some(res) = gui_res {
        let mut first_err: Option<String> = None;
        record_lane_result(
            res,
            gui_lane_files,
            acc,
            ctx,
            &mut first_err,
            on_shard_finish,
        );
        if let Some(err) = first_err {
            if let Some(worker) = serial_worker.take() {
                worker.shutdown();
            }
            return Err(err);
        }
    }
    Ok(serial_worker)
}

fn run_static_lanes(
    plan: &ExecutionPlan,
    lane_count: usize,
    has_gui_lane: bool,
    gui_lane_files: &[String],
    ctx: &RunContext<'_>,
    acc: &mut RunAccumulator,
    on_shard_finish: &mut impl FnMut(&ShardResult),
) -> Result<Option<WarmWorker>, String> {
    enum LaneId {
        Bucket(usize),
        Gui,
    }

    let serial_bucket_idx = if !plan.serial_files.is_empty() && ctx.static_plugin.is_some() {
        select_serial_bucket(
            &plan.parallel_buckets,
            ctx.affinity_by_file,
            &plan.serial_affinity_imports,
        )
    } else {
        None
    };

    let mut serial_worker: Option<WarmWorker> = None;
    let mut first_err: Option<String> = None;
    thread::scope(|s| {
        let (tx, rx) =
            mpsc::channel::<(LaneId, Result<(ShardResult, Option<WarmWorker>), String>)>();

        for (bucket_idx, bucket) in plan.parallel_buckets.iter().enumerate() {
            let tx_clone = tx.clone();
            let keep_warm = serial_bucket_idx == Some(bucket_idx);
            s.spawn(move || {
                let res = if let (true, Some(plugin)) =
                    (keep_warm || ctx.config.use_pool, &ctx.static_plugin)
                {
                    let junit_path = ctx.temp_dir.join(format!("junit-shard-{}.xml", bucket.id));
                    run_static_bucket_warm(
                        bucket.id,
                        lane_count,
                        &bucket.files,
                        &junit_path,
                        plugin.python_cmd,
                        plugin.worker_script,
                        ctx,
                    )
                } else {
                    run_bucket(bucket, lane_count, ctx).map(|sr| (sr, None))
                };
                let _ = tx_clone.send((LaneId::Bucket(bucket_idx), res));
            });
        }
        if has_gui_lane {
            let tx_clone = tx.clone();
            s.spawn(move || {
                let gui_junit = ctx.temp_dir.join("junit-gui.xml");
                let res = run_shard_process(
                    "gui".to_string(),
                    "gui",
                    lane_count,
                    gui_lane_files,
                    &gui_junit,
                    ctx,
                )
                .map(|sr| (sr, None));
                let _ = tx_clone.send((LaneId::Gui, res));
            });
        }
        drop(tx);

        for (lane_id, res) in rx {
            let targets = match lane_id {
                LaneId::Bucket(bucket_idx) => plan.parallel_buckets[bucket_idx].files.as_slice(),
                LaneId::Gui => gui_lane_files,
            };
            let shard_res = match res {
                Ok((sr, maybe_worker)) => {
                    if let Some(worker) = maybe_worker {
                        let wants_serial = matches!(lane_id, LaneId::Bucket(idx) if serial_bucket_idx == Some(idx));
                        if !wants_serial || first_err.is_some() || ctx.abort.load(Ordering::SeqCst)
                        {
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
                acc,
                ctx,
                &mut first_err,
                on_shard_finish,
            );
        }
    });

    if let Some(err) = first_err {
        if let Some(worker) = serial_worker.take() {
            worker.shutdown();
        }
        return Err(err);
    }
    Ok(serial_worker)
}

fn has_recorded_shard_data(sr: &ShardResult) -> bool {
    sr.counts != TestCounts::default() || !sr.junit_xmls.is_empty() || !sr.coverage_files.is_empty()
}

pub(super) fn should_abort_on_lane_result(
    res: &Result<ShardResult, String>,
    fail_fast: bool,
    continue_on_collection_errors: bool,
) -> bool {
    match res {
        Err(_) => true,
        Ok(sr) => {
            !sr.aborted
                && super::should_abort_for_outcome(
                    sr.outcome,
                    sr.collection_error,
                    fail_fast,
                    continue_on_collection_errors,
                )
        }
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
            if sr.aborted || sr.incomplete_timings {
                acc.mark_failed_targets(targets);
            }
            if !sr.aborted
                && super::should_abort_for_outcome(
                    sr.outcome,
                    sr.collection_error,
                    ctx.config.fail_fast,
                    ctx.config.continue_on_collection_errors,
                )
            {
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
