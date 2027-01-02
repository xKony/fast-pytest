use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::io::Write;
use std::sync::atomic::Ordering;
use std::sync::{mpsc, Mutex};
use std::thread;
use std::time::Instant;

use crate::cache::{target_file_key, CollectionSample};
use crate::planner::WorkUnit;
use crate::process::append_output;
use crate::progress::LiveCounts;
use crate::reports::{parse_pytest_summary_counts, TestCounts};
use crate::runner::{
    config_has_user_junitxml_with_extra, exit_code_has_complete_timings, should_abort_for_outcome,
    RunContext, RunOutcome, ShardResult,
};
use crate::scheduler::WorkQueue;

use super::command::PythonWorkerCmd;
use super::protocol::{
    encode_run_batch_request, encode_run_request, encode_stream_start_request, format_batch_label,
    format_stderr_suffix, parse_done_line, read_worker_output, recv_done_line, ProtocolRead,
};
use super::warm::{finish_stream_session, spawn_warm_worker, WarmWorker};
use super::{extract_clean_file_collect_durations, record_filtered_durations, WorkerScript};

fn args_support_streaming(extra_pytest_args: &[String], config_extra_args: &[String]) -> bool {
    for args in [extra_pytest_args, config_extra_args] {
        for arg in args {
            let s = arg.as_str();
            if s == "--" {
                break;
            }
            if matches!(
                s,
                "--collect-only"
                    | "--co"
                    | "--setup-only"
                    | "--setup-plan"
                    | "--fixtures"
                    | "--funcargs"
                    | "--fixtures-per-test"
                    | "--markers"
                    | "--help"
                    | "-h"
                    | "--version"
                    | "-V"
                    | "--cache-show"
            ) || s.starts_with("--cache-show=")
            {
                return false;
            }
        }
    }
    true
}

/// Result returned by a single persistent worker thread upon completion.
struct WorkerRunOutcome {
    shard: Option<ShardResult>,
    failed_files: HashSet<String>,
    serial_worker: Option<WarmWorker>,
}

/// Outcome returned by [`run_dynamic_pool`] after all parallel worker processes exit.
pub(crate) struct DynamicPoolOutcome {
    pub failed_files: HashSet<String>,
    pub serial_worker: Option<WarmWorker>,
}

/// Configuration options for [`run_dynamic_pool`].
pub(crate) struct DynamicPoolOptions<'a> {
    pub(crate) serial_imports: Option<&'a HashSet<&'a str>>,
    pub(crate) enable_cold_calibration: bool,
}

fn sum_matching_file_durations(
    targets: &[String],
    raw_file_durations: &BTreeMap<String, f64>,
) -> (f64, bool) {
    let target_file_keys: HashSet<&str> = targets.iter().map(|t| target_file_key(t)).collect();
    let mut sum = 0.0_f64;
    let mut matched = false;
    for (k, &v) in raw_file_durations {
        if target_file_keys.contains(k.as_str()) {
            sum += v;
            matched = true;
        }
    }
    (sum, matched)
}

fn mark_failed_batch(failed_files: &mut HashSet<String>, targets: &[String]) {
    for target in targets {
        failed_files.insert(target_file_key(target).to_string());
    }
}

/// Run `work_units` across up to `worker_count` persistent Python worker processes pulling
/// affinity-matched batches from a shared LPT + import-affinity work-stealing queue.
///
/// When `options.serial_imports` is `Some`, one started worker whose warmed imports best
/// overlap the serial lane is kept alive and returned after all sibling workers have exited.
pub(crate) fn run_dynamic_pool<F>(
    work_units: &[WorkUnit],
    worker_count: usize,
    python_cmd: &PythonWorkerCmd,
    worker_script: &WorkerScript,
    options: DynamicPoolOptions<'_>,
    ctx: &RunContext<'_>,
    mut on_worker_finish: F,
) -> Result<DynamicPoolOutcome, String>
where
    F: FnMut(ShardResult),
{
    let enable_cold_calibration = options.enable_cold_calibration;
    let mut work_queue = WorkQueue::new_with_serial_imports(
        work_units.to_vec(),
        worker_count,
        options.serial_imports,
    );
    if enable_cold_calibration {
        work_queue.enable_cold_calibration();
    }
    let queue = Mutex::new(work_queue);
    let mut failed_files = HashSet::new();
    let mut serial_worker: Option<WarmWorker> = None;
    let mut first_err: Option<String> = None;

    thread::scope(|s| {
        let (tx, rx) = mpsc::channel::<Result<WorkerRunOutcome, String>>();
        let queue_ref = &queue;

        for worker_id in 0..worker_count {
            let tx_clone = tx.clone();
            s.spawn(move || {
                let res = run_persistent_worker(
                    worker_id,
                    worker_count,
                    queue_ref,
                    enable_cold_calibration,
                    python_cmd,
                    worker_script,
                    ctx,
                );
                let _ = tx_clone.send(res);
            });
        }
        drop(tx);

        for res in rx {
            match res {
                Ok(outcome) => {
                    failed_files.extend(outcome.failed_files);
                    if let Some(worker) = outcome.serial_worker {
                        if let Some(prev) = serial_worker.replace(worker) {
                            prev.shutdown();
                        }
                    }
                    if let Some(sr) = outcome.shard {
                        if should_abort_for_outcome(
                            sr.outcome,
                            sr.collection_error,
                            ctx.config.fail_fast,
                            ctx.config.continue_on_collection_errors,
                        ) {
                            ctx.abort.store(true, Ordering::SeqCst);
                        }
                        // Stream the result to the accumulator immediately instead of retaining
                        // every worker's captured stdout/stderr until the pool finishes (#163).
                        on_worker_finish(sr);
                    }
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                        ctx.abort.store(true, Ordering::SeqCst);
                    }
                }
            }
        }
    });

    if let Some(err) = first_err {
        if let Some(worker) = serial_worker {
            worker.shutdown();
        }
        return Err(err);
    }

    if ctx.cancel.load(Ordering::SeqCst) || ctx.abort.load(Ordering::SeqCst) {
        if let Some(worker) = serial_worker.take() {
            worker.shutdown();
        }
    } else {
        let remaining = queue.lock().map(|g| g.remaining()).unwrap_or(0);
        if remaining > 0 {
            if let Some(worker) = serial_worker.take() {
                worker.shutdown();
            }
            return Err(format!(
                "{remaining} work unit(s) were not executed because all dynamic workers exited with errors"
            ));
        }
    }

    Ok(DynamicPoolOutcome {
        failed_files,
        serial_worker,
    })
}

fn run_persistent_worker(
    worker_id: usize,
    worker_count: usize,
    queue: &Mutex<WorkQueue>,
    enable_cold_calibration: bool,
    python_cmd: &PythonWorkerCmd,
    worker_script: &WorkerScript,
    ctx: &RunContext<'_>,
) -> Result<WorkerRunOutcome, String> {
    let config = ctx.config;
    let temp_dir = ctx.temp_dir;
    let cancel = ctx.cancel;
    let abort = ctx.abort;
    let worker_label = format!("worker-{worker_id}");
    let inject_junit = config.junit_output.is_some()
        && !config_has_user_junitxml_with_extra(config, &python_cmd.extra_pytest_args);

    let spawn_start = Instant::now();
    let Some((worker, startup_secs)) = spawn_warm_worker(
        worker_id,
        worker_count,
        &worker_label,
        &format!("w{worker_id}"),
        python_cmd,
        worker_script,
        ctx,
    )?
    else {
        return Ok(WorkerRunOutcome {
            shard: None,
            failed_files: HashSet::new(),
            serial_worker: None,
        });
    };
    let WarmWorker {
        worker_id,
        mut child,
        mut stdin,
        line_rx,
        mut stderr_handle,
        out_path,
        err_path,
        extra_pytest_args: _,
        mut warmed_imports,
        in_stream_session: _,
        stream_junit_path: _,
        stream_cov_file: _,
        initial_env,
        sync_env,
    } = *worker;
    let mut initial_env_opt = (!initial_env.is_empty()).then_some(initial_env);
    let mut sync_env_once = sync_env;

    // Under `-x --junitxml`, keep per-batch pytest.main() so a sibling worker aborted
    // mid-batch still preserves JUnit XML for every unit it already completed.
    let use_stream = !(config.fail_fast && inject_junit)
        && args_support_streaming(&python_cmd.extra_pytest_args, &config.extra_args);
    let stream_junit_path =
        (use_stream && inject_junit).then(|| temp_dir.join(format!("junit-w{worker_id}.xml")));
    let stream_cov_file = (use_stream && config.coverage.is_some())
        .then(|| temp_dir.join(format!("coverage-w{worker_id}")));
    let mut stream_started = false;

    let mut unit_outcomes = Vec::new();
    let mut combined_stdout = String::new();
    let mut combined_stderr = String::new();
    let mut total_counts = TestCounts::default();
    let mut file_durations = BTreeMap::new();
    let mut file_collect_durations = BTreeMap::new();
    let mut test_durations = BTreeMap::new();
    let mut param_durations = BTreeMap::new();
    let mut invalidated_param_bases = BTreeSet::new();
    let mut collection_samples = Vec::new();
    let mut junit_xmls = Vec::new();
    let mut coverage_files = Vec::new();
    let mut failed_files = HashSet::new();
    let mut completed_units = 0usize;
    let mut batch_seq = 0usize;
    let mut aborted = false;
    let mut worker_errored = false;
    let mut has_collection_error = false;
    let mut serial_worker: Option<WarmWorker> = None;

    loop {
        if cancel.load(Ordering::SeqCst) {
            child.kill_and_wait();
            return Err("interrupted by signal".to_string());
        }
        if abort.load(Ordering::SeqCst) {
            child.kill_and_wait();
            aborted = true;
            break;
        }

        let (dispatched, keep_for_serial) = {
            let mut guard = queue
                .lock()
                .map_err(|_| format!("{worker_label}: work queue lock poisoned"))?;
            let dispatched = guard.pop_batch(worker_id);
            let keep_for_serial =
                dispatched.is_none() && completed_units > 0 && guard.claim_serial_role(worker_id);
            (dispatched, keep_for_serial)
        };
        let Some(dispatched) = dispatched else {
            if keep_for_serial {
                serial_worker = Some(WarmWorker {
                    worker_id,
                    child,
                    stdin,
                    line_rx,
                    stderr_handle,
                    out_path: out_path.clone(),
                    err_path: err_path.clone(),
                    extra_pytest_args: python_cmd.extra_pytest_args.clone(),
                    warmed_imports,
                    in_stream_session: stream_started,
                    stream_junit_path,
                    stream_cov_file,
                    initial_env: Vec::new(),
                    sync_env: false,
                });
            } else if stream_started {
                if let Ok(Some((fin_out, fin_err))) = finish_stream_session(
                    &mut stdin,
                    &line_rx,
                    &mut child,
                    &worker_label,
                    &out_path,
                    &err_path,
                    cancel,
                    &std::sync::atomic::AtomicBool::new(false),
                ) {
                    if let Some(ref out_str) = fin_out {
                        append_output(&mut combined_stdout, out_str);
                    }
                    if let Some(ref err_str) = fin_err {
                        append_output(&mut combined_stderr, err_str);
                    }
                }
                drop(stdin);
                child.wait();
                if let Some(handle) = stderr_handle.take() {
                    let _ = handle.join();
                }
                if let Some(ref junit_path) = stream_junit_path {
                    if let Ok(xml) = fs::read_to_string(junit_path) {
                        junit_xmls.push(xml);
                        let _ = fs::remove_file(junit_path);
                    }
                }
                if let Some(cov_file) = stream_cov_file {
                    coverage_files.push(cov_file);
                }
            } else {
                let _ = writeln!(stdin, r#"{{"cmd":"shutdown"}}"#);
                let _ = stdin.flush();
                drop(stdin);
                child.wait();
                if let Some(handle) = stderr_handle.take() {
                    let _ = handle.join();
                }
            }
            break;
        };
        let batch_is_pure = dispatched.is_pure;
        let batch = dispatched.units;

        let mut batch_new_imports: Vec<String> = Vec::new();
        for unit in &batch {
            for imp in &*unit.affinity_imports {
                if !warmed_imports.contains(imp.as_str()) {
                    batch_new_imports.push(imp.clone());
                }
            }
        }
        batch_new_imports.sort_unstable();
        batch_new_imports.dedup();
        let batch_estimated_sum: f64 = batch.iter().map(|u| u.estimated_secs).sum();
        let batch_unit_count = batch.len();
        let mut batch_targets = Vec::with_capacity(batch_unit_count);
        for unit in batch {
            batch_targets.push(unit.target);
            batch_targets.extend(unit.grouped_targets);
        }
        let current_seq = batch_seq;
        batch_seq += 1;

        let (unit_junit_path, unit_cov_file, req_line) = if use_stream && stream_started {
            let line = encode_run_batch_request(
                &batch_targets,
                &out_path,
                &err_path,
                config.record_timings,
                &[],
            );
            (None, None, line)
        } else if use_stream {
            let mut pytest_args = Vec::with_capacity(
                python_cmd.extra_pytest_args.len()
                    + config.extra_args.len()
                    + batch_targets.len()
                    + 2,
            );
            pytest_args.extend(python_cmd.extra_pytest_args.iter().cloned());
            if let Some(ref junit_path) = stream_junit_path {
                pytest_args.push(format!("--junitxml={}", junit_path.display()));
            }
            pytest_args.extend(config.extra_args.iter().cloned());
            pytest_args.extend(batch_targets.iter().cloned());
            let env_owned = initial_env_opt.take().unwrap_or_default();
            let env_refs: Vec<(&str, &str)> = env_owned
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str()))
                .collect();
            let line = encode_stream_start_request(
                &pytest_args,
                &out_path,
                &err_path,
                stream_cov_file.as_deref(),
                config.record_timings,
                &env_refs,
                std::mem::take(&mut sync_env_once),
            );
            stream_started = true;
            (None, None, line)
        } else {
            let unit_junit_path = inject_junit
                .then(|| temp_dir.join(format!("junit-w{worker_id}-u{current_seq}.xml")));
            let mut pytest_args = Vec::with_capacity(
                python_cmd.extra_pytest_args.len()
                    + config.extra_args.len()
                    + batch_targets.len()
                    + 2,
            );
            pytest_args.extend(python_cmd.extra_pytest_args.iter().cloned());
            if let Some(ref junit_path) = unit_junit_path {
                pytest_args.push(format!("--junitxml={}", junit_path.display()));
            }
            let batch_cov_file = config
                .coverage
                .as_ref()
                .map(|_| temp_dir.join(format!("coverage-w{worker_id}-u{current_seq}")));
            pytest_args.extend(config.extra_args.iter().cloned());
            pytest_args.extend(batch_targets.iter().cloned());
            let env_owned = initial_env_opt.take().unwrap_or_default();
            let env_refs: Vec<(&str, &str)> = env_owned
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str()))
                .collect();
            let line = encode_run_request(
                &pytest_args,
                &out_path,
                &err_path,
                batch_cov_file.as_deref(),
                config.record_timings,
                &env_refs,
                std::mem::take(&mut sync_env_once),
            );
            (unit_junit_path, batch_cov_file, line)
        };

        if let Some(p) = ctx.progress {
            p.worker_start_task(&worker_label, &format_batch_label(&batch_targets));
        }
        if let Err(e) = writeln!(stdin, "{req_line}").and_then(|()| stdin.flush()) {
            child.kill_and_wait();
            mark_failed_batch(&mut failed_files, &batch_targets);
            let err_bytes = stderr_handle
                .take()
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            let err_text = String::from_utf8_lossy(&err_bytes);
            return Err(format!(
                "failed sending work to {worker_label}: {e}{}",
                format_stderr_suffix(&err_text)
            ));
        }

        let done_line = match recv_done_line(
            &line_rx,
            &mut child,
            &worker_label,
            cancel,
            abort,
            ctx.progress,
        ) {
            Ok(ProtocolRead::Line(line)) => line,
            Ok(ProtocolRead::Aborted) => {
                mark_failed_batch(&mut failed_files, &batch_targets);
                aborted = true;
                break;
            }
            Ok(ProtocolRead::Eof) => {
                child.wait();
                mark_failed_batch(&mut failed_files, &batch_targets);
                let err_bytes = stderr_handle
                    .take()
                    .and_then(|h| h.join().ok())
                    .unwrap_or_default();
                let err_text = String::from_utf8_lossy(&err_bytes);
                return Err(format!(
                    "{worker_label} crashed while running `{}`{}",
                    format_batch_label(&batch_targets),
                    format_stderr_suffix(&err_text)
                ));
            }
            Err(e) => {
                mark_failed_batch(&mut failed_files, &batch_targets);
                return Err(e);
            }
        };

        let Some(done) = parse_done_line(&done_line) else {
            child.kill_and_wait();
            mark_failed_batch(&mut failed_files, &batch_targets);
            return Err(format!(
                "malformed protocol response from {worker_label}: {:?}",
                done_line.trim()
            ));
        };

        if done.stream_ended {
            stream_started = false;
        }
        if let Some(cov_file) = unit_cov_file {
            coverage_files.push(cov_file);
        }
        completed_units += batch_unit_count;
        let unit_outcome = RunOutcome::from_pytest_exit(done.exit_code);
        let unit_collection_error = done.exit_code == 2;
        if unit_collection_error {
            has_collection_error = true;
        }
        unit_outcomes.push(unit_outcome);

        let batch_stdout = read_worker_output(&out_path, done.out_bytes);
        if let Some(ref out_str) = batch_stdout {
            append_output(&mut combined_stdout, out_str);
        }
        if let Some(err_str) = read_worker_output(&err_path, done.err_bytes) {
            append_output(&mut combined_stderr, &err_str);
        }

        let had_plugin_payload = done.counts.is_some();
        let batch_counts = if let Some(counts) = done.counts {
            counts
        } else if let Some(ref out_str) = batch_stdout {
            parse_pytest_summary_counts(out_str)
        } else {
            TestCounts::default()
        };
        total_counts.merge(&batch_counts);
        invalidated_param_bases.extend(done.invalidated_param_bases);
        if let Some(p) = ctx.progress {
            p.worker_finish_task(
                &worker_label,
                batch_unit_count,
                LiveCounts::from_test_counts(&batch_counts),
            );
        }

        let batch_complete = exit_code_has_complete_timings(done.exit_code, config.fail_fast);
        if !batch_complete {
            mark_failed_batch(&mut failed_files, &batch_targets);
        } else if config.record_timings && unit_outcome != RunOutcome::NoTests {
            let need_overhead = current_seq > 0 && batch_new_imports.is_empty();
            if had_plugin_payload && (need_overhead || enable_cold_calibration) {
                let (testcase_sum, matched) =
                    sum_matching_file_durations(&batch_targets, &done.file_durations);
                if matched {
                    if let Ok(mut guard) = queue.lock() {
                        if need_overhead {
                            let warm_overhead = (done.elapsed_secs - testcase_sum).max(0.0);
                            guard.record_batch_overhead(warm_overhead);
                        }
                        if enable_cold_calibration {
                            guard.record_cold_duration_sample(
                                batch_is_pure,
                                batch_estimated_sum,
                                testcase_sum,
                            );
                        }
                    }
                }
            }
            record_filtered_durations(
                &batch_targets,
                done.file_durations,
                done.test_durations,
                done.param_durations,
                &mut file_durations,
                &mut test_durations,
                &mut param_durations,
            );
            if had_plugin_payload {
                let adjusted_collect_secs = extract_clean_file_collect_durations(
                    &batch_targets,
                    &done.mod_collect_durations,
                    ctx.affinity_by_file,
                    Some(&warmed_imports),
                    done.collection_secs,
                    &mut file_collect_durations,
                );
                collection_samples.push(CollectionSample {
                    imports: batch_new_imports.clone(),
                    secs: adjusted_collect_secs,
                });
            }
        }
        // Keep sys.modules warmth across batches even if a test failed after collection.
        for imp in batch_new_imports {
            warmed_imports.insert(imp);
        }

        if let Some(unit_junit_path) = unit_junit_path {
            if let Ok(xml) = fs::read_to_string(&unit_junit_path) {
                junit_xmls.push(xml);
                let _ = fs::remove_file(&unit_junit_path);
            }
        }

        let should_abort = should_abort_for_outcome(
            unit_outcome,
            unit_collection_error,
            config.fail_fast,
            config.continue_on_collection_errors,
        );
        if should_abort || done.worker_error {
            if should_abort {
                abort.store(true, Ordering::SeqCst);
            }
            if done.worker_error {
                worker_errored = true;
            }
            if stream_started {
                if let Ok(Some((fin_out, fin_err))) = finish_stream_session(
                    &mut stdin,
                    &line_rx,
                    &mut child,
                    &worker_label,
                    &out_path,
                    &err_path,
                    cancel,
                    &std::sync::atomic::AtomicBool::new(false),
                ) {
                    if let Some(ref out_str) = fin_out {
                        append_output(&mut combined_stdout, out_str);
                    }
                    if let Some(ref err_str) = fin_err {
                        append_output(&mut combined_stderr, err_str);
                    }
                }
                if let Some(ref junit_path) = stream_junit_path {
                    if let Ok(xml) = fs::read_to_string(junit_path) {
                        junit_xmls.push(xml);
                        let _ = fs::remove_file(junit_path);
                    }
                }
                if let Some(cov_file) = stream_cov_file {
                    coverage_files.push(cov_file);
                }
            } else {
                let _ = writeln!(stdin, r#"{{"cmd":"shutdown"}}"#);
                let _ = stdin.flush();
            }
            drop(stdin);
            child.wait();
            if let Some(handle) = stderr_handle.take() {
                let _ = handle.join();
            }
            break;
        }
    }

    if serial_worker.is_none() {
        let _ = fs::remove_file(&out_path);
        let _ = fs::remove_file(&err_path);
    }

    if completed_units == 0 {
        if let Some(worker) = serial_worker {
            worker.shutdown();
        }
        return Ok(WorkerRunOutcome {
            shard: None,
            failed_files,
            serial_worker: None,
        });
    }

    let elapsed = spawn_start.elapsed();
    let outcome = RunOutcome::aggregate(&unit_outcomes);
    if aborted {
        file_durations.clear();
        file_collect_durations.clear();
        test_durations.clear();
        param_durations.clear();
        collection_samples.clear();
    }
    let worker_startups =
        if !aborted && !worker_errored && failed_files.is_empty() && outcome != RunOutcome::NoTests
        {
            vec![startup_secs]
        } else {
            Vec::new()
        };
    let unit_word = if completed_units == 1 {
        "unit"
    } else {
        "units"
    };
    let label = if aborted {
        format!("worker-{worker_id} ({completed_units} {unit_word}, aborted)")
    } else {
        format!("worker-{worker_id} ({completed_units} {unit_word})")
    };

    Ok(WorkerRunOutcome {
        shard: Some(ShardResult {
            label,
            outcome,
            elapsed,
            stdout: combined_stdout,
            stderr: combined_stderr,
            counts: total_counts,
            aborted,
            collection_error: has_collection_error,
            incomplete_timings: aborted || has_collection_error || worker_errored,
            file_durations,
            file_collect_durations,
            test_durations,
            param_durations,
            invalidated_param_bases,
            worker_startups,
            startup_overheads: Vec::new(),
            collection_samples,
            junit_xmls,
            coverage_files,
        }),
        failed_files,
        serial_worker,
    })
}
