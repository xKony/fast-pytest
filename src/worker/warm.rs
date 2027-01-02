use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::OsString;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use crate::cache::{target_file_key, CollectionSample};
use crate::discovery::available_cores;
use crate::pool_daemon;
use crate::process::{append_output, ManagedChild};
use crate::progress::LiveCounts;
use crate::reports::{parse_pytest_summary_counts, TestCounts};
use crate::runner::{
    config_has_user_junitxml_with_extra, exit_code_has_complete_timings, should_abort_for_outcome,
    RunContext, RunOutcome, ShardResult,
};

use super::command::{
    apply_explicit_files_env, apply_thread_pool_caps, compute_thread_pool_env_updates,
    PythonWorkerCmd,
};
use super::protocol::{
    encode_run_batch_request, encode_run_request, format_batch_label, format_stderr_suffix,
    parse_done_line, parse_session_done_line, read_worker_output, recv_done_line,
    recv_protocol_line, ProtocolRead, WorkerChild,
};
use super::{extract_clean_file_collect_durations, record_filtered_durations, WorkerScript};

/// Handle to a live warm Python worker retained after parallel work drains so the serial
/// lane can run without spawning a cold Python + pytest process.
pub(crate) struct WarmWorker {
    pub(super) worker_id: usize,
    pub(super) child: WorkerChild,
    pub(super) stdin: Box<dyn Write + Send>,
    pub(super) line_rx: mpsc::Receiver<std::io::Result<String>>,
    pub(super) stderr_handle: Option<thread::JoinHandle<Vec<u8>>>,
    pub(super) out_path: PathBuf,
    pub(super) err_path: PathBuf,
    pub(super) extra_pytest_args: Vec<String>,
    pub(super) warmed_imports: HashSet<String>,
    pub(super) in_stream_session: bool,
    pub(super) stream_junit_path: Option<PathBuf>,
    pub(super) stream_cov_file: Option<PathBuf>,
    pub(super) initial_env: Vec<(String, String)>,
    pub(super) sync_env: bool,
}

impl WarmWorker {
    /// Gracefully shut down the warm worker process and clean up its scratch files.
    pub(crate) fn shutdown(mut self) {
        let cmd = if self.in_stream_session {
            r#"{"cmd":"finish"}"#
        } else {
            r#"{"cmd":"shutdown"}"#
        };
        let _ = writeln!(self.stdin, "{cmd}");
        let _ = self.stdin.flush();
        drop(self.stdin);
        self.child.wait();
        if let Some(handle) = self.stderr_handle.take() {
            let _ = handle.join();
        }
        let _ = fs::remove_file(&self.out_path);
        let _ = fs::remove_file(&self.err_path);
        if let Some(ref junit_path) = self.stream_junit_path {
            let _ = fs::remove_file(junit_path);
        }
    }

    /// Execute the serial lane on this already-warm worker process, updating shard env vars
    /// to `PYTEST_SHARD_ID=serial` / `PYTEST_SHARD_COUNT=1`, then shut the worker down.
    pub(crate) fn run_serial(
        mut self,
        files: &[String],
        serial_affinity_imports: &[String],
        junit_path: &Path,
        ctx: &RunContext<'_>,
    ) -> Result<ShardResult, String> {
        let config = ctx.config;
        let worker_label = format!("serial (warm worker-{})", self.worker_id);

        if ctx.cancel.load(Ordering::SeqCst) {
            self.kill_and_cleanup();
            return Err("interrupted by signal".to_string());
        }
        if ctx.abort.load(Ordering::SeqCst) {
            self.shutdown();
            return Ok(empty_aborted_shard_result("serial".to_string()));
        }

        let start = Instant::now();
        let cov_file = if self.in_stream_session {
            self.stream_cov_file.clone()
        } else {
            config
                .coverage
                .as_ref()
                .map(|_| ctx.temp_dir.join("coverage-serial-0"))
        };
        let env_overrides = [("PYTEST_SHARD_ID", "serial"), ("PYTEST_SHARD_COUNT", "1")];
        let mut exec = match self.run_single_request(
            &worker_label,
            files,
            junit_path,
            cov_file.as_deref(),
            &env_overrides,
            ctx,
        )? {
            Some(exec) => exec,
            None => {
                self.cleanup_after_exit();
                return Ok(empty_aborted_shard_result("serial".to_string()));
            }
        };

        if self.in_stream_session {
            if let Ok(Some((fin_out, fin_err))) = finish_stream_session(
                &mut self.stdin,
                &self.line_rx,
                &mut self.child,
                &worker_label,
                &self.out_path,
                &self.err_path,
                ctx.cancel,
                &std::sync::atomic::AtomicBool::new(false),
            ) {
                if let Some(ref out_str) = fin_out {
                    append_output(&mut exec.stdout, out_str);
                }
                if let Some(ref err_str) = fin_err {
                    append_output(&mut exec.stderr, err_str);
                }
            }
            if let Some(stream_junit) = self.stream_junit_path.take() {
                if let Ok(xml) = fs::read_to_string(&stream_junit) {
                    exec.junit_xmls.push(xml);
                    let _ = fs::remove_file(&stream_junit);
                }
            }
            self.in_stream_session = false;
        }

        let mut collection_samples = Vec::new();
        let mut file_collect_durations = BTreeMap::new();
        if !exec.incomplete_timings
            && exec.outcome != RunOutcome::NoTests
            && config.record_timings
            && exec.had_plugin_payload
        {
            let mut new_imports: Vec<String> = serial_affinity_imports
                .iter()
                .filter(|imp| !self.warmed_imports.contains(imp.as_str()))
                .cloned()
                .collect();
            new_imports.sort_unstable();
            new_imports.dedup();
            let adjusted_collect_secs = extract_clean_file_collect_durations(
                files,
                &exec.mod_collect_durations,
                ctx.affinity_by_file,
                Some(&self.warmed_imports),
                exec.collection_secs,
                &mut file_collect_durations,
            );
            collection_samples.push(CollectionSample {
                imports: new_imports,
                secs: adjusted_collect_secs,
            });
        }

        let elapsed = start.elapsed();
        if let Some(p) = ctx.progress {
            p.worker_finish_task(&worker_label, 0, LiveCounts::from_test_counts(&exec.counts));
        }
        self.shutdown();

        Ok(ShardResult {
            label: "serial".to_string(),
            outcome: exec.outcome,
            elapsed,
            stdout: exec.stdout,
            stderr: exec.stderr,
            counts: exec.counts,
            aborted: false,
            collection_error: exec.collection_error,
            incomplete_timings: exec.incomplete_timings,
            file_durations: exec.file_durations,
            file_collect_durations,
            test_durations: exec.test_durations,
            param_durations: exec.param_durations,
            invalidated_param_bases: exec.invalidated_param_bases,
            worker_startups: Vec::new(),
            startup_overheads: Vec::new(),
            collection_samples,
            junit_xmls: exec.junit_xmls,
            coverage_files: cov_file.into_iter().collect(),
        })
    }

    fn run_single_request(
        &mut self,
        worker_label: &str,
        targets: &[String],
        junit_path: &Path,
        cov_file: Option<&Path>,
        env_overrides: &[(&str, &str)],
        ctx: &RunContext<'_>,
    ) -> Result<Option<BatchExecResult>, String> {
        let config = ctx.config;
        let inject_junit = !self.in_stream_session
            && config.junit_output.is_some()
            && !config_has_user_junitxml_with_extra(config, &self.extra_pytest_args);

        let req_line = if self.in_stream_session {
            encode_run_batch_request(
                targets,
                &self.out_path,
                &self.err_path,
                config.record_timings,
                env_overrides,
            )
        } else {
            let mut pytest_args = Vec::with_capacity(
                self.extra_pytest_args.len() + config.extra_args.len() + targets.len() + 1,
            );
            pytest_args.extend(self.extra_pytest_args.iter().cloned());
            if inject_junit {
                pytest_args.push(format!("--junitxml={}", junit_path.display()));
            }
            pytest_args.extend(config.extra_args.iter().cloned());
            pytest_args.extend(targets.iter().cloned());

            let sync_env = std::mem::take(&mut self.sync_env);
            encode_run_request(
                &pytest_args,
                &self.out_path,
                &self.err_path,
                cov_file,
                config.record_timings,
                env_overrides,
                sync_env,
            )
        };

        if let Some(p) = ctx.progress {
            p.worker_start_task(worker_label, &format_batch_label(targets));
        }
        if let Err(e) = writeln!(self.stdin, "{req_line}").and_then(|()| self.stdin.flush()) {
            self.child.kill_and_wait();
            let err_bytes = self
                .stderr_handle
                .take()
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            let _ = fs::remove_file(&self.out_path);
            let _ = fs::remove_file(&self.err_path);
            let err_text = String::from_utf8_lossy(&err_bytes);
            return Err(format!(
                "failed sending work to {worker_label}: {e}{}",
                format_stderr_suffix(&err_text)
            ));
        }

        let done_line = match recv_done_line(
            &self.line_rx,
            &mut self.child,
            worker_label,
            ctx.cancel,
            ctx.abort,
            ctx.progress,
        ) {
            Ok(ProtocolRead::Line(line)) => line,
            Ok(ProtocolRead::Aborted) => return Ok(None),
            Ok(ProtocolRead::Eof) => {
                self.child.wait();
                let err_bytes = self
                    .stderr_handle
                    .take()
                    .and_then(|h| h.join().ok())
                    .unwrap_or_default();
                let _ = fs::remove_file(&self.out_path);
                let _ = fs::remove_file(&self.err_path);
                let err_text = String::from_utf8_lossy(&err_bytes);
                return Err(format!(
                    "{worker_label} crashed while running `{}`{}",
                    format_batch_label(targets),
                    format_stderr_suffix(&err_text)
                ));
            }
            Err(e) => {
                self.cleanup_after_exit();
                return Err(e);
            }
        };

        let Some(done) = parse_done_line(&done_line) else {
            self.kill_and_cleanup();
            return Err(format!(
                "malformed protocol response from {worker_label}: {:?}",
                done_line.trim()
            ));
        };

        if done.stream_ended {
            self.in_stream_session = false;
        }
        let outcome = RunOutcome::from_pytest_exit(done.exit_code);
        let mut combined_stdout = String::new();
        let mut combined_stderr = String::new();
        let batch_stdout = read_worker_output(&self.out_path, done.out_bytes);
        if let Some(ref out_str) = batch_stdout {
            append_output(&mut combined_stdout, out_str);
        }
        if let Some(err_str) = read_worker_output(&self.err_path, done.err_bytes) {
            append_output(&mut combined_stderr, &err_str);
        }

        let mut total_counts = TestCounts::default();
        let had_plugin_payload = done.counts.is_some();
        if let Some(counts) = done.counts {
            total_counts.merge(&counts);
        } else if let Some(ref out_str) = batch_stdout {
            total_counts.merge(&parse_pytest_summary_counts(out_str));
        }

        let batch_complete = exit_code_has_complete_timings(done.exit_code, config.fail_fast);
        let mut file_durations = BTreeMap::new();
        let mut test_durations = BTreeMap::new();
        let mut param_durations = BTreeMap::new();
        let invalidated_param_bases = done.invalidated_param_bases;
        if batch_complete && outcome != RunOutcome::NoTests && config.record_timings {
            record_filtered_durations(
                targets,
                done.file_durations,
                done.test_durations,
                done.param_durations,
                &mut file_durations,
                &mut test_durations,
                &mut param_durations,
            );
        }

        let mut junit_xmls = Vec::new();
        if inject_junit {
            if let Ok(xml) = fs::read_to_string(junit_path) {
                junit_xmls.push(xml);
                let _ = fs::remove_file(junit_path);
            }
        }

        Ok(Some(BatchExecResult {
            outcome,
            collection_error: done.exit_code == 2,
            incomplete_timings: !batch_complete,
            stdout: combined_stdout,
            stderr: combined_stderr,
            counts: total_counts,
            had_plugin_payload,
            collection_secs: done.collection_secs,
            file_durations,
            mod_collect_durations: done.mod_collect_durations,
            test_durations,
            param_durations,
            invalidated_param_bases,
            junit_xmls,
        }))
    }

    fn kill_and_cleanup(&mut self) {
        self.child.kill_and_wait();
        self.cleanup_after_exit();
    }

    fn cleanup_after_exit(&mut self) {
        if let Some(handle) = self.stderr_handle.take() {
            let _ = handle.join();
        }
        let _ = fs::remove_file(&self.out_path);
        let _ = fs::remove_file(&self.err_path);
    }
}

struct BatchExecResult {
    outcome: RunOutcome,
    collection_error: bool,
    incomplete_timings: bool,
    stdout: String,
    stderr: String,
    counts: TestCounts,
    had_plugin_payload: bool,
    collection_secs: f64,
    file_durations: BTreeMap<String, f64>,
    mod_collect_durations: BTreeMap<String, f64>,
    test_durations: BTreeMap<String, f64>,
    param_durations: BTreeMap<String, f64>,
    invalidated_param_bases: BTreeSet<String>,
    junit_xmls: Vec<String>,
}

fn empty_aborted_shard_result(label: String) -> ShardResult {
    ShardResult {
        label,
        outcome: RunOutcome::Passed,
        elapsed: Duration::ZERO,
        stdout: String::new(),
        stderr: String::new(),
        counts: TestCounts::default(),
        aborted: true,
        collection_error: false,
        incomplete_timings: true,
        file_durations: BTreeMap::new(),
        file_collect_durations: BTreeMap::new(),
        test_durations: BTreeMap::new(),
        param_durations: BTreeMap::new(),
        invalidated_param_bases: BTreeSet::new(),
        worker_startups: Vec::new(),
        startup_overheads: Vec::new(),
        collection_samples: Vec::new(),
        junit_xmls: Vec::new(),
        coverage_files: Vec::new(),
    }
}

fn set_env_entry(env_entries: &mut Vec<(String, String)>, key: &str, value: String) {
    let matches = |existing: &str| {
        if cfg!(windows) {
            existing.eq_ignore_ascii_case(key)
        } else {
            existing == key
        }
    };
    if let Some((_, slot)) = env_entries.iter_mut().find(|(k, _)| matches(k)) {
        *slot = value;
    } else {
        env_entries.push((key.to_string(), value));
    }
}

/// Build the full caller environment snapshot sent to a pooled standby worker so
/// set, overridden, and unset env vars match direct spawning (#184).
///
/// Returns `None` when any caller environment key or value is not valid Unicode so the
/// caller falls back to direct spawning without panicking or dropping variables (#205).
fn build_pooled_worker_env_from_iter<I>(
    vars: I,
    worker_id: usize,
    worker_count: usize,
    config: &crate::runner::RunConfig,
    param_guards_path: Option<&Path>,
) -> Option<Vec<(String, String)>>
where
    I: IntoIterator<Item = (OsString, OsString)>,
{
    let mut env_entries: Vec<(String, String)> = Vec::new();
    for (k, v) in vars {
        let key = k.into_string().ok()?;
        let val = v.into_string().ok()?;
        env_entries.push((key, val));
    }
    set_env_entry(&mut env_entries, "PYTEST_SHARD_ID", worker_id.to_string());
    set_env_entry(
        &mut env_entries,
        "PYTEST_SHARD_COUNT",
        worker_count.to_string(),
    );
    set_env_entry(&mut env_entries, "PYTHONUTF8", "1".to_string());
    for (k, v) in compute_thread_pool_env_updates(
        config.threads_per_worker,
        worker_count,
        available_cores(),
        |var| matches!(std::env::var_os(var), Some(val) if !val.is_empty()),
    ) {
        set_env_entry(&mut env_entries, k, v);
    }
    if let Some(addopts) = &config.pytest_addopts_env {
        set_env_entry(&mut env_entries, "PYTEST_ADDOPTS", addopts.clone());
    }
    if let Some(guards_path) = param_guards_path {
        set_env_entry(
            &mut env_entries,
            "FAST_PYTEST_PARAM_GUARDS",
            guards_path.to_string_lossy().into_owned(),
        );
    }
    Some(env_entries)
}

fn build_pooled_worker_env(
    worker_id: usize,
    worker_count: usize,
    config: &crate::runner::RunConfig,
    param_guards_path: Option<&Path>,
) -> Option<Vec<(String, String)>> {
    build_pooled_worker_env_from_iter(
        std::env::vars_os(),
        worker_id,
        worker_count,
        config,
        param_guards_path,
    )
}

pub(super) fn spawn_warm_worker(
    worker_id: usize,
    worker_count: usize,
    worker_label: &str,
    file_prefix: &str,
    python_cmd: &PythonWorkerCmd,
    worker_script: &WorkerScript,
    ctx: &RunContext<'_>,
) -> Result<Option<(Box<WarmWorker>, f64)>, String> {
    let config = ctx.config;
    let cancel = ctx.cancel;
    let abort = ctx.abort;
    let out_path = ctx.temp_dir.join(format!("out-{file_prefix}.txt"));
    let err_path = ctx.temp_dir.join(format!("err-{file_prefix}.txt"));

    if config.use_pool && config.explicit_files.is_empty() {
        if let Some(initial_env) =
            build_pooled_worker_env(worker_id, worker_count, config, ctx.param_guards_path)
        {
            let pool_start = Instant::now();
            if let Some(stream) =
                pool_daemon::acquire_standby_worker(&config.root, python_cmd, worker_count)
            {
                if let Ok(read_stream) = stream.try_clone() {
                    let (line_tx, line_rx) = mpsc::channel::<std::io::Result<String>>();
                    let _stdout_reader = thread::spawn(move || {
                        let mut reader = BufReader::new(read_stream);
                        loop {
                            let mut line = String::new();
                            match reader.read_line(&mut line) {
                                Ok(0) => break,
                                Ok(_) => {
                                    if line_tx.send(Ok(line)).is_err() {
                                        break;
                                    }
                                }
                                Err(e) => {
                                    let _ = line_tx.send(Err(e));
                                    break;
                                }
                            }
                        }
                    });
                    let child = match stream.try_clone() {
                        Ok(ctrl) => WorkerChild::Pooled(ctrl),
                        Err(_) => {
                            return Err(format!(
                                "failed to clone pooled socket for {worker_label}"
                            ));
                        }
                    };
                    if let Some(p) = ctx.progress {
                        p.worker_ready();
                    }
                    return Ok(Some((
                        Box::new(WarmWorker {
                            worker_id,
                            child,
                            stdin: Box::new(stream),
                            line_rx,
                            stderr_handle: None,
                            out_path,
                            err_path,
                            extra_pytest_args: python_cmd.extra_pytest_args.clone(),
                            warmed_imports: HashSet::new(),
                            in_stream_session: false,
                            stream_junit_path: None,
                            stream_cov_file: None,
                            initial_env,
                            sync_env: true,
                        }),
                        pool_start.elapsed().as_secs_f64(),
                    )));
                }
            }
        }
    }

    let spawn_start = Instant::now();
    let mut cmd = Command::new(&python_cmd.program);
    cmd.args(&python_cmd.prefix_args);
    worker_script.apply_to_command(&mut cmd);
    cmd.current_dir(&config.root);
    cmd.env("PYTEST_SHARD_ID", worker_id.to_string());
    cmd.env("PYTEST_SHARD_COUNT", worker_count.to_string());
    cmd.env("PYTHONUTF8", "1");
    apply_thread_pool_caps(
        &mut cmd,
        worker_count,
        available_cores(),
        config.threads_per_worker,
    );
    if let Some(addopts) = &config.pytest_addopts_env {
        cmd.env("PYTEST_ADDOPTS", addopts);
    }
    apply_explicit_files_env(&mut cmd, &config.explicit_files);
    if let Some(guards_path) = ctx.param_guards_path {
        cmd.env("FAST_PYTEST_PARAM_GUARDS", guards_path);
    }
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = ManagedChild::spawn(&mut cmd, worker_label, &python_cmd.program)?;

    let stdin = child
        .take_stdin()
        .ok_or_else(|| format!("failed to open stdin pipe for {worker_label}"))?;
    let stdout = child
        .take_stdout()
        .ok_or_else(|| format!("failed to open stdout pipe for {worker_label}"))?;
    let mut stderr = child.take_stderr();

    let (line_tx, line_rx) = mpsc::channel::<std::io::Result<String>>();
    let _stdout_reader = thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    if line_tx.send(Ok(line)).is_err() {
                        break;
                    }
                }
                Err(e) => {
                    let _ = line_tx.send(Err(e));
                    break;
                }
            }
        }
    });

    let mut stderr_handle = Some(thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut pipe) = stderr {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    }));

    let mut child = WorkerChild::Direct(child);
    // Wait for READY signal from the warm worker.
    match recv_protocol_line(&line_rx, &mut child, worker_label, cancel, abort)? {
        ProtocolRead::Line(line) if line.trim() == "READY" => {}
        ProtocolRead::Aborted => {
            if let Some(handle) = stderr_handle.take() {
                let _ = handle.join();
            }
            return Ok(None);
        }
        ProtocolRead::Line(other) => {
            child.kill_and_wait();
            let err_bytes = stderr_handle
                .take()
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            let err_text = String::from_utf8_lossy(&err_bytes);
            return Err(format!(
                "unexpected handshake from {worker_label}: {:?}{}",
                other.trim(),
                format_stderr_suffix(&err_text)
            ));
        }
        ProtocolRead::Eof => {
            child.wait();
            let err_bytes = stderr_handle
                .take()
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            let err_text = String::from_utf8_lossy(&err_bytes);
            return Err(format!(
                "{worker_label} exited before becoming ready{}",
                format_stderr_suffix(&err_text)
            ));
        }
    }

    let startup_secs = spawn_start.elapsed().as_secs_f64();
    if let Some(p) = ctx.progress {
        p.worker_ready();
    }
    Ok(Some((
        Box::new(WarmWorker {
            worker_id,
            child,
            stdin: Box::new(stdin),
            line_rx,
            stderr_handle,
            out_path,
            err_path,
            extra_pytest_args: python_cmd.extra_pytest_args.clone(),
            warmed_imports: HashSet::new(),
            in_stream_session: false,
            stream_junit_path: None,
            stream_cov_file: None,
            initial_env: Vec::new(),
            sync_env: false,
        }),
        startup_secs,
    )))
}

pub(super) type StreamFinishOutput = (Option<String>, Option<String>);

/// Ask a streaming worker to exit its `pytest_runtestloop`, run `pytest_sessionfinish`,
/// and capture any trailing stdout/stderr (failure tracebacks, warnings, summary).
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_stream_session(
    stdin: &mut dyn Write,
    line_rx: &mpsc::Receiver<std::io::Result<String>>,
    child: &mut WorkerChild,
    worker_label: &str,
    out_path: &Path,
    err_path: &Path,
    cancel: &std::sync::atomic::AtomicBool,
    abort: &std::sync::atomic::AtomicBool,
) -> Result<Option<StreamFinishOutput>, String> {
    if writeln!(stdin, r#"{{"cmd":"finish"}}"#)
        .and_then(|()| stdin.flush())
        .is_err()
    {
        return Ok(None);
    }
    match recv_protocol_line(line_rx, child, worker_label, cancel, abort)? {
        ProtocolRead::Line(line) => {
            if let Some(fin) = parse_session_done_line(&line) {
                let out_str = read_worker_output(out_path, fin.out_bytes);
                let err_str = read_worker_output(err_path, fin.err_bytes);
                Ok(Some((out_str, err_str)))
            } else {
                Ok(None)
            }
        }
        ProtocolRead::Aborted | ProtocolRead::Eof => Ok(None),
    }
}

fn collect_batch_affinity_imports(
    targets: &[String],
    affinity_by_file: Option<&HashMap<&str, &[String]>>,
) -> (Vec<String>, bool) {
    let Some(affinity_map) = affinity_by_file else {
        return (Vec::new(), false);
    };
    let mut imports = Vec::new();
    let mut all_known = !targets.is_empty();
    for target in targets {
        if let Some(&imps) = affinity_map.get(target_file_key(target)) {
            imports.extend(imps.iter().cloned());
        } else {
            all_known = false;
        }
    }
    imports.sort_unstable();
    imports.dedup();
    (imports, all_known)
}

/// Run a single static shard inside a persistent warm Python worker process so the
/// process can be retained and reused for the serial lane after sibling shards finish.
pub(crate) fn run_static_bucket_warm(
    bucket_id: usize,
    total_shards: usize,
    files: &[String],
    junit_path: &Path,
    python_cmd: &PythonWorkerCmd,
    worker_script: &WorkerScript,
    ctx: &RunContext<'_>,
) -> Result<(ShardResult, Option<WarmWorker>), String> {
    let label = format!("shard-{bucket_id}");
    if ctx.cancel.load(Ordering::SeqCst) {
        return Err("interrupted by signal".to_string());
    }
    if ctx.abort.load(Ordering::SeqCst) {
        return Ok((empty_aborted_shard_result(label), None));
    }

    let spawn_start = Instant::now();
    let Some((mut worker, startup_secs)) = spawn_warm_worker(
        bucket_id,
        total_shards,
        &label,
        &format!("static-{bucket_id}"),
        python_cmd,
        worker_script,
        ctx,
    )?
    else {
        return Ok((empty_aborted_shard_result(label), None));
    };

    if ctx.cancel.load(Ordering::SeqCst) {
        worker.kill_and_cleanup();
        return Err("interrupted by signal".to_string());
    }
    if ctx.abort.load(Ordering::SeqCst) {
        worker.shutdown();
        return Ok((empty_aborted_shard_result(label), None));
    }

    let cov_file = ctx
        .config
        .coverage
        .as_ref()
        .map(|_| ctx.temp_dir.join(format!("coverage-{bucket_id}-0")));
    let env_owned = std::mem::take(&mut worker.initial_env);
    let env_refs: Vec<(&str, &str)> = env_owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let exec = match worker.run_single_request(
        &label,
        files,
        junit_path,
        cov_file.as_deref(),
        &env_refs,
        ctx,
    )? {
        Some(exec) => exec,
        None => {
            worker.cleanup_after_exit();
            return Ok((empty_aborted_shard_result(label), None));
        }
    };

    let (bucket_imports, all_known) = collect_batch_affinity_imports(files, ctx.affinity_by_file);
    let mut collection_samples = Vec::new();
    let mut file_collect_durations = BTreeMap::new();
    if !exec.incomplete_timings
        && exec.outcome != RunOutcome::NoTests
        && ctx.config.record_timings
        && exec.had_plugin_payload
        && all_known
    {
        let adjusted_collect_secs = extract_clean_file_collect_durations(
            files,
            &exec.mod_collect_durations,
            ctx.affinity_by_file,
            None,
            exec.collection_secs,
            &mut file_collect_durations,
        );
        collection_samples.push(CollectionSample {
            imports: bucket_imports.clone(),
            secs: adjusted_collect_secs,
        });
    }
    // Keep sys.modules warmth across the subsequent serial run even if a test failed.
    for imp in bucket_imports {
        worker.warmed_imports.insert(imp);
    }

    let worker_startups = if !exec.incomplete_timings && exec.outcome != RunOutcome::NoTests {
        vec![startup_secs]
    } else {
        Vec::new()
    };
    if let Some(p) = ctx.progress {
        p.worker_finish_task(&label, 1, LiveCounts::from_test_counts(&exec.counts));
    }

    let retain_worker = if should_abort_for_outcome(
        exec.outcome,
        exec.collection_error,
        ctx.config.fail_fast,
        ctx.config.continue_on_collection_errors,
    ) {
        ctx.abort.store(true, Ordering::SeqCst);
        false
    } else {
        !ctx.abort.load(Ordering::SeqCst)
    };
    let retained = if retain_worker {
        Some(*worker)
    } else {
        worker.shutdown();
        None
    };

    Ok((
        ShardResult {
            label,
            outcome: exec.outcome,
            elapsed: spawn_start.elapsed(),
            stdout: exec.stdout,
            stderr: exec.stderr,
            counts: exec.counts,
            aborted: false,
            collection_error: exec.collection_error,
            incomplete_timings: exec.incomplete_timings,
            file_durations: exec.file_durations,
            file_collect_durations,
            test_durations: exec.test_durations,
            param_durations: exec.param_durations,
            invalidated_param_bases: exec.invalidated_param_bases,
            worker_startups,
            startup_overheads: Vec::new(),
            collection_samples,
            junit_xmls: exec.junit_xmls,
            coverage_files: cov_file.into_iter().collect(),
        },
        retained,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_env_entry_should_replace_existing_key_without_duplicating() {
        let mut entries = vec![
            ("FOO".to_string(), "old".to_string()),
            ("BAR".to_string(), "keep".to_string()),
        ];
        set_env_entry(&mut entries, "FOO", "new".to_string());
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0], ("FOO".to_string(), "new".to_string()));
        set_env_entry(&mut entries, "BAZ", "added".to_string());
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[2], ("BAZ".to_string(), "added".to_string()));
    }

    #[test]
    fn build_pooled_worker_env_should_return_none_on_non_unicode_env() {
        let cfg = crate::runner::RunConfig {
            root: PathBuf::from("."),
            pytest_cmd: crate::runner::PytestCmd::new("pytest", Vec::new()),
            extra_args: Vec::new(),
            record_timings: false,
            junit_output: None,
            coverage: None,
            fail_fast: false,
            continue_on_collection_errors: false,
            scheduler: crate::scheduler::SchedulerMode::Dynamic,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
            threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
            use_pool: true,
        };
        let valid = vec![(OsString::from("GOOD"), OsString::from("value"))];
        let built = build_pooled_worker_env_from_iter(valid, 0, 2, &cfg, None);
        assert!(built.is_some());

        #[cfg(windows)]
        let bad_val = {
            use std::os::windows::ffi::OsStringExt;
            OsString::from_wide(&[0xD800])
        };
        #[cfg(unix)]
        let bad_val = {
            use std::os::unix::ffi::OsStringExt;
            OsString::from_vec(vec![0xff])
        };
        #[cfg(any(windows, unix))]
        {
            let invalid = vec![(OsString::from("BAD"), bad_val)];
            assert!(
                build_pooled_worker_env_from_iter(invalid, 0, 2, &cfg, None).is_none(),
                "non-Unicode env value must fall back to direct spawn instead of panicking"
            );
        }
    }
}
