use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::cache::{parse_junit_durations, target_file_key, TimingCache};
use crate::planner::{Bucket, ExecutionPlan};
use crate::reports::{
    finalize_coverage, parse_pytest_summary_counts, write_merged_junit_xml, CoverageConfig,
    TestCounts,
};
use crate::scheduler::SchedulerMode;
use crate::worker::{resolve_python_worker_cmd, run_dynamic_pool};

static CANCELLED: AtomicBool = AtomicBool::new(false);

/// Returns true if an interrupt/termination signal (`SIGINT`/`SIGTERM`/`Ctrl+C`) has been received.
pub fn is_cancelled() -> bool {
    CANCELLED.load(Ordering::SeqCst)
}

#[cfg(windows)]
mod signal_handler {
    use super::CANCELLED;
    use std::sync::atomic::Ordering;
    use std::sync::Once;

    extern "system" {
        fn SetConsoleCtrlHandler(
            handler: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }

    unsafe extern "system" fn handler(_ctrl_type: u32) -> i32 {
        if CANCELLED.swap(true, Ordering::SeqCst) {
            // Second interrupt: fall through to the OS default handler for immediate exit.
            0
        } else {
            1
        }
    }

    pub fn install() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| unsafe {
            SetConsoleCtrlHandler(Some(handler), 1);
        });
    }
}

#[cfg(unix)]
mod signal_handler {
    use super::CANCELLED;
    use std::sync::atomic::Ordering;
    use std::sync::Once;

    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    const SIG_DFL: usize = 0;

    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
        fn raise(sig: i32) -> i32;
    }

    extern "C" fn handler(sig: i32) {
        if CANCELLED.swap(true, Ordering::SeqCst) {
            // Second interrupt: restore default disposition and re-raise for immediate exit.
            unsafe {
                signal(sig, SIG_DFL);
                raise(sig);
            }
        }
    }

    pub fn install() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| unsafe {
            signal(SIGINT, handler as *const () as usize);
            signal(SIGTERM, handler as *const () as usize);
        });
    }
}

#[cfg(not(any(windows, unix)))]
mod signal_handler {
    pub fn install() {}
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
    pub startup_overheads: Vec<f64>,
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
    pub startup_overheads: Vec<f64>,
}

/// RAII temporary directory that cleans itself up on drop (including early error returns).
struct TempDir(PathBuf);

impl TempDir {
    fn create() -> Result<Self, String> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let base = std::env::temp_dir();
        let pid = std::process::id();

        for _ in 0..100 {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = base.join(format!("fast-pytest-{pid}-{nanos}-{seq}"));
            match fs::create_dir(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(format!("failed to create temp dir {}: {e}", dir.display()));
                }
            }
        }

        Err("failed to allocate unique temp dir after 100 attempts".to_string())
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Execute the planned parallel buckets concurrently, streaming each finished shard to
/// `on_shard_finish` as soon as it completes, followed by any serial lane.
pub fn run_plan<F>(
    plan: &ExecutionPlan,
    config: &RunConfig,
    on_shard_finish: F,
) -> Result<RunSummary, String>
where
    F: FnMut(&ShardResult),
{
    signal_handler::install();
    run_plan_with_options(plan, config, MAX_CMDLINE_LEN, &CANCELLED, on_shard_finish)
}

fn run_plan_with_options<F>(
    plan: &ExecutionPlan,
    config: &RunConfig,
    max_cmdline_len: usize,
    cancel: &AtomicBool,
    mut on_shard_finish: F,
) -> Result<RunSummary, String>
where
    F: FnMut(&ShardResult),
{
    let run_start = Instant::now();
    let temp_dir = TempDir::create()?;
    let fail_fast_triggered = AtomicBool::new(false);

    let parallel_count = plan.parallel_buckets.len();
    let total_shards = parallel_count + usize::from(!plan.serial_files.is_empty());
    let mut outcomes = Vec::with_capacity(total_shards);
    let mut updated_timings = BTreeMap::new();
    let mut updated_test_timings = BTreeMap::new();
    let mut failed_files: HashSet<String> = HashSet::new();
    let mut startup_overheads = Vec::new();
    let mut total_counts = TestCounts::default();
    let mut all_junit_xmls = Vec::new();
    let mut all_coverage_files = Vec::new();

    if parallel_count > 0 {
        let dynamic_python = if config.scheduler == SchedulerMode::Dynamic
            && parallel_count > 1
            && plan.work_units.len() > parallel_count
        {
            resolve_python_worker_cmd(&config.pytest_cmd)
        } else {
            None
        };

        if let Some(python_cmd) = dynamic_python {
            let (worker_results, worker_failed) = run_dynamic_pool(
                &plan.work_units,
                parallel_count,
                &python_cmd,
                config,
                temp_dir.path(),
                cancel,
                &fail_fast_triggered,
                &mut on_shard_finish,
            )?;
            failed_files.extend(worker_failed);
            for sr in worker_results {
                outcomes.push(sr.outcome);
                total_counts.merge(&sr.counts);
                if !sr.aborted {
                    for (k, v) in sr.file_durations {
                        *updated_timings.entry(k).or_insert(0.0) += v;
                    }
                    for (k, v) in sr.test_durations {
                        *updated_test_timings.entry(k).or_insert(0.0) += v;
                    }
                    startup_overheads.extend(sr.startup_overheads);
                }
                all_junit_xmls.extend(sr.junit_xmls);
                all_coverage_files.extend(sr.coverage_files);
            }
        } else {
            let mut first_err: Option<String> = None;
            thread::scope(|s| {
                let (tx, rx) = mpsc::channel::<(usize, Result<ShardResult, String>)>();
                let temp_path = temp_dir.path();
                let abort_flag = &fail_fast_triggered;

                for (bucket_idx, bucket) in plan.parallel_buckets.iter().enumerate() {
                    let tx_clone = tx.clone();
                    s.spawn(move || {
                        let res = run_bucket(
                            bucket,
                            parallel_count,
                            config,
                            temp_path,
                            max_cmdline_len,
                            cancel,
                            abort_flag,
                        );
                        let _ = tx_clone.send((bucket_idx, res));
                    });
                }
                drop(tx);

                for (bucket_idx, res) in rx {
                    match res {
                        Ok(sr) => {
                            if sr.aborted || sr.outcome != RunOutcome::Passed {
                                for target in &plan.parallel_buckets[bucket_idx].files {
                                    failed_files.insert(target_file_key(target).to_string());
                                }
                            }
                            if sr.aborted {
                                continue;
                            }
                            if config.fail_fast && sr.outcome == RunOutcome::Failed {
                                fail_fast_triggered.store(true, Ordering::SeqCst);
                            }
                            on_shard_finish(&sr);
                            outcomes.push(sr.outcome);
                            total_counts.merge(&sr.counts);
                            for (k, v) in sr.file_durations {
                                *updated_timings.entry(k).or_insert(0.0) += v;
                            }
                            for (k, v) in sr.test_durations {
                                *updated_test_timings.entry(k).or_insert(0.0) += v;
                            }
                            startup_overheads.extend(sr.startup_overheads);
                            all_junit_xmls.extend(sr.junit_xmls);
                            all_coverage_files.extend(sr.coverage_files);
                        }
                        Err(err) => {
                            for target in &plan.parallel_buckets[bucket_idx].files {
                                failed_files.insert(target_file_key(target).to_string());
                            }
                            if first_err.is_none() {
                                first_err = Some(err);
                            }
                        }
                    }
                }
            });

            if let Some(err) = first_err {
                return Err(err);
            }
        }
    }

    if cancel.load(Ordering::SeqCst) {
        return Err("interrupted by signal".to_string());
    }

    if !plan.serial_files.is_empty() && !fail_fast_triggered.load(Ordering::SeqCst) {
        let res = run_shard_process(
            "serial".to_string(),
            "serial",
            1,
            &plan.serial_files,
            config,
            temp_dir.path(),
            &temp_dir.path().join("junit-serial.xml"),
            max_cmdline_len,
            cancel,
            &fail_fast_triggered,
        )?;
        if !res.aborted {
            on_shard_finish(&res);
            outcomes.push(res.outcome);
            total_counts.merge(&res.counts);
            for (k, v) in res.file_durations {
                *updated_timings.entry(k).or_insert(0.0) += v;
            }
            for (k, v) in res.test_durations {
                *updated_test_timings.entry(k).or_insert(0.0) += v;
            }
            startup_overheads.extend(res.startup_overheads);
            all_junit_xmls.extend(res.junit_xmls);
            all_coverage_files.extend(res.coverage_files);
        }
    }

    // Drop any partial timings for files that had a failed or aborted shard.
    if !failed_files.is_empty() {
        updated_timings.retain(|k, _| !failed_files.contains(k));
        updated_test_timings.retain(|k, _| !failed_files.contains(target_file_key(k)));
    }

    if let Some(ref junit_out) = config.junit_output {
        write_merged_junit_xml(&all_junit_xmls, junit_out)?;
    }

    let mut outcome = RunOutcome::aggregate(&outcomes);
    if let Some(ref cov_cfg) = config.coverage {
        let cov_ok = finalize_coverage(
            cov_cfg,
            &all_coverage_files,
            &config.root,
            &config.pytest_cmd,
        )?;
        if !cov_ok && outcome == RunOutcome::Passed {
            outcome = RunOutcome::Failed;
        }
    }

    Ok(RunSummary {
        wall_elapsed: run_start.elapsed(),
        outcome,
        counts: total_counts,
        updated_timings,
        updated_test_timings,
        startup_overheads,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_bucket(
    bucket: &Bucket,
    total_shards: usize,
    config: &RunConfig,
    temp_dir: &Path,
    max_cmdline_len: usize,
    cancel: &AtomicBool,
    abort: &AtomicBool,
) -> Result<ShardResult, String> {
    let label = format!("shard-{}", bucket.id);
    let shard_id_str = bucket.id.to_string();
    let junit_path = temp_dir.join(format!("junit-shard-{}.xml", bucket.id));
    run_shard_process(
        label,
        &shard_id_str,
        total_shards,
        &bucket.files,
        config,
        temp_dir,
        &junit_path,
        max_cmdline_len,
        cancel,
        abort,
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

/// Returns true if pytest `extra_args` request fail-fast behavior (`-x`, `--exitfirst`,
/// or `--maxfail=1` / `--maxfail 1`).
pub fn has_fail_fast_flag(extra_args: &[String]) -> bool {
    let mut iter = extra_args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-x" | "--exitfirst" | "--maxfail=1" => return true,
            "--maxfail" if iter.next().map(String::as_str) == Some("1") => return true,
            _ => {}
        }
    }
    false
}

/// Conservative command-line length budget so invocations stay safely below Windows'
/// 8,191-char `.bat`/`.cmd` wrapper limit and 32,767-char `CreateProcessW` limit.
#[cfg(windows)]
pub(crate) const MAX_CMDLINE_LEN: usize = 7_000;
#[cfg(not(windows))]
pub(crate) const MAX_CMDLINE_LEN: usize = 100_000;

/// Split `files` into contiguous chunks so each process invocation stays within `max_cmdline_len`.
fn chunk_files_for_cmdline(
    files: &[String],
    base_len: usize,
    max_cmdline_len: usize,
) -> Vec<&[String]> {
    if files.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut start = 0;
    let mut current_len = base_len;

    for (idx, file) in files.iter().enumerate() {
        // Account for space separator and potential quoting around the path.
        let arg_cost = file.len() + 3;
        if idx > start && current_len + arg_cost > max_cmdline_len {
            chunks.push(&files[start..idx]);
            start = idx;
            current_len = base_len + arg_cost;
        } else {
            current_len += arg_cost;
        }
    }
    chunks.push(&files[start..]);
    chunks
}

#[allow(clippy::too_many_arguments)]
fn run_shard_process(
    label: String,
    shard_id: &str,
    shard_count: usize,
    files: &[String],
    config: &RunConfig,
    temp_dir: &Path,
    junit_path: &Path,
    max_cmdline_len: usize,
    cancel: &AtomicBool,
    abort: &AtomicBool,
) -> Result<ShardResult, String> {
    let want_junit = config.record_timings || config.junit_output.is_some();
    let collect_junit = want_junit && !has_junitxml_arg(&config.extra_args);
    let base_len = config.pytest_cmd.program.as_os_str().len()
        + config
            .pytest_cmd
            .args
            .iter()
            .map(|a| a.len() + 3)
            .sum::<usize>()
        + config.extra_args.iter().map(|a| a.len() + 3).sum::<usize>()
        + if collect_junit {
            junit_path.as_os_str().len() + 24
        } else {
            0
        };

    let chunks = chunk_files_for_cmdline(files, base_len, max_cmdline_len);
    let multi_chunk = chunks.len() > 1;

    let start = Instant::now();
    let mut outcomes = Vec::with_capacity(chunks.len());
    let mut combined_stdout = String::new();
    let mut combined_stderr = String::new();
    let mut file_durations = BTreeMap::new();
    let mut test_durations = BTreeMap::new();
    let mut startup_overheads = Vec::new();
    let mut junit_xmls = Vec::new();
    let mut coverage_files = Vec::new();
    let mut aborted = false;

    for (chunk_idx, chunk_files) in chunks.into_iter().enumerate() {
        if cancel.load(Ordering::SeqCst) {
            return Err("interrupted by signal".to_string());
        }
        if abort.load(Ordering::SeqCst) {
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

        let mut cmd = Command::new(&config.pytest_cmd.program);
        cmd.args(&config.pytest_cmd.args);
        cmd.current_dir(&config.root);
        cmd.env("PYTEST_SHARD_ID", shard_id);
        cmd.env("PYTEST_SHARD_COUNT", shard_count.to_string());
        cmd.env("PYTHONUTF8", "1");

        if config.coverage.is_some() {
            let cov_file = temp_dir.join(format!("coverage-{shard_id}-{chunk_idx}"));
            cmd.env("COVERAGE_FILE", &cov_file);
            coverage_files.push(cov_file);
        }

        if collect_junit {
            cmd.arg(format!("--junitxml={}", chunk_junit_path.display()));
        }

        cmd.args(&config.extra_args);
        cmd.args(chunk_files);

        let chunk_start = Instant::now();
        let Some((status, stdout_bytes, stderr_bytes)) =
            run_child_cancellable(&mut cmd, &label, &config.pytest_cmd.program, cancel, abort)?
        else {
            aborted = true;
            break;
        };
        let chunk_elapsed = chunk_start.elapsed().as_secs_f64();

        let chunk_outcome = RunOutcome::from_pytest_exit(status.code().unwrap_or(1));
        outcomes.push(chunk_outcome);

        let out_str = String::from_utf8_lossy(&stdout_bytes);
        if !out_str.is_empty() {
            if !combined_stdout.is_empty() && !combined_stdout.ends_with('\n') {
                combined_stdout.push('\n');
            }
            combined_stdout.push_str(&out_str);
        }
        let err_str = String::from_utf8_lossy(&stderr_bytes);
        if !err_str.is_empty() {
            if !combined_stderr.is_empty() && !combined_stderr.ends_with('\n') {
                combined_stderr.push('\n');
            }
            combined_stderr.push_str(&err_str);
        }

        if collect_junit {
            if let Ok(xml) = fs::read_to_string(&chunk_junit_path) {
                if config.record_timings && chunk_outcome == RunOutcome::Passed {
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
            abort.store(true, Ordering::SeqCst);
            break;
        }
    }

    let elapsed = start.elapsed();
    let outcome = RunOutcome::aggregate(&outcomes);
    if outcome != RunOutcome::Passed || aborted {
        file_durations.clear();
        test_durations.clear();
        startup_overheads.clear();
    }
    let counts = parse_pytest_summary_counts(&combined_stdout);

    Ok(ShardResult {
        label,
        outcome,
        elapsed,
        stdout: combined_stdout,
        stderr: combined_stderr,
        counts,
        aborted,
        file_durations,
        test_durations,
        startup_overheads,
        junit_xmls,
        coverage_files,
    })
}

type ChildOutput = (ExitStatus, Vec<u8>, Vec<u8>);

fn run_child_cancellable(
    cmd: &mut Command,
    label: &str,
    program: &Path,
    cancel: &AtomicBool,
    abort: &AtomicBool,
) -> Result<Option<ChildOutput>, String> {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn `{}` for {label}: {e}", program.display()))?;

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    // Use detached reader threads rather than `thread::scope` so cancellation returns
    // immediately even if a grandchild process inherited stdout/stderr pipe handles.
    let out_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut pipe) = stdout_pipe {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    });
    let err_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut pipe) = stderr_pipe {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    });

    let status = loop {
        if cancel.load(Ordering::SeqCst) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("interrupted by signal".to_string());
        }
        if abort.load(Ordering::SeqCst) {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(None);
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => thread::sleep(Duration::from_millis(25)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("failed waiting on {label}: {e}"));
            }
        }
    };

    let stdout_bytes = out_handle.join().unwrap_or_default();
    let stderr_bytes = err_handle.join().unwrap_or_default();
    Ok(Some((status, stdout_bytes, stderr_bytes)))
}

#[cfg(test)]
mod tests {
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
        let flattened: Vec<&String> = chunks.into_iter().flat_map(|c| c.iter()).collect();
        assert_eq!(flattened.len(), 10);
    }

    #[test]
    fn temp_dir_create_should_produce_unique_directories_and_clean_up() {
        let d1 = TempDir::create().expect("create temp dir 1");
        let d2 = TempDir::create().expect("create temp dir 2");
        assert_ne!(d1.path(), d2.path());
        assert!(d1.path().is_dir());
        assert!(d2.path().is_dir());
        let p1 = d1.path().to_path_buf();
        let p2 = d2.path().to_path_buf();
        drop(d1);
        drop(d2);
        assert!(!p1.exists());
        assert!(!p2.exists());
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
                    affinity_groups: vec![],
                },
                Bucket {
                    id: 1,
                    files: vec!["tests/test_fail.py".to_string()],
                    estimated_secs: 1.0,
                    affinity_groups: vec![],
                },
            ],
            work_units: vec![],
            serial_files: vec!["tests/test_serial.py".to_string()],
            split_files: 0,
            split_test_count: 0,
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
        };
        let cancel = AtomicBool::new(false);
        let mut streamed_labels = Vec::new();

        let summary = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, |sr| {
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
        };
        let files = vec![
            "tests/test_pass.py".to_string(),
            "tests/test_fail.py".to_string(),
        ];
        let junit_path = tmp.path().join("junit-shard-0.xml");
        let cancel = AtomicBool::new(false);
        let abort = AtomicBool::new(false);

        // Force 1 file per chunk with a tiny command-line budget.
        let sr = run_shard_process(
            "shard-0".to_string(),
            "0",
            1,
            &files,
            &config,
            tmp.path(),
            &junit_path,
            1,
            &cancel,
            &abort,
        )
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
        };
        let files = vec!["tests/test_a.py".to_string()];
        let junit_path = tmp.path().join("junit-shard-0.xml");
        let cancel = AtomicBool::new(false);
        let abort = AtomicBool::new(false);

        let sr = run_shard_process(
            "shard-0".to_string(),
            "0",
            1,
            &files,
            &config,
            tmp.path(),
            &junit_path,
            MAX_CMDLINE_LEN,
            &cancel,
            &abort,
        )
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
                affinity_groups: vec![],
            }],
            work_units: vec![],
            serial_files: vec!["tests/test_serial.py".to_string()],
            split_files: 0,
            split_test_count: 0,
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
        };
        let cancel = AtomicBool::new(true);
        let mut callbacks = 0;

        let err = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, |_| {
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
        assert!(has_fail_fast_flag(&to_vec(&["--exitfirst"])));
        assert!(has_fail_fast_flag(&to_vec(&["--maxfail=1"])));
        assert!(has_fail_fast_flag(&to_vec(&["--maxfail", "1"])));
        assert!(!has_fail_fast_flag(&to_vec(&["--maxfail=2"])));
        assert!(!has_fail_fast_flag(&to_vec(&["-q", "--tb=short"])));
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
                    affinity_groups: vec![],
                },
                Bucket {
                    id: 1,
                    files: vec!["tests/test_fail.py".to_string()],
                    estimated_secs: 1.0,
                    affinity_groups: vec![],
                },
            ],
            work_units: vec![],
            serial_files: vec!["tests/test_serial.py".to_string()],
            split_files: 0,
            split_test_count: 0,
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
        };
        let cancel = AtomicBool::new(false);
        let mut streamed_labels = Vec::new();

        let summary = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, |sr| {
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
            affinity_imports: Vec::new(),
            conftest_dir: String::new(),
        }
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
                    affinity_groups: vec![],
                },
                Bucket {
                    id: 1,
                    files: vec!["tests/test_fail_after_pass.py".to_string()],
                    estimated_secs: 20.0,
                    affinity_groups: vec![],
                },
            ],
            work_units: vec![
                work_unit("tests/test_pass_first.py", 30.0),
                work_unit("tests/test_fail_after_pass.py", 20.0),
                work_unit("tests/test_hang_until_aborted.py", 10.0),
            ],
            serial_files: vec![],
            split_files: 0,
            split_test_count: 0,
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
        };
        let cancel = AtomicBool::new(false);
        let mut reported = Vec::new();

        let summary = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, |sr| {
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
                    affinity_groups: vec![],
                },
                Bucket {
                    id: 1,
                    files: vec!["tests/test_fail_fast.py".to_string()],
                    estimated_secs: 20.0,
                    affinity_groups: vec![],
                },
            ],
            work_units: vec![
                work_unit("tests/test_hang_first.py", 30.0),
                work_unit("tests/test_fail_fast.py", 20.0),
                work_unit("tests/test_never_run.py", 10.0),
            ],
            serial_files: vec![],
            split_files: 0,
            split_test_count: 0,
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
        };
        let cancel = AtomicBool::new(false);
        let mut reported_count = 0usize;

        let summary = run_plan_with_options(&plan, &config, MAX_CMDLINE_LEN, &cancel, |_| {
            reported_count += 1;
        })
        .expect("dynamic fail-fast run with 0-unit aborted worker");

        assert_eq!(summary.outcome, RunOutcome::Failed);
        assert_eq!(reported_count, 1);
        assert_eq!(summary.counts.passed, 0);
        assert_eq!(summary.counts.failed, 1);
    }
}
