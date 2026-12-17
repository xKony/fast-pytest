use std::collections::BTreeMap;
use std::fs;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::cache::{parse_junit_durations, TimingCache};
use crate::planner::{Bucket, ExecutionPlan};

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
        CANCELLED.store(true, Ordering::SeqCst);
        1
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

    extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }

    extern "C" fn handler(_sig: i32) {
        CANCELLED.store(true, Ordering::SeqCst);
    }

    pub fn install() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| unsafe {
            signal(SIGINT, handler);
            signal(SIGTERM, handler);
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
}

/// Output captured from a single shard (parallel bucket or serial lane).
#[derive(Debug)]
pub struct ShardResult {
    pub label: String,
    pub outcome: RunOutcome,
    pub elapsed: Duration,
    pub stdout: String,
    pub stderr: String,
    pub file_durations: BTreeMap<String, f64>,
}

/// Aggregated result across all shards.
#[derive(Debug)]
pub struct RunSummary {
    pub wall_elapsed: Duration,
    pub outcome: RunOutcome,
    pub updated_timings: TimingCache,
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
    mut on_shard_finish: F,
) -> Result<RunSummary, String>
where
    F: FnMut(&ShardResult),
{
    signal_handler::install();
    let run_start = Instant::now();
    let temp_dir = TempDir::create()?;

    let parallel_count = plan.parallel_buckets.len();
    let total_shards = parallel_count + usize::from(!plan.serial_files.is_empty());
    let mut outcomes = Vec::with_capacity(total_shards);
    let mut updated_timings = BTreeMap::new();

    if parallel_count > 0 {
        let mut first_err: Option<String> = None;
        thread::scope(|s| {
            let (tx, rx) = mpsc::channel::<Result<ShardResult, String>>();
            let temp_path = temp_dir.path();

            for bucket in &plan.parallel_buckets {
                let tx_clone = tx.clone();
                s.spawn(move || {
                    let res = run_bucket(bucket, parallel_count, config, temp_path);
                    let _ = tx_clone.send(res);
                });
            }
            drop(tx);

            for res in rx {
                match res {
                    Ok(sr) => {
                        on_shard_finish(&sr);
                        outcomes.push(sr.outcome);
                        updated_timings.extend(sr.file_durations);
                    }
                    Err(err) => {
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

    if is_cancelled() {
        return Err("interrupted by signal".to_string());
    }

    if !plan.serial_files.is_empty() {
        let res = run_shard_process(
            "serial".to_string(),
            "serial",
            1,
            &plan.serial_files,
            config,
            &temp_dir.path().join("junit-serial.xml"),
        )?;
        on_shard_finish(&res);
        outcomes.push(res.outcome);
        updated_timings.extend(res.file_durations);
    }

    let outcome = RunOutcome::aggregate(&outcomes);

    Ok(RunSummary {
        wall_elapsed: run_start.elapsed(),
        outcome,
        updated_timings,
    })
}

fn run_bucket(
    bucket: &Bucket,
    total_shards: usize,
    config: &RunConfig,
    temp_dir: &Path,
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
        &junit_path,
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

/// Conservative command-line length budget so invocations stay safely below Windows'
/// 8,191-char `.bat`/`.cmd` wrapper limit and 32,767-char `CreateProcessW` limit.
#[cfg(windows)]
const MAX_CMDLINE_LEN: usize = 7_000;
#[cfg(not(windows))]
const MAX_CMDLINE_LEN: usize = 100_000;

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

fn run_shard_process(
    label: String,
    shard_id: &str,
    shard_count: usize,
    files: &[String],
    config: &RunConfig,
    junit_path: &Path,
) -> Result<ShardResult, String> {
    let collect_junit = config.record_timings && !has_junitxml_arg(&config.extra_args);
    let base_len = config.pytest_cmd.program.as_os_str().len()
        + config
            .pytest_cmd
            .args
            .iter()
            .map(|a| a.len() + 3)
            .sum::<usize>()
        + config
            .extra_args
            .iter()
            .map(|a| a.len() + 3)
            .sum::<usize>()
        + if collect_junit {
            junit_path.as_os_str().len() + 24
        } else {
            0
        };

    let chunks = chunk_files_for_cmdline(files, base_len, MAX_CMDLINE_LEN);
    let multi_chunk = chunks.len() > 1;

    let start = Instant::now();
    let mut outcomes = Vec::with_capacity(chunks.len());
    let mut combined_stdout = String::new();
    let mut combined_stderr = String::new();
    let mut file_durations = BTreeMap::new();

    for (chunk_idx, chunk_files) in chunks.into_iter().enumerate() {
        if is_cancelled() {
            return Err("interrupted by signal".to_string());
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

        if collect_junit {
            cmd.arg(format!("--junitxml={}", chunk_junit_path.display()));
        }

        cmd.args(&config.extra_args);
        cmd.args(chunk_files);

        let (status, stdout_bytes, stderr_bytes) =
            run_child_cancellable(&mut cmd, &label, &config.pytest_cmd.program)?;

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

        if collect_junit && chunk_outcome == RunOutcome::Passed {
            if let Ok(xml) = fs::read_to_string(&chunk_junit_path) {
                for (k, v) in parse_junit_durations(&xml, chunk_files) {
                    file_durations.insert(k, v);
                }
            }
        }
    }

    let elapsed = start.elapsed();
    let outcome = RunOutcome::aggregate(&outcomes);
    if outcome != RunOutcome::Passed {
        file_durations.clear();
    }

    Ok(ShardResult {
        label,
        outcome,
        elapsed,
        stdout: combined_stdout,
        stderr: combined_stderr,
        file_durations,
    })
}

fn run_child_cancellable(
    cmd: &mut Command,
    label: &str,
    program: &Path,
) -> Result<(ExitStatus, Vec<u8>, Vec<u8>), String> {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn `{}` for {label}: {e}", program.display()))?;

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    thread::scope(|s| {
        let out_handle = s.spawn(move || {
            let mut buf = Vec::new();
            if let Some(ref mut pipe) = stdout_pipe {
                let _ = pipe.read_to_end(&mut buf);
            }
            buf
        });
        let err_handle = s.spawn(move || {
            let mut buf = Vec::new();
            if let Some(ref mut pipe) = stderr_pipe {
                let _ = pipe.read_to_end(&mut buf);
            }
            buf
        });

        let status = loop {
            if is_cancelled() {
                let _ = child.kill();
                let _ = child.wait();
                let _ = out_handle.join();
                let _ = err_handle.join();
                return Err("interrupted by signal".to_string());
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
        Ok((status, stdout_bytes, stderr_bytes))
    })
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
}
