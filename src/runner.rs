use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::cache::{parse_junit_durations, TimingCache};
use crate::planner::{Bucket, ExecutionPlan};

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
    pub shard_results: Vec<ShardResult>,
    pub wall_elapsed: Duration,
    pub outcome: RunOutcome,
    pub updated_timings: TimingCache,
}

/// RAII temporary directory that cleans itself up on drop (including early error returns).
struct TempDir(PathBuf);

impl TempDir {
    fn create() -> Result<Self, String> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("fast-pytest-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir)
            .map_err(|e| format!("failed to create temp dir {}: {e}", dir.display()))?;
        Ok(Self(dir))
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

/// Execute the planned parallel buckets concurrently, followed by any serial lane.
pub fn run_plan(plan: &ExecutionPlan, config: &RunConfig) -> Result<RunSummary, String> {
    let run_start = Instant::now();
    let temp_dir = TempDir::create()?;

    let parallel_count = plan.parallel_buckets.len();
    let mut shard_results =
        Vec::with_capacity(parallel_count + usize::from(!plan.serial_files.is_empty()));

    if parallel_count > 0 {
        let parallel_results: Vec<Result<ShardResult, String>> = thread::scope(|s| {
            let handles: Vec<_> = plan
                .parallel_buckets
                .iter()
                .map(|bucket| {
                    let temp_path = temp_dir.path();
                    s.spawn(move || run_bucket(bucket, parallel_count, config, temp_path))
                })
                .collect();

            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("worker thread panicked".to_string()))
                })
                .collect()
        });

        for res in parallel_results {
            shard_results.push(res?);
        }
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
        shard_results.push(res);
    }

    let mut updated_timings = BTreeMap::new();
    let outcomes: Vec<RunOutcome> = shard_results.iter().map(|sr| sr.outcome).collect();
    let outcome = RunOutcome::aggregate(&outcomes);
    for sr in &shard_results {
        for (k, v) in &sr.file_durations {
            updated_timings.insert(k.clone(), *v);
        }
    }

    Ok(RunSummary {
        shard_results,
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

fn run_shard_process(
    label: String,
    shard_id: &str,
    shard_count: usize,
    files: &[String],
    config: &RunConfig,
    junit_path: &Path,
) -> Result<ShardResult, String> {
    let mut cmd = Command::new(&config.pytest_cmd.program);
    cmd.args(&config.pytest_cmd.args);
    cmd.current_dir(&config.root);
    cmd.env("PYTEST_SHARD_ID", shard_id);
    cmd.env("PYTEST_SHARD_COUNT", shard_count.to_string());
    cmd.env("PYTHONUTF8", "1");

    let collect_junit = config.record_timings && !has_junitxml_arg(&config.extra_args);
    if collect_junit {
        cmd.arg(format!("--junitxml={}", junit_path.display()));
    }

    cmd.args(&config.extra_args);
    cmd.args(files);

    let start = Instant::now();
    let output = cmd.output().map_err(|e| {
        format!(
            "failed to spawn `{}` for {label}: {e}",
            config.pytest_cmd.program.display()
        )
    })?;
    let elapsed = start.elapsed();

    let outcome = RunOutcome::from_pytest_exit(output.status.code().unwrap_or(1));
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();

    let file_durations = if collect_junit && outcome == RunOutcome::Passed {
        fs::read_to_string(junit_path)
            .map(|xml| parse_junit_durations(&xml, files))
            .unwrap_or_default()
    } else {
        BTreeMap::new()
    };

    Ok(ShardResult {
        label,
        outcome,
        elapsed,
        stdout,
        stderr,
        file_durations,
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
}
