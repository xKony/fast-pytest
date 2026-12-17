use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::cache::{parse_junit_durations, TimingCache};
use crate::planner::{Bucket, ExecutionPlan};

/// Runtime configuration for invoking pytest worker processes.
#[derive(Debug, Clone)]
pub struct RunConfig {
    pub root: PathBuf,
    pub pytest_cmd: Vec<String>,
    pub extra_args: Vec<String>,
    pub record_timings: bool,
}

/// Output captured from a single shard (parallel bucket or serial lane).
#[derive(Debug)]
pub struct ShardResult {
    pub label: String,
    pub exit_code: i32,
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
    pub exit_code: u8,
    pub updated_timings: TimingCache,
}

/// Aggregate shard exit codes following pytest's conventions:
/// - Exit code 0: tests ran and passed.
/// - Exit code 5: no tests were collected (e.g. deselected by `-k` / `-m`).
/// If at least one shard exited 0 and all others exited 0 or 5, the overall run passes (0).
/// If every shard exited 5, the overall run returns 5.
/// Otherwise, any non-zero/non-5 exit code fails the run (1).
pub fn aggregate_exit_code(codes: &[i32]) -> u8 {
    if codes.is_empty() {
        return 0;
    }
    let mut saw_pass = false;
    let mut saw_no_tests = false;
    for &code in codes {
        match code {
            0 => saw_pass = true,
            5 => saw_no_tests = true,
            _ => return 1,
        }
    }
    if saw_pass {
        0
    } else if saw_no_tests {
        5
    } else {
        0
    }
}

/// Execute the planned parallel buckets concurrently, followed by any serial lane.
pub fn run_plan(plan: &ExecutionPlan, config: &RunConfig) -> Result<RunSummary, String> {
    let run_start = Instant::now();
    let temp_dir = make_temp_run_dir()?;

    let parallel_count = plan.parallel_buckets.len();
    let mut shard_results =
        Vec::with_capacity(parallel_count + usize::from(!plan.serial_files.is_empty()));

    if parallel_count > 0 {
        let parallel_results: Vec<Result<ShardResult, String>> = thread::scope(|s| {
            let handles: Vec<_> = plan
                .parallel_buckets
                .iter()
                .map(|bucket| {
                    let temp_ref = &temp_dir;
                    s.spawn(move || run_bucket(bucket, parallel_count, config, temp_ref))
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
        let serial_bucket = Bucket {
            id: 0,
            files: plan.serial_files.clone(),
            estimated_secs: 0.0,
            affinity_groups: vec!["serial".to_string()],
        };
        let res = run_shard_process(
            "serial".to_string(),
            "serial",
            1,
            &serial_bucket.files,
            config,
            &temp_dir.join("junit-serial.xml"),
        )?;
        shard_results.push(res);
    }

    // Best-effort cleanup of temporary JUnit XML files.
    let _ = fs::remove_dir_all(&temp_dir);

    let mut updated_timings = BTreeMap::new();
    let codes: Vec<i32> = shard_results.iter().map(|sr| sr.exit_code).collect();
    let exit_code = aggregate_exit_code(&codes);
    for sr in &shard_results {
        for (k, v) in &sr.file_durations {
            updated_timings.insert(k.clone(), *v);
        }
    }

    Ok(RunSummary {
        shard_results,
        wall_elapsed: run_start.elapsed(),
        exit_code,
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

fn run_shard_process(
    label: String,
    shard_id: &str,
    shard_count: usize,
    files: &[String],
    config: &RunConfig,
    junit_path: &Path,
) -> Result<ShardResult, String> {
    let Some((program, prefix_args)) = config.pytest_cmd.split_first() else {
        return Err("pytest command cannot be empty".to_string());
    };

    let mut cmd = Command::new(program);
    cmd.args(prefix_args);
    cmd.current_dir(&config.root);
    cmd.env("PYTEST_SHARD_ID", shard_id);
    cmd.env("PYTEST_SHARD_COUNT", shard_count.to_string());
    cmd.env("PYTHONUTF8", "1");

    if config.record_timings {
        cmd.arg("-o");
        cmd.arg("junit_family=legacy");
        cmd.arg(format!("--junitxml={}", junit_path.display()));
    }

    cmd.args(&config.extra_args);
    cmd.args(files);

    let start = Instant::now();
    let output = cmd
        .output()
        .map_err(|e| format!("failed to spawn `{program}` for {label}: {e}"))?;
    let elapsed = start.elapsed();

    let exit_code = output.status.code().unwrap_or(1);
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();

    let file_durations = if config.record_timings {
        fs::read_to_string(junit_path)
            .map(|xml| parse_junit_durations(&xml, files))
            .unwrap_or_default()
    } else {
        BTreeMap::new()
    };

    Ok(ShardResult {
        label,
        exit_code,
        elapsed,
        stdout,
        stderr,
        file_durations,
    })
}

fn make_temp_run_dir() -> Result<PathBuf, String> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("fast-pytest-{}-{nanos}", std::process::id()));
    fs::create_dir_all(&dir)
        .map_err(|e| format!("failed to create temp dir {}: {e}", dir.display()))?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregate_exit_code_should_allow_empty_shards_when_others_pass() {
        assert_eq!(aggregate_exit_code(&[0, 5, 5, 0]), 0);
        assert_eq!(aggregate_exit_code(&[5, 0]), 0);
    }

    #[test]
    fn aggregate_exit_code_should_return_5_when_all_shards_collect_nothing() {
        assert_eq!(aggregate_exit_code(&[5, 5, 5]), 5);
    }

    #[test]
    fn aggregate_exit_code_should_fail_if_any_shard_fails() {
        assert_eq!(aggregate_exit_code(&[0, 1, 5]), 1);
        assert_eq!(aggregate_exit_code(&[5, 2]), 1);
    }
}
