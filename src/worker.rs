use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::cache::target_file_key;

mod command;
mod pool;
mod protocol;
mod warm;

pub(crate) use command::{apply_explicit_files_env, apply_thread_pool_caps};
pub use command::{
    pytest_cmd_extra_args, resolve_python_worker_cmd, with_pytest_cmd_extra_args, PythonWorkerCmd,
    ThreadsPerWorker,
};
pub(crate) use pool::{run_dynamic_pool, DynamicPoolOptions};
pub(crate) use protocol::parse_timing_payload_json;
pub(crate) use warm::{run_static_bucket_warm, WarmWorker};

/// Embedded Python worker loop that imports `pytest` once and executes queued test units
/// over a line-delimited control protocol on duplicated stdio descriptors.
const WORKER_SCRIPT: &str = include_str!("worker_script.py");

/// Write the embedded Python worker/timing-plugin script into `temp_dir` and return its path.
pub(crate) fn write_worker_script(temp_dir: &Path) -> Result<PathBuf, String> {
    let script_path = temp_dir.join("fast_pytest_worker.py");
    fs::write(&script_path, WORKER_SCRIPT).map_err(|e| {
        format!(
            "failed to write persistent worker script {}: {e}",
            script_path.display()
        )
    })?;
    Ok(script_path)
}

/// Accumulate plugin-reported file, base-test, and slow-parametrized durations restricted to files in `targets`.
pub(crate) fn record_filtered_durations(
    targets: &[String],
    raw_file_durations: BTreeMap<String, f64>,
    raw_test_durations: BTreeMap<String, f64>,
    raw_param_durations: BTreeMap<String, f64>,
    file_durations: &mut BTreeMap<String, f64>,
    test_durations: &mut BTreeMap<String, f64>,
    param_durations: &mut BTreeMap<String, f64>,
) {
    let target_file_keys: HashSet<&str> = targets.iter().map(|t| target_file_key(t)).collect();
    for (k, v) in raw_file_durations {
        if target_file_keys.contains(k.as_str()) {
            *file_durations.entry(k).or_insert(0.0) += v;
        }
    }
    for (k, v) in raw_test_durations {
        if target_file_keys.contains(target_file_key(&k)) {
            *test_durations.entry(k).or_insert(0.0) += v;
        }
    }
    for (k, v) in raw_param_durations {
        if target_file_keys.contains(target_file_key(&k)) {
            *param_durations.entry(k).or_insert(0.0) += v;
        }
    }
}
