use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::cache::{target_file_key, write_file_atomic};
use crate::json::push_json_string;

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
pub(crate) use protocol::{parse_timing_payload_json, TimingPayload};
pub(crate) use warm::{run_static_bucket_warm, WarmWorker};

/// Embedded Python worker loop that imports `pytest` once and executes queued test units
/// over a line-delimited control protocol on duplicated stdio descriptors.
const WORKER_SCRIPT: &str = include_str!("worker_script.py");

/// Prepared worker script invocation that prefers importing a content-addressed module
/// from a user-private cache directory so CPython reuses `__pycache__/*.pyc` bytecode
/// across workers and runs (eliminating ~3-5 MB/worker PEG parser arena bloat and
/// ~15-50ms compile overhead, #236 & #194). Falls back to an ephemeral `.py` file inside
/// the run's temp directory if the cache directory is unavailable.
#[derive(Debug, Clone, Default)]
pub(crate) struct WorkerScript {
    bootstrap_code: Option<String>,
    fallback_path: PathBuf,
}

impl WorkerScript {
    /// Append Python CLI arguments (`-c <bootstrap>` or `<script_path>`) to `cmd`.
    pub(crate) fn apply_to_command(&self, cmd: &mut Command) {
        if let Some(ref code) = self.bootstrap_code {
            cmd.arg("-c").arg(code);
        } else {
            cmd.arg(&self.fallback_path);
        }
    }

    /// Approximate command-line character cost of invoking this worker script.
    pub(crate) fn approx_cmdline_len(&self) -> usize {
        match &self.bootstrap_code {
            Some(code) => code.len() + 8,
            None => self.fallback_path.as_os_str().len() + 4,
        }
    }
}

fn worker_script_hash() -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in WORKER_SCRIPT.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn candidate_worker_cache_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(windows)]
    {
        // On Windows, `std::env::temp_dir()` resolves to the user-private
        // `%LOCALAPPDATA%\Temp` directory, which is accessible even inside
        // restricted sandboxes and CI runners.
        dirs.push(std::env::temp_dir().join("fast-pytest-worker-cache"));
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            if !local.is_empty() {
                dirs.push(
                    PathBuf::from(local)
                        .join("fast-pytest")
                        .join("worker-cache"),
                );
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
            if !xdg.is_empty() {
                dirs.push(PathBuf::from(xdg).join("fast-pytest").join("worker-cache"));
            }
        } else if let Some(home) = std::env::var_os("HOME") {
            if !home.is_empty() {
                dirs.push(
                    PathBuf::from(home)
                        .join(".cache")
                        .join("fast-pytest")
                        .join("worker-cache"),
                );
            }
        }
    }
    dirs
}

fn try_prepare_cached_worker_module() -> Option<String> {
    let mod_name = format!("fp_worker_{:016x}", worker_script_hash());
    let file_name = format!("{mod_name}.py");
    for cache_dir in candidate_worker_cache_dirs() {
        if fs::create_dir_all(&cache_dir).is_err() {
            continue;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&cache_dir, fs::Permissions::from_mode(0o700));
        }
        let Some(dir_str) = cache_dir.to_str() else {
            continue;
        };
        if dir_str.contains('\0') {
            continue;
        }
        let mod_path = cache_dir.join(&file_name);
        let already_valid = fs::metadata(&mod_path)
            .map(|m| m.is_file() && m.len() == WORKER_SCRIPT.len() as u64)
            .unwrap_or(false)
            && fs::File::open(&mod_path).is_ok();
        if !already_valid
            && write_file_atomic(&mod_path, WORKER_SCRIPT, &file_name, "worker cache").is_err()
        {
            continue;
        }
        if fs::File::open(&mod_path).is_err() {
            continue;
        }
        let mut quoted_dir = String::with_capacity(dir_str.len() + 8);
        push_json_string(&mut quoted_dir, dir_str);
        return Some(format!(
            "import sys;sys.path.insert(0,{quoted_dir});import {mod_name} as _w;sys.path.pop(0);_w._entry()"
        ));
    }
    None
}

/// Prepare the embedded Python worker/timing-plugin script, using a persistent
/// content-addressed module cache for `.pyc` reuse when available and falling back to
/// `temp_dir/fast_pytest_worker.py`.
pub(crate) fn write_worker_script(temp_dir: &Path) -> Result<WorkerScript, String> {
    if let Some(bootstrap_code) = try_prepare_cached_worker_module() {
        return Ok(WorkerScript {
            bootstrap_code: Some(bootstrap_code),
            fallback_path: PathBuf::new(),
        });
    }
    let script_path = temp_dir.join("fast_pytest_worker.py");
    fs::write(&script_path, WORKER_SCRIPT).map_err(|e| {
        format!(
            "failed to write persistent worker script {}: {e}",
            script_path.display()
        )
    })?;
    Ok(WorkerScript {
        bootstrap_code: None,
        fallback_path: script_path,
    })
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

/// Attribute clean per-file non-shared module import/parse/collect durations (`mc`) for
/// targets whose affinity libraries were already loaded earlier in this worker (or that
/// have no affinity libraries at all), and return `raw_collection_secs` minus the sum of
/// attributed clean per-file durations so shared `import_cost/<lib>` and
/// `base_collection_secs` stay free of per-file collect noise (#235).
pub(crate) fn extract_clean_file_collect_durations(
    targets: &[String],
    raw_mod_collect: &BTreeMap<String, f64>,
    affinity_by_file: Option<&HashMap<&str, &[String]>>,
    already_warm_imports: Option<&HashSet<String>>,
    raw_collection_secs: f64,
    out_file_collect: &mut BTreeMap<String, f64>,
) -> f64 {
    let Some(affinity_map) = affinity_by_file else {
        return raw_collection_secs.max(0.0);
    };
    if raw_mod_collect.is_empty() || targets.is_empty() {
        return raw_collection_secs.max(0.0);
    }

    let mut seen_in_batch: HashSet<&str> = HashSet::new();
    let mut seen_files: HashSet<&str> = HashSet::new();
    let mut attributed_sum = 0.0_f64;

    for target in targets {
        let file_key = target_file_key(target);
        if !seen_files.insert(file_key) {
            continue;
        }
        let Some(&imps) = affinity_map.get(file_key) else {
            // Unknown file affinity (e.g. outside parallel plan): conservatively keep
            // its module collect time in `collection_secs`.
            continue;
        };
        let mut introduces_new = false;
        for imp in imps {
            let warm = already_warm_imports.is_some_and(|w| w.contains(imp.as_str()))
                || seen_in_batch.contains(imp.as_str());
            if !warm {
                introduces_new = true;
            }
        }
        for imp in imps {
            seen_in_batch.insert(imp.as_str());
        }
        if !introduces_new {
            if let Some(&secs) = raw_mod_collect.get(file_key) {
                if secs.is_finite() && secs >= 0.0 {
                    *out_file_collect.entry(file_key.to_string()).or_insert(0.0) += secs;
                    attributed_sum += secs;
                }
            }
        }
    }

    (raw_collection_secs - attributed_sum).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_clean_file_collect_durations_should_separate_shared_imports_from_per_file_collect() {
        let targets = vec![
            "tests/test_pandas_01.py".to_string(),
            "tests/test_pandas_02.py".to_string(),
            "tests/test_unit_01.py".to_string(),
        ];
        let raw_mod_collect = BTreeMap::from([
            ("tests/test_pandas_01.py".to_string(), 0.42),
            ("tests/test_pandas_02.py".to_string(), 0.03),
            ("tests/test_unit_01.py".to_string(), 0.04),
        ]);
        let pandas_imps = vec!["pandas".to_string()];
        let empty_imps: Vec<String> = Vec::new();
        let affinity_by_file: HashMap<&str, &[String]> = HashMap::from([
            ("tests/test_pandas_01.py", pandas_imps.as_slice()),
            ("tests/test_pandas_02.py", pandas_imps.as_slice()),
            ("tests/test_unit_01.py", empty_imps.as_slice()),
        ]);

        let mut clean = BTreeMap::new();
        let adjusted = extract_clean_file_collect_durations(
            &targets,
            &raw_mod_collect,
            Some(&affinity_by_file),
            None,
            0.55,
            &mut clean,
        );

        // First pandas file introduced `pandas`, so its 0.42s stays in collection_secs
        // for NNLS shared-import attribution. Subsequent pandas file and pure unit file
        // are clean per-file collect costs and subtracted from collection_secs.
        assert!(!clean.contains_key("tests/test_pandas_01.py"));
        assert!((clean["tests/test_pandas_02.py"] - 0.03).abs() < 1e-9);
        assert!((clean["tests/test_unit_01.py"] - 0.04).abs() < 1e-9);
        assert!((adjusted - 0.48).abs() < 1e-9, "adjusted={adjusted}");
    }
}
