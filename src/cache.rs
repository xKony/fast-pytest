mod import_costs;
mod junit;

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub use import_costs::{
    cached_base_collection, cached_import_costs, update_import_costs_excluding, CollectionSample,
};
pub use junit::parse_junit_durations;

use crate::json::{parse_flat_json_map, push_json_string};
use crate::pytest_config::scan_pytest_short_flags;

/// Cached per-file test durations (in seconds), keyed by normalized relative path.
///
/// Metadata entries (such as smoothed worker startup and static shard overhead) use the
/// `__meta__/` prefix so the on-disk file stays a backwards-compatible flat JSON object
/// of string -> float.
pub type TimingCache = BTreeMap<String, f64>;

/// Reserved cache key for the smoothed static shard non-test overhead (seconds),
/// computed as `chunk_elapsed - sum(junit_testcase_times)`. Includes Python startup,
/// pytest init, plugin loading, module-level imports, collection, and teardown.
pub const STARTUP_OVERHEAD_KEY: &str = "__meta__/startup_overhead_secs";

/// Reserved cache key for the smoothed dynamic worker spawn + `import pytest` startup
/// time (seconds), measured up to the `READY` handshake with no test imports or collection.
pub const WORKER_STARTUP_KEY: &str = "__meta__/worker_startup_secs";

/// Reserved cache key prefix for per-library import/collection costs (seconds),
/// stored as `__meta__/import_cost/<library>`.
pub const IMPORT_COST_PREFIX: &str = "__meta__/import_cost/";

/// Reserved cache key prefix for per-file non-shared module import/parse/collect
/// durations (seconds), stored as `__meta__/file_collect/<file>` (#235).
pub const FILE_COLLECT_PREFIX: &str = "__meta__/file_collect/";

/// Reserved cache key prefix for slow parametrized test instance durations (seconds),
/// stored as `__param__/<file>::<test>[<param>]` so base-node exact matching stays untouched.
pub const PARAM_DURATION_PREFIX: &str = "__param__/";

/// Reserved cache key prefix storing the complete expected parameter instance count for
/// each cached parametrized base node (`__param_cnt__/<file>::<test>` -> N) so partial
/// shard observations never leave an expandable subset behind (#193).
pub const PARAM_COUNT_PREFIX: &str = "__param_cnt__/";

/// Reserved cache key prefix storing a deterministic 32-bit FNV-1a content fingerprint for
/// files that have cached `__param__/` entries so stale parameter IDs are never dispatched.
pub const PARAM_FILE_FP_PREFIX: &str = "__param_fp__/";

/// Reserved cache key for the baseline pytest collection overhead (seconds) observed
/// with no newly imported affinity libraries.
pub const BASE_COLLECTION_KEY: &str = "__meta__/base_collection_secs";

/// Reserved cache key storing a deterministic fingerprint of project-config `addopts`
/// selection flags (e.g. `addopts = "-m 'not stress'"` in `pyproject.toml`) so editing
/// default suite filters invalidates stale cached durations (#181).
pub const CONFIG_ADDOPTS_FP_KEY: &str = "__meta__/config_addopts_fp";

const MIN_STARTUP_OVERHEAD_SECS: f64 = 0.05;
const MAX_STARTUP_OVERHEAD_SECS: f64 = 60.0;
const STARTUP_EMA_ALPHA: f64 = 0.3;
const TIMING_EMA_ALPHA: f64 = 0.5;

/// Extract the file path portion of a pytest target (stripping any `::node_id` suffix).
pub fn target_file_key(target: &str) -> &str {
    target.split("::").next().unwrap_or(target)
}

/// Return cached parametrized `(exact_node_id, duration_secs)` pairs belonging to `base_node`
/// (stripping the [`PARAM_DURATION_PREFIX`] prefix), in sorted order.
pub fn cached_param_durations_for_base<'a>(
    cache: &'a TimingCache,
    base_node: &str,
) -> Vec<(&'a str, f64)> {
    let prefix = format!("{PARAM_DURATION_PREFIX}{base_node}[");
    cache
        .range::<str, _>((
            std::ops::Bound::Included(prefix.as_str()),
            std::ops::Bound::Unbounded,
        ))
        .take_while(|(k, _)| k.starts_with(prefix.as_str()))
        .filter(|(_, v)| v.is_finite() && **v >= 0.0)
        .filter_map(|(k, &v)| k.strip_prefix(PARAM_DURATION_PREFIX).map(|id| (id, v)))
        .collect()
}

/// Return true if `cache` contains any `__param__/` entry for `file_key`.
pub fn has_cached_param_durations_for_file(cache: &TimingCache, file_key: &str) -> bool {
    let prefix = format!("{PARAM_DURATION_PREFIX}{file_key}::");
    cache
        .range::<str, _>((
            std::ops::Bound::Included(prefix.as_str()),
            std::ops::Bound::Unbounded,
        ))
        .next()
        .is_some_and(|(k, _)| k.starts_with(prefix.as_str()))
}

/// Compute a deterministic 32-bit FNV-1a content fingerprint fitting losslessly in `f64`
/// (matching `{:.4}` JSON cache serialization).
pub fn content_fingerprint_f64(bytes: &[u8]) -> f64 {
    let mut hash: u32 = 2_166_136_261;
    for &byte in bytes {
        hash ^= u32::from(byte);
        hash = hash.wrapping_mul(16_777_619);
    }
    f64::from(hash.max(1))
}

/// Return true if the cached content fingerprint for `file_key` matches `current_bytes`.
pub fn param_file_fingerprint_matches(
    cache: &TimingCache,
    file_key: &str,
    current_bytes: &[u8],
) -> bool {
    let fp_key = format!("{PARAM_FILE_FP_PREFIX}{file_key}");
    let Some(&cached_fp) = cache.get(&fp_key) else {
        return false;
    };
    if !cached_fp.is_finite() || cached_fp <= 0.0 {
        return false;
    }
    (cached_fp - content_fingerprint_f64(current_bytes)).abs() < 0.5
}

/// Extract the parametrized base node ID (e.g. `tests/test_p.py::test_slow`) from an
/// exact parametrized node ID (`tests/test_p.py::test_slow[arg]`). Returns `None` if
/// `param_id` does not contain a `::` separator followed by `[`.
pub fn param_base_node(param_id: &str) -> Option<&str> {
    let sep_idx = param_id.find("::")?;
    let rest = &param_id[sep_idx + 2..];
    let bracket_idx = rest.find('[')?;
    let base = &param_id[..sep_idx + 2 + bracket_idx];
    (!rest[..bracket_idx].trim().is_empty()).then_some(base)
}

/// Return the recorded expected parameter instance count for `base_node` when present
/// and valid (`>= 2` exact integer).
pub fn cached_param_count_for_base(cache: &TimingCache, base_node: &str) -> Option<usize> {
    let key = format!("{PARAM_COUNT_PREFIX}{base_node}");
    let &val = cache.get(&key)?;
    if !val.is_finite() || val < 2.0 {
        return None;
    }
    let rounded = val.round();
    ((val - rounded).abs() < 0.01).then_some(rounded as usize)
}

fn remove_param_base_entries(cache: &mut TimingCache, base_node: &str) {
    let prefix = format!("{PARAM_DURATION_PREFIX}{base_node}[");
    let to_remove: Vec<String> = cache
        .range::<str, _>((
            std::ops::Bound::Included(prefix.as_str()),
            std::ops::Bound::Unbounded,
        ))
        .take_while(|(k, _)| k.starts_with(prefix.as_str()))
        .map(|(k, _)| k.clone())
        .collect();
    for key in to_remove {
        cache.remove(&key);
    }
    cache.remove(&format!("{PARAM_COUNT_PREFIX}{base_node}"));
}

fn cached_param_bases_for_file(cache: &TimingCache, file_key: &str) -> BTreeSet<String> {
    let mut bases = BTreeSet::new();
    let dur_prefix = format!("{PARAM_DURATION_PREFIX}{file_key}::");
    for (k, _) in cache
        .range::<str, _>((
            std::ops::Bound::Included(dur_prefix.as_str()),
            std::ops::Bound::Unbounded,
        ))
        .take_while(|(k, _)| k.starts_with(dur_prefix.as_str()))
    {
        if let Some(base) = k
            .strip_prefix(PARAM_DURATION_PREFIX)
            .and_then(param_base_node)
        {
            bases.insert(base.to_string());
        }
    }
    let cnt_prefix = format!("{PARAM_COUNT_PREFIX}{file_key}::");
    for (k, _) in cache
        .range::<str, _>((
            std::ops::Bound::Included(cnt_prefix.as_str()),
            std::ops::Bound::Unbounded,
        ))
        .take_while(|(k, _)| k.starts_with(cnt_prefix.as_str()))
    {
        if let Some(base) = k.strip_prefix(PARAM_COUNT_PREFIX) {
            bases.insert(base.to_string());
        }
    }
    bases
}

/// Merge observed parametrized node durations into `cache` under [`PARAM_DURATION_PREFIX`].
///
/// Invariants (#193):
/// - Any base node in `invalidated_param_bases` (runtime param-set mismatch) is cleared so
///   the next run executes it unsplit and re-measures a complete set.
/// - A base node in `split_param_bases` is never pruned on a partial/incomplete observation;
///   existing entries are EMA-updated only when the aggregated observations match the full
///   cached parameter set and expected count.
/// - Unsplit base nodes in `updated_file_keys` reflect complete observations, so stale
///   sibling keys are pruned and `__param_cnt__/` is updated to match.
pub fn merge_param_timings(
    cache: &mut TimingCache,
    root: &Path,
    updated_file_keys: &HashSet<&str>,
    split_param_bases: &HashSet<&str>,
    invalidated_param_bases: &BTreeSet<String>,
    param_durations: &BTreeMap<String, f64>,
) {
    let mut touched_files: HashSet<&str> = updated_file_keys.iter().copied().collect();
    for base in invalidated_param_bases {
        remove_param_base_entries(cache, base);
        touched_files.insert(target_file_key(base));
    }

    let mut observed_by_base: BTreeMap<&str, Vec<(&str, f64)>> = BTreeMap::new();
    for (param_id, &secs) in param_durations {
        if secs.is_finite() && secs >= 0.0 {
            if let Some(base) = param_base_node(param_id) {
                observed_by_base
                    .entry(base)
                    .or_default()
                    .push((param_id.as_str(), secs));
            }
        }
    }

    for &file_key in updated_file_keys {
        let existing_bases = cached_param_bases_for_file(cache, file_key);
        for base in existing_bases {
            let base_ref = base.as_str();
            if invalidated_param_bases.contains(base_ref) {
                continue;
            }
            if split_param_bases.contains(base_ref) {
                let Some(observed) = observed_by_base.get(base_ref) else {
                    // Partial or missing observation for a split base node: keep existing cache.
                    continue;
                };
                let existing_ids: HashSet<&str> = cached_param_durations_for_base(cache, base_ref)
                    .into_iter()
                    .map(|(id, _)| id)
                    .collect();
                let expected_count = cached_param_count_for_base(cache, base_ref);
                let is_complete = expected_count == Some(existing_ids.len())
                    && observed.len() == existing_ids.len()
                    && observed.iter().all(|(id, _)| existing_ids.contains(id));
                if is_complete {
                    for &(param_id, secs) in observed {
                        let key = format!("{PARAM_DURATION_PREFIX}{param_id}");
                        insert_ema(cache, &key, secs);
                    }
                }
            } else {
                // Unsplit base node ran completely in this run.
                let observed = observed_by_base.get(base_ref);
                if let Some(entries) = observed.filter(|e| e.len() >= 2) {
                    let keep_ids: HashSet<&str> = entries.iter().map(|(id, _)| *id).collect();
                    let prefix = format!("{PARAM_DURATION_PREFIX}{base_ref}[");
                    let stale: Vec<String> = cache
                        .range::<str, _>((
                            std::ops::Bound::Included(prefix.as_str()),
                            std::ops::Bound::Unbounded,
                        ))
                        .take_while(|(k, _)| k.starts_with(prefix.as_str()))
                        .filter(|(k, _)| {
                            k.strip_prefix(PARAM_DURATION_PREFIX)
                                .is_none_or(|id| !keep_ids.contains(id))
                        })
                        .map(|(k, _)| k.clone())
                        .collect();
                    for key in stale {
                        cache.remove(&key);
                    }
                } else {
                    remove_param_base_entries(cache, base_ref);
                }
            }
        }
    }

    let mut files_with_new_params: HashSet<&str> = HashSet::new();
    for (base_ref, entries) in &observed_by_base {
        if invalidated_param_bases.contains(*base_ref) || split_param_bases.contains(*base_ref) {
            continue;
        }
        if entries.len() < 2 {
            continue;
        }
        for &(param_id, secs) in entries {
            let key = format!("{PARAM_DURATION_PREFIX}{param_id}");
            insert_ema(cache, &key, secs);
        }
        cache.insert(
            format!("{PARAM_COUNT_PREFIX}{base_ref}"),
            entries.len() as f64,
        );
        let file_key = target_file_key(base_ref);
        files_with_new_params.insert(file_key);
        touched_files.insert(file_key);
    }

    for file_key in files_with_new_params {
        if let Ok(bytes) = fs::read(root.join(file_key)) {
            cache.insert(
                format!("{PARAM_FILE_FP_PREFIX}{file_key}"),
                content_fingerprint_f64(&bytes),
            );
        }
    }

    // Drop fingerprints for touched files that no longer have any cached param timings.
    for file_key in touched_files {
        if !has_cached_param_durations_for_file(cache, file_key) {
            cache.remove(&format!("{PARAM_FILE_FP_PREFIX}{file_key}"));
        }
    }
}

/// Return cached per-file non-shared module import/collect duration (seconds) for
/// `file_key`, if present and valid.
pub fn cached_file_collect_secs(cache: &TimingCache, file_key: &str) -> Option<f64> {
    let key = format!("{FILE_COLLECT_PREFIX}{file_key}");
    cache
        .get(&key)
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
}

/// Return the median cached per-file collect duration across the suite (seconds), or
/// `0.0` when no per-file collect measurements are cached. Used as the fallback for files
/// whose module-import measurement always coincided with a shared library's first import.
pub fn cached_median_file_collect_secs(cache: &TimingCache) -> f64 {
    let mut vals: Vec<f64> = cache
        .range::<str, _>((
            std::ops::Bound::Included(FILE_COLLECT_PREFIX),
            std::ops::Bound::Unbounded,
        ))
        .take_while(|(k, _)| k.starts_with(FILE_COLLECT_PREFIX))
        .filter_map(|(_, &v)| (v.is_finite() && v >= 0.0).then_some(v))
        .collect();
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        (vals[mid - 1] + vals[mid]) * 0.5
    }
}

/// Merge observed clean per-file module collect durations into `cache` under
/// [`FILE_COLLECT_PREFIX`] using EMA smoothing.
pub fn merge_file_collect_timings(
    cache: &mut TimingCache,
    file_collect_durations: &BTreeMap<String, f64>,
) {
    for (file_key, &secs) in file_collect_durations {
        if secs.is_finite() && secs >= 0.0 {
            let clamped = secs.clamp(0.0, MAX_STARTUP_OVERHEAD_SECS);
            let key = format!("{FILE_COLLECT_PREFIX}{file_key}");
            insert_ema(cache, &key, clamped);
        }
    }
}

/// Return cached `(node_id, duration_secs)` pairs belonging to `file_key` in sorted order.
pub fn cached_test_durations_for_file<'a>(
    cache: &'a TimingCache,
    file_key: &str,
) -> Vec<(&'a str, f64)> {
    let prefix = format!("{file_key}::");
    cache
        .range::<str, _>((
            std::ops::Bound::Included(prefix.as_str()),
            std::ops::Bound::Unbounded,
        ))
        .take_while(|(k, _)| k.starts_with(prefix.as_str()))
        .filter(|(_, v)| v.is_finite() && **v >= 0.0)
        .map(|(k, &v)| (k.as_str(), v))
        .collect()
}

/// Merge a completed run's observed per-file and per-test durations into `cache`
/// using EMA smoothing, pruning stale per-test keys for files whose tests were
/// freshly recorded in this run.
pub fn merge_run_timings(
    cache: &mut TimingCache,
    file_durations: &BTreeMap<String, f64>,
    test_durations: &BTreeMap<String, f64>,
) {
    for (file_key, &secs) in file_durations {
        if secs.is_finite() && secs >= 0.0 {
            insert_ema(cache, file_key, secs);
        }
    }

    if !test_durations.is_empty() {
        let updated_files: HashSet<&str> =
            test_durations.keys().map(|k| target_file_key(k)).collect();
        let mut stale_keys: Vec<String> = Vec::new();
        for file_key in updated_files {
            let prefix = format!("{file_key}::");
            stale_keys.extend(
                cache
                    .range::<str, _>((
                        std::ops::Bound::Included(prefix.as_str()),
                        std::ops::Bound::Unbounded,
                    ))
                    .take_while(|(k, _)| k.starts_with(prefix.as_str()))
                    .filter(|(k, _)| !test_durations.contains_key(*k))
                    .map(|(k, _)| k.clone()),
            );
        }
        for stale in stale_keys {
            cache.remove(&stale);
        }

        for (test_key, &secs) in test_durations {
            if secs.is_finite() && secs >= 0.0 {
                insert_ema(cache, test_key, secs);
            }
        }
    }
}

fn insert_ema(cache: &mut TimingCache, key: &str, observed: f64) {
    if let Some(slot) = cache.get_mut(key) {
        *slot = if slot.is_finite() && *slot >= 0.0 {
            (1.0 - TIMING_EMA_ALPHA) * *slot + TIMING_EMA_ALPHA * observed
        } else {
            observed
        };
    } else {
        cache.insert(key.to_string(), observed);
    }
}

/// Return the cached static shard overhead estimate (in seconds), if present and valid.
pub fn cached_startup_overhead(cache: &TimingCache) -> Option<f64> {
    cached_positive_meta(cache, STARTUP_OVERHEAD_KEY)
}

/// Return the cached dynamic worker spawn + `import pytest` startup estimate (in seconds),
/// if present and valid.
pub fn cached_worker_startup(cache: &TimingCache) -> Option<f64> {
    cached_positive_meta(cache, WORKER_STARTUP_KEY)
}

fn cached_positive_meta(cache: &TimingCache, key: &str) -> Option<f64> {
    cache
        .get(key)
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
}

/// Update the smoothed static shard overhead estimate in `cache` from observed
/// shard samples (each computed as `wall_elapsed - sum(junit_testcase_times)`).
///
/// Uses the median of valid samples for outlier resistance, then blends with the previous
/// cached value using an exponential moving average (EMA).
pub fn update_startup_overhead(cache: &mut TimingCache, observed_samples: &[f64]) {
    update_overhead_metric(cache, STARTUP_OVERHEAD_KEY, observed_samples);
}

/// Update the smoothed dynamic worker spawn + `import pytest` startup estimate in `cache`
/// from observed `READY` handshake durations.
///
/// Kept separate from [`STARTUP_OVERHEAD_KEY`] so static import/collection times and raw
/// interpreter spawn times never overwrite each other.
pub fn update_worker_startup(cache: &mut TimingCache, observed_samples: &[f64]) {
    update_overhead_metric(cache, WORKER_STARTUP_KEY, observed_samples);
}

fn update_overhead_metric(cache: &mut TimingCache, key: &str, observed_samples: &[f64]) {
    let mut valid: Vec<f64> = observed_samples
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .collect();
    if valid.is_empty() {
        return;
    }

    valid.sort_by(|a, b| a.total_cmp(b));
    let mid = valid.len() / 2;
    let median = if valid.len() % 2 == 1 {
        valid[mid]
    } else {
        (valid[mid - 1] + valid[mid]) * 0.5
    };
    let clamped = median.clamp(MIN_STARTUP_OVERHEAD_SECS, MAX_STARTUP_OVERHEAD_SECS);

    let updated = match cached_positive_meta(cache, key) {
        Some(prev) => (1.0 - STARTUP_EMA_ALPHA) * prev + STARTUP_EMA_ALPHA * clamped,
        None => clamped,
    };
    cache.insert(key.to_string(), updated);
}

/// Returns true if pytest args contain early-exit, inspection, dry-run, or
/// failure-stateful flags that must never update timing caches — even when configured
/// in project-level `addopts`.
pub fn has_non_cacheable_config_flags(extra_args: &[String]) -> bool {
    let mut iter = extra_args.iter();
    while let Some(arg) = iter.next() {
        let s = arg.as_str();
        match s {
            "--" => break,
            "-h"
            | "--help"
            | "-V"
            | "--version"
            | "--fixtures"
            | "--funcargs"
            | "--fixtures-per-test"
            | "--markers"
            | "--cache-show"
            | "-x"
            | "--exitfirst"
            | "--lf"
            | "--last-failed"
            | "--ff"
            | "--failed-first"
            | "--collect-only"
            | "--co"
            | "--setup-only"
            | "--setup-plan"
            | "--sw"
            | "--stepwise"
            | "--sw-skip"
            | "--stepwise-skip"
            | "--sw-reset"
            | "--stepwise-reset" => return true,
            "--maxfail" => {
                if iter.next().map(String::as_str) != Some("0") {
                    return true;
                }
            }
            _ => {
                if s.starts_with("--cache-show=")
                    || s.strip_prefix("--maxfail=").is_some_and(|val| val != "0")
                {
                    return true;
                }
                let scan = scan_pytest_short_flags(s);
                if scan.has_fail_fast || scan.has_inspection {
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

/// Returns true if pytest args contain test-selection filters (`-k`, `-m`, `--deselect`,
/// `--ignore`, `--ignore-glob`).
pub fn has_selection_flags(extra_args: &[String]) -> bool {
    let mut iter = extra_args.iter();
    while let Some(arg) = iter.next() {
        let s = arg.as_str();
        match s {
            "--" => break,
            "-k" | "-m" | "--deselect" | "--ignore" | "--ignore-glob" => return true,
            _ => {
                if s.starts_with("--deselect=")
                    || s.starts_with("--ignore=")
                    || s.starts_with("--ignore-glob=")
                {
                    return true;
                }
                let scan = scan_pytest_short_flags(s);
                if scan.has_selection {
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

/// Returns true if pytest `extra_args` contain selection, early-exit, or inspection
/// flags that would execute only a subset of tests (or none at all) and therefore
/// poison full-file timing caches.
pub fn has_partial_run_flags(extra_args: &[String]) -> bool {
    has_non_cacheable_config_flags(extra_args) || has_selection_flags(extra_args)
}

/// Compute a deterministic fingerprint for project-config `addopts` when they contain
/// selection flags (e.g. `addopts = "-m 'not stress'"`), or `None` when no selection
/// flags are present.
pub fn config_addopts_fingerprint(addopts: &[String]) -> Option<f64> {
    if !has_selection_flags(addopts) {
        return None;
    }
    // 32-bit FNV-1a fits losslessly in IEEE-754 f64 and `{:.4}` JSON serialization.
    let mut hash: u32 = 2_166_136_261;
    for token in addopts {
        for byte in token.as_bytes() {
            hash ^= u32::from(*byte);
            hash = hash.wrapping_mul(16_777_619);
        }
        hash ^= 0u32;
        hash = hash.wrapping_mul(16_777_619);
    }
    Some(f64::from(hash.max(1)))
}

/// Clear `cache` if its recorded config `addopts` fingerprint does not match `expected_fp`.
pub fn sync_cache_config_addopts(cache: &mut TimingCache, expected_fp: Option<f64>) {
    let cached_fp = cache
        .get(CONFIG_ADDOPTS_FP_KEY)
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0);
    let matches = match (cached_fp, expected_fp) {
        (None, None) => true,
        (Some(a), Some(b)) => (a - b).abs() < 0.5,
        _ => false,
    };
    if !matches {
        cache.clear();
    }
}

/// Persist or clear the config `addopts` fingerprint metadata entry in `cache`.
pub fn set_cache_config_addopts_fp(cache: &mut TimingCache, fp: Option<f64>) {
    match fp {
        Some(val) => {
            cache.insert(CONFIG_ADDOPTS_FP_KEY.to_string(), val);
        }
        None => {
            cache.remove(CONFIG_ADDOPTS_FP_KEY);
        }
    }
}

/// Write `content` to `path` atomically via a unique sibling temp file and rename.
pub(crate) fn write_file_atomic(
    path: &Path,
    content: &str,
    default_name: &str,
    label: &str,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create {label} directory {}: {e}",
                    parent.display()
                )
            })?;
        }
    }

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(default_name);
    let tmp_name = format!(".{file_name}.tmp-{}-{nanos}-{seq}", std::process::id());
    let tmp_path = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    };

    fs::write(&tmp_path, content)
        .map_err(|e| format!("failed to write temp {label} {}: {e}", tmp_path.display()))?;

    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("failed to replace {label} {}: {e}", path.display()));
    }

    Ok(())
}

/// Load timing cache from JSON file, returning an empty map if missing or unreadable.
pub fn load_cache(path: &Path) -> TimingCache {
    let Ok(content) = fs::read_to_string(path) else {
        return BTreeMap::new();
    };
    parse_flat_json_map(&content)
}

/// Save timing cache atomically as a flat, deterministic JSON object.
pub fn save_cache(path: &Path, cache: &TimingCache) -> Result<(), String> {
    let mut out = String::with_capacity(cache.len() * 48 + 4);
    out.push_str("{\n");
    let total = cache.len();
    for (idx, (key, secs)) in cache.iter().enumerate() {
        let comma = if idx + 1 < total { "," } else { "" };
        out.push_str("  ");
        push_json_string(&mut out, key);
        let _ = writeln!(out, ": {secs:.4}{comma}");
    }
    out.push_str("}\n");

    write_file_atomic(path, &out, ".fast-pytest-cache.json", "cache")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_run_timings_should_ema_smooth_and_prune_stale_test_keys() {
        let mut cache = TimingCache::new();
        cache.insert("tests/test_a.py".to_string(), 2.0);
        cache.insert("tests/test_a.py::test_keep".to_string(), 1.0);
        cache.insert("tests/test_a.py::test_removed".to_string(), 1.0);
        cache.insert("tests/test_other.py::test_untouched".to_string(), 0.5);

        let mut files = BTreeMap::new();
        files.insert("tests/test_a.py".to_string(), 4.0);
        let mut tests = BTreeMap::new();
        tests.insert("tests/test_a.py::test_keep".to_string(), 3.0);
        tests.insert("tests/test_a.py::test_new".to_string(), 1.0);

        merge_run_timings(&mut cache, &files, &tests);

        // EMA (alpha = 0.5): 0.5 * 2.0 + 0.5 * 4.0 = 3.0; 0.5 * 1.0 + 0.5 * 3.0 = 2.0
        assert!((cache["tests/test_a.py"] - 3.0).abs() < 1e-6);
        assert!((cache["tests/test_a.py::test_keep"] - 2.0).abs() < 1e-6);
        assert!((cache["tests/test_a.py::test_new"] - 1.0).abs() < 1e-6);
        assert!(!cache.contains_key("tests/test_a.py::test_removed"));
        assert!(cache.contains_key("tests/test_other.py::test_untouched"));
    }

    #[test]
    fn has_partial_run_flags_should_detect_selection_and_early_exit_flags() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        assert!(has_partial_run_flags(&to_vec(&["-k", "test_one"])));
        assert!(has_partial_run_flags(&to_vec(&["-ktest_one"])));
        assert!(has_partial_run_flags(&to_vec(&["-m", "smoke"])));
        assert!(has_partial_run_flags(&to_vec(&["-msmoke"])));
        assert!(has_partial_run_flags(&to_vec(&["-x"])));
        assert!(has_partial_run_flags(&to_vec(&["-qx"])));
        assert!(has_partial_run_flags(&to_vec(&["-qxs"])));
        assert!(has_partial_run_flags(&to_vec(&["-qk", "test_one"])));
        assert!(has_partial_run_flags(&to_vec(&["-qktest_one"])));
        assert!(has_partial_run_flags(&to_vec(&["-qmsmoke"])));
        assert!(has_partial_run_flags(&to_vec(&[
            "-q", "-p", "no:xdist", "-qx"
        ])));
        assert!(has_partial_run_flags(&to_vec(&["--exitfirst"])));
        assert!(has_partial_run_flags(&to_vec(&["--maxfail", "2"])));
        assert!(has_partial_run_flags(&to_vec(&["--maxfail=1"])));
        assert!(has_partial_run_flags(&to_vec(&["--lf"])));
        assert!(has_partial_run_flags(&to_vec(&["--last-failed"])));
        assert!(has_partial_run_flags(&to_vec(&["--ff"])));
        assert!(has_partial_run_flags(&to_vec(&["--failed-first"])));
        assert!(has_partial_run_flags(&to_vec(&["--collect-only"])));
        assert!(has_partial_run_flags(&to_vec(&["--co"])));
        assert!(has_partial_run_flags(&to_vec(&[
            "--deselect",
            "tests/test_big.py::test_slow"
        ])));
        assert!(has_partial_run_flags(&to_vec(&[
            "--deselect=tests/test_big.py::test_slow"
        ])));
        assert!(has_partial_run_flags(&to_vec(&["--ignore", "tests/slow"])));
        assert!(has_partial_run_flags(&to_vec(&["--ignore=tests/slow"])));
        assert!(has_partial_run_flags(&to_vec(&[
            "--ignore-glob",
            "*_slow.py"
        ])));
        assert!(has_partial_run_flags(&to_vec(&["--ignore-glob=*_slow.py"])));
        assert!(has_partial_run_flags(&to_vec(&["--setup-only"])));
        assert!(has_partial_run_flags(&to_vec(&["--setup-plan"])));
        assert!(has_partial_run_flags(&to_vec(&["--sw"])));
        assert!(has_partial_run_flags(&to_vec(&["--stepwise"])));
        assert!(has_partial_run_flags(&to_vec(&["--sw-skip"])));
        assert!(has_partial_run_flags(&to_vec(&["--stepwise-skip"])));
        assert!(has_partial_run_flags(&to_vec(&["--sw-reset"])));
        assert!(has_partial_run_flags(&to_vec(&["--stepwise-reset"])));
        assert!(!has_partial_run_flags(&to_vec(&["--setup-show"])));
        assert!(has_partial_run_flags(&to_vec(&["--maxfail"])));
        assert!(has_partial_run_flags(&to_vec(&[
            "--maxfail=0",
            "--deselect=tests/test_a.py::test_one"
        ])));

        assert!(!has_partial_run_flags(&to_vec(&["--maxfail=0"])));
        assert!(!has_partial_run_flags(&to_vec(&["--maxfail", "0", "-q"])));
        assert!(!has_partial_run_flags(&to_vec(&[
            "-q",
            "--tb=short",
            "-rx"
        ])));
        assert!(!has_partial_run_flags(&to_vec(&["-qrx"])));
        assert!(!has_partial_run_flags(&to_vec(&["-qr", "x"])));
        assert!(!has_partial_run_flags(&to_vec(&["-o", "-x"])));
        assert!(!has_partial_run_flags(&to_vec(&["-pno:xdist"])));
        assert!(!has_partial_run_flags(&to_vec(&["-ctox.ini"])));
        assert!(!has_partial_run_flags(&to_vec(&["-Wignore"])));
        assert!(!has_partial_run_flags(&to_vec(&["-n", "auto"])));
        assert!(!has_partial_run_flags(&to_vec(&["--", "-x"])));
        assert!(!has_partial_run_flags(&[]));

        // Inspection/reporting flags exit without executing tests and must not update timings.
        for flag in [
            "--help",
            "-h",
            "-qh",
            "--fixtures",
            "--funcargs",
            "--fixtures-per-test",
            "--markers",
            "--cache-show",
            "--cache-show=*",
            "--version",
            "-V",
        ] {
            assert!(
                has_partial_run_flags(&to_vec(&[flag])),
                "expected inspection flag {flag} to disable timing updates"
            );
        }
        assert!(!has_partial_run_flags(&to_vec(&["-q", "--tb=short"])));
    }

    #[test]
    fn save_cache_should_create_parent_dirs_and_roundtrip_atomically() {
        let root = crate::process::TempDir::create().expect("create temp dir");
        let cache_path = root.path().join("nested").join("dir").join("timings.json");

        let mut cache = BTreeMap::new();
        cache.insert("tests/test_a.py".to_string(), 1.25);
        save_cache(&cache_path, &cache).expect("initial save_cache");

        // Overwrite existing file atomically with updated values, including control characters.
        cache.insert("tests/test_b.py".to_string(), 2.5);
        cache.insert("tests/line\n\t\r\x07.py".to_string(), 0.75);
        save_cache(&cache_path, &cache).expect("overwrite save_cache");

        let loaded = load_cache(&cache_path);
        assert_eq!(loaded.len(), 3);
        assert!((loaded["tests/test_a.py"] - 1.25).abs() < 1e-6);
        assert!((loaded["tests/test_b.py"] - 2.5).abs() < 1e-6);
        assert!((loaded["tests/line\n\t\r\x07.py"] - 0.75).abs() < 1e-6);

        // No leftover temp files in parent directory.
        let leftover: Vec<_> = fs::read_dir(cache_path.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(leftover, vec!["timings.json".to_string()]);
    }

    #[test]
    fn update_startup_overhead_should_use_median_clamp_and_ema_smooth() {
        let mut cache = TimingCache::new();
        assert_eq!(cached_startup_overhead(&cache), None);

        // Outlier sample (9.0s) should not dominate the median of [0.4, 0.6, 9.0] = 0.6.
        update_startup_overhead(&mut cache, &[9.0, 0.4, 0.6, f64::NAN, -1.0]);
        let first = cached_startup_overhead(&cache).expect("expected initial startup overhead");
        assert!((first - 0.6).abs() < 1e-6, "got {first}");

        // Second update blends with EMA (0.7 * 0.6 + 0.3 * 1.0 = 0.72).
        update_startup_overhead(&mut cache, &[1.0, 1.0]);
        let second = cached_startup_overhead(&cache).expect("expected smoothed startup overhead");
        assert!((second - 0.72).abs() < 1e-6, "got {second}");

        // Tiny observed values are clamped to the minimum floor (0.05s).
        let mut tiny_cache = TimingCache::new();
        update_startup_overhead(&mut tiny_cache, &[0.0]);
        assert!(
            (cached_startup_overhead(&tiny_cache).unwrap() - MIN_STARTUP_OVERHEAD_SECS).abs()
                < 1e-6
        );
    }

    #[test]
    fn update_worker_startup_and_static_overhead_should_stay_separate() {
        let mut cache = TimingCache::new();
        update_worker_startup(&mut cache, &[0.35, 0.45]);
        update_startup_overhead(&mut cache, &[3.2, 3.6]);

        assert!((cached_worker_startup(&cache).unwrap() - 0.40).abs() < 1e-6);
        assert!((cached_startup_overhead(&cache).unwrap() - 3.40).abs() < 1e-6);

        // Updating one with empty samples must not affect the other.
        update_worker_startup(&mut cache, &[]);
        update_startup_overhead(&mut cache, &[]);
        assert!((cached_worker_startup(&cache).unwrap() - 0.40).abs() < 1e-6);
        assert!((cached_startup_overhead(&cache).unwrap() - 3.40).abs() < 1e-6);

        // Updating static overhead must not alter worker startup.
        update_startup_overhead(&mut cache, &[5.0]);
        assert!((cached_worker_startup(&cache).unwrap() - 0.40).abs() < 1e-6);
        assert!((cached_startup_overhead(&cache).unwrap() - 3.88).abs() < 1e-6);
    }

    #[test]
    fn config_addopts_fingerprint_and_sync_should_invalidate_when_selection_changes() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let plain = to_vec(&["-q", "--strict-markers"]);
        let filter_a = to_vec(&["-m", "not stress"]);
        let filter_b = to_vec(&["-m", "not slow"]);

        assert_eq!(config_addopts_fingerprint(&plain), None);
        let fp_a = config_addopts_fingerprint(&filter_a).expect("expected fingerprint");
        let fp_b = config_addopts_fingerprint(&filter_b).expect("expected fingerprint");
        assert_ne!(fp_a, fp_b);
        assert!(has_selection_flags(&filter_a));
        assert!(!has_non_cacheable_config_flags(&filter_a));
        assert!(has_non_cacheable_config_flags(&to_vec(&["-x"])));

        let mut cache = TimingCache::new();
        cache.insert("tests/test_a.py".to_string(), 1.2);
        set_cache_config_addopts_fp(&mut cache, Some(fp_a));

        // Same config addopts retains cache.
        sync_cache_config_addopts(&mut cache, Some(fp_a));
        assert!(cache.contains_key("tests/test_a.py"));

        // Different config addopts clears stale timings.
        sync_cache_config_addopts(&mut cache, Some(fp_b));
        assert!(cache.is_empty());

        // Removing selection flags from config addopts clears previous filtered cache.
        cache.insert("tests/test_a.py".to_string(), 1.2);
        set_cache_config_addopts_fp(&mut cache, Some(fp_a));
        sync_cache_config_addopts(&mut cache, None);
        assert!(cache.is_empty());
    }

    #[test]
    fn merge_param_timings_should_persist_fingerprint_and_prune_stale_params() {
        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let file_path = tmp.path().join("tests").join("test_param.py");
        fs::create_dir_all(file_path.parent().unwrap()).unwrap();
        let initial_src = b"def test_slow(x): pass\n";
        fs::write(&file_path, initial_src).unwrap();

        let mut cache = TimingCache::new();
        let updated: HashSet<&str> = ["tests/test_param.py"].into_iter().collect();
        let empty_split = HashSet::new();
        let empty_invalidated = BTreeSet::new();
        let params = BTreeMap::from([
            ("tests/test_param.py::test_slow[0]".to_string(), 0.5),
            ("tests/test_param.py::test_slow[1]".to_string(), 0.7),
        ]);
        merge_param_timings(
            &mut cache,
            tmp.path(),
            &updated,
            &empty_split,
            &empty_invalidated,
            &params,
        );

        assert!(has_cached_param_durations_for_file(
            &cache,
            "tests/test_param.py"
        ));
        assert_eq!(
            cached_param_count_for_base(&cache, "tests/test_param.py::test_slow"),
            Some(2)
        );
        assert!(param_file_fingerprint_matches(
            &cache,
            "tests/test_param.py",
            initial_src
        ));
        assert!(!param_file_fingerprint_matches(
            &cache,
            "tests/test_param.py",
            b"def test_slow(x): return 1\n"
        ));
        let loaded = cached_param_durations_for_base(&cache, "tests/test_param.py::test_slow");
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].0, "tests/test_param.py::test_slow[0]");

        // Updating the unsplit file with no slow params prunes params, count, and fingerprint.
        merge_param_timings(
            &mut cache,
            tmp.path(),
            &updated,
            &empty_split,
            &empty_invalidated,
            &BTreeMap::new(),
        );
        assert!(!has_cached_param_durations_for_file(
            &cache,
            "tests/test_param.py"
        ));
        assert_eq!(
            cached_param_count_for_base(&cache, "tests/test_param.py::test_slow"),
            None
        );
        assert!(!param_file_fingerprint_matches(
            &cache,
            "tests/test_param.py",
            initial_src
        ));
    }

    #[test]
    fn merge_param_timings_should_not_prune_split_base_on_partial_observation() {
        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let file_path = tmp.path().join("tests").join("test_param.py");
        fs::create_dir_all(file_path.parent().unwrap()).unwrap();
        let src = b"def test_slow(x): pass\n";
        fs::write(&file_path, src).unwrap();

        let mut cache = TimingCache::new();
        let updated: HashSet<&str> = ["tests/test_param.py"].into_iter().collect();
        let empty_split = HashSet::new();
        let empty_invalidated = BTreeSet::new();
        let full_params = BTreeMap::from([
            ("tests/test_param.py::test_slow[0]".to_string(), 0.5),
            ("tests/test_param.py::test_slow[1]".to_string(), 0.7),
            ("tests/test_param.py::test_slow[2]".to_string(), 0.9),
        ]);
        merge_param_timings(
            &mut cache,
            tmp.path(),
            &updated,
            &empty_split,
            &empty_invalidated,
            &full_params,
        );

        let split_bases: HashSet<&str> = ["tests/test_param.py::test_slow"].into_iter().collect();
        let partial = BTreeMap::from([("tests/test_param.py::test_slow[0]".to_string(), 0.8)]);
        merge_param_timings(
            &mut cache,
            tmp.path(),
            &updated,
            &split_bases,
            &empty_invalidated,
            &partial,
        );

        assert_eq!(
            cached_param_durations_for_base(&cache, "tests/test_param.py::test_slow").len(),
            3
        );
        assert_eq!(
            cached_param_count_for_base(&cache, "tests/test_param.py::test_slow"),
            Some(3)
        );
        // Incomplete observation must not overwrite duration either.
        let d0 = cached_param_durations_for_base(&cache, "tests/test_param.py::test_slow")[0].1;
        assert!((d0 - 0.5).abs() < 1e-6);

        // Runtime invalidation removes the base node cleanly so next run runs unsplit.
        let invalidated: BTreeSet<String> = ["tests/test_param.py::test_slow".to_string()]
            .into_iter()
            .collect();
        merge_param_timings(
            &mut cache,
            tmp.path(),
            &updated,
            &split_bases,
            &invalidated,
            &partial,
        );
        assert!(!has_cached_param_durations_for_file(
            &cache,
            "tests/test_param.py"
        ));
        assert_eq!(
            cached_param_count_for_base(&cache, "tests/test_param.py::test_slow"),
            None
        );
        assert!(!param_file_fingerprint_matches(
            &cache,
            "tests/test_param.py",
            src
        ));
    }

    #[test]
    fn merge_file_collect_timings_should_ema_smooth_and_compute_median() {
        let mut cache = TimingCache::new();
        assert_eq!(cached_median_file_collect_secs(&cache), 0.0);

        merge_file_collect_timings(
            &mut cache,
            &BTreeMap::from([
                ("tests/test_a.py".to_string(), 0.02),
                ("tests/test_b.py".to_string(), 0.06),
                ("tests/test_c.py".to_string(), 0.10),
            ]),
        );
        assert!((cached_file_collect_secs(&cache, "tests/test_b.py").unwrap() - 0.06).abs() < 1e-9);
        assert!((cached_median_file_collect_secs(&cache) - 0.06).abs() < 1e-9);

        // EMA (alpha = 0.5): 0.5 * 0.06 + 0.5 * 0.14 = 0.10
        merge_file_collect_timings(
            &mut cache,
            &BTreeMap::from([("tests/test_b.py".to_string(), 0.14)]),
        );
        assert!((cached_file_collect_secs(&cache, "tests/test_b.py").unwrap() - 0.10).abs() < 1e-9);
    }
}
