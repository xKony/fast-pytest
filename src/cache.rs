use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::reports::{find_tag_end, for_each_xml_attr};
use crate::worker::push_json_string;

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

/// Reserved cache key for the baseline pytest collection overhead (seconds) observed
/// with no newly imported affinity libraries.
pub const BASE_COLLECTION_KEY: &str = "__meta__/base_collection_secs";

const MIN_STARTUP_OVERHEAD_SECS: f64 = 0.05;
const MAX_STARTUP_OVERHEAD_SECS: f64 = 60.0;
const STARTUP_EMA_ALPHA: f64 = 0.3;
const IMPORT_COST_EMA_ALPHA: f64 = 0.3;
const TIMING_EMA_ALPHA: f64 = 0.5;
const IMPORT_PRIOR_RIDGE: f64 = 0.05;
const BASE_PRIOR_RIDGE_NO_EMPTY: f64 = 0.5;
const IMPORT_NEW_RIDGE: f64 = 1e-3;
const BASE_NEW_RIDGE: f64 = 0.05;
const IMPORT_FIT_MAX_ITERS: usize = 60;
const IMPORT_FIT_TOL: f64 = 1e-6;
const CONTRADICTION_MIN_SECS: f64 = 0.15;
const CONTRADICTION_RATIO: f64 = 0.85;

fn is_lower_bound_contradiction(prior: f64, observed_upper: f64) -> bool {
    prior - observed_upper > CONTRADICTION_MIN_SECS && observed_upper < prior * CONTRADICTION_RATIO
}

/// One Python process's newly imported affinity libraries paired with its measured
/// `_TimingPlugin` collection duration (seconds).
#[derive(Debug, Clone, PartialEq)]
pub struct CollectionSample {
    pub imports: Vec<String>,
    pub secs: f64,
}

/// Per-file and per-test durations parsed from a shard's JUnit XML output.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ParsedJunitDurations {
    /// Total duration per normalized test file key (e.g. `"tests/test_a.py"`).
    pub file_durations: BTreeMap<String, f64>,
    /// Total duration per base pytest node ID (e.g. `"tests/test_a.py::test_fn"` or
    /// `"tests/test_a.py::TestClass::test_method"`), with parametrized variants
    /// (`test_fn[...]`) summed under their base node ID.
    pub test_durations: BTreeMap<String, f64>,
}

/// Extract the file path portion of a pytest target (stripping any `::node_id` suffix).
pub fn target_file_key(target: &str) -> &str {
    target.split("::").next().unwrap_or(target)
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
        let updated_files: std::collections::HashSet<&str> =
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

/// Return cached per-library import/collection cost estimates (seconds) stored under
/// [`IMPORT_COST_PREFIX`].
pub fn cached_import_costs(cache: &TimingCache) -> BTreeMap<String, f64> {
    cache
        .range::<str, _>((
            std::ops::Bound::Included(IMPORT_COST_PREFIX),
            std::ops::Bound::Unbounded,
        ))
        .take_while(|(k, _)| k.starts_with(IMPORT_COST_PREFIX))
        .filter_map(|(k, &v)| {
            if !v.is_finite() || v < 0.0 {
                return None;
            }
            let lib = k.strip_prefix(IMPORT_COST_PREFIX)?;
            (!lib.is_empty()).then(|| (lib.to_string(), v))
        })
        .collect()
}

/// Return the cached baseline pytest collection overhead (seconds), if present and valid.
pub fn cached_base_collection(cache: &TimingCache) -> Option<f64> {
    cache
        .get(BASE_COLLECTION_KEY)
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
}

/// Fit and EMA-smooth per-library import/collection costs and baseline collection overhead
/// from observed `CollectionSample`s using non-negative projected coordinate descent.
///
/// Only libraries appearing in `samples` are updated; previously cached libraries absent
/// from a partial (e.g. `--changed`) run remain untouched.
pub fn update_import_costs(cache: &mut TimingCache, samples: &[CollectionSample]) {
    let valid_samples: Vec<(&[String], f64)> = samples
        .iter()
        .filter(|s| s.secs.is_finite() && s.secs >= 0.0)
        .map(|s| {
            (
                s.imports.as_slice(),
                s.secs.clamp(0.0, MAX_STARTUP_OVERHEAD_SECS),
            )
        })
        .collect();
    if valid_samples.is_empty() {
        return;
    }

    let num_rows = valid_samples.len();
    let mut lib_row_counts: std::collections::BTreeMap<&str, usize> =
        std::collections::BTreeMap::new();
    let mut lib_min_raw_y: HashMap<&str, f64> = HashMap::new();
    let mut min_raw_y_all = f64::INFINITY;
    let mut has_truly_empty_sample = false;
    let mut deduped_samples: Vec<(Vec<&str>, f64)> = Vec::with_capacity(num_rows);

    for &(imports, y) in &valid_samples {
        min_raw_y_all = min_raw_y_all.min(y);
        let mut unique: Vec<&str> = imports
            .iter()
            .map(String::as_str)
            .filter(|s| !s.is_empty())
            .collect();
        unique.sort_unstable();
        unique.dedup();
        if unique.is_empty() {
            has_truly_empty_sample = true;
        }
        for &imp in &unique {
            *lib_row_counts.entry(imp).or_insert(0) += 1;
            lib_min_raw_y
                .entry(imp)
                .and_modify(|cur| *cur = cur.min(y))
                .or_insert(y);
        }
        deduped_samples.push((unique, y));
    }

    let existing_costs = cached_import_costs(cache);
    let base_prior = cached_base_collection(cache);

    // Partition libraries into active (identifiable in this batch), frozen (ubiquitous
    // with a non-contradicted prior), and excluded (unidentifiable without a prior, or
    // ubiquitous with a prior contradicted by a faster observed sample).
    let mut active_libs: Vec<&str> = Vec::new();
    let mut frozen_prior_sum = 0.0_f64;
    let mut frozen_libs: HashSet<&str> = HashSet::new();
    let single_sample_multi_import = num_rows == 1 && deduped_samples[0].0.len() > 1;

    for (&lib, &count) in &lib_row_counts {
        let prior = existing_costs.get(lib).copied();
        let min_y = lib_min_raw_y.get(lib).copied().unwrap_or(f64::INFINITY);
        let directly_contradicted = prior.is_some_and(|p| is_lower_bound_contradiction(p, min_y));
        let is_ubiquitous = count == num_rows;

        if is_ubiquitous {
            match prior {
                None => {
                    // Indistinguishable from the baseline intercept; do not commit a bogus cost.
                    continue;
                }
                Some(_) if directly_contradicted => {
                    // Drop a physically impossible prior for an unidentifiable ubiquitous library
                    // so it stops poisoning future regressions and shard scoring.
                    cache.remove(&format!("{IMPORT_COST_PREFIX}{lib}"));
                    continue;
                }
                Some(p) if num_rows > 1 || single_sample_multi_import => {
                    // Hold an existing non-contradicted ubiquitous prior steady rather than
                    // letting it absorb the shared minimum collection time of sibling libraries.
                    frozen_libs.insert(lib);
                    frozen_prior_sum += p;
                    continue;
                }
                Some(_) => {
                    // Explicit single-sample, single-library partial update: allow fitting against
                    // the stiff baseline prior.
                }
            }
        }
        active_libs.push(lib);
    }

    // If no active libraries remain and there is no genuinely import-free sample, avoid
    // pushing uncached library import costs into `base_collection_secs`.
    if active_libs.is_empty() && !has_truly_empty_sample {
        return;
    }

    let lib_index: HashMap<&str, usize> = active_libs
        .iter()
        .enumerate()
        .map(|(idx, &name)| (name, idx))
        .collect();
    let base_idx = active_libs.len();
    let num_vars = base_idx + 1;

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); num_vars];
    let mut rows: Vec<(Vec<usize>, f64)> = Vec::with_capacity(num_rows);
    let mut raw_row_contradictions: Vec<Vec<usize>> = Vec::new();

    for (row_idx, (unique_imports, y_raw)) in deduped_samples.iter().enumerate() {
        let mut indices: Vec<usize> = unique_imports
            .iter()
            .filter_map(|imp| lib_index.get(imp).copied())
            .collect();
        indices.push(base_idx);
        for &var_idx in &indices {
            adj[var_idx].push(row_idx);
        }

        // Check whether the sum of all priors covering this row (including frozen ubiquitous
        // libraries) significantly exceeds the observed collection time.
        let all_libs_have_prior = unique_imports
            .iter()
            .all(|imp| frozen_libs.contains(imp) || existing_costs.contains_key(*imp));
        if all_libs_have_prior {
            if let Some(bp) = base_prior {
                let sum_p: f64 = unique_imports
                    .iter()
                    .filter_map(|imp| existing_costs.get(*imp))
                    .sum::<f64>()
                    + bp;
                if is_lower_bound_contradiction(sum_p, *y_raw) {
                    raw_row_contradictions.push(indices.clone());
                }
            }
        }

        let y_adj = (y_raw - frozen_prior_sum).max(0.0);
        rows.push((indices, y_adj));
    }

    let mut priors: Vec<Option<f64>> = Vec::with_capacity(num_vars);
    let mut min_raw_ys: Vec<f64> = Vec::with_capacity(num_vars);
    let mut directly_contradicted: Vec<bool> = vec![false; num_vars];
    let mut contradicted: Vec<bool> = vec![false; num_vars];

    for (idx, &lib) in active_libs.iter().enumerate() {
        let prior = existing_costs.get(lib).copied();
        let min_y = lib_min_raw_y.get(lib).copied().unwrap_or(f64::INFINITY);
        priors.push(prior);
        min_raw_ys.push(min_y);
        if prior.is_some_and(|p| is_lower_bound_contradiction(p, min_y)) {
            directly_contradicted[idx] = true;
            contradicted[idx] = true;
        }
    }
    priors.push(base_prior);
    min_raw_ys.push(min_raw_y_all);
    if base_prior.is_some_and(|p| is_lower_bound_contradiction(p, min_raw_y_all)) {
        directly_contradicted[base_idx] = true;
        contradicted[base_idx] = true;
    }
    for indices in raw_row_contradictions {
        for var_idx in indices {
            contradicted[var_idx] = true;
        }
    }

    let has_empty_sample = rows.iter().any(|(indices, _)| indices.len() == 1);
    let mut lambdas: Vec<f64> = Vec::with_capacity(num_vars);
    let mut w: Vec<f64> = Vec::with_capacity(num_vars);
    for (idx, &prior) in priors.iter().enumerate() {
        let is_base = idx == base_idx;
        let lam = if contradicted[idx] || prior.is_none() {
            if is_base {
                BASE_NEW_RIDGE
            } else {
                IMPORT_NEW_RIDGE
            }
        } else if is_base && !has_empty_sample {
            BASE_PRIOR_RIDGE_NO_EMPTY
        } else {
            IMPORT_PRIOR_RIDGE
        };
        lambdas.push(lam);
        w.push(if contradicted[idx] {
            0.0
        } else {
            prior.unwrap_or(0.0)
        });
    }

    let mut residuals: Vec<f64> = rows
        .iter()
        .map(|(indices, y)| y - indices.iter().map(|&idx| w[idx]).sum::<f64>())
        .collect();

    for _ in 0..IMPORT_FIT_MAX_ITERS {
        let mut max_delta = 0.0_f64;
        for var_idx in 0..num_vars {
            if adj[var_idx].is_empty() {
                continue;
            }
            let prior_val = if contradicted[var_idx] {
                0.0
            } else {
                priors[var_idx].unwrap_or(0.0)
            };
            let lam = lambdas[var_idx];
            let mut num = lam * prior_val;
            let mut den = lam;
            for &row_idx in &adj[var_idx] {
                num += residuals[row_idx] + w[var_idx];
                den += 1.0;
            }
            let new_w = (num / den).clamp(0.0, MAX_STARTUP_OVERHEAD_SECS);
            let delta = new_w - w[var_idx];
            if delta != 0.0 {
                w[var_idx] = new_w;
                for &row_idx in &adj[var_idx] {
                    residuals[row_idx] -= delta;
                }
                max_delta = max_delta.max(delta.abs());
            }
        }
        if max_delta < IMPORT_FIT_TOL {
            break;
        }
    }

    for (idx, &lib) in active_libs.iter().enumerate() {
        let updated = if contradicted[idx] {
            if directly_contradicted[idx] {
                w[idx].min(min_raw_ys[idx])
            } else {
                w[idx]
            }
        } else {
            match priors[idx] {
                Some(prev) => (1.0 - IMPORT_COST_EMA_ALPHA) * prev + IMPORT_COST_EMA_ALPHA * w[idx],
                None => w[idx],
            }
        };
        cache.insert(format!("{IMPORT_COST_PREFIX}{lib}"), updated);
    }
    let updated_base = if contradicted[base_idx] {
        if directly_contradicted[base_idx] {
            w[base_idx].min(min_raw_ys[base_idx])
        } else {
            w[base_idx]
        }
    } else {
        match priors[base_idx] {
            Some(prev) => {
                (1.0 - IMPORT_COST_EMA_ALPHA) * prev + IMPORT_COST_EMA_ALPHA * w[base_idx]
            }
            None => w[base_idx],
        }
    };
    cache.insert(BASE_COLLECTION_KEY.to_string(), updated_base);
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

/// Flags found inside a single pytest short-option cluster (e.g. `-qx`, `-rx`, `-qk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShortFlagScan {
    /// Cluster contains `-x` (`--exitfirst`) as a flag (not as an option value).
    pub(crate) has_fail_fast: bool,
    /// Cluster contains `-k` or `-m` as a selection flag.
    pub(crate) has_selection: bool,
    /// Cluster contains a non-executing inspection flag (`-h`/`-V`).
    pub(crate) has_inspection: bool,
    /// The final flag in the cluster expects a value in the next CLI argument.
    pub(crate) consumes_next: bool,
}

/// Inspect a single short-option token (e.g. `-qx`, `-rx`, `-qk`) using pytest/argparse
/// rules where value-taking short options swallow the remainder of the token or next arg.
pub(crate) fn scan_pytest_short_flags(arg: &str) -> ShortFlagScan {
    let none = ShortFlagScan {
        has_fail_fast: false,
        has_selection: false,
        has_inspection: false,
        consumes_next: false,
    };
    let Some(cluster) = arg.strip_prefix('-') else {
        return none;
    };
    if cluster.is_empty() || cluster.starts_with('-') {
        return none;
    }

    let bytes = cluster.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        let is_last = idx + 1 == bytes.len();
        match b {
            b'x' => {
                return ShortFlagScan {
                    has_fail_fast: true,
                    has_selection: false,
                    has_inspection: false,
                    consumes_next: false,
                };
            }
            b'k' | b'm' => {
                return ShortFlagScan {
                    has_fail_fast: false,
                    has_selection: true,
                    has_inspection: false,
                    consumes_next: is_last,
                };
            }
            b'h' | b'V' => {
                return ShortFlagScan {
                    has_fail_fast: false,
                    has_selection: false,
                    has_inspection: true,
                    consumes_next: false,
                };
            }
            // Value-taking pytest short options swallow the rest of the token (or next arg).
            b'r' | b'o' | b'c' | b'p' | b'W' | b'n' => {
                return ShortFlagScan {
                    has_fail_fast: false,
                    has_selection: false,
                    has_inspection: false,
                    consumes_next: is_last,
                };
            }
            _ => {}
        }
    }
    none
}

/// Returns true if pytest `extra_args` contain selection, early-exit, or inspection
/// flags that would execute only a subset of tests (or none at all) and therefore
/// poison full-file timing caches.
pub fn has_partial_run_flags(extra_args: &[String]) -> bool {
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
            | "--cache-show" => return true,
            "-k" | "-m" | "-x" | "--exitfirst" | "--lf" | "--last-failed" | "--ff"
            | "--failed-first" | "--collect-only" | "--co" | "--deselect" | "--ignore"
            | "--ignore-glob" | "--setup-only" | "--setup-plan" | "--sw" | "--stepwise"
            | "--sw-skip" | "--stepwise-skip" | "--sw-reset" | "--stepwise-reset" => {
                return true;
            }
            "--maxfail" => {
                if iter.next().map(String::as_str) != Some("0") {
                    return true;
                }
            }
            _ => {
                if s.starts_with("--deselect=")
                    || s.starts_with("--ignore=")
                    || s.starts_with("--ignore-glob=")
                    || s.starts_with("--cache-show=")
                    || s.strip_prefix("--maxfail=").is_some_and(|val| val != "0")
                {
                    return true;
                }
                let scan = scan_pytest_short_flags(s);
                if scan.has_fail_fast || scan.has_selection || scan.has_inspection {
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

/// Load timing cache from JSON file, returning an empty map if missing or unreadable.
pub fn load_cache(path: &Path) -> TimingCache {
    let Ok(content) = fs::read_to_string(path) else {
        return BTreeMap::new();
    };
    parse_flat_json_map(&content)
}

/// Save timing cache atomically as a flat, deterministic JSON object.
pub fn save_cache(path: &Path, cache: &TimingCache) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!("failed to create cache directory {}: {e}", parent.display())
            })?;
        }
    }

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

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(".fast-pytest-cache.json");
    let tmp_name = format!(".{file_name}.tmp-{}-{nanos}-{seq}", std::process::id());
    let tmp_path = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => std::path::PathBuf::from(tmp_name),
    };

    fs::write(&tmp_path, out)
        .map_err(|e| format!("failed to write temp cache {}: {e}", tmp_path.display()))?;

    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("failed to replace cache {}: {e}", path.display()));
    }

    Ok(())
}

pub(crate) struct FlatJsonParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> FlatJsonParser<'a> {
    pub(crate) fn new(src: &'a str) -> Self {
        let src = src.strip_prefix('\u{feff}').unwrap_or(src);
        Self { src, pos: 0 }
    }

    pub(crate) fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    pub(crate) fn skip_ws(&mut self) {
        let trimmed = self.rest().trim_start_matches([' ', '\t', '\r', '\n']);
        self.pos = self.src.len() - trimmed.len();
    }

    pub(crate) fn peek(&self) -> Option<u8> {
        self.src.as_bytes().get(self.pos).copied()
    }

    pub(crate) fn bump_byte(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    pub(crate) fn parse_string(&mut self) -> Option<String> {
        if self.bump_byte()? != b'"' {
            return None;
        }
        let mut out = String::new();
        let mut chars = self.rest().char_indices();
        while let Some((idx, ch)) = chars.next() {
            match ch {
                '"' => {
                    self.pos += idx + 1;
                    return Some(out);
                }
                '\\' => {
                    let (_, esc) = chars.next()?;
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{0008}'),
                        'f' => out.push('\u{000C}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let code = parse_hex_u16(&mut chars)?;
                            let decoded = if (0xD800..=0xDBFF).contains(&code) {
                                // High surrogate must be followed immediately by a low surrogate.
                                let (_, backslash) = chars.next()?;
                                let (_, u_char) = chars.next()?;
                                if backslash != '\\' || u_char != 'u' {
                                    return None;
                                }
                                let low = parse_hex_u16(&mut chars)?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return None;
                                }
                                let combined = 0x10000
                                    + (((u32::from(code) - 0xD800) << 10)
                                        | (u32::from(low) - 0xDC00));
                                char::from_u32(combined)?
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return None;
                            } else {
                                char::from_u32(u32::from(code))?
                            };
                            out.push(decoded);
                        }
                        _ => return None,
                    }
                }
                c if (c as u32) < 0x20 => return None,
                c => out.push(c),
            }
        }
        None
    }

    pub(crate) fn parse_number_token(&mut self) -> &'a str {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if matches!(b, b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n') {
                break;
            }
            self.pos += 1;
        }
        &self.src[start..self.pos]
    }

    pub(crate) fn parse_f64_map(&mut self) -> Option<BTreeMap<String, f64>> {
        self.skip_ws();
        if self.bump_byte()? != b'{' {
            return None;
        }
        let mut map = BTreeMap::new();
        loop {
            self.skip_ws();
            match self.peek() {
                Some(b'}') => {
                    self.bump_byte();
                    return Some(map);
                }
                Some(b'"') => {}
                _ => return None,
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bump_byte()? != b':' {
                return None;
            }
            self.skip_ws();
            let val_str = self.parse_number_token();
            if let Ok(secs) = val_str.parse::<f64>() {
                if secs.is_finite() && secs >= 0.0 {
                    map.insert(key, secs);
                }
            }
            self.skip_ws();
            match self.bump_byte() {
                Some(b',') => continue,
                Some(b'}') => return Some(map),
                _ => return None,
            }
        }
    }
}

fn parse_hex_u16(chars: &mut std::str::CharIndices<'_>) -> Option<u16> {
    let mut code: u16 = 0;
    for _ in 0..4 {
        let (_, h) = chars.next()?;
        let digit = h.to_digit(16)? as u16;
        code = (code << 4) | digit;
    }
    Some(code)
}

fn parse_flat_json_map(content: &str) -> TimingCache {
    let mut map = BTreeMap::new();
    let mut parser = FlatJsonParser::new(content);
    parser.skip_ws();
    if parser.bump_byte() != Some(b'{') {
        return map;
    }

    loop {
        parser.skip_ws();
        match parser.peek() {
            Some(b'}') | None => break,
            Some(b'"') => {}
            Some(_) => break,
        }

        let Some(key) = parser.parse_string() else {
            break;
        };
        parser.skip_ws();
        if parser.bump_byte() != Some(b':') {
            break;
        }
        parser.skip_ws();

        let val_str = parser.parse_number_token();
        if let Ok(secs) = val_str.parse::<f64>() {
            if secs.is_finite() && secs >= 0.0 {
                map.insert(key, secs);
            }
        }

        parser.skip_ws();
        match parser.bump_byte() {
            Some(b',') => continue,
            Some(b'}') | None => break,
            Some(_) => break,
        }
    }

    map
}

/// Parse per-file and per-test durations from pytest's JUnit XML output.
///
/// Maps each `<testcase ... classname="..." name="..." time="...">` (or `file="..."`)
/// back to the matching file key from `shard_targets` (which may contain plain file
/// paths or split `file.py::node_id` targets) using pre-indexed lookups.
pub fn parse_junit_durations(xml: &str, shard_targets: &[String]) -> ParsedJunitDurations {
    let mut parsed = ParsedJunitDurations::default();

    // Index normalized file keys -> (file_key, dotted module path) for O(depth) lookup.
    let mut file_index: HashMap<&str, (&str, String)> = HashMap::with_capacity(shard_targets.len());
    // Index exact dotted module paths (e.g. "tests.unit.test_math") -> file key.
    let mut module_index: HashMap<String, &str> = HashMap::with_capacity(shard_targets.len());
    // Index dot-separated module suffixes (e.g. "unit.test_math", "test_math") -> file key.
    let mut suffix_index: HashMap<String, &str> = HashMap::new();

    for target in shard_targets {
        let key = target_file_key(target);
        if file_index.contains_key(key) {
            continue;
        }
        let dotted = key.strip_suffix(".py").unwrap_or(key).replace('/', ".");
        let mut rest = dotted.as_str();
        while let Some(dot) = rest.find('.') {
            rest = &rest[dot + 1..];
            if !rest.is_empty() {
                suffix_index.entry(rest.to_string()).or_insert(key);
            }
        }
        module_index.insert(dotted.clone(), key);
        file_index.insert(key, (key, dotted));
    }

    let mut cursor = xml;
    while let Some(lt_rel) = cursor.find('<') {
        let rest = &cursor[lt_rel..];
        if let Some(after_cdata) = rest.strip_prefix("<![CDATA[") {
            cursor = after_cdata
                .find("]]>")
                .map_or("", |i| &after_cdata[i + 3..]);
            continue;
        }
        if let Some(after_comment) = rest.strip_prefix("<!--") {
            cursor = after_comment
                .find("-->")
                .map_or("", |i| &after_comment[i + 3..]);
            continue;
        }
        if let Some(skip_tag) = matched_skip_xml_tag(rest) {
            cursor = skip_xml_element(rest, skip_tag);
            continue;
        }
        if !is_xml_open_tag(rest, "testcase") {
            cursor = find_tag_end(rest).map_or(&rest[1..], |end| &rest[end + 1..]);
            continue;
        }
        let Some(end) = find_tag_end(rest) else {
            break;
        };
        let tag = &rest[..end];
        cursor = &rest[end + 1..];

        let mut time_attr: Option<Cow<'_, str>> = None;
        let mut classname_attr: Option<Cow<'_, str>> = None;
        let mut file_attr: Option<Cow<'_, str>> = None;
        let mut name_attr: Option<Cow<'_, str>> = None;
        for_each_xml_attr(tag, |attr, val| match attr {
            "time" => time_attr = Some(val),
            "classname" => classname_attr = Some(val),
            "file" => file_attr = Some(val),
            "name" => name_attr = Some(val),
            _ => {}
        });

        let Some(time_str) = time_attr else {
            continue;
        };
        let Ok(secs) = time_str.as_ref().parse::<f64>() else {
            continue;
        };
        if !secs.is_finite() || secs < 0.0 {
            continue;
        }

        let matched = file_attr
            .as_deref()
            .and_then(|raw| match_file_attr(raw, &file_index))
            .map(|(key, dotted)| {
                let class_suffix = classname_attr
                    .as_deref()
                    .and_then(|cn| extract_class_suffix(cn, dotted))
                    .unwrap_or("");
                (key, class_suffix)
            })
            .or_else(|| {
                let classname = classname_attr.as_deref()?;
                match_classname_attr(classname, &module_index, &suffix_index)
            });

        if let Some((key, class_suffix)) = matched {
            *parsed.file_durations.entry(key.to_string()).or_insert(0.0) += secs;

            if let Some(raw_name) = name_attr.as_deref() {
                if let Some(node_id) = build_base_node_id(key, class_suffix, raw_name) {
                    *parsed.test_durations.entry(node_id).or_insert(0.0) += secs;
                }
            }
        }
    }

    parsed
}

const SKIP_XML_ELEMENTS: &[&str] = &["system-out", "system-err", "failure", "error", "skipped"];

fn is_xml_open_tag(rest: &str, tag_name: &str) -> bool {
    let Some(after_lt) = rest.strip_prefix('<') else {
        return false;
    };
    let Some(after_name) = after_lt.strip_prefix(tag_name) else {
        return false;
    };
    matches!(
        after_name.as_bytes().first().copied(),
        Some(b' ' | b'\t' | b'\r' | b'\n' | b'>' | b'/')
    )
}

fn matched_skip_xml_tag(rest: &str) -> Option<&'static str> {
    SKIP_XML_ELEMENTS
        .iter()
        .copied()
        .find(|tag| is_xml_open_tag(rest, tag))
}

fn skip_xml_element<'a>(rest: &'a str, tag_name: &str) -> &'a str {
    let Some(open_end) = find_tag_end(rest) else {
        return "";
    };
    if rest[..open_end].trim_end().ends_with('/') {
        return &rest[open_end + 1..];
    }
    let close_prefix = format!("</{tag_name}");
    let mut cursor = &rest[open_end + 1..];
    while let Some(lt_rel) = cursor.find('<') {
        let cur = &cursor[lt_rel..];
        if let Some(after_cdata) = cur.strip_prefix("<![CDATA[") {
            cursor = after_cdata
                .find("]]>")
                .map_or("", |i| &after_cdata[i + 3..]);
            continue;
        }
        if let Some(after_comment) = cur.strip_prefix("<!--") {
            cursor = after_comment
                .find("-->")
                .map_or("", |i| &after_comment[i + 3..]);
            continue;
        }
        if cur.starts_with(&close_prefix) {
            if let Some(gt_rel) = find_tag_end(cur) {
                let name_and_attrs = &cur[close_prefix.len()..gt_rel];
                if name_and_attrs.trim().is_empty() {
                    return &cur[gt_rel + 1..];
                }
            }
        }
        cursor = &cur[1..];
    }
    ""
}

fn build_base_node_id(file_key: &str, class_suffix: &str, raw_name: &str) -> Option<String> {
    // Group parametrized variants like `test_add[1-2]` under their base node ID `test_add`.
    let base_name = raw_name.split('[').next()?.trim();
    if base_name.is_empty() || !base_name.chars().all(|c| c.is_alphanumeric() || c == '_') {
        return None;
    }

    if class_suffix.is_empty() {
        Some(format!("{file_key}::{base_name}"))
    } else {
        let mut node =
            String::with_capacity(file_key.len() + class_suffix.len() + base_name.len() + 4);
        node.push_str(file_key);
        for part in class_suffix.split('.') {
            if !part.is_empty() {
                node.push_str("::");
                node.push_str(part);
            }
        }
        node.push_str("::");
        node.push_str(base_name);
        Some(node)
    }
}

fn extract_class_suffix<'a>(classname: &'a str, dotted: &str) -> Option<&'a str> {
    if let Some(rest) = strip_module_prefix(classname, dotted) {
        return Some(rest);
    }
    let mut suffix = dotted;
    while let Some(dot) = suffix.find('.') {
        suffix = &suffix[dot + 1..];
        if let Some(rest) = strip_module_prefix(classname, suffix) {
            return Some(rest);
        }
    }
    None
}

fn strip_module_prefix<'a>(classname: &'a str, module: &str) -> Option<&'a str> {
    if classname == module {
        Some("")
    } else {
        classname
            .strip_prefix(module)
            .and_then(|rest| rest.strip_prefix('.'))
    }
}

fn match_file_attr<'a, 'b>(
    raw: &str,
    file_index: &'b HashMap<&str, (&'a str, String)>,
) -> Option<(&'a str, &'b str)> {
    let norm: Cow<'_, str> = if raw.contains('\\') {
        Cow::Owned(raw.replace('\\', "/"))
    } else {
        Cow::Borrowed(raw)
    };
    if let Some(&(key, ref dotted)) = file_index.get(norm.as_ref()) {
        return Some((key, dotted.as_str()));
    }
    let mut rest = norm.as_ref();
    while let Some(slash) = rest.find('/') {
        rest = &rest[slash + 1..];
        if let Some(&(key, ref dotted)) = file_index.get(rest) {
            return Some((key, dotted.as_str()));
        }
    }
    None
}

fn match_classname_attr<'a, 'b>(
    classname: &'b str,
    module_index: &HashMap<String, &'a str>,
    suffix_index: &HashMap<String, &'a str>,
) -> Option<(&'a str, &'b str)> {
    // 1. Exact dotted module match or dotted prefix (e.g. "tests.unit.test_math.TestOps").
    let mut prefix = classname;
    loop {
        if let Some(&key) = module_index.get(prefix) {
            let class_suffix = classname
                .get(prefix.len()..)
                .and_then(|s| s.strip_prefix('.'))
                .unwrap_or("");
            return Some((key, class_suffix));
        }
        match prefix.rfind('.') {
            Some(dot) => prefix = &prefix[..dot],
            None => break,
        }
    }

    // 2. Suffix match when pytest omits a leading package/testpath segment.
    let mut prefix = classname;
    loop {
        if let Some(&key) = suffix_index.get(prefix) {
            let class_suffix = classname
                .get(prefix.len()..)
                .and_then(|s| s.strip_prefix('.'))
                .unwrap_or("");
            return Some((key, class_suffix));
        }
        match prefix.rfind('.') {
            Some(dot) => prefix = &prefix[..dot],
            None => break,
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_flat_json_map_should_roundtrip_entries() {
        let json = "{\n  \"tests/test_a.py\": 1.2500,\n  \"tests/test_b.py\": 0.4000\n}\n";
        let parsed = parse_flat_json_map(json);
        assert_eq!(parsed.len(), 2);
        assert!((parsed["tests/test_a.py"] - 1.25).abs() < 1e-6);
        assert!((parsed["tests/test_b.py"] - 0.40).abs() < 1e-6);
    }

    #[test]
    fn parse_flat_json_map_should_parse_single_line_json() {
        let json = r#"{"tests/test_a.py": 0.1, "tests/test_b.py":2.5,"tests/test_c.py": 0}"#;
        let parsed = parse_flat_json_map(json);
        assert_eq!(parsed.len(), 3);
        assert!((parsed["tests/test_a.py"] - 0.1).abs() < 1e-6);
        assert!((parsed["tests/test_b.py"] - 2.5).abs() < 1e-6);
        assert!((parsed["tests/test_c.py"] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn parse_flat_json_map_should_handle_whitespace_around_colon() {
        let json = "  { \n \"tests/test_a.py\" \t : \n 1.5 , \"tests/test_b.py\"  :  0.25 } ";
        let parsed = parse_flat_json_map(json);
        assert_eq!(parsed.len(), 2);
        assert!((parsed["tests/test_a.py"] - 1.5).abs() < 1e-6);
        assert!((parsed["tests/test_b.py"] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn parse_flat_json_map_should_handle_escaped_quotes_and_backslashes_in_keys() {
        let json = r#"{"a\":b": 1.25, "dir\\path\\": 3.5, "tests/test_caf\u00e9.py": 0.75}"#;
        let parsed = parse_flat_json_map(json);
        assert_eq!(parsed.len(), 3);
        assert!((parsed[r#"a":b"#] - 1.25).abs() < 1e-6);
        assert!((parsed[r"dir\path\"] - 3.5).abs() < 1e-6);
        assert!((parsed["tests/test_café.py"] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn parse_flat_json_map_should_decode_utf16_surrogate_pairs_and_literal_unicode() {
        let json = r#"{"tests/test_\uD83D\uDE00.py": 1.25, "tests/test_🚀.py": 0.5, "tests/test_\uD800\uDC00_\uDBFF\uDFFF.py": 2.0}"#;
        let parsed = parse_flat_json_map(json);
        assert_eq!(parsed.len(), 3);
        assert!((parsed["tests/test_😀.py"] - 1.25).abs() < 1e-6);
        assert!((parsed["tests/test_🚀.py"] - 0.5).abs() < 1e-6);
        assert!((parsed["tests/test_\u{10000}_\u{10FFFF}.py"] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn parse_flat_json_map_should_reject_lone_surrogates() {
        let lone_high = r#"{"bad_\uD83D.py": 1.0, "after.py": 2.0}"#;
        assert!(parse_flat_json_map(lone_high).is_empty());

        let high_then_non_low = r#"{"bad_\uD83D\u0041.py": 1.0}"#;
        assert!(parse_flat_json_map(high_then_non_low).is_empty());

        let lone_low = r#"{"bad_\uDE00.py": 1.0}"#;
        assert!(parse_flat_json_map(lone_low).is_empty());
    }

    #[test]
    fn parse_flat_json_map_should_skip_negative_and_non_numeric_values() {
        let json = r#"{"good.py": 1.0, "neg.py": -2.0, "bad.py": null, "also_good.py": 0.5}"#;
        let parsed = parse_flat_json_map(json);
        assert_eq!(parsed.len(), 2);
        assert!((parsed["good.py"] - 1.0).abs() < 1e-6);
        assert!((parsed["also_good.py"] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn parse_junit_durations_should_sum_testcases_per_file() {
        let xml = r#"
<testsuites>
  <testsuite name="pytest" tests="3">
    <testcase classname="tests.unit.test_math" name="test_add" time="0.250" />
    <testcase classname="tests.unit.test_math.TestOps" name="test_mul" time="0.750" />
    <testcase classname="tests.api.test_users" name="test_get" time="1.500" />
  </testsuite>
</testsuites>
"#;
        let files = vec![
            "tests/unit/test_math.py".to_string(),
            "tests/api/test_users.py".to_string(),
        ];
        let durations = parse_junit_durations(xml, &files);
        assert!((durations.file_durations["tests/unit/test_math.py"] - 1.0).abs() < 1e-6);
        assert!((durations.file_durations["tests/api/test_users.py"] - 1.5).abs() < 1e-6);
        assert!(
            (durations.test_durations["tests/unit/test_math.py::test_add"] - 0.25).abs() < 1e-6
        );
        assert!(
            (durations.test_durations["tests/unit/test_math.py::TestOps::test_mul"] - 0.75).abs()
                < 1e-6
        );
        assert!((durations.test_durations["tests/api/test_users.py::test_get"] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn parse_junit_durations_should_group_parametrized_variants_and_handle_node_targets() {
        let xml = r#"
<testsuites>
  <testsuite name="pytest" tests="4">
    <testcase classname="tests.test_slow" name="test_param[a-1]" time="0.400" />
    <testcase classname="tests.test_slow" name="test_param[b-2]" time="0.600" />
    <testcase classname="tests.test_slow.TestGroup" name="test_method[x]" time="0.250" />
    <testcase classname="tests.test_slow.TestGroup" name="test_method[y]" time="0.750" />
  </testsuite>
</testsuites>
"#;
        let targets = vec![
            "tests/test_slow.py::test_param".to_string(),
            "tests/test_slow.py::TestGroup::test_method".to_string(),
        ];
        let parsed = parse_junit_durations(xml, &targets);
        assert!((parsed.file_durations["tests/test_slow.py"] - 2.0).abs() < 1e-6);
        assert!((parsed.test_durations["tests/test_slow.py::test_param"] - 1.0).abs() < 1e-6);
        assert!(
            (parsed.test_durations["tests/test_slow.py::TestGroup::test_method"] - 1.0).abs()
                < 1e-6
        );
    }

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
    fn parse_junit_durations_should_avoid_attr_and_path_suffix_collisions() {
        let xml = r#"
<testsuites>
  <testsuite name="pytest" tests="3">
    <testcase profile="wrong.py" file="sub/my_test_a.py" runtime="99.0" time="0.250" />
    <testcase file="/abs/repo/tests/test_a.py" time="1.250" />
    <testcase classname="unit.test_b.TestSuite" time="0.500" />
  </testsuite>
</testsuites>
"#;
        let files = vec![
            "test_a.py".to_string(),
            "tests/test_a.py".to_string(),
            "tests/unit/test_b.py".to_string(),
        ];
        let durations = parse_junit_durations(xml, &files);
        assert!(!durations.file_durations.contains_key("test_a.py"));
        assert!((durations.file_durations["tests/test_a.py"] - 1.25).abs() < 1e-6);
        assert!((durations.file_durations["tests/unit/test_b.py"] - 0.5).abs() < 1e-6);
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
    fn parse_junit_durations_should_unescape_xml_entities_in_file_and_classname_attributes() {
        let xml = r#"
<testsuites>
  <testsuite name="pytest" tests="4">
    <testcase classname="a&amp;b.test_x" name="test_one" time="0.500" />
    <testcase classname="a&amp;b.test_x.TestOps" name="test_mul" time="0.125" />
    <testcase file="dir&1/test_y.py" classname="dir&amp;1.test_y" name="test_two" time="0.250" />
    <testcase file="dir&#38;2/test_z.py" classname="dir&#38;2.test_z" name="test_three" time="0.125" />
  </testsuite>
</testsuites>
"#;
        let files = vec![
            "a&b/test_x.py".to_string(),
            "dir&1/test_y.py".to_string(),
            "dir&2/test_z.py".to_string(),
        ];
        let durations = parse_junit_durations(xml, &files);
        assert!((durations.file_durations["a&b/test_x.py"] - 0.625).abs() < 1e-6);
        assert!((durations.file_durations["dir&1/test_y.py"] - 0.250).abs() < 1e-6);
        assert!((durations.file_durations["dir&2/test_z.py"] - 0.125).abs() < 1e-6);
        assert!((durations.test_durations["a&b/test_x.py::test_one"] - 0.500).abs() < 1e-6);
        assert!(
            (durations.test_durations["a&b/test_x.py::TestOps::test_mul"] - 0.125).abs() < 1e-6
        );
        assert!((durations.test_durations["dir&1/test_y.py::test_two"] - 0.250).abs() < 1e-6);
    }

    #[test]
    fn parse_junit_durations_should_preserve_unicode_test_and_class_names() {
        let xml = r#"
<testsuites>
  <testsuite name="pytest" tests="2">
    <testcase file="tests/test_utf8.py" classname="tests.test_utf8" name="test_café[param]" time="0.250" />
    <testcase file="tests/test_utf8.py" classname="tests.test_utf8.TestCafé" name="test_über" time="0.500" />
  </testsuite>
</testsuites>
"#;
        let files = vec!["tests/test_utf8.py".to_string()];
        let parsed = parse_junit_durations(xml, &files);
        assert!((parsed.file_durations["tests/test_utf8.py"] - 0.75).abs() < 1e-6);
        assert!((parsed.test_durations["tests/test_utf8.py::test_café"] - 0.25).abs() < 1e-6);
        assert!(
            (parsed.test_durations["tests/test_utf8.py::TestCafé::test_über"] - 0.50).abs() < 1e-6
        );
    }

    #[test]
    fn parse_junit_durations_should_skip_cdata_and_output_elements() {
        let xml = r#"
<testsuites>
  <testsuite name="pytest" tests="1">
    <testcase classname="tests.test_real" name="test_ok" time="0.500">
      <system-out><![CDATA[printed <testcase file="tests/test_fake.py" name="test_bogus" time="999.0" />]]></system-out>
      <failure message="err">&lt;testcase file="tests/test_fake.py" time="500.0" /&gt;<testcase file="tests/test_fake.py" name="test_nested" time="100.0" /></failure>
    </testcase>
    <testcase classname="tests.test_real" name="test_skipped" time="0.250">
      <skipped message="x">&lt;skipped&gt;<testcase file="tests/test_fake.py" time="42.0" /></skipped>
    </testcase>
  </testsuite>
</testsuites>
"#;
        let files = vec![
            "tests/test_real.py".to_string(),
            "tests/test_fake.py".to_string(),
        ];
        let durations = parse_junit_durations(xml, &files);
        assert!((durations.file_durations["tests/test_real.py"] - 0.75).abs() < 1e-6);
        assert!(!durations.file_durations.contains_key("tests/test_fake.py"));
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
    fn update_import_costs_should_recover_per_library_costs_and_ema_smooth() {
        let mut cache = TimingCache::new();
        let samples = vec![
            CollectionSample {
                imports: vec!["bizapp".to_string(), "pandas".to_string()],
                secs: 1.00,
            },
            CollectionSample {
                imports: Vec::new(),
                secs: 0.04,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string(), "polars".to_string()],
                secs: 1.12,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string(), "openpyxl".to_string()],
                secs: 0.56,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string()],
                secs: 0.08,
            },
        ];

        update_import_costs(&mut cache, &samples);
        let costs = cached_import_costs(&cache);
        let base = cached_base_collection(&cache).expect("base collection secs");
        assert!((base - 0.04).abs() < 0.02, "base={base}");
        assert!((costs["bizapp"] - 0.04).abs() < 0.02, "costs={costs:?}");
        assert!((costs["openpyxl"] - 0.48).abs() < 0.03, "costs={costs:?}");
        assert!((costs["pandas"] - 0.92).abs() < 0.03, "costs={costs:?}");
        assert!((costs["polars"] - 1.04).abs() < 0.03, "costs={costs:?}");

        // Partial update only touching `polars` must preserve other cached libraries.
        let prev_pandas = costs["pandas"];
        let prev_polars = costs["polars"];
        update_import_costs(
            &mut cache,
            &[CollectionSample {
                imports: vec!["polars".to_string()],
                secs: 2.04,
            }],
        );
        let updated = cached_import_costs(&cache);
        assert!((updated["pandas"] - prev_pandas).abs() < 1e-6);
        assert!(updated["polars"] > prev_polars + 0.2);
    }

    #[test]
    fn update_import_costs_should_not_misattribute_collinear_ubiquitous_import() {
        let mut cache = TimingCache::new();
        // Every sample contains ubiquitous `bizapp` (e.g. empty __init__.py) with no
        // import-free sample; `bizapp` must not absorb the shared minimum collection cost
        // or clamp `polars` to 0.0.
        let samples = vec![
            CollectionSample {
                imports: vec!["bizapp".to_string(), "pandas".to_string()],
                secs: 4.20,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string(), "polars".to_string()],
                secs: 1.00,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string(), "openpyxl".to_string()],
                secs: 1.56,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string()],
                secs: 0.08,
            },
        ];

        update_import_costs(&mut cache, &samples);
        let costs = cached_import_costs(&cache);
        let base = cached_base_collection(&cache).expect("base collection secs");
        assert!(
            !costs.contains_key("bizapp"),
            "ubiquitous unidentifiable bizapp must not be written: {costs:?}"
        );
        assert!((base - 0.08).abs() < 0.02, "base={base}");
        assert!((costs["polars"] - 0.92).abs() < 0.03, "costs={costs:?}");
        assert!((costs["openpyxl"] - 1.48).abs() < 0.03, "costs={costs:?}");
        assert!((costs["pandas"] - 4.12).abs() < 0.03, "costs={costs:?}");

        // Even without a `[bizapp]`-only sample, `polars` must never be clamped to 0.0.
        let mut cache_no_unit = TimingCache::new();
        update_import_costs(&mut cache_no_unit, &samples[..3]);
        let costs_no_unit = cached_import_costs(&cache_no_unit);
        assert!(!costs_no_unit.contains_key("bizapp"));
        assert!(
            costs_no_unit["polars"] > 0.85,
            "polars should not be clamped near 0: {costs_no_unit:?}"
        );
        assert!(
            costs_no_unit["pandas"] > costs_no_unit["openpyxl"]
                && costs_no_unit["openpyxl"] > costs_no_unit["polars"],
            "expected pandas > openpyxl > polars: {costs_no_unit:?}"
        );
    }

    #[test]
    fn update_import_costs_should_recover_from_contradictory_lower_bound_samples() {
        let mut cache = TimingCache::new();
        // Seed the poisoned Run #1 cache reported in issue #68.
        cache.insert(format!("{IMPORT_COST_PREFIX}bizapp"), 2.0048);
        cache.insert(format!("{IMPORT_COST_PREFIX}polars"), 0.0);
        cache.insert(format!("{IMPORT_COST_PREFIX}pandas"), 4.1958);
        cache.insert(format!("{IMPORT_COST_PREFIX}openpyxl"), 1.5657);
        cache.insert(BASE_COLLECTION_KEY.to_string(), 0.0048);

        let fresh_samples = vec![
            CollectionSample {
                imports: vec!["bizapp".to_string(), "pandas".to_string()],
                secs: 2.00,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string(), "polars".to_string()],
                secs: 1.00,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string(), "openpyxl".to_string()],
                secs: 0.55,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string()],
                secs: 0.08,
            },
        ];

        update_import_costs(&mut cache, &fresh_samples);
        let costs = cached_import_costs(&cache);
        let base = cached_base_collection(&cache).expect("base collection secs");
        assert!(
            !costs.contains_key("bizapp"),
            "contradicted ubiquitous bizapp prior should be evicted: {costs:?}"
        );
        assert!((base - 0.08).abs() < 0.03, "base={base}");
        assert!((costs["polars"] - 0.92).abs() < 0.05, "costs={costs:?}");
        assert!((costs["openpyxl"] - 0.47).abs() < 0.05, "costs={costs:?}");
        assert!((costs["pandas"] - 1.92).abs() < 0.05, "costs={costs:?}");
    }
}
