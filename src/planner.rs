use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use crate::cache::{
    cached_base_collection, cached_import_costs, cached_startup_overhead,
    cached_test_durations_for_file, cached_worker_startup, target_file_key, TimingCache,
};
use crate::discovery::TestFile;
use crate::imports::import_idf_weight;

/// Default multiplier over target bucket duration above which a slow file is split
/// into individual pytest node IDs.
pub const DEFAULT_SPLIT_THRESHOLD: f64 = 1.25;

/// Minimum estimated file duration (seconds) before splitting is considered worthwhile.
const MIN_SPLIT_FILE_SECS: f64 = 0.20;

/// Minimum absolute reduction in critical-path duration (seconds) required to split
/// a slow outlier file into individual pytest node IDs.
const MIN_SPLIT_SAVING_SECS: f64 = 0.10;

/// Minimum fractional reduction (`(est - slowest_node) / est`) required to split a
/// slow outlier file so heavily skewed files do not pay extra import overhead for
/// negligible wall-clock gain.
const MIN_SPLIT_SAVING_RATIO: f64 = 0.20;

/// Configuration for splitting slow outlier test files into individual pytest node IDs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitOptions {
    pub enabled: bool,
    pub threshold: f64,
}

impl Default for SplitOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: DEFAULT_SPLIT_THRESHOLD,
        }
    }
}

/// How the target parallel worker count was determined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobsSource {
    /// Explicitly set via `-j` / `--jobs` on the CLI.
    Cli,
    /// Explicitly set via `[tool.fast-pytest].jobs` in `pyproject.toml`.
    Config,
    /// Automatically tuned from cached per-file timings and startup overhead.
    AutoTuned,
    /// Cold-cache fallback heuristic (not enough cached timings yet).
    ColdDefault,
}

/// Resolved target worker count along with diagnostic context for `--dry-run`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorkerSelection {
    pub jobs: usize,
    pub source: JobsSource,
    pub total_est_secs: Option<f64>,
    pub startup_overhead_secs: Option<f64>,
    pub collection_overhead_secs: Option<f64>,
    pub predicted_secs: Option<f64>,
}

impl WorkerSelection {
    /// Human-readable explanation of why this worker count was selected.
    pub fn describe(&self) -> String {
        match self.source {
            JobsSource::Cli => format!("{} (explicit via -j/--jobs)", self.jobs),
            JobsSource::Config => {
                format!("{} (explicit via [tool.fast-pytest].jobs)", self.jobs)
            }
            JobsSource::ColdDefault => {
                format!("{} (auto: cold-cache default)", self.jobs)
            }
            JobsSource::AutoTuned => {
                let total = self.total_est_secs.unwrap_or(0.0);
                let startup = self.startup_overhead_secs.unwrap_or(0.0);
                let collection = self.collection_overhead_secs.unwrap_or(0.0);
                let pred = self.predicted_secs.unwrap_or(0.0);
                if collection > 0.01 {
                    format!(
                        "{} (auto: tuned from {:.2}s cached test time, {:.2}s worker startup, {:.2}s import/collection; est {:.2}s wall)",
                        self.jobs, total, startup, collection, pred
                    )
                } else {
                    format!(
                        "{} (auto: tuned from {:.2}s cached test time, {:.2}s worker startup; est {:.2}s wall)",
                        self.jobs, total, startup, pred
                    )
                }
            }
        }
    }
}

/// Fallback per-worker startup overhead (seconds) when the cache does not yet record
/// `__meta__/worker_startup_secs` (or when only static shard overhead is available).
const DEFAULT_WINDOWS_STARTUP_SECS: f64 = 0.60;
const DEFAULT_UNIX_STARTUP_SECS: f64 = 0.35;

/// Additional fractional startup/contention cost per extra concurrent worker.
/// Windows process spawning and AV/import-lock contention is heavier than Unix.
const WINDOWS_CONTENTION_FACTOR: f64 = 0.35;
const UNIX_CONTENTION_FACTOR: f64 = 0.20;

/// Minimum percentage of non-ubiquitous imports with cached costs required to enable
/// the per-library import-cost auto-tuning model.
const MIN_IMPORT_COST_COVERAGE_PCT: usize = 50;

/// Minimum absolute and relative wall-clock improvement required before adding more workers.
const MIN_MARGINAL_GAIN_SECS: f64 = 0.15;
const MIN_MARGINAL_GAIN_RATIO: f64 = 0.05;

/// Legacy cold-cache heuristic when no timing cache is available yet.
pub fn cold_default_jobs(available_cores: usize, is_windows: bool) -> usize {
    let cap = if is_windows { 4 } else { 8 };
    available_cores.max(1).min(cap)
}

/// Choose the target parallel worker count `P`.
///
/// - Explicit overrides (`-j` / `--jobs` or `[tool.fast-pytest].jobs`) always take precedence.
/// - Cold runs without enough cached timings fall back to `cold_default_jobs`.
/// - Warm runs pick `P` in `1..=min(available_cores, parallel_files)` that minimizes
///   predicted wall-clock time `max(t_max, T / P) + startup_overhead(P)`, avoiding extra
///   workers with negligible marginal speedup.
#[cfg(test)]
pub fn choose_worker_count(
    tests: &[TestFile],
    cache: &TimingCache,
    explicit_jobs: Option<(usize, JobsSource)>,
    available_cores: usize,
    is_windows: bool,
) -> WorkerSelection {
    choose_worker_count_with_split(
        tests,
        cache,
        explicit_jobs,
        available_cores,
        is_windows,
        SplitOptions::default(),
    )
}

/// Choose worker count and build the execution plan in one pass so `verified_split_candidate`
/// is evaluated at most once per parallel test file.
pub fn choose_workers_and_build_plan(
    tests: &[TestFile],
    cache: &TimingCache,
    explicit_jobs: Option<(usize, JobsSource)>,
    available_cores: usize,
    is_windows: bool,
    split_opts: SplitOptions,
) -> (WorkerSelection, ExecutionPlan) {
    let (selection, precomputed_splits) = choose_worker_count_internal(
        tests,
        cache,
        explicit_jobs,
        available_cores,
        is_windows,
        split_opts,
    );
    let plan = build_plan_internal(
        tests,
        cache,
        selection.jobs,
        split_opts,
        precomputed_splits.as_ref(),
    );
    (selection, plan)
}

/// Choose the target parallel worker count `P`, accounting for splittable outlier files
/// when `split_opts.enabled` is true.
#[cfg(test)]
pub fn choose_worker_count_with_split(
    tests: &[TestFile],
    cache: &TimingCache,
    explicit_jobs: Option<(usize, JobsSource)>,
    available_cores: usize,
    is_windows: bool,
    split_opts: SplitOptions,
) -> WorkerSelection {
    choose_worker_count_internal(
        tests,
        cache,
        explicit_jobs,
        available_cores,
        is_windows,
        split_opts,
    )
    .0
}

fn choose_worker_count_internal<'a>(
    tests: &'a [TestFile],
    cache: &'a TimingCache,
    explicit_jobs: Option<(usize, JobsSource)>,
    available_cores: usize,
    is_windows: bool,
    split_opts: SplitOptions,
) -> (
    WorkerSelection,
    Option<HashMap<&'a str, Option<SplitCandidate<'a>>>>,
) {
    choose_worker_count_internal_with_mode(
        tests,
        cache,
        explicit_jobs,
        available_cores,
        is_windows,
        split_opts,
        // `false` keeps the optimized coarse-to-fine path for normal runs.
        false,
    )
}

fn choose_worker_count_internal_with_mode<'a>(
    tests: &'a [TestFile],
    cache: &'a TimingCache,
    explicit_jobs: Option<(usize, JobsSource)>,
    available_cores: usize,
    is_windows: bool,
    split_opts: SplitOptions,
    #[cfg_attr(not(test), allow(dead_code))] force_full_scan: bool,
) -> (
    WorkerSelection,
    Option<HashMap<&'a str, Option<SplitCandidate<'a>>>>,
) {
    if let Some((jobs, source)) = explicit_jobs {
        return (
            WorkerSelection {
                jobs: jobs.max(1),
                source,
                total_est_secs: None,
                startup_overhead_secs: None,
                collection_overhead_secs: None,
                predicted_secs: None,
            },
            None,
        );
    }

    let parallel_tests: Vec<&TestFile> = tests
        .iter()
        .filter(|t| !t.is_serial && !t.is_gui_serial)
        .collect();
    if parallel_tests.is_empty() {
        return (
            WorkerSelection {
                jobs: 1,
                source: JobsSource::ColdDefault,
                total_est_secs: None,
                startup_overhead_secs: None,
                collection_overhead_secs: None,
                predicted_secs: None,
            },
            None,
        );
    }

    let cached_count = parallel_tests
        .iter()
        .filter(|t| cache.contains_key(&t.key))
        .count();

    // Require at least half of parallel files to have cached timings before auto-tuning.
    if cached_count * 2 < parallel_tests.len() {
        return (
            WorkerSelection {
                jobs: cold_default_jobs(available_cores, is_windows),
                source: JobsSource::ColdDefault,
                total_est_secs: None,
                startup_overhead_secs: None,
                collection_overhead_secs: None,
                predicted_secs: None,
            },
            None,
        );
    }

    let mut total_est = 0.0_f64;
    let mut unsplit_t_max = 0.0_f64;
    let file_ests: Vec<f64> = parallel_tests
        .iter()
        .map(|test| {
            let est = estimate_file_duration(test, cache);
            total_est += est;
            unsplit_t_max = unsplit_t_max.max(est);
            est
        })
        .collect();

    let core_cap = available_cores.max(1);
    let min_cutoff = split_cutoff_secs(total_est, core_cap, split_opts.threshold);
    let mut max_work_units = 0usize;
    let mut precomputed_splits: HashMap<&'a str, Option<SplitCandidate<'a>>> = HashMap::new();
    let profiles: Vec<FileProfile<'a>> = parallel_tests
        .iter()
        .zip(file_ests)
        .map(|(&test, est)| {
            let split = if split_opts.enabled && est > min_cutoff {
                let candidate = verified_split_candidate(test, est, cache);
                precomputed_splits.insert(test.key.as_str(), candidate.clone());
                candidate
            } else {
                None
            };
            max_work_units += split.as_ref().map_or(1, |s| s.nodes.len());
            FileProfile { est, split }
        })
        .collect();

    let (worker_startup, collection_overhead) = resolve_overhead_model(cache, is_windows);
    let contention = if is_windows {
        WINDOWS_CONTENTION_FACTOR
    } else {
        UNIX_CONTENTION_FACTOR
    };

    let import_costs = cached_import_costs(cache);
    let mut import_doc_freq: BTreeMap<&str, usize> = BTreeMap::new();
    for t in &parallel_tests {
        for imp in &t.affinity_imports {
            *import_doc_freq.entry(imp.as_str()).or_insert(0) += 1;
        }
    }
    let total_parallel_files = parallel_tests.len();
    let mut non_ubiq_total = 0usize;
    let mut non_ubiq_known = 0usize;
    for (&imp, &df) in &import_doc_freq {
        if df < total_parallel_files {
            non_ubiq_total += 1;
            if import_costs.contains_key(imp) {
                non_ubiq_known += 1;
            }
        }
    }
    let use_import_cost_model = if non_ubiq_total > 0 {
        non_ubiq_known > 0 && non_ubiq_known * 100 >= non_ubiq_total * MIN_IMPORT_COST_COVERAGE_PCT
    } else {
        import_doc_freq
            .keys()
            .any(|imp| import_costs.contains_key(*imp))
    };

    let max_workers = core_cap.min(max_work_units.max(1));
    let mut best_p = 1usize;
    // Deterministic order (`BTreeMap` is sorted by import name) so floating-point
    // summation is reproducible across processes.
    let unique_import_secs: f64 = import_doc_freq
        .keys()
        .filter_map(|imp| import_costs.get(*imp))
        .sum();
    let (mut best_time, mut best_collection_secs) = if use_import_cost_model {
        let base_collection = cached_base_collection(cache).unwrap_or(0.0);
        let initial_collection = unique_import_secs + base_collection;
        let p1_time = total_est + initial_collection + worker_startup;
        (p1_time, initial_collection)
    } else {
        (
            predicted_wall_time(
                1,
                total_est,
                unsplit_t_max,
                worker_startup,
                collection_overhead,
                contention,
            ),
            collection_overhead,
        )
    };

    if use_import_cost_model {
        let base_collection = cached_base_collection(cache).unwrap_or(0.0);
        let spawn_base = cached_worker_startup(cache).unwrap_or(if is_windows {
            DEFAULT_WINDOWS_STARTUP_SECS
        } else {
            DEFAULT_UNIX_STARTUP_SECS
        });

        let (ctx, base_units) =
            build_packing_context_for_tests(&parallel_tests, &profiles, &import_costs);
        let splittable_indices: Vec<usize> = profiles
            .iter()
            .enumerate()
            .filter_map(|(idx, p)| p.split.as_ref().map(|_| idx))
            .collect();
        let mut scratch =
            PackScratch::new(max_workers, ctx.num_imports(), ctx.num_conftests(), false);
        let mut units_p: Vec<InternedUnit<'_>> = Vec::with_capacity(max_work_units);
        let mut last_split_count = usize::MAX;

        // Coarse-to-fine candidate worker search: for large core counts evaluating every
        // `p` in `2..=max_workers` is O(U * P^2 * I). Start with the mathematical
        // optimum of the ideal linear model `total_est / p + spawn_base * (1 + c*(p-1))`,
        // then refine a bounded neighborhood and fall back to an exact scan whenever the
        // coarse samples show a non-unimodal curve.
        let evaluate = |p: usize,
                        units_p: &mut Vec<InternedUnit<'a>>,
                        last_split_count: &mut usize,
                        scratch: &mut PackScratch|
         -> Option<(f64, f64)> {
            let cutoff = split_cutoff_secs(total_est, p, split_opts.threshold);
            // `cutoff` decreases monotonically with `p`, so the set of split files only grows
            // and `split_count` uniquely identifies when `units_p` must be rebuilt and re-sorted.
            let split_count = splittable_indices
                .iter()
                .filter(|&&idx| profiles[idx].est > cutoff)
                .count();
            if split_count != *last_split_count {
                units_p.clear();
                for (idx, profile) in profiles.iter().enumerate() {
                    let base = base_units[idx];
                    if let Some(ref split) = profile.split {
                        if profile.est > cutoff {
                            for &(node_id, node_secs) in &split.nodes {
                                units_p.push(InternedUnit {
                                    target: node_id,
                                    estimated_secs: node_secs.max(0.01),
                                    ..base
                                });
                            }
                            continue;
                        }
                    }
                    units_p.push(base);
                }
                sort_interned_units_lpt(units_p);
                *last_split_count = split_count;
            }
            if units_p.len() < p {
                return None;
            }
            let summary = score_work_units_interned(&ctx, units_p, p, scratch);
            let dup_import_secs = (summary.total_bucket_imports - unique_import_secs).max(0.0);
            let spawn_cost = spawn_base * (1.0 + contention * (p - 1) as f64);
            let import_contention = dup_import_secs * contention;
            let pred = summary.max_projected + base_collection + spawn_cost + import_contention;
            Some((
                pred,
                summary.max_import_overhead + base_collection + import_contention,
            ))
        };

        let ideal_p = if spawn_base > 0.0 && total_est > 0.0 {
            ((total_est / (spawn_base * contention.max(1e-6)))
                .sqrt()
                .round() as usize)
                .clamp(2, max_workers.max(2))
        } else {
            max_workers
        };
        let radius = 3usize;
        let lo = ideal_p.saturating_sub(radius).max(2);
        let hi = (ideal_p + radius).min(max_workers);
        let mut coarse_candidates: Vec<usize> = Vec::new();
        if max_workers < 2 {
            // Only one work unit exists; there is nothing to parallelize.
        } else if max_workers <= 64 {
            // Small core counts are cheap to evaluate exhaustively and keep exact parity.
            coarse_candidates.extend(2..=max_workers);
        } else {
            coarse_candidates.extend(lo..=hi);
            // Dense geometric/stratified samples detect non-unimodal import-cost curves.
            let grid = 24usize;
            for i in 0..=grid {
                let p = 2 + ((max_workers - 2) * i) / grid;
                if p >= 2 && p <= max_workers {
                    coarse_candidates.push(p);
                }
            }
            for p in [
                2,
                max_workers / 4,
                max_workers / 2,
                (3 * max_workers) / 4,
                max_workers,
            ] {
                if p >= 2 && p <= max_workers {
                    coarse_candidates.push(p);
                }
            }
            coarse_candidates.sort_unstable();
            coarse_candidates.dedup();
        }

        let mut evaluated: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
        for &p in &coarse_candidates {
            if let Some(result) = evaluate(p, &mut units_p, &mut last_split_count, &mut scratch) {
                evaluated.insert(p, result);
            }
        }

        // `max_workers <= 64` performs a full scan above (at most 63 evaluations, kept
        // exact and deterministic). For larger core counts, verify the sampled coarse
        // curve is unimodal; when it is not, fall back to an exact scan. When it is,
        // refine the bracketing interval around the coarse best so no interior optimum
        // is missed while still evaluating far fewer candidates than 2..=max_workers.
        if max_workers >= 2 && (force_full_scan || max_workers > 64) {
            let coarse: Vec<(usize, f64)> =
                evaluated.iter().map(|(&p, &(pred, _))| (p, pred)).collect();
            let mut best_idx = 0usize;
            for i in 1..coarse.len() {
                if coarse[i].1 < coarse[best_idx].1 {
                    best_idx = i;
                }
            }
            let mut unimodal = true;
            for i in 1..coarse.len() {
                if i <= best_idx && coarse[i].1 > coarse[i - 1].1 {
                    unimodal = false;
                    break;
                }
                if i > best_idx && coarse[i].1 < coarse[i - 1].1 {
                    unimodal = false;
                    break;
                }
            }
            if force_full_scan || !unimodal {
                for p in 2..=max_workers {
                    if evaluated.contains_key(&p) {
                        continue;
                    }
                    if let Some(result) =
                        evaluate(p, &mut units_p, &mut last_split_count, &mut scratch)
                    {
                        evaluated.insert(p, result);
                    }
                }
            } else if !force_full_scan {
                // Refine the full interval between the two coarse samples bracketing the
                // best point. This interval is at most `max_workers / 24`, so exact
                // refinement preserves full-scan parity without O(P) evaluations.
                let refine_lo = if best_idx > 0 {
                    coarse[best_idx - 1].0 + 1
                } else {
                    coarse[best_idx].0
                };
                let refine_hi = if best_idx + 1 < coarse.len() {
                    coarse[best_idx + 1].0.saturating_sub(1)
                } else {
                    coarse[best_idx].0
                };
                for p in refine_lo..=refine_hi {
                    if evaluated.contains_key(&p) {
                        continue;
                    }
                    if let Some(result) =
                        evaluate(p, &mut units_p, &mut last_split_count, &mut scratch)
                    {
                        evaluated.insert(p, result);
                    }
                }
            }
        }

        for (&p, &(pred, collection_secs)) in &evaluated {
            let gain = best_time - pred;
            if gain >= MIN_MARGINAL_GAIN_SECS
                && best_time > 0.0
                && (gain / best_time) >= MIN_MARGINAL_GAIN_RATIO
            {
                best_p = p;
                best_time = pred;
                best_collection_secs = collection_secs;
            }
        }
    } else {
        for p in 2..=max_workers {
            // Apply the exact same cutoff as `build_plan_with_options` so auto-tuning never
            // counts split units that the planner will leave unsplit at `p`.
            let cutoff = split_cutoff_secs(total_est, p, split_opts.threshold);
            let mut t_max_p = 0.0_f64;
            let mut work_units_p = 0usize;
            for profile in &profiles {
                if let Some(ref split) = profile.split {
                    if profile.est > cutoff {
                        t_max_p = t_max_p.max(split.slowest_node);
                        work_units_p += split.nodes.len();
                        continue;
                    }
                }
                t_max_p = t_max_p.max(profile.est);
                work_units_p += 1;
            }
            if work_units_p < p {
                continue;
            }
            let pred = predicted_wall_time(
                p,
                total_est,
                t_max_p,
                worker_startup,
                collection_overhead,
                contention,
            );
            let gain = best_time - pred;
            if gain >= MIN_MARGINAL_GAIN_SECS
                && best_time > 0.0
                && (gain / best_time) >= MIN_MARGINAL_GAIN_RATIO
            {
                best_p = p;
                best_time = pred;
            }
        }
    }

    (
        WorkerSelection {
            jobs: best_p,
            source: JobsSource::AutoTuned,
            total_est_secs: Some(total_est),
            startup_overhead_secs: Some(if use_import_cost_model {
                cached_worker_startup(cache).unwrap_or(if is_windows {
                    DEFAULT_WINDOWS_STARTUP_SECS
                } else {
                    DEFAULT_UNIX_STARTUP_SECS
                })
            } else {
                worker_startup
            }),
            collection_overhead_secs: Some(best_collection_secs),
            predicted_secs: Some(best_time),
        },
        Some(precomputed_splits),
    )
}

/// Split cached overhead metadata into `(worker_startup, collection_overhead)` so that
/// worker contention only multiplies raw Python + pytest spawn time, never heavy module
/// imports or collection bundled into static shard measurements.
fn resolve_overhead_model(cache: &TimingCache, is_windows: bool) -> (f64, f64) {
    let default_startup = if is_windows {
        DEFAULT_WINDOWS_STARTUP_SECS
    } else {
        DEFAULT_UNIX_STARTUP_SECS
    };

    match (cached_worker_startup(cache), cached_startup_overhead(cache)) {
        (Some(worker_startup), Some(shard_overhead)) => {
            let collection_overhead = (shard_overhead - worker_startup).max(0.0);
            (worker_startup, collection_overhead)
        }
        (Some(worker_startup), None) => (worker_startup, 0.0),
        (None, Some(shard_overhead)) => {
            // Static-only cache: cap the contention-bearing spawn term at the platform
            // default and treat any remainder as non-scaling import/collection overhead.
            let worker_startup = shard_overhead.min(default_startup);
            let collection_overhead = (shard_overhead - worker_startup).max(0.0);
            (worker_startup, collection_overhead)
        }
        (None, None) => (default_startup, 0.0),
    }
}

fn predicted_wall_time(
    workers: usize,
    total_est: f64,
    t_max: f64,
    worker_startup: f64,
    collection_overhead: f64,
    contention_factor: f64,
) -> f64 {
    let parallel_work = t_max.max(total_est / workers as f64);
    let startup_cost = worker_startup * (1.0 + contention_factor * (workers - 1) as f64);
    parallel_work + startup_cost + collection_overhead
}

/// Maximum number of import names displayed in affinity summaries before collapsing the rest.
const MAX_DISPLAY_IMPORTS: usize = 5;

/// A single schedulable test unit (file path or split pytest node ID) with its
/// estimated duration and static import/conftest affinity metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkUnit {
    pub target: String,
    pub estimated_secs: f64,
    pub affinity_imports: Arc<[String]>,
    pub conftest_dir: String,
}

impl WorkUnit {
    /// Human-readable affinity tag matching bucket summary conventions.
    pub fn affinity_summary(&self) -> String {
        if !self.affinity_imports.is_empty() {
            let summary: Vec<&str> = self
                .affinity_imports
                .iter()
                .take(MAX_DISPLAY_IMPORTS)
                .map(String::as_str)
                .collect();
            let extra = self
                .affinity_imports
                .len()
                .saturating_sub(MAX_DISPLAY_IMPORTS);
            if extra > 0 {
                let overflow = format!("+{extra} more");
                return format!("{}, {overflow}", summary.join(", "));
            }
            return summary.join(", ");
        }
        if !self.conftest_dir.is_empty() {
            return format!("conftest:{}", self.conftest_dir);
        }
        "pure-unit".to_string()
    }
}

/// A single parallel shard of test files to execute in one Python process.
#[derive(Debug, Clone)]
pub struct Bucket {
    pub id: usize,
    pub files: Vec<String>,
    pub estimated_secs: f64,
    /// Estimated cold import/collection cost (seconds) of distinct affinity libraries
    /// loaded by this shard, when cached measurements are available.
    pub import_overhead_secs: f64,
    pub affinity_groups: Vec<String>,
}

impl Bucket {
    /// Total projected shard wall time excluding interpreter spawn overhead.
    pub fn projected_secs(&self) -> f64 {
        self.estimated_secs + self.import_overhead_secs
    }
}

/// Complete execution plan produced by the Rust planner before spawning Python.
#[derive(Debug, Clone)]
pub struct ExecutionPlan {
    pub parallel_buckets: Vec<Bucket>,
    pub work_units: Vec<WorkUnit>,
    /// Live-display GUI test files executed sequentially inside a single dedicated
    /// process concurrently with non-GUI parallel shards (never split).
    pub gui_files: Vec<String>,
    /// Non-GUI test files folded into the GUI lane because running them in a separate
    /// worker would cost more than their combined cached duration.
    pub gui_folded_files: Vec<String>,
    pub serial_files: Vec<String>,
    /// Sorted, deduplicated affinity imports across `serial_files` used to elect the
    /// best-matching warm dynamic worker for the serial lane.
    pub serial_affinity_imports: Vec<String>,
    /// Number of outlier test files split into individual pytest node IDs.
    pub split_files: usize,
    /// Total number of individual pytest node IDs produced by splitting.
    pub split_test_count: usize,
    /// True when parallel work units used cold (uncached) duration estimates, enabling
    /// online calibration inside `WorkQueue` as early batches complete.
    pub has_cold_estimates: bool,
}

impl ExecutionPlan {
    /// Returns true when any file will execute in the GUI lane (GUI files or folded
    /// non-GUI files).
    pub fn has_gui_lane(&self) -> bool {
        !self.gui_files.is_empty() || !self.gui_folded_files.is_empty()
    }

    /// Files executed by the GUI lane, GUI files first followed by folded non-GUI files.
    pub fn gui_lane_files(&self) -> Vec<String> {
        self.gui_files
            .iter()
            .chain(self.gui_folded_files.iter())
            .cloned()
            .collect()
    }
}

/// Build a balanced, overlap-aware import-affinity execution plan with default splitting options.
#[cfg(test)]
pub fn build_plan(tests: &[TestFile], cache: &TimingCache, max_jobs: usize) -> ExecutionPlan {
    build_plan_with_options(tests, cache, max_jobs, SplitOptions::default())
}

/// Build a balanced, overlap-aware import-affinity execution plan.
///
/// Strategy:
/// 1. Pull out `is_serial` files into `serial_files` so shared-file/state tests never collide.
/// 2. Identify slow outlier files whose estimated duration exceeds `target_bucket_secs * threshold`
///    and safely split them into verified individual pytest node IDs when cached per-test timings
///    match the file's static test definitions.
/// 3. Sort parallel work units by estimated duration descending (LPT), seeding buckets with
///    heavier-import units first on ties.
/// 4. Greedily place each unit into the bucket minimizing `load - affinity_credit`, rewarding
///    import and `conftest.py` overlap while keeping buckets within the LPT balance budget.
#[cfg(test)]
pub fn build_plan_with_options(
    tests: &[TestFile],
    cache: &TimingCache,
    max_jobs: usize,
    split_opts: SplitOptions,
) -> ExecutionPlan {
    build_plan_internal(tests, cache, max_jobs, split_opts, None)
}

fn build_plan_internal<'a>(
    tests: &'a [TestFile],
    cache: &'a TimingCache,
    max_jobs: usize,
    split_opts: SplitOptions,
    precomputed_splits: Option<&HashMap<&'a str, Option<SplitCandidate<'a>>>>,
) -> ExecutionPlan {
    let mut gui_files = Vec::new();
    let mut gui_folded_files = Vec::new();
    let mut serial_files = Vec::new();
    let mut serial_import_set: BTreeSet<String> = BTreeSet::new();
    let mut parallel_tests: Vec<(&TestFile, f64)> = Vec::new();

    for test in tests {
        if test.is_serial {
            serial_files.push(test.key.clone());
            for imp in &test.affinity_imports {
                serial_import_set.insert(imp.clone());
            }
        } else if test.is_gui_serial {
            gui_files.push(test.key.clone());
        } else {
            let est = estimate_file_duration(test, cache);
            parallel_tests.push((test, est));
        }
    }
    let serial_affinity_imports: Vec<String> = serial_import_set.into_iter().collect();

    // When live-display GUI files are present and all cached non-GUI tests together take
    // no longer than spawning a separate Python worker, run them inside the single GUI
    // process to avoid extra interpreter startup and double-import overhead. Uncached
    // files are excluded: their cold estimates are optimistic, so folding them could
    // serialize an actually-slow file behind the GUI lane and lose splitting eligibility.
    if !gui_files.is_empty() && !parallel_tests.is_empty() {
        let all_cached = parallel_tests
            .iter()
            .all(|(t, _)| cache.contains_key(&t.key));
        let total_non_gui_est: f64 = parallel_tests.iter().map(|(_, est)| *est).sum();
        let (worker_startup, collection_overhead) = resolve_overhead_model(cache, cfg!(windows));
        let shard_overhead = worker_startup + collection_overhead;
        if all_cached && total_non_gui_est <= shard_overhead {
            gui_folded_files.extend(parallel_tests.drain(..).map(|(t, _)| t.key.clone()));
            gui_folded_files.sort();
        }
    }

    if parallel_tests.is_empty() {
        return ExecutionPlan {
            parallel_buckets: Vec::new(),
            work_units: Vec::new(),
            gui_files,
            gui_folded_files,
            serial_files,
            serial_affinity_imports,
            split_files: 0,
            split_test_count: 0,
            has_cold_estimates: false,
        };
    }

    let has_cold_estimates = parallel_tests
        .iter()
        .all(|(t, _)| !cache.contains_key(&t.key));

    let requested_workers = max_jobs.max(1);
    let total_est: f64 = parallel_tests.iter().map(|(_, est)| *est).sum();
    let split_cutoff = split_cutoff_secs(total_est, requested_workers, split_opts.threshold);

    let mut work_units: Vec<WorkUnit> = Vec::with_capacity(parallel_tests.len());
    let mut split_files = 0usize;
    let mut split_test_count = 0usize;

    for (test, est) in parallel_tests {
        let shared_imports: Arc<[String]> = test.affinity_imports.iter().cloned().collect();
        if split_opts.enabled && requested_workers > 1 && est > split_cutoff {
            let split_opt = match precomputed_splits.and_then(|map| map.get(test.key.as_str())) {
                Some(cached) => cached.clone(),
                None => verified_split_candidate(test, est, cache),
            };
            if let Some(split) = split_opt {
                split_files += 1;
                split_test_count += split.nodes.len();
                for (node_id, node_secs) in split.nodes {
                    work_units.push(WorkUnit {
                        target: node_id.to_string(),
                        estimated_secs: node_secs.max(0.01),
                        affinity_imports: Arc::clone(&shared_imports),
                        conftest_dir: test.conftest_dir.clone(),
                    });
                }
                continue;
            }
        }
        work_units.push(WorkUnit {
            target: test.key.clone(),
            estimated_secs: est,
            affinity_imports: shared_imports,
            conftest_dir: test.conftest_dir.clone(),
        });
    }

    let worker_count = requested_workers.min(work_units.len());
    work_units.sort_by(|a, b| {
        b.estimated_secs
            .total_cmp(&a.estimated_secs)
            .then_with(|| b.affinity_imports.len().cmp(&a.affinity_imports.len()))
            .then_with(|| a.target.cmp(&b.target))
    });
    let import_costs = cached_import_costs(cache);
    let (ctx, interned_units) = build_packing_context_for_units(&work_units, &import_costs);
    let mut scratch = PackScratch::new(worker_count, ctx.num_imports(), ctx.num_conftests(), true);
    let parallel_buckets =
        pack_work_units_interned(&ctx, &interned_units, worker_count, &mut scratch);

    ExecutionPlan {
        parallel_buckets,
        work_units,
        gui_files,
        gui_folded_files,
        serial_files,
        serial_affinity_imports,
        split_files,
        split_test_count,
        has_cold_estimates,
    }
}

/// Compact, contiguous bit table storing `rows` bitsets of `num_bits` bits each.
struct BitTable {
    words_per_row: usize,
    data: Vec<u64>,
}

impl BitTable {
    fn new(rows: usize, num_bits: usize) -> Self {
        let words_per_row = num_bits.div_ceil(64);
        Self {
            words_per_row,
            data: vec![0; rows * words_per_row],
        }
    }

    fn clear_prefix(&mut self, rows: usize) {
        let len = (rows * self.words_per_row).min(self.data.len());
        self.data[..len].fill(0);
    }

    fn contains(&self, row: usize, bit: usize) -> bool {
        let offset = row * self.words_per_row + (bit >> 6);
        (self.data[offset] & (1_u64 << (bit & 63))) != 0
    }

    fn insert(&mut self, row: usize, bit: usize) -> bool {
        let offset = row * self.words_per_row + (bit >> 6);
        let mask = 1_u64 << (bit & 63);
        let word = &mut self.data[offset];
        let is_new = (*word & mask) == 0;
        *word |= mask;
        is_new
    }
}

/// String-free interned tables shared across bucket-packing calls so scoring uses
/// dense slice indexing and bit tests instead of repeated string hashing.
struct PackingContext<'a> {
    import_names: Vec<&'a str>,
    conftest_names: Vec<&'a str>,
    import_weights: Vec<f64>,
    import_costs: Vec<Option<f64>>,
    positive_cost_imports: Vec<(usize, f64)>,
    import_pool: Vec<usize>,
}

impl PackingContext<'_> {
    fn num_imports(&self) -> usize {
        self.import_names.len()
    }

    fn num_conftests(&self) -> usize {
        self.conftest_names.len()
    }

    fn unit_import_ids(&self, unit: &InternedUnit<'_>) -> &[usize] {
        &self.import_pool[unit.import_start..unit.import_start + unit.import_len]
    }
}

#[derive(Clone, Copy)]
struct InternedUnit<'a> {
    target: &'a str,
    estimated_secs: f64,
    import_start: usize,
    import_len: usize,
    raw_import_len: usize,
    conftest_id: Option<usize>,
    dominant_unknown: Option<usize>,
    empty_import_secs: f64,
    total_weight: f64,
    has_unknown_positive_import: bool,
}

struct PendingUnitMeta<'a> {
    target: &'a str,
    estimated_secs: f64,
    import_start: usize,
    import_len: usize,
    raw_import_len: usize,
    conftest_id: Option<usize>,
}

struct PackingBuilder<'a> {
    import_ids: HashMap<&'a str, usize>,
    import_names: Vec<&'a str>,
    conftest_ids: HashMap<&'a str, usize>,
    conftest_names: Vec<&'a str>,
    import_pool: Vec<usize>,
    file_imports: HashMap<&'a str, HashSet<usize>>,
}

impl<'a> PackingBuilder<'a> {
    fn new(estimated_files: usize) -> Self {
        Self {
            import_ids: HashMap::new(),
            import_names: Vec::new(),
            conftest_ids: HashMap::new(),
            conftest_names: Vec::new(),
            import_pool: Vec::new(),
            file_imports: HashMap::with_capacity(estimated_files),
        }
    }

    fn intern_import(&mut self, name: &'a str) -> usize {
        if let Some(&id) = self.import_ids.get(name) {
            return id;
        }
        let id = self.import_names.len();
        self.import_names.push(name);
        self.import_ids.insert(name, id);
        id
    }

    fn intern_conftest(&mut self, dir: &'a str) -> Option<usize> {
        if dir.is_empty() {
            return None;
        }
        if let Some(&id) = self.conftest_ids.get(dir) {
            return Some(id);
        }
        let id = self.conftest_names.len();
        self.conftest_names.push(dir);
        self.conftest_ids.insert(dir, id);
        Some(id)
    }

    fn push_unit(
        &mut self,
        target: &'a str,
        estimated_secs: f64,
        imports: impl IntoIterator<Item = &'a str>,
        conftest_dir: &'a str,
    ) -> PendingUnitMeta<'a> {
        let import_start = self.import_pool.len();
        let mut raw_import_len = 0usize;
        for imp in imports {
            let id = self.intern_import(imp);
            self.import_pool.push(id);
            raw_import_len += 1;
        }
        let slice = &mut self.import_pool[import_start..];
        slice.sort_unstable();
        let unique_len = dedup_sorted_prefix(slice);
        self.import_pool.truncate(import_start + unique_len);

        let seen = self
            .file_imports
            .entry(target_file_key(target))
            .or_default();
        for &id in &self.import_pool[import_start..import_start + unique_len] {
            seen.insert(id);
        }

        let conftest_id = self.intern_conftest(conftest_dir);
        PendingUnitMeta {
            target,
            estimated_secs,
            import_start,
            import_len: unique_len,
            raw_import_len,
            conftest_id,
        }
    }

    fn finish(
        self,
        pending: Vec<PendingUnitMeta<'a>>,
        import_costs_map: &BTreeMap<String, f64>,
    ) -> (PackingContext<'a>, Vec<InternedUnit<'a>>) {
        let num_imports = self.import_names.len();
        let total_docs = self.file_imports.len();
        let mut import_doc_freq = vec![0usize; num_imports];
        for seen in self.file_imports.values() {
            for &id in seen {
                import_doc_freq[id] += 1;
            }
        }
        // Compute IDF weights across distinct source files so splitting one heavy-import
        // file into many node IDs does not collapse that library's IDF weight.
        let import_weights: Vec<f64> = import_doc_freq
            .into_iter()
            .map(|df| import_idf_weight(df, total_docs))
            .collect();

        let mut import_costs = Vec::with_capacity(num_imports);
        let mut positive_cost_imports = Vec::new();
        for (id, &name) in self.import_names.iter().enumerate() {
            let cost = import_costs_map.get(name).copied();
            if let Some(c) = cost {
                if c > 0.0 {
                    positive_cost_imports.push((id, c));
                }
            }
            import_costs.push(cost);
        }

        let ctx = PackingContext {
            import_names: self.import_names,
            conftest_names: self.conftest_names,
            import_weights,
            import_costs,
            positive_cost_imports,
            import_pool: self.import_pool,
        };

        let units: Vec<InternedUnit<'a>> = pending
            .into_iter()
            .map(|m| {
                let imp_ids = &ctx.import_pool[m.import_start..m.import_start + m.import_len];
                let (
                    dominant_unknown,
                    empty_import_secs,
                    total_weight,
                    has_unknown_positive_import,
                ) = compute_unit_import_meta(&ctx, imp_ids);
                InternedUnit {
                    target: m.target,
                    estimated_secs: m.estimated_secs,
                    import_start: m.import_start,
                    import_len: m.import_len,
                    raw_import_len: m.raw_import_len,
                    conftest_id: m.conftest_id,
                    dominant_unknown,
                    empty_import_secs,
                    total_weight,
                    has_unknown_positive_import,
                }
            })
            .collect();

        (ctx, units)
    }
}

fn dedup_sorted_prefix(slice: &mut [usize]) -> usize {
    if slice.len() <= 1 {
        return slice.len();
    }
    let mut write = 1usize;
    for read in 1..slice.len() {
        if slice[read] != slice[write - 1] {
            slice[write] = slice[read];
            write += 1;
        }
    }
    write
}

fn compute_unit_import_meta(
    ctx: &PackingContext<'_>,
    imp_ids: &[usize],
) -> (Option<usize>, f64, f64, bool) {
    let mut empty_import_secs = 0.0_f64;
    let mut total_weight = 0.0_f64;
    let mut has_unknown_positive_import = false;
    let mut best_unknown: Option<(usize, f64)> = None;

    for &imp_id in imp_ids {
        let known_cost = ctx.import_costs[imp_id];
        if let Some(cost) = known_cost {
            empty_import_secs += cost;
        }
        let weight = ctx.import_weights[imp_id];
        if weight > 0.0 {
            total_weight += weight;
            if known_cost.is_none() {
                has_unknown_positive_import = true;
                let replace = match best_unknown {
                    None => true,
                    Some((best_id, best_w)) => {
                        weight > best_w + 1e-12
                            || ((weight - best_w).abs() <= 1e-12
                                && ctx.import_names[imp_id] < ctx.import_names[best_id])
                    }
                };
                if replace {
                    best_unknown = Some((imp_id, weight));
                }
            }
        }
    }

    (
        best_unknown.map(|(id, _)| id),
        empty_import_secs,
        total_weight,
        has_unknown_positive_import,
    )
}

fn build_packing_context_for_tests<'a>(
    parallel_tests: &[&'a TestFile],
    profiles: &[FileProfile<'a>],
    import_costs: &BTreeMap<String, f64>,
) -> (PackingContext<'a>, Vec<InternedUnit<'a>>) {
    let mut builder = PackingBuilder::new(parallel_tests.len());
    let mut pending = Vec::with_capacity(parallel_tests.len());
    for (&test, profile) in parallel_tests.iter().zip(profiles) {
        pending.push(builder.push_unit(
            test.key.as_str(),
            profile.est,
            test.affinity_imports.iter().map(String::as_str),
            test.conftest_dir.as_str(),
        ));
    }
    builder.finish(pending, import_costs)
}

fn build_packing_context_for_units<'a>(
    work_units: &'a [WorkUnit],
    import_costs: &BTreeMap<String, f64>,
) -> (PackingContext<'a>, Vec<InternedUnit<'a>>) {
    let mut builder = PackingBuilder::new(work_units.len());
    let mut pending = Vec::with_capacity(work_units.len());
    for unit in work_units {
        pending.push(builder.push_unit(
            unit.target.as_str(),
            unit.estimated_secs,
            unit.affinity_imports.iter().map(String::as_str),
            unit.conftest_dir.as_str(),
        ));
    }
    builder.finish(pending, import_costs)
}

fn sort_interned_units_lpt(units: &mut [InternedUnit<'_>]) {
    // LPT order: longest estimated duration first; on ties, place units with more imports
    // first so they seed buckets before pure-unit files.
    units.sort_by(|a, b| {
        b.estimated_secs
            .total_cmp(&a.estimated_secs)
            .then_with(|| b.raw_import_len.cmp(&a.raw_import_len))
            .then_with(|| a.target.cmp(b.target))
    });
}

struct BucketSummary {
    max_projected: f64,
    max_import_overhead: f64,
    total_bucket_imports: f64,
}

/// Reusable scratch buffers across `pack` iterations so auto-tuning performs zero
/// per-`p` heap allocations inside `for p in 2..=max_workers`.
struct PackScratch {
    lib_test_secs: Vec<f64>,
    bucket_imports: BitTable,
    bucket_conftests: BitTable,
    claimed_imports: BitTable,
    estimated_secs: Vec<f64>,
    import_secs: Vec<f64>,
    file_counts: Vec<usize>,
    remaining_counts: Vec<usize>,
    remaining_secs: Vec<f64>,
    active_families: Vec<usize>,
    active_family_pos: Vec<usize>,
    // Populated only when `emit_buckets` is true.
    emit_buckets: bool,
    bucket_files: Vec<Vec<String>>,
    bucket_import_counts: Vec<BTreeMap<usize, usize>>,
    bucket_conftest_lists: Vec<Vec<usize>>,
}

impl PackScratch {
    fn new(
        max_workers: usize,
        num_imports: usize,
        num_conftests: usize,
        emit_buckets: bool,
    ) -> Self {
        let workers = max_workers.max(1);
        Self {
            lib_test_secs: vec![0.0; num_imports],
            bucket_imports: BitTable::new(workers, num_imports),
            bucket_conftests: BitTable::new(workers, num_conftests),
            claimed_imports: BitTable::new(1, num_imports),
            estimated_secs: vec![0.0; workers],
            import_secs: vec![0.0; workers],
            file_counts: vec![0; workers],
            remaining_counts: vec![0; num_imports],
            remaining_secs: vec![0.0; num_imports],
            active_families: Vec::new(),
            active_family_pos: vec![usize::MAX; num_imports],
            emit_buckets,
            bucket_files: if emit_buckets {
                (0..workers).map(|_| Vec::new()).collect()
            } else {
                Vec::new()
            },
            bucket_import_counts: if emit_buckets {
                (0..workers).map(|_| BTreeMap::new()).collect()
            } else {
                Vec::new()
            },
            bucket_conftest_lists: if emit_buckets {
                (0..workers).map(|_| Vec::new()).collect()
            } else {
                Vec::new()
            },
        }
    }

    fn reset(&mut self, worker_count: usize) {
        self.bucket_imports.clear_prefix(worker_count);
        self.bucket_conftests.clear_prefix(worker_count);
        self.claimed_imports.clear_prefix(1);
        self.estimated_secs[..worker_count].fill(0.0);
        self.import_secs[..worker_count].fill(0.0);
        self.file_counts[..worker_count].fill(0);
        for &fam in &self.active_families {
            self.remaining_counts[fam] = 0;
            self.remaining_secs[fam] = 0.0;
            self.active_family_pos[fam] = usize::MAX;
        }
        self.active_families.clear();
        if self.emit_buckets {
            for idx in 0..worker_count {
                self.bucket_files[idx].clear();
                self.bucket_import_counts[idx].clear();
                self.bucket_conftest_lists[idx].clear();
            }
        }
    }
}

fn estimate_target_bucket_secs_interned(
    ctx: &PackingContext<'_>,
    work_units: &[InternedUnit<'_>],
    worker_count: usize,
    lib_test_secs: &mut [f64],
) -> f64 {
    let test_total_est: f64 = work_units.iter().map(|u| u.estimated_secs).sum();
    if ctx.positive_cost_imports.is_empty() {
        return (test_total_est / worker_count as f64).max(0.1);
    }

    lib_test_secs.fill(0.0);
    for unit in work_units {
        for &imp_id in ctx.unit_import_ids(unit) {
            if ctx.import_costs[imp_id].is_some() {
                lib_test_secs[imp_id] += unit.estimated_secs;
            }
        }
    }

    let mut unique_import_secs = 0.0_f64;
    for &(imp_id, cost) in &ctx.positive_cost_imports {
        if lib_test_secs[imp_id] > 0.0 {
            unique_import_secs += cost;
        }
    }
    if unique_import_secs <= 0.0 {
        return (test_total_est / worker_count as f64).max(0.1);
    }

    let initial_avg = ((test_total_est + unique_import_secs) / worker_count as f64).max(0.1);
    let mut est_total_import_secs = 0.0_f64;
    for &(imp_id, cost) in &ctx.positive_cost_imports {
        let lib_secs = lib_test_secs[imp_id];
        if lib_secs > 0.0 {
            let per_shard_cap = (initial_avg - cost).max(0.1);
            let min_shards = (lib_secs / per_shard_cap)
                .ceil()
                .clamp(1.0, worker_count as f64);
            est_total_import_secs += min_shards * cost;
        }
    }
    ((test_total_est + est_total_import_secs) / worker_count as f64).max(0.1)
}

fn run_pack_interned(
    ctx: &PackingContext<'_>,
    work_units: &[InternedUnit<'_>],
    worker_count: usize,
    scratch: &mut PackScratch,
) {
    if worker_count == 0 {
        return;
    }
    let target_bucket_secs = estimate_target_bucket_secs_interned(
        ctx,
        work_units,
        worker_count,
        &mut scratch.lib_test_secs,
    );
    let balance_budget = target_bucket_secs * 1.15;
    let min_reserved_secs = target_bucket_secs * 0.25;
    scratch.reset(worker_count);

    for unit in work_units {
        if let Some(fam) = unit.dominant_unknown {
            if scratch.remaining_counts[fam] == 0 {
                scratch.active_family_pos[fam] = scratch.active_families.len();
                scratch.active_families.push(fam);
            }
            scratch.remaining_counts[fam] += 1;
            scratch.remaining_secs[fam] += unit.estimated_secs;
        }
    }

    for unit in work_units {
        if let Some(fam) = unit.dominant_unknown {
            let count = &mut scratch.remaining_counts[fam];
            *count -= 1;
            let secs = &mut scratch.remaining_secs[fam];
            *secs = (*secs - unit.estimated_secs).max(0.0);
            if *count == 0 {
                let pos = scratch.active_family_pos[fam];
                scratch.active_family_pos[fam] = usize::MAX;
                let last = scratch.active_families.pop().unwrap_or(fam);
                if pos < scratch.active_families.len() {
                    scratch.active_families[pos] = last;
                    scratch.active_family_pos[last] = pos;
                }
            }
        }

        let mut empty_bucket_count = 0usize;
        let mut first_empty_bucket: Option<usize> = None;
        for (idx, &count) in scratch.file_counts.iter().enumerate().take(worker_count) {
            if count == 0 {
                if first_empty_bucket.is_none() {
                    first_empty_bucket = Some(idx);
                }
                empty_bucket_count += 1;
            }
        }

        let reserve_empty = if empty_bucket_count > 0 && !scratch.active_families.is_empty() {
            let mut unclaimed_buckets_needed = 0usize;
            for &fam in &scratch.active_families {
                let secs = scratch.remaining_secs[fam];
                if !scratch.claimed_imports.contains(0, fam) && secs >= min_reserved_secs {
                    unclaimed_buckets_needed +=
                        (secs / balance_budget.max(0.1)).ceil().max(1.0) as usize;
                }
            }
            let is_unclaimed_family = unit
                .dominant_unknown
                .is_some_and(|fam| !scratch.claimed_imports.contains(0, fam));
            empty_bucket_count <= unclaimed_buckets_needed
                && !is_unclaimed_family
                && (0..worker_count).any(|idx| {
                    if scratch.file_counts[idx] == 0 {
                        return false;
                    }
                    if let Some(fam) = unit.dominant_unknown {
                        if !scratch.bucket_imports.contains(idx, fam) {
                            return false;
                        }
                    }
                    let mut added_known = 0.0_f64;
                    for &imp_id in ctx.unit_import_ids(unit) {
                        if !scratch.bucket_imports.contains(idx, imp_id) {
                            if let Some(cost) = ctx.import_costs[imp_id] {
                                added_known += cost;
                            }
                        }
                    }
                    scratch.estimated_secs[idx]
                        + scratch.import_secs[idx]
                        + unit.estimated_secs
                        + added_known
                        <= balance_budget + 1e-9
                })
        } else {
            false
        };

        let mut best_idx = 0usize;
        let mut best_score = f64::INFINITY;
        let mut best_load = f64::INFINITY;
        let mut best_len = usize::MAX;

        for idx in 0..worker_count {
            let file_count = scratch.file_counts[idx];
            if file_count == 0 && (reserve_empty || first_empty_bucket != Some(idx)) {
                continue;
            }
            let current_load = scratch.estimated_secs[idx] + scratch.import_secs[idx];
            let score = bucket_score_interned(
                idx,
                current_load,
                ctx,
                &scratch.bucket_imports,
                &scratch.bucket_conftests,
                &scratch.claimed_imports,
                unit,
                target_bucket_secs,
                balance_budget,
            );
            let ord = score
                .total_cmp(&best_score)
                .then_with(|| current_load.total_cmp(&best_load))
                .then_with(|| file_count.cmp(&best_len));
            if ord == Ordering::Less {
                best_idx = idx;
                best_score = score;
                best_load = current_load;
                best_len = file_count;
            }
        }

        scratch.file_counts[best_idx] += 1;
        scratch.estimated_secs[best_idx] += unit.estimated_secs;
        if scratch.emit_buckets {
            scratch.bucket_files[best_idx].push(unit.target.to_string());
        }
        for &imp_id in ctx.unit_import_ids(unit) {
            if scratch.bucket_imports.insert(best_idx, imp_id) {
                if let Some(cost) = ctx.import_costs[imp_id] {
                    scratch.import_secs[best_idx] += cost;
                }
            }
            scratch.claimed_imports.insert(0, imp_id);
            if scratch.emit_buckets {
                *scratch.bucket_import_counts[best_idx]
                    .entry(imp_id)
                    .or_insert(0) += 1;
            }
        }
        if let Some(conftest_id) = unit.conftest_id {
            if scratch.bucket_conftests.insert(best_idx, conftest_id) && scratch.emit_buckets {
                scratch.bucket_conftest_lists[best_idx].push(conftest_id);
            }
        }
    }
}

fn score_work_units_interned(
    ctx: &PackingContext<'_>,
    work_units: &[InternedUnit<'_>],
    worker_count: usize,
    scratch: &mut PackScratch,
) -> BucketSummary {
    run_pack_interned(ctx, work_units, worker_count, scratch);
    let mut max_projected = 0.0_f64;
    let mut max_import_overhead = 0.0_f64;
    let mut total_bucket_imports = 0.0_f64;
    for idx in 0..worker_count {
        if scratch.file_counts[idx] == 0 {
            continue;
        }
        let imp = scratch.import_secs[idx];
        let proj = scratch.estimated_secs[idx] + imp;
        max_projected = max_projected.max(proj);
        max_import_overhead = max_import_overhead.max(imp);
        total_bucket_imports += imp;
    }
    BucketSummary {
        max_projected,
        max_import_overhead,
        total_bucket_imports,
    }
}

fn pack_work_units_interned(
    ctx: &PackingContext<'_>,
    work_units: &[InternedUnit<'_>],
    worker_count: usize,
    scratch: &mut PackScratch,
) -> Vec<Bucket> {
    debug_assert!(scratch.emit_buckets);
    run_pack_interned(ctx, work_units, worker_count, scratch);
    let mut buckets = Vec::with_capacity(worker_count);
    for idx in 0..worker_count {
        if scratch.file_counts[idx] == 0 {
            continue;
        }
        let id = buckets.len();
        buckets.push(Bucket {
            id,
            files: std::mem::take(&mut scratch.bucket_files[idx]),
            estimated_secs: scratch.estimated_secs[idx],
            import_overhead_secs: scratch.import_secs[idx],
            affinity_groups: summarize_affinity(
                &scratch.bucket_import_counts[idx],
                &ctx.import_names,
                &scratch.bucket_conftest_lists[idx],
                &ctx.conftest_names,
            ),
        });
    }
    buckets
}

#[derive(Clone)]
struct SplitCandidate<'a> {
    slowest_node: f64,
    nodes: Vec<(&'a str, f64)>,
}

struct FileProfile<'a> {
    est: f64,
    split: Option<SplitCandidate<'a>>,
}

fn split_cutoff_secs(total_est: f64, requested_workers: usize, threshold: f64) -> f64 {
    let split_target_secs = (total_est / requested_workers.max(1) as f64).max(0.1);
    split_target_secs * threshold.max(1.0)
}

/// Gate splitting on estimated critical-path reduction so heavily skewed files
/// (e.g. `[10.0s, 0.02s, 0.02s, 0.02s]`) are not split across workers for negligible gain.
fn worth_splitting_slowest_node(est: f64, nodes: &[(&str, f64)]) -> Option<f64> {
    let mut raw_total = 0.0_f64;
    let mut raw_slowest = 0.0_f64;
    let mut scheduled_slowest = 0.0_f64;
    for &(_, dur) in nodes {
        let d = dur.max(0.0);
        raw_total += d;
        raw_slowest = raw_slowest.max(d);
        scheduled_slowest = scheduled_slowest.max(d.max(0.01));
    }
    // Bound saving by both the file estimate and node sum so stale cache entries do not
    // fabricate parallelizable headroom.
    let max_saving = (est - raw_slowest)
        .max(0.0)
        .min((raw_total - raw_slowest).max(0.0));
    let denom = est.max(raw_total);
    if denom > 0.0
        && max_saving >= MIN_SPLIT_SAVING_SECS
        && (max_saving / denom) >= MIN_SPLIT_SAVING_RATIO
    {
        Some(scheduled_slowest)
    } else {
        None
    }
}

fn verified_split_candidate<'a>(
    test: &'a TestFile,
    est: f64,
    cache: &'a TimingCache,
) -> Option<SplitCandidate<'a>> {
    if est < MIN_SPLIT_FILE_SECS {
        return None;
    }
    let nodes = verified_split_nodes(test, cache)?;
    let slowest_node = worth_splitting_slowest_node(est, &nodes)?;
    Some(SplitCandidate {
        slowest_node,
        nodes,
    })
}

/// Return verified `(node_id, duration_secs)` pairs for `test` if it is split-safe,
/// has at least 2 statically discovered tests, and its cached per-test node IDs match
/// the static definitions exactly (ensuring newly added or removed tests trigger a
/// safe file-level fallback).
fn verified_split_nodes<'a>(
    test: &'a TestFile,
    cache: &'a TimingCache,
) -> Option<Vec<(&'a str, f64)>> {
    if test.is_serial || test.is_gui_serial || !test.split_safe || test.test_nodes.len() < 2 {
        return None;
    }
    let cached = cached_test_durations_for_file(cache, &test.key);
    if cached.len() != test.test_nodes.len() {
        return None;
    }
    let exact_match = cached
        .iter()
        .zip(test.test_nodes.iter())
        .all(|((cached_id, _), static_id)| *cached_id == static_id.as_str());
    if exact_match {
        Some(cached)
    } else {
        None
    }
}

/// Weight applied to the fair-share affinity floor and headroom scaling.
const FAIR_SHARE_BASE_CREDIT: f64 = 0.50;
const OVER_TARGET_CREDIT_WEIGHT: f64 = 0.20;
const OVER_BUDGET_CREDIT_WEIGHT: f64 = 0.05;
const DUPLICATE_IMPORT_PENALTY_WEIGHT: f64 = 0.35;

#[allow(clippy::too_many_arguments)]
fn bucket_score_interned(
    bucket_idx: usize,
    current_load: f64,
    ctx: &PackingContext<'_>,
    bucket_imports: &BitTable,
    bucket_conftests: &BitTable,
    claimed_imports: &BitTable,
    unit: &InternedUnit<'_>,
    target_bucket_secs: f64,
    balance_budget: f64,
) -> f64 {
    // Score an empty bucket at its cold import cost (0.0 when no import costs are cached)
    // so warm buckets can absorb matching imports within fair share without forcing extra
    // processes to pay duplicate cold imports.
    if current_load <= 0.0 {
        return unit.empty_import_secs;
    }

    let mut added_import_secs = 0.0_f64;
    let mut import_overlap = 0.0_f64;
    let mut overlap = 0.0_f64;
    let mut new_claimed_unknown_weight = 0.0_f64;
    if unit.import_len > 0 {
        let mut shared_weight = 0.0_f64;
        for &imp_id in ctx.unit_import_ids(unit) {
            let weight = ctx.import_weights[imp_id];
            if bucket_imports.contains(bucket_idx, imp_id) {
                if weight > 0.0 {
                    shared_weight += weight;
                }
            } else if let Some(cost) = ctx.import_costs[imp_id] {
                added_import_secs += cost;
            } else if weight > 0.0 && claimed_imports.contains(0, imp_id) {
                new_claimed_unknown_weight += weight;
            }
        }
        if unit.total_weight > 0.0 {
            import_overlap = shared_weight / unit.total_weight;
            overlap += import_overlap;
        }
    }

    if let Some(conftest_id) = unit.conftest_id {
        if bucket_conftests.contains(bucket_idx, conftest_id) {
            overlap += 0.25;
        }
    }

    let projected_load = current_load + unit.estimated_secs + added_import_secs;
    let within_fair_share = projected_load <= target_bucket_secs + 1e-9;

    let credit = if overlap > 0.0 {
        let prefer_warm_within_fair_share = within_fair_share
            && ((unit.empty_import_secs > 0.0 && added_import_secs < unit.empty_import_secs)
                || (import_overlap > 0.0
                    && unit.has_unknown_positive_import
                    && added_import_secs <= unit.empty_import_secs));
        if prefer_warm_within_fair_share {
            // Ensure a warm bucket with matching imports and fair-share headroom beats an
            // empty bucket (including 0.0 when import costs are missing) while keeping
            // lighter warm buckets preferred.
            overlap * target_bucket_secs
        } else {
            let weight = if within_fair_share {
                let headroom =
                    ((target_bucket_secs - current_load) / target_bucket_secs).clamp(0.0, 1.0);
                target_bucket_secs
                    * (FAIR_SHARE_BASE_CREDIT + (1.0 - FAIR_SHARE_BASE_CREDIT) * headroom)
            } else if projected_load <= balance_budget {
                let span = (balance_budget - target_bucket_secs).max(1e-6);
                let headroom = ((balance_budget - projected_load) / span).clamp(0.0, 1.0);
                target_bucket_secs * OVER_TARGET_CREDIT_WEIGHT * headroom
            } else {
                target_bucket_secs * OVER_BUDGET_CREDIT_WEIGHT
            };
            let raw_credit = overlap * weight;
            if within_fair_share {
                raw_credit
            } else {
                // Once over fair share, never beat an empty bucket's cold score.
                let cap = if unit.empty_import_secs > 0.0 {
                    (current_load + added_import_secs - unit.empty_import_secs - 1e-6).max(0.0)
                } else {
                    current_load
                };
                raw_credit.min(cap)
            }
        }
    } else {
        0.0
    };

    let duplicate_import_penalty = if new_claimed_unknown_weight > 0.0 && unit.total_weight > 0.0 {
        let ratio = new_claimed_unknown_weight / unit.total_weight;
        ratio * target_bucket_secs * DUPLICATE_IMPORT_PENALTY_WEIGHT
    } else {
        0.0
    };

    current_load + added_import_secs - credit + duplicate_import_penalty
}

fn summarize_affinity(
    import_counts: &BTreeMap<usize, usize>,
    import_names: &[&str],
    conftest_ids: &[usize],
    conftest_names: &[&str],
) -> Vec<String> {
    if !import_counts.is_empty() {
        let mut ranked: Vec<(&str, usize)> = import_counts
            .iter()
            .map(|(&id, &count)| (import_names[id], count))
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));

        let mut summary: Vec<String> = ranked
            .iter()
            .take(MAX_DISPLAY_IMPORTS)
            .map(|(name, _)| (*name).to_string())
            .collect();
        if ranked.len() > MAX_DISPLAY_IMPORTS {
            summary.push(format!("+{} more", ranked.len() - MAX_DISPLAY_IMPORTS));
        }
        return summary;
    }

    if !conftest_ids.is_empty() {
        let mut dirs: Vec<&str> = conftest_ids.iter().map(|&id| conftest_names[id]).collect();
        dirs.sort_unstable();
        return dirs.into_iter().map(|d| format!("conftest:{d}")).collect();
    }

    vec!["pure-unit".to_string()]
}

fn estimate_file_duration(test: &TestFile, cache: &TimingCache) -> f64 {
    if let Some(&secs) = cache.get(&test.key) {
        return secs.max(0.05);
    }
    // Cold-start heuristic: pure-unit files typically complete in tens of milliseconds,
    // while files with third-party imports tend to have higher startup/test cost.
    if test.affinity_imports.is_empty() {
        0.05
    } else {
        0.15 + (test.affinity_imports.len() as f64) * 0.15
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test(key: &str, imports: &[&str], conftest: &str, serial: bool) -> TestFile {
        TestFile {
            key: key.to_string(),
            affinity_imports: imports.iter().map(|s| (*s).to_string()).collect(),
            gui_imports: std::collections::BTreeSet::new(),
            is_gui_serial: false,
            conftest_dir: conftest.to_string(),
            is_serial: serial,
            test_nodes: std::collections::BTreeSet::new(),
            split_safe: !serial,
        }
    }

    #[test]
    fn build_plan_should_isolate_serial_tests() {
        let tests = vec![
            make_test("tests/test_a.py", &[], "", false),
            make_test("tests/test_excel.py", &["openpyxl"], "", true),
            make_test("tests/test_b.py", &[], "", false),
        ];
        let plan = build_plan(&tests, &BTreeMap::new(), 4);
        assert_eq!(plan.serial_files, vec!["tests/test_excel.py"]);
        assert_eq!(plan.parallel_buckets.len(), 2);
    }

    #[test]
    fn build_plan_should_cluster_same_heavy_imports_together_when_balanced() {
        let tests = vec![
            make_test("tests/heavy_1.py", &["heavy_pkg"], "", false),
            make_test("tests/heavy_2.py", &["heavy_pkg"], "", false),
            make_test("tests/light_1.py", &[], "", false),
            make_test("tests/light_2.py", &[], "", false),
        ];
        let mut cache = BTreeMap::new();
        cache.insert("tests/heavy_1.py".to_string(), 1.0);
        cache.insert("tests/heavy_2.py".to_string(), 1.0);
        cache.insert("tests/light_1.py".to_string(), 1.0);
        cache.insert("tests/light_2.py".to_string(), 1.0);

        let plan = build_plan(&tests, &cache, 2);
        assert_eq!(plan.parallel_buckets.len(), 2);

        // Both heavy tests should land in the same bucket, and both light tests in the other.
        let b0 = &plan.parallel_buckets[0].files;
        let b1 = &plan.parallel_buckets[1].files;
        let heavy_together = (b0.contains(&"tests/heavy_1.py".to_string())
            && b0.contains(&"tests/heavy_2.py".to_string()))
            || (b1.contains(&"tests/heavy_1.py".to_string())
                && b1.contains(&"tests/heavy_2.py".to_string()));
        assert!(
            heavy_together,
            "expected heavy tests to be clustered: {plan:?}"
        );
    }

    #[test]
    fn build_plan_should_balance_durations_with_lpt() {
        let tests = vec![
            make_test("tests/t1.py", &["a"], "", false),
            make_test("tests/t2.py", &["b"], "", false),
            make_test("tests/t3.py", &["c"], "", false),
            make_test("tests/t4.py", &["d"], "", false),
        ];
        let mut cache = BTreeMap::new();
        cache.insert("tests/t1.py".to_string(), 10.0);
        cache.insert("tests/t2.py".to_string(), 6.0);
        cache.insert("tests/t3.py".to_string(), 5.0);
        cache.insert("tests/t4.py".to_string(), 4.0);

        let plan = build_plan(&tests, &cache, 2);
        let max_bucket = plan
            .parallel_buckets
            .iter()
            .map(|b| b.estimated_secs)
            .fold(0.0_f64, f64::max);
        assert!(
            max_bucket <= 14.01,
            "expected balanced buckets (14s & 11s), got max {max_bucket}s"
        );
    }

    #[test]
    fn build_plan_should_cluster_partially_overlapping_heavy_imports_together() {
        let tests = vec![
            make_test("tests/test_a.py", &["numpy", "pandas"], "tests", false),
            make_test(
                "tests/test_b.py",
                &["numpy", "pandas", "httpx"],
                "tests",
                false,
            ),
            make_test("tests/test_c.py", &["django"], "tests", false),
            make_test("tests/test_d.py", &["django", "celery"], "tests", false),
        ];
        let mut cache = BTreeMap::new();
        for t in &tests {
            cache.insert(t.key.clone(), 1.0);
        }

        let plan = build_plan(&tests, &cache, 2);
        assert_eq!(plan.parallel_buckets.len(), 2);

        let b0 = &plan.parallel_buckets[0].files;
        let b1 = &plan.parallel_buckets[1].files;
        let data_together = (b0.contains(&"tests/test_a.py".to_string())
            && b0.contains(&"tests/test_b.py".to_string()))
            || (b1.contains(&"tests/test_a.py".to_string())
                && b1.contains(&"tests/test_b.py".to_string()));
        assert!(
            data_together,
            "expected partially overlapping numpy/pandas tests to cluster: {plan:?}"
        );
    }

    #[test]
    fn build_plan_should_summarize_affinity_concisely() {
        let tests = vec![make_test(
            "tests/test_many.py",
            &["a", "b", "c", "d", "e", "f", "g"],
            "tests",
            false,
        )];
        let plan = build_plan(&tests, &BTreeMap::new(), 1);
        let summary = &plan.parallel_buckets[0].affinity_groups;
        assert_eq!(summary.len(), 6);
        assert_eq!(summary.last().map(String::as_str), Some("+2 more"));
    }

    #[test]
    fn choose_worker_count_should_pick_single_worker_for_tiny_suite() {
        let tests: Vec<TestFile> = (0..4)
            .map(|i| make_test(&format!("tests/test_{i}.py"), &[], "", false))
            .collect();
        let mut cache = TimingCache::new();
        for t in &tests {
            cache.insert(t.key.clone(), 0.10);
        }
        cache.insert(crate::cache::STARTUP_OVERHEAD_KEY.to_string(), 0.60);

        let sel = choose_worker_count(&tests, &cache, None, 16, true);
        assert_eq!(sel.jobs, 1);
        assert_eq!(sel.source, JobsSource::AutoTuned);
        assert!(sel.describe().contains("auto: tuned"));
    }

    #[test]
    fn choose_worker_count_should_scale_past_windows_cap_for_large_balanced_suite() {
        let tests: Vec<TestFile> = (0..40)
            .map(|i| make_test(&format!("tests/test_{i:02}.py"), &[], "", false))
            .collect();
        let mut cache = TimingCache::new();
        for t in &tests {
            cache.insert(t.key.clone(), 1.0);
        }
        cache.insert(crate::cache::STARTUP_OVERHEAD_KEY.to_string(), 0.60);

        let sel = choose_worker_count(&tests, &cache, None, 16, true);
        assert_eq!(sel.source, JobsSource::AutoTuned);
        assert!(
            sel.jobs > 4 && sel.jobs <= 16,
            "expected large suite on 16-core Windows to scale past 4 workers, got {}",
            sel.jobs
        );
    }

    #[test]
    fn choose_worker_count_should_cap_workers_for_critical_path_bound_suite() {
        let mut tests = vec![make_test("tests/test_slow.py", &[], "", false)];
        let mut cache = TimingCache::new();
        cache.insert("tests/test_slow.py".to_string(), 10.0);
        for i in 0..10 {
            let key = format!("tests/test_fast_{i}.py");
            tests.push(make_test(&key, &[], "", false));
            cache.insert(key, 0.5);
        }
        cache.insert(crate::cache::STARTUP_OVERHEAD_KEY.to_string(), 0.50);

        // Total = 15s, t_max = 10s -> 2 workers saturate the critical path; extra workers only add overhead.
        let sel = choose_worker_count(&tests, &cache, None, 16, true);
        assert_eq!(sel.source, JobsSource::AutoTuned);
        assert_eq!(sel.jobs, 2);
    }

    #[test]
    fn choose_worker_count_should_fall_back_to_cold_default_without_cache() {
        let tests: Vec<TestFile> = (0..10)
            .map(|i| make_test(&format!("tests/test_{i}.py"), &[], "", false))
            .collect();
        let empty = TimingCache::new();

        let win = choose_worker_count(&tests, &empty, None, 16, true);
        assert_eq!(win.jobs, 4);
        assert_eq!(win.source, JobsSource::ColdDefault);
        assert!(win.describe().contains("cold-cache default"));

        let unix = choose_worker_count(&tests, &empty, None, 16, false);
        assert_eq!(unix.jobs, 8);
        assert_eq!(unix.source, JobsSource::ColdDefault);
    }

    #[test]
    fn estimate_file_duration_should_use_realistic_cold_defaults_and_flag_cold_plan() {
        let empty = TimingCache::new();
        let pure = make_test("tests/test_pure.py", &[], "", false);
        let one_imp = make_test("tests/test_one.py", &["polars"], "", false);
        let two_imp = make_test("tests/test_two.py", &["pandas", "openpyxl"], "", false);

        assert!((estimate_file_duration(&pure, &empty) - 0.05).abs() < 1e-9);
        assert!((estimate_file_duration(&one_imp, &empty) - 0.30).abs() < 1e-9);
        assert!((estimate_file_duration(&two_imp, &empty) - 0.45).abs() < 1e-9);

        let cold_plan = build_plan(&[pure.clone(), one_imp], &empty, 2);
        assert!(cold_plan.has_cold_estimates);

        let mut warm_cache = TimingCache::new();
        warm_cache.insert(pure.key.clone(), 0.2);
        let warm_plan = build_plan(&[pure], &warm_cache, 2);
        assert!(!warm_plan.has_cold_estimates);
    }

    #[test]
    fn choose_worker_count_should_respect_explicit_cli_and_config_overrides() {
        let tests: Vec<TestFile> = (0..4)
            .map(|i| make_test(&format!("tests/test_{i}.py"), &[], "", false))
            .collect();
        let mut cache = TimingCache::new();
        for t in &tests {
            cache.insert(t.key.clone(), 0.05);
        }
        cache.insert(crate::cache::STARTUP_OVERHEAD_KEY.to_string(), 1.0);

        let cli = choose_worker_count(&tests, &cache, Some((6, JobsSource::Cli)), 16, true);
        assert_eq!(cli.jobs, 6);
        assert_eq!(cli.source, JobsSource::Cli);
        assert!(cli.describe().contains("explicit via -j/--jobs"));

        let cfg = choose_worker_count(&tests, &cache, Some((3, JobsSource::Config)), 16, true);
        assert_eq!(cfg.jobs, 3);
        assert_eq!(cfg.source, JobsSource::Config);
        assert!(cfg
            .describe()
            .contains("explicit via [tool.fast-pytest].jobs"));
    }

    fn make_splittable_test(
        key: &str,
        imports: &[&str],
        nodes: &[&str],
        split_safe: bool,
    ) -> TestFile {
        TestFile {
            key: key.to_string(),
            affinity_imports: imports.iter().map(|s| (*s).to_string()).collect(),
            gui_imports: std::collections::BTreeSet::new(),
            is_gui_serial: false,
            conftest_dir: String::new(),
            is_serial: false,
            test_nodes: nodes.iter().map(|n| format!("{key}::{n}")).collect(),
            split_safe,
        }
    }

    #[test]
    fn build_plan_should_split_slow_outlier_file_while_keeping_fast_files_grouped() {
        let tests = vec![
            make_splittable_test(
                "tests/test_outlier.py",
                &["numpy"],
                &["test_1", "test_2", "test_3", "test_4"],
                true,
            ),
            make_splittable_test("tests/test_fast.py", &[], &["test_a", "test_b"], true),
        ];
        let mut cache = TimingCache::new();
        cache.insert("tests/test_outlier.py".to_string(), 8.0);
        cache.insert("tests/test_outlier.py::test_1".to_string(), 2.0);
        cache.insert("tests/test_outlier.py::test_2".to_string(), 2.0);
        cache.insert("tests/test_outlier.py::test_3".to_string(), 2.0);
        cache.insert("tests/test_outlier.py::test_4".to_string(), 2.0);
        cache.insert("tests/test_fast.py".to_string(), 0.4);
        cache.insert("tests/test_fast.py::test_a".to_string(), 0.2);
        cache.insert("tests/test_fast.py::test_b".to_string(), 0.2);

        let plan = build_plan(&tests, &cache, 4);
        assert_eq!(plan.split_files, 1);
        assert_eq!(plan.split_test_count, 4);
        assert_eq!(plan.parallel_buckets.len(), 4);

        let all_targets: Vec<&str> = plan
            .parallel_buckets
            .iter()
            .flat_map(|b| b.files.iter().map(String::as_str))
            .collect();
        assert!(all_targets.contains(&"tests/test_fast.py"));
        assert!(!all_targets.contains(&"tests/test_outlier.py"));
        for n in ["test_1", "test_2", "test_3", "test_4"] {
            let expected = format!("tests/test_outlier.py::{n}");
            assert!(
                all_targets.contains(&expected.as_str()),
                "missing split node {expected}: {all_targets:?}"
            );
        }
    }

    #[test]
    fn build_plan_should_fallback_to_file_level_when_new_test_added() {
        let tests = vec![make_splittable_test(
            "tests/test_outlier.py",
            &[],
            &["test_1", "test_2", "test_3_new"],
            true,
        )];
        let mut cache = TimingCache::new();
        cache.insert("tests/test_outlier.py".to_string(), 6.0);
        cache.insert("tests/test_outlier.py::test_1".to_string(), 3.0);
        cache.insert("tests/test_outlier.py::test_2".to_string(), 3.0);

        let plan = build_plan(&tests, &cache, 2);
        assert_eq!(plan.split_files, 0);
        assert_eq!(plan.parallel_buckets.len(), 1);
        assert_eq!(
            plan.parallel_buckets[0].files,
            vec!["tests/test_outlier.py".to_string()]
        );
    }

    #[test]
    fn build_plan_should_not_split_when_unsafe_or_disabled() {
        let unsafe_file = vec![make_splittable_test(
            "tests/test_fixture.py",
            &[],
            &["test_1", "test_2"],
            false,
        )];
        let mut cache = TimingCache::new();
        cache.insert("tests/test_fixture.py".to_string(), 6.0);
        cache.insert("tests/test_fixture.py::test_1".to_string(), 3.0);
        cache.insert("tests/test_fixture.py::test_2".to_string(), 3.0);

        let plan_unsafe = build_plan(&unsafe_file, &cache, 2);
        assert_eq!(plan_unsafe.split_files, 0);
        assert_eq!(
            plan_unsafe.parallel_buckets[0].files,
            vec!["tests/test_fixture.py".to_string()]
        );

        let safe_file = vec![make_splittable_test(
            "tests/test_fixture.py",
            &[],
            &["test_1", "test_2"],
            true,
        )];
        let plan_disabled = build_plan_with_options(
            &safe_file,
            &cache,
            2,
            SplitOptions {
                enabled: false,
                threshold: DEFAULT_SPLIT_THRESHOLD,
            },
        );
        assert_eq!(plan_disabled.split_files, 0);
        assert_eq!(
            plan_disabled.parallel_buckets[0].files,
            vec!["tests/test_fixture.py".to_string()]
        );
    }

    #[test]
    fn choose_worker_count_should_scale_for_single_splittable_outlier_file() {
        let tests = vec![make_splittable_test(
            "tests/test_giant.py",
            &[],
            &["test_1", "test_2", "test_3", "test_4", "test_5", "test_6"],
            true,
        )];
        let mut cache = TimingCache::new();
        cache.insert("tests/test_giant.py".to_string(), 12.0);
        for i in 1..=6 {
            cache.insert(format!("tests/test_giant.py::test_{i}"), 2.0);
        }
        cache.insert(crate::cache::STARTUP_OVERHEAD_KEY.to_string(), 0.40);

        let sel = choose_worker_count(&tests, &cache, None, 8, false);
        assert_eq!(sel.source, JobsSource::AutoTuned);
        assert!(
            sel.jobs > 1,
            "expected auto-tuning to scale past 1 worker for splittable outlier file, got {}",
            sel.jobs
        );
    }

    #[test]
    fn build_plan_should_use_all_requested_buckets_on_shared_import_suite() {
        let mut tests = Vec::new();
        let mut cache = TimingCache::new();
        for i in 0..16 {
            let key = format!("tests/pandas_reports/test_pandas_{i:02}.py");
            tests.push(make_test(&key, &["bizapp", "pandas"], "tests", false));
            cache.insert(key, 1.75 + (i as f64) * 0.09);
        }
        for i in 0..18 {
            let key = format!("tests/polars_etl/test_polars_{i:02}.py");
            tests.push(make_test(&key, &["bizapp", "polars"], "tests", false));
            cache.insert(key, 0.55 + (i as f64) * 0.02);
        }
        for i in 0..12 {
            let key = format!("tests/ref/test_ref_{i:02}.py");
            tests.push(make_test(&key, &["bizapp"], "tests", false));
            cache.insert(key, 0.25);
        }
        for i in 0..24 {
            let key = format!("tests/unit/test_unit_{i:02}.py");
            tests.push(make_test(&key, &["bizapp"], "tests", false));
            cache.insert(key, 0.08);
        }

        let total: f64 = cache.values().sum();
        let target = total / 8.0;
        let plan = build_plan(&tests, &cache, 8);

        assert_eq!(plan.parallel_buckets.len(), 8);
        let max_est = plan
            .parallel_buckets
            .iter()
            .map(|b| b.estimated_secs)
            .fold(0.0_f64, f64::max);
        assert!(
            max_est <= target * 1.15,
            "expected max shard <= {:.2}s (1.15x target {:.2}s), got {:.2}s",
            target * 1.15,
            target,
            max_est
        );
    }

    #[test]
    fn build_plan_should_penalize_duplicating_claimed_heavy_import_into_other_bucket() {
        let build_ctx = |costs: &BTreeMap<String, f64>| {
            let mut builder = PackingBuilder::new(2);
            let m0 = builder.push_unit("tests/polars_next.py", 0.5, ["bizapp", "polars"], "");
            let m1 = builder.push_unit("tests/pandas_seed.py", 1.0, ["bizapp", "pandas"], "");
            let (mut ctx, units) = builder.finish(vec![m0, m1], costs);
            // Fix explicit weights to mirror ubiquitous `bizapp` (0.0) and heavy libs.
            let id_of = |name: &str| {
                ctx.import_names
                    .iter()
                    .position(|&n| n == name)
                    .expect("import id")
            };
            ctx.import_weights[id_of("bizapp")] = 0.0;
            ctx.import_weights[id_of("pandas")] = 1.4;
            ctx.import_weights[id_of("polars")] = 1.3;
            let mut unit = units[0];
            let (dom, empty_secs, total_w, has_unk) =
                compute_unit_import_meta(&ctx, ctx.unit_import_ids(&unit));
            unit.dominant_unknown = dom;
            unit.empty_import_secs = empty_secs;
            unit.total_weight = total_w;
            unit.has_unknown_positive_import = has_unk;
            let (bizapp, pandas, polars) = (id_of("bizapp"), id_of("pandas"), id_of("polars"));
            (ctx, unit, bizapp, pandas, polars)
        };

        let empty_costs = BTreeMap::new();
        let (ctx, polars_unit, bizapp, pandas, polars) = build_ctx(&empty_costs);
        let mut bucket_imports = BitTable::new(2, ctx.num_imports());
        bucket_imports.insert(0, bizapp);
        bucket_imports.insert(0, pandas);
        bucket_imports.insert(1, bizapp);
        bucket_imports.insert(1, polars);
        let empty_conftests = BitTable::new(2, 0);
        let mut claimed = BitTable::new(1, ctx.num_imports());
        claimed.insert(0, bizapp);
        claimed.insert(0, pandas);
        claimed.insert(0, polars);
        let unclaimed = BitTable::new(1, ctx.num_imports());

        let score_b0 = bucket_score_interned(
            0,
            2.0,
            &ctx,
            &bucket_imports,
            &empty_conftests,
            &claimed,
            &polars_unit,
            4.0,
            4.6,
        );
        let score_b1 = bucket_score_interned(
            1,
            2.0,
            &ctx,
            &bucket_imports,
            &empty_conftests,
            &claimed,
            &polars_unit,
            4.0,
            4.6,
        );
        let score_no_penalty = bucket_score_interned(
            0,
            2.0,
            &ctx,
            &bucket_imports,
            &empty_conftests,
            &unclaimed,
            &polars_unit,
            4.0,
            4.6,
        );

        assert!(score_b1 < score_b0);
        assert!(score_b0 > score_no_penalty);
        // Ubiquitous bizapp carries weight 0.0, so b0 gets no overlap credit at all.
        assert!((score_no_penalty - 2.0).abs() < 1e-9);

        // When measured import cost is known for `polars`, add it directly instead of
        // layering the flat IDF duplicate penalty on top.
        let known_costs = BTreeMap::from([("polars".to_string(), 1.04)]);
        let (ctx_known, polars_known, _, _, _) = build_ctx(&known_costs);
        let score_known = bucket_score_interned(
            0,
            2.0,
            &ctx_known,
            &bucket_imports,
            &empty_conftests,
            &claimed,
            &polars_known,
            4.0,
            4.6,
        );
        assert!(
            (score_known - 3.04).abs() < 1e-9,
            "expected 2.0 + 1.04 = 3.04, got {score_known}"
        );
    }

    #[test]
    fn build_plan_should_not_merge_distinct_heavy_imports_due_to_ubiquitous_package() {
        let mut tests = Vec::new();
        let mut cache = TimingCache::new();
        // Mirror {common, pandas}, {common, polars}, and {common} where `common` is ubiquitous.
        for i in 0..4 {
            let key = format!("tests/pandas/test_p_{i:02}.py");
            tests.push(make_test(&key, &["common", "pandas"], "tests", false));
            cache.insert(key, 1.0);
        }
        for i in 0..4 {
            let key = format!("tests/polars/test_l_{i:02}.py");
            tests.push(make_test(&key, &["common", "polars"], "tests", false));
            cache.insert(key, 1.0);
        }
        for i in 0..8 {
            let key = format!("tests/unit/test_u_{i:02}.py");
            tests.push(make_test(&key, &["common"], "tests", false));
            cache.insert(key, 0.5);
        }
        // Add one file without `common` so `common` has small nonzero IDF weight (16/17).
        tests.push(make_test("tests/smoke/test_smoke.py", &[], "", false));
        cache.insert("tests/smoke/test_smoke.py".to_string(), 0.2);

        let plan = build_plan(&tests, &cache, 3);
        assert_eq!(plan.parallel_buckets.len(), 3);

        for bucket in &plan.parallel_buckets {
            let has_pandas = bucket.files.iter().any(|f| f.contains("/pandas/"));
            let has_polars = bucket.files.iter().any(|f| f.contains("/polars/"));
            assert!(
                !(has_pandas && has_polars),
                "ubiquitous package caused pandas and polars to merge: {bucket:?}"
            );
        }

        let pandas_bucket = plan
            .parallel_buckets
            .iter()
            .find(|b| b.files.iter().any(|f| f.contains("/pandas/")))
            .expect("pandas bucket");
        assert_eq!(
            pandas_bucket
                .files
                .iter()
                .filter(|f| f.contains("/pandas/"))
                .count(),
            4
        );
        let polars_bucket = plan
            .parallel_buckets
            .iter()
            .find(|b| b.files.iter().any(|f| f.contains("/polars/")))
            .expect("polars bucket");
        assert_eq!(
            polars_bucket
                .files
                .iter()
                .filter(|f| f.contains("/polars/"))
                .count(),
            4
        );
    }

    #[test]
    fn work_unit_affinity_summary_should_cap_imports_and_fallback_to_conftest_or_pure_unit() {
        let many_imports = WorkUnit {
            target: "tests/test_a.py".to_string(),
            estimated_secs: 1.0,
            affinity_imports: Arc::from([
                "a".to_string(),
                "b".to_string(),
                "c".to_string(),
                "d".to_string(),
                "e".to_string(),
                "f".to_string(),
                "g".to_string(),
            ]),
            conftest_dir: "tests".to_string(),
        };
        assert_eq!(many_imports.affinity_summary(), "a, b, c, d, e, +2 more");

        let conftest_only = WorkUnit {
            target: "tests/sub/test_b.py".to_string(),
            estimated_secs: 0.5,
            affinity_imports: Arc::from([]),
            conftest_dir: "tests/sub".to_string(),
        };
        assert_eq!(conftest_only.affinity_summary(), "conftest:tests/sub");

        let pure = WorkUnit {
            target: "tests/test_c.py".to_string(),
            estimated_secs: 0.1,
            affinity_imports: Arc::from([]),
            conftest_dir: String::new(),
        };
        assert_eq!(pure.affinity_summary(), "pure-unit");
    }

    #[test]
    fn resolve_overhead_model_should_separate_worker_startup_from_import_collection() {
        // Both dynamic worker startup and static shard overhead present.
        let mut both = TimingCache::new();
        both.insert(crate::cache::WORKER_STARTUP_KEY.to_string(), 0.45);
        both.insert(crate::cache::STARTUP_OVERHEAD_KEY.to_string(), 3.45);
        let (startup, collection) = resolve_overhead_model(&both, true);
        assert!((startup - 0.45).abs() < 1e-6);
        assert!((collection - 3.00).abs() < 1e-6);

        // Dynamic worker startup higher than older static overhead never goes negative.
        let mut worker_higher = TimingCache::new();
        worker_higher.insert(crate::cache::WORKER_STARTUP_KEY.to_string(), 0.85);
        worker_higher.insert(crate::cache::STARTUP_OVERHEAD_KEY.to_string(), 0.60);
        let (startup, collection) = resolve_overhead_model(&worker_higher, true);
        assert!((startup - 0.85).abs() < 1e-6);
        assert!((collection - 0.0).abs() < 1e-6);

        // Static-only cache with heavy imports caps contention-bearing spawn at platform default.
        let mut static_heavy = TimingCache::new();
        static_heavy.insert(crate::cache::STARTUP_OVERHEAD_KEY.to_string(), 3.42);
        let (startup, collection) = resolve_overhead_model(&static_heavy, true);
        assert!((startup - DEFAULT_WINDOWS_STARTUP_SECS).abs() < 1e-6);
        assert!((collection - (3.42 - DEFAULT_WINDOWS_STARTUP_SECS)).abs() < 1e-6);

        // Static-only cache faster than platform default keeps the lower observed value.
        let mut static_fast = TimingCache::new();
        static_fast.insert(crate::cache::STARTUP_OVERHEAD_KEY.to_string(), 0.25);
        let (startup, collection) = resolve_overhead_model(&static_fast, true);
        assert!((startup - 0.25).abs() < 1e-6);
        assert!((collection - 0.0).abs() < 1e-6);
    }

    #[test]
    fn choose_worker_count_should_scale_heavy_import_suite_without_inflating_imports() {
        // Mirror bench/.excel-suite: ~53s total parallel work, ~3.42s static overhead
        // (bundled heavy pandas/polars/openpyxl imports).
        let tests: Vec<TestFile> = (0..16)
            .map(|i| {
                make_test(
                    &format!("tests/pandas/test_p_{i:02}.py"),
                    &["pandas"],
                    "",
                    false,
                )
            })
            .chain((0..18).map(|i| {
                make_test(
                    &format!("tests/polars/test_l_{i:02}.py"),
                    &["polars"],
                    "",
                    false,
                )
            }))
            .collect();
        let mut cache = TimingCache::new();
        for i in 0..16 {
            cache.insert(format!("tests/pandas/test_p_{i:02}.py"), 2.2);
        }
        for i in 0..18 {
            cache.insert(format!("tests/polars/test_l_{i:02}.py"), 0.95);
        }
        cache.insert(crate::cache::STARTUP_OVERHEAD_KEY.to_string(), 3.4189);

        // Static-only cache: should not prematurely cap at 5 workers on 16-core Windows.
        let sel_static_only = choose_worker_count(&tests, &cache, None, 16, true);
        assert_eq!(sel_static_only.source, JobsSource::AutoTuned);
        assert!(
            sel_static_only.jobs >= 8,
            "expected >= 8 workers for ~52s heavy-import suite, got {} ({})",
            sel_static_only.jobs,
            sel_static_only.describe()
        );
        assert!(sel_static_only.describe().contains("import/collection"));

        // With dynamic worker startup recorded separately (0.50s), scaling stays realistic.
        cache.insert(crate::cache::WORKER_STARTUP_KEY.to_string(), 0.50);
        let sel_both = choose_worker_count(&tests, &cache, None, 16, true);
        assert_eq!(sel_both.source, JobsSource::AutoTuned);
        assert!(
            sel_both.jobs >= 8,
            "expected >= 8 workers with separate worker startup, got {} ({})",
            sel_both.jobs,
            sel_both.describe()
        );
    }

    #[test]
    fn predicted_wall_time_should_not_multiply_collection_overhead_by_workers() {
        let p1 = predicted_wall_time(1, 20.0, 2.0, 0.5, 3.0, 0.35);
        let p4 = predicted_wall_time(4, 20.0, 2.0, 0.5, 3.0, 0.35);
        // Delta in overhead between P=4 and P=1 must be 0.5 * (0.35 * 3) = 0.525s, not 3.5 * 1.05s.
        let work_delta = (20.0 / 4.0) - 20.0;
        let overhead_delta = (p4 - p1) - work_delta;
        assert!(
            (overhead_delta - 0.525).abs() < 1e-6,
            "expected overhead delta 0.525s, got {overhead_delta}"
        );
    }

    #[test]
    fn compute_import_weights_should_count_distinct_files_not_split_nodes() {
        let mut units = Vec::new();
        for i in 0..50 {
            units.push(WorkUnit {
                target: format!("tests/test_pandas_big.py::test_{i:02}"),
                estimated_secs: 0.2,
                affinity_imports: Arc::from(["pandas".to_string()]),
                conftest_dir: String::new(),
            });
        }
        units.push(WorkUnit {
            target: "tests/test_pandas_small.py".to_string(),
            estimated_secs: 0.5,
            affinity_imports: Arc::from(["pandas".to_string()]),
            conftest_dir: String::new(),
        });
        for i in 0..3 {
            units.push(WorkUnit {
                target: format!("tests/test_helper_{i}.py"),
                estimated_secs: 0.5,
                affinity_imports: Arc::from(["helper".to_string()]),
                conftest_dir: String::new(),
            });
        }
        for i in 0..16 {
            units.push(WorkUnit {
                target: format!("tests/test_unit_{i}.py"),
                estimated_secs: 0.1,
                affinity_imports: Arc::from([]),
                conftest_dir: String::new(),
            });
        }

        // 21 distinct files: pandas appears in 2, helper appears in 3.
        let (ctx, _) = build_packing_context_for_units(&units, &BTreeMap::new());
        let pandas_id = ctx
            .import_names
            .iter()
            .position(|&n| n == "pandas")
            .expect("pandas id");
        let helper_id = ctx
            .import_names
            .iter()
            .position(|&n| n == "helper")
            .expect("helper id");
        let pandas_w = ctx.import_weights[pandas_id];
        let helper_w = ctx.import_weights[helper_id];
        assert!((pandas_w - import_idf_weight(2, 21)).abs() < 1e-9);
        assert!(
            pandas_w > helper_w,
            "expected pandas weight ({pandas_w}) > helper weight ({helper_w})"
        );
    }

    #[test]
    fn choose_worker_count_should_align_split_cutoff_with_build_plan() {
        // 4 split-safe files of 2.0s each (8.0s total): at p = 5, cutoff = (8/5) * 1.25 = 2.0,
        // so strict `est > cutoff` splits 0 files and only 4 buckets can be populated.
        let tests: Vec<TestFile> = (0..4)
            .map(|i| {
                make_splittable_test(
                    &format!("tests/test_f{i}.py"),
                    &[],
                    &["test_1", "test_2", "test_3", "test_4"],
                    true,
                )
            })
            .collect();
        let mut cache = TimingCache::new();
        for i in 0..4 {
            let key = format!("tests/test_f{i}.py");
            cache.insert(key.clone(), 2.0);
            for n in 1..=4 {
                cache.insert(format!("{key}::test_{n}"), 0.5);
            }
        }
        let opts = SplitOptions {
            enabled: true,
            threshold: DEFAULT_SPLIT_THRESHOLD,
        };

        for is_windows in [false, true] {
            let sel_5 = choose_worker_count_with_split(&tests, &cache, None, 5, is_windows, opts);
            assert_eq!(sel_5.jobs, 4, "is_windows={is_windows}: {sel_5:?}");
            let plan_5 = build_plan_with_options(&tests, &cache, sel_5.jobs, opts);
            assert_eq!(plan_5.split_files, 0);
            assert_eq!(plan_5.parallel_buckets.len(), sel_5.jobs);

            let sel_8 = choose_worker_count_with_split(&tests, &cache, None, 8, is_windows, opts);
            let expected_8 = if is_windows { 6 } else { 8 };
            assert_eq!(sel_8.jobs, expected_8, "is_windows={is_windows}: {sel_8:?}");
            let plan_8 = build_plan_with_options(&tests, &cache, sel_8.jobs, opts);
            assert_eq!(plan_8.split_files, 4);
            assert_eq!(plan_8.parallel_buckets.len(), sel_8.jobs);
        }
    }

    #[test]
    fn build_plan_should_not_split_heavily_skewed_outlier_file() {
        let tests = vec![
            make_splittable_test(
                "tests/test_skewed.py",
                &["pandas"],
                &["test_big", "test_tiny_1", "test_tiny_2", "test_tiny_3"],
                true,
            ),
            make_splittable_test("tests/test_fast.py", &[], &["test_a", "test_b"], true),
        ];
        let mut cache = TimingCache::new();
        cache.insert("tests/test_skewed.py".to_string(), 10.06);
        cache.insert("tests/test_skewed.py::test_big".to_string(), 10.0);
        cache.insert("tests/test_skewed.py::test_tiny_1".to_string(), 0.02);
        cache.insert("tests/test_skewed.py::test_tiny_2".to_string(), 0.02);
        cache.insert("tests/test_skewed.py::test_tiny_3".to_string(), 0.02);
        cache.insert("tests/test_fast.py".to_string(), 0.10);
        cache.insert("tests/test_fast.py::test_a".to_string(), 0.05);
        cache.insert("tests/test_fast.py::test_b".to_string(), 0.05);

        let plan = build_plan(&tests, &cache, 4);
        assert_eq!(plan.split_files, 0);
        assert!(plan
            .work_units
            .iter()
            .any(|u| u.target == "tests/test_skewed.py"));

        // Auto-tuning should likewise treat the skewed file as unsplit (max 2 work units).
        let sel = choose_worker_count(&tests, &cache, None, 8, false);
        assert_eq!(sel.jobs, 1);

        // Saving below MIN_SPLIT_SAVING_RATIO (1.0 / 11.0 < 0.20) stays unsplit.
        let moderate = vec![make_splittable_test(
            "tests/test_moderate.py",
            &[],
            &["test_big", "test_b", "test_c"],
            true,
        )];
        let mut moderate_cache = TimingCache::new();
        moderate_cache.insert("tests/test_moderate.py".to_string(), 11.0);
        moderate_cache.insert("tests/test_moderate.py::test_big".to_string(), 10.0);
        moderate_cache.insert("tests/test_moderate.py::test_b".to_string(), 0.5);
        moderate_cache.insert("tests/test_moderate.py::test_c".to_string(), 0.5);
        assert_eq!(build_plan(&moderate, &moderate_cache, 2).split_files, 0);

        // Stale higher file estimate (10.0s) over tiny sibling nodes (0.04s) stays unsplit.
        let mut stale_cache = TimingCache::new();
        stale_cache.insert("tests/test_moderate.py".to_string(), 10.0);
        stale_cache.insert("tests/test_moderate.py::test_big".to_string(), 8.0);
        stale_cache.insert("tests/test_moderate.py::test_b".to_string(), 0.02);
        stale_cache.insert("tests/test_moderate.py::test_c".to_string(), 0.02);
        assert_eq!(build_plan(&moderate, &stale_cache, 2).split_files, 0);
    }

    #[test]
    fn worth_splitting_slowest_node_should_allow_balanced_outlier_and_reject_tiny_savings() {
        let balanced = [
            ("tests/a.py::t1", 0.20),
            ("tests/a.py::t2", 0.20),
            ("tests/a.py::t3", 0.20),
        ];
        assert_eq!(worth_splitting_slowest_node(0.60, &balanced), Some(0.20));

        // Absolute saving 0.05s < MIN_SPLIT_SAVING_SECS (0.10s) even though ratio is 0.25.
        let small_abs = [("tests/b.py::t1", 0.15), ("tests/b.py::t2", 0.05)];
        assert_eq!(worth_splitting_slowest_node(0.20, &small_abs), None);
    }

    #[test]
    fn build_plan_should_isolate_heavy_imports_when_import_costs_are_cached() {
        let mut tests = Vec::new();
        let mut cache = TimingCache::new();
        for i in 0..16 {
            let key = format!("tests/pandas/test_p_{i:02}.py");
            tests.push(make_test(&key, &["bizapp", "pandas"], "tests", false));
            cache.insert(key, 1.0);
        }
        for i in 0..18 {
            let key = format!("tests/polars/test_l_{i:02}.py");
            tests.push(make_test(&key, &["bizapp", "polars"], "tests", false));
            cache.insert(key, 0.31);
        }
        for i in 0..12 {
            let key = format!("tests/ref/test_r_{i:02}.py");
            tests.push(make_test(&key, &["bizapp", "openpyxl"], "tests", false));
            cache.insert(key, 0.14);
        }
        for i in 0..24 {
            let key = format!("tests/unit/test_u_{i:02}.py");
            tests.push(make_test(&key, &["bizapp"], "tests", false));
            cache.insert(key, 0.015);
        }
        cache.insert(format!("{}bizapp", crate::cache::IMPORT_COST_PREFIX), 0.01);
        cache.insert(format!("{}pandas", crate::cache::IMPORT_COST_PREFIX), 0.92);
        cache.insert(format!("{}polars", crate::cache::IMPORT_COST_PREFIX), 1.04);
        cache.insert(
            format!("{}openpyxl", crate::cache::IMPORT_COST_PREFIX),
            0.50,
        );

        let plan = build_plan(&tests, &cache, 4);
        assert_eq!(plan.parallel_buckets.len(), 4);

        // `polars` fits on a single shard; it should not spill into a `pandas` shard.
        let polars_buckets = plan
            .parallel_buckets
            .iter()
            .filter(|b| b.files.iter().any(|f| f.contains("/polars/")))
            .count();
        assert_eq!(
            polars_buckets, 1,
            "expected all polars tests in 1 shard: {:?}",
            plan.parallel_buckets
        );
        for b in &plan.parallel_buckets {
            let has_pandas = b.files.iter().any(|f| f.contains("/pandas/"));
            let has_polars = b.files.iter().any(|f| f.contains("/polars/"));
            assert!(
                !(has_pandas && has_polars),
                "pandas and polars should not mix when import costs are known: {b:?}"
            );
            assert!(b.import_overhead_secs > 0.0);
        }
    }

    #[test]
    fn choose_worker_count_should_account_for_duplicated_import_costs() {
        let mut tests = Vec::new();
        let mut cache = TimingCache::new();
        for i in 0..16 {
            let key = format!("tests/pandas/test_p_{i:02}.py");
            tests.push(make_test(&key, &["pandas"], "", false));
            cache.insert(key, 1.0);
        }
        for i in 0..18 {
            let key = format!("tests/polars/test_l_{i:02}.py");
            tests.push(make_test(&key, &["polars"], "", false));
            cache.insert(key, 0.31);
        }
        cache.insert(crate::cache::WORKER_STARTUP_KEY.to_string(), 0.47);
        cache.insert(crate::cache::BASE_COLLECTION_KEY.to_string(), 0.04);
        cache.insert(format!("{}pandas", crate::cache::IMPORT_COST_PREFIX), 0.92);
        cache.insert(format!("{}polars", crate::cache::IMPORT_COST_PREFIX), 1.04);

        let sel_with_costs = choose_worker_count(&tests, &cache, None, 16, true);
        let mut legacy_cache = cache.clone();
        legacy_cache.retain(|k, _| !k.starts_with(crate::cache::IMPORT_COST_PREFIX));
        legacy_cache.insert(crate::cache::STARTUP_OVERHEAD_KEY.to_string(), 1.64);
        let sel_legacy = choose_worker_count(&tests, &legacy_cache, None, 16, true);

        assert!(
            sel_with_costs.jobs < sel_legacy.jobs,
            "import-cost-aware tuning ({}) should select fewer workers than legacy constant-overhead model ({})",
            sel_with_costs.jobs,
            sel_legacy.jobs
        );
    }

    #[test]
    fn build_plan_should_keep_gui_files_in_concurrent_gui_lane_without_splitting() {
        let mut gui = make_splittable_test(
            "tests/test_ui.py",
            &["PySide6"],
            &["test_a", "test_b"],
            false,
        );
        gui.is_gui_serial = true;
        let tests = vec![
            gui,
            make_test("tests/test_slow_a.py", &[], "", false),
            make_test("tests/test_slow_b.py", &[], "", false),
        ];
        let mut cache = TimingCache::new();
        cache.insert("tests/test_ui.py".to_string(), 12.0);
        cache.insert("tests/test_ui.py::test_a".to_string(), 6.0);
        cache.insert("tests/test_ui.py::test_b".to_string(), 6.0);
        cache.insert("tests/test_slow_a.py".to_string(), 3.0);
        cache.insert("tests/test_slow_b.py".to_string(), 3.0);
        cache.insert(crate::cache::WORKER_STARTUP_KEY.to_string(), 0.5);

        let plan = build_plan(&tests, &cache, 4);
        assert_eq!(plan.gui_files, vec!["tests/test_ui.py"]);
        assert!(plan.serial_files.is_empty());
        assert_eq!(plan.split_files, 0);
        assert_eq!(plan.parallel_buckets.len(), 2);
    }

    #[test]
    fn build_plan_should_fold_tiny_cached_non_gui_tests_into_gui_lane() {
        let mut gui = make_test("tests/test_ui.py", &["PySide6"], "", false);
        gui.is_gui_serial = true;
        let tests = vec![
            gui,
            make_test("tests/test_unit_a.py", &[], "", false),
            make_test("tests/test_unit_b.py", &[], "", false),
        ];
        let mut cache = TimingCache::new();
        cache.insert("tests/test_ui.py".to_string(), 12.0);
        cache.insert("tests/test_unit_a.py".to_string(), 0.15);
        cache.insert("tests/test_unit_b.py".to_string(), 0.20);
        cache.insert(crate::cache::WORKER_STARTUP_KEY.to_string(), 0.55);

        let plan = build_plan(&tests, &cache, 4);
        assert!(plan.parallel_buckets.is_empty());
        assert!(plan.work_units.is_empty());
        assert_eq!(plan.gui_files, vec!["tests/test_ui.py"]);
        assert_eq!(
            plan.gui_folded_files,
            vec!["tests/test_unit_a.py", "tests/test_unit_b.py"]
        );
        assert_eq!(
            plan.gui_lane_files(),
            vec![
                "tests/test_ui.py",
                "tests/test_unit_a.py",
                "tests/test_unit_b.py",
            ]
        );
    }

    #[test]
    fn build_plan_should_not_fold_uncached_non_gui_tests_into_gui_lane() {
        let mut gui = make_test("tests/test_ui.py", &["PySide6"], "", false);
        gui.is_gui_serial = true;
        let tests = vec![
            gui,
            make_test("tests/test_unit_a.py", &[], "", false),
            make_test("tests/test_new.py", &["pandas"], "", false),
        ];
        let mut cache = TimingCache::new();
        cache.insert("tests/test_ui.py".to_string(), 12.0);
        cache.insert("tests/test_unit_a.py".to_string(), 0.05);
        cache.insert(crate::cache::WORKER_STARTUP_KEY.to_string(), 0.55);

        let plan = build_plan(&tests, &cache, 4);
        assert_eq!(plan.gui_files, vec!["tests/test_ui.py"]);
        assert!(plan.gui_folded_files.is_empty());
        assert_eq!(plan.work_units.len(), 2);
        assert_eq!(
            plan.work_units
                .iter()
                .map(|u| u.target.as_str())
                .collect::<Vec<_>>(),
            vec!["tests/test_new.py", "tests/test_unit_a.py"]
        );
    }

    #[test]
    fn choose_worker_count_should_support_partial_import_cost_coverage() {
        let mut tests = Vec::new();
        let mut cache = TimingCache::new();
        for i in 0..16 {
            let key = format!("tests/pandas/test_p_{i:02}.py");
            tests.push(make_test(&key, &["bizapp", "pandas"], "", false));
            cache.insert(key, 1.0);
        }
        for i in 0..18 {
            let key = format!("tests/polars/test_l_{i:02}.py");
            tests.push(make_test(&key, &["bizapp", "polars"], "", false));
            cache.insert(key, 0.31);
        }
        for i in 0..12 {
            let key = format!("tests/ref/test_r_{i:02}.py");
            tests.push(make_test(&key, &["bizapp", "openpyxl"], "", false));
            cache.insert(key, 0.14);
        }
        // Add one file with an uncached library plus ubiquitous uncached `bizapp`.
        tests.push(make_test(
            "tests/misc/test_new.py",
            &["bizapp", "newlib"],
            "",
            false,
        ));
        cache.insert("tests/misc/test_new.py".to_string(), 0.20);
        cache.insert(crate::cache::WORKER_STARTUP_KEY.to_string(), 0.47);
        cache.insert(crate::cache::BASE_COLLECTION_KEY.to_string(), 0.04);
        cache.insert(format!("{}pandas", crate::cache::IMPORT_COST_PREFIX), 0.92);
        cache.insert(format!("{}polars", crate::cache::IMPORT_COST_PREFIX), 1.04);
        cache.insert(
            format!("{}openpyxl", crate::cache::IMPORT_COST_PREFIX),
            0.50,
        );

        let sel_partial = choose_worker_count(&tests, &cache, None, 16, true);
        let mut full_cache = cache.clone();
        full_cache.insert(format!("{}newlib", crate::cache::IMPORT_COST_PREFIX), 0.0);
        let sel_full = choose_worker_count(&tests, &full_cache, None, 16, true);

        // 3 of 4 non-ubiquitous imports are cached (75% >= 50%), and ubiquitous `bizapp`
        // is ignored in the denominator, so the import-cost model remains active.
        assert_eq!(sel_partial.jobs, sel_full.jobs);
        assert!(sel_partial.describe().contains("import/collection"));
    }

    #[test]
    fn build_plan_should_not_mix_distinct_heavy_families_without_import_costs() {
        let mut tests = Vec::new();
        let mut cache = TimingCache::new();
        for i in 0..16 {
            let key = format!("tests/pandas/test_pandas_report_{i:02}.py");
            tests.push(make_test(&key, &["bizapp", "pandas"], "tests", false));
            cache.insert(key, 1.75 + (i as f64) * 0.09);
        }
        for i in 0..18 {
            let key = format!("tests/polars/test_polars_pipeline_{i:02}.py");
            tests.push(make_test(&key, &["bizapp", "polars"], "tests", false));
            cache.insert(key, 0.55 + (i as f64) * 0.02);
        }
        for i in 0..12 {
            let key = format!("tests/ref/test_ref_verify_{i:02}.py");
            tests.push(make_test(&key, &["bizapp", "openpyxl"], "tests", false));
            cache.insert(key, 0.25);
        }
        for i in 0..24 {
            let key = format!("tests/unit/test_unit_{i:02}.py");
            tests.push(make_test(&key, &["bizapp"], "tests", false));
            cache.insert(key, 0.08);
        }

        // At 9 shards (matching bench/.excel-suite auto), pandas/polars/openpyxl each have
        // room for dedicated shards and must never spill stray files across families.
        let plan_9 = build_plan(&tests, &cache, 9);
        assert_eq!(plan_9.parallel_buckets.len(), 9);
        for bucket in &plan_9.parallel_buckets {
            let families = [
                bucket.files.iter().any(|f| f.contains("/pandas/")),
                bucket.files.iter().any(|f| f.contains("/polars/")),
                bucket.files.iter().any(|f| f.contains("/ref/")),
            ]
            .into_iter()
            .filter(|present| *present)
            .count();
            assert!(
                families <= 1,
                "expected no cross-family heavy-import mixing at 9 shards: {bucket:?}"
            );
        }

        // At 4 shards, pandas and polars must stay cleanly separated instead of spilling
        // stray single files onto each other's shards.
        let plan_4 = build_plan(&tests, &cache, 4);
        assert_eq!(plan_4.parallel_buckets.len(), 4);
        for bucket in &plan_4.parallel_buckets {
            let has_pandas = bucket.files.iter().any(|f| f.contains("/pandas/"));
            let has_polars = bucket.files.iter().any(|f| f.contains("/polars/"));
            assert!(
                !(has_pandas && has_polars),
                "expected pandas and polars separated at 4 shards: {bucket:?}"
            );
        }
    }

    #[test]
    fn score_work_units_interned_should_match_full_bucket_packing() {
        let mut tests = Vec::new();
        let mut cache = TimingCache::new();
        let libs = ["pandas", "polars", "numpy", "openpyxl", "scipy"];
        for i in 0..40 {
            let lib_a = libs[i % libs.len()];
            let lib_b = libs[(i + 1) % libs.len()];
            let key = format!("tests/test_{i:02}.py");
            let imps = if i % 3 == 0 {
                vec![lib_a, lib_b]
            } else {
                vec![lib_a]
            };
            let conftest = if i % 2 == 0 { "tests" } else { "" };
            tests.push(make_test(&key, &imps, conftest, false));
            cache.insert(key, 0.2 + (i % 7) as f64 * 0.15);
        }
        cache.insert(format!("{}pandas", crate::cache::IMPORT_COST_PREFIX), 0.90);
        cache.insert(format!("{}polars", crate::cache::IMPORT_COST_PREFIX), 1.05);
        cache.insert(format!("{}numpy", crate::cache::IMPORT_COST_PREFIX), 0.35);

        let import_costs = cached_import_costs(&cache);
        let parallel_tests: Vec<&TestFile> = tests.iter().collect();
        let profiles: Vec<FileProfile<'_>> = tests
            .iter()
            .map(|t| FileProfile {
                est: estimate_file_duration(t, &cache),
                split: None,
            })
            .collect();
        let (ctx, mut units) =
            build_packing_context_for_tests(&parallel_tests, &profiles, &import_costs);
        sort_interned_units_lpt(&mut units);

        let mut score_scratch = PackScratch::new(12, ctx.num_imports(), ctx.num_conftests(), false);
        let mut full_scratch = PackScratch::new(12, ctx.num_imports(), ctx.num_conftests(), true);

        for p in 2..=12 {
            let summary = score_work_units_interned(&ctx, &units, p, &mut score_scratch);
            let buckets = pack_work_units_interned(&ctx, &units, p, &mut full_scratch);
            let expected_max_proj = buckets
                .iter()
                .map(Bucket::projected_secs)
                .fold(0.0_f64, f64::max);
            let expected_max_imp = buckets
                .iter()
                .map(|b| b.import_overhead_secs)
                .fold(0.0_f64, f64::max);
            let expected_total_imp: f64 = buckets.iter().map(|b| b.import_overhead_secs).sum();
            assert!((summary.max_projected - expected_max_proj).abs() < 1e-12);
            assert!((summary.max_import_overhead - expected_max_imp).abs() < 1e-12);
            assert!((summary.total_bucket_imports - expected_total_imp).abs() < 1e-12);
        }
    }

    #[test]
    fn build_plan_should_share_affinity_imports_arc_across_split_nodes() {
        let tests = vec![make_splittable_test(
            "tests/test_big.py",
            &["pandas", "numpy"],
            &["test_1", "test_2", "test_3"],
            true,
        )];
        let mut cache = TimingCache::new();
        cache.insert("tests/test_big.py".to_string(), 6.0);
        cache.insert("tests/test_big.py::test_1".to_string(), 2.0);
        cache.insert("tests/test_big.py::test_2".to_string(), 2.0);
        cache.insert("tests/test_big.py::test_3".to_string(), 2.0);

        let plan = build_plan(&tests, &cache, 3);
        assert_eq!(plan.work_units.len(), 3);
        assert!(Arc::ptr_eq(
            &plan.work_units[0].affinity_imports,
            &plan.work_units[1].affinity_imports
        ));
        assert!(Arc::ptr_eq(
            &plan.work_units[1].affinity_imports,
            &plan.work_units[2].affinity_imports
        ));
    }

    #[test]
    fn planner_auto_tuning_should_match_full_scan_on_small_and_large_core_counts() {
        use crate::cache::{BASE_COLLECTION_KEY, IMPORT_COST_PREFIX, WORKER_STARTUP_KEY};

        fn synthetic_suite(files: usize, heavy_family: &str) -> (Vec<TestFile>, TimingCache) {
            let mut tests = Vec::new();
            let mut cache = TimingCache::new();
            for i in 0..files {
                let key = format!("tests/test_{i:04}.py");
                let imports = if i % 3 == 0 {
                    vec![heavy_family.to_string(), "common".to_string()]
                } else if i % 3 == 1 {
                    vec!["light".to_string(), "common".to_string()]
                } else {
                    vec!["common".to_string()]
                };
                tests.push(make_test(
                    &key,
                    &imports.iter().map(String::as_str).collect::<Vec<_>>(),
                    "tests",
                    false,
                ));
                cache.insert(
                    key,
                    if i % 5 == 0 {
                        0.9 + (i % 7) as f64 * 0.07
                    } else {
                        0.08 + (i % 11) as f64 * 0.01
                    },
                );
            }
            cache.insert(WORKER_STARTUP_KEY.to_string(), 0.42);
            cache.insert(BASE_COLLECTION_KEY.to_string(), 0.05);
            cache.insert(format!("{IMPORT_COST_PREFIX}common"), 0.01);
            cache.insert(format!("{IMPORT_COST_PREFIX}light"), 0.12);
            cache.insert(format!("{IMPORT_COST_PREFIX}{heavy_family}"), 0.95);
            (tests, cache)
        }

        let opts = SplitOptions::default();
        let (tests, cache) = synthetic_suite(180, "pandas");
        for cores in [8usize, 16, 32, 64] {
            for is_windows in [false, true] {
                let optimized =
                    choose_worker_count_internal(&tests, &cache, None, cores, is_windows, opts);
                let full = choose_worker_count_internal_with_mode(
                    &tests, &cache, None, cores, is_windows, opts, true,
                );
                assert_eq!(
                    optimized.0.jobs, full.0.jobs,
                    "small-core parity mismatch cores={cores} windows={is_windows}"
                );
                assert_eq!(optimized.0.predicted_secs, full.0.predicted_secs);
                assert_eq!(
                    optimized.0.collection_overhead_secs,
                    full.0.collection_overhead_secs
                );
            }
        }

        let (large_tests, large_cache) = synthetic_suite(900, "pandas");
        for cores in [128usize, 256] {
            let optimized =
                choose_worker_count_internal(&large_tests, &large_cache, None, cores, false, opts);
            let full = choose_worker_count_internal_with_mode(
                &large_tests,
                &large_cache,
                None,
                cores,
                false,
                opts,
                true,
            );
            assert_eq!(
                optimized.0.jobs, full.0.jobs,
                "large-core parity mismatch cores={cores}"
            );
            assert_eq!(optimized.0.predicted_secs, full.0.predicted_secs);
        }
    }

    #[test]
    fn planner_auto_tuning_import_sum_should_be_deterministic_across_repeated_runs() {
        use crate::cache::{BASE_COLLECTION_KEY, IMPORT_COST_PREFIX, WORKER_STARTUP_KEY};
        let mut tests = Vec::new();
        let mut cache = TimingCache::new();
        for i in 0..120 {
            let key = format!("tests/test_{i:03}.py");
            let imports: Vec<String> = vec![
                format!("lib{}", i % 17),
                format!("shared{}", i % 5),
                "common".to_string(),
            ];
            let refs: Vec<&str> = imports.iter().map(String::as_str).collect();
            tests.push(make_test(&key, &refs, "tests", false));
            cache.insert(key, 0.1 + (i % 9) as f64 * 0.03);
        }
        cache.insert(WORKER_STARTUP_KEY.to_string(), 0.45);
        cache.insert(BASE_COLLECTION_KEY.to_string(), 0.04);
        cache.insert(format!("{IMPORT_COST_PREFIX}common"), 0.01);
        for i in 0..17 {
            cache.insert(
                format!("{IMPORT_COST_PREFIX}lib{i}"),
                0.02 + i as f64 * 0.013,
            );
        }
        for i in 0..5 {
            cache.insert(
                format!("{IMPORT_COST_PREFIX}shared{i}"),
                0.07 + i as f64 * 0.017,
            );
        }
        let first =
            choose_worker_count_internal(&tests, &cache, None, 64, false, SplitOptions::default());
        for _ in 0..8 {
            let again = choose_worker_count_internal(
                &tests,
                &cache,
                None,
                64,
                false,
                SplitOptions::default(),
            );
            assert_eq!(first.0.jobs, again.0.jobs);
            assert_eq!(first.0.predicted_secs, again.0.predicted_secs);
            assert_eq!(
                first.0.collection_overhead_secs,
                again.0.collection_overhead_secs
            );
        }
    }

    #[test]
    fn planner_auto_tuning_should_not_panic_when_max_workers_is_one() {
        use crate::cache::{BASE_COLLECTION_KEY, IMPORT_COST_PREFIX, WORKER_STARTUP_KEY};
        let tests = vec![make_test("tests/test_only.py", &["pandas"], "tests", false)];
        let mut cache = TimingCache::new();
        cache.insert("tests/test_only.py".to_string(), 1.5);
        cache.insert(WORKER_STARTUP_KEY.to_string(), 0.4);
        cache.insert(BASE_COLLECTION_KEY.to_string(), 0.05);
        cache.insert(format!("{IMPORT_COST_PREFIX}pandas"), 0.9);

        let single_core =
            choose_worker_count_internal(&tests, &cache, None, 1, false, SplitOptions::default())
                .0;
        assert_eq!(single_core.jobs, 1);

        let single_unit_multi_core =
            choose_worker_count_internal(&tests, &cache, None, 8, false, SplitOptions::default())
                .0;
        assert_eq!(single_unit_multi_core.jobs, 1);
    }
}
