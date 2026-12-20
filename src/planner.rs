use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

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
    let mut import_doc_freq: HashMap<&str, usize> = HashMap::new();
    for t in &parallel_tests {
        for imp in &t.affinity_imports {
            *import_doc_freq.entry(imp.as_str()).or_insert(0) += 1;
        }
    }
    let distinct_imports: HashSet<&str> = import_doc_freq.keys().copied().collect();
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
        !distinct_imports.is_empty()
            && distinct_imports
                .iter()
                .any(|imp| import_costs.contains_key(*imp))
    };

    let max_workers = core_cap.min(max_work_units.max(1));
    let mut best_p = 1usize;
    let (mut best_time, mut best_collection_secs) = if use_import_cost_model {
        let base_collection = cached_base_collection(cache).unwrap_or(0.0);
        let unique_import_secs: f64 = distinct_imports
            .iter()
            .filter_map(|imp| import_costs.get(*imp))
            .sum();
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
        let unique_import_secs: f64 = distinct_imports
            .iter()
            .filter_map(|imp| import_costs.get(*imp))
            .sum();
        let spawn_base = cached_worker_startup(cache).unwrap_or(if is_windows {
            DEFAULT_WINDOWS_STARTUP_SECS
        } else {
            DEFAULT_UNIX_STARTUP_SECS
        });
        let per_file_imports: Vec<Vec<&'a str>> = parallel_tests
            .iter()
            .map(|t| t.affinity_imports.iter().map(String::as_str).collect())
            .collect();

        for p in 2..=max_workers {
            let cutoff = split_cutoff_secs(total_est, p, split_opts.threshold);
            let mut units_p: Vec<PlanUnit<'_>> = Vec::with_capacity(parallel_tests.len());
            for ((&test, profile), imports) in
                parallel_tests.iter().zip(&profiles).zip(&per_file_imports)
            {
                if let Some(ref split) = profile.split {
                    if profile.est > cutoff {
                        for &(node_id, node_secs) in &split.nodes {
                            units_p.push(PlanUnit {
                                target: node_id,
                                estimated_secs: node_secs.max(0.01),
                                affinity_imports: imports.as_slice(),
                                conftest_dir: test.conftest_dir.as_str(),
                            });
                        }
                        continue;
                    }
                }
                units_p.push(PlanUnit {
                    target: test.key.as_str(),
                    estimated_secs: profile.est,
                    affinity_imports: imports.as_slice(),
                    conftest_dir: test.conftest_dir.as_str(),
                });
            }
            if units_p.len() < p {
                continue;
            }
            sort_units_lpt(&mut units_p);
            let import_weights = compute_import_weights(&units_p);
            let buckets_p = pack_work_units(&units_p, p, &import_weights, &import_costs);
            let max_projected = buckets_p
                .iter()
                .map(Bucket::projected_secs)
                .fold(0.0_f64, f64::max);
            let max_import_overhead = buckets_p
                .iter()
                .map(|b| b.import_overhead_secs)
                .fold(0.0_f64, f64::max);
            let total_bucket_imports: f64 = buckets_p.iter().map(|b| b.import_overhead_secs).sum();
            let dup_import_secs = (total_bucket_imports - unique_import_secs).max(0.0);
            let spawn_cost = spawn_base * (1.0 + contention * (p - 1) as f64);
            let import_contention = dup_import_secs * contention;
            let pred = max_projected + base_collection + spawn_cost + import_contention;
            let gain = best_time - pred;
            if gain >= MIN_MARGINAL_GAIN_SECS
                && best_time > 0.0
                && (gain / best_time) >= MIN_MARGINAL_GAIN_RATIO
            {
                best_p = p;
                best_time = pred;
                best_collection_secs = max_import_overhead + base_collection + import_contention;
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
    pub affinity_imports: Vec<String>,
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
    // process to avoid extra interpreter startup and double-import overhead.
    if !gui_files.is_empty() && !parallel_tests.is_empty() {
        let cached_parallel = parallel_tests
            .iter()
            .filter(|(t, _)| cache.contains_key(&t.key))
            .count();
        let total_non_gui_est: f64 = parallel_tests.iter().map(|(_, est)| *est).sum();
        let (worker_startup, collection_overhead) = resolve_overhead_model(cache, cfg!(windows));
        let shard_overhead = worker_startup + collection_overhead;
        if cached_parallel * 2 >= parallel_tests.len() && total_non_gui_est <= shard_overhead {
            gui_files.extend(parallel_tests.drain(..).map(|(t, _)| t.key.clone()));
            gui_files.sort();
        }
    }

    if parallel_tests.is_empty() {
        return ExecutionPlan {
            parallel_buckets: Vec::new(),
            work_units: Vec::new(),
            gui_files,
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
                        affinity_imports: test.affinity_imports.iter().cloned().collect(),
                        conftest_dir: test.conftest_dir.clone(),
                    });
                }
                continue;
            }
        }
        work_units.push(WorkUnit {
            target: test.key.clone(),
            estimated_secs: est,
            affinity_imports: test.affinity_imports.iter().cloned().collect(),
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
    let unit_imports: Vec<Vec<&str>> = work_units
        .iter()
        .map(|u| u.affinity_imports.iter().map(String::as_str).collect())
        .collect();
    let unit_refs: Vec<PlanUnit<'_>> = work_units
        .iter()
        .zip(&unit_imports)
        .map(|(u, imports)| PlanUnit {
            target: u.target.as_str(),
            estimated_secs: u.estimated_secs,
            affinity_imports: imports.as_slice(),
            conftest_dir: u.conftest_dir.as_str(),
        })
        .collect();
    let import_weights = compute_import_weights(&unit_refs);
    let import_costs = cached_import_costs(cache);
    let parallel_buckets =
        pack_work_units(&unit_refs, worker_count, &import_weights, &import_costs);

    ExecutionPlan {
        parallel_buckets,
        work_units,
        gui_files,
        serial_files,
        serial_affinity_imports,
        split_files,
        split_test_count,
        has_cold_estimates,
    }
}

#[derive(Clone, Copy)]
struct PlanUnit<'a> {
    target: &'a str,
    estimated_secs: f64,
    affinity_imports: &'a [&'a str],
    conftest_dir: &'a str,
}

fn sort_units_lpt(units: &mut [PlanUnit<'_>]) {
    // LPT order: longest estimated duration first; on ties, place units with more imports
    // first so they seed buckets before pure-unit files.
    units.sort_by(|a, b| {
        b.estimated_secs
            .total_cmp(&a.estimated_secs)
            .then_with(|| b.affinity_imports.len().cmp(&a.affinity_imports.len()))
            .then_with(|| a.target.cmp(b.target))
    });
}

fn estimate_target_bucket_secs(
    work_units: &[PlanUnit<'_>],
    worker_count: usize,
    import_costs: &BTreeMap<String, f64>,
) -> f64 {
    let test_total_est: f64 = work_units.iter().map(|u| u.estimated_secs).sum();
    if import_costs.is_empty() {
        return (test_total_est / worker_count as f64).max(0.1);
    }

    let mut unique_imports: HashSet<&str> = HashSet::new();
    let mut lib_test_secs: HashMap<&str, f64> = HashMap::new();
    for unit in work_units {
        for &imp_str in unit.affinity_imports {
            if import_costs.contains_key(imp_str) {
                unique_imports.insert(imp_str);
                *lib_test_secs.entry(imp_str).or_insert(0.0) += unit.estimated_secs;
            }
        }
    }
    let unique_import_secs: f64 = unique_imports
        .iter()
        .filter_map(|imp| import_costs.get(*imp))
        .sum();
    if unique_import_secs <= 0.0 {
        return (test_total_est / worker_count as f64).max(0.1);
    }

    let initial_avg = ((test_total_est + unique_import_secs) / worker_count as f64).max(0.1);
    let mut est_total_import_secs = 0.0_f64;
    for (imp, &cost) in import_costs {
        if cost <= 0.0 {
            continue;
        }
        if let Some(&lib_secs) = lib_test_secs.get(imp.as_str()) {
            let per_shard_cap = (initial_avg - cost).max(0.1);
            let min_shards = (lib_secs / per_shard_cap)
                .ceil()
                .clamp(1.0, worker_count as f64);
            est_total_import_secs += min_shards * cost;
        }
    }
    ((test_total_est + est_total_import_secs) / worker_count as f64).max(0.1)
}

fn dominant_unknown_import<'a>(
    unit: &PlanUnit<'a>,
    import_weights: &HashMap<&'a str, f64>,
    import_costs: &BTreeMap<String, f64>,
) -> Option<&'a str> {
    let mut best: Option<(&'a str, f64)> = None;
    for &imp in unit.affinity_imports {
        if import_costs.contains_key(imp) {
            continue;
        }
        let weight = import_weights.get(imp).copied().unwrap_or(0.0);
        if weight <= 0.0 {
            continue;
        }
        let replace = match best {
            None => true,
            Some((best_imp, best_w)) => {
                weight > best_w + 1e-12 || ((weight - best_w).abs() <= 1e-12 && imp < best_imp)
            }
        };
        if replace {
            best = Some((imp, weight));
        }
    }
    best.map(|(imp, _)| imp)
}

fn pack_work_units<'a>(
    work_units: &[PlanUnit<'a>],
    worker_count: usize,
    import_weights: &HashMap<&'a str, f64>,
    import_costs: &BTreeMap<String, f64>,
) -> Vec<Bucket> {
    let target_bucket_secs = estimate_target_bucket_secs(work_units, worker_count, import_costs);
    let balance_budget = target_bucket_secs * 1.15;

    struct BucketState<'a> {
        files: Vec<String>,
        estimated_secs: f64,
        import_secs: f64,
        imports: HashSet<&'a str>,
        import_counts: BTreeMap<&'a str, usize>,
        conftest_dirs: HashSet<&'a str>,
    }

    let mut states: Vec<BucketState<'_>> = (0..worker_count)
        .map(|_| BucketState {
            files: Vec::new(),
            estimated_secs: 0.0,
            import_secs: 0.0,
            imports: HashSet::new(),
            import_counts: BTreeMap::new(),
            conftest_dirs: HashSet::new(),
        })
        .collect();
    let mut claimed_imports: HashSet<&str> = HashSet::new();
    let mut remaining_by_family: HashMap<&'a str, (usize, f64)> = HashMap::new();
    let unit_families: Vec<Option<&'a str>> = work_units
        .iter()
        .map(|unit| {
            let fam = dominant_unknown_import(unit, import_weights, import_costs);
            if let Some(name) = fam {
                let entry = remaining_by_family.entry(name).or_insert((0, 0.0));
                entry.0 += 1;
                entry.1 += unit.estimated_secs;
            }
            fam
        })
        .collect();

    for (unit, &unit_family) in work_units.iter().zip(&unit_families) {
        if let Some(name) = unit_family {
            if let Some(entry) = remaining_by_family.get_mut(name) {
                entry.0 -= 1;
                entry.1 = (entry.1 - unit.estimated_secs).max(0.0);
                if entry.0 == 0 {
                    remaining_by_family.remove(name);
                }
            }
        }

        let empty_bucket_count = states.iter().filter(|s| s.files.is_empty()).count();
        let min_reserved_secs = target_bucket_secs * 0.25;
        let unclaimed_buckets_needed: usize = remaining_by_family
            .iter()
            .filter(|(fam, &(_, secs))| {
                !claimed_imports.contains(**fam) && secs >= min_reserved_secs
            })
            .map(|(_, &(_, secs))| (secs / balance_budget.max(0.1)).ceil().max(1.0) as usize)
            .sum();
        let is_unclaimed_family = unit_family.is_some_and(|fam| !claimed_imports.contains(fam));
        let reserve_empty = empty_bucket_count > 0
            && empty_bucket_count <= unclaimed_buckets_needed
            && !is_unclaimed_family
            && states.iter().any(|s| {
                if s.files.is_empty() {
                    return false;
                }
                let matches_family = match unit_family {
                    Some(fam) => s.imports.contains(fam),
                    None => true,
                };
                if !matches_family {
                    return false;
                }
                let added_known: f64 = unit
                    .affinity_imports
                    .iter()
                    .filter(|imp| !s.imports.contains(**imp))
                    .filter_map(|imp| import_costs.get(*imp))
                    .sum();
                s.estimated_secs + s.import_secs + unit.estimated_secs + added_known
                    <= balance_budget + 1e-9
            });

        let mut best_idx = 0usize;
        let mut best_score = f64::INFINITY;
        let mut best_load = f64::INFINITY;
        let mut best_len = usize::MAX;

        for (idx, state) in states.iter().enumerate() {
            if reserve_empty && state.files.is_empty() {
                continue;
            }
            let current_load = state.estimated_secs + state.import_secs;
            let score = bucket_score(
                current_load,
                &state.imports,
                &state.conftest_dirs,
                &claimed_imports,
                import_weights,
                import_costs,
                unit,
                target_bucket_secs,
                balance_budget,
            );
            let ord = score
                .total_cmp(&best_score)
                .then_with(|| current_load.total_cmp(&best_load))
                .then_with(|| state.files.len().cmp(&best_len));
            if ord == Ordering::Less {
                best_idx = idx;
                best_score = score;
                best_load = current_load;
                best_len = state.files.len();
            }
        }

        let state = &mut states[best_idx];
        state.files.push(unit.target.to_string());
        state.estimated_secs += unit.estimated_secs;
        for &imp_str in unit.affinity_imports {
            if state.imports.insert(imp_str) {
                if let Some(&cost) = import_costs.get(imp_str) {
                    state.import_secs += cost;
                }
            }
            claimed_imports.insert(imp_str);
            *state.import_counts.entry(imp_str).or_insert(0) += 1;
        }
        if !unit.conftest_dir.is_empty() {
            state.conftest_dirs.insert(unit.conftest_dir);
        }
    }

    states
        .into_iter()
        .filter(|s| !s.files.is_empty())
        .enumerate()
        .map(|(id, s)| Bucket {
            id,
            files: s.files,
            estimated_secs: s.estimated_secs,
            import_overhead_secs: s.import_secs,
            affinity_groups: summarize_affinity(&s.import_counts, &s.conftest_dirs),
        })
        .collect()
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

/// Compute per-import IDF weights across distinct source files so splitting one
/// heavy-import file into many node IDs does not collapse that library's IDF weight.
fn compute_import_weights<'a>(work_units: &[PlanUnit<'a>]) -> HashMap<&'a str, f64> {
    let mut file_imports: HashMap<&'a str, HashSet<&'a str>> = HashMap::new();
    for unit in work_units {
        let seen = file_imports
            .entry(target_file_key(unit.target))
            .or_default();
        for &imp in unit.affinity_imports {
            seen.insert(imp);
        }
    }
    let total_docs = file_imports.len();
    let mut import_doc_freq: HashMap<&'a str, usize> = HashMap::new();
    for seen in file_imports.values() {
        for &imp in seen {
            *import_doc_freq.entry(imp).or_insert(0) += 1;
        }
    }
    import_doc_freq
        .into_iter()
        .map(|(imp, df)| (imp, import_idf_weight(df, total_docs)))
        .collect()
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
fn bucket_score(
    current_load: f64,
    bucket_imports: &HashSet<&str>,
    bucket_conftests: &HashSet<&str>,
    claimed_imports: &HashSet<&str>,
    import_weights: &HashMap<&str, f64>,
    import_costs: &BTreeMap<String, f64>,
    unit: &PlanUnit<'_>,
    target_bucket_secs: f64,
    balance_budget: f64,
) -> f64 {
    let mut empty_import_secs = 0.0_f64;
    let mut added_import_secs = 0.0_f64;
    let mut import_overlap = 0.0_f64;
    let mut overlap = 0.0_f64;
    let mut total_weight = 0.0_f64;
    let mut new_claimed_unknown_weight = 0.0_f64;
    let mut has_unknown_positive_import = false;
    if !unit.affinity_imports.is_empty() {
        let mut shared_weight = 0.0_f64;
        for &imp_str in unit.affinity_imports {
            let known_cost = import_costs.get(imp_str).copied();
            if let Some(cost) = known_cost {
                empty_import_secs += cost;
            }
            let weight = import_weights.get(imp_str).copied().unwrap_or(0.0);
            if weight > 0.0 {
                total_weight += weight;
                if known_cost.is_none() {
                    has_unknown_positive_import = true;
                }
            }
            if bucket_imports.contains(imp_str) {
                if weight > 0.0 {
                    shared_weight += weight;
                }
            } else if let Some(cost) = known_cost {
                added_import_secs += cost;
            } else if weight > 0.0 && claimed_imports.contains(imp_str) {
                new_claimed_unknown_weight += weight;
            }
        }
        if total_weight > 0.0 {
            import_overlap = shared_weight / total_weight;
            overlap += import_overlap;
        }
    }

    // Score an empty bucket at its cold import cost (0.0 when no import costs are cached)
    // so warm buckets can absorb matching imports within fair share without forcing extra
    // processes to pay duplicate cold imports.
    if current_load <= 0.0 {
        return empty_import_secs;
    }

    if !unit.conftest_dir.is_empty() && bucket_conftests.contains(unit.conftest_dir) {
        overlap += 0.25;
    }

    let projected_load = current_load + unit.estimated_secs + added_import_secs;
    let within_fair_share = projected_load <= target_bucket_secs + 1e-9;

    let credit = if overlap > 0.0 {
        let prefer_warm_within_fair_share = within_fair_share
            && ((empty_import_secs > 0.0 && added_import_secs < empty_import_secs)
                || (import_overlap > 0.0
                    && has_unknown_positive_import
                    && added_import_secs <= empty_import_secs));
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
                let cap = if empty_import_secs > 0.0 {
                    (current_load + added_import_secs - empty_import_secs - 1e-6).max(0.0)
                } else {
                    current_load
                };
                raw_credit.min(cap)
            }
        }
    } else {
        0.0
    };

    let duplicate_import_penalty = if new_claimed_unknown_weight > 0.0 && total_weight > 0.0 {
        let ratio = new_claimed_unknown_weight / total_weight;
        ratio * target_bucket_secs * DUPLICATE_IMPORT_PENALTY_WEIGHT
    } else {
        0.0
    };

    current_load + added_import_secs - credit + duplicate_import_penalty
}

fn summarize_affinity(
    import_counts: &BTreeMap<&str, usize>,
    conftest_dirs: &HashSet<&str>,
) -> Vec<String> {
    if !import_counts.is_empty() {
        let mut ranked: Vec<(&str, usize)> = import_counts
            .iter()
            .map(|(&name, &count)| (name, count))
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

    if !conftest_dirs.is_empty() {
        let mut dirs: Vec<&str> = conftest_dirs.iter().copied().collect();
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
        let mut b0_imports = HashSet::new();
        b0_imports.insert("bizapp");
        b0_imports.insert("pandas");
        let mut b1_imports = HashSet::new();
        b1_imports.insert("bizapp");
        b1_imports.insert("polars");
        let claimed: HashSet<&str> = ["bizapp", "pandas", "polars"].into_iter().collect();
        let import_weights: HashMap<&str, f64> =
            [("bizapp", 0.0), ("pandas", 1.4), ("polars", 1.3)]
                .into_iter()
                .collect();
        let empty_conftests = HashSet::new();

        let polars_unit = PlanUnit {
            target: "tests/polars_next.py",
            estimated_secs: 0.5,
            affinity_imports: &["bizapp", "polars"],
            conftest_dir: "",
        };

        let empty_costs = BTreeMap::new();
        let score_b0 = bucket_score(
            2.0,
            &b0_imports,
            &empty_conftests,
            &claimed,
            &import_weights,
            &empty_costs,
            &polars_unit,
            4.0,
            4.6,
        );
        let score_b1 = bucket_score(
            2.0,
            &b1_imports,
            &empty_conftests,
            &claimed,
            &import_weights,
            &empty_costs,
            &polars_unit,
            4.0,
            4.6,
        );
        let score_no_penalty = bucket_score(
            2.0,
            &b0_imports,
            &empty_conftests,
            &HashSet::new(),
            &import_weights,
            &empty_costs,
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
        let score_known = bucket_score(
            2.0,
            &b0_imports,
            &empty_conftests,
            &claimed,
            &import_weights,
            &known_costs,
            &polars_unit,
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
            affinity_imports: vec![
                "a".to_string(),
                "b".to_string(),
                "c".to_string(),
                "d".to_string(),
                "e".to_string(),
                "f".to_string(),
                "g".to_string(),
            ],
            conftest_dir: "tests".to_string(),
        };
        assert_eq!(many_imports.affinity_summary(), "a, b, c, d, e, +2 more");

        let conftest_only = WorkUnit {
            target: "tests/sub/test_b.py".to_string(),
            estimated_secs: 0.5,
            affinity_imports: Vec::new(),
            conftest_dir: "tests/sub".to_string(),
        };
        assert_eq!(conftest_only.affinity_summary(), "conftest:tests/sub");

        let pure = WorkUnit {
            target: "tests/test_c.py".to_string(),
            estimated_secs: 0.1,
            affinity_imports: Vec::new(),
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
                affinity_imports: vec!["pandas".to_string()],
                conftest_dir: String::new(),
            });
        }
        units.push(WorkUnit {
            target: "tests/test_pandas_small.py".to_string(),
            estimated_secs: 0.5,
            affinity_imports: vec!["pandas".to_string()],
            conftest_dir: String::new(),
        });
        for i in 0..3 {
            units.push(WorkUnit {
                target: format!("tests/test_helper_{i}.py"),
                estimated_secs: 0.5,
                affinity_imports: vec!["helper".to_string()],
                conftest_dir: String::new(),
            });
        }
        for i in 0..16 {
            units.push(WorkUnit {
                target: format!("tests/test_unit_{i}.py"),
                estimated_secs: 0.1,
                affinity_imports: Vec::new(),
                conftest_dir: String::new(),
            });
        }

        // 21 distinct files: pandas appears in 2, helper appears in 3.
        let unit_imports: Vec<Vec<&str>> = units
            .iter()
            .map(|u| u.affinity_imports.iter().map(String::as_str).collect())
            .collect();
        let unit_refs: Vec<PlanUnit<'_>> = units
            .iter()
            .zip(&unit_imports)
            .map(|(u, imports)| PlanUnit {
                target: u.target.as_str(),
                estimated_secs: u.estimated_secs,
                affinity_imports: imports.as_slice(),
                conftest_dir: u.conftest_dir.as_str(),
            })
            .collect();
        let weights = compute_import_weights(&unit_refs);
        let pandas_w = weights["pandas"];
        let helper_w = weights["helper"];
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
        assert_eq!(
            plan.gui_files,
            vec![
                "tests/test_ui.py",
                "tests/test_unit_a.py",
                "tests/test_unit_b.py",
            ]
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
}
