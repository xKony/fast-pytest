use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::cache::{
    cached_base_collection, cached_import_costs, cached_median_file_collect_secs,
    cached_startup_overhead, cached_worker_startup, TimingCache,
};
use crate::discovery::TestFile;

use super::intern::{
    build_packing_context_for_tests, sort_interned_units_lpt, InternedUnit, PackingContext,
};
use super::packing::{score_work_units_interned, PackScratch};
use super::{
    estimate_file_duration_with_collect, split_cutoff_secs, verified_split_candidate, FileProfile,
    JobsSource, SplitCandidate, SplitOptions, WorkerSelection,
};

/// Fallback per-worker startup overhead (seconds) when the cache does not yet record
/// `__meta__/worker_startup_secs` (or when only static shard overhead is available).
pub(super) const DEFAULT_WINDOWS_STARTUP_SECS: f64 = 0.60;
const DEFAULT_UNIX_STARTUP_SECS: f64 = 0.35;

/// Additional fractional startup/contention cost per extra concurrent worker up to
/// physical core saturation. Python workers spawn concurrently across cores, so marginal
/// per-worker spawn contention is modest until logical SMT threads begin contending (#237).
const WINDOWS_CONTENTION_FACTOR: f64 = 0.14;
const UNIX_CONTENTION_FACTOR: f64 = 0.08;

/// Fractional disk/import-lock contention applied to duplicated third-party library
/// imports across concurrent workers (distinct from `max_projected`, which already
/// includes each worker's own cold import time).
const WINDOWS_IMPORT_CONTENTION_FACTOR: f64 = 0.08;
const UNIX_IMPORT_CONTENTION_FACTOR: f64 = 0.05;

/// Multiplier applied to marginal worker spawn contention beyond the estimated physical
/// core count (`core_cap / 2` on 8+ logical-core hosts), modeling SMT/hyperthread
/// oversubscription observed empirically at `p > physical_cores`.
const SMT_CONTENTION_MULTIPLIER: f64 = 1.5;

/// Estimate the physical-core inflection point from logical core count.
fn physical_core_threshold(core_cap: usize) -> usize {
    if core_cap >= 8 {
        core_cap.div_ceil(2)
    } else {
        core_cap.max(1)
    }
}

/// Effective marginal worker count above 1 for spawn contention, weighting workers
/// beyond `phys_threshold` by [`SMT_CONTENTION_MULTIPLIER`].
fn effective_contention_workers(workers: usize, phys_threshold: usize) -> f64 {
    let extra_phys = workers.min(phys_threshold).saturating_sub(1) as f64;
    let extra_smt = workers.saturating_sub(phys_threshold) as f64;
    extra_phys + extra_smt * SMT_CONTENTION_MULTIPLIER
}

/// Minimum percentage of non-ubiquitous imports with cached costs required to enable
/// the per-library import-cost auto-tuning model.
const MIN_IMPORT_COST_COVERAGE_PCT: usize = 50;

/// Minimum absolute and relative wall-clock improvement required before adding more workers.
const MIN_MARGINAL_GAIN_SECS: f64 = 0.15;
const MIN_MARGINAL_GAIN_RATIO: f64 = 0.05;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SearchMode {
    CoarseToFine,
    #[cfg(test)]
    FullScan,
}

fn default_worker_startup(is_windows: bool) -> f64 {
    if is_windows {
        DEFAULT_WINDOWS_STARTUP_SECS
    } else {
        DEFAULT_UNIX_STARTUP_SECS
    }
}

/// Cold-cache fallback worker count when not enough cached timings are available.
///
/// Unix caps at `8`. Windows keeps `4` workers through 9 logical cores and scales as
/// `available_cores / 2` (capped at `8`) on 10+ core hosts so high-core machines gain
/// parallelism while keeping at least 2 threads per worker under `ThreadsPerWorker::Auto`
/// (avoiding ML/OpenMP starvation observed at 1 thread/worker on 12-core Windows).
pub(super) fn cold_default_jobs(available_cores: usize, is_windows: bool) -> usize {
    let cores = available_cores.max(1);
    if is_windows {
        (cores / 2).clamp(4, 8).min(cores)
    } else {
        cores.min(8)
    }
}

/// Choose the target parallel worker count `P`.
///
/// - Explicit overrides (`-j` / `--jobs` or `[tool.fast-pytest].jobs`) always take precedence.
/// - Cold runs without enough cached timings fall back to `cold_default_jobs`.
/// - Warm runs pick `P` in `1..=min(available_cores, parallel_files)` that minimizes
///   predicted wall-clock time `max(t_max, T / P) + startup_overhead(P)`, avoiding extra
///   workers with negligible marginal speedup.
#[cfg(test)]
pub(super) fn choose_worker_count(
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

/// Choose the target parallel worker count `P`, accounting for splittable outlier files
/// when `split_opts.enabled` is true.
#[cfg(test)]
pub(super) fn choose_worker_count_with_split(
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
        None,
    )
    .0
}

pub(super) fn choose_worker_count_internal<'a>(
    tests: &'a [TestFile],
    cache: &'a TimingCache,
    explicit_jobs: Option<(usize, JobsSource)>,
    available_cores: usize,
    is_windows: bool,
    split_opts: SplitOptions,
    root: Option<&Path>,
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
        SearchMode::CoarseToFine,
        root,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn choose_worker_count_internal_with_mode<'a>(
    tests: &'a [TestFile],
    cache: &'a TimingCache,
    explicit_jobs: Option<(usize, JobsSource)>,
    available_cores: usize,
    is_windows: bool,
    split_opts: SplitOptions,
    search_mode: SearchMode,
    root: Option<&Path>,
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

    let core_cap = available_cores.max(1);
    let (total_est, unsplit_t_max, max_work_units, profiles, precomputed_splits) =
        collect_file_profiles(&parallel_tests, cache, core_cap, split_opts, root);

    let (worker_startup, collection_overhead) = resolve_overhead_model(cache, is_windows);
    let contention = if is_windows {
        WINDOWS_CONTENTION_FACTOR
    } else {
        UNIX_CONTENTION_FACTOR
    };
    let import_contention_factor = if is_windows {
        WINDOWS_IMPORT_CONTENTION_FACTOR
    } else {
        UNIX_IMPORT_CONTENTION_FACTOR
    };
    let phys_threshold = physical_core_threshold(core_cap);

    let import_costs = cached_import_costs(cache);
    let excluded_libs = root
        .map(|r| crate::discovery::detect_local_test_packages(r, tests))
        .unwrap_or_default();
    let (use_import_cost_model, unique_import_secs) =
        import_cost_model_inputs(&parallel_tests, &import_costs, &excluded_libs);
    let max_workers = core_cap.min(max_work_units.max(1));

    let (best_p, best_time, best_collection_secs, startup_overhead_secs) = if use_import_cost_model
    {
        let base_collection = cached_base_collection(cache).unwrap_or(0.0);
        let spawn_base =
            cached_worker_startup(cache).unwrap_or_else(|| default_worker_startup(is_windows));
        let initial_collection = unique_import_secs + base_collection;
        let p1_time = total_est + initial_collection + worker_startup;
        let (ctx, base_units) =
            build_packing_context_for_tests(&parallel_tests, &profiles, &import_costs);
        let (best_p, best_time, best_collection_secs) = tune_with_import_cost_model(
            ImportCostEvaluator {
                ctx: &ctx,
                base_units: &base_units,
                profiles: &profiles,
                splittable_indices: profiles
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, p)| p.split.as_ref().map(|_| idx))
                    .collect(),
                total_est,
                split_threshold: split_opts.threshold,
                unique_import_secs,
                base_collection,
                spawn_base,
                contention,
                import_contention_factor,
                phys_threshold,
            },
            max_workers,
            max_work_units,
            search_mode,
            p1_time,
            initial_collection,
        );
        (best_p, best_time, best_collection_secs, spawn_base)
    } else {
        let overhead = OverheadModel {
            worker_startup,
            collection_overhead,
            contention,
            phys_threshold,
        };
        let p1_time = predicted_wall_time(1, total_est, unsplit_t_max, overhead);
        let (best_p, best_time) = tune_with_constant_overhead(
            &profiles,
            total_est,
            max_workers,
            split_opts.threshold,
            overhead,
            p1_time,
        );
        (best_p, best_time, collection_overhead, worker_startup)
    };

    (
        WorkerSelection {
            jobs: best_p,
            source: JobsSource::AutoTuned,
            total_est_secs: Some(total_est),
            startup_overhead_secs: Some(startup_overhead_secs),
            collection_overhead_secs: Some(best_collection_secs),
            predicted_secs: Some(best_time),
        },
        Some(precomputed_splits),
    )
}

type CollectedProfiles<'a> = (
    f64,
    f64,
    usize,
    Vec<FileProfile<'a>>,
    HashMap<&'a str, Option<SplitCandidate<'a>>>,
);

fn collect_file_profiles<'a>(
    parallel_tests: &[&'a TestFile],
    cache: &'a TimingCache,
    core_cap: usize,
    split_opts: SplitOptions,
    root: Option<&Path>,
) -> CollectedProfiles<'a> {
    let mut total_est = 0.0_f64;
    let mut unsplit_t_max = 0.0_f64;
    let fallback_collect_secs = cached_median_file_collect_secs(cache);
    let file_ests: Vec<f64> = parallel_tests
        .iter()
        .map(|test| {
            let est = estimate_file_duration_with_collect(test, cache, fallback_collect_secs);
            total_est += est;
            unsplit_t_max = unsplit_t_max.max(est);
            est
        })
        .collect();

    let min_cutoff = split_cutoff_secs(total_est, core_cap, split_opts.threshold);
    let mut max_work_units = 0usize;
    let mut precomputed_splits: HashMap<&'a str, Option<SplitCandidate<'a>>> = HashMap::new();
    let profiles: Vec<FileProfile<'a>> = parallel_tests
        .iter()
        .zip(file_ests)
        .map(|(&test, est)| {
            let split = if split_opts.enabled && est > min_cutoff {
                let candidate = verified_split_candidate(test, est, cache, root);
                precomputed_splits.insert(test.key.as_str(), candidate.clone());
                candidate
            } else {
                None
            };
            max_work_units += split.as_ref().map_or(1, |s| s.units.len());
            FileProfile { est, split }
        })
        .collect();

    (
        total_est,
        unsplit_t_max,
        max_work_units,
        profiles,
        precomputed_splits,
    )
}

fn import_cost_model_inputs(
    parallel_tests: &[&TestFile],
    import_costs: &BTreeMap<String, f64>,
    excluded_libs: &std::collections::BTreeSet<String>,
) -> (bool, f64) {
    let mut import_doc_freq: BTreeMap<&str, usize> = BTreeMap::new();
    for t in parallel_tests {
        for imp in &t.affinity_imports {
            if excluded_libs.contains(imp.as_str()) {
                continue;
            }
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
    // Deterministic order (`BTreeMap` is sorted by import name) so floating-point
    // summation is reproducible across processes.
    let unique_import_secs: f64 = import_doc_freq
        .keys()
        .filter_map(|imp| import_costs.get(*imp))
        .sum();
    (use_import_cost_model, unique_import_secs)
}

struct ImportCostEvaluator<'a> {
    ctx: &'a PackingContext<'a>,
    base_units: &'a [InternedUnit<'a>],
    profiles: &'a [FileProfile<'a>],
    splittable_indices: Vec<usize>,
    total_est: f64,
    split_threshold: f64,
    unique_import_secs: f64,
    base_collection: f64,
    spawn_base: f64,
    contention: f64,
    import_contention_factor: f64,
    phys_threshold: usize,
}

impl<'a> ImportCostEvaluator<'a> {
    fn evaluate(
        &self,
        p: usize,
        units_p: &mut Vec<InternedUnit<'a>>,
        last_split_sig: &mut Option<Vec<(usize, usize)>>,
        scratch: &mut PackScratch,
    ) -> Option<(f64, f64)> {
        let cutoff = split_cutoff_secs(self.total_est, p, self.split_threshold);
        // Split membership depends on `cutoff` AND chunk coalescing depends on
        // `split_chunk_cap(units.len(), p)`, so key the cached `units_p` on the exact
        // `(profile_idx, max_chunks)` signature for `p` (#206).
        let split_sig: Vec<(usize, usize)> = self
            .splittable_indices
            .iter()
            .filter_map(|&idx| {
                let profile = &self.profiles[idx];
                let split = profile.split.as_ref()?;
                (profile.est > cutoff)
                    .then_some((idx, super::split_chunk_cap(split.units.len(), p)))
            })
            .collect();
        if last_split_sig.as_deref() != Some(split_sig.as_slice()) {
            units_p.clear();
            for (idx, profile) in self.profiles.iter().enumerate() {
                let base = self.base_units[idx];
                if let Some(ref split) = profile.split {
                    if profile.est > cutoff {
                        let Some((_, coalesced_units)) =
                            super::split_for_workers_units(split, p, profile.est)
                        else {
                            units_p.push(base);
                            continue;
                        };
                        for unit in coalesced_units.iter() {
                            units_p.push(InternedUnit {
                                target: unit.target,
                                extra_targets: &[],
                                estimated_secs: unit.estimated_secs,
                                ..base
                            });
                        }
                        continue;
                    }
                }
                units_p.push(base);
            }
            sort_interned_units_lpt(units_p);
            *last_split_sig = Some(split_sig);
        }
        if units_p.len() < p {
            return None;
        }
        let summary = score_work_units_interned(self.ctx, units_p, p, scratch);
        let dup_import_secs = (summary.total_bucket_imports - self.unique_import_secs).max(0.0);
        let eff_extra = effective_contention_workers(p, self.phys_threshold);
        let spawn_cost = self.spawn_base * (1.0 + self.contention * eff_extra);
        let import_contention = dup_import_secs * self.import_contention_factor;
        let pred = summary.max_projected + self.base_collection + spawn_cost + import_contention;
        Some((
            pred,
            summary.max_import_overhead + self.base_collection + import_contention,
        ))
    }
}

fn build_coarse_candidates(
    max_workers: usize,
    total_est: f64,
    spawn_base: f64,
    contention: f64,
) -> Vec<usize> {
    if max_workers < 2 {
        return Vec::new();
    }
    if max_workers <= 64 {
        // Small core counts are cheap to evaluate exhaustively and keep exact parity.
        return (2..=max_workers).collect();
    }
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
    let mut coarse_candidates: Vec<usize> = (lo..=hi).collect();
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
    coarse_candidates
}

fn is_unimodal_and_best_idx(coarse: &[(usize, f64)]) -> (bool, usize) {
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
    (unimodal, best_idx)
}

fn is_worth_adding_workers(best_time: f64, pred: f64) -> bool {
    let gain = best_time - pred;
    gain >= MIN_MARGINAL_GAIN_SECS
        && best_time > 0.0
        && (gain / best_time) >= MIN_MARGINAL_GAIN_RATIO
}

fn tune_with_import_cost_model(
    evaluator: ImportCostEvaluator<'_>,
    max_workers: usize,
    max_work_units: usize,
    search_mode: SearchMode,
    mut best_time: f64,
    mut best_collection_secs: f64,
) -> (usize, f64, f64) {
    let mut scratch = PackScratch::new(
        max_workers,
        evaluator.ctx.num_imports(),
        evaluator.ctx.num_conftests(),
        false,
    );
    let mut units_p: Vec<InternedUnit<'_>> = Vec::with_capacity(max_work_units);
    let mut last_split_sig: Option<Vec<(usize, usize)>> = None;

    // Coarse-to-fine candidate worker search: for large core counts evaluating every
    // `p` in `2..=max_workers` is O(U * P^2 * I). Start with the mathematical
    // optimum of the ideal linear model `total_est / p + spawn_base * (1 + c*(p-1))`,
    // then refine a bounded neighborhood and fall back to an exact scan whenever the
    // coarse samples show a non-unimodal curve.
    let coarse_candidates = build_coarse_candidates(
        max_workers,
        evaluator.total_est,
        evaluator.spawn_base,
        evaluator.contention,
    );
    let mut evaluated: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
    for &p in &coarse_candidates {
        if let Some(result) = evaluator.evaluate(p, &mut units_p, &mut last_split_sig, &mut scratch)
        {
            evaluated.insert(p, result);
        }
    }

    let force_full_scan = search_mode != SearchMode::CoarseToFine;
    // `max_workers <= 64` performs a full scan above (at most 63 evaluations, kept
    // exact and deterministic). For larger core counts, verify the sampled coarse
    // curve is unimodal; when it is not, fall back to an exact scan. When it is,
    // refine the bracketing interval around the coarse best so no interior optimum
    // is missed while still evaluating far fewer candidates than 2..=max_workers.
    if max_workers >= 2 && (force_full_scan || max_workers > 64) {
        let coarse: Vec<(usize, f64)> =
            evaluated.iter().map(|(&p, &(pred, _))| (p, pred)).collect();
        let (unimodal, best_idx) = is_unimodal_and_best_idx(&coarse);
        let refine_range = if force_full_scan || !unimodal {
            2..=max_workers
        } else {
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
            refine_lo..=refine_hi
        };
        for p in refine_range {
            if evaluated.contains_key(&p) {
                continue;
            }
            if let Some(result) =
                evaluator.evaluate(p, &mut units_p, &mut last_split_sig, &mut scratch)
            {
                evaluated.insert(p, result);
            }
        }
    }

    let mut best_p = 1usize;
    for (&p, &(pred, collection_secs)) in &evaluated {
        if is_worth_adding_workers(best_time, pred) {
            best_p = p;
            best_time = pred;
            best_collection_secs = collection_secs;
        }
    }
    (best_p, best_time, best_collection_secs)
}

#[derive(Clone, Copy)]
struct OverheadModel {
    worker_startup: f64,
    collection_overhead: f64,
    contention: f64,
    phys_threshold: usize,
}

fn tune_with_constant_overhead(
    profiles: &[FileProfile<'_>],
    total_est: f64,
    max_workers: usize,
    split_threshold: f64,
    overhead: OverheadModel,
    mut best_time: f64,
) -> (usize, f64) {
    let mut best_p = 1usize;
    for p in 2..=max_workers {
        // Apply the exact same cutoff as `build_plan_with_options` so auto-tuning never
        // counts split units that the planner will leave unsplit at `p`.
        let cutoff = split_cutoff_secs(total_est, p, split_threshold);
        let mut t_max_p = 0.0_f64;
        let mut work_units_p = 0usize;
        for profile in profiles {
            if let Some(ref split) = profile.split {
                if profile.est > cutoff {
                    if let Some((slowest_node, coalesced_units)) =
                        super::split_for_workers_units(split, p, profile.est)
                    {
                        t_max_p = t_max_p.max(slowest_node);
                        work_units_p += coalesced_units.len();
                    } else {
                        t_max_p = t_max_p.max(profile.est);
                        work_units_p += 1;
                    }
                    continue;
                }
            }
            t_max_p = t_max_p.max(profile.est);
            work_units_p += 1;
        }
        if work_units_p < p {
            continue;
        }
        let pred = predicted_wall_time(p, total_est, t_max_p, overhead);
        if is_worth_adding_workers(best_time, pred) {
            best_p = p;
            best_time = pred;
        }
    }
    (best_p, best_time)
}

/// Split cached overhead metadata into `(worker_startup, collection_overhead)` so that
/// worker contention only multiplies raw Python + pytest spawn time, never heavy module
/// imports or collection bundled into static shard measurements.
pub(super) fn resolve_overhead_model(cache: &TimingCache, is_windows: bool) -> (f64, f64) {
    let default_startup = default_worker_startup(is_windows);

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

fn predicted_wall_time(workers: usize, total_est: f64, t_max: f64, overhead: OverheadModel) -> f64 {
    let parallel_work = t_max.max(total_est / workers as f64);
    let eff_extra = effective_contention_workers(workers, overhead.phys_threshold);
    let startup_cost = overhead.worker_startup * (1.0 + overhead.contention * eff_extra);
    parallel_work + startup_cost + overhead.collection_overhead
}

#[cfg(test)]
pub(super) fn predicted_wall_time_parts(
    workers: usize,
    total_est: f64,
    t_max: f64,
    worker_startup: f64,
    collection_overhead: f64,
    contention_factor: f64,
) -> f64 {
    predicted_wall_time(
        workers,
        total_est,
        t_max,
        OverheadModel {
            worker_startup,
            collection_overhead,
            contention: contention_factor,
            phys_threshold: workers.max(1),
        },
    )
}
