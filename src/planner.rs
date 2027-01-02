use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use crate::cache::{
    cached_file_collect_secs, cached_import_costs, cached_median_file_collect_secs,
    cached_param_count_for_base, cached_param_durations_for_base, cached_test_durations_for_file,
    has_cached_param_durations_for_file, param_file_fingerprint_matches, TimingCache,
};
use crate::discovery::TestFile;

mod intern;
mod packing;
mod tuning;

#[cfg(test)]
mod tests_packing;
#[cfg(test)]
mod tests_plan;
#[cfg(test)]
mod tests_tuning;

use intern::build_packing_context_for_units;
use packing::{cmp_pytest_target_order, pack_work_units_interned, PackScratch};
use tuning::{choose_worker_count_internal, resolve_overhead_model};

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

/// A split file with more than this many units per requested worker is considered
/// high-cardinality (many tiny test items). Its units are coalesced into coarse chunks
/// instead of scattering hundreds of node IDs across workers and repeatedly collecting
/// the same module, which costs more than the balance gain.
const COARSE_SPLIT_FANOUT_MULTIPLE: usize = 4;

/// Maximum number of import names displayed in affinity summaries before collapsing the rest.
const MAX_DISPLAY_IMPORTS: usize = 5;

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

/// A single schedulable test unit (file path, split pytest node ID, or fixture-coupled
/// group of node IDs) with its estimated duration and static import/conftest affinity metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkUnit {
    pub target: String,
    /// Additional pytest node IDs that must execute in the same pytest invocation as
    /// `target` (for example, tests sharing a `scope="module"` or `scope="class"` fixture).
    pub grouped_targets: Vec<String>,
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
    /// Map of split parametrized base node -> sorted expected parameter node IDs used by
    /// workers to detect external/dynamic param-set drift without dropping tests (#193).
    pub expected_param_sets: BTreeMap<String, Vec<String>>,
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

#[derive(Clone)]
struct SplitUnit<'a> {
    target: &'a str,
    grouped_targets: Vec<&'a str>,
    estimated_secs: f64,
    /// Raw observed (or cold-estimated) duration before the 10ms scheduling floor.
    raw_secs: f64,
}

#[derive(Clone)]
struct SplitCandidate<'a> {
    slowest_node: f64,
    units: Vec<SplitUnit<'a>>,
    expanded_params: Vec<(&'a str, Vec<&'a str>)>,
}

struct FileProfile<'a> {
    est: f64,
    split: Option<SplitCandidate<'a>>,
}

/// Min-heap entry used to coalesce the smallest split units first.
struct SplitChunkOrder {
    secs: f64,
    index: usize,
}

impl PartialEq for SplitChunkOrder {
    fn eq(&self, other: &Self) -> bool {
        self.secs.to_bits() == other.secs.to_bits() && self.index == other.index
    }
}

impl Eq for SplitChunkOrder {}

impl PartialOrd for SplitChunkOrder {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SplitChunkOrder {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse the duration comparison so `BinaryHeap` pops the lightest unit first;
        // ties resolve to the earliest unit for deterministic output.
        other
            .secs
            .total_cmp(&self.secs)
            .then_with(|| other.index.cmp(&self.index))
    }
}

fn split_chunk_cap(unit_count: usize, requested_workers: usize) -> usize {
    if unit_count > requested_workers.saturating_mul(COARSE_SPLIT_FANOUT_MULTIPLE) {
        requested_workers.min(2)
    } else {
        unit_count
    }
}

fn merge_split_units<'a>(first: SplitUnit<'a>, second: SplitUnit<'a>) -> SplitUnit<'a> {
    let mut grouped_targets = first.grouped_targets;
    if first.target != second.target {
        grouped_targets.push(second.target);
    }
    grouped_targets.extend(second.grouped_targets);
    SplitUnit {
        target: first.target,
        grouped_targets,
        estimated_secs: first.estimated_secs + second.estimated_secs,
        raw_secs: first.raw_secs + second.raw_secs,
    }
}

/// Coalesce split units into at most `max_chunks` coarse chunks by repeatedly merging the
/// two lightest units. Each input unit (including any fixture group) is always kept
/// intact, so all original test node IDs are still scheduled exactly once.
fn coalesce_split_units<'a>(units: Vec<SplitUnit<'a>>, max_chunks: usize) -> Vec<SplitUnit<'a>> {
    let max_chunks = max_chunks.max(1);
    if units.len() <= max_chunks {
        return units;
    }
    let mut chunks: Vec<Option<SplitUnit<'a>>> = units.into_iter().map(Some).collect();
    let mut heap: BinaryHeap<SplitChunkOrder> = chunks
        .iter()
        .enumerate()
        .filter_map(|(index, unit)| {
            unit.as_ref().map(|u| SplitChunkOrder {
                secs: u.estimated_secs,
                index,
            })
        })
        .collect();
    while heap.len() > max_chunks {
        let (Some(a), Some(b)) = (heap.pop(), heap.pop()) else {
            break;
        };
        let (first_idx, second_idx) = if a.index <= b.index {
            (a.index, b.index)
        } else {
            (b.index, a.index)
        };
        let (Some(first), Some(second)) = (
            chunks.get_mut(first_idx).and_then(Option::take),
            chunks.get_mut(second_idx).and_then(Option::take),
        ) else {
            continue;
        };
        let merged = merge_split_units(first, second);
        let new_index = chunks.len();
        let secs = merged.estimated_secs;
        chunks.push(Some(merged));
        heap.push(SplitChunkOrder {
            secs,
            index: new_index,
        });
    }
    chunks.into_iter().flatten().collect()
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
    root: Option<&Path>,
) -> (WorkerSelection, ExecutionPlan) {
    let (selection, mut precomputed_splits) = choose_worker_count_internal(
        tests,
        cache,
        explicit_jobs,
        available_cores,
        is_windows,
        split_opts,
        root,
    );
    let plan = build_plan_internal(
        tests,
        cache,
        selection.jobs,
        split_opts,
        precomputed_splits.as_mut(),
        root,
    );
    (selection, plan)
}

/// Build a balanced, overlap-aware import-affinity execution plan with default splitting options.
#[cfg(test)]
pub(super) fn build_plan(
    tests: &[TestFile],
    cache: &TimingCache,
    max_jobs: usize,
) -> ExecutionPlan {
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
pub(super) fn build_plan_with_options(
    tests: &[TestFile],
    cache: &TimingCache,
    max_jobs: usize,
    split_opts: SplitOptions,
) -> ExecutionPlan {
    build_plan_internal(tests, cache, max_jobs, split_opts, None, None)
}

fn build_plan_internal<'a>(
    tests: &'a [TestFile],
    cache: &'a TimingCache,
    max_jobs: usize,
    split_opts: SplitOptions,
    mut precomputed_splits: Option<&mut HashMap<&'a str, Option<SplitCandidate<'a>>>>,
    root: Option<&Path>,
) -> ExecutionPlan {
    let mut gui_files = Vec::new();
    let mut gui_folded_files = Vec::new();
    let mut serial_files = Vec::new();
    let mut serial_import_set: BTreeSet<&str> = BTreeSet::new();
    let mut parallel_tests: Vec<(&TestFile, f64)> = Vec::new();
    let fallback_collect_secs = cached_median_file_collect_secs(cache);

    for test in tests {
        if test.is_serial {
            serial_files.push(test.key.clone());
            for imp in &test.affinity_imports {
                serial_import_set.insert(imp.as_str());
            }
        } else if test.is_gui_serial {
            gui_files.push(test.key.clone());
        } else {
            let est = estimate_file_duration_with_collect(test, cache, fallback_collect_secs);
            parallel_tests.push((test, est));
        }
    }
    let serial_affinity_imports: Vec<String> =
        serial_import_set.into_iter().map(str::to_owned).collect();
    gui_files.sort_unstable_by(|a, b| cmp_pytest_target_order(a, b));
    serial_files.sort_unstable_by(|a, b| cmp_pytest_target_order(a, b));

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
            gui_folded_files.sort_unstable_by(|a, b| cmp_pytest_target_order(a, b));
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
            expected_param_sets: BTreeMap::new(),
        };
    }

    let has_cold_estimates = parallel_tests
        .iter()
        .all(|(t, _)| !cache.contains_key(&t.key));

    let requested_workers = max_jobs.max(1);
    let few_files_cold_split = parallel_tests.len() < requested_workers;
    let total_est: f64 = parallel_tests.iter().map(|(_, est)| *est).sum();
    let split_cutoff = split_cutoff_secs(total_est, requested_workers, split_opts.threshold);

    let mut work_units: Vec<WorkUnit> = Vec::with_capacity(parallel_tests.len());
    let mut split_files = 0usize;
    let mut split_test_count = 0usize;
    let mut expected_param_sets: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for (test, est) in parallel_tests {
        let shared_imports: Arc<[String]> = test.affinity_imports.iter().cloned().collect();
        if split_opts.enabled && requested_workers > 1 && est > split_cutoff {
            let split_opt = match precomputed_splits
                .as_deref_mut()
                .and_then(|map| map.remove(test.key.as_str()))
            {
                Some(cached) => cached,
                None => verified_split_candidate(test, est, cache, root),
            };
            if let Some(split) = split_opt {
                let Some((_, units)) = split_for_workers_units(&split, requested_workers, est)
                else {
                    work_units.push(WorkUnit {
                        target: test.key.clone(),
                        grouped_targets: Vec::new(),
                        estimated_secs: est,
                        affinity_imports: shared_imports,
                        conftest_dir: test.conftest_dir.clone(),
                    });
                    continue;
                };
                split_files += 1;
                for unit in units.iter() {
                    split_test_count += 1 + unit.grouped_targets.len();
                    work_units.push(WorkUnit {
                        target: unit.target.to_string(),
                        grouped_targets: unit
                            .grouped_targets
                            .iter()
                            .map(|s| (*s).to_owned())
                            .collect(),
                        estimated_secs: unit.estimated_secs,
                        affinity_imports: Arc::clone(&shared_imports),
                        conftest_dir: test.conftest_dir.clone(),
                    });
                }
                for (base_node, param_ids) in split.expanded_params {
                    expected_param_sets.insert(
                        base_node.to_string(),
                        param_ids.into_iter().map(str::to_owned).collect(),
                    );
                }
                continue;
            }
        }
        // When a cold run has fewer test files than workers (e.g. targeting a single
        // slow file), split statically discovered nodes so all cores participate right
        // from the very first run instead of idling behind one file.
        if split_opts.enabled
            && requested_workers > 1
            && few_files_cold_split
            && !cache.contains_key(&test.key)
        {
            if let Some(cold_units) = cold_split_units(test, est, requested_workers) {
                split_files += 1;
                for unit in cold_units {
                    split_test_count += 1 + unit.grouped_targets.len();
                    work_units.push(WorkUnit {
                        target: unit.target.to_string(),
                        grouped_targets: unit
                            .grouped_targets
                            .into_iter()
                            .map(str::to_owned)
                            .collect(),
                        estimated_secs: unit.estimated_secs,
                        affinity_imports: Arc::clone(&shared_imports),
                        conftest_dir: test.conftest_dir.clone(),
                    });
                }
                continue;
            }
        }
        work_units.push(WorkUnit {
            target: test.key.clone(),
            grouped_targets: Vec::new(),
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
        expected_param_sets,
    }
}

fn split_cutoff_secs(total_est: f64, requested_workers: usize, threshold: f64) -> f64 {
    let split_target_secs = (total_est / requested_workers.max(1) as f64).max(0.1);
    split_target_secs * threshold.max(1.0)
}

/// Gate splitting on estimated critical-path reduction so heavily skewed files
/// (e.g. `[10.0s, 0.02s, 0.02s, 0.02s]`) or files dominated by a single fixture group
/// are not split across workers for negligible gain.
fn worth_splitting_slowest_node(est: f64, unit_durations: &[f64]) -> Option<f64> {
    if unit_durations.len() < 2 {
        return None;
    }
    let mut raw_total = 0.0_f64;
    let mut raw_slowest = 0.0_f64;
    let mut scheduled_slowest = 0.0_f64;
    for &dur in unit_durations {
        let d = dur.max(0.0);
        raw_total += d;
        raw_slowest = raw_slowest.max(d);
        scheduled_slowest = scheduled_slowest.max(d.max(0.01));
    }
    // Bound saving by both the file estimate and unit sum so stale cache entries do not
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
    root: Option<&Path>,
) -> Option<SplitCandidate<'a>> {
    if est < MIN_SPLIT_FILE_SECS {
        return None;
    }
    let nodes = verified_split_nodes(test, cache)?;
    let param_split_root = root.filter(|_| has_cached_param_durations_for_file(cache, &test.key));
    let (units, raw_durations, expanded_params) =
        build_split_units(test, &nodes, cache, param_split_root)?;
    let slowest_node = worth_splitting_slowest_node(est, &raw_durations)?;
    Some(SplitCandidate {
        slowest_node,
        units,
        expanded_params,
    })
}

/// Return `(slowest_node, units)` for `split` coalesced to at most `max_chunks` without
/// cloning when `split.units.len() <= max_chunks` (and without cloning `expanded_params`),
/// then re-verify that the coarser chunks still provide enough critical-path reduction.
fn split_for_workers_units<'b, 'a>(
    split: &'b SplitCandidate<'a>,
    requested_workers: usize,
    est: f64,
) -> Option<(f64, std::borrow::Cow<'b, [SplitUnit<'a>]>)> {
    let max_chunks = split_chunk_cap(split.units.len(), requested_workers);
    if split.units.len() <= max_chunks {
        return Some((split.slowest_node, std::borrow::Cow::Borrowed(&split.units)));
    }
    let coalesced = coalesce_split_units(split.units.clone(), max_chunks);
    let raw_durations: Vec<f64> = coalesced.iter().map(|u| u.raw_secs.max(0.0)).collect();
    let slowest_node = worth_splitting_slowest_node(est, &raw_durations)?;
    Some((slowest_node, std::borrow::Cow::Owned(coalesced)))
}

/// Build equal-weight split units for an uncached, split-safe test file when a cold run
/// has fewer files than requested workers. Preserves `fixture_groups` atomically so
/// module/class-scoped fixtures never execute more than once.
fn cold_split_units<'a>(
    test: &'a TestFile,
    est: f64,
    requested_workers: usize,
) -> Option<Vec<SplitUnit<'a>>> {
    if test.is_serial || test.is_gui_serial || !test.split_safe || test.test_nodes.len() < 2 {
        return None;
    }
    let mut grouped_members: HashMap<&str, bool> = HashMap::new();
    let mut raw_units: Vec<(&'a str, Vec<&'a str>, usize)> = Vec::new();
    for group in &test.fixture_groups {
        let (first, rest) = group.split_first()?;
        if !test.test_nodes.contains(first.as_str())
            || grouped_members.insert(first.as_str(), true).is_some()
        {
            return None;
        }
        let mut extras = Vec::with_capacity(rest.len());
        for member in rest {
            if !test.test_nodes.contains(member.as_str())
                || grouped_members.insert(member.as_str(), true).is_some()
            {
                return None;
            }
            extras.push(member.as_str());
        }
        let size = 1 + extras.len();
        raw_units.push((first.as_str(), extras, size));
    }
    for node_id in &test.test_nodes {
        if !grouped_members.contains_key(node_id.as_str()) {
            raw_units.push((node_id.as_str(), Vec::new(), 1));
        }
    }
    if raw_units.len() < 2 {
        return None;
    }
    let total_nodes = test.test_nodes.len().max(1) as f64;
    let per_node = (est / total_nodes).max(0.02);
    let units: Vec<SplitUnit<'a>> = raw_units
        .into_iter()
        .map(|(target, grouped_targets, size)| {
            let raw_secs = per_node * size as f64;
            SplitUnit {
                target,
                grouped_targets,
                estimated_secs: raw_secs,
                raw_secs,
            }
        })
        .collect();
    let max_chunks = split_chunk_cap(units.len(), requested_workers);
    Some(coalesce_split_units(units, max_chunks))
}

#[allow(clippy::too_many_arguments)]
fn expand_slow_param_node<'a>(
    file_key: &str,
    node_id: &'a str,
    node_secs: f64,
    cache: &'a TimingCache,
    param_split_root: Option<&Path>,
    fingerprint_ok: &mut Option<bool>,
    units: &mut Vec<SplitUnit<'a>>,
    raw_durations: &mut Vec<f64>,
    expanded_params: &mut Vec<(&'a str, Vec<&'a str>)>,
) -> bool {
    let Some(root) = param_split_root else {
        return false;
    };
    if *fingerprint_ok == Some(false) {
        return false;
    }
    let Some(expected_count) = cached_param_count_for_base(cache, node_id) else {
        return false;
    };
    let param_entries = cached_param_durations_for_base(cache, node_id);
    if param_entries.len() < 2 || param_entries.len() != expected_count {
        return false;
    }
    let param_raw: Vec<f64> = param_entries.iter().map(|&(_, d)| d.max(0.0)).collect();
    if worth_splitting_slowest_node(node_secs.max(param_raw.iter().sum()), &param_raw).is_none() {
        return false;
    }
    let verified = *fingerprint_ok.get_or_insert_with(|| {
        fs::read(root.join(file_key))
            .ok()
            .is_some_and(|bytes| param_file_fingerprint_matches(cache, file_key, &bytes))
    });
    if !verified {
        return false;
    }
    let mut param_ids = Vec::with_capacity(param_entries.len());
    for (param_id, param_secs) in param_entries {
        let raw = param_secs.max(0.0);
        raw_durations.push(raw);
        param_ids.push(param_id);
        units.push(SplitUnit {
            target: param_id,
            grouped_targets: Vec::new(),
            estimated_secs: raw.max(0.01),
            raw_secs: raw,
        });
    }
    expanded_params.push((node_id, param_ids));
    true
}

type BuiltSplitUnits<'a> = (Vec<SplitUnit<'a>>, Vec<f64>, Vec<(&'a str, Vec<&'a str>)>);

fn build_split_units<'a>(
    test: &'a TestFile,
    nodes: &[(&'a str, f64)],
    cache: &'a TimingCache,
    param_split_root: Option<&Path>,
) -> Option<BuiltSplitUnits<'a>> {
    let mut expanded_params = Vec::new();
    let mut fingerprint_ok = None;
    if test.fixture_groups.is_empty() {
        let mut units = Vec::with_capacity(nodes.len());
        let mut raw_durations = Vec::with_capacity(nodes.len());
        for &(node_id, node_secs) in nodes {
            if expand_slow_param_node(
                &test.key,
                node_id,
                node_secs,
                cache,
                param_split_root,
                &mut fingerprint_ok,
                &mut units,
                &mut raw_durations,
                &mut expanded_params,
            ) {
                continue;
            }
            let raw = node_secs.max(0.0);
            raw_durations.push(raw);
            units.push(SplitUnit {
                target: node_id,
                grouped_targets: Vec::new(),
                estimated_secs: raw.max(0.01),
                raw_secs: raw,
            });
        }
        return Some((units, raw_durations, expanded_params));
    }

    let durations_by_node: HashMap<&'a str, f64> = nodes
        .iter()
        .map(|&(id, secs)| (id, secs.max(0.0)))
        .collect();
    let mut grouped_members: HashMap<&str, bool> = HashMap::new();
    let mut units = Vec::new();
    let mut raw_durations = Vec::new();

    for group in &test.fixture_groups {
        let (first, rest) = group.split_first()?;
        let (&first_key, &first_dur) = durations_by_node.get_key_value(first.as_str())?;
        if grouped_members.insert(first_key, true).is_some() {
            return None;
        }
        let mut raw_sum = first_dur;
        let mut grouped_targets = Vec::with_capacity(rest.len());
        for member in rest {
            let (&member_key, &member_dur) = durations_by_node.get_key_value(member.as_str())?;
            if grouped_members.insert(member_key, true).is_some() {
                return None;
            }
            raw_sum += member_dur;
            grouped_targets.push(member_key);
        }
        raw_durations.push(raw_sum);
        units.push(SplitUnit {
            target: first_key,
            grouped_targets,
            estimated_secs: raw_sum.max(0.01),
            raw_secs: raw_sum,
        });
    }

    for &(node_id, node_secs) in nodes {
        if grouped_members.contains_key(node_id) {
            continue;
        }
        if expand_slow_param_node(
            &test.key,
            node_id,
            node_secs,
            cache,
            param_split_root,
            &mut fingerprint_ok,
            &mut units,
            &mut raw_durations,
            &mut expanded_params,
        ) {
            continue;
        }
        let raw = node_secs.max(0.0);
        raw_durations.push(raw);
        units.push(SplitUnit {
            target: node_id,
            grouped_targets: Vec::new(),
            estimated_secs: raw.max(0.01),
            raw_secs: raw,
        });
    }

    if units.len() < 2 {
        return None;
    }
    Some((units, raw_durations, expanded_params))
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

#[cfg(test)]
fn estimate_file_duration(test: &TestFile, cache: &TimingCache) -> f64 {
    estimate_file_duration_with_collect(test, cache, cached_median_file_collect_secs(cache))
}

pub(super) fn estimate_file_duration_with_collect(
    test: &TestFile,
    cache: &TimingCache,
    fallback_collect_secs: f64,
) -> f64 {
    if let Some(&secs) = cache.get(&test.key) {
        let collect = cached_file_collect_secs(cache, &test.key).unwrap_or(fallback_collect_secs);
        return (secs + collect).max(0.01);
    }
    // Cold-start heuristic anchored on statically discovered test count and literal
    // `parametrize(..., range(N))` counts so LPT isolates large or collection-heavy
    // files even when every file shares the same conftest/package imports.
    let base = if test.affinity_imports.is_empty() {
        0.01
    } else {
        0.03
    };
    let per_test = (test.test_nodes.len() as f64) * 0.015;
    let param_overhead = (test.parametrize_range_hint as f64) * 0.0001;
    let cold_hint = f64::from(test.cold_cost_hint_ms) / 1000.0;
    (base + per_test + param_overhead + cold_hint).max(0.02)
}
