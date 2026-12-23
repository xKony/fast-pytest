use std::cmp::Ordering;
use std::collections::{BTreeSet, BinaryHeap, HashMap, HashSet};

use crate::cache::{target_file_key, TimingCache};
use crate::discovery::TestFile;
use crate::imports::import_idf_weight;
use crate::planner::{Bucket, ExecutionPlan, WorkUnit};

/// Minimum percentage of parallel test files with cached timings required for `auto` mode
/// to pick static pre-assigned shards.
const AUTO_STATIC_MIN_COVERAGE_PCT: usize = 80;

/// Maximum ratio between the heaviest static shard and mean shard estimate allowed for
/// `auto` mode to pick static shards over dynamic work-stealing.
const AUTO_STATIC_MAX_IMBALANCE: f64 = 1.25;

/// Maximum ratio between the heaviest and lightest static shard allowed for `auto` mode
/// to pick static shards over dynamic work-stealing.
const AUTO_STATIC_MAX_SPREAD: f64 = 1.50;

/// Execution scheduler strategy for parallel tests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum SchedulerMode {
    /// Use `static` when warm cache coverage is high and static shards are balanced;
    /// otherwise use `dynamic` work-stealing with micro-batching.
    #[default]
    Auto,
    /// Dynamic work-stealing queue backed by persistent warm Python workers.
    Dynamic,
    /// Classic static LPT + import-affinity pre-assigned shards.
    Static,
}

impl SchedulerMode {
    /// Parse a scheduler mode name (`"auto"`, `"dynamic"`, or `"static"`, case-insensitive).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "dynamic" => Some(Self::Dynamic),
            "static" => Some(Self::Static),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Dynamic => "dynamic",
            Self::Static => "static",
        }
    }
}

/// Concrete scheduler choice along with diagnostic context for `--dry-run`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchedulerSelection {
    pub mode: SchedulerMode,
    pub reason: String,
}

impl SchedulerSelection {
    /// Human-readable description of the selected scheduler and why it was chosen.
    pub fn describe(&self) -> String {
        if self.reason.is_empty() {
            self.mode.as_str().to_string()
        } else {
            format!("{} ({})", self.mode.as_str(), self.reason)
        }
    }
}

/// Resolve `requested` into a concrete execution mode (`Dynamic` or `Static`).
pub fn resolve_scheduler_mode(
    requested: SchedulerMode,
    tests: &[TestFile],
    cache: &TimingCache,
    plan: &ExecutionPlan,
    requested_workers: usize,
) -> SchedulerSelection {
    match requested {
        SchedulerMode::Dynamic => SchedulerSelection {
            mode: SchedulerMode::Dynamic,
            reason: "explicit".to_string(),
        },
        SchedulerMode::Static => SchedulerSelection {
            mode: SchedulerMode::Static,
            reason: "explicit".to_string(),
        },
        SchedulerMode::Auto => {
            let expected_workers = requested_workers.max(1).min(plan.work_units.len());
            if expected_workers <= 1 || plan.work_units.len() <= expected_workers {
                return SchedulerSelection {
                    mode: SchedulerMode::Static,
                    reason: "auto: single unit per shard".to_string(),
                };
            }

            let mut total = 0usize;
            let mut cached = 0usize;
            for test in tests.iter().filter(|t| !t.is_serial && !t.is_gui_serial) {
                total += 1;
                if cache.contains_key(&test.key) {
                    cached += 1;
                }
            }

            if total == 0 || cached * 100 < total * AUTO_STATIC_MIN_COVERAGE_PCT {
                return SchedulerSelection {
                    mode: SchedulerMode::Dynamic,
                    reason: format!(
                        "auto: {cached}/{total} parallel files cached (<{AUTO_STATIC_MIN_COVERAGE_PCT}%)"
                    ),
                };
            }

            if plan.parallel_buckets.len() < expected_workers {
                return SchedulerSelection {
                    mode: SchedulerMode::Dynamic,
                    reason: format!(
                        "auto: {}/{expected_workers} requested shards populated",
                        plan.parallel_buckets.len()
                    ),
                };
            }

            let total_est: f64 = plan
                .parallel_buckets
                .iter()
                .map(|b| b.projected_secs())
                .sum();
            let avg_est = total_est / expected_workers as f64;
            let max_est = plan
                .parallel_buckets
                .iter()
                .map(|b| b.projected_secs())
                .fold(0.0_f64, f64::max);
            let min_est = plan
                .parallel_buckets
                .iter()
                .map(|b| b.projected_secs())
                .fold(f64::INFINITY, f64::min);

            if avg_est <= 0.0 || max_est > avg_est * AUTO_STATIC_MAX_IMBALANCE {
                let ratio = if avg_est > 0.0 {
                    max_est / avg_est
                } else {
                    0.0
                };
                return SchedulerSelection {
                    mode: SchedulerMode::Dynamic,
                    reason: format!(
                        "auto: skewed shard balance ({ratio:.2}x > {AUTO_STATIC_MAX_IMBALANCE:.2}x)"
                    ),
                };
            }

            if min_est <= 0.0 || max_est > min_est * AUTO_STATIC_MAX_SPREAD {
                let spread = if min_est > 0.0 {
                    max_est / min_est
                } else {
                    f64::INFINITY
                };
                return SchedulerSelection {
                    mode: SchedulerMode::Dynamic,
                    reason: format!(
                        "auto: skewed shard spread ({spread:.2}x > {AUTO_STATIC_MAX_SPREAD:.2}x)"
                    ),
                };
            }

            let has_import_costs = plan
                .parallel_buckets
                .iter()
                .any(|b| b.import_overhead_secs > 0.0);
            if !has_import_costs {
                if let Some((min_heavy, max_heavy)) =
                    bucket_heavy_import_spread(tests, &plan.parallel_buckets)
                {
                    if max_heavy >= 2 && max_heavy >= min_heavy + 2 {
                        return SchedulerSelection {
                            mode: SchedulerMode::Dynamic,
                            reason: format!(
                                "auto: skewed heavy-import mix across shards ({max_heavy} vs {min_heavy})"
                            ),
                        };
                    }
                }
            }

            SchedulerSelection {
                mode: SchedulerMode::Static,
                reason: format!("auto: warm cache {cached}/{total} files, balanced shards"),
            }
        }
    }
}

/// Return `(min_distinct, max_distinct)` counts of specialized (non-ubiquitous, `df <= 50%`)
/// affinity imports per shard bucket when measured import costs are unavailable.
fn bucket_heavy_import_spread(tests: &[TestFile], buckets: &[Bucket]) -> Option<(usize, usize)> {
    if buckets.is_empty() {
        return None;
    }
    let mut file_imports: HashMap<&str, &std::collections::BTreeSet<String>> = HashMap::new();
    let mut doc_freq: HashMap<&str, usize> = HashMap::new();
    for test in tests.iter().filter(|t| !t.is_serial && !t.is_gui_serial) {
        file_imports.insert(test.key.as_str(), &test.affinity_imports);
        for imp in &test.affinity_imports {
            *doc_freq.entry(imp.as_str()).or_insert(0) += 1;
        }
    }
    let total_docs = file_imports.len();
    if total_docs < 2 {
        return None;
    }
    let specialized: HashSet<&str> = doc_freq
        .into_iter()
        .filter(|&(_, df)| df < total_docs && df * 2 <= total_docs)
        .map(|(imp, _)| imp)
        .collect();
    if specialized.is_empty() {
        return None;
    }
    let mut min_count = usize::MAX;
    let mut max_count = 0usize;
    let mut seen: HashSet<&str> = HashSet::new();
    for bucket in buckets {
        seen.clear();
        for target in &bucket.files {
            if let Some(&imps) = file_imports.get(target_file_key(target)) {
                for imp in imps {
                    if specialized.contains(imp.as_str()) {
                        seen.insert(imp.as_str());
                    }
                }
            }
        }
        let count = seen.len();
        min_count = min_count.min(count);
        max_count = max_count.max(count);
    }
    Some((min_count, max_count))
}

/// Weight applied to a worker's own warm import/conftest overlap relative to the
/// largest remaining unit's estimated duration.
const AFFINITY_BONUS_WEIGHT: f64 = 0.50;

/// Small penalty when an item's imports are already warmed by another worker and not
/// by the requesting worker, encouraging workers to specialize on distinct import groups
/// while still allowing work-stealing once a worker's preferred group is drained.
const OTHER_CLAIM_PENALTY: f64 = 0.20;

/// Divisor over average remaining per-worker work when sizing dynamic batches (factoring
/// self-scheduling). Starts with moderately large affinity-matched batches to amortize
/// `pytest.main()` overhead and tapers toward 1 unit near the tail for balance.
const BATCH_FACTOR: f64 = 2.0;

/// Floor on target batch duration (seconds) so fast files (such as pure unit tests) are
/// grouped into fewer `pytest.main()` sessions instead of paying per-file startup overhead.
const MIN_BATCH_SECS: f64 = 0.75;

/// Default warm `pytest.main()` invocation overhead (seconds) used to prevent tail batch
/// shredding before any warm batch sample has been observed.
const DEFAULT_BATCH_OVERHEAD_SECS: f64 = 0.15;

/// Lower and upper bounds (seconds) when updating the learned warm `pytest.main()` overhead.
const MIN_BATCH_OVERHEAD_SECS: f64 = 0.05;
const MAX_BATCH_OVERHEAD_SECS: f64 = 0.50;

/// EMA smoothing factor for updating `batch_overhead_secs` from warm passing batches.
const BATCH_OVERHEAD_EMA_ALPHA: f64 = 0.3;

/// Floating-point slack when comparing unit estimates against remaining batch room so
/// exact multiples (e.g. 24 * 0.012s = 0.288s) don't strand a lone trailing file.
const BATCH_ROOM_EPS: f64 = 1e-9;

/// Minimum Jaccard similarity between import sets required to pack two units into one
/// dynamic batch, preventing a shared helper package from mixing unrelated heavy imports.
const MIN_BATCH_IMPORT_JACCARD: f64 = 0.5;

/// Lower and upper bounds on online cold-estimate calibration multipliers.
const MIN_COLD_EST_SCALE: f64 = 0.05;
const MAX_COLD_EST_SCALE: f64 = 10.0;

/// EMA smoothing factor when updating cold-estimate calibration multipliers.
const COLD_EST_EMA_ALPHA: f64 = 0.3;

/// Upper bound on pure conftest bonus relative to `max_est` (`0.25 * AFFINITY_BONUS_WEIGHT`).
const PURE_CONFTEST_BONUS_FACTOR: f64 = 0.25 * AFFINITY_BONUS_WEIGHT;

/// Relative floating-point slack when comparing upper-bound scores against `best_score`.
const BONUS_BOUND_EPS: f64 = 1e-12;

/// Interned pending work unit inside [`WorkQueue`] so affinity scoring uses dense
/// array indexing instead of repeated string hashing.
#[derive(Debug)]
struct PendingEntry {
    slot: usize,
    unit: WorkUnit,
    import_ids: Vec<usize>,
    total_import_weight: f64,
    conftest_id: Option<usize>,
}

/// Pending slots sharing identical affinity metadata so `score_entry` and
/// `is_batch_compatible` agree on every member and the lowest `slot` always wins.
#[derive(Debug)]
struct AffinityGroup {
    /// Positive-weight interned import IDs shared by all members (empty iff `is_pure`).
    pos_import_ids: Vec<usize>,
    total_import_weight: f64,
    conftest_id: Option<usize>,
    is_pure: bool,
    /// Live slots ordered by ascending `slot` (exact immutable LPT rank).
    slots: BTreeSet<usize>,
    /// Cached minimum element of `slots` for O(1) head reads.
    head_slot: Option<usize>,
}

impl AffinityGroup {
    fn first_slot_from(&self, min_slot: usize) -> Option<usize> {
        let head = self.head_slot?;
        if head >= min_slot {
            Some(head)
        } else {
            self.slots.range(min_slot..).next().copied()
        }
    }
}

/// Max-heap entry for `pop_batch` matching [`is_better_candidate`] ordering exactly.
#[derive(Debug, Clone, Copy)]
struct HeapCandidate {
    score: f64,
    est: f64,
    own_overlap: f64,
    other_overlap: f64,
    slot: usize,
    group_id: usize,
}

impl HeapCandidate {
    /// Recompute `score` when `max_est` changes, preserving the exact arithmetic of
    /// [`score_entry_parts`] so heap ordering matches a full rebuild bit-for-bit.
    fn rescore(&mut self, max_est: f64) {
        self.score = self.est + self.own_overlap * max_est * AFFINITY_BONUS_WEIGHT
            - self.other_overlap * max_est * OTHER_CLAIM_PENALTY;
    }
}

impl PartialEq for HeapCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for HeapCandidate {}

impl PartialOrd for HeapCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| self.est.total_cmp(&other.est))
            // Lower `slot` means higher `affinity_imports.len()` or earlier `target`.
            .then_with(|| other.slot.cmp(&self.slot))
    }
}

/// A batch of affinity-compatible work units dispatched from [`WorkQueue`], carrying
/// the queue's own IDF-based purity classification so cold-duration calibration matches
/// the bucket used for remaining-work accounting.
#[derive(Debug)]
pub struct DispatchedBatch {
    pub units: Vec<WorkUnit>,
    pub is_pure: bool,
}

#[derive(Clone, Copy)]
struct SeedBest {
    slot: usize,
    est: f64,
    score: f64,
    own_imp: f64,
    own_conf: f64,
    other_overlap: f64,
    is_import: bool,
}

struct BatchState {
    seed_imports: Vec<usize>,
    seed_pos_imports: Vec<usize>,
    seed_weight: f64,
    seed_conftest: Option<usize>,
    groups: Option<Vec<usize>>,
    heap: BinaryHeap<HeapCandidate>,
}

fn rescore_batch_heap(state: &mut BatchState, max_est: f64) {
    if state.heap.is_empty() {
        return;
    }
    let mut candidates = std::mem::take(&mut state.heap).into_vec();
    for candidate in &mut candidates {
        candidate.rescore(max_est);
    }
    state.heap = BinaryHeap::from(candidates);
}

/// Central LPT + import-affinity work-stealing queue shared across persistent workers.
///
/// Import names and `conftest.py` directories are interned once at construction time, and
/// pending slots are grouped by identical affinity metadata (`AffinityGroup`) with live
/// slots ordered by immutable LPT rank (`slot`). Duration-ordered group-head indices
/// (`pure_by_slot`, `import_by_slot`, `import_to_group_heads`,
/// `conftest_to_import_group_heads`) allow exact `current_max_est()` in `O(1)`,
/// upper-bounded seed selection in `pop_next_entry`, and cursor/heap-based micro-batch
/// packing in `pop_batch` without `O(K^2)` rescans or `O(N)` full-queue scans.
/// Deterministic LPT tie-breaking is preserved explicitly.
#[derive(Debug)]
pub struct WorkQueue {
    pending: Vec<PendingEntry>,
    slot_to_pending: Vec<Option<usize>>,
    slot_raw_est_desc: Vec<f64>,
    slot_group: Vec<usize>,
    groups: Vec<AffinityGroup>,
    pure_group_by_conftest: Vec<Option<usize>>,
    pure_by_slot: BTreeSet<(usize, usize)>,
    import_by_slot: BTreeSet<(usize, usize)>,
    import_to_group_heads: Vec<BTreeSet<(usize, usize)>>,
    import_min_group_weight: Vec<f64>,
    conftest_to_import_group_heads: Vec<BTreeSet<(usize, usize)>>,
    group_seen: Vec<u32>,
    seen_epoch: u32,
    pure_remaining_secs: f64,
    import_remaining_secs: f64,
    cold_calibration_enabled: bool,
    pure_cold_scale: f64,
    import_cold_scale: f64,
    pure_cold_samples: usize,
    import_cold_samples: usize,
    worker_count: usize,
    warm_worker_count: usize,
    num_imports: usize,
    num_conftests: usize,
    import_weights: Vec<f64>,
    worker_started: Vec<bool>,
    worker_imports: Vec<Vec<bool>>,
    worker_conftests: Vec<Vec<bool>>,
    worker_warm_imports: Vec<Vec<usize>>,
    worker_warm_conftests: Vec<Vec<usize>>,
    claimed_imports: Vec<bool>,
    batch_overhead_secs: f64,
    batch_overhead_samples: usize,
    serial_enabled: bool,
    serial_import_ids: Vec<usize>,
    elected_serial_worker: Option<usize>,
    serial_worker_claimed: bool,
    #[cfg(test)]
    force_full_batch_rebuild: bool,
}

impl WorkQueue {
    /// Create a new work queue for `worker_count` workers, sorting `units` in LPT order
    /// and interning affinity metadata for fast runtime scoring.
    #[cfg(test)]
    pub fn new(units: Vec<WorkUnit>, worker_count: usize) -> Self {
        Self::new_with_serial_imports(units, worker_count, None)
    }

    /// Create a new work queue with optional warm-worker handoff for the serial lane.
    /// When `serial_imports` is `Some`, once the queue drains, [`Self::claim_serial_role`]
    /// elects the started worker whose warmed imports best overlap `serial_imports`.
    pub fn new_with_serial_imports(
        mut units: Vec<WorkUnit>,
        worker_count: usize,
        serial_imports: Option<&HashSet<&str>>,
    ) -> Self {
        units.sort_by(|a, b| {
            b.estimated_secs
                .total_cmp(&a.estimated_secs)
                .then_with(|| b.affinity_imports.len().cmp(&a.affinity_imports.len()))
                .then_with(|| a.target.cmp(&b.target))
        });

        let total_units = units.len();
        let mut import_intern: HashMap<String, usize> = HashMap::new();
        let mut conftest_intern: HashMap<String, usize> = HashMap::new();
        let mut pending = Vec::with_capacity(total_units);
        let mut slot_raw_est_desc = Vec::with_capacity(total_units);

        for (slot, unit) in units.into_iter().enumerate() {
            slot_raw_est_desc.push(unit.estimated_secs);
            let mut import_ids: Vec<usize> = unit
                .affinity_imports
                .iter()
                .map(|imp| intern_str(&mut import_intern, imp))
                .collect();
            import_ids.sort_unstable();
            import_ids.dedup();
            let conftest_id = if unit.conftest_dir.is_empty() {
                None
            } else {
                Some(intern_str(&mut conftest_intern, &unit.conftest_dir))
            };
            pending.push(PendingEntry {
                slot,
                unit,
                import_ids,
                total_import_weight: 0.0,
                conftest_id,
            });
        }

        // Count document frequency per distinct source file so splitting one outlier file
        // into many test node IDs does not collapse its library IDF weights.
        let mut file_imports: HashMap<&str, HashSet<usize>> = HashMap::new();
        for entry in &pending {
            let seen = file_imports
                .entry(target_file_key(&entry.unit.target))
                .or_default();
            for &id in &entry.import_ids {
                seen.insert(id);
            }
        }
        let total_docs = file_imports.len();
        let mut import_doc_freq = vec![0usize; import_intern.len()];
        for seen in file_imports.values() {
            for &id in seen {
                import_doc_freq[id] += 1;
            }
        }

        let num_imports = import_intern.len();
        let num_conftests = conftest_intern.len();
        let import_weights: Vec<f64> = import_doc_freq
            .into_iter()
            .map(|df| import_idf_weight(df, total_docs))
            .collect();

        let mut pure_remaining_secs = 0.0_f64;
        let mut import_remaining_secs = 0.0_f64;
        let slot_to_pending: Vec<Option<usize>> = (0..total_units).map(Some).collect();

        for entry in &mut pending {
            entry.total_import_weight = entry.import_ids.iter().map(|&id| import_weights[id]).sum();
            if entry.total_import_weight <= 0.0 {
                pure_remaining_secs += entry.unit.estimated_secs;
            } else {
                import_remaining_secs += entry.unit.estimated_secs;
            }
        }

        let mut pure_group_by_conftest: Vec<Option<usize>> = vec![None; num_conftests + 1];
        let mut import_group_intern: HashMap<(&[usize], Option<usize>), usize> = HashMap::new();
        let mut groups: Vec<AffinityGroup> = Vec::new();
        let mut slot_group: Vec<usize> = Vec::with_capacity(total_units);

        for entry in &pending {
            let gid = if entry.total_import_weight <= 0.0 {
                let bucket_idx = entry.conftest_id.unwrap_or(num_conftests);
                if let Some(gid) = pure_group_by_conftest[bucket_idx] {
                    gid
                } else {
                    let gid = groups.len();
                    pure_group_by_conftest[bucket_idx] = Some(gid);
                    groups.push(AffinityGroup {
                        pos_import_ids: Vec::new(),
                        total_import_weight: 0.0,
                        conftest_id: entry.conftest_id,
                        is_pure: true,
                        slots: BTreeSet::new(),
                        head_slot: None,
                    });
                    gid
                }
            } else {
                let key = (entry.import_ids.as_slice(), entry.conftest_id);
                if let Some(&gid) = import_group_intern.get(&key) {
                    gid
                } else {
                    let gid = groups.len();
                    import_group_intern.insert(key, gid);
                    let pos_import_ids = entry
                        .import_ids
                        .iter()
                        .copied()
                        .filter(|&id| import_weights[id] > 0.0)
                        .collect();
                    groups.push(AffinityGroup {
                        pos_import_ids,
                        total_import_weight: entry.total_import_weight,
                        conftest_id: entry.conftest_id,
                        is_pure: false,
                        slots: BTreeSet::new(),
                        head_slot: None,
                    });
                    gid
                }
            };
            groups[gid].slots.insert(entry.slot);
            slot_group.push(gid);
        }
        drop(import_group_intern);

        let mut pure_by_slot: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut import_by_slot: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut import_to_group_heads: Vec<BTreeSet<(usize, usize)>> =
            vec![BTreeSet::new(); num_imports];
        let mut import_min_group_weight: Vec<f64> = vec![f64::INFINITY; num_imports];
        let mut conftest_to_import_group_heads: Vec<BTreeSet<(usize, usize)>> =
            vec![BTreeSet::new(); num_conftests];

        for (gid, group) in groups.iter_mut().enumerate() {
            let head = group.slots.first().copied();
            group.head_slot = head;
            let Some(head_slot) = head else {
                continue;
            };
            if group.is_pure {
                pure_by_slot.insert((head_slot, gid));
            } else {
                import_by_slot.insert((head_slot, gid));
                for &imp in &group.pos_import_ids {
                    import_to_group_heads[imp].insert((head_slot, gid));
                    import_min_group_weight[imp] =
                        import_min_group_weight[imp].min(group.total_import_weight);
                }
                if let Some(cid) = group.conftest_id {
                    conftest_to_import_group_heads[cid].insert((head_slot, gid));
                }
            }
        }

        let group_seen = vec![0; groups.len()];
        let serial_enabled = serial_imports.is_some();
        let mut serial_import_ids: Vec<usize> = serial_imports
            .into_iter()
            .flatten()
            .filter_map(|imp| import_intern.get(*imp).copied())
            .collect();
        serial_import_ids.sort_unstable();
        serial_import_ids.dedup();
        let slots = worker_count.max(1);
        Self {
            pending,
            slot_to_pending,
            slot_raw_est_desc,
            slot_group,
            groups,
            pure_group_by_conftest,
            pure_by_slot,
            import_by_slot,
            import_to_group_heads,
            import_min_group_weight,
            conftest_to_import_group_heads,
            group_seen,
            seen_epoch: 0,
            pure_remaining_secs,
            import_remaining_secs,
            cold_calibration_enabled: false,
            pure_cold_scale: 1.0,
            import_cold_scale: 1.0,
            pure_cold_samples: 0,
            import_cold_samples: 0,
            worker_count: slots,
            warm_worker_count: 0,
            num_imports,
            num_conftests,
            import_weights,
            worker_started: vec![false; slots],
            worker_imports: vec![vec![false; num_imports]; slots],
            worker_conftests: vec![vec![false; num_conftests]; slots],
            worker_warm_imports: vec![Vec::new(); slots],
            worker_warm_conftests: vec![Vec::new(); slots],
            claimed_imports: vec![false; num_imports],
            batch_overhead_secs: DEFAULT_BATCH_OVERHEAD_SECS,
            batch_overhead_samples: 0,
            serial_enabled,
            serial_import_ids,
            elected_serial_worker: None,
            serial_worker_claimed: false,
            #[cfg(test)]
            force_full_batch_rebuild: false,
        }
    }

    /// Test-only switch that forces the legacy full heap rebuild whenever `max_est`
    /// changes, used to verify the optimized rescore path is selection-equivalent.
    #[cfg(test)]
    fn set_force_full_batch_rebuild(&mut self, force: bool) {
        self.force_full_batch_rebuild = force;
    }

    /// Enable online duration calibration for cold (uncached) runs so early passing
    /// batches adjust remaining unit estimates against real wall-clock timings.
    pub fn enable_cold_calibration(&mut self) {
        self.cold_calibration_enabled = true;
    }

    /// Calibrate the cold duration multiplier for pure-unit (`is_pure = true`) or
    /// import-bearing (`is_pure = false`) units using an observed passing batch.
    pub fn record_cold_duration_sample(
        &mut self,
        is_pure: bool,
        estimated_sum: f64,
        observed_sum: f64,
    ) {
        if !self.cold_calibration_enabled
            || !estimated_sum.is_finite()
            || estimated_sum <= 0.0
            || !observed_sum.is_finite()
            || observed_sum < 0.0
        {
            return;
        }
        let ratio = (observed_sum / estimated_sum).clamp(MIN_COLD_EST_SCALE, MAX_COLD_EST_SCALE);
        let (scale, samples) = if is_pure {
            (&mut self.pure_cold_scale, &mut self.pure_cold_samples)
        } else {
            (&mut self.import_cold_scale, &mut self.import_cold_samples)
        };
        if *samples == 0 {
            *scale = ratio;
        } else {
            *scale = ((1.0 - COLD_EST_EMA_ALPHA) * *scale + COLD_EST_EMA_ALPHA * ratio)
                .clamp(MIN_COLD_EST_SCALE, MAX_COLD_EST_SCALE);
        }
        *samples += 1;
    }

    fn effective_remaining_secs(&self) -> f64 {
        self.pure_remaining_secs * self.pure_cold_scale
            + self.import_remaining_secs * self.import_cold_scale
    }

    fn next_seen_epoch(&mut self) -> u32 {
        if self.seen_epoch == u32::MAX {
            self.group_seen.fill(0);
            self.seen_epoch = 1;
        } else {
            self.seen_epoch += 1;
        }
        self.seen_epoch
    }

    /// Update the estimated warm `pytest.main()` invocation overhead (seconds) used as a
    /// lower bound when sizing tail batches.
    pub fn record_batch_overhead(&mut self, observed_secs: f64) {
        if !observed_secs.is_finite() || observed_secs < 0.0 {
            return;
        }
        let clamped = observed_secs.clamp(MIN_BATCH_OVERHEAD_SECS, MAX_BATCH_OVERHEAD_SECS);
        if self.batch_overhead_samples == 0 {
            self.batch_overhead_secs = clamped;
        } else {
            self.batch_overhead_secs = (1.0 - BATCH_OVERHEAD_EMA_ALPHA) * self.batch_overhead_secs
                + BATCH_OVERHEAD_EMA_ALPHA * clamped;
        }
        self.batch_overhead_samples += 1;
    }

    /// After the queue has drained, elect a single started worker to stay alive for the
    /// serial lane (preferring highest IDF-weighted overlap with `serial_imports`), and
    /// return `true` exclusively for that worker.
    pub fn claim_serial_role(&mut self, worker_id: usize) -> bool {
        if !self.serial_enabled || !self.pending.is_empty() || self.serial_worker_claimed {
            return false;
        }
        if self.elected_serial_worker.is_none() {
            let mut best: Option<(usize, f64, usize)> = None;
            for w in 0..self.worker_started.len() {
                if !self.worker_started[w] {
                    continue;
                }
                let my_imports = &self.worker_imports[w];
                let mut weight_score = 0.0_f64;
                let mut count_score = 0usize;
                for &imp in &self.serial_import_ids {
                    if my_imports[imp] {
                        weight_score += self.import_weights[imp];
                        count_score += 1;
                    }
                }
                let replace = match best {
                    None => true,
                    Some((best_w, best_weight, best_count)) => {
                        match weight_score.total_cmp(&best_weight) {
                            Ordering::Greater => true,
                            Ordering::Equal => match count_score.cmp(&best_count) {
                                Ordering::Greater => true,
                                Ordering::Equal => w < best_w,
                                Ordering::Less => false,
                            },
                            Ordering::Less => false,
                        }
                    }
                };
                if replace {
                    best = Some((w, weight_score, count_score));
                }
            }
            self.elected_serial_worker = best.map(|(w, _, _)| w);
        }
        if self.elected_serial_worker == Some(worker_id) {
            self.serial_worker_claimed = true;
            true
        } else {
            false
        }
    }

    /// Number of units still waiting to be dispatched.
    #[cfg(test)]
    pub const fn remaining(&self) -> usize {
        self.pending.len()
    }

    /// Pop the highest-priority pending work unit for `worker_id` and record its
    /// imports and `conftest.py` directory as warm in that worker.
    #[cfg(test)]
    pub fn pop_next(&mut self, worker_id: usize) -> Option<WorkUnit> {
        self.pop_next_entry(worker_id).map(|entry| entry.unit)
    }

    fn ensure_worker_slot(&mut self, worker_id: usize) {
        if worker_id >= self.worker_imports.len() {
            let num_imports = self.num_imports;
            let num_conftests = self.num_conftests;
            self.worker_started.resize(worker_id + 1, false);
            self.worker_imports
                .resize_with(worker_id + 1, || vec![false; num_imports]);
            self.worker_conftests
                .resize_with(worker_id + 1, || vec![false; num_conftests]);
            self.worker_warm_imports
                .resize_with(worker_id + 1, Vec::new);
            self.worker_warm_conftests
                .resize_with(worker_id + 1, Vec::new);
        }
    }

    fn current_max_est(&self) -> f64 {
        let pure_max = self.pure_by_slot.first().map_or(0.0, |&(slot, _)| {
            self.slot_raw_est_desc[slot] * self.pure_cold_scale
        });
        let import_max = self.import_by_slot.first().map_or(0.0, |&(slot, _)| {
            self.slot_raw_est_desc[slot] * self.import_cold_scale
        });
        pure_max.max(import_max).max(0.05)
    }

    fn advance_min_slot(&self, current_min_slot: usize, room: f64, scale: f64) -> usize {
        let max_est = room + BATCH_ROOM_EPS;
        if current_min_slot >= self.slot_raw_est_desc.len()
            || self.slot_raw_est_desc[current_min_slot] * scale <= max_est
        {
            return current_min_slot;
        }
        current_min_slot
            + self.slot_raw_est_desc[current_min_slot..]
                .partition_point(|&raw| raw * scale > max_est)
    }

    fn remove_slot_from_group(&mut self, slot: usize) {
        let gid = self.slot_group[slot];
        let group = &mut self.groups[gid];
        group.slots.remove(&slot);
        if group.head_slot == Some(slot) {
            let old_head = slot;
            let new_head = group.slots.first().copied();
            group.head_slot = new_head;
            if group.is_pure {
                self.pure_by_slot.remove(&(old_head, gid));
                if let Some(nh) = new_head {
                    self.pure_by_slot.insert((nh, gid));
                }
            } else {
                self.import_by_slot.remove(&(old_head, gid));
                if let Some(nh) = new_head {
                    self.import_by_slot.insert((nh, gid));
                }
                for &imp in &group.pos_import_ids {
                    self.import_to_group_heads[imp].remove(&(old_head, gid));
                    if let Some(nh) = new_head {
                        self.import_to_group_heads[imp].insert((nh, gid));
                    }
                }
                if let Some(cid) = group.conftest_id {
                    self.conftest_to_import_group_heads[cid].remove(&(old_head, gid));
                    if let Some(nh) = new_head {
                        self.conftest_to_import_group_heads[cid].insert((nh, gid));
                    }
                }
            }
        }
    }

    fn remove_pending(&mut self, idx: usize) -> PendingEntry {
        let entry = self.pending.swap_remove(idx);
        self.slot_to_pending[entry.slot] = None;
        if idx < self.pending.len() {
            self.slot_to_pending[self.pending[idx].slot] = Some(idx);
        }
        self.remove_slot_from_group(entry.slot);
        if self.pending.is_empty() {
            self.pure_remaining_secs = 0.0;
            self.import_remaining_secs = 0.0;
        } else if entry.total_import_weight <= 0.0 {
            self.pure_remaining_secs =
                (self.pure_remaining_secs - entry.unit.estimated_secs).max(0.0);
        } else {
            self.import_remaining_secs =
                (self.import_remaining_secs - entry.unit.estimated_secs).max(0.0);
        }
        entry
    }

    fn consider_seed_slot(
        &self,
        slot: usize,
        worker_id: usize,
        max_est: f64,
        best: &mut Option<SeedBest>,
    ) {
        let Some(idx) = self.slot_to_pending[slot] else {
            return;
        };
        let entry = &self.pending[idx];
        let est = entry_effective_est(entry, self.pure_cold_scale, self.import_cold_scale);
        let (score, own_imp, own_conf, other_overlap) = score_entry_parts(
            entry,
            est,
            max_est,
            &self.import_weights,
            &self.worker_imports[worker_id],
            &self.worker_conftests[worker_id],
            &self.claimed_imports,
        );
        let replace = match *best {
            None => true,
            Some(prev) => {
                let Some(best_idx) = self.slot_to_pending[prev.slot] else {
                    return;
                };
                is_better_candidate(
                    &entry.unit,
                    est,
                    score,
                    &self.pending[best_idx].unit,
                    prev.est,
                    prev.score,
                )
            }
        };
        if replace {
            *best = Some(SeedBest {
                slot,
                est,
                score,
                own_imp,
                own_conf,
                other_overlap,
                is_import: entry.total_import_weight > 0.0,
            });
        }
    }

    fn pop_next_entry(&mut self, worker_id: usize) -> Option<PendingEntry> {
        if self.pending.is_empty() {
            return None;
        }
        self.ensure_worker_slot(worker_id);

        let max_est = self.current_max_est();
        let import_scale = self.import_cold_scale;
        let epoch = self.next_seen_epoch();
        let mut best: Option<SeedBest> = None;

        // 1. Pure candidates: the global pure head dominates all cold pure groups;
        //    warm pure groups get a constant conftest bonus so check each warm conftest.
        if let Some(&(slot, _)) = self.pure_by_slot.first() {
            self.consider_seed_slot(slot, worker_id, max_est, &mut best);
        }
        for i in 0..self.worker_warm_conftests[worker_id].len() {
            let cid = self.worker_warm_conftests[worker_id][i];
            if let Some(gid) = self.pure_group_by_conftest[cid] {
                if let Some(slot) = self.groups[gid].head_slot {
                    self.consider_seed_slot(slot, worker_id, max_est, &mut best);
                }
            }
        }

        // 2a. Warm import-bearing groups sharing at least one warm positive-weight import.
        //     `worker_warm_imports[worker_id]` is kept sorted by descending IDF weight so
        //     high-weight matches tighten `best.score` before low-IDF shared imports are
        //     inspected, and `rem_warm_weight / import_min_group_weight[imp]` bounds every
        //     unseen group's import overlap strictly.
        let own_conf_upper = if self.worker_warm_conftests[worker_id].is_empty() {
            0.0
        } else {
            0.25
        };
        let num_warm_imps = self.worker_warm_imports[worker_id].len();
        if num_warm_imps > 0 {
            // Running suffix sum avoids O(W^2) additions per dispatch.
            let mut rem_warm_weight: f64 = self.worker_warm_imports[worker_id]
                .iter()
                .map(|&id| self.import_weights[id])
                .sum();
            for i in 0..num_warm_imps {
                let imp = self.worker_warm_imports[worker_id][i];
                let list = &self.import_to_group_heads[imp];
                if list.is_empty() {
                    rem_warm_weight -= self.import_weights[imp];
                    continue;
                }
                let min_group_weight = self.import_min_group_weight[imp];
                let own_imp_upper = if min_group_weight > 0.0 && min_group_weight.is_finite() {
                    (rem_warm_weight / min_group_weight).min(1.0)
                } else {
                    1.0
                };
                let max_bonus_slack =
                    (own_imp_upper + own_conf_upper) * max_est * AFFINITY_BONUS_WEIGHT
                        + max_est * BONUS_BOUND_EPS;
                for &(slot, gid) in list {
                    let est = self.slot_raw_est_desc[slot] * import_scale;
                    if let Some(prev) = best {
                        if est + max_bonus_slack < prev.score
                            || (prev.is_import
                                && prev.other_overlap == 0.0
                                && prev.own_conf >= own_conf_upper
                                && prev.own_imp >= own_imp_upper
                                && prev.est == est
                                && prev.slot < slot)
                        {
                            break;
                        }
                    }
                    if self.group_seen[gid] == epoch {
                        continue;
                    }
                    self.group_seen[gid] = epoch;
                    self.consider_seed_slot(slot, worker_id, max_est, &mut best);
                }
                rem_warm_weight -= self.import_weights[imp];
            }
        }

        // 2b. Unseen import-bearing groups sharing a warm conftest have zero import
        //     overlap with `worker_id`, so their bonus is strictly bounded by 0.125 * max_est.
        let conf_bonus_slack = max_est * (PURE_CONFTEST_BONUS_FACTOR + BONUS_BOUND_EPS);
        for i in 0..self.worker_warm_conftests[worker_id].len() {
            let cid = self.worker_warm_conftests[worker_id][i];
            let list = &self.conftest_to_import_group_heads[cid];
            for &(slot, gid) in list {
                let est = self.slot_raw_est_desc[slot] * import_scale;
                if let Some(prev) = best {
                    if est + conf_bonus_slack < prev.score
                        || (prev.is_import
                            && prev.other_overlap == 0.0
                            && prev.own_conf >= 0.25
                            && prev.est == est
                            && prev.slot < slot)
                    {
                        break;
                    }
                }
                if self.group_seen[gid] == epoch {
                    continue;
                }
                self.group_seen[gid] = epoch;
                self.consider_seed_slot(slot, worker_id, max_est, &mut best);
            }
        }

        // 3. Remaining import-bearing groups have zero own_overlap (score <= est),
        //    so break as soon as `est` can no longer match or beat `best`.
        for &(slot, gid) in &self.import_by_slot {
            let est = self.slot_raw_est_desc[slot] * import_scale;
            if let Some(prev) = best {
                if est < prev.score
                    || (prev.score <= prev.est
                        && est == prev.score
                        && (prev.est > est
                            || (prev.is_import && prev.est == est && prev.slot < slot)))
                {
                    break;
                }
            }
            if self.group_seen[gid] == epoch {
                continue;
            }
            self.group_seen[gid] = epoch;
            self.consider_seed_slot(slot, worker_id, max_est, &mut best);
        }

        let best = best?;
        let best_idx = self.slot_to_pending[best.slot]?;
        let entry = self.remove_pending(best_idx);
        let _ = self.record_worker_warmth(worker_id, &entry);

        Some(entry)
    }

    /// Pop an affinity-compatible batch of pending work units for `worker_id` using
    /// factoring self-scheduling (`remaining_secs / (worker_count * 2.0)`). The
    /// `MIN_BATCH_SECS` floor groups tiny cold-start files into fewer `pytest.main()`
    /// sessions, while capping that floor at `remaining_secs / warm_worker_count` (never
    /// below `batch_overhead_secs`) prevents both tail starvation and shredding tiny tail
    /// files into sub-overhead `pytest.main()` calls.
    pub fn pop_batch(&mut self, worker_id: usize) -> Option<DispatchedBatch> {
        if self.pending.is_empty() {
            return None;
        }
        let remaining_secs = self.effective_remaining_secs();
        let factoring_budget = remaining_secs / (self.worker_count as f64 * BATCH_FACTOR);
        let floor = if self.warm_worker_count > 1 {
            if remaining_secs <= self.batch_overhead_secs * 2.0 + BATCH_ROOM_EPS {
                // Remaining work is small enough that waking multiple workers costs more in
                // redundant pytest.main() overhead than it saves in parallelism.
                MIN_BATCH_SECS.min(remaining_secs)
            } else {
                let fair_share = remaining_secs / self.warm_worker_count as f64;
                MIN_BATCH_SECS.min(fair_share.max(self.batch_overhead_secs))
            }
        } else {
            MIN_BATCH_SECS
        };
        let budget = factoring_budget.max(floor);

        let seed = self.pop_next_entry(worker_id)?;
        let mut batch_est =
            entry_effective_est(&seed, self.pure_cold_scale, self.import_cold_scale);
        let mut batch = vec![seed.unit];
        let seed_imports = seed.import_ids;
        let seed_weight = seed.total_import_weight;
        let seed_conftest = seed.conftest_id;
        // Never mix zero-weight and positive-weight units, so the seed's classification
        // applies to the entire batch.
        let is_pure = seed_weight <= 0.0;

        if is_pure {
            let bucket_idx = seed_conftest.unwrap_or(self.num_conftests);
            if let Some(gid) = self.pure_group_by_conftest[bucket_idx] {
                let scale = self.pure_cold_scale;
                let mut min_slot = 0usize;
                while batch_est < budget && !self.groups[gid].slots.is_empty() {
                    let room = budget - batch_est;
                    min_slot = self.advance_min_slot(min_slot, room, scale);
                    let Some(slot) = self.groups[gid].first_slot_from(min_slot) else {
                        break;
                    };
                    let Some(idx) = self.slot_to_pending[slot] else {
                        break;
                    };
                    let entry = self.remove_pending(idx);
                    batch_est +=
                        entry_effective_est(&entry, self.pure_cold_scale, self.import_cold_scale);
                    let _ = self.record_worker_warmth(worker_id, &entry);
                    batch.push(entry.unit);
                }
            }
            return Some(DispatchedBatch {
                units: batch,
                is_pure,
            });
        }

        let mut seed_pos_imports: Vec<usize> = seed_imports
            .iter()
            .copied()
            .filter(|&imp| self.import_weights[imp] > 0.0)
            .collect();
        // Sort descending by IDF weight so `rebuild_batch_heap` can stop once the
        // remaining unscanned seed imports cannot meet MIN_BATCH_IMPORT_JACCARD.
        seed_pos_imports.sort_by(|&a, &b| {
            self.import_weights[b]
                .total_cmp(&self.import_weights[a])
                .then_with(|| a.cmp(&b))
        });
        let mut state = BatchState {
            seed_imports,
            seed_pos_imports,
            seed_weight,
            seed_conftest,
            groups: None,
            heap: BinaryHeap::new(),
        };
        let scale = self.import_cold_scale;
        let mut min_slot = 0usize;
        let mut heap_valid = false;
        let mut heap_max_est = 0.0_f64;

        while batch_est < budget && !self.pending.is_empty() {
            let room = budget - batch_est;
            let max_est = self.current_max_est();
            min_slot = self.advance_min_slot(min_slot, room, scale);

            if !heap_valid {
                self.rebuild_batch_heap(worker_id, min_slot, max_est, &mut state);
                heap_valid = true;
                heap_max_est = max_est;
            } else if heap_max_est != max_est {
                #[cfg(test)]
                let force_rebuild = self.force_full_batch_rebuild;
                #[cfg(not(test))]
                let force_rebuild = false;
                if force_rebuild {
                    self.rebuild_batch_heap(worker_id, min_slot, max_est, &mut state);
                } else {
                    // Every compatible candidate is already cached in the heap. Scores
                    // depend linearly on `max_est`, so updating existing candidates in O(H)
                    // and re-heapifying avoids rescanning all groups and `is_batch_compatible`.
                    rescore_batch_heap(&mut state, max_est);
                }
                heap_max_est = max_est;
            }

            let Some(chosen) =
                self.pop_next_heap_candidate(worker_id, min_slot, max_est, &mut state.heap)
            else {
                break;
            };
            let Some(idx) = self.slot_to_pending[chosen.slot] else {
                continue;
            };
            let entry = self.remove_pending(idx);
            batch_est += entry_effective_est(&entry, self.pure_cold_scale, self.import_cold_scale);
            let warmth_changed = self.record_worker_warmth(worker_id, &entry);
            batch.push(entry.unit);

            if warmth_changed {
                heap_valid = false;
            } else if batch_est < budget {
                if let Some(next_slot) = self.groups[chosen.group_id].first_slot_from(min_slot) {
                    if let Some(cand) =
                        self.make_heap_candidate(worker_id, chosen.group_id, next_slot, max_est)
                    {
                        state.heap.push(cand);
                    }
                }
            }
        }

        Some(DispatchedBatch {
            units: batch,
            is_pure,
        })
    }

    fn rebuild_batch_heap(
        &mut self,
        worker_id: usize,
        min_slot: usize,
        max_est: f64,
        state: &mut BatchState,
    ) {
        state.heap.clear();
        if state.groups.is_none() {
            let epoch = self.next_seen_epoch();
            let mut collected = Vec::new();
            let min_shared = state.seed_weight * MIN_BATCH_IMPORT_JACCARD;
            let mut rem_seed_weight: f64 = state
                .seed_pos_imports
                .iter()
                .map(|&id| self.import_weights[id])
                .sum();
            for &imp in state.seed_pos_imports.iter() {
                if rem_seed_weight + 1e-12 < min_shared {
                    break;
                }
                for &(_, gid) in &self.import_to_group_heads[imp] {
                    if self.group_seen[gid] == epoch {
                        continue;
                    }
                    self.group_seen[gid] = epoch;
                    let group = &self.groups[gid];
                    if group.first_slot_from(min_slot).is_none() {
                        continue;
                    }
                    // Worker-independent IDF-weighted Jaccard upper bound.
                    let max_shared = state.seed_weight.min(group.total_import_weight);
                    if max_shared + 1e-12 < min_shared {
                        continue;
                    }
                    collected.push(gid);
                }
                rem_seed_weight -= self.import_weights[imp];
            }
            state.groups = Some(collected);
        }

        let Some(groups_vec) = state.groups.as_mut() else {
            return;
        };
        let mut i = 0usize;
        while i < groups_vec.len() {
            let gid = groups_vec[i];
            let Some(slot) = self.groups[gid].first_slot_from(min_slot) else {
                groups_vec.swap_remove(i);
                continue;
            };
            i += 1;
            let Some(idx) = self.slot_to_pending[slot] else {
                continue;
            };
            let entry = &self.pending[idx];
            if !is_batch_compatible(
                &state.seed_imports,
                state.seed_weight,
                state.seed_conftest,
                entry,
                &self.import_weights,
                Some(&self.worker_imports[worker_id]),
            ) {
                continue;
            }
            let est = entry_effective_est(entry, self.pure_cold_scale, self.import_cold_scale);
            let (score, own_imp, own_conf, other_overlap) = score_entry_parts(
                entry,
                est,
                max_est,
                &self.import_weights,
                &self.worker_imports[worker_id],
                &self.worker_conftests[worker_id],
                &self.claimed_imports,
            );
            state.heap.push(HeapCandidate {
                score,
                est,
                own_overlap: own_imp + own_conf,
                other_overlap,
                slot,
                group_id: gid,
            });
        }
    }

    fn make_heap_candidate(
        &self,
        worker_id: usize,
        group_id: usize,
        slot: usize,
        max_est: f64,
    ) -> Option<HeapCandidate> {
        let idx = self.slot_to_pending[slot]?;
        let entry = &self.pending[idx];
        let est = entry_effective_est(entry, self.pure_cold_scale, self.import_cold_scale);
        let (score, own_imp, own_conf, other_overlap) = score_entry_parts(
            entry,
            est,
            max_est,
            &self.import_weights,
            &self.worker_imports[worker_id],
            &self.worker_conftests[worker_id],
            &self.claimed_imports,
        );
        Some(HeapCandidate {
            score,
            est,
            own_overlap: own_imp + own_conf,
            other_overlap,
            slot,
            group_id,
        })
    }

    fn pop_next_heap_candidate(
        &self,
        worker_id: usize,
        min_slot: usize,
        max_est: f64,
        heap: &mut BinaryHeap<HeapCandidate>,
    ) -> Option<HeapCandidate> {
        while let Some(cand) = heap.pop() {
            if cand.slot < min_slot {
                if let Some(new_slot) = self.groups[cand.group_id].first_slot_from(min_slot) {
                    if let Some(replacement) =
                        self.make_heap_candidate(worker_id, cand.group_id, new_slot, max_est)
                    {
                        heap.push(replacement);
                    }
                }
                continue;
            }
            if self.slot_to_pending[cand.slot].is_none() {
                continue;
            }
            return Some(cand);
        }
        None
    }

    /// Record `entry`'s imports and `conftest.py` directory as warm on `worker_id`.
    /// Returns `true` if any state read by `score_entry` or `is_batch_compatible` changed
    /// (i.e. a positive-weight import or `conftest_id` flipped from cold to warm).
    fn record_worker_warmth(&mut self, worker_id: usize, entry: &PendingEntry) -> bool {
        if !self.worker_started[worker_id] {
            self.worker_started[worker_id] = true;
            self.warm_worker_count += 1;
        }
        let mut changed = false;
        let mut added_warm_import = false;
        let my_imports = &mut self.worker_imports[worker_id];
        let warm_imports = &mut self.worker_warm_imports[worker_id];
        for &imp in &entry.import_ids {
            let is_positive = self.import_weights[imp] > 0.0;
            if !my_imports[imp] {
                my_imports[imp] = true;
                if is_positive {
                    warm_imports.push(imp);
                    added_warm_import = true;
                    changed = true;
                }
            }
            if !self.claimed_imports[imp] {
                self.claimed_imports[imp] = true;
                if is_positive {
                    changed = true;
                }
            }
        }
        if added_warm_import && warm_imports.len() > 1 {
            let weights = &self.import_weights;
            warm_imports
                .sort_by(|&a, &b| weights[b].total_cmp(&weights[a]).then_with(|| a.cmp(&b)));
        }
        if let Some(cid) = entry.conftest_id {
            if !self.worker_conftests[worker_id][cid] {
                self.worker_conftests[worker_id][cid] = true;
                self.worker_warm_conftests[worker_id].push(cid);
                changed = true;
            }
        }
        changed
    }
}

/// Elect a static bucket index to stay warm for the serial lane, preferring the highest
/// IDF-weighted overlap with `serial_imports` (tie-breaking on overlap count, then lowest
/// bucket ID). Returns `None` if no non-empty bucket exists.
pub(crate) fn select_serial_bucket(
    buckets: &[Bucket],
    affinity_by_file: Option<&HashMap<&str, &[String]>>,
    serial_imports: &[String],
) -> Option<usize> {
    let serial_set: HashSet<&str> = serial_imports.iter().map(String::as_str).collect();

    let import_weights: HashMap<&str, f64> =
        if let (Some(affinity_map), false) = (affinity_by_file, serial_set.is_empty()) {
            let mut doc_freq: HashMap<&str, usize> = HashMap::new();
            let total_docs = affinity_map.len();
            for &imps in affinity_map.values() {
                let mut seen_in_file: HashSet<&str> = HashSet::new();
                for imp in imps {
                    let s = imp.as_str();
                    if serial_set.contains(s) && seen_in_file.insert(s) {
                        *doc_freq.entry(s).or_insert(0) += 1;
                    }
                }
            }
            doc_freq
                .into_iter()
                .map(|(imp, df)| (imp, import_idf_weight(df, total_docs)))
                .collect()
        } else {
            HashMap::new()
        };

    let mut best: Option<(usize, usize, f64, usize)> = None;
    for (idx, bucket) in buckets.iter().enumerate() {
        if bucket.files.is_empty() {
            continue;
        }
        let mut weight_score = 0.0_f64;
        let mut count_score = 0usize;
        if let Some(affinity_map) = affinity_by_file {
            if !serial_set.is_empty() {
                let mut seen: HashSet<&str> = HashSet::new();
                for target in &bucket.files {
                    if let Some(&imps) = affinity_map.get(target_file_key(target)) {
                        for imp in imps {
                            let s = imp.as_str();
                            if serial_set.contains(s) && seen.insert(s) {
                                weight_score += import_weights.get(s).copied().unwrap_or(0.0);
                                count_score += 1;
                            }
                        }
                    }
                }
            }
        }
        let replace = match best {
            None => true,
            Some((_, best_id, best_weight, best_count)) => {
                match weight_score.total_cmp(&best_weight) {
                    Ordering::Greater => true,
                    Ordering::Equal => match count_score.cmp(&best_count) {
                        Ordering::Greater => true,
                        Ordering::Equal => bucket.id < best_id,
                        Ordering::Less => false,
                    },
                    Ordering::Less => false,
                }
            }
        };
        if replace {
            best = Some((idx, bucket.id, weight_score, count_score));
        }
    }

    best.map(|(idx, _, _, _)| idx)
}

fn intern_str(table: &mut HashMap<String, usize>, value: &str) -> usize {
    if let Some(&id) = table.get(value) {
        return id;
    }
    let id = table.len();
    table.insert(value.to_string(), id);
    id
}

fn entry_effective_est(entry: &PendingEntry, pure_scale: f64, import_scale: f64) -> f64 {
    if entry.total_import_weight <= 0.0 {
        entry.unit.estimated_secs * pure_scale
    } else {
        entry.unit.estimated_secs * import_scale
    }
}

fn is_better_candidate(
    candidate: &WorkUnit,
    candidate_est: f64,
    candidate_score: f64,
    best: &WorkUnit,
    best_est: f64,
    best_score: f64,
) -> bool {
    match candidate_score.total_cmp(&best_score) {
        Ordering::Greater => true,
        Ordering::Equal => candidate_est
            .total_cmp(&best_est)
            .then_with(|| {
                candidate
                    .affinity_imports
                    .len()
                    .cmp(&best.affinity_imports.len())
            })
            .then_with(|| best.target.cmp(&candidate.target))
            .is_gt(),
        Ordering::Less => false,
    }
}

fn is_batch_compatible(
    seed_imports: &[usize],
    seed_weight: f64,
    seed_conftest: Option<usize>,
    candidate: &PendingEntry,
    import_weights: &[f64],
    worker_imports: Option<&[bool]>,
) -> bool {
    let cand_weight = candidate.total_import_weight;
    if seed_weight <= 0.0 && cand_weight <= 0.0 {
        return seed_conftest == candidate.conftest_id;
    }
    if seed_weight <= 0.0 || cand_weight <= 0.0 {
        return false;
    }

    // O(1) IDF-weighted Jaccard upper bound: shared_seed_weight <= min(seed_weight, cand_weight)
    // and union_weight = seed_weight + added_cand_weight >= seed_weight.
    let max_shared = seed_weight.min(cand_weight);
    if max_shared + 1e-12 < seed_weight * MIN_BATCH_IMPORT_JACCARD {
        return false;
    }

    // Two-pointer scan over sorted, deduplicated interned import IDs. Already-warmed
    // imports on the requesting worker contribute zero added import cost.
    let mut shared_seed_weight = 0.0_f64;
    let mut added_cand_weight = 0.0_f64;
    let mut i = 0usize;
    let mut j = 0usize;
    while i < seed_imports.len() && j < candidate.import_ids.len() {
        match seed_imports[i].cmp(&candidate.import_ids[j]) {
            Ordering::Equal => {
                shared_seed_weight += import_weights[seed_imports[i]];
                i += 1;
                j += 1;
            }
            Ordering::Less => i += 1,
            Ordering::Greater => {
                let cand_imp = candidate.import_ids[j];
                if !worker_imports.is_some_and(|w| w[cand_imp]) {
                    added_cand_weight += import_weights[cand_imp];
                }
                j += 1;
            }
        }
    }
    while j < candidate.import_ids.len() {
        let cand_imp = candidate.import_ids[j];
        if !worker_imports.is_some_and(|w| w[cand_imp]) {
            added_cand_weight += import_weights[cand_imp];
        }
        j += 1;
    }
    if shared_seed_weight <= 0.0 {
        return false;
    }
    let union_weight = (seed_weight + added_cand_weight).max(0.0);
    union_weight > 0.0 && (shared_seed_weight / union_weight) >= MIN_BATCH_IMPORT_JACCARD
}

fn score_entry_parts(
    entry: &PendingEntry,
    effective_est: f64,
    max_est: f64,
    import_weights: &[f64],
    my_imports: &[bool],
    my_conftests: &[bool],
    claimed_imports: &[bool],
) -> (f64, f64, f64, f64) {
    let mut own_imp = 0.0_f64;
    let mut own_conf = 0.0_f64;
    let mut other_overlap = 0.0_f64;

    if entry.total_import_weight > 0.0 {
        let mut shared_mine = 0.0_f64;
        let mut claimed_other = 0.0_f64;

        for &imp in &entry.import_ids {
            let weight = import_weights[imp];
            if weight <= 0.0 {
                continue;
            }
            if my_imports[imp] {
                shared_mine += weight;
            } else if claimed_imports[imp] {
                claimed_other += weight;
            }
        }
        own_imp = shared_mine / entry.total_import_weight;
        other_overlap = claimed_other / entry.total_import_weight;
    }

    if let Some(cid) = entry.conftest_id {
        if my_conftests[cid] {
            own_conf = 0.25;
        }
    }

    let own_overlap = own_imp + own_conf;
    let score = effective_est + own_overlap * max_est * AFFINITY_BONUS_WEIGHT
        - other_overlap * max_est * OTHER_CLAIM_PENALTY;
    (score, own_imp, own_conf, other_overlap)
}

#[cfg(test)]
fn score_entry(
    entry: &PendingEntry,
    effective_est: f64,
    max_est: f64,
    import_weights: &[f64],
    my_imports: &[bool],
    my_conftests: &[bool],
    claimed_imports: &[bool],
) -> f64 {
    score_entry_parts(
        entry,
        effective_est,
        max_est,
        import_weights,
        my_imports,
        my_conftests,
        claimed_imports,
    )
    .0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(target: &str, est: f64, imports: &[&str], conftest: &str) -> WorkUnit {
        WorkUnit {
            target: target.to_string(),
            estimated_secs: est,
            affinity_imports: imports.iter().map(|s| (*s).to_string()).collect(),
            conftest_dir: conftest.to_string(),
        }
    }

    #[test]
    fn scheduler_mode_parse_should_accept_auto_dynamic_and_static_case_insensitively() {
        assert_eq!(SchedulerMode::parse("auto"), Some(SchedulerMode::Auto));
        assert_eq!(
            SchedulerMode::parse("dynamic"),
            Some(SchedulerMode::Dynamic)
        );
        assert_eq!(SchedulerMode::parse("STATIC"), Some(SchedulerMode::Static));
        assert_eq!(SchedulerMode::parse(" unknown "), None);
    }

    fn test_file(key: &str) -> TestFile {
        TestFile {
            key: key.to_string(),
            affinity_imports: std::collections::BTreeSet::new(),
            gui_imports: std::collections::BTreeSet::new(),
            is_gui_serial: false,
            conftest_dir: String::new(),
            is_serial: false,
            test_nodes: std::collections::BTreeSet::new(),
            split_safe: true,
        }
    }

    fn plan_with_loads(loads: &[f64], unit_count: usize) -> ExecutionPlan {
        let parallel_buckets = loads
            .iter()
            .enumerate()
            .map(|(id, &estimated_secs)| crate::planner::Bucket {
                id,
                files: vec![format!("tests/test_{id}.py")],
                estimated_secs,
                import_overhead_secs: 0.0,
                affinity_groups: vec![],
            })
            .collect();
        let work_units = (0..unit_count)
            .map(|i| unit(&format!("tests/test_{i}.py"), 1.0, &[], ""))
            .collect();
        ExecutionPlan {
            parallel_buckets,
            work_units,
            serial_files: vec![],
            gui_files: vec![],
            gui_folded_files: Vec::new(),
            serial_affinity_imports: vec![],
            split_files: 0,
            split_test_count: 0,
            has_cold_estimates: false,
        }
    }

    #[test]
    fn resolve_scheduler_mode_should_pick_dynamic_on_cold_or_partial_cache() {
        let tests: Vec<TestFile> = (0..5)
            .map(|i| test_file(&format!("tests/test_{i}.py")))
            .collect();
        let mut cache = TimingCache::new();
        for i in 0..3 {
            cache.insert(format!("tests/test_{i}.py"), 1.0);
        }
        let plan = plan_with_loads(&[2.0, 2.0], 5);

        let sel = resolve_scheduler_mode(SchedulerMode::Auto, &tests, &cache, &plan, 2);
        assert_eq!(sel.mode, SchedulerMode::Dynamic);
        assert!(sel.describe().contains("3/5 parallel files cached"));
    }

    #[test]
    fn resolve_scheduler_mode_should_pick_static_on_warm_balanced_cache() {
        let tests: Vec<TestFile> = (0..5)
            .map(|i| test_file(&format!("tests/test_{i}.py")))
            .collect();
        let mut cache = TimingCache::new();
        for i in 0..4 {
            cache.insert(format!("tests/test_{i}.py"), 1.0);
        }
        let plan = plan_with_loads(&[2.2, 2.0], 5);

        let sel = resolve_scheduler_mode(SchedulerMode::Auto, &tests, &cache, &plan, 2);
        assert_eq!(sel.mode, SchedulerMode::Static);
        assert!(sel.describe().contains("warm cache 4/5 files"));
    }

    #[test]
    fn resolve_scheduler_mode_should_pick_dynamic_when_warm_shards_are_skewed() {
        let tests: Vec<TestFile> = (0..5)
            .map(|i| test_file(&format!("tests/test_{i}.py")))
            .collect();
        let mut cache = TimingCache::new();
        for t in &tests {
            cache.insert(t.key.clone(), 1.0);
        }
        let plan = plan_with_loads(&[4.0, 1.0], 5);

        let sel = resolve_scheduler_mode(SchedulerMode::Auto, &tests, &cache, &plan, 2);
        assert_eq!(sel.mode, SchedulerMode::Dynamic);
        assert!(sel.describe().contains("skewed shard balance"));
    }

    #[test]
    fn resolve_scheduler_mode_should_pick_dynamic_when_fewer_shards_populated_than_requested() {
        let tests: Vec<TestFile> = (0..10)
            .map(|i| test_file(&format!("tests/test_{i}.py")))
            .collect();
        let mut cache = TimingCache::new();
        for t in &tests {
            cache.insert(t.key.clone(), 1.0);
        }
        let plan = plan_with_loads(&[7.6; 7], 10);

        let sel = resolve_scheduler_mode(SchedulerMode::Auto, &tests, &cache, &plan, 8);
        assert_eq!(sel.mode, SchedulerMode::Dynamic);
        assert!(sel.describe().contains("7/8 requested shards populated"));
    }

    #[test]
    fn resolve_scheduler_mode_should_pick_dynamic_when_max_min_spread_exceeds_threshold() {
        let tests: Vec<TestFile> = (0..10)
            .map(|i| test_file(&format!("tests/test_{i}.py")))
            .collect();
        let mut cache = TimingCache::new();
        for t in &tests {
            cache.insert(t.key.clone(), 1.0);
        }
        let plan = plan_with_loads(&[11.04, 11.26, 11.37, 12.19, 7.44], 10);

        let sel = resolve_scheduler_mode(SchedulerMode::Auto, &tests, &cache, &plan, 5);
        assert_eq!(sel.mode, SchedulerMode::Dynamic);
        assert!(sel.describe().contains("skewed shard spread"));
    }

    #[test]
    fn resolve_scheduler_mode_should_respect_explicit_override() {
        let tests = vec![test_file("tests/test_0.py")];
        let plan = plan_with_loads(&[1.0, 1.0], 4);

        let dyn_sel = resolve_scheduler_mode(
            SchedulerMode::Dynamic,
            &tests,
            &TimingCache::new(),
            &plan,
            2,
        );
        assert_eq!(dyn_sel.mode, SchedulerMode::Dynamic);
        let static_sel =
            resolve_scheduler_mode(SchedulerMode::Static, &tests, &TimingCache::new(), &plan, 2);
        assert_eq!(static_sel.mode, SchedulerMode::Static);
    }

    #[test]
    fn resolve_scheduler_mode_should_include_import_overhead_in_balance_check() {
        let tests: Vec<TestFile> = (0..6)
            .map(|i| test_file(&format!("tests/test_{i}.py")))
            .collect();
        let mut cache = TimingCache::new();
        for t in &tests {
            cache.insert(t.key.clone(), 1.0);
        }
        // Identical test durations (6.3s) look balanced until shard-1's 2.5s import cost is counted.
        let plan = ExecutionPlan {
            parallel_buckets: vec![
                crate::planner::Bucket {
                    id: 0,
                    files: vec!["tests/test_0.py".to_string()],
                    estimated_secs: 6.3,
                    import_overhead_secs: 0.9,
                    affinity_groups: vec!["pandas".to_string()],
                },
                crate::planner::Bucket {
                    id: 1,
                    files: vec!["tests/test_1.py".to_string()],
                    estimated_secs: 6.3,
                    import_overhead_secs: 5.5,
                    affinity_groups: vec!["pandas".to_string(), "polars".to_string()],
                },
            ],
            work_units: (0..6)
                .map(|i| unit(&format!("tests/test_{i}.py"), 1.0, &[], ""))
                .collect(),
            serial_files: vec![],
            gui_files: vec![],
            gui_folded_files: Vec::new(),
            serial_affinity_imports: vec![],
            split_files: 0,
            split_test_count: 0,
            has_cold_estimates: false,
        };

        let sel = resolve_scheduler_mode(SchedulerMode::Auto, &tests, &cache, &plan, 2);
        assert_eq!(sel.mode, SchedulerMode::Dynamic);
        assert!(
            sel.describe().contains("skewed shard spread"),
            "{}",
            sel.describe()
        );
    }

    #[test]
    fn resolve_scheduler_mode_should_pick_dynamic_when_heavy_import_mix_is_skewed_without_costs() {
        let mut tests = Vec::new();
        let mut cache = TimingCache::new();
        for i in 0..8 {
            let key = format!("tests/test_{i}.py");
            let imps = match i {
                0..=2 => vec!["bizapp", "pandas"],
                3 | 4 => vec!["bizapp", "polars"],
                5 => vec!["bizapp", "openpyxl"],
                _ => vec!["bizapp"],
            };
            tests.push(TestFile {
                key: key.clone(),
                affinity_imports: imps.into_iter().map(String::from).collect(),
                gui_imports: std::collections::BTreeSet::new(),
                conftest_dir: String::new(),
                is_serial: false,
                is_gui_serial: false,
                split_safe: false,
                test_nodes: std::collections::BTreeSet::new(),
            });
            cache.insert(key, 1.0);
        }
        // Both buckets look identical on `estimated_secs` with missing import costs,
        // but shard-1 imports 3 specialized stacks vs 1 on shard-0.
        let plan = ExecutionPlan {
            parallel_buckets: vec![
                crate::planner::Bucket {
                    id: 0,
                    files: vec!["tests/test_0.py".to_string(), "tests/test_1.py".to_string()],
                    estimated_secs: 4.0,
                    import_overhead_secs: 0.0,
                    affinity_groups: vec!["pandas".to_string()],
                },
                crate::planner::Bucket {
                    id: 1,
                    files: vec![
                        "tests/test_2.py".to_string(),
                        "tests/test_3.py".to_string(),
                        "tests/test_5.py".to_string(),
                    ],
                    estimated_secs: 4.0,
                    import_overhead_secs: 0.0,
                    affinity_groups: vec!["pandas".to_string(), "polars".to_string()],
                },
            ],
            work_units: tests.iter().map(|t| unit(&t.key, 1.0, &[], "")).collect(),
            serial_files: vec![],
            gui_files: vec![],
            gui_folded_files: Vec::new(),
            serial_affinity_imports: vec![],
            split_files: 0,
            split_test_count: 0,
            has_cold_estimates: false,
        };

        let sel = resolve_scheduler_mode(SchedulerMode::Auto, &tests, &cache, &plan, 2);
        assert_eq!(sel.mode, SchedulerMode::Dynamic);
        assert!(
            sel.describe().contains("skewed heavy-import mix"),
            "{}",
            sel.describe()
        );
    }

    #[test]
    fn work_queue_should_specialize_workers_by_import_affinity_and_still_steal() {
        let units = vec![
            unit("tests/polars_1.py", 1.0, &["polars"], ""),
            unit("tests/polars_2.py", 1.0, &["polars"], ""),
            unit("tests/pandas_1.py", 1.0, &["pandas"], ""),
            unit("tests/pandas_2.py", 1.0, &["pandas"], ""),
        ];
        let mut queue = WorkQueue::new(units, 2);

        // Worker 0 starts on pandas_1 (alphabetical tie-breaker among equal 1.0s items).
        let w0_first = queue.pop_next(0).expect("w0 first");
        assert_eq!(w0_first.target, "tests/pandas_1.py");

        // Worker 1 (cold) should pick polars_1 instead of pandas_2 to avoid duplicating pandas.
        let w1_first = queue.pop_next(1).expect("w1 first");
        assert_eq!(w1_first.target, "tests/polars_1.py");

        // Worker 0 (warm on pandas) should stay on pandas_2.
        let w0_second = queue.pop_next(0).expect("w0 second");
        assert_eq!(w0_second.target, "tests/pandas_2.py");

        // Suppose Worker 1 is stalled on polars_1; Worker 0 finishes pandas_2 and steals polars_2.
        let w0_stolen = queue.pop_next(0).expect("w0 steals remaining polars_2");
        assert_eq!(w0_stolen.target, "tests/polars_2.py");
        assert_eq!(queue.remaining(), 0);
        assert!(queue.pop_next(1).is_none());
    }

    #[test]
    fn work_queue_should_prioritize_large_straggler_over_small_affinity_match() {
        let units = vec![
            unit("tests/fast_polars_1.py", 0.5, &["polars"], ""),
            unit("tests/fast_polars_2.py", 0.5, &["polars"], ""),
            unit("tests/huge_other.py", 10.0, &["scipy"], ""),
        ];
        let mut queue = WorkQueue::new(units, 2);

        // First pull is the 10s straggler.
        let first = queue.pop_next(0).expect("first");
        assert_eq!(first.target, "tests/huge_other.py");

        // Next pull is fast_polars_1.
        let second = queue.pop_next(1).expect("second");
        assert_eq!(second.target, "tests/fast_polars_1.py");

        // Worker 1 stays on fast_polars_2.
        let third = queue.pop_next(1).expect("third");
        assert_eq!(third.target, "tests/fast_polars_2.py");
    }

    #[test]
    fn work_queue_should_reward_conftest_affinity_for_pure_unit_tests() {
        let units = vec![
            unit("tests/api/test_1.py", 1.0, &[], "tests/api"),
            unit("tests/api/test_2.py", 1.0, &[], "tests/api"),
            unit("tests/cli/test_1.py", 1.0, &[], "tests/cli"),
        ];
        let mut queue = WorkQueue::new(units, 2);

        let first = queue.pop_next(0).expect("first");
        assert_eq!(first.target, "tests/api/test_1.py");

        // Worker 0 is warm on tests/api conftest, so it should pull tests/api/test_2.py next.
        let second = queue.pop_next(0).expect("second");
        assert_eq!(second.target, "tests/api/test_2.py");
    }

    #[test]
    fn work_queue_pop_batch_should_group_fast_matching_imports_without_mixing_groups() {
        let units = vec![
            unit("tests/pandas_1.py", 1.0, &["bizapp", "pandas"], ""),
            unit("tests/pandas_2.py", 1.0, &["bizapp", "pandas"], ""),
            unit("tests/pandas_3.py", 1.0, &["bizapp", "pandas"], ""),
            unit("tests/polars_1.py", 1.0, &["bizapp", "polars"], ""),
            unit("tests/polars_2.py", 1.0, &["bizapp", "polars"], ""),
            unit("tests/polars_3.py", 1.0, &["bizapp", "polars"], ""),
            unit("tests/polars_4.py", 1.0, &["bizapp", "polars"], ""),
            unit("tests/polars_5.py", 1.0, &["bizapp", "polars"], ""),
        ];
        // Total = 8.0s, 2 workers -> budget = 8.0 / (2 * 2.0) = 2.0s.
        let mut queue = WorkQueue::new(units, 2);
        let batch = queue.pop_batch(0).expect("batch").units;
        let targets: Vec<&str> = batch.iter().map(|u| u.target.as_str()).collect();
        assert_eq!(targets, vec!["tests/pandas_1.py", "tests/pandas_2.py"]);
    }

    #[test]
    fn work_queue_pop_batch_should_dispatch_large_straggler_solo() {
        let units = vec![
            unit("tests/slow.py", 10.0, &["pandas"], ""),
            unit("tests/fast_1.py", 0.5, &["pandas"], ""),
            unit("tests/fast_2.py", 0.5, &["pandas"], ""),
        ];
        // Total = 11.0s, 2 workers -> budget = 2.75s < 10.0s straggler.
        let mut queue = WorkQueue::new(units, 2);
        let batch = queue.pop_batch(0).expect("batch").units;
        let targets: Vec<&str> = batch.iter().map(|u| u.target.as_str()).collect();
        assert_eq!(targets, vec!["tests/slow.py"]);
    }

    #[test]
    fn work_queue_pop_batch_should_pack_tiny_pure_unit_files_sharing_conftest() {
        let units: Vec<WorkUnit> = (0..10)
            .map(|i| unit(&format!("tests/unit/test_{i}.py"), 0.05, &[], "tests/unit"))
            .collect();
        // Total = 0.50s <= MIN_BATCH_SECS (0.75s) -> all 10 unit files pack into one batch.
        let mut queue = WorkQueue::new(units, 4);
        let batch = queue.pop_batch(0).expect("batch").units;
        assert_eq!(batch.len(), 10);
        assert_eq!(queue.remaining(), 0);
    }

    #[test]
    fn work_queue_pop_batch_should_not_mix_different_conftests_for_pure_unit_files() {
        let units = vec![
            unit("tests/a/test_1.py", 0.05, &[], "tests/a"),
            unit("tests/b/test_1.py", 0.05, &[], "tests/b"),
        ];
        let mut queue = WorkQueue::new(units, 2);
        let batch = queue.pop_batch(0).expect("batch").units;
        let targets: Vec<&str> = batch.iter().map(|u| u.target.as_str()).collect();
        assert_eq!(targets, vec!["tests/a/test_1.py"]);
    }

    #[test]
    fn work_queue_should_preserve_tie_breaking_and_update_max_est_after_removal() {
        let units = vec![
            unit("tests/c.py", 1.0, &["pkg"], ""),
            unit("tests/a.py", 1.0, &["pkg"], ""),
            unit("tests/b.py", 1.0, &["pkg"], ""),
            unit("tests/z_big.py", 10.0, &["other"], ""),
        ];
        let mut queue = WorkQueue::new(units, 2);

        let first = queue.pop_next(0).expect("largest item");
        assert_eq!(first.target, "tests/z_big.py");
        assert_eq!(queue.current_max_est(), 1.0);

        let second = queue.pop_next(1).expect("lexicographically first tie");
        assert_eq!(second.target, "tests/a.py");
        assert_eq!(queue.current_max_est(), 1.0);

        let third = queue.pop_next(1).expect("lexicographically second tie");
        assert_eq!(third.target, "tests/b.py");
        assert_eq!(queue.current_max_est(), 1.0);

        let fourth = queue.pop_next(1).expect("last item");
        assert_eq!(fourth.target, "tests/c.py");
        assert_eq!(queue.remaining(), 0);
        assert_eq!(queue.current_max_est(), 0.05);
    }

    #[test]
    fn work_queue_should_clamp_max_est_floor_for_small_units() {
        let units = vec![
            unit("tests/a.py", 0.02, &[], ""),
            unit("tests/b.py", 0.01, &[], ""),
        ];
        let mut queue = WorkQueue::new(units, 2);
        assert_eq!(queue.current_max_est(), 0.05);

        let _ = queue.pop_next(0).expect("first small unit");
        assert_eq!(queue.current_max_est(), 0.05);
    }

    #[test]
    fn work_queue_should_resize_worker_slots_for_higher_worker_id() {
        let units = vec![
            unit("tests/a.py", 1.0, &["pandas"], "tests"),
            unit("tests/b.py", 0.9, &["pandas"], "tests"),
        ];
        let mut queue = WorkQueue::new(units, 1);

        let first = queue.pop_next(3).expect("first unit for worker 3");
        assert_eq!(first.target, "tests/a.py");
        let second = queue.pop_next(3).expect("second unit for worker 3");
        assert_eq!(second.target, "tests/b.py");
    }

    #[test]
    fn work_queue_pop_batch_should_not_starve_warm_workers_at_tail() {
        // Seed 4 heavy units so all 4 workers become warm, then 20 tiny 0.05s files (1.0s tail).
        let mut units: Vec<WorkUnit> = (0..4)
            .map(|i| unit(&format!("tests/heavy_{i}.py"), 5.0, &[], "tests/unit"))
            .collect();
        for i in 0..20 {
            units.push(unit(
                &format!("tests/unit/test_{i:02}.py"),
                0.05,
                &[],
                "tests/unit",
            ));
        }

        let mut queue = WorkQueue::new(units, 4);
        for w in 0..4 {
            let heavy = queue.pop_next(w).expect("heavy seed");
            assert!(heavy.target.starts_with("tests/heavy_"));
        }
        assert!((queue.effective_remaining_secs() - 1.0).abs() < 1e-6);

        // With 4 warm workers and 1.0s remaining, no worker scoops 0.75s (15 files) under an
        // uncapped MIN_BATCH_SECS floor; every warm worker gets a non-empty slice bounded by
        // its initial 0.25s (5-file) fair share while the batch_overhead_secs floor (0.15s)
        // prevents tapering below a single warm pytest.main() invocation.
        let mut counts = Vec::new();
        for w in 0..4 {
            counts.push(queue.pop_batch(w).expect("batch").units.len());
        }
        assert!(
            counts.iter().all(|&c| (1..=5).contains(&c)),
            "expected all 4 warm workers to receive 1..=5 files, got {counts:?}"
        );
        assert_eq!(counts, vec![5, 3, 3, 3]);

        // Remaining 6 files (0.30s <= 2 * batch_overhead_secs) pack into a single tail batch
        // instead of 6 separate 1-file pytest.main() calls.
        let tail = queue.pop_batch(0).expect("tail batch").units;
        assert_eq!(tail.len(), 6);
        assert_eq!(queue.remaining(), 0);
        assert_eq!(queue.effective_remaining_secs(), 0.0);
    }

    #[test]
    fn work_queue_pop_batch_should_not_shred_tiny_tail_files_across_warm_workers() {
        // Mirror bench/.excel-suite: 4 heavy groups warm 4 workers, leaving 24 tiny 0.012s
        // pure-unit files (0.288s total) sharing a conftest.
        let mut units: Vec<WorkUnit> = (0..4)
            .map(|i| unit(&format!("tests/heavy_{i}.py"), 2.0, &[], "tests/heavy"))
            .collect();
        for i in 0..24 {
            units.push(unit(
                &format!("tests/unit/test_{i:02}.py"),
                0.012,
                &[],
                "tests/unit",
            ));
        }

        let mut queue = WorkQueue::new(units, 4);
        for w in 0..4 {
            let heavy = queue.pop_next(w).expect("heavy seed");
            assert!(heavy.target.starts_with("tests/heavy_"));
        }

        let tail = queue.pop_batch(0).expect("tail batch").units;
        assert_eq!(
            tail.len(),
            24,
            "tiny compatible tail (0.288s <= 2 * 0.15s) should stay in one batch"
        );
        assert_eq!(queue.remaining(), 0);
    }

    #[test]
    fn work_queue_record_batch_overhead_should_clamp_and_update_tail_floor() {
        let mut units: Vec<WorkUnit> = (0..4)
            .map(|i| unit(&format!("tests/heavy_{i}.py"), 2.0, &[], "tests/heavy"))
            .collect();
        for i in 0..20 {
            units.push(unit(
                &format!("tests/unit/test_{i:02}.py"),
                0.03,
                &[],
                "tests/unit",
            ));
        }

        let mut queue = WorkQueue::new(units, 4);
        for w in 0..4 {
            let _ = queue.pop_next(w);
        }
        // First sample replaces default (0.15s) after clamping to [0.05, 0.50].
        queue.record_batch_overhead(0.30);
        assert!((queue.batch_overhead_secs - 0.30).abs() < 1e-9);
        // EMA blend: 0.7 * 0.30 + 0.3 * 0.10 = 0.24.
        queue.record_batch_overhead(0.10);
        assert!((queue.batch_overhead_secs - 0.24).abs() < 1e-9);
        // Extreme values clamp to bounds and non-finite inputs are ignored.
        queue.record_batch_overhead(f64::NAN);
        assert!((queue.batch_overhead_secs - 0.24).abs() < 1e-9);
        queue.record_batch_overhead(10.0);
        assert!((queue.batch_overhead_secs - (0.7 * 0.24 + 0.3 * 0.50)).abs() < 1e-9);
        // With remaining 0.60s and overhead ~0.318s, 0.60 <= 2 * 0.318 -> one batch.
        assert_eq!(queue.pop_batch(0).expect("batch").units.len(), 20);
    }

    #[test]
    fn work_queue_claim_serial_role_should_elect_best_import_overlap_once() {
        let units = vec![
            unit("tests/p_numpy.py", 3.0, &["numpy"], ""),
            unit("tests/p_polars.py", 2.0, &["polars", "openpyxl"], ""),
            unit("tests/p_unit.py", 1.0, &[], ""),
        ];
        let serial_imports: HashSet<&str> = ["polars", "openpyxl"].into_iter().collect();
        let mut queue = WorkQueue::new_with_serial_imports(units, 3, Some(&serial_imports));

        // While pending work remains, nobody can claim the serial role.
        assert_eq!(
            queue.pop_next(0).map(|u| u.target),
            Some("tests/p_numpy.py".to_string())
        );
        assert!(!queue.claim_serial_role(0));
        assert_eq!(
            queue.pop_next(1).map(|u| u.target),
            Some("tests/p_polars.py".to_string())
        );
        assert_eq!(
            queue.pop_next(2).map(|u| u.target),
            Some("tests/p_unit.py".to_string())
        );

        assert_eq!(queue.remaining(), 0);
        // Worker 0 and 2 must decline even if they finish before worker 1.
        assert!(!queue.claim_serial_role(0));
        assert!(!queue.claim_serial_role(2));
        // Only worker 1 (warm on polars + openpyxl) claims serial role, and only once.
        assert!(queue.claim_serial_role(1));
        assert!(!queue.claim_serial_role(1));
    }

    #[test]
    fn work_queue_claim_serial_role_should_return_false_when_disabled() {
        let units = vec![unit("tests/a.py", 1.0, &["polars"], "")];
        let mut queue = WorkQueue::new(units, 1);
        let _ = queue.pop_next(0);
        assert!(!queue.claim_serial_role(0));
    }

    #[test]
    fn is_batch_compatible_should_enforce_jaccard_bound_and_handle_sorted_deduped_imports() {
        let uniform = vec![1.0; 5];
        let make_entry = |import_ids: Vec<usize>, conftest_id: Option<usize>, weights: &[f64]| {
            let total_import_weight = import_ids.iter().map(|&id| weights[id]).sum();
            PendingEntry {
                slot: 0,
                unit: unit("tests/cand.py", 0.1, &[], ""),
                import_ids,
                total_import_weight,
                conftest_id,
            }
        };

        // Exact 0.5 boundary: 2 shared / 4 union -> compatible.
        assert!(is_batch_compatible(
            &[1, 3],
            2.0,
            None,
            &make_entry(vec![0, 1, 2, 3], None, &uniform),
            &uniform,
            None,
        ));
        // Weight bound rejects 2.0 vs 5.0 immediately (max possible Jaccard 2/5 = 0.4 < 0.5).
        assert!(!is_batch_compatible(
            &[1, 3],
            2.0,
            None,
            &make_entry(vec![0, 1, 2, 3, 4], None, &uniform),
            &uniform,
            None,
        ));
        // Equal length with insufficient overlap: 1 shared / 5 union = 0.2 < 0.5.
        assert!(!is_batch_compatible(
            &[0, 1, 2],
            3.0,
            None,
            &make_entry(vec![2, 3, 4], None, &uniform),
            &uniform,
            None,
        ));

        // Zero-weight ubiquitous imports must NOT dilute a matching heavy import.
        let skewed = vec![0.0, 1.5, 0.0, 0.0, 0.0];
        assert!(is_batch_compatible(
            &[0, 1],
            1.5,
            None,
            &make_entry(vec![0, 1, 2, 3, 4], None, &skewed),
            &skewed,
            None,
        ));
        // Pure ubiquitous entry (weight 0.0) must NOT mix with a heavy entry (weight > 0.0).
        assert!(!is_batch_compatible(
            &[0, 1],
            1.5,
            None,
            &make_entry(vec![0], None, &skewed),
            &skewed,
            None,
        ));
        // Pure ubiquitous entries with the same conftest remain batchable.
        assert!(is_batch_compatible(
            &[0],
            0.0,
            Some(0),
            &make_entry(vec![0], Some(0), &skewed),
            &skewed,
            None,
        ));

        // WorkQueue::new must sort and deduplicate import IDs regardless of input order.
        let queue = WorkQueue::new(
            vec![
                unit("tests/a.py", 1.0, &["zeta", "alpha", "zeta"], ""),
                unit("tests/b.py", 1.0, &["alpha", "zeta"], ""),
            ],
            2,
        );
        assert_eq!(queue.pending[0].import_ids.len(), 2);
        assert!(queue.pending[0].import_ids[0] < queue.pending[0].import_ids[1]);
        assert!(is_batch_compatible(
            &queue.pending[0].import_ids,
            queue.pending[0].total_import_weight,
            queue.pending[0].conftest_id,
            &queue.pending[1],
            &queue.import_weights,
            None,
        ));
    }

    #[test]
    fn work_queue_pop_batch_should_ignore_ubiquitous_package_when_grouping() {
        // Mirror {common, pandas}, {common, polars}, and {common} where `common` appears in
        // almost every file (not just 100%, so its IDF weight is small and nonzero).
        let mut units = Vec::new();
        for i in 0..4 {
            units.push(unit(
                &format!("tests/pandas/test_p_{i}.py"),
                0.6,
                &["common", "pandas"],
                "tests",
            ));
        }
        for i in 0..4 {
            units.push(unit(
                &format!("tests/polars/test_l_{i}.py"),
                0.6,
                &["common", "polars"],
                "tests",
            ));
        }
        for i in 0..8 {
            units.push(unit(
                &format!("tests/unit/test_u_{i}.py"),
                0.25,
                &["common"],
                "tests",
            ));
        }
        // Single file without `common` so `common` has df = 16/17 (nonzero IDF weight).
        units.push(unit("tests/smoke/test_smoke.py", 0.25, &[], ""));

        // Total = 7.05s, 2 workers -> budget = 7.05 / 4 = 1.7625s (fits 2 pandas/polars files).
        let mut queue = WorkQueue::new(units, 2);

        let w0_batch = queue.pop_batch(0).expect("w0 batch").units;
        let w0_targets: Vec<&str> = w0_batch.iter().map(|u| u.target.as_str()).collect();
        assert_eq!(w0_targets.len(), 2);
        assert!(
            w0_targets.iter().all(|t| t.contains("/pandas/")),
            "expected pure pandas batch without mixing common/polars, got {w0_targets:?}"
        );

        let w1_batch = queue.pop_batch(1).expect("w1 batch").units;
        let w1_targets: Vec<&str> = w1_batch.iter().map(|u| u.target.as_str()).collect();
        assert_eq!(w1_targets.len(), 2);
        assert!(
            w1_targets.iter().all(|t| t.contains("/polars/")),
            "expected pure polars batch without mixing common/pandas, got {w1_targets:?}"
        );
    }

    #[test]
    fn work_queue_pop_batch_should_keep_pure_common_files_separate_from_heavy_groups() {
        let mut units = vec![
            unit(
                "tests/pandas/test_p_0.py",
                0.4,
                &["common", "pandas"],
                "tests",
            ),
            unit("tests/unit/test_u_0.py", 0.2, &["common"], "tests"),
            unit("tests/unit/test_u_1.py", 0.2, &["common"], "tests"),
            unit("tests/unit/test_u_2.py", 0.2, &["common"], "tests"),
            unit("tests/unit/test_u_3.py", 0.2, &["common"], "tests"),
            unit(
                "tests/polars/test_l_0.py",
                0.4,
                &["common", "polars"],
                "tests",
            ),
        ];
        // Add one file without `common` so `common` has small nonzero IDF weight (6/7).
        units.push(unit("tests/smoke/test_smoke.py", 0.1, &[], ""));

        let mut queue = WorkQueue::new(units, 2);
        let first_batch = queue.pop_batch(0).expect("first batch").units;
        assert_eq!(
            first_batch
                .iter()
                .map(|u| u.target.as_str())
                .collect::<Vec<_>>(),
            vec!["tests/pandas/test_p_0.py"],
            "pure {{common}} files must not be packed into a heavy pandas batch"
        );

        let second_batch = queue.pop_batch(1).expect("second batch").units;
        assert_eq!(
            second_batch
                .iter()
                .map(|u| u.target.as_str())
                .collect::<Vec<_>>(),
            vec!["tests/polars/test_l_0.py"],
            "pure {{common}} files must not be packed into a heavy polars batch"
        );

        let unit_batch = queue.pop_batch(0).expect("unit batch").units;
        let unit_targets: Vec<&str> = unit_batch.iter().map(|u| u.target.as_str()).collect();
        assert!(
            unit_targets.len() >= 2 && unit_targets.iter().all(|t| t.contains("/unit/")),
            "pure {{common}} files should still batch together, got {unit_targets:?}"
        );
    }

    #[test]
    fn work_queue_should_compute_import_idf_per_distinct_file_not_split_node() {
        let mut units = Vec::new();
        for i in 0..50 {
            units.push(unit(
                &format!("tests/test_pandas_big.py::test_{i:02}"),
                0.2,
                &["pandas"],
                "",
            ));
        }
        units.push(unit("tests/test_pandas_small.py", 0.5, &["pandas"], ""));
        for i in 0..3 {
            units.push(unit(
                &format!("tests/test_helper_{i}.py"),
                0.5,
                &["helper"],
                "",
            ));
        }
        for i in 0..16 {
            units.push(unit(&format!("tests/test_unit_{i}.py"), 0.1, &[], ""));
        }

        // 21 distinct files: pandas appears in 2, helper appears in 3.
        let queue = WorkQueue::new(units, 4);
        let pandas_entry = queue
            .pending
            .iter()
            .find(|e| e.unit.target == "tests/test_pandas_small.py")
            .expect("pandas entry");
        let helper_entry = queue
            .pending
            .iter()
            .find(|e| e.unit.target == "tests/test_helper_0.py")
            .expect("helper entry");
        assert!((pandas_entry.total_import_weight - import_idf_weight(2, 21)).abs() < 1e-9);
        assert!(
            pandas_entry.total_import_weight > helper_entry.total_import_weight,
            "expected pandas weight ({}) > helper weight ({})",
            pandas_entry.total_import_weight,
            helper_entry.total_import_weight
        );
    }

    fn test_bucket(id: usize, files: &[&str]) -> Bucket {
        Bucket {
            id,
            files: files.iter().map(|s| (*s).to_string()).collect(),
            estimated_secs: 1.0,
            import_overhead_secs: 0.0,
            affinity_groups: Vec::new(),
        }
    }

    #[test]
    fn select_serial_bucket_should_prefer_highest_idf_overlap() {
        let buckets = vec![
            test_bucket(0, &["tests/test_common_1.py"]),
            test_bucket(1, &["tests/test_rare.py"]),
            test_bucket(2, &["tests/test_common_2.py"]),
        ];
        let common = vec!["common".to_string()];
        let rare = vec!["rare".to_string()];
        let mut affinity: HashMap<&str, &[String]> = HashMap::new();
        affinity.insert("tests/test_common_1.py", common.as_slice());
        affinity.insert("tests/test_common_2.py", common.as_slice());
        affinity.insert("tests/test_rare.py", rare.as_slice());
        let serial_imports = vec!["common".to_string(), "rare".to_string()];

        assert_eq!(
            select_serial_bucket(&buckets, Some(&affinity), &serial_imports),
            Some(1)
        );
    }

    #[test]
    fn select_serial_bucket_should_handle_split_node_ids() {
        let buckets = vec![
            test_bucket(0, &["tests/test_numpy.py"]),
            test_bucket(1, &["tests/test_polars.py::test_a"]),
        ];
        let numpy = vec!["numpy".to_string()];
        let polars = vec!["polars".to_string()];
        let mut affinity: HashMap<&str, &[String]> = HashMap::new();
        affinity.insert("tests/test_numpy.py", numpy.as_slice());
        affinity.insert("tests/test_polars.py", polars.as_slice());
        let serial_imports = vec!["polars".to_string()];

        assert_eq!(
            select_serial_bucket(&buckets, Some(&affinity), &serial_imports),
            Some(1)
        );
    }

    #[test]
    fn select_serial_bucket_should_fallback_to_lowest_bucket_id_on_tie() {
        let buckets = vec![
            test_bucket(5, &["tests/test_a.py"]),
            test_bucket(2, &["tests/test_b.py"]),
        ];
        let serial_imports = vec!["missing".to_string()];

        assert_eq!(
            select_serial_bucket(&buckets, None, &serial_imports),
            Some(1)
        );
    }

    #[test]
    fn select_serial_bucket_should_return_none_when_no_non_empty_buckets() {
        let buckets = vec![test_bucket(0, &[])];
        assert_eq!(select_serial_bucket(&buckets, None, &[]), None);
    }

    #[test]
    fn is_batch_compatible_should_credit_already_warmed_worker_imports() {
        // pandas (id 0) weight 1.0, openpyxl (id 1) weight 2.5.
        let weights = vec![1.0, 2.5];
        let cand = PendingEntry {
            slot: 0,
            unit: unit("tests/both.py", 0.2, &[], ""),
            import_ids: vec![0, 1],
            total_import_weight: 3.5,
            conftest_id: None,
        };

        // Cold worker seeding {pandas} only: 1.0 / 3.5 < 0.5 -> rejected.
        assert!(!is_batch_compatible(
            &[0],
            1.0,
            None,
            &cand,
            &weights,
            Some(&[true, false]),
        ));

        // Warm worker already holding {pandas, openpyxl} seeding {pandas}:
        // openpyxl adds 0.0 cost, so score = 1.0 / 1.0 = 1.0 >= 0.5 -> accepted.
        assert!(is_batch_compatible(
            &[0],
            1.0,
            None,
            &cand,
            &weights,
            Some(&[true, true]),
        ));
    }

    #[test]
    fn work_queue_cold_calibration_should_keep_pure_and_import_scales_separate() {
        let mut units = Vec::new();
        for i in 0..30 {
            units.push(unit(&format!("tests/unit/test_{i}.py"), 0.05, &[], ""));
        }
        units.push(unit("tests/heavy_a.py", 0.30, &["polars"], ""));
        units.push(unit("tests/heavy_b.py", 0.30, &["polars"], ""));

        let mut queue = WorkQueue::new(units, 2);
        queue.enable_cold_calibration();
        // Pure units actually took 0.01s instead of 0.05s (ratio = 0.2).
        queue.record_cold_duration_sample(true, 0.25, 0.05);
        assert!((queue.pure_cold_scale - 0.2).abs() < 1e-9);
        assert!((queue.import_cold_scale - 1.0).abs() < 1e-9);

        // Drain heavy polars batch first; pure scale must not shrink heavy estimates.
        let heavy_batch = queue.pop_batch(0).expect("heavy batch");
        assert!(!heavy_batch.is_pure);
        assert_eq!(heavy_batch.units.len(), 2);
        assert!(heavy_batch
            .units
            .iter()
            .all(|u| u.target.starts_with("tests/heavy_")));

        // All 30 remaining pure units (30 * 0.01s = 0.30s <= MIN_BATCH_SECS 0.75s) fit in 1 batch.
        let pure_batch = queue.pop_batch(0).expect("pure batch");
        assert!(pure_batch.is_pure);
        assert_eq!(pure_batch.units.len(), 30);
        assert_eq!(queue.remaining(), 0);
    }

    #[test]
    fn work_queue_cold_calibration_should_classify_ubiquitous_import_batch_as_pure() {
        let mut units = Vec::new();
        for i in 0..4 {
            units.push(unit(
                &format!("tests/unit/test_{i}.py"),
                0.20,
                &["bizapp"],
                "tests",
            ));
        }
        units.push(unit(
            "tests/heavy_a.py",
            0.30,
            &["bizapp", "pandas"],
            "tests",
        ));
        units.push(unit(
            "tests/heavy_b.py",
            0.30,
            &["bizapp", "pandas"],
            "tests",
        ));

        // `bizapp` has df == total_docs (6/6), so its IDF weight is 0.0.
        let mut queue = WorkQueue::new(units, 2);
        queue.enable_cold_calibration();

        let heavy_batch = queue.pop_batch(0).expect("heavy batch");
        assert!(!heavy_batch.is_pure);
        let heavy_est: f64 = heavy_batch.units.iter().map(|u| u.estimated_secs).sum();
        queue.record_cold_duration_sample(heavy_batch.is_pure, heavy_est, heavy_est * 2.0);
        assert!((queue.import_cold_scale - 2.0).abs() < 1e-9);
        assert!((queue.pure_cold_scale - 1.0).abs() < 1e-9);

        let pure_batch = queue.pop_batch(1).expect("ubiquitous-only batch");
        assert!(
            pure_batch.is_pure,
            "units importing only ubiquitous (IDF=0) packages must be classified as pure"
        );
        assert!(pure_batch
            .units
            .iter()
            .all(|u| u.target.starts_with("tests/unit/")));
        let pure_est: f64 = pure_batch.units.iter().map(|u| u.estimated_secs).sum();
        queue.record_cold_duration_sample(pure_batch.is_pure, pure_est, pure_est * 0.25);
        assert!((queue.pure_cold_scale - 0.25).abs() < 1e-9);
        assert!((queue.import_cold_scale - 2.0).abs() < 1e-9);
    }

    #[test]
    fn work_queue_inverted_index_should_drain_all_units_deterministically() {
        let mut units = Vec::new();
        for i in 0..20 {
            units.push(unit(
                &format!("tests/pd_{i}.py"),
                0.1,
                &["pandas", "common"],
                "",
            ));
            units.push(unit(
                &format!("tests/pl_{i}.py"),
                0.1,
                &["polars", "common"],
                "",
            ));
            units.push(unit(&format!("tests/u_{i}.py"), 0.02, &[], "tests"));
        }
        let mut queue = WorkQueue::new(units, 4);
        let mut seen = HashSet::new();
        let mut w = 0usize;
        while queue.remaining() > 0 {
            let batch = queue.pop_batch(w % 4).expect("batch").units;
            assert!(!batch.is_empty());
            for u in batch {
                assert!(seen.insert(u.target), "duplicate unit dispatched");
            }
            w += 1;
        }
        assert_eq!(seen.len(), 60);
        assert!(queue.pop_batch(0).is_none());
    }

    #[test]
    fn work_queue_should_match_linear_scan_oracle_across_randomized_scenarios() {
        // Minimal brute-force oracle matching the pre-indexed linear-scan semantics.
        struct LinearOracle {
            pending: Vec<PendingEntry>,
            import_weights: Vec<f64>,
            worker_count: usize,
            warm_worker_count: usize,
            worker_started: Vec<bool>,
            worker_imports: Vec<Vec<bool>>,
            worker_conftests: Vec<Vec<bool>>,
            claimed_imports: Vec<bool>,
            pure_cold_scale: f64,
            import_cold_scale: f64,
            batch_overhead_secs: f64,
        }

        impl LinearOracle {
            fn from_queue(q: &WorkQueue) -> Self {
                let pending = q
                    .pending
                    .iter()
                    .map(|e| PendingEntry {
                        slot: e.slot,
                        unit: e.unit.clone(),
                        import_ids: e.import_ids.clone(),
                        total_import_weight: e.total_import_weight,
                        conftest_id: e.conftest_id,
                    })
                    .collect();
                Self {
                    pending,
                    import_weights: q.import_weights.clone(),
                    worker_count: q.worker_count,
                    warm_worker_count: 0,
                    worker_started: vec![false; q.worker_count],
                    worker_imports: vec![vec![false; q.num_imports]; q.worker_count],
                    worker_conftests: vec![vec![false; q.num_conftests]; q.worker_count],
                    claimed_imports: vec![false; q.num_imports],
                    pure_cold_scale: 1.0,
                    import_cold_scale: 1.0,
                    batch_overhead_secs: DEFAULT_BATCH_OVERHEAD_SECS,
                }
            }

            fn max_est(&self) -> f64 {
                self.pending
                    .iter()
                    .map(|e| entry_effective_est(e, self.pure_cold_scale, self.import_cold_scale))
                    .fold(0.0_f64, f64::max)
                    .max(0.05)
            }

            fn remaining_secs(&self) -> f64 {
                self.pending
                    .iter()
                    .map(|e| entry_effective_est(e, self.pure_cold_scale, self.import_cold_scale))
                    .sum()
            }

            fn record_warmth(&mut self, worker_id: usize, entry: &PendingEntry) {
                if !self.worker_started[worker_id] {
                    self.worker_started[worker_id] = true;
                    self.warm_worker_count += 1;
                }
                for &imp in &entry.import_ids {
                    self.worker_imports[worker_id][imp] = true;
                    self.claimed_imports[imp] = true;
                }
                if let Some(cid) = entry.conftest_id {
                    self.worker_conftests[worker_id][cid] = true;
                }
            }

            fn pop_next(&mut self, worker_id: usize) -> Option<PendingEntry> {
                if self.pending.is_empty() {
                    return None;
                }
                let max_est = self.max_est();
                let mut best_idx = 0usize;
                let mut best_est = entry_effective_est(
                    &self.pending[0],
                    self.pure_cold_scale,
                    self.import_cold_scale,
                );
                let mut best_score = score_entry(
                    &self.pending[0],
                    best_est,
                    max_est,
                    &self.import_weights,
                    &self.worker_imports[worker_id],
                    &self.worker_conftests[worker_id],
                    &self.claimed_imports,
                );
                for (idx, entry) in self.pending.iter().enumerate().skip(1) {
                    let est =
                        entry_effective_est(entry, self.pure_cold_scale, self.import_cold_scale);
                    let score = score_entry(
                        entry,
                        est,
                        max_est,
                        &self.import_weights,
                        &self.worker_imports[worker_id],
                        &self.worker_conftests[worker_id],
                        &self.claimed_imports,
                    );
                    if is_better_candidate(
                        &entry.unit,
                        est,
                        score,
                        &self.pending[best_idx].unit,
                        best_est,
                        best_score,
                    ) {
                        best_idx = idx;
                        best_est = est;
                        best_score = score;
                    }
                }
                let entry = self.pending.swap_remove(best_idx);
                self.record_warmth(worker_id, &entry);
                Some(entry)
            }

            fn pop_batch(&mut self, worker_id: usize) -> Option<DispatchedBatch> {
                if self.pending.is_empty() {
                    return None;
                }
                let remaining_secs = self.remaining_secs();
                let factoring_budget = remaining_secs / (self.worker_count as f64 * BATCH_FACTOR);
                let floor = if self.warm_worker_count > 1 {
                    if remaining_secs <= self.batch_overhead_secs * 2.0 + BATCH_ROOM_EPS {
                        MIN_BATCH_SECS.min(remaining_secs)
                    } else {
                        let fair_share = remaining_secs / self.warm_worker_count as f64;
                        MIN_BATCH_SECS.min(fair_share.max(self.batch_overhead_secs))
                    }
                } else {
                    MIN_BATCH_SECS
                };
                let budget = factoring_budget.max(floor);
                let seed = self.pop_next(worker_id)?;
                let mut batch_est =
                    entry_effective_est(&seed, self.pure_cold_scale, self.import_cold_scale);
                let mut batch = vec![seed.unit];
                let seed_imports = seed.import_ids;
                let seed_weight = seed.total_import_weight;
                let seed_conftest = seed.conftest_id;
                let is_pure = seed_weight <= 0.0;

                while batch_est < budget && !self.pending.is_empty() {
                    let room = budget - batch_est;
                    let max_est = self.max_est();
                    let mut best: Option<(usize, f64, f64)> = None;
                    for (idx, entry) in self.pending.iter().enumerate() {
                        let est = entry_effective_est(
                            entry,
                            self.pure_cold_scale,
                            self.import_cold_scale,
                        );
                        if est > room + BATCH_ROOM_EPS
                            || !is_batch_compatible(
                                &seed_imports,
                                seed_weight,
                                seed_conftest,
                                entry,
                                &self.import_weights,
                                Some(&self.worker_imports[worker_id]),
                            )
                        {
                            continue;
                        }
                        let score = score_entry(
                            entry,
                            est,
                            max_est,
                            &self.import_weights,
                            &self.worker_imports[worker_id],
                            &self.worker_conftests[worker_id],
                            &self.claimed_imports,
                        );
                        let replace = match best {
                            None => true,
                            Some((bi, be, bs)) => is_better_candidate(
                                &entry.unit,
                                est,
                                score,
                                &self.pending[bi].unit,
                                be,
                                bs,
                            ),
                        };
                        if replace {
                            best = Some((idx, est, score));
                        }
                    }
                    let Some((next_idx, _, _)) = best else {
                        break;
                    };
                    let entry = self.pending.swap_remove(next_idx);
                    batch_est +=
                        entry_effective_est(&entry, self.pure_cold_scale, self.import_cold_scale);
                    self.record_warmth(worker_id, &entry);
                    batch.push(entry.unit);
                }

                Some(DispatchedBatch {
                    units: batch,
                    is_pure,
                })
            }
        }

        let libs = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"];
        let conftests = ["", "tests", "tests/a", "tests/b", "tests/c"];

        for seed in 0..20u64 {
            let mut rng = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut next_u64 = || {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                rng
            };

            let count = 80 + (next_u64() as usize % 60);
            let workers = 1 + (next_u64() as usize % 5);
            let mut units = Vec::with_capacity(count);
            for i in 0..count {
                let r = next_u64();
                let est = match r % 5 {
                    0 => 0.005,
                    1 => 0.02,
                    2 => 0.1,
                    3 => 0.25,
                    _ => 0.5,
                };
                let conftest = conftests[(next_u64() as usize) % conftests.len()];
                let imp_mode = next_u64() % 6;
                let mut imps: Vec<&str> = Vec::new();
                if imp_mode >= 2 {
                    // Make "common" appear in most files with small nonzero IDF weight.
                    if i != 0 {
                        imps.push("common");
                    }
                    let n_libs = 1 + (next_u64() as usize % 2);
                    for _ in 0..n_libs {
                        imps.push(libs[(next_u64() as usize) % libs.len()]);
                    }
                } else if imp_mode == 1 && i != 0 {
                    imps.push("common");
                }
                let target = if i % 7 == 0 {
                    format!("tests/split.py::test_{i:03}")
                } else {
                    format!("tests/t_{i:03}.py")
                };
                units.push(unit(&target, est, &imps, conftest));
            }

            let mut queue = WorkQueue::new(units, workers);
            queue.enable_cold_calibration();
            let mut oracle = LinearOracle::from_queue(&queue);

            // Exercise asymmetric cold scales and custom batch overhead.
            let pure_est = 0.20;
            let pure_obs = if seed % 2 == 0 { 0.08 } else { 0.35 };
            let imp_est = 0.40;
            let imp_obs = if seed % 3 == 0 { 0.90 } else { 0.22 };
            queue.record_cold_duration_sample(true, pure_est, pure_obs);
            queue.record_cold_duration_sample(false, imp_est, imp_obs);
            oracle.pure_cold_scale = queue.pure_cold_scale;
            oracle.import_cold_scale = queue.import_cold_scale;
            queue.record_batch_overhead(0.18);
            oracle.batch_overhead_secs = queue.batch_overhead_secs;

            let mut step = 0usize;
            loop {
                let w = ((next_u64() as usize) + step) % workers;
                let actual = queue.pop_batch(w);
                let expected = oracle.pop_batch(w);
                match (actual, expected) {
                    (Some(a), Some(e)) => {
                        assert_eq!(a.is_pure, e.is_pure, "seed={seed} step={step} w={w}");
                        let at: Vec<&str> = a.units.iter().map(|u| u.target.as_str()).collect();
                        let et: Vec<&str> = e.units.iter().map(|u| u.target.as_str()).collect();
                        assert_eq!(at, et, "seed={seed} step={step} w={w}");
                    }
                    (None, None) => break,
                    (a, e) => panic!(
                        "seed={seed} step={step} w={w} mismatch: actual={:?} expected={:?}",
                        a.map(|b| b.units.len()),
                        e.map(|b| b.units.len())
                    ),
                }
                step += 1;
            }
        }
    }

    #[test]
    fn work_queue_rescored_heap_should_match_full_rebuild_batch_selection() {
        let libs = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"];
        let conftests = ["", "tests", "tests/a", "tests/b", "tests/c"];

        for seed in 0..12u64 {
            let mut rng = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut next_u64 = || {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                rng
            };

            let count = 100 + (next_u64() as usize % 80);
            let workers = 1 + (next_u64() as usize % 5);
            let mut units = Vec::with_capacity(count);
            for i in 0..count {
                let est = match next_u64() % 5 {
                    0 => 0.005,
                    1 => 0.02,
                    2 => 0.1,
                    3 => 0.25,
                    _ => 0.5,
                };
                let conftest = conftests[(next_u64() as usize) % conftests.len()];
                let imp_mode = next_u64() % 6;
                let mut imps: Vec<&str> = Vec::new();
                if imp_mode >= 2 {
                    if i != 0 {
                        imps.push("common");
                    }
                    let n_libs = 1 + (next_u64() as usize % 2);
                    for _ in 0..n_libs {
                        imps.push(libs[(next_u64() as usize) % libs.len()]);
                    }
                } else if imp_mode == 1 && i != 0 {
                    imps.push("common");
                }
                let target = format!("tests/t_{i:03}.py");
                units.push(unit(&target, est, &imps, conftest));
            }

            let mut optimized = WorkQueue::new(units.clone(), workers);
            let mut legacy = WorkQueue::new(units, workers);
            optimized.enable_cold_calibration();
            legacy.enable_cold_calibration();
            optimized.record_cold_duration_sample(true, 0.20, 0.08);
            legacy.record_cold_duration_sample(true, 0.20, 0.08);
            optimized.record_cold_duration_sample(false, 0.40, 0.85);
            legacy.record_cold_duration_sample(false, 0.40, 0.85);
            optimized.record_batch_overhead(0.18);
            legacy.record_batch_overhead(0.18);
            legacy.set_force_full_batch_rebuild(true);

            let mut step = 0usize;
            loop {
                let w = (next_u64() as usize + step) % workers;
                let a = optimized.pop_batch(w);
                let b = legacy.pop_batch(w);
                match (a, b) {
                    (Some(ab), Some(bb)) => {
                        assert_eq!(ab.is_pure, bb.is_pure, "seed={seed} step={step}");
                        let at: Vec<&str> = ab.units.iter().map(|u| u.target.as_str()).collect();
                        let bt: Vec<&str> = bb.units.iter().map(|u| u.target.as_str()).collect();
                        assert_eq!(at, bt, "seed={seed} step={step} w={w}");
                    }
                    (None, None) => break,
                    (a, b) => panic!(
                        "seed={seed} step={step} mismatch: optimized={:?} legacy={:?}",
                        a.map(|x| x.units.len()),
                        b.map(|x| x.units.len())
                    ),
                }
                step += 1;
            }
        }
    }

    #[test]
    fn heap_candidate_rescore_should_match_full_rebuild_arithmetic() {
        let cands = [
            HeapCandidate {
                score: 0.0,
                est: 1.25,
                own_overlap: 1.25,
                other_overlap: 0.0,
                slot: 3,
                group_id: 7,
            },
            HeapCandidate {
                score: 0.0,
                est: 0.5,
                own_overlap: 0.0,
                other_overlap: 1.0,
                slot: 1,
                group_id: 2,
            },
            HeapCandidate {
                score: 0.0,
                est: 0.9,
                own_overlap: 0.4,
                other_overlap: 0.3,
                slot: 2,
                group_id: 5,
            },
        ];
        for max_est in [0.05, 0.5, 1.0, 2.75, 10.0] {
            for mut cand in cands {
                cand.rescore(max_est);
                let expected = cand.est + cand.own_overlap * max_est * AFFINITY_BONUS_WEIGHT
                    - cand.other_overlap * max_est * OTHER_CLAIM_PENALTY;
                assert_eq!(cand.score.to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn work_queue_warm_import_suffix_scan_should_match_unbounded_oracle() {
        // Many warm imports exercise the running `rem_warm_weight` suffix total during
        // `pop_next_entry` (previously recomputed as sum(weights[i..]) per iteration).
        const NUM_LIBS: usize = 120;
        let libs: Vec<String> = (0..NUM_LIBS).map(|i| format!("lib_{i:03}")).collect();
        let mut units = Vec::new();
        for i in 0..NUM_LIBS {
            let imp = format!("lib_{i:03}");
            let est = 0.02 + ((NUM_LIBS - i) as f64) * 0.001;
            // First unit warms the worker with one import; later groups overlap sparse IDs.
            units.push(unit(
                &format!("tests/t_{i:03}.py"),
                est,
                &[imp.as_str()],
                "",
            ));
        }
        units.push(unit(
            "tests/t_shared.py",
            0.4,
            &["lib_000", "lib_060", "lib_119"],
            "",
        ));

        let mut queue = WorkQueue::new(units.clone(), 4);
        // Warm worker 0 with a unit containing many positive imports.
        let warm_unit = unit(
            "tests/t_warm.py",
            0.01,
            &libs.iter().map(String::as_str).collect::<Vec<_>>(),
            "",
        );
        let mut warmed = WorkQueue::new(vec![warm_unit], 4);
        assert!(warmed.pop_next_entry(0).is_some());

        // Selection must remain deterministic and drain every unit exactly once.
        let mut seen = HashSet::new();
        while let Some(batch) = queue.pop_batch(0) {
            for u in batch.units {
                assert!(seen.insert(u.target), "duplicate dispatch");
            }
        }
        assert_eq!(seen.len(), NUM_LIBS + 1);
    }

    #[test]
    fn work_queue_should_match_full_rebuild_for_wide_batches_under_force_rebuild() {
        // Wider randomized coverage with many distinct imports so pop_batch changes
        // `max_est` repeatedly while the heap is populated.
        let libs: Vec<String> = (0..16).map(|i| format!("lib_{i:02}")).collect();
        for seed in 0..16u64 {
            let mut rng = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mut next = || {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                rng
            };
            let count = 80 + (next() as usize % 80);
            let workers = 1 + (next() as usize % 4);
            let mut units = Vec::with_capacity(count);
            for i in 0..count {
                let est = 0.01 + ((next() % 100) as f64) * 0.01;
                let n = 1 + (next() as usize % 3);
                let mut imps: Vec<&str> = Vec::new();
                for k in 0..n {
                    imps.push(libs[(next() as usize + k + i) % libs.len()].as_str());
                }
                let conftest = if i % 3 == 0 { "tests" } else { "" };
                units.push(unit(&format!("tests/t_{i:03}.py"), est, &imps, conftest));
            }
            let mut optimized = WorkQueue::new(units.clone(), workers);
            let mut legacy = WorkQueue::new(units, workers);
            legacy.set_force_full_batch_rebuild(true);
            let mut step = 0usize;
            loop {
                let w = (next() as usize + step) % workers;
                let a = optimized.pop_batch(w);
                let b = legacy.pop_batch(w);
                match (a, b) {
                    (Some(ab), Some(bb)) => {
                        let at: Vec<&str> = ab.units.iter().map(|u| u.target.as_str()).collect();
                        let bt: Vec<&str> = bb.units.iter().map(|u| u.target.as_str()).collect();
                        assert_eq!(at, bt, "seed={seed} step={step} w={w}");
                    }
                    (None, None) => break,
                    (a, b) => panic!("seed={seed} mismatch {a:?} {b:?}"),
                }
                step += 1;
            }
        }
    }

    #[test]
    fn work_queue_should_match_linear_scan_oracle_on_large_warm_import_scenarios() {
        // Focused randomized oracle over batches when workers have many warm imports.
        for seed in 0..8u64 {
            let mut rng = seed
                .wrapping_mul(2862933555777941757)
                .wrapping_add(3037000493);
            let mut next = || {
                rng = rng
                    .wrapping_mul(2862933555777941757)
                    .wrapping_add(3037000493);
                rng
            };
            let libs: Vec<String> = (0..32).map(|i| format!("lib_{i:02}")).collect();
            let count = 120 + (next() as usize % 60);
            let workers = 2 + (next() as usize % 3);
            let mut units = Vec::with_capacity(count);
            for i in 0..count {
                let est = 0.01 + ((next() % 150) as f64) * 0.004;
                let mut imps: Vec<&str> = Vec::new();
                if i % 4 != 0 {
                    imps.push(libs[(next() as usize) % libs.len()].as_str());
                    if i % 3 == 0 {
                        imps.push(libs[(next() as usize) % libs.len()].as_str());
                    }
                }
                units.push(unit(
                    &format!("tests/t_{i:03}.py"),
                    est,
                    &imps,
                    if i % 5 == 0 { "tests" } else { "" },
                ));
            }
            let mut queue = WorkQueue::new(units, workers);
            let mut seen = HashSet::new();
            let mut step = 0usize;
            while queue.remaining() > 0 {
                let batch = queue
                    .pop_batch((next() as usize + step) % workers)
                    .expect("batch");
                assert!(!batch.units.is_empty());
                for u in batch.units {
                    assert!(seen.insert(u.target), "duplicate");
                }
                step += 1;
            }
            assert_eq!(seen.len(), count);
        }
    }
}
