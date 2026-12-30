use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap, HashSet};

use crate::cache::target_file_key;
use crate::imports::import_idf_weight;
use crate::planner::WorkUnit;

/// Default warm streaming `perform_collect()` batch overhead (seconds) used to prevent
/// excessive tail batch shredding before any warm batch sample has been observed.
pub(super) const DEFAULT_BATCH_OVERHEAD_SECS: f64 = 0.15;

/// Lower and upper bounds (seconds) when updating the learned warm batch overhead.
const MIN_BATCH_OVERHEAD_SECS: f64 = 0.05;
const MAX_BATCH_OVERHEAD_SECS: f64 = 0.50;

/// EMA smoothing factor for updating `batch_overhead_secs` from warm passing batches.
const BATCH_OVERHEAD_EMA_ALPHA: f64 = 0.3;

/// Floating-point slack when comparing unit estimates against remaining batch room so
/// exact multiples (e.g. 24 * 0.012s = 0.288s) don't strand a lone trailing file.
pub(super) const BATCH_ROOM_EPS: f64 = 1e-9;

/// Lower and upper bounds on online cold-estimate calibration multipliers.
const MIN_COLD_EST_SCALE: f64 = 0.05;
const MAX_COLD_EST_SCALE: f64 = 10.0;

/// EMA smoothing factor when updating cold-estimate calibration multipliers.
const COLD_EST_EMA_ALPHA: f64 = 0.3;

/// Interned pending work unit inside [`WorkQueue`] so affinity scoring uses dense
/// array indexing instead of repeated string hashing.
#[derive(Debug)]
pub(super) struct PendingEntry {
    pub(super) slot: usize,
    pub(super) unit: WorkUnit,
    pub(super) import_ids: Vec<usize>,
    pub(super) total_import_weight: f64,
    pub(super) conftest_id: Option<usize>,
}

/// Pending slots sharing identical affinity metadata so `score_entry` and
/// `is_batch_compatible` agree on every member and the lowest `slot` always wins.
#[derive(Debug)]
pub(super) struct AffinityGroup {
    /// Positive-weight interned import IDs shared by all members (empty iff `is_pure`).
    pub(super) pos_import_ids: Vec<usize>,
    pub(super) total_import_weight: f64,
    pub(super) conftest_id: Option<usize>,
    pub(super) is_pure: bool,
    /// Live slots ordered by ascending `slot` (exact immutable LPT rank).
    pub(super) slots: BTreeSet<usize>,
    /// Cached minimum element of `slots` for O(1) head reads.
    pub(super) head_slot: Option<usize>,
}

impl AffinityGroup {
    pub(super) fn first_slot_from(&self, min_slot: usize) -> Option<usize> {
        let head = self.head_slot?;
        if head >= min_slot {
            Some(head)
        } else {
            self.slots.range(min_slot..).next().copied()
        }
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
    pub(super) pending: Vec<PendingEntry>,
    pub(super) slot_to_pending: Vec<Option<usize>>,
    pub(super) slot_raw_est_desc: Vec<f64>,
    pub(super) slot_group: Vec<usize>,
    pub(super) groups: Vec<AffinityGroup>,
    pub(super) pure_group_by_conftest: Vec<Option<usize>>,
    pub(super) pure_by_slot: BTreeSet<(usize, usize)>,
    pub(super) import_by_slot: BTreeSet<(usize, usize)>,
    pub(super) import_to_group_heads: Vec<BTreeSet<(usize, usize)>>,
    pub(super) import_min_group_weight: Vec<f64>,
    pub(super) conftest_to_import_group_heads: Vec<BTreeSet<(usize, usize)>>,
    pub(super) group_seen: Vec<u32>,
    pub(super) seen_epoch: u32,
    pub(super) pure_remaining_secs: f64,
    pub(super) import_remaining_secs: f64,
    pub(super) cold_calibration_enabled: bool,
    pub(super) pure_cold_scale: f64,
    pub(super) import_cold_scale: f64,
    pub(super) pure_cold_samples: usize,
    pub(super) import_cold_samples: usize,
    pub(super) worker_count: usize,
    pub(super) warm_worker_count: usize,
    pub(super) num_imports: usize,
    pub(super) num_conftests: usize,
    pub(super) import_weights: Vec<f64>,
    pub(super) worker_started: Vec<bool>,
    pub(super) worker_imports: Vec<Vec<bool>>,
    pub(super) worker_conftests: Vec<Vec<bool>>,
    pub(super) worker_warm_imports: Vec<Vec<usize>>,
    pub(super) worker_warm_conftests: Vec<Vec<usize>>,
    pub(super) claimed_imports: Vec<bool>,
    pub(super) batch_overhead_secs: f64,
    pub(super) batch_overhead_samples: usize,
    pub(super) serial_enabled: bool,
    pub(super) serial_import_ids: Vec<usize>,
    pub(super) elected_serial_worker: Option<usize>,
    pub(super) serial_worker_claimed: bool,
    #[cfg(test)]
    pub(super) force_full_batch_rebuild: bool,
}

impl WorkQueue {
    /// Create a new work queue for `worker_count` workers, sorting `units` in LPT order
    /// and interning affinity metadata for fast runtime scoring.
    #[cfg(test)]
    pub(super) fn new(units: Vec<WorkUnit>, worker_count: usize) -> Self {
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
    pub(super) fn set_force_full_batch_rebuild(&mut self, force: bool) {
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

    pub(super) fn effective_remaining_secs(&self) -> f64 {
        self.pure_remaining_secs * self.pure_cold_scale
            + self.import_remaining_secs * self.import_cold_scale
    }

    pub(super) fn next_seen_epoch(&mut self) -> u32 {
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
    pub(super) const fn remaining(&self) -> usize {
        self.pending.len()
    }

    pub(super) fn ensure_worker_slot(&mut self, worker_id: usize) {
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

    pub(super) fn current_max_est(&self) -> f64 {
        let pure_max = self.pure_by_slot.first().map_or(0.0, |&(slot, _)| {
            self.slot_raw_est_desc[slot] * self.pure_cold_scale
        });
        let import_max = self.import_by_slot.first().map_or(0.0, |&(slot, _)| {
            self.slot_raw_est_desc[slot] * self.import_cold_scale
        });
        pure_max.max(import_max).max(0.05)
    }

    pub(super) fn advance_min_slot(&self, current_min_slot: usize, room: f64, scale: f64) -> usize {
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

    pub(super) fn remove_pending(&mut self, idx: usize) -> PendingEntry {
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

    /// Record `entry`'s imports and `conftest.py` directory as warm on `worker_id`.
    /// Returns `true` if any state read by `score_entry` or `is_batch_compatible` changed
    /// (i.e. a positive-weight import or `conftest_id` flipped from cold to warm).
    pub(super) fn record_worker_warmth(&mut self, worker_id: usize, entry: &PendingEntry) -> bool {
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

fn intern_str(table: &mut HashMap<String, usize>, value: &str) -> usize {
    if let Some(&id) = table.get(value) {
        return id;
    }
    let id = table.len();
    table.insert(value.to_string(), id);
    id
}
