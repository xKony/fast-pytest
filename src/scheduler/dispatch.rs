use std::collections::BinaryHeap;

#[cfg(test)]
use crate::planner::WorkUnit;

use super::queue::{DispatchedBatch, PendingEntry, WorkQueue, BATCH_ROOM_EPS};
use super::scoring::{
    entry_effective_est, is_batch_compatible, is_better_candidate, score_entry_parts,
    HeapCandidate, AFFINITY_BONUS_WEIGHT, BONUS_BOUND_EPS, MIN_BATCH_IMPORT_JACCARD,
    PURE_CONFTEST_BONUS_FACTOR,
};

/// Divisor over average remaining per-worker work when sizing dynamic batches (factoring
/// self-scheduling). Starts with moderately large affinity-matched batches to minimize
/// collection round-trips and tapers toward 1 unit near the tail for tight balance.
pub(super) const BATCH_FACTOR: f64 = 2.0;

/// Floor on target batch duration (seconds) so fast files are grouped into fewer
/// streaming collection round-trips while still allowing tight work-stealing near the tail.
pub(super) const MIN_BATCH_SECS: f64 = 0.75;

/// Upper bound on units in initial uncalibrated cold batches before any worker reports
/// back actual durations, preventing underestimated heavy files from being buried behind
/// a large initial batch (#192).
pub(super) const COLD_INITIAL_MAX_BATCH_UNITS: usize = 4;

/// Upper bound on units per batch in cold mode after calibration samples arrive, keeping
/// streaming collection round-trips low on lightweight suites (#180) while limiting tail risk.
pub(super) const COLD_MAX_BATCH_UNITS: usize = 8;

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

impl WorkQueue {
    /// Pop the highest-priority pending work unit for `worker_id` and record its
    /// imports and `conftest.py` directory as warm in that worker.
    #[cfg(test)]
    pub(super) fn pop_next(&mut self, worker_id: usize) -> Option<WorkUnit> {
        self.pop_next_entry(worker_id).map(|entry| entry.unit)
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

    pub(super) fn pop_next_entry(&mut self, worker_id: usize) -> Option<PendingEntry> {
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
        let max_batch_units = if self.cold_calibration_enabled {
            if self.pure_cold_samples + self.import_cold_samples == 0 {
                COLD_INITIAL_MAX_BATCH_UNITS
            } else {
                COLD_MAX_BATCH_UNITS
            }
        } else {
            usize::MAX
        };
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
                while batch.len() < max_batch_units
                    && batch_est < budget
                    && !self.groups[gid].slots.is_empty()
                {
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

        while batch.len() < max_batch_units && batch_est < budget && !self.pending.is_empty() {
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
}
