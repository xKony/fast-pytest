use std::cmp::Ordering;

use crate::planner::WorkUnit;

use super::queue::PendingEntry;

/// Weight applied to a worker's own warm import/conftest overlap relative to the
/// largest remaining unit's estimated duration.
pub(super) const AFFINITY_BONUS_WEIGHT: f64 = 0.50;

/// Small penalty when an item's imports are already warmed by another worker and not
/// by the requesting worker, encouraging workers to specialize on distinct import groups
/// while still allowing work-stealing once a worker's preferred group is drained.
pub(super) const OTHER_CLAIM_PENALTY: f64 = 0.20;

/// Minimum Jaccard similarity between import sets required to pack two units into one
/// dynamic batch, preventing a shared helper package from mixing unrelated heavy imports.
pub(super) const MIN_BATCH_IMPORT_JACCARD: f64 = 0.5;

/// Upper bound on pure conftest bonus relative to `max_est` (`0.25 * AFFINITY_BONUS_WEIGHT`).
pub(super) const PURE_CONFTEST_BONUS_FACTOR: f64 = 0.25 * AFFINITY_BONUS_WEIGHT;

/// Relative floating-point slack when comparing upper-bound scores against `best_score`.
pub(super) const BONUS_BOUND_EPS: f64 = 1e-12;

/// Max-heap entry for `pop_batch` matching [`is_better_candidate`] ordering exactly.
#[derive(Debug, Clone, Copy)]
pub(super) struct HeapCandidate {
    pub(super) score: f64,
    pub(super) est: f64,
    pub(super) own_overlap: f64,
    pub(super) other_overlap: f64,
    pub(super) slot: usize,
    pub(super) group_id: usize,
}

impl HeapCandidate {
    /// Recompute `score` when `max_est` changes, preserving the exact arithmetic of
    /// [`score_entry_parts`] so heap ordering matches a full rebuild bit-for-bit.
    pub(super) fn rescore(&mut self, max_est: f64) {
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

pub(super) fn entry_effective_est(entry: &PendingEntry, pure_scale: f64, import_scale: f64) -> f64 {
    if entry.total_import_weight <= 0.0 {
        entry.unit.estimated_secs * pure_scale
    } else {
        entry.unit.estimated_secs * import_scale
    }
}

pub(super) fn is_better_candidate(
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

pub(super) fn is_batch_compatible(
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

pub(super) fn score_entry_parts(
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
pub(super) fn score_entry(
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
