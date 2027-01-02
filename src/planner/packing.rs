use std::cmp::Ordering;
use std::collections::BTreeMap;

use super::intern::{BitTable, InternedUnit, PackingContext};
use super::{Bucket, MAX_DISPLAY_IMPORTS};

/// Weight applied to the fair-share affinity floor and headroom scaling.
const FAIR_SHARE_BASE_CREDIT: f64 = 0.50;
const OVER_TARGET_CREDIT_WEIGHT: f64 = 0.20;
const OVER_BUDGET_CREDIT_WEIGHT: f64 = 0.05;
const DUPLICATE_IMPORT_PENALTY_WEIGHT: f64 = 0.35;

pub(super) struct BucketSummary {
    pub(super) max_projected: f64,
    pub(super) max_import_overhead: f64,
    pub(super) total_bucket_imports: f64,
}

/// Borrowed bitset views passed into [`bucket_score_interned`].
pub(super) struct BucketBitTables<'a> {
    pub(super) imports: &'a BitTable,
    pub(super) conftests: &'a BitTable,
    pub(super) claimed: &'a BitTable,
}

/// Reusable scratch buffers across `pack` iterations so auto-tuning performs zero
/// per-`p` heap allocations inside `for p in 2..=max_workers`.
pub(super) struct PackScratch {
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
    pub(super) fn new(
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
    let mut test_total_est: f64 = work_units.iter().map(|u| u.estimated_secs).sum();
    let mut est_total_import_secs = 0.0_f64;
    if !ctx.positive_cost_imports.is_empty() {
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
        if unique_import_secs > 0.0 {
            let initial_avg =
                ((test_total_est + unique_import_secs) / worker_count as f64).max(0.01);
            for &(imp_id, cost) in &ctx.positive_cost_imports {
                let lib_secs = lib_test_secs[imp_id];
                if lib_secs > 0.0 {
                    let per_shard_cap = (initial_avg - cost).max(0.01);
                    let min_shards = (lib_secs / per_shard_cap)
                        .ceil()
                        .clamp(1.0, worker_count as f64);
                    est_total_import_secs += min_shards * cost;
                }
            }
        }
    }

    // Water-fill past unsplit outlier units that each occupy a full bucket on their own so
    // their excess duration does not inflate the fair-share target for the remaining
    // buckets and starve trailing shards (#235).
    let mut rem_workers = worker_count;
    let mut rem_units = work_units;
    let mut avg = ((test_total_est + est_total_import_secs) / rem_workers as f64).max(0.01);
    while rem_workers > 1 && rem_units.len() > rem_workers {
        let head = &rem_units[0];
        let head_load = head.estimated_secs + head.empty_import_secs;
        if head_load <= avg {
            break;
        }
        test_total_est = (test_total_est - head.estimated_secs).max(0.0);
        est_total_import_secs = (est_total_import_secs - head.empty_import_secs).max(0.0);
        rem_workers -= 1;
        rem_units = &rem_units[1..];
        avg = ((test_total_est + est_total_import_secs) / rem_workers as f64).max(0.01);
    }
    avg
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
        let tables = BucketBitTables {
            imports: &scratch.bucket_imports,
            conftests: &scratch.bucket_conftests,
            claimed: &scratch.claimed_imports,
        };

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
                &tables,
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
            scratch.bucket_files[best_idx].extend(unit.extra_targets.iter().cloned());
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

pub(super) fn score_work_units_interned(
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

/// Compare pytest target strings (`path/to/test_file.py` or `path/to/test_file.py::node`)
/// in pytest's default directory-entry lexicographical collection order: compare `/` path
/// components first so `tests/a/test_1.py` precedes `tests/a-b/test_2.py` and
/// `tests/test_a/test_1.py` precedes `tests/test_a.py`, then compare node IDs within the
/// same file.
pub(super) fn cmp_pytest_target_order(a: &str, b: &str) -> Ordering {
    let (a_file, a_node) = a.split_once("::").unwrap_or((a, ""));
    let (b_file, b_node) = b.split_once("::").unwrap_or((b, ""));
    a_file
        .split('/')
        .cmp(b_file.split('/'))
        .then_with(|| a_node.cmp(b_node))
        .then_with(|| a.cmp(b))
}

pub(super) fn pack_work_units_interned(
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
        let mut files = std::mem::take(&mut scratch.bucket_files[idx]);
        // Preserve pytest's default lexicographical collection/execution order within
        // each static shard after LPT shard assignment finishes (#171).
        files.sort_unstable_by(|a, b| cmp_pytest_target_order(a, b));
        buckets.push(Bucket {
            id,
            files,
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

pub(super) fn bucket_score_interned(
    bucket_idx: usize,
    current_load: f64,
    ctx: &PackingContext<'_>,
    tables: &BucketBitTables<'_>,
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
            if tables.imports.contains(bucket_idx, imp_id) {
                if weight > 0.0 {
                    shared_weight += weight;
                }
            } else if let Some(cost) = ctx.import_costs[imp_id] {
                added_import_secs += cost;
            } else if weight > 0.0 && tables.claimed.contains(0, imp_id) {
                new_claimed_unknown_weight += weight;
            }
        }
        if unit.total_weight > 0.0 {
            import_overlap = shared_weight / unit.total_weight;
            overlap += import_overlap;
        }
    }

    if let Some(conftest_id) = unit.conftest_id {
        if tables.conftests.contains(bucket_idx, conftest_id) {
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
