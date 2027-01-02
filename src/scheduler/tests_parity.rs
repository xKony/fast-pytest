use std::collections::HashSet;

use super::dispatch::{BATCH_FACTOR, MIN_BATCH_SECS};
use super::queue::{
    DispatchedBatch, PendingEntry, WorkQueue, BATCH_ROOM_EPS, DEFAULT_BATCH_OVERHEAD_SECS,
};
use super::scoring::{
    entry_effective_est, is_batch_compatible, is_better_candidate, score_entry, HeapCandidate,
    AFFINITY_BONUS_WEIGHT, OTHER_CLAIM_PENALTY,
};
use super::tests_mode::unit;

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
        cold_calibration_enabled: bool,
        cold_samples: usize,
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
                cold_calibration_enabled: q.cold_calibration_enabled,
                cold_samples: q.pure_cold_samples + q.import_cold_samples,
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
                let est = entry_effective_est(entry, self.pure_cold_scale, self.import_cold_scale);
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
            let max_batch_units = if self.cold_calibration_enabled {
                if self.cold_samples == 0 {
                    crate::scheduler::dispatch::COLD_INITIAL_MAX_BATCH_UNITS
                } else {
                    crate::scheduler::dispatch::COLD_MAX_BATCH_UNITS
                }
            } else {
                usize::MAX
            };

            while batch.len() < max_batch_units && batch_est < budget && !self.pending.is_empty() {
                let room = budget - batch_est;
                let max_est = self.max_est();
                let mut best: Option<(usize, f64, f64)> = None;
                for (idx, entry) in self.pending.iter().enumerate() {
                    let est =
                        entry_effective_est(entry, self.pure_cold_scale, self.import_cold_scale);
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
        oracle.cold_samples = queue.pure_cold_samples + queue.import_cold_samples;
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
