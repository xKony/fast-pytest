use std::collections::HashSet;

use crate::imports::import_idf_weight;
use crate::planner::WorkUnit;

use super::queue::{PendingEntry, WorkQueue};
use super::scoring::is_batch_compatible;
use super::tests_mode::unit;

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

    // Remaining 30 pure units drain as pure batches bounded by COLD_MAX_BATCH_UNITS (8).
    let mut pure_sizes = Vec::new();
    while let Some(pure_batch) = queue.pop_batch(0) {
        assert!(pure_batch.is_pure);
        pure_sizes.push(pure_batch.units.len());
    }
    assert_eq!(pure_sizes, vec![8, 8, 8, 6]);
    assert_eq!(queue.remaining(), 0);
}

#[test]
fn work_queue_cold_mode_should_taper_initial_uncalibrated_batch_before_samples_arrive() {
    let units: Vec<WorkUnit> = (0..12)
        .map(|i| unit(&format!("tests/test_{i:02}.py"), 0.05, &[], ""))
        .collect();
    let mut queue = WorkQueue::new(units, 2);
    queue.enable_cold_calibration();

    // Before any cold calibration sample arrives, initial batches cap at 4 units (#192).
    let first = queue.pop_batch(0).expect("initial batch");
    assert_eq!(first.units.len(), 4);

    // Once a calibration sample arrives, batches expand up to COLD_MAX_BATCH_UNITS (8).
    queue.record_cold_duration_sample(true, 0.20, 0.08);
    let second = queue.pop_batch(0).expect("calibrated batch");
    assert_eq!(second.units.len(), 8);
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
