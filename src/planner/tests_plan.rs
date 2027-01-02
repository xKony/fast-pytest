use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::cache::TimingCache;
use crate::discovery::TestFile;

use super::{
    build_plan, build_plan_with_options, estimate_file_duration, worth_splitting_slowest_node,
    SplitOptions, WorkUnit, DEFAULT_SPLIT_THRESHOLD,
};

pub(super) fn make_test(key: &str, imports: &[&str], conftest: &str, serial: bool) -> TestFile {
    TestFile {
        key: key.to_string(),
        affinity_imports: imports.iter().map(|s| (*s).to_string()).collect(),
        gui_imports: BTreeSet::new(),
        is_gui_serial: false,
        conftest_dir: conftest.to_string(),
        is_serial: serial,
        test_nodes: BTreeSet::new(),
        fixture_groups: Vec::new(),
        split_safe: !serial,
        parametrize_range_hint: 0,
        cold_cost_hint_ms: 0,
    }
}

pub(super) fn make_splittable_test(
    key: &str,
    imports: &[&str],
    nodes: &[&str],
    split_safe: bool,
) -> TestFile {
    TestFile {
        key: key.to_string(),
        affinity_imports: imports.iter().map(|s| (*s).to_string()).collect(),
        gui_imports: BTreeSet::new(),
        is_gui_serial: false,
        conftest_dir: String::new(),
        is_serial: false,
        test_nodes: nodes.iter().map(|n| format!("{key}::{n}")).collect(),
        fixture_groups: Vec::new(),
        split_safe,
        parametrize_range_hint: 0,
        cold_cost_hint_ms: 0,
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
fn estimate_file_duration_should_use_realistic_cold_defaults_and_flag_cold_plan() {
    let empty = TimingCache::new();
    let pure = make_test("tests/test_pure.py", &[], "", false);
    let one_imp = make_test("tests/test_one.py", &["polars"], "", false);
    let larger = make_splittable_test(
        "tests/test_larger.py",
        &["polars"],
        &["test_a", "test_b", "test_c", "test_d"],
        false,
    );

    assert!((estimate_file_duration(&pure, &empty) - 0.02).abs() < 1e-9);
    assert!((estimate_file_duration(&one_imp, &empty) - 0.03).abs() < 1e-9);
    assert!((estimate_file_duration(&larger, &empty) - 0.09).abs() < 1e-9);

    let mut heavy_param = make_test("tests/test_stress.py", &["click"], "", false);
    heavy_param.parametrize_range_hint = 30_000;
    assert!((estimate_file_duration(&heavy_param, &empty) - 3.03).abs() < 1e-9);

    let mut heavy_server = make_test("tests/test_serving.py", &["werkzeug"], "", false);
    heavy_server.cold_cost_hint_ms = 1_200;
    assert!((estimate_file_duration(&heavy_server, &empty) - 1.23).abs() < 1e-9);

    let cold_plan = build_plan(&[pure.clone(), one_imp], &empty, 2);
    assert!(cold_plan.has_cold_estimates);

    let mut warm_cache = TimingCache::new();
    warm_cache.insert(pure.key.clone(), 0.2);
    let warm_plan = build_plan(&[pure], &warm_cache, 2);
    assert!(!warm_plan.has_cold_estimates);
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
fn work_unit_affinity_summary_should_cap_imports_and_fallback_to_conftest_or_pure_unit() {
    let many_imports = WorkUnit {
        target: "tests/test_a.py".to_string(),
        grouped_targets: Vec::new(),
        estimated_secs: 1.0,
        affinity_imports: Arc::from([
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "d".to_string(),
            "e".to_string(),
            "f".to_string(),
            "g".to_string(),
        ]),
        conftest_dir: "tests".to_string(),
    };
    assert_eq!(many_imports.affinity_summary(), "a, b, c, d, e, +2 more");

    let conftest_only = WorkUnit {
        target: "tests/sub/test_b.py".to_string(),
        grouped_targets: Vec::new(),
        estimated_secs: 0.5,
        affinity_imports: Arc::from([]),
        conftest_dir: "tests/sub".to_string(),
    };
    assert_eq!(conftest_only.affinity_summary(), "conftest:tests/sub");

    let pure = WorkUnit {
        target: "tests/test_c.py".to_string(),
        grouped_targets: Vec::new(),
        estimated_secs: 0.1,
        affinity_imports: Arc::from([]),
        conftest_dir: String::new(),
    };
    assert_eq!(pure.affinity_summary(), "pure-unit");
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
    let sel = super::tuning::choose_worker_count(&tests, &cache, None, 8, false);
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
    let balanced = [0.20, 0.20, 0.20];
    assert_eq!(worth_splitting_slowest_node(0.60, &balanced), Some(0.20));

    // Absolute saving 0.05s < MIN_SPLIT_SAVING_SECS (0.10s) even though ratio is 0.25.
    let small_abs = [0.15, 0.05];
    assert_eq!(worth_splitting_slowest_node(0.20, &small_abs), None);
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
    assert_eq!(plan.gui_files, vec!["tests/test_ui.py"]);
    assert_eq!(
        plan.gui_folded_files,
        vec!["tests/test_unit_a.py", "tests/test_unit_b.py"]
    );
    assert_eq!(
        plan.gui_lane_files(),
        vec![
            "tests/test_ui.py",
            "tests/test_unit_a.py",
            "tests/test_unit_b.py",
        ]
    );
}

#[test]
fn build_plan_should_not_fold_uncached_non_gui_tests_into_gui_lane() {
    let mut gui = make_test("tests/test_ui.py", &["PySide6"], "", false);
    gui.is_gui_serial = true;
    let tests = vec![
        gui,
        make_test("tests/test_unit_a.py", &[], "", false),
        make_test("tests/test_new.py", &["pandas"], "", false),
    ];
    let mut cache = TimingCache::new();
    cache.insert("tests/test_ui.py".to_string(), 12.0);
    cache.insert("tests/test_unit_a.py".to_string(), 0.05);
    cache.insert(crate::cache::WORKER_STARTUP_KEY.to_string(), 0.55);

    let plan = build_plan(&tests, &cache, 4);
    assert_eq!(plan.gui_files, vec!["tests/test_ui.py"]);
    assert!(plan.gui_folded_files.is_empty());
    assert_eq!(plan.work_units.len(), 2);
    assert_eq!(
        plan.work_units
            .iter()
            .map(|u| u.target.as_str())
            .collect::<Vec<_>>(),
        vec!["tests/test_unit_a.py", "tests/test_new.py"]
    );
}

#[test]
fn build_plan_should_share_affinity_imports_arc_across_split_nodes() {
    let tests = vec![make_splittable_test(
        "tests/test_big.py",
        &["pandas", "numpy"],
        &["test_1", "test_2", "test_3"],
        true,
    )];
    let mut cache = TimingCache::new();
    cache.insert("tests/test_big.py".to_string(), 6.0);
    cache.insert("tests/test_big.py::test_1".to_string(), 2.0);
    cache.insert("tests/test_big.py::test_2".to_string(), 2.0);
    cache.insert("tests/test_big.py::test_3".to_string(), 2.0);

    let plan = build_plan(&tests, &cache, 3);
    assert_eq!(plan.work_units.len(), 3);
    assert!(Arc::ptr_eq(
        &plan.work_units[0].affinity_imports,
        &plan.work_units[1].affinity_imports
    ));
    assert!(Arc::ptr_eq(
        &plan.work_units[1].affinity_imports,
        &plan.work_units[2].affinity_imports
    ));
}

#[test]
fn build_plan_should_split_fixture_grouped_file_and_keep_group_together() {
    let mut test = make_splittable_test(
        "tests/test_mixed.py",
        &["numpy"],
        &["test_fix_1", "test_fix_2", "test_solo"],
        true,
    );
    test.fixture_groups = vec![vec![
        "tests/test_mixed.py::test_fix_1".to_string(),
        "tests/test_mixed.py::test_fix_2".to_string(),
    ]];
    let mut cache = TimingCache::new();
    cache.insert("tests/test_mixed.py".to_string(), 10.0);
    cache.insert("tests/test_mixed.py::test_fix_1".to_string(), 2.5);
    cache.insert("tests/test_mixed.py::test_fix_2".to_string(), 2.5);
    cache.insert("tests/test_mixed.py::test_solo".to_string(), 5.0);

    let plan = build_plan(&[test], &cache, 4);
    assert_eq!(plan.split_files, 1);
    assert_eq!(plan.split_test_count, 3);
    assert_eq!(plan.work_units.len(), 2);
    assert_eq!(plan.parallel_buckets.len(), 2);

    let group_unit = plan
        .work_units
        .iter()
        .find(|u| u.target == "tests/test_mixed.py::test_fix_1")
        .expect("grouped unit");
    assert_eq!(
        group_unit.grouped_targets,
        vec!["tests/test_mixed.py::test_fix_2".to_string()]
    );
    assert!((group_unit.estimated_secs - 5.0).abs() < 1e-9);

    let bucket_of = |target: &str| {
        plan.parallel_buckets
            .iter()
            .position(|b| b.files.iter().any(|f| f == target))
    };
    assert_eq!(
        bucket_of("tests/test_mixed.py::test_fix_1"),
        bucket_of("tests/test_mixed.py::test_fix_2")
    );
    assert_ne!(
        bucket_of("tests/test_mixed.py::test_fix_1"),
        bucket_of("tests/test_mixed.py::test_solo")
    );
}

#[test]
fn build_plan_should_not_split_when_fixture_group_dominates_file_time() {
    let mut test = make_splittable_test(
        "tests/test_meta.py",
        &["sklearn"],
        &["test_m1", "test_m2", "test_fast"],
        true,
    );
    test.fixture_groups = vec![vec![
        "tests/test_meta.py::test_m1".to_string(),
        "tests/test_meta.py::test_m2".to_string(),
    ]];
    let mut cache = TimingCache::new();
    cache.insert("tests/test_meta.py".to_string(), 40.3);
    cache.insert("tests/test_meta.py::test_m1".to_string(), 29.0);
    cache.insert("tests/test_meta.py::test_m2".to_string(), 11.0);
    cache.insert("tests/test_meta.py::test_fast".to_string(), 0.3);

    // Individual nodes look splittable (29 vs 11+0.3), but grouped duration is 40.0 vs 0.3 (< 20% gain).
    let plan = build_plan(&[test], &cache, 4);
    assert_eq!(plan.split_files, 0);
    assert_eq!(plan.work_units.len(), 1);
    assert_eq!(plan.work_units[0].target, "tests/test_meta.py");
}

#[test]
fn build_plan_should_cold_split_single_file_across_workers_and_preserve_fixture_groups() {
    let mut test = make_splittable_test(
        "tests/test_slow.py",
        &[],
        &["test_a", "test_b", "test_c", "test_d"],
        true,
    );
    test.fixture_groups = vec![vec![
        "tests/test_slow.py::test_a".to_string(),
        "tests/test_slow.py::test_b".to_string(),
    ]];

    let plan = build_plan(&[test], &TimingCache::new(), 4);
    assert_eq!(plan.split_files, 1);
    assert_eq!(plan.split_test_count, 4);
    assert_eq!(plan.work_units.len(), 3);
    assert!(plan.work_units.iter().any(|u| {
        u.target == "tests/test_slow.py::test_a"
            && u.grouped_targets == vec!["tests/test_slow.py::test_b".to_string()]
    }));
}

#[test]
fn build_plan_should_cap_split_fanout_and_preserve_every_test_node() {
    let names: Vec<String> = (0..200).map(|i| format!("test_{i:03}")).collect();
    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut test = make_splittable_test("tests/test_many.py", &[], &name_refs, true);
    let mut cache = TimingCache::new();
    cache.insert("tests/test_many.py".to_string(), 20.0);
    for name in &names {
        cache.insert(format!("tests/test_many.py::{name}"), 0.1);
    }
    // An entangled fixture group must stay in one chunk even after coalescing.
    test.fixture_groups = vec![
        vec![
            "tests/test_many.py::test_000".to_string(),
            "tests/test_many.py::test_001".to_string(),
        ],
        vec![
            "tests/test_many.py::test_198".to_string(),
            "tests/test_many.py::test_199".to_string(),
        ],
    ];

    let jobs = 6;
    let plan = build_plan(&[test], &cache, jobs);
    assert_eq!(plan.split_files, 1);
    assert!(
        plan.work_units.len() <= jobs * 2,
        "split fan-out must be capped to 2x workers, got {}",
        plan.work_units.len()
    );
    assert_eq!(
        plan.work_units.len(),
        2,
        "high-cardinality splits collapse to a couple of coarse chunks"
    );
    let mut seen: Vec<String> = Vec::new();
    for unit in &plan.work_units {
        seen.push(unit.target.clone());
        seen.extend(unit.grouped_targets.iter().cloned());
    }
    for name in &names {
        let node = format!("tests/test_many.py::{name}");
        assert_eq!(
            seen.iter().filter(|t| *t == &node).count(),
            1,
            "{node} scheduled exactly once"
        );
    }
    assert_eq!(plan.split_test_count, names.len());
    for (first, second) in [
        (
            "tests/test_many.py::test_000",
            "tests/test_many.py::test_001",
        ),
        (
            "tests/test_many.py::test_198",
            "tests/test_many.py::test_199",
        ),
    ] {
        let unit = plan
            .work_units
            .iter()
            .find(|u| u.target == first || u.grouped_targets.iter().any(|t| t == first))
            .expect("fixture member scheduled");
        let members = std::iter::once(unit.target.as_str())
            .chain(unit.grouped_targets.iter().map(String::as_str))
            .collect::<Vec<_>>();
        let same = members.contains(&first) && members.contains(&second);
        assert!(same, "fixture group must remain together: {unit:?}");
    }
    // Coalesced chunks keep both the raw and floored duration sums consistent.
    let est_sum: f64 = plan.work_units.iter().map(|u| u.estimated_secs).sum();
    assert!(
        (est_sum - 20.0).abs() < 0.5,
        "unexpected estimate sum {est_sum}"
    );
}

#[test]
fn build_plan_should_cold_split_coalesced_when_fewer_files_than_workers() {
    let names: Vec<String> = (0..40).map(|i| format!("test_{i:03}")).collect();
    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let test = make_splittable_test("tests/test_many.py", &[], &name_refs, true);
    let plan = build_plan(&[test], &TimingCache::new(), 4);
    assert_eq!(plan.split_files, 1);
    assert!(
        plan.work_units.len() <= 8,
        "cold coalescing must cap fan-out, got {}",
        plan.work_units.len()
    );
    assert_eq!(plan.split_test_count, 40);
}

#[test]
fn build_plan_should_expand_slow_parametrized_node_when_fingerprint_matches() {
    use crate::cache::{
        content_fingerprint_f64, PARAM_COUNT_PREFIX, PARAM_DURATION_PREFIX, PARAM_FILE_FP_PREFIX,
    };
    use crate::planner::{choose_workers_and_build_plan, JobsSource};

    let tmp = crate::process::TempDir::create().expect("create temp dir");
    let path = tmp.path().join("tests").join("test_p.py");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let src = b"import pytest\n@pytest.mark.parametrize('x', [1,2,3,4])\ndef test_slow(x): pass\n";
    std::fs::write(&path, src).unwrap();

    let test = make_splittable_test("tests/test_p.py", &[], &["test_slow", "test_fast"], true);
    let mut cache = TimingCache::new();
    cache.insert("tests/test_p.py".to_string(), 4.1);
    cache.insert("tests/test_p.py::test_slow".to_string(), 4.0);
    cache.insert("tests/test_p.py::test_fast".to_string(), 0.1);
    for i in 1..=4 {
        cache.insert(
            format!("{PARAM_DURATION_PREFIX}tests/test_p.py::test_slow[{i}]"),
            1.0,
        );
    }
    cache.insert(
        format!("{PARAM_COUNT_PREFIX}tests/test_p.py::test_slow"),
        4.0,
    );
    cache.insert(
        format!("{PARAM_FILE_FP_PREFIX}tests/test_p.py"),
        content_fingerprint_f64(src),
    );

    let (_, plan) = choose_workers_and_build_plan(
        std::slice::from_ref(&test),
        &cache,
        Some((4, JobsSource::Cli)),
        4,
        cfg!(windows),
        SplitOptions::default(),
        Some(tmp.path()),
    );
    assert_eq!(plan.split_files, 1);
    assert_eq!(plan.work_units.len(), 5);
    assert!(plan
        .work_units
        .iter()
        .any(|u| u.target == "tests/test_p.py::test_slow[1]"));
    assert_eq!(
        plan.expected_param_sets
            .get("tests/test_p.py::test_slow")
            .map(Vec::len),
        Some(4)
    );

    // Missing one sibling param entry must refuse param expansion and fall back cleanly (#193).
    let mut incomplete_cache = cache.clone();
    incomplete_cache.remove(&format!(
        "{PARAM_DURATION_PREFIX}tests/test_p.py::test_slow[4]"
    ));
    let (_, incomplete_fallback) = choose_workers_and_build_plan(
        std::slice::from_ref(&test),
        &incomplete_cache,
        Some((4, JobsSource::Cli)),
        4,
        cfg!(windows),
        SplitOptions::default(),
        Some(tmp.path()),
    );
    assert_eq!(incomplete_fallback.split_files, 0);
    assert_eq!(incomplete_fallback.work_units.len(), 1);
    assert!(incomplete_fallback.expected_param_sets.is_empty());

    // Changing the source invalidates the fingerprint; unexpanded (4.0s vs 0.1s) is below
    // the 20% split-saving floor so the planner falls back cleanly to the whole file.
    std::fs::write(&path, b"# edited\n").unwrap();
    let (_, fallback) = choose_workers_and_build_plan(
        &[test],
        &cache,
        Some((4, JobsSource::Cli)),
        4,
        cfg!(windows),
        SplitOptions::default(),
        Some(tmp.path()),
    );
    assert_eq!(fallback.split_files, 0);
    assert_eq!(fallback.work_units.len(), 1);
    assert!(fallback.expected_param_sets.is_empty());
}
