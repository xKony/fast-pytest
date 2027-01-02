use crate::cache::{
    TimingCache, BASE_COLLECTION_KEY, IMPORT_COST_PREFIX, STARTUP_OVERHEAD_KEY, WORKER_STARTUP_KEY,
};
use crate::discovery::TestFile;

use super::tests_plan::{make_splittable_test, make_test};
use super::tuning::{
    choose_worker_count, choose_worker_count_internal, choose_worker_count_internal_with_mode,
    choose_worker_count_with_split, predicted_wall_time_parts, resolve_overhead_model, SearchMode,
    DEFAULT_WINDOWS_STARTUP_SECS,
};
use super::{build_plan_with_options, JobsSource, SplitOptions, DEFAULT_SPLIT_THRESHOLD};

#[test]
fn choose_worker_count_should_pick_single_worker_for_tiny_suite() {
    let tests: Vec<TestFile> = (0..4)
        .map(|i| make_test(&format!("tests/test_{i}.py"), &[], "", false))
        .collect();
    let mut cache = TimingCache::new();
    for t in &tests {
        cache.insert(t.key.clone(), 0.10);
    }
    cache.insert(STARTUP_OVERHEAD_KEY.to_string(), 0.60);

    let sel = choose_worker_count(&tests, &cache, None, 16, true);
    assert_eq!(sel.jobs, 1);
    assert_eq!(sel.source, JobsSource::AutoTuned);
    assert!(sel.describe().contains("auto: tuned"));
}

#[test]
fn choose_worker_count_should_scale_past_windows_cap_for_large_balanced_suite() {
    let tests: Vec<TestFile> = (0..40)
        .map(|i| make_test(&format!("tests/test_{i:02}.py"), &[], "", false))
        .collect();
    let mut cache = TimingCache::new();
    for t in &tests {
        cache.insert(t.key.clone(), 1.0);
    }
    cache.insert(STARTUP_OVERHEAD_KEY.to_string(), 0.60);

    let sel = choose_worker_count(&tests, &cache, None, 16, true);
    assert_eq!(sel.source, JobsSource::AutoTuned);
    assert!(
        sel.jobs > 4 && sel.jobs <= 16,
        "expected large suite on 16-core Windows to scale past 4 workers, got {}",
        sel.jobs
    );
}

#[test]
fn choose_worker_count_should_cap_workers_for_critical_path_bound_suite() {
    let mut tests = vec![make_test("tests/test_slow.py", &[], "", false)];
    let mut cache = TimingCache::new();
    cache.insert("tests/test_slow.py".to_string(), 10.0);
    for i in 0..10 {
        let key = format!("tests/test_fast_{i}.py");
        tests.push(make_test(&key, &[], "", false));
        cache.insert(key, 0.5);
    }
    cache.insert(STARTUP_OVERHEAD_KEY.to_string(), 0.50);

    // Total = 15s, t_max = 10s -> 2 workers saturate the critical path; extra workers only add overhead.
    let sel = choose_worker_count(&tests, &cache, None, 16, true);
    assert_eq!(sel.source, JobsSource::AutoTuned);
    assert_eq!(sel.jobs, 2);
}

#[test]
fn choose_worker_count_should_fall_back_to_cold_default_without_cache() {
    let tests: Vec<TestFile> = (0..10)
        .map(|i| make_test(&format!("tests/test_{i}.py"), &[], "", false))
        .collect();
    let empty = TimingCache::new();

    for (cores, expected_win) in [(2, 2), (4, 4), (8, 4), (10, 5), (12, 6), (16, 8), (32, 8)] {
        let win = choose_worker_count(&tests, &empty, None, cores, true);
        assert_eq!(win.jobs, expected_win, "windows cores={cores}");
        assert_eq!(win.source, JobsSource::ColdDefault);
        assert!(win.describe().contains("cold-cache default"));
    }

    let unix = choose_worker_count(&tests, &empty, None, 16, false);
    assert_eq!(unix.jobs, 8);
    assert_eq!(unix.source, JobsSource::ColdDefault);
}

#[test]
fn choose_worker_count_should_respect_explicit_cli_and_config_overrides() {
    let tests: Vec<TestFile> = (0..4)
        .map(|i| make_test(&format!("tests/test_{i}.py"), &[], "", false))
        .collect();
    let mut cache = TimingCache::new();
    for t in &tests {
        cache.insert(t.key.clone(), 0.05);
    }
    cache.insert(STARTUP_OVERHEAD_KEY.to_string(), 1.0);

    let cli = choose_worker_count(&tests, &cache, Some((6, JobsSource::Cli)), 16, true);
    assert_eq!(cli.jobs, 6);
    assert_eq!(cli.source, JobsSource::Cli);
    assert!(cli.describe().contains("explicit via -j/--jobs"));

    let cfg = choose_worker_count(&tests, &cache, Some((3, JobsSource::Config)), 16, true);
    assert_eq!(cfg.jobs, 3);
    assert_eq!(cfg.source, JobsSource::Config);
    assert!(cfg
        .describe()
        .contains("explicit via [tool.fast-pytest].jobs"));
}

#[test]
fn choose_worker_count_should_scale_for_single_splittable_outlier_file() {
    let tests = vec![make_splittable_test(
        "tests/test_giant.py",
        &[],
        &["test_1", "test_2", "test_3", "test_4", "test_5", "test_6"],
        true,
    )];
    let mut cache = TimingCache::new();
    cache.insert("tests/test_giant.py".to_string(), 12.0);
    for i in 1..=6 {
        cache.insert(format!("tests/test_giant.py::test_{i}"), 2.0);
    }
    cache.insert(STARTUP_OVERHEAD_KEY.to_string(), 0.40);

    let sel = choose_worker_count(&tests, &cache, None, 8, false);
    assert_eq!(sel.source, JobsSource::AutoTuned);
    assert!(
        sel.jobs > 1,
        "expected auto-tuning to scale past 1 worker for splittable outlier file, got {}",
        sel.jobs
    );
}

#[test]
fn resolve_overhead_model_should_separate_worker_startup_from_import_collection() {
    // Both dynamic worker startup and static shard overhead present.
    let mut both = TimingCache::new();
    both.insert(WORKER_STARTUP_KEY.to_string(), 0.45);
    both.insert(STARTUP_OVERHEAD_KEY.to_string(), 3.45);
    let (startup, collection) = resolve_overhead_model(&both, true);
    assert!((startup - 0.45).abs() < 1e-6);
    assert!((collection - 3.00).abs() < 1e-6);

    // Dynamic worker startup higher than older static overhead never goes negative.
    let mut worker_higher = TimingCache::new();
    worker_higher.insert(WORKER_STARTUP_KEY.to_string(), 0.85);
    worker_higher.insert(STARTUP_OVERHEAD_KEY.to_string(), 0.60);
    let (startup, collection) = resolve_overhead_model(&worker_higher, true);
    assert!((startup - 0.85).abs() < 1e-6);
    assert!((collection - 0.0).abs() < 1e-6);

    // Static-only cache with heavy imports caps contention-bearing spawn at platform default.
    let mut static_heavy = TimingCache::new();
    static_heavy.insert(STARTUP_OVERHEAD_KEY.to_string(), 3.42);
    let (startup, collection) = resolve_overhead_model(&static_heavy, true);
    assert!((startup - DEFAULT_WINDOWS_STARTUP_SECS).abs() < 1e-6);
    assert!((collection - (3.42 - DEFAULT_WINDOWS_STARTUP_SECS)).abs() < 1e-6);

    // Static-only cache faster than platform default keeps the lower observed value.
    let mut static_fast = TimingCache::new();
    static_fast.insert(STARTUP_OVERHEAD_KEY.to_string(), 0.25);
    let (startup, collection) = resolve_overhead_model(&static_fast, true);
    assert!((startup - 0.25).abs() < 1e-6);
    assert!((collection - 0.0).abs() < 1e-6);
}

#[test]
fn choose_worker_count_should_scale_heavy_import_suite_without_inflating_imports() {
    // Mirror bench/.excel-suite: ~53s total parallel work, ~3.42s static overhead
    // (bundled heavy pandas/polars/openpyxl imports).
    let tests: Vec<TestFile> = (0..16)
        .map(|i| {
            make_test(
                &format!("tests/pandas/test_p_{i:02}.py"),
                &["pandas"],
                "",
                false,
            )
        })
        .chain((0..18).map(|i| {
            make_test(
                &format!("tests/polars/test_l_{i:02}.py"),
                &["polars"],
                "",
                false,
            )
        }))
        .collect();
    let mut cache = TimingCache::new();
    for i in 0..16 {
        cache.insert(format!("tests/pandas/test_p_{i:02}.py"), 2.2);
    }
    for i in 0..18 {
        cache.insert(format!("tests/polars/test_l_{i:02}.py"), 0.95);
    }
    cache.insert(STARTUP_OVERHEAD_KEY.to_string(), 3.4189);

    // Static-only cache: should not prematurely cap at 5 workers on 16-core Windows.
    let sel_static_only = choose_worker_count(&tests, &cache, None, 16, true);
    assert_eq!(sel_static_only.source, JobsSource::AutoTuned);
    assert!(
        sel_static_only.jobs >= 8,
        "expected >= 8 workers for ~52s heavy-import suite, got {} ({})",
        sel_static_only.jobs,
        sel_static_only.describe()
    );
    assert!(sel_static_only.describe().contains("import/collection"));

    // With dynamic worker startup recorded separately (0.50s), scaling stays realistic.
    cache.insert(WORKER_STARTUP_KEY.to_string(), 0.50);
    let sel_both = choose_worker_count(&tests, &cache, None, 16, true);
    assert_eq!(sel_both.source, JobsSource::AutoTuned);
    assert!(
        sel_both.jobs >= 8,
        "expected >= 8 workers with separate worker startup, got {} ({})",
        sel_both.jobs,
        sel_both.describe()
    );
}

#[test]
fn predicted_wall_time_should_not_multiply_collection_overhead_by_workers() {
    let p1 = predicted_wall_time_parts(1, 20.0, 2.0, 0.5, 3.0, 0.35);
    let p4 = predicted_wall_time_parts(4, 20.0, 2.0, 0.5, 3.0, 0.35);
    // Delta in overhead between P=4 and P=1 must be 0.5 * (0.35 * 3) = 0.525s, not 3.5 * 1.05s.
    let work_delta = (20.0 / 4.0) - 20.0;
    let overhead_delta = (p4 - p1) - work_delta;
    assert!(
        (overhead_delta - 0.525).abs() < 1e-6,
        "expected overhead delta 0.525s, got {overhead_delta}"
    );
}

#[test]
fn choose_worker_count_should_align_split_cutoff_with_build_plan() {
    // 4 split-safe files of 2.0s each (8.0s total): at p = 5, cutoff = (8/5) * 1.25 = 2.0,
    // so strict `est > cutoff` splits 0 files and only 4 buckets can be populated.
    let tests: Vec<TestFile> = (0..4)
        .map(|i| {
            make_splittable_test(
                &format!("tests/test_f{i}.py"),
                &[],
                &["test_1", "test_2", "test_3", "test_4"],
                true,
            )
        })
        .collect();
    let mut cache = TimingCache::new();
    for i in 0..4 {
        let key = format!("tests/test_f{i}.py");
        cache.insert(key.clone(), 2.0);
        for n in 1..=4 {
            cache.insert(format!("{key}::test_{n}"), 0.5);
        }
    }
    let opts = SplitOptions {
        enabled: true,
        threshold: DEFAULT_SPLIT_THRESHOLD,
    };

    for is_windows in [false, true] {
        let sel_5 = choose_worker_count_with_split(&tests, &cache, None, 5, is_windows, opts);
        assert_eq!(sel_5.jobs, 4, "is_windows={is_windows}: {sel_5:?}");
        let plan_5 = build_plan_with_options(&tests, &cache, sel_5.jobs, opts);
        assert_eq!(plan_5.split_files, 0);
        assert_eq!(plan_5.parallel_buckets.len(), sel_5.jobs);

        let sel_8 = choose_worker_count_with_split(&tests, &cache, None, 8, is_windows, opts);
        let expected_8 = if is_windows { 6 } else { 8 };
        assert_eq!(sel_8.jobs, expected_8, "is_windows={is_windows}: {sel_8:?}");
        let plan_8 = build_plan_with_options(&tests, &cache, sel_8.jobs, opts);
        assert_eq!(plan_8.split_files, 4);
        assert_eq!(plan_8.parallel_buckets.len(), sel_8.jobs);
    }
}

#[test]
fn choose_worker_count_should_account_for_duplicated_import_costs() {
    let mut tests = Vec::new();
    let mut cache = TimingCache::new();
    for i in 0..16 {
        let key = format!("tests/pandas/test_p_{i:02}.py");
        tests.push(make_test(&key, &["pandas"], "", false));
        cache.insert(key, 1.0);
    }
    for i in 0..18 {
        let key = format!("tests/polars/test_l_{i:02}.py");
        tests.push(make_test(&key, &["polars"], "", false));
        cache.insert(key, 0.31);
    }
    cache.insert(WORKER_STARTUP_KEY.to_string(), 0.47);
    cache.insert(BASE_COLLECTION_KEY.to_string(), 0.04);
    cache.insert(format!("{IMPORT_COST_PREFIX}pandas"), 0.92);
    cache.insert(format!("{IMPORT_COST_PREFIX}polars"), 1.04);

    let sel_with_costs = choose_worker_count(&tests, &cache, None, 16, true);
    let mut legacy_cache = cache.clone();
    legacy_cache.retain(|k, _| !k.starts_with(IMPORT_COST_PREFIX));
    legacy_cache.insert(STARTUP_OVERHEAD_KEY.to_string(), 1.64);
    let sel_legacy = choose_worker_count(&tests, &legacy_cache, None, 16, true);

    assert!(
        sel_with_costs.jobs < sel_legacy.jobs,
        "import-cost-aware tuning ({}) should select fewer workers than legacy constant-overhead model ({})",
        sel_with_costs.jobs,
        sel_legacy.jobs
    );
}

#[test]
fn choose_worker_count_should_support_partial_import_cost_coverage() {
    let mut tests = Vec::new();
    let mut cache = TimingCache::new();
    for i in 0..16 {
        let key = format!("tests/pandas/test_p_{i:02}.py");
        tests.push(make_test(&key, &["bizapp", "pandas"], "", false));
        cache.insert(key, 1.0);
    }
    for i in 0..18 {
        let key = format!("tests/polars/test_l_{i:02}.py");
        tests.push(make_test(&key, &["bizapp", "polars"], "", false));
        cache.insert(key, 0.31);
    }
    for i in 0..12 {
        let key = format!("tests/ref/test_r_{i:02}.py");
        tests.push(make_test(&key, &["bizapp", "openpyxl"], "", false));
        cache.insert(key, 0.14);
    }
    // Add one file with an uncached library plus ubiquitous uncached `bizapp`.
    tests.push(make_test(
        "tests/misc/test_new.py",
        &["bizapp", "newlib"],
        "",
        false,
    ));
    cache.insert("tests/misc/test_new.py".to_string(), 0.20);
    cache.insert(WORKER_STARTUP_KEY.to_string(), 0.47);
    cache.insert(BASE_COLLECTION_KEY.to_string(), 0.04);
    cache.insert(format!("{IMPORT_COST_PREFIX}pandas"), 0.92);
    cache.insert(format!("{IMPORT_COST_PREFIX}polars"), 1.04);
    cache.insert(format!("{IMPORT_COST_PREFIX}openpyxl"), 0.50);

    let sel_partial = choose_worker_count(&tests, &cache, None, 16, true);
    let mut full_cache = cache.clone();
    full_cache.insert(format!("{IMPORT_COST_PREFIX}newlib"), 0.0);
    let sel_full = choose_worker_count(&tests, &full_cache, None, 16, true);

    // 3 of 4 non-ubiquitous imports are cached (75% >= 50%), and ubiquitous `bizapp`
    // is ignored in the denominator, so the import-cost model remains active.
    assert_eq!(sel_partial.jobs, sel_full.jobs);
    assert!(sel_partial.describe().contains("import/collection"));
}

#[test]
fn planner_auto_tuning_should_match_full_scan_on_small_and_large_core_counts() {
    fn synthetic_suite(files: usize, heavy_family: &str) -> (Vec<TestFile>, TimingCache) {
        let mut tests = Vec::new();
        let mut cache = TimingCache::new();
        for i in 0..files {
            let key = format!("tests/test_{i:04}.py");
            let imports = if i % 3 == 0 {
                vec![heavy_family.to_string(), "common".to_string()]
            } else if i % 3 == 1 {
                vec!["light".to_string(), "common".to_string()]
            } else {
                vec!["common".to_string()]
            };
            tests.push(make_test(
                &key,
                &imports.iter().map(String::as_str).collect::<Vec<_>>(),
                "tests",
                false,
            ));
            cache.insert(
                key,
                if i % 5 == 0 {
                    0.9 + (i % 7) as f64 * 0.07
                } else {
                    0.08 + (i % 11) as f64 * 0.01
                },
            );
        }
        cache.insert(WORKER_STARTUP_KEY.to_string(), 0.42);
        cache.insert(BASE_COLLECTION_KEY.to_string(), 0.05);
        cache.insert(format!("{IMPORT_COST_PREFIX}common"), 0.01);
        cache.insert(format!("{IMPORT_COST_PREFIX}light"), 0.12);
        cache.insert(format!("{IMPORT_COST_PREFIX}{heavy_family}"), 0.95);
        (tests, cache)
    }

    let opts = SplitOptions::default();
    let (tests, cache) = synthetic_suite(180, "pandas");
    for cores in [8usize, 16, 32, 64] {
        for is_windows in [false, true] {
            let optimized =
                choose_worker_count_internal(&tests, &cache, None, cores, is_windows, opts, None);
            let full = choose_worker_count_internal_with_mode(
                &tests,
                &cache,
                None,
                cores,
                is_windows,
                opts,
                SearchMode::FullScan,
                None,
            );
            assert_eq!(
                optimized.0.jobs, full.0.jobs,
                "small-core parity mismatch cores={cores} windows={is_windows}"
            );
            assert_eq!(optimized.0.predicted_secs, full.0.predicted_secs);
            assert_eq!(
                optimized.0.collection_overhead_secs,
                full.0.collection_overhead_secs
            );
        }
    }

    let (large_tests, large_cache) = synthetic_suite(900, "pandas");
    for cores in [128usize, 256] {
        let optimized = choose_worker_count_internal(
            &large_tests,
            &large_cache,
            None,
            cores,
            false,
            opts,
            None,
        );
        let full = choose_worker_count_internal_with_mode(
            &large_tests,
            &large_cache,
            None,
            cores,
            false,
            opts,
            SearchMode::FullScan,
            None,
        );
        assert_eq!(
            optimized.0.jobs, full.0.jobs,
            "large-core parity mismatch cores={cores}"
        );
        assert_eq!(optimized.0.predicted_secs, full.0.predicted_secs);
    }
}

#[test]
fn planner_auto_tuning_import_sum_should_be_deterministic_across_repeated_runs() {
    let mut tests = Vec::new();
    let mut cache = TimingCache::new();
    for i in 0..120 {
        let key = format!("tests/test_{i:03}.py");
        let imports: Vec<String> = vec![
            format!("lib{}", i % 17),
            format!("shared{}", i % 5),
            "common".to_string(),
        ];
        let refs: Vec<&str> = imports.iter().map(String::as_str).collect();
        tests.push(make_test(&key, &refs, "tests", false));
        cache.insert(key, 0.1 + (i % 9) as f64 * 0.03);
    }
    cache.insert(WORKER_STARTUP_KEY.to_string(), 0.45);
    cache.insert(BASE_COLLECTION_KEY.to_string(), 0.04);
    cache.insert(format!("{IMPORT_COST_PREFIX}common"), 0.01);
    for i in 0..17 {
        cache.insert(
            format!("{IMPORT_COST_PREFIX}lib{i}"),
            0.02 + i as f64 * 0.013,
        );
    }
    for i in 0..5 {
        cache.insert(
            format!("{IMPORT_COST_PREFIX}shared{i}"),
            0.07 + i as f64 * 0.017,
        );
    }
    let first = choose_worker_count_internal(
        &tests,
        &cache,
        None,
        64,
        false,
        SplitOptions::default(),
        None,
    );
    for _ in 0..8 {
        let again = choose_worker_count_internal(
            &tests,
            &cache,
            None,
            64,
            false,
            SplitOptions::default(),
            None,
        );
        assert_eq!(first.0.jobs, again.0.jobs);
        assert_eq!(first.0.predicted_secs, again.0.predicted_secs);
        assert_eq!(
            first.0.collection_overhead_secs,
            again.0.collection_overhead_secs
        );
    }
}

#[test]
fn planner_auto_tuning_should_not_panic_when_max_workers_is_one() {
    let tests = vec![make_test("tests/test_only.py", &["pandas"], "tests", false)];
    let mut cache = TimingCache::new();
    cache.insert("tests/test_only.py".to_string(), 1.5);
    cache.insert(WORKER_STARTUP_KEY.to_string(), 0.4);
    cache.insert(BASE_COLLECTION_KEY.to_string(), 0.05);
    cache.insert(format!("{IMPORT_COST_PREFIX}pandas"), 0.9);

    let single_core = choose_worker_count_internal(
        &tests,
        &cache,
        None,
        1,
        false,
        SplitOptions::default(),
        None,
    )
    .0;
    assert_eq!(single_core.jobs, 1);

    let single_unit_multi_core = choose_worker_count_internal(
        &tests,
        &cache,
        None,
        8,
        false,
        SplitOptions::default(),
        None,
    )
    .0;
    assert_eq!(single_unit_multi_core.jobs, 1);
}

#[test]
fn import_cost_tuning_should_rebuild_units_when_split_coalescing_cap_changes() {
    // Issue #206: 1 splittable file with 20 units (10.0s total) + 1 small file (0.1s).
    // At p=2..4, 20 > p*4 coalesces to 2 chunks (3 total units); at p>=5, 20 <= p*4
    // expands to 21 total units. Evaluator must rebuild units_p when the chunk cap changes.
    let mut big = make_test("tests/test_big.py", &["pkg"], "tests", false);
    big.split_safe = true;
    for i in 0..20 {
        big.test_nodes
            .insert(format!("tests/test_big.py::test_{i:02}"));
    }
    let small = make_test("tests/test_small.py", &[], "tests", false);
    let tests = vec![big, small];

    let mut cache = TimingCache::new();
    cache.insert("tests/test_big.py".to_string(), 10.0);
    for i in 0..20 {
        cache.insert(format!("tests/test_big.py::test_{i:02}"), 0.5);
    }
    cache.insert("tests/test_small.py".to_string(), 0.1);
    cache.insert(WORKER_STARTUP_KEY.to_string(), 0.15);
    cache.insert(BASE_COLLECTION_KEY.to_string(), 0.02);
    cache.insert(format!("{IMPORT_COST_PREFIX}pkg"), 0.05);

    let (selection, plan) = super::choose_workers_and_build_plan(
        &tests,
        &cache,
        None,
        8,
        false,
        SplitOptions::default(),
        None,
    );
    assert!(
        selection.jobs >= 5,
        "expected import-cost auto-tuner to consider p >= 5 after coalescing lifts, got {:?}",
        selection
    );
    assert_eq!(plan.parallel_buckets.len(), selection.jobs);
    assert_eq!(plan.work_units.len(), 21);
}

#[test]
fn import_cost_model_should_exclude_local_test_packages_from_coverage_denominator() {
    // Issue #223: a local test package (`tests` with `tests/__init__.py`) stays in
    // `affinity_imports` for intra-suite grouping but is excluded from `__meta__/import_cost/`
    // by #190; it must not drag non-ubiquitous coverage below 50% and disable the model.
    let tmp = crate::process::TempDir::create().expect("temp dir");
    std::fs::create_dir_all(tmp.path().join("tests")).expect("mkdir tests");
    std::fs::write(tmp.path().join("tests").join("__init__.py"), "").expect("write __init__");
    std::fs::create_dir_all(tmp.path().join("helpers")).expect("mkdir helpers");
    std::fs::write(tmp.path().join("helpers").join("__init__.py"), "").expect("write __init__");

    let tests = vec![
        make_test("tests/test_a.py", &["heavy_lib", "tests"], "tests", false),
        make_test("tests/test_b.py", &["heavy_lib", "tests"], "tests", false),
        make_test("helpers/test_c.py", &["helpers"], "helpers", false),
        make_test("helpers/test_d.py", &["helpers"], "helpers", false),
    ];

    let mut cache = TimingCache::new();
    for t in &tests {
        cache.insert(t.key.clone(), 0.5);
    }
    cache.insert(WORKER_STARTUP_KEY.to_string(), 0.15);
    cache.insert(BASE_COLLECTION_KEY.to_string(), 0.05);
    // Only external `heavy_lib` has a cached import cost; local test packages `tests` and
    // `helpers` are excluded (so without excluding them, coverage would be 1/3 = 33% < 50%).
    cache.insert(format!("{IMPORT_COST_PREFIX}heavy_lib"), 1.5);
    // Give the fallback constant-overhead model a tiny value so we can observe the
    // import-cost model's `collection_overhead_secs` (>= 1.5s) being chosen.
    cache.insert(crate::cache::STARTUP_OVERHEAD_KEY.to_string(), 0.20);

    let (selection, _plan) = super::choose_workers_and_build_plan(
        &tests,
        &cache,
        None,
        4,
        false,
        SplitOptions::default(),
        Some(tmp.path()),
    );
    assert!(
        selection.collection_overhead_secs.unwrap_or(0.0) >= 1.5,
        "expected import-cost model to stay active when only local test packages lack import_cost entries, got {:?}",
        selection
    );
}

#[test]
fn choose_worker_count_should_not_shrink_medium_or_large_suites_under_high_startup() {
    // Issue #237: medium pure-Python suite (~11s test work, 1.07s startup on battery)
    // and heavy-import excel-style suite (~37s test work, 1.48s startup) on 12 logical
    // cores must not shrink down to 4 workers below the 6-worker cold default.
    let med_tests: Vec<TestFile> = (0..60)
        .map(|i| make_test(&format!("tests/test_{i:03}.py"), &[], "", false))
        .collect();
    let mut med_cache = TimingCache::new();
    for t in &med_tests {
        med_cache.insert(t.key.clone(), 0.18);
    }
    med_cache.insert(WORKER_STARTUP_KEY.to_string(), 1.07);
    med_cache.insert(BASE_COLLECTION_KEY.to_string(), 0.25);
    let med_sel = choose_worker_count(&med_tests, &med_cache, None, 12, true);
    assert!(
        med_sel.jobs >= 6,
        "medium suite should not shrink below cold default (6w), got {:?}",
        med_sel
    );

    let mut excel_tests = Vec::new();
    let mut excel_cache = TimingCache::new();
    for i in 0..20 {
        let key = format!("tests/pandas/test_p_{i:02}.py");
        excel_tests.push(make_test(&key, &["pandas"], "", false));
        excel_cache.insert(key, 1.2);
    }
    for i in 0..20 {
        let key = format!("tests/polars/test_l_{i:02}.py");
        excel_tests.push(make_test(&key, &["polars"], "", false));
        excel_cache.insert(key, 0.65);
    }
    excel_cache.insert(WORKER_STARTUP_KEY.to_string(), 1.48);
    excel_cache.insert(BASE_COLLECTION_KEY.to_string(), 0.10);
    excel_cache.insert(format!("{IMPORT_COST_PREFIX}pandas"), 1.60);
    excel_cache.insert(format!("{IMPORT_COST_PREFIX}polars"), 1.20);
    let excel_sel = choose_worker_count(&excel_tests, &excel_cache, None, 12, true);
    assert!(
        excel_sel.jobs >= 6 && excel_sel.jobs <= 10,
        "heavy-import excel-scale suite should scale into 6..=10w instead of shrinking to 4w, got {:?}",
        excel_sel
    );
}

#[test]
fn choose_worker_count_should_preserve_modest_worker_counts_for_small_and_heavy_import_suites() {
    // Issue #237: small pure-Python suites (~3s test work) and small heavy-import suites
    // must avoid over-spawning all 12 logical cores.
    let small_tests: Vec<TestFile> = (0..22)
        .map(|i| make_test(&format!("tests/test_{i:02}.py"), &["flask"], "", false))
        .collect();
    let mut small_cache = TimingCache::new();
    for t in &small_tests {
        small_cache.insert(t.key.clone(), 0.14);
    }
    small_cache.insert(WORKER_STARTUP_KEY.to_string(), 0.42);
    small_cache.insert(BASE_COLLECTION_KEY.to_string(), 0.07);
    let small_sel = choose_worker_count(&small_tests, &small_cache, None, 12, true);
    assert!(
        (3..=6).contains(&small_sel.jobs),
        "small suite should pick 3..=6 workers on 12-core Windows, got {:?}",
        small_sel
    );

    let synth_tests: Vec<TestFile> = (0..10)
        .map(|i| {
            make_test(
                &format!("tests/heavy/test_h_{i:02}.py"),
                &["heavy"],
                "",
                false,
            )
        })
        .chain((0..10).map(|i| make_test(&format!("tests/unit/test_u_{i:02}.py"), &[], "", false)))
        .collect();
    let mut synth_cache = TimingCache::new();
    for t in &synth_tests {
        synth_cache.insert(t.key.clone(), 0.16);
    }
    synth_cache.insert(WORKER_STARTUP_KEY.to_string(), 0.38);
    synth_cache.insert(BASE_COLLECTION_KEY.to_string(), 0.02);
    synth_cache.insert(format!("{IMPORT_COST_PREFIX}heavy"), 0.50);
    let synth_sel = choose_worker_count(&synth_tests, &synth_cache, None, 12, true);
    assert!(
        (3..=6).contains(&synth_sel.jobs),
        "small heavy-import suite should avoid 12w oversubscription, got {:?}",
        synth_sel
    );
}
