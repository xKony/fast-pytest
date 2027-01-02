use std::collections::BTreeMap;
use std::sync::Arc;

use crate::cache::{cached_import_costs, TimingCache, IMPORT_COST_PREFIX};
use crate::discovery::TestFile;
use crate::imports::import_idf_weight;

use super::intern::{
    build_packing_context_for_tests, build_packing_context_for_units, compute_unit_import_meta,
    sort_interned_units_lpt, BitTable, PackingBuilder,
};
use super::packing::{
    bucket_score_interned, pack_work_units_interned, score_work_units_interned, BucketBitTables,
    PackScratch,
};
use super::tests_plan::make_test;
use super::{build_plan, estimate_file_duration, Bucket, FileProfile, WorkUnit};

#[test]
fn build_plan_should_use_all_requested_buckets_on_shared_import_suite() {
    let mut tests = Vec::new();
    let mut cache = TimingCache::new();
    for i in 0..16 {
        let key = format!("tests/pandas_reports/test_pandas_{i:02}.py");
        tests.push(make_test(&key, &["bizapp", "pandas"], "tests", false));
        cache.insert(key, 1.75 + (i as f64) * 0.09);
    }
    for i in 0..18 {
        let key = format!("tests/polars_etl/test_polars_{i:02}.py");
        tests.push(make_test(&key, &["bizapp", "polars"], "tests", false));
        cache.insert(key, 0.55 + (i as f64) * 0.02);
    }
    for i in 0..12 {
        let key = format!("tests/ref/test_ref_{i:02}.py");
        tests.push(make_test(&key, &["bizapp"], "tests", false));
        cache.insert(key, 0.25);
    }
    for i in 0..24 {
        let key = format!("tests/unit/test_unit_{i:02}.py");
        tests.push(make_test(&key, &["bizapp"], "tests", false));
        cache.insert(key, 0.08);
    }

    let total: f64 = cache.values().sum();
    let target = total / 8.0;
    let plan = build_plan(&tests, &cache, 8);

    assert_eq!(plan.parallel_buckets.len(), 8);
    let max_est = plan
        .parallel_buckets
        .iter()
        .map(|b| b.estimated_secs)
        .fold(0.0_f64, f64::max);
    assert!(
        max_est <= target * 1.15,
        "expected max shard <= {:.2}s (1.15x target {:.2}s), got {:.2}s",
        target * 1.15,
        target,
        max_est
    );
}

#[test]
fn build_plan_should_penalize_duplicating_claimed_heavy_import_into_other_bucket() {
    let build_ctx = |costs: &BTreeMap<String, f64>| {
        let mut builder = PackingBuilder::new(2);
        let m0 = builder.push_unit("tests/polars_next.py", &[], 0.5, ["bizapp", "polars"], "");
        let m1 = builder.push_unit("tests/pandas_seed.py", &[], 1.0, ["bizapp", "pandas"], "");
        let (mut ctx, units) = builder.finish(vec![m0, m1], costs);
        // Fix explicit weights to mirror ubiquitous `bizapp` (0.0) and heavy libs.
        let id_of = |name: &str| {
            ctx.import_names
                .iter()
                .position(|&n| n == name)
                .expect("import id")
        };
        ctx.import_weights[id_of("bizapp")] = 0.0;
        ctx.import_weights[id_of("pandas")] = 1.4;
        ctx.import_weights[id_of("polars")] = 1.3;
        let mut unit = units[0];
        let (dom, empty_secs, total_w, has_unk) =
            compute_unit_import_meta(&ctx, ctx.unit_import_ids(&unit));
        unit.dominant_unknown = dom;
        unit.empty_import_secs = empty_secs;
        unit.total_weight = total_w;
        unit.has_unknown_positive_import = has_unk;
        let (bizapp, pandas, polars) = (id_of("bizapp"), id_of("pandas"), id_of("polars"));
        (ctx, unit, bizapp, pandas, polars)
    };

    let empty_costs = BTreeMap::new();
    let (ctx, polars_unit, bizapp, pandas, polars) = build_ctx(&empty_costs);
    let mut bucket_imports = BitTable::new(2, ctx.num_imports());
    bucket_imports.insert(0, bizapp);
    bucket_imports.insert(0, pandas);
    bucket_imports.insert(1, bizapp);
    bucket_imports.insert(1, polars);
    let empty_conftests = BitTable::new(2, 0);
    let mut claimed = BitTable::new(1, ctx.num_imports());
    claimed.insert(0, bizapp);
    claimed.insert(0, pandas);
    claimed.insert(0, polars);
    let unclaimed = BitTable::new(1, ctx.num_imports());

    let claimed_tables = BucketBitTables {
        imports: &bucket_imports,
        conftests: &empty_conftests,
        claimed: &claimed,
    };
    let unclaimed_tables = BucketBitTables {
        imports: &bucket_imports,
        conftests: &empty_conftests,
        claimed: &unclaimed,
    };

    let score_b0 = bucket_score_interned(0, 2.0, &ctx, &claimed_tables, &polars_unit, 4.0, 4.6);
    let score_b1 = bucket_score_interned(1, 2.0, &ctx, &claimed_tables, &polars_unit, 4.0, 4.6);
    let score_no_penalty =
        bucket_score_interned(0, 2.0, &ctx, &unclaimed_tables, &polars_unit, 4.0, 4.6);

    assert!(score_b1 < score_b0);
    assert!(score_b0 > score_no_penalty);
    // Ubiquitous bizapp carries weight 0.0, so b0 gets no overlap credit at all.
    assert!((score_no_penalty - 2.0).abs() < 1e-9);

    // When measured import cost is known for `polars`, add it directly instead of
    // layering the flat IDF duplicate penalty on top.
    let known_costs = BTreeMap::from([("polars".to_string(), 1.04)]);
    let (ctx_known, polars_known, _, _, _) = build_ctx(&known_costs);
    let score_known =
        bucket_score_interned(0, 2.0, &ctx_known, &claimed_tables, &polars_known, 4.0, 4.6);
    assert!(
        (score_known - 3.04).abs() < 1e-9,
        "expected 2.0 + 1.04 = 3.04, got {score_known}"
    );
}

#[test]
fn build_plan_should_not_merge_distinct_heavy_imports_due_to_ubiquitous_package() {
    let mut tests = Vec::new();
    let mut cache = TimingCache::new();
    // Mirror {common, pandas}, {common, polars}, and {common} where `common` is ubiquitous.
    for i in 0..4 {
        let key = format!("tests/pandas/test_p_{i:02}.py");
        tests.push(make_test(&key, &["common", "pandas"], "tests", false));
        cache.insert(key, 1.0);
    }
    for i in 0..4 {
        let key = format!("tests/polars/test_l_{i:02}.py");
        tests.push(make_test(&key, &["common", "polars"], "tests", false));
        cache.insert(key, 1.0);
    }
    for i in 0..8 {
        let key = format!("tests/unit/test_u_{i:02}.py");
        tests.push(make_test(&key, &["common"], "tests", false));
        cache.insert(key, 0.5);
    }
    // Add one file without `common` so `common` has small nonzero IDF weight (16/17).
    tests.push(make_test("tests/smoke/test_smoke.py", &[], "", false));
    cache.insert("tests/smoke/test_smoke.py".to_string(), 0.2);

    let plan = build_plan(&tests, &cache, 3);
    assert_eq!(plan.parallel_buckets.len(), 3);

    for bucket in &plan.parallel_buckets {
        let has_pandas = bucket.files.iter().any(|f| f.contains("/pandas/"));
        let has_polars = bucket.files.iter().any(|f| f.contains("/polars/"));
        assert!(
            !(has_pandas && has_polars),
            "ubiquitous package caused pandas and polars to merge: {bucket:?}"
        );
    }

    let pandas_bucket = plan
        .parallel_buckets
        .iter()
        .find(|b| b.files.iter().any(|f| f.contains("/pandas/")))
        .expect("pandas bucket");
    assert_eq!(
        pandas_bucket
            .files
            .iter()
            .filter(|f| f.contains("/pandas/"))
            .count(),
        4
    );
    let polars_bucket = plan
        .parallel_buckets
        .iter()
        .find(|b| b.files.iter().any(|f| f.contains("/polars/")))
        .expect("polars bucket");
    assert_eq!(
        polars_bucket
            .files
            .iter()
            .filter(|f| f.contains("/polars/"))
            .count(),
        4
    );
}

#[test]
fn compute_import_weights_should_count_distinct_files_not_split_nodes() {
    let mut units = Vec::new();
    for i in 0..50 {
        units.push(WorkUnit {
            target: format!("tests/test_pandas_big.py::test_{i:02}"),
            grouped_targets: Vec::new(),
            estimated_secs: 0.2,
            affinity_imports: Arc::from(["pandas".to_string()]),
            conftest_dir: String::new(),
        });
    }
    units.push(WorkUnit {
        target: "tests/test_pandas_small.py".to_string(),
        grouped_targets: Vec::new(),
        estimated_secs: 0.5,
        affinity_imports: Arc::from(["pandas".to_string()]),
        conftest_dir: String::new(),
    });
    for i in 0..3 {
        units.push(WorkUnit {
            target: format!("tests/test_helper_{i}.py"),
            grouped_targets: Vec::new(),
            estimated_secs: 0.5,
            affinity_imports: Arc::from(["helper".to_string()]),
            conftest_dir: String::new(),
        });
    }
    for i in 0..16 {
        units.push(WorkUnit {
            target: format!("tests/test_unit_{i}.py"),
            grouped_targets: Vec::new(),
            estimated_secs: 0.1,
            affinity_imports: Arc::from([]),
            conftest_dir: String::new(),
        });
    }

    // 21 distinct files: pandas appears in 2, helper appears in 3.
    let (ctx, _) = build_packing_context_for_units(&units, &BTreeMap::new());
    let pandas_id = ctx
        .import_names
        .iter()
        .position(|&n| n == "pandas")
        .expect("pandas id");
    let helper_id = ctx
        .import_names
        .iter()
        .position(|&n| n == "helper")
        .expect("helper id");
    let pandas_w = ctx.import_weights[pandas_id];
    let helper_w = ctx.import_weights[helper_id];
    assert!((pandas_w - import_idf_weight(2, 21)).abs() < 1e-9);
    assert!(
        pandas_w > helper_w,
        "expected pandas weight ({pandas_w}) > helper weight ({helper_w})"
    );
}

#[test]
fn build_plan_should_isolate_heavy_imports_when_import_costs_are_cached() {
    let mut tests = Vec::new();
    let mut cache = TimingCache::new();
    for i in 0..16 {
        let key = format!("tests/pandas/test_p_{i:02}.py");
        tests.push(make_test(&key, &["bizapp", "pandas"], "tests", false));
        cache.insert(key, 1.0);
    }
    for i in 0..18 {
        let key = format!("tests/polars/test_l_{i:02}.py");
        tests.push(make_test(&key, &["bizapp", "polars"], "tests", false));
        cache.insert(key, 0.31);
    }
    for i in 0..12 {
        let key = format!("tests/ref/test_r_{i:02}.py");
        tests.push(make_test(&key, &["bizapp", "openpyxl"], "tests", false));
        cache.insert(key, 0.14);
    }
    for i in 0..24 {
        let key = format!("tests/unit/test_u_{i:02}.py");
        tests.push(make_test(&key, &["bizapp"], "tests", false));
        cache.insert(key, 0.015);
    }
    cache.insert(format!("{IMPORT_COST_PREFIX}bizapp"), 0.01);
    cache.insert(format!("{IMPORT_COST_PREFIX}pandas"), 0.92);
    cache.insert(format!("{IMPORT_COST_PREFIX}polars"), 1.04);
    cache.insert(format!("{IMPORT_COST_PREFIX}openpyxl"), 0.50);

    let plan = build_plan(&tests, &cache, 4);
    assert_eq!(plan.parallel_buckets.len(), 4);

    // `polars` fits on a single shard; it should not spill into a `pandas` shard.
    let polars_buckets = plan
        .parallel_buckets
        .iter()
        .filter(|b| b.files.iter().any(|f| f.contains("/polars/")))
        .count();
    assert_eq!(
        polars_buckets, 1,
        "expected all polars tests in 1 shard: {:?}",
        plan.parallel_buckets
    );
    for b in &plan.parallel_buckets {
        let has_pandas = b.files.iter().any(|f| f.contains("/pandas/"));
        let has_polars = b.files.iter().any(|f| f.contains("/polars/"));
        assert!(
            !(has_pandas && has_polars),
            "pandas and polars should not mix when import costs are known: {b:?}"
        );
        assert!(b.import_overhead_secs > 0.0);
    }
}

#[test]
fn build_plan_should_not_mix_distinct_heavy_families_without_import_costs() {
    let mut tests = Vec::new();
    let mut cache = TimingCache::new();
    for i in 0..16 {
        let key = format!("tests/pandas/test_pandas_report_{i:02}.py");
        tests.push(make_test(&key, &["bizapp", "pandas"], "tests", false));
        cache.insert(key, 1.75 + (i as f64) * 0.09);
    }
    for i in 0..18 {
        let key = format!("tests/polars/test_polars_pipeline_{i:02}.py");
        tests.push(make_test(&key, &["bizapp", "polars"], "tests", false));
        cache.insert(key, 0.55 + (i as f64) * 0.02);
    }
    for i in 0..12 {
        let key = format!("tests/ref/test_ref_verify_{i:02}.py");
        tests.push(make_test(&key, &["bizapp", "openpyxl"], "tests", false));
        cache.insert(key, 0.25);
    }
    for i in 0..24 {
        let key = format!("tests/unit/test_unit_{i:02}.py");
        tests.push(make_test(&key, &["bizapp"], "tests", false));
        cache.insert(key, 0.08);
    }

    // At 9 shards (matching bench/.excel-suite auto), pandas/polars/openpyxl each have
    // room for dedicated shards and must never spill stray files across families.
    let plan_9 = build_plan(&tests, &cache, 9);
    assert_eq!(plan_9.parallel_buckets.len(), 9);
    for bucket in &plan_9.parallel_buckets {
        let families = [
            bucket.files.iter().any(|f| f.contains("/pandas/")),
            bucket.files.iter().any(|f| f.contains("/polars/")),
            bucket.files.iter().any(|f| f.contains("/ref/")),
        ]
        .into_iter()
        .filter(|present| *present)
        .count();
        assert!(
            families <= 1,
            "expected no cross-family heavy-import mixing at 9 shards: {bucket:?}"
        );
    }

    // At 4 shards, pandas and polars must stay cleanly separated instead of spilling
    // stray single files onto each other's shards.
    let plan_4 = build_plan(&tests, &cache, 4);
    assert_eq!(plan_4.parallel_buckets.len(), 4);
    for bucket in &plan_4.parallel_buckets {
        let has_pandas = bucket.files.iter().any(|f| f.contains("/pandas/"));
        let has_polars = bucket.files.iter().any(|f| f.contains("/polars/"));
        assert!(
            !(has_pandas && has_polars),
            "expected pandas and polars separated at 4 shards: {bucket:?}"
        );
    }
}

#[test]
fn score_work_units_interned_should_match_full_bucket_packing() {
    let mut tests = Vec::new();
    let mut cache = TimingCache::new();
    let libs = ["pandas", "polars", "numpy", "openpyxl", "scipy"];
    for i in 0..40 {
        let lib_a = libs[i % libs.len()];
        let lib_b = libs[(i + 1) % libs.len()];
        let key = format!("tests/test_{i:02}.py");
        let imps = if i % 3 == 0 {
            vec![lib_a, lib_b]
        } else {
            vec![lib_a]
        };
        let conftest = if i % 2 == 0 { "tests" } else { "" };
        tests.push(make_test(&key, &imps, conftest, false));
        cache.insert(key, 0.2 + (i % 7) as f64 * 0.15);
    }
    cache.insert(format!("{IMPORT_COST_PREFIX}pandas"), 0.90);
    cache.insert(format!("{IMPORT_COST_PREFIX}polars"), 1.05);
    cache.insert(format!("{IMPORT_COST_PREFIX}numpy"), 0.35);

    let import_costs = cached_import_costs(&cache);
    let parallel_tests: Vec<&TestFile> = tests.iter().collect();
    let profiles: Vec<FileProfile<'_>> = tests
        .iter()
        .map(|t| FileProfile {
            est: estimate_file_duration(t, &cache),
            split: None,
        })
        .collect();
    let (ctx, mut units) =
        build_packing_context_for_tests(&parallel_tests, &profiles, &import_costs);
    sort_interned_units_lpt(&mut units);

    let mut score_scratch = PackScratch::new(12, ctx.num_imports(), ctx.num_conftests(), false);
    let mut full_scratch = PackScratch::new(12, ctx.num_imports(), ctx.num_conftests(), true);

    for p in 2..=12 {
        let summary = score_work_units_interned(&ctx, &units, p, &mut score_scratch);
        let buckets = pack_work_units_interned(&ctx, &units, p, &mut full_scratch);
        let expected_max_proj = buckets
            .iter()
            .map(Bucket::projected_secs)
            .fold(0.0_f64, f64::max);
        let expected_max_imp = buckets
            .iter()
            .map(|b| b.import_overhead_secs)
            .fold(0.0_f64, f64::max);
        let expected_total_imp: f64 = buckets.iter().map(|b| b.import_overhead_secs).sum();
        assert!((summary.max_projected - expected_max_proj).abs() < 1e-12);
        assert!((summary.max_import_overhead - expected_max_imp).abs() < 1e-12);
        assert!((summary.total_bucket_imports - expected_total_imp).abs() < 1e-12);
    }
}

#[test]
fn build_plan_should_sort_static_bucket_files_in_pytest_order_while_keeping_lpt_work_units() {
    let tests = vec![
        make_test("tests/test_other.py", &["pkg_other"], "", false),
        make_test("tests/test_table.py", &["rich"], "", false),
        make_test("tests/test_box.py", &["rich"], "", false),
        make_test("tests/a-b/test_2.py", &["rich"], "", false),
        make_test("tests/a/test_1.py", &["rich"], "", false),
        make_test("tests/test_a.py", &["rich"], "", false),
        make_test("tests/test_a/test_3.py", &["rich"], "", false),
    ];
    let mut cache = TimingCache::new();
    cache.insert("tests/test_other.py".to_string(), 6.0);
    // Assign descending durations opposite to pytest's alphabetical order.
    cache.insert("tests/test_table.py".to_string(), 2.0);
    cache.insert("tests/test_box.py".to_string(), 1.5);
    cache.insert("tests/test_a.py".to_string(), 1.0);
    cache.insert("tests/test_a/test_3.py".to_string(), 0.8);
    cache.insert("tests/a-b/test_2.py".to_string(), 0.5);
    cache.insert("tests/a/test_1.py".to_string(), 0.2);

    let plan = build_plan(&tests, &cache, 2);
    assert_eq!(plan.parallel_buckets.len(), 2);

    // Dynamic work queue must remain in LPT (slowest-first) order.
    let work_unit_targets: Vec<&str> = plan.work_units.iter().map(|u| u.target.as_str()).collect();
    assert_eq!(
        work_unit_targets,
        vec![
            "tests/test_other.py",
            "tests/test_table.py",
            "tests/test_box.py",
            "tests/test_a.py",
            "tests/test_a/test_3.py",
            "tests/a-b/test_2.py",
            "tests/a/test_1.py",
        ]
    );

    // Finalized static bucket must be sorted in pytest's directory-entry collection order.
    let rich_bucket = plan
        .parallel_buckets
        .iter()
        .find(|b| b.files.iter().any(|f| f == "tests/test_table.py"))
        .expect("rich bucket");
    assert_eq!(
        rich_bucket.files,
        vec![
            "tests/a/test_1.py".to_string(),
            "tests/a-b/test_2.py".to_string(),
            "tests/test_a/test_3.py".to_string(),
            "tests/test_a.py".to_string(),
            "tests/test_box.py".to_string(),
            "tests/test_table.py".to_string(),
        ]
    );
}

#[test]
fn build_plan_should_sort_split_node_ids_lexicographically_within_static_shard() {
    let tests = vec![
        super::tests_plan::make_splittable_test(
            "tests/test_big.py",
            &["pandas"],
            &["test_a", "test_b", "test_c", "test_d"],
            true,
        ),
        make_test("tests/test_other.py", &["polars"], "", false),
        make_test("tests/test_zebra.py", &["pandas"], "", false),
    ];
    let mut cache = TimingCache::new();
    // Total = 16.0s across 2 workers -> split cutoff = 8.0 * 1.25 = 10.0s, so 12.0s splits.
    cache.insert("tests/test_other.py".to_string(), 3.0);
    cache.insert("tests/test_big.py".to_string(), 12.0);
    // Reverse duration order within the split file so LPT inserts test_d before test_a.
    cache.insert("tests/test_big.py::test_a".to_string(), 1.5);
    cache.insert("tests/test_big.py::test_b".to_string(), 2.0);
    cache.insert("tests/test_big.py::test_c".to_string(), 3.5);
    cache.insert("tests/test_big.py::test_d".to_string(), 5.0);
    cache.insert("tests/test_zebra.py".to_string(), 1.0);

    let plan = build_plan(&tests, &cache, 2);
    assert_eq!(plan.split_files, 1);

    // Every bucket containing multiple items must be sorted in pytest target order.
    let mut saw_multi_split_bucket = false;
    for bucket in &plan.parallel_buckets {
        let mut expected = bucket.files.clone();
        expected.sort_unstable_by(|a, b| super::packing::cmp_pytest_target_order(a, b));
        assert_eq!(bucket.files, expected, "bucket {} not sorted", bucket.id);
        let split_count = bucket
            .files
            .iter()
            .filter(|f| f.starts_with("tests/test_big.py::"))
            .count();
        if split_count >= 2 {
            saw_multi_split_bucket = true;
        }
    }
    assert!(
        saw_multi_split_bucket,
        "expected at least one bucket with multiple split nodes: {:?}",
        plan.parallel_buckets
    );
}

#[test]
fn build_plan_should_account_for_per_file_collect_cost_and_water_fill_past_outliers() {
    let mut tests = Vec::new();
    let mut cache = TimingCache::new();
    // One unsplit slow outlier plus 16 fast files sharing ubiquitous `rich` and tiny
    // `markdown_it` import cost, with per-file collect cost recorded on fast files.
    tests.push(make_test(
        "tests/test_live.py",
        &["rich", "markdown_it"],
        "",
        false,
    ));
    cache.insert("tests/test_live.py".to_string(), 2.0);
    for i in 0..16 {
        let key = format!("tests/test_small_{i:02}.py");
        let imps: &[&str] = if i < 12 {
            &["rich", "markdown_it"]
        } else {
            &["rich"]
        };
        tests.push(make_test(&key, imps, "", false));
        cache.insert(key.clone(), 0.01);
        // Heavy per-file collect cost on half the files, light on the rest.
        cache.insert(
            format!("{}{key}", crate::cache::FILE_COLLECT_PREFIX),
            if i % 2 == 0 { 0.08 } else { 0.01 },
        );
    }
    cache.insert(format!("{IMPORT_COST_PREFIX}markdown_it"), 0.02);

    let plan = build_plan(&tests, &cache, 5);
    assert_eq!(plan.parallel_buckets.len(), 5);
    // Bucket 0 gets the 2.0s outlier; the remaining 4 buckets should be tightly balanced
    // across the 16 fast files instead of cramming 12 files into 2 buckets and starving the rest.
    let non_outlier: Vec<&Bucket> = plan
        .parallel_buckets
        .iter()
        .filter(|b| !b.files.iter().any(|f| f == "tests/test_live.py"))
        .collect();
    assert_eq!(non_outlier.len(), 4);
    let max_est = non_outlier
        .iter()
        .map(|b| b.estimated_secs)
        .fold(0.0_f64, f64::max);
    let min_est = non_outlier
        .iter()
        .map(|b| b.estimated_secs)
        .fold(f64::INFINITY, f64::min);
    assert!(
        max_est - min_est < 0.15,
        "expected tight balance across non-outlier buckets: {non_outlier:?}"
    );
}
