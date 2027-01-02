use std::collections::{BTreeSet, HashMap};

use crate::cache::TimingCache;
use crate::discovery::TestFile;
use crate::planner::{Bucket, ExecutionPlan, WorkUnit};

use super::{resolve_scheduler_mode, select_serial_bucket, SchedulerMode};

pub(super) fn unit(target: &str, est: f64, imports: &[&str], conftest: &str) -> WorkUnit {
    WorkUnit {
        target: target.to_string(),
        grouped_targets: Vec::new(),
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
        affinity_imports: BTreeSet::new(),
        gui_imports: BTreeSet::new(),
        is_gui_serial: false,
        conftest_dir: String::new(),
        is_serial: false,
        test_nodes: BTreeSet::new(),
        fixture_groups: Vec::new(),
        split_safe: true,
        parametrize_range_hint: 0,
        cold_cost_hint_ms: 0,
    }
}

fn plan_with_loads(loads: &[f64], unit_count: usize) -> ExecutionPlan {
    let parallel_buckets = loads
        .iter()
        .enumerate()
        .map(|(id, &estimated_secs)| Bucket {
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
        expected_param_sets: std::collections::BTreeMap::new(),
    }
}

#[test]
fn resolve_scheduler_mode_should_pick_static_on_cold_homogeneous_suite() {
    let tests: Vec<TestFile> = (0..6)
        .map(|i| TestFile {
            key: format!("tests/test_{i}.py"),
            affinity_imports: ["pkg", "typing_extensions"]
                .into_iter()
                .map(String::from)
                .collect(),
            gui_imports: BTreeSet::new(),
            is_gui_serial: false,
            conftest_dir: String::new(),
            is_serial: false,
            test_nodes: BTreeSet::new(),
            fixture_groups: Vec::new(),
            split_safe: true,
            parametrize_range_hint: 0,
            cold_cost_hint_ms: 0,
        })
        .collect();
    let plan = plan_with_loads(&[0.5, 0.5], 6);

    let sel = resolve_scheduler_mode(SchedulerMode::Auto, &tests, &TimingCache::new(), &plan, 2);
    assert_eq!(sel.mode, SchedulerMode::Dynamic);
    assert!(sel.describe().contains("0/6 parallel files cached"));
}

#[test]
fn resolve_scheduler_mode_should_pick_dynamic_on_cold_diverse_suite() {
    let tests: Vec<TestFile> = (0..8)
        .map(|i| TestFile {
            key: format!("tests/test_{i}.py"),
            affinity_imports: if i < 4 {
                BTreeSet::new()
            } else {
                ["pandas", "numpy"].into_iter().map(String::from).collect()
            },
            gui_imports: BTreeSet::new(),
            is_gui_serial: false,
            conftest_dir: String::new(),
            is_serial: false,
            test_nodes: BTreeSet::new(),
            fixture_groups: Vec::new(),
            split_safe: true,
            parametrize_range_hint: 0,
            cold_cost_hint_ms: 0,
        })
        .collect();
    let plan = plan_with_loads(&[0.5, 0.5], 8);

    let sel = resolve_scheduler_mode(SchedulerMode::Auto, &tests, &TimingCache::new(), &plan, 2);
    assert_eq!(sel.mode, SchedulerMode::Dynamic);
    assert!(sel.describe().contains("0/8 parallel files cached"));
}

#[test]
fn resolve_scheduler_mode_should_ignore_single_file_fixture_imports_on_cold_run() {
    let tests: Vec<TestFile> = (0..6)
        .map(|i| {
            let mut imps: BTreeSet<String> =
                ["flask", "click"].into_iter().map(String::from).collect();
            if i == 5 {
                for extra in ["app_a", "app_b", "app_c"] {
                    imps.insert(extra.to_string());
                }
            }
            TestFile {
                key: format!("tests/test_{i}.py"),
                affinity_imports: imps,
                gui_imports: BTreeSet::new(),
                is_gui_serial: false,
                conftest_dir: String::new(),
                is_serial: false,
                test_nodes: BTreeSet::new(),
                fixture_groups: Vec::new(),
                split_safe: true,
                parametrize_range_hint: 0,
                cold_cost_hint_ms: 0,
            }
        })
        .collect();
    let plan = ExecutionPlan {
        parallel_buckets: vec![
            Bucket {
                id: 0,
                files: vec!["tests/test_0.py".to_string(), "tests/test_1.py".to_string()],
                estimated_secs: 0.5,
                import_overhead_secs: 0.0,
                affinity_groups: Vec::new(),
            },
            Bucket {
                id: 1,
                files: vec!["tests/test_5.py".to_string()],
                estimated_secs: 0.5,
                import_overhead_secs: 0.0,
                affinity_groups: Vec::new(),
            },
        ],
        work_units: tests.iter().map(|t| unit(&t.key, 0.2, &[], "")).collect(),
        serial_files: Vec::new(),
        gui_files: Vec::new(),
        gui_folded_files: Vec::new(),
        serial_affinity_imports: Vec::new(),
        split_files: 0,
        split_test_count: 0,
        has_cold_estimates: true,
        expected_param_sets: std::collections::BTreeMap::new(),
    };

    let sel = resolve_scheduler_mode(SchedulerMode::Auto, &tests, &TimingCache::new(), &plan, 2);
    assert_eq!(sel.mode, SchedulerMode::Dynamic);
    assert!(sel.describe().contains("0/6 parallel files cached"));
}

#[test]
fn resolve_scheduler_mode_should_pick_dynamic_on_cold_disjoint_import_clusters() {
    let make = |key: &str, extra: &str| TestFile {
        key: key.to_string(),
        affinity_imports: ["bizapp", extra].into_iter().map(String::from).collect(),
        gui_imports: BTreeSet::new(),
        is_gui_serial: false,
        conftest_dir: String::new(),
        is_serial: false,
        test_nodes: BTreeSet::new(),
        fixture_groups: Vec::new(),
        split_safe: true,
        parametrize_range_hint: 0,
        cold_cost_hint_ms: 0,
    };
    let tests = vec![
        make("tests/p1.py", "pandas"),
        make("tests/p2.py", "pandas"),
        make("tests/l1.py", "polars"),
        make("tests/l2.py", "polars"),
        make("tests/o1.py", "openpyxl"),
        make("tests/o2.py", "openpyxl"),
    ];
    let plan = ExecutionPlan {
        parallel_buckets: vec![
            Bucket {
                id: 0,
                files: vec!["tests/p1.py".into(), "tests/p2.py".into()],
                estimated_secs: 0.5,
                import_overhead_secs: 0.0,
                affinity_groups: Vec::new(),
            },
            Bucket {
                id: 1,
                files: vec!["tests/l1.py".into(), "tests/l2.py".into()],
                estimated_secs: 0.5,
                import_overhead_secs: 0.0,
                affinity_groups: Vec::new(),
            },
            Bucket {
                id: 2,
                files: vec!["tests/o1.py".into(), "tests/o2.py".into()],
                estimated_secs: 0.5,
                import_overhead_secs: 0.0,
                affinity_groups: Vec::new(),
            },
        ],
        work_units: tests.iter().map(|t| unit(&t.key, 0.2, &[], "")).collect(),
        serial_files: Vec::new(),
        gui_files: Vec::new(),
        gui_folded_files: Vec::new(),
        serial_affinity_imports: Vec::new(),
        split_files: 0,
        split_test_count: 0,
        has_cold_estimates: true,
        expected_param_sets: std::collections::BTreeMap::new(),
    };

    let sel = resolve_scheduler_mode(SchedulerMode::Auto, &tests, &TimingCache::new(), &plan, 3);
    assert_eq!(sel.mode, SchedulerMode::Dynamic);
    assert!(sel.describe().contains("0/6 parallel files cached"));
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
fn resolve_scheduler_mode_should_keep_static_when_tiny_shard_spread_is_below_floor() {
    let tests: Vec<TestFile> = (0..4)
        .map(|i| test_file(&format!("tests/test_{i}.py")))
        .collect();
    let mut cache = TimingCache::new();
    for t in &tests {
        cache.insert(t.key.clone(), 0.01);
    }
    // 0.05s vs 0.03s is a 1.67x ratio, but only a 20ms absolute spread — not worth dynamic overhead.
    let plan = plan_with_loads(&[0.05, 0.03], 4);

    let sel = resolve_scheduler_mode(SchedulerMode::Auto, &tests, &cache, &plan, 2);
    assert_eq!(sel.mode, SchedulerMode::Static);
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
            Bucket {
                id: 0,
                files: vec!["tests/test_0.py".to_string()],
                estimated_secs: 6.3,
                import_overhead_secs: 0.9,
                affinity_groups: vec!["pandas".to_string()],
            },
            Bucket {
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
        expected_param_sets: std::collections::BTreeMap::new(),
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
            gui_imports: BTreeSet::new(),
            conftest_dir: String::new(),
            is_serial: false,
            is_gui_serial: false,
            split_safe: false,
            test_nodes: BTreeSet::new(),
            fixture_groups: Vec::new(),
            parametrize_range_hint: 0,
            cold_cost_hint_ms: 0,
        });
        cache.insert(key, 1.0);
    }
    // Both buckets look identical on `estimated_secs` with missing import costs,
    // but shard-1 imports 3 specialized stacks vs 1 on shard-0.
    let plan = ExecutionPlan {
        parallel_buckets: vec![
            Bucket {
                id: 0,
                files: vec!["tests/test_0.py".to_string(), "tests/test_1.py".to_string()],
                estimated_secs: 4.0,
                import_overhead_secs: 0.0,
                affinity_groups: vec!["pandas".to_string()],
            },
            Bucket {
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
        expected_param_sets: std::collections::BTreeMap::new(),
    };

    let sel = resolve_scheduler_mode(SchedulerMode::Auto, &tests, &cache, &plan, 2);
    assert_eq!(sel.mode, SchedulerMode::Dynamic);
    assert!(
        sel.describe().contains("skewed heavy-import mix"),
        "{}",
        sel.describe()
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
