use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};

use crate::cache::TimingCache;
use crate::discovery::TestFile;

/// A single parallel shard of test files to execute in one Python process.
#[derive(Debug, Clone)]
pub struct Bucket {
    pub id: usize,
    pub files: Vec<String>,
    pub estimated_secs: f64,
    pub affinity_groups: Vec<String>,
}

/// Complete execution plan produced by the Rust planner before spawning Python.
#[derive(Debug, Clone)]
pub struct ExecutionPlan {
    pub parallel_buckets: Vec<Bucket>,
    pub serial_files: Vec<String>,
}

/// Build a balanced, overlap-aware import-affinity execution plan.
///
/// Strategy:
/// 1. Pull out `is_serial` files into `serial_files` so shared-file/state tests never collide.
/// 2. Sort parallel test files by estimated duration descending (LPT), seeding buckets with
///    heavier-import files first on ties.
/// 3. Greedily place each file into the bucket minimizing `load - affinity_credit`, rewarding
///    import and `conftest.py` overlap while keeping buckets within the LPT balance budget.
pub fn build_plan(tests: &[TestFile], cache: &TimingCache, max_jobs: usize) -> ExecutionPlan {
    let mut serial_files = Vec::new();
    let mut parallel_tests: Vec<(&TestFile, f64)> = Vec::new();

    for test in tests {
        if test.is_serial {
            serial_files.push(test.key.clone());
        } else {
            let est = estimate_file_duration(test, cache);
            parallel_tests.push((test, est));
        }
    }

    if parallel_tests.is_empty() {
        return ExecutionPlan {
            parallel_buckets: Vec::new(),
            serial_files,
        };
    }

    let worker_count = max_jobs.max(1).min(parallel_tests.len());
    let total_est: f64 = parallel_tests.iter().map(|(_, est)| *est).sum();
    let target_bucket_secs = (total_est / worker_count as f64).max(0.1);
    let balance_budget = target_bucket_secs * 1.15;

    // LPT order: longest estimated duration first; on ties, place files with more imports
    // first so they seed buckets before pure-unit files.
    parallel_tests.sort_by(|(a, est_a), (b, est_b)| {
        est_b
            .partial_cmp(est_a)
            .unwrap_or(Ordering::Equal)
            .then_with(|| b.affinity_imports.len().cmp(&a.affinity_imports.len()))
            .then_with(|| a.key.cmp(&b.key))
    });

    struct BucketState<'a> {
        files: Vec<String>,
        estimated_secs: f64,
        imports: HashSet<&'a str>,
        import_counts: BTreeMap<&'a str, usize>,
        conftest_dirs: HashSet<&'a str>,
    }

    let mut states: Vec<BucketState<'_>> = (0..worker_count)
        .map(|_| BucketState {
            files: Vec::new(),
            estimated_secs: 0.0,
            imports: HashSet::new(),
            import_counts: BTreeMap::new(),
            conftest_dirs: HashSet::new(),
        })
        .collect();

    for (test, est) in parallel_tests {
        let best_idx = states
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let score_a = bucket_score(
                    a.estimated_secs,
                    &a.imports,
                    &a.conftest_dirs,
                    test,
                    est,
                    target_bucket_secs,
                    balance_budget,
                );
                let score_b = bucket_score(
                    b.estimated_secs,
                    &b.imports,
                    &b.conftest_dirs,
                    test,
                    est,
                    target_bucket_secs,
                    balance_budget,
                );
                score_a
                    .partial_cmp(&score_b)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| {
                        a.estimated_secs
                            .partial_cmp(&b.estimated_secs)
                            .unwrap_or(Ordering::Equal)
                    })
                    .then_with(|| a.files.len().cmp(&b.files.len()))
            })
            .map(|(i, _)| i)
            .unwrap_or(0);

        let state = &mut states[best_idx];
        state.files.push(test.key.clone());
        state.estimated_secs += est;
        for imp in &test.affinity_imports {
            state.imports.insert(imp.as_str());
            *state.import_counts.entry(imp.as_str()).or_insert(0) += 1;
        }
        if !test.conftest_dir.is_empty() {
            state.conftest_dirs.insert(test.conftest_dir.as_str());
        }
    }

    let parallel_buckets: Vec<Bucket> = states
        .into_iter()
        .filter(|s| !s.files.is_empty())
        .enumerate()
        .map(|(id, s)| Bucket {
            id,
            files: s.files,
            estimated_secs: s.estimated_secs,
            affinity_groups: summarize_affinity(&s.import_counts, &s.conftest_dirs),
        })
        .collect();

    ExecutionPlan {
        parallel_buckets,
        serial_files,
    }
}

fn bucket_score(
    current_load: f64,
    bucket_imports: &HashSet<&str>,
    bucket_conftests: &HashSet<&str>,
    test: &TestFile,
    est: f64,
    target_bucket_secs: f64,
    balance_budget: f64,
) -> f64 {
    let mut overlap = 0.0_f64;
    if !test.affinity_imports.is_empty() {
        let shared = test
            .affinity_imports
            .iter()
            .filter(|imp| bucket_imports.contains(imp.as_str()))
            .count();
        overlap += shared as f64 / test.affinity_imports.len() as f64;
    }
    if !test.conftest_dir.is_empty() && bucket_conftests.contains(test.conftest_dir.as_str()) {
        overlap += 0.25;
    }

    let credit = if overlap > 0.0 {
        if current_load + est <= balance_budget {
            overlap * target_bucket_secs
        } else {
            overlap * (target_bucket_secs * 0.10)
        }
    } else {
        0.0
    };

    current_load - credit
}

fn summarize_affinity(
    import_counts: &BTreeMap<&str, usize>,
    conftest_dirs: &HashSet<&str>,
) -> Vec<String> {
    const MAX_DISPLAY_IMPORTS: usize = 5;

    if !import_counts.is_empty() {
        let mut ranked: Vec<(&str, usize)> = import_counts
            .iter()
            .map(|(&name, &count)| (name, count))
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

    if !conftest_dirs.is_empty() {
        let mut dirs: Vec<&str> = conftest_dirs.iter().copied().collect();
        dirs.sort_unstable();
        return dirs.into_iter().map(|d| format!("conftest:{d}")).collect();
    }

    vec!["pure-unit".to_string()]
}

fn estimate_file_duration(test: &TestFile, cache: &TimingCache) -> f64 {
    if let Some(&secs) = cache.get(&test.key) {
        return secs.max(0.05);
    }
    // Cold-start heuristic: files with more third-party imports tend to have higher startup/test cost.
    1.0 + (test.affinity_imports.len() as f64) * 0.25
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test(key: &str, imports: &[&str], conftest: &str, serial: bool) -> TestFile {
        TestFile {
            key: key.to_string(),
            affinity_imports: imports.iter().map(|s| (*s).to_string()).collect(),
            conftest_dir: conftest.to_string(),
            is_serial: serial,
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
}
