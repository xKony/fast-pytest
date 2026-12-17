use std::collections::BTreeMap;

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

/// Build a balanced, import-affinity-aware execution plan.
///
/// Strategy:
/// 1. Pull out `is_serial` files into `serial_files` so shared-file/state tests never collide.
/// 2. Cluster parallel test files by `(conftest_dir, non-stdlib imports)` affinity.
/// 3. Use Longest-Processing-Time (LPT) bin packing:
///    - Keep small/medium affinity clusters together in one worker so heavy imports stay localized.
///    - Split oversized clusters across workers so one large group cannot starve parallelism.
pub fn build_plan(tests: &[TestFile], cache: &TimingCache, max_jobs: usize) -> ExecutionPlan {
    let mut serial_files = Vec::new();
    let mut parallel_tests = Vec::new();

    for test in tests {
        if test.is_serial {
            serial_files.push(test.key.clone());
        } else {
            parallel_tests.push(test);
        }
    }

    if parallel_tests.is_empty() {
        return ExecutionPlan {
            parallel_buckets: Vec::new(),
            serial_files,
        };
    }

    let worker_count = max_jobs.max(1).min(parallel_tests.len());

    // Group parallel tests by affinity signature.
    let mut groups: BTreeMap<String, Vec<(&TestFile, f64)>> = BTreeMap::new();
    let mut total_est = 0.0_f64;

    for test in parallel_tests {
        let est = estimate_file_duration(test, cache);
        total_est += est;
        let sig = affinity_signature(test);
        groups.entry(sig).or_default().push((test, est));
    }

    let target_bucket_secs = (total_est / worker_count as f64).max(0.1);

    type AffinityGroup<'a> = (String, Vec<(&'a TestFile, f64)>, f64);

    // Sort groups by total estimated duration descending (LPT).
    let mut sorted_groups: Vec<AffinityGroup<'_>> = groups
        .into_iter()
        .map(|(sig, mut items)| {
            items.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.key.cmp(&b.0.key))
            });
            let sum: f64 = items.iter().map(|(_, d)| *d).sum();
            (sig, items, sum)
        })
        .collect();

    sorted_groups.sort_by(|a, b| {
        b.2.partial_cmp(&a.2)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut buckets: Vec<Bucket> = (0..worker_count)
        .map(|id| Bucket {
            id,
            files: Vec::new(),
            estimated_secs: 0.0,
            affinity_groups: Vec::new(),
        })
        .collect();

    for (sig, items, group_est) in sorted_groups {
        // Keep the group intact if it fits reasonably within one bucket's share;
        // otherwise split individual files across least-loaded buckets for parallelism.
        if items.len() == 1 || group_est <= target_bucket_secs * 1.15 {
            let idx = least_loaded_bucket(&buckets);
            let bucket = &mut buckets[idx];
            for (tf, est) in items {
                bucket.files.push(tf.key.clone());
                bucket.estimated_secs += est;
            }
            if !bucket.affinity_groups.contains(&sig) {
                bucket.affinity_groups.push(sig);
            }
        } else {
            for (tf, est) in items {
                let idx = least_loaded_bucket(&buckets);
                let bucket = &mut buckets[idx];
                bucket.files.push(tf.key.clone());
                bucket.estimated_secs += est;
                if !bucket.affinity_groups.contains(&sig) {
                    bucket.affinity_groups.push(sig.clone());
                }
            }
        }
    }

    let parallel_buckets: Vec<Bucket> = buckets
        .into_iter()
        .filter(|b| !b.files.is_empty())
        .enumerate()
        .map(|(new_id, mut b)| {
            b.id = new_id;
            b
        })
        .collect();

    ExecutionPlan {
        parallel_buckets,
        serial_files,
    }
}

fn estimate_file_duration(test: &TestFile, cache: &TimingCache) -> f64 {
    if let Some(&secs) = cache.get(&test.key) {
        return secs.max(0.05);
    }
    // Cold-start heuristic: files with more third-party imports tend to have higher startup/test cost.
    1.0 + (test.affinity_imports.len() as f64) * 0.25
}

fn affinity_signature(test: &TestFile) -> String {
    let imports: Vec<&str> = test.affinity_imports.iter().map(String::as_str).collect();
    if test.conftest_dir.is_empty() && imports.is_empty() {
        "pure-unit".to_string()
    } else if test.conftest_dir.is_empty() {
        format!("imports:{}", imports.join("+"))
    } else if imports.is_empty() {
        format!("conftest:{}", test.conftest_dir)
    } else {
        format!(
            "conftest:{}|imports:{}",
            test.conftest_dir,
            imports.join("+")
        )
    }
}

fn least_loaded_bucket(buckets: &[Bucket]) -> usize {
    buckets
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            a.estimated_secs
                .partial_cmp(&b.estimated_secs)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.files.len().cmp(&b.files.len()))
        })
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    fn make_test(key: &str, imports: &[&str], conftest: &str, serial: bool) -> TestFile {
        let imp_set: BTreeSet<String> = imports.iter().map(|s| (*s).to_string()).collect();
        TestFile {
            key: key.to_string(),
            affinity_imports: imp_set.clone(),
            all_imports: imp_set,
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
}
