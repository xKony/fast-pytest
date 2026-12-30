use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap, HashSet};

use crate::cache::{target_file_key, TimingCache};
use crate::discovery::TestFile;
use crate::imports::import_idf_weight;
use crate::planner::{Bucket, ExecutionPlan};

mod dispatch;
mod queue;
mod scoring;

#[cfg(test)]
mod tests_mode;
#[cfg(test)]
mod tests_parity;
#[cfg(test)]
mod tests_queue;

pub use queue::WorkQueue;

/// Minimum percentage of parallel test files with cached timings required for `auto` mode
/// to pick static pre-assigned shards.
const AUTO_STATIC_MIN_COVERAGE_PCT: usize = 80;

/// Maximum ratio between the heaviest static shard and mean shard estimate allowed for
/// `auto` mode to pick static shards over dynamic work-stealing.
const AUTO_STATIC_MAX_IMBALANCE: f64 = 1.25;

/// Maximum ratio between the heaviest and lightest static shard allowed for `auto` mode
/// to pick static shards over dynamic work-stealing.
const AUTO_STATIC_MAX_SPREAD: f64 = 1.50;

/// Execution scheduler strategy for parallel tests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum SchedulerMode {
    /// Use `static` when warm cache coverage is high and static shards are balanced;
    /// otherwise use `dynamic` work-stealing with micro-batching.
    #[default]
    Auto,
    /// Dynamic work-stealing queue backed by persistent warm Python workers.
    Dynamic,
    /// Classic static LPT + import-affinity pre-assigned shards.
    Static,
}

impl SchedulerMode {
    /// Parse a scheduler mode name (`"auto"`, `"dynamic"`, or `"static"`, case-insensitive).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "dynamic" => Some(Self::Dynamic),
            "static" => Some(Self::Static),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Dynamic => "dynamic",
            Self::Static => "static",
        }
    }
}

/// Concrete scheduler choice along with diagnostic context for `--dry-run`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchedulerSelection {
    pub mode: SchedulerMode,
    pub reason: String,
}

impl SchedulerSelection {
    /// Human-readable description of the selected scheduler and why it was chosen.
    pub fn describe(&self) -> String {
        if self.reason.is_empty() {
            self.mode.as_str().to_string()
        } else {
            format!("{} ({})", self.mode.as_str(), self.reason)
        }
    }
}

/// Resolve `requested` into a concrete execution mode (`Dynamic` or `Static`).
pub fn resolve_scheduler_mode(
    requested: SchedulerMode,
    tests: &[TestFile],
    cache: &TimingCache,
    plan: &ExecutionPlan,
    requested_workers: usize,
) -> SchedulerSelection {
    match requested {
        SchedulerMode::Dynamic => SchedulerSelection {
            mode: SchedulerMode::Dynamic,
            reason: "explicit".to_string(),
        },
        SchedulerMode::Static => SchedulerSelection {
            mode: SchedulerMode::Static,
            reason: "explicit".to_string(),
        },
        SchedulerMode::Auto => {
            let expected_workers = requested_workers.max(1).min(plan.work_units.len());
            if expected_workers <= 1 || plan.work_units.len() <= expected_workers {
                return SchedulerSelection {
                    mode: SchedulerMode::Static,
                    reason: "auto: single unit per shard".to_string(),
                };
            }

            let mut total = 0usize;
            let mut cached = 0usize;
            for test in tests.iter().filter(|t| !t.is_serial && !t.is_gui_serial) {
                total += 1;
                if cache.contains_key(&test.key) {
                    cached += 1;
                }
            }

            if total == 0 || cached * 100 < total * AUTO_STATIC_MIN_COVERAGE_PCT {
                // On fully cold runs of homogeneous suites (where files share the same
                // package/conftest import stack rather than mixing pure-unit and heavy
                // specialized libraries), static LPT runs a single pytest.main() per
                // worker and avoids dynamic micro-batch re-entry overhead.
                if cached == 0
                    && total > 0
                    && plan.parallel_buckets.len() >= expected_workers
                    && !has_diverse_cold_imports(tests, &plan.parallel_buckets)
                {
                    return SchedulerSelection {
                        mode: SchedulerMode::Static,
                        reason: format!("auto: cold cache (0/{total} files), homogeneous imports"),
                    };
                }
                return SchedulerSelection {
                    mode: SchedulerMode::Dynamic,
                    reason: format!(
                        "auto: {cached}/{total} parallel files cached (<{AUTO_STATIC_MIN_COVERAGE_PCT}%)"
                    ),
                };
            }

            if plan.parallel_buckets.len() < expected_workers {
                return SchedulerSelection {
                    mode: SchedulerMode::Dynamic,
                    reason: format!(
                        "auto: {}/{expected_workers} requested shards populated",
                        plan.parallel_buckets.len()
                    ),
                };
            }

            let total_est: f64 = plan
                .parallel_buckets
                .iter()
                .map(|b| b.projected_secs())
                .sum();
            let avg_est = total_est / expected_workers as f64;
            let max_est = plan
                .parallel_buckets
                .iter()
                .map(|b| b.projected_secs())
                .fold(0.0_f64, f64::max);
            let min_est = plan
                .parallel_buckets
                .iter()
                .map(|b| b.projected_secs())
                .fold(f64::INFINITY, f64::min);

            if avg_est <= 0.0 || max_est > avg_est * AUTO_STATIC_MAX_IMBALANCE {
                let ratio = if avg_est > 0.0 {
                    max_est / avg_est
                } else {
                    0.0
                };
                return SchedulerSelection {
                    mode: SchedulerMode::Dynamic,
                    reason: format!(
                        "auto: skewed shard balance ({ratio:.2}x > {AUTO_STATIC_MAX_IMBALANCE:.2}x)"
                    ),
                };
            }

            if min_est <= 0.0 || max_est > min_est * AUTO_STATIC_MAX_SPREAD {
                let spread = if min_est > 0.0 {
                    max_est / min_est
                } else {
                    f64::INFINITY
                };
                return SchedulerSelection {
                    mode: SchedulerMode::Dynamic,
                    reason: format!(
                        "auto: skewed shard spread ({spread:.2}x > {AUTO_STATIC_MAX_SPREAD:.2}x)"
                    ),
                };
            }

            let has_import_costs = plan
                .parallel_buckets
                .iter()
                .any(|b| b.import_overhead_secs > 0.0);
            if !has_import_costs {
                if let Some((min_heavy, max_heavy)) =
                    bucket_heavy_import_spread(tests, &plan.parallel_buckets)
                {
                    if max_heavy >= 2 && max_heavy >= min_heavy + 2 {
                        return SchedulerSelection {
                            mode: SchedulerMode::Dynamic,
                            reason: format!(
                                "auto: skewed heavy-import mix across shards ({max_heavy} vs {min_heavy})"
                            ),
                        };
                    }
                }
            }

            SchedulerSelection {
                mode: SchedulerMode::Static,
                reason: format!("auto: warm cache {cached}/{total} files, balanced shards"),
            }
        }
    }
}

/// Return true when a cold suite appears to mix distinct workload profiles (pure-unit
/// files alongside import-bearing files, skewed multi-file specialized import stacks,
/// or disjoint specialized import clusters across shards such as `pandas` vs `polars`
/// vs `openpyxl`) so dynamic work-stealing can adapt to unknown runtime skew.
/// Single-file fixture imports (`df == 1`, e.g. local test apps or optional plugin tests)
/// are ignored so homogeneous repos stay on low-overhead cold static LPT.
fn has_diverse_cold_imports(tests: &[TestFile], buckets: &[Bucket]) -> bool {
    let mut pure_count = 0usize;
    let mut imp_count = 0usize;
    let mut file_imports: HashMap<&str, &BTreeSet<String>> = HashMap::new();
    let mut doc_freq: HashMap<&str, usize> = HashMap::new();
    for test in tests.iter().filter(|t| !t.is_serial && !t.is_gui_serial) {
        if test.affinity_imports.is_empty() {
            pure_count += 1;
        } else {
            imp_count += 1;
        }
        file_imports.insert(test.key.as_str(), &test.affinity_imports);
        for imp in &test.affinity_imports {
            *doc_freq.entry(imp.as_str()).or_insert(0) += 1;
        }
    }
    let total = pure_count + imp_count;
    if total >= 4 && pure_count * 4 >= total && imp_count * 4 >= total {
        return true;
    }
    if total < 2 {
        return false;
    }
    let specialized: HashSet<&str> = doc_freq
        .into_iter()
        .filter(|&(_, df)| df >= 2 && df < total && df * 2 <= total)
        .map(|(imp, _)| imp)
        .collect();
    if specialized.is_empty() {
        return false;
    }

    let mut min_count = usize::MAX;
    let mut max_count = 0usize;
    let mut bucket_sets: Vec<HashSet<&str>> = Vec::with_capacity(buckets.len());
    for bucket in buckets {
        let mut seen: HashSet<&str> = HashSet::new();
        for target in &bucket.files {
            if let Some(&imps) = file_imports.get(target_file_key(target)) {
                for imp in imps {
                    if specialized.contains(imp.as_str()) {
                        seen.insert(imp.as_str());
                    }
                }
            }
        }
        let count = seen.len();
        min_count = min_count.min(count);
        max_count = max_count.max(count);
        if !seen.is_empty() {
            bucket_sets.push(seen);
        }
    }
    if max_count >= 3 && max_count >= min_count + 2 {
        return true;
    }
    // Disjoint specialized stacks across shards (e.g. pandas-only vs polars-only vs
    // openpyxl-only buckets) carry high cold-runtime skew risk where static assignment
    // can strand an entire slow library on one worker.
    for i in 0..bucket_sets.len() {
        for j in (i + 1)..bucket_sets.len() {
            if bucket_sets[i].is_disjoint(&bucket_sets[j]) {
                return true;
            }
        }
    }
    false
}

/// Return `(min_distinct, max_distinct)` counts of specialized (non-ubiquitous, `df <= 50%`)
/// affinity imports per shard bucket when measured import costs are unavailable.
fn bucket_heavy_import_spread(tests: &[TestFile], buckets: &[Bucket]) -> Option<(usize, usize)> {
    if buckets.is_empty() {
        return None;
    }
    let mut file_imports: HashMap<&str, &BTreeSet<String>> = HashMap::new();
    let mut doc_freq: HashMap<&str, usize> = HashMap::new();
    for test in tests.iter().filter(|t| !t.is_serial && !t.is_gui_serial) {
        file_imports.insert(test.key.as_str(), &test.affinity_imports);
        for imp in &test.affinity_imports {
            *doc_freq.entry(imp.as_str()).or_insert(0) += 1;
        }
    }
    let total_docs = file_imports.len();
    if total_docs < 2 {
        return None;
    }
    let specialized: HashSet<&str> = doc_freq
        .into_iter()
        .filter(|&(_, df)| df < total_docs && df * 2 <= total_docs)
        .map(|(imp, _)| imp)
        .collect();
    if specialized.is_empty() {
        return None;
    }
    let mut min_count = usize::MAX;
    let mut max_count = 0usize;
    let mut seen: HashSet<&str> = HashSet::new();
    for bucket in buckets {
        seen.clear();
        for target in &bucket.files {
            if let Some(&imps) = file_imports.get(target_file_key(target)) {
                for imp in imps {
                    if specialized.contains(imp.as_str()) {
                        seen.insert(imp.as_str());
                    }
                }
            }
        }
        let count = seen.len();
        min_count = min_count.min(count);
        max_count = max_count.max(count);
    }
    Some((min_count, max_count))
}

/// Elect a static bucket index to stay warm for the serial lane, preferring the highest
/// IDF-weighted overlap with `serial_imports` (tie-breaking on overlap count, then lowest
/// bucket ID). Returns `None` if no non-empty bucket exists.
pub(crate) fn select_serial_bucket(
    buckets: &[Bucket],
    affinity_by_file: Option<&HashMap<&str, &[String]>>,
    serial_imports: &[String],
) -> Option<usize> {
    let serial_set: HashSet<&str> = serial_imports.iter().map(String::as_str).collect();
    let mut seen: HashSet<&str> = HashSet::new();

    let import_weights: HashMap<&str, f64> =
        if let (Some(affinity_map), false) = (affinity_by_file, serial_set.is_empty()) {
            let mut doc_freq: HashMap<&str, usize> = HashMap::new();
            let total_docs = affinity_map.len();
            for &imps in affinity_map.values() {
                seen.clear();
                for imp in imps {
                    let s = imp.as_str();
                    if serial_set.contains(s) && seen.insert(s) {
                        *doc_freq.entry(s).or_insert(0) += 1;
                    }
                }
            }
            doc_freq
                .into_iter()
                .map(|(imp, df)| (imp, import_idf_weight(df, total_docs)))
                .collect()
        } else {
            HashMap::new()
        };

    let mut best: Option<(usize, usize, f64, usize)> = None;
    for (idx, bucket) in buckets.iter().enumerate() {
        if bucket.files.is_empty() {
            continue;
        }
        let mut weight_score = 0.0_f64;
        let mut count_score = 0usize;
        if let Some(affinity_map) = affinity_by_file {
            if !serial_set.is_empty() {
                seen.clear();
                for target in &bucket.files {
                    if let Some(&imps) = affinity_map.get(target_file_key(target)) {
                        for imp in imps {
                            let s = imp.as_str();
                            if serial_set.contains(s) && seen.insert(s) {
                                weight_score += import_weights.get(s).copied().unwrap_or(0.0);
                                count_score += 1;
                            }
                        }
                    }
                }
            }
        }
        let replace = match best {
            None => true,
            Some((_, best_id, best_weight, best_count)) => {
                match weight_score.total_cmp(&best_weight) {
                    Ordering::Greater => true,
                    Ordering::Equal => match count_score.cmp(&best_count) {
                        Ordering::Greater => true,
                        Ordering::Equal => bucket.id < best_id,
                        Ordering::Less => false,
                    },
                    Ordering::Less => false,
                }
            }
        };
        if replace {
            best = Some((idx, bucket.id, weight_score, count_score));
        }
    }

    best.map(|(idx, _, _, _)| idx)
}
