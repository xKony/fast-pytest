use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use crate::cache::TimingCache;
use crate::discovery::TestFile;
use crate::planner::{ExecutionPlan, WorkUnit};

/// Minimum percentage of parallel test files with cached timings required for `auto` mode
/// to pick static pre-assigned shards.
const AUTO_STATIC_MIN_COVERAGE_PCT: usize = 80;

/// Maximum ratio between the heaviest static shard and mean shard estimate allowed for
/// `auto` mode to pick static shards over dynamic work-stealing.
const AUTO_STATIC_MAX_IMBALANCE: f64 = 1.25;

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
            if plan.parallel_buckets.len() <= 1
                || plan.work_units.len() <= plan.parallel_buckets.len()
            {
                return SchedulerSelection {
                    mode: SchedulerMode::Static,
                    reason: "auto: single unit per shard".to_string(),
                };
            }

            let mut total = 0usize;
            let mut cached = 0usize;
            for test in tests.iter().filter(|t| !t.is_serial) {
                total += 1;
                if cache.contains_key(&test.key) {
                    cached += 1;
                }
            }

            if total == 0 || cached * 100 < total * AUTO_STATIC_MIN_COVERAGE_PCT {
                return SchedulerSelection {
                    mode: SchedulerMode::Dynamic,
                    reason: format!(
                        "auto: {cached}/{total} parallel files cached (<{AUTO_STATIC_MIN_COVERAGE_PCT}%)"
                    ),
                };
            }

            let total_est: f64 = plan.parallel_buckets.iter().map(|b| b.estimated_secs).sum();
            let avg_est = total_est / plan.parallel_buckets.len() as f64;
            let max_est = plan
                .parallel_buckets
                .iter()
                .map(|b| b.estimated_secs)
                .fold(0.0_f64, f64::max);

            if avg_est > 0.0 && max_est <= avg_est * AUTO_STATIC_MAX_IMBALANCE {
                SchedulerSelection {
                    mode: SchedulerMode::Static,
                    reason: format!("auto: warm cache {cached}/{total} files, balanced shards"),
                }
            } else {
                let ratio = if avg_est > 0.0 {
                    max_est / avg_est
                } else {
                    0.0
                };
                SchedulerSelection {
                    mode: SchedulerMode::Dynamic,
                    reason: format!(
                        "auto: skewed shard balance ({ratio:.2}x > {AUTO_STATIC_MAX_IMBALANCE:.2}x)"
                    ),
                }
            }
        }
    }
}

/// Weight applied to a worker's own warm import/conftest overlap relative to the
/// largest remaining unit's estimated duration.
const AFFINITY_BONUS_WEIGHT: f64 = 0.50;

/// Small penalty when an item's imports are already warmed by another worker and not
/// by the requesting worker, encouraging workers to specialize on distinct import groups
/// while still allowing work-stealing once a worker's preferred group is drained.
const OTHER_CLAIM_PENALTY: f64 = 0.20;

/// Divisor over average remaining per-worker work when sizing dynamic batches (factoring
/// self-scheduling). Starts with moderately large affinity-matched batches to amortize
/// `pytest.main()` overhead and tapers toward 1 unit near the tail for balance.
const BATCH_FACTOR: f64 = 2.0;

/// Floor on target batch duration (seconds) so fast files (such as pure unit tests) are
/// grouped into fewer `pytest.main()` sessions instead of paying per-file startup overhead.
const MIN_BATCH_SECS: f64 = 0.75;

/// Minimum Jaccard similarity between import sets required to pack two units into one
/// dynamic batch, preventing a shared helper package from mixing unrelated heavy imports.
const MIN_BATCH_IMPORT_JACCARD: f64 = 0.5;

/// Central LPT + import-affinity work-stealing queue shared across persistent workers.
///
/// Pending work units are kept in longest-processing-time (LPT) order. Whenever a worker
/// requests its next unit or batch, the queue scores each pending item by its estimated
/// duration plus an affinity bonus for imports and `conftest.py` directories already warm
/// in that worker, minus a small penalty for imports exclusively warm in other workers.
#[derive(Debug)]
pub struct WorkQueue {
    pending: Vec<WorkUnit>,
    worker_count: usize,
    worker_imports: Vec<HashSet<String>>,
    worker_conftests: Vec<HashSet<String>>,
    claimed_imports: HashMap<String, usize>,
}

impl WorkQueue {
    /// Create a new work queue for `worker_count` workers, sorting `units` in LPT order.
    pub fn new(mut units: Vec<WorkUnit>, worker_count: usize) -> Self {
        units.sort_by(|a, b| {
            b.estimated_secs
                .total_cmp(&a.estimated_secs)
                .then_with(|| b.affinity_imports.len().cmp(&a.affinity_imports.len()))
                .then_with(|| a.target.cmp(&b.target))
        });

        let slots = worker_count.max(1);
        Self {
            pending: units,
            worker_count: slots,
            worker_imports: (0..slots).map(|_| HashSet::new()).collect(),
            worker_conftests: (0..slots).map(|_| HashSet::new()).collect(),
            claimed_imports: HashMap::new(),
        }
    }

    /// Number of units still waiting to be dispatched.
    #[cfg(test)]
    pub fn remaining(&self) -> usize {
        self.pending.len()
    }

    /// Pop the highest-priority pending work unit for `worker_id` and record its
    /// imports and `conftest.py` directory as warm in that worker.
    pub fn pop_next(&mut self, worker_id: usize) -> Option<WorkUnit> {
        if self.pending.is_empty() {
            return None;
        }
        if worker_id >= self.worker_imports.len() {
            self.worker_imports.resize_with(worker_id + 1, HashSet::new);
            self.worker_conftests
                .resize_with(worker_id + 1, HashSet::new);
        }

        // `pending` is maintained in LPT order so index 0 always holds the max estimate.
        let max_est = self.pending[0].estimated_secs.max(0.05);
        let my_imports = &self.worker_imports[worker_id];
        let my_conftests = &self.worker_conftests[worker_id];

        let mut best_idx = 0usize;
        let mut best_score = f64::NEG_INFINITY;

        for (idx, unit) in self.pending.iter().enumerate() {
            let score = score_unit(
                unit,
                max_est,
                my_imports,
                my_conftests,
                &self.claimed_imports,
            );
            let is_better = match score.total_cmp(&best_score) {
                Ordering::Greater => true,
                Ordering::Equal => {
                    unit.estimated_secs
                        .total_cmp(&self.pending[best_idx].estimated_secs)
                        == Ordering::Greater
                }
                Ordering::Less => false,
            };
            if is_better {
                best_score = score;
                best_idx = idx;
            }
        }

        let unit = self.pending.remove(best_idx);
        self.record_worker_warmth(worker_id, &unit);

        Some(unit)
    }

    /// Pop an affinity-compatible batch of pending work units for `worker_id` using
    /// factoring self-scheduling (`remaining_secs / (worker_count * 2.0)`, floored at
    /// `MIN_BATCH_SECS`). Large stragglers always dispatch solo while groups of fast,
    /// affinity-matched files run together in a single `pytest.main()` invocation.
    pub fn pop_batch(&mut self, worker_id: usize) -> Vec<WorkUnit> {
        if self.pending.is_empty() {
            return Vec::new();
        }
        let remaining_secs: f64 = self.pending.iter().map(|u| u.estimated_secs).sum();
        let budget =
            (remaining_secs / (self.worker_count as f64 * BATCH_FACTOR)).max(MIN_BATCH_SECS);

        let Some(seed) = self.pop_next(worker_id) else {
            return Vec::new();
        };
        let mut batch_est = seed.estimated_secs;
        let mut batch = vec![seed];

        while batch_est < budget && !self.pending.is_empty() {
            let room = budget - batch_est;
            let Some(next_idx) = self.find_best_batch_candidate(worker_id, &batch[0], room) else {
                break;
            };
            let unit = self.pending.remove(next_idx);
            batch_est += unit.estimated_secs;
            self.record_worker_warmth(worker_id, &unit);
            batch.push(unit);
        }

        batch
    }

    fn record_worker_warmth(&mut self, worker_id: usize, unit: &WorkUnit) {
        let my_imports = &mut self.worker_imports[worker_id];
        for imp in &unit.affinity_imports {
            if my_imports.insert(imp.clone()) {
                *self.claimed_imports.entry(imp.clone()).or_insert(0) += 1;
            }
        }
        if !unit.conftest_dir.is_empty() {
            self.worker_conftests[worker_id].insert(unit.conftest_dir.clone());
        }
    }

    fn find_best_batch_candidate(
        &self,
        worker_id: usize,
        seed: &WorkUnit,
        room: f64,
    ) -> Option<usize> {
        let max_est = self.pending[0].estimated_secs.max(0.05);
        let my_imports = &self.worker_imports[worker_id];
        let my_conftests = &self.worker_conftests[worker_id];
        let mut best: Option<(usize, f64, f64)> = None;

        for (idx, unit) in self.pending.iter().enumerate() {
            if unit.estimated_secs > room || !is_batch_compatible(seed, unit) {
                continue;
            }
            let score = score_unit(
                unit,
                max_est,
                my_imports,
                my_conftests,
                &self.claimed_imports,
            );
            let replace = match best {
                None => true,
                Some((_, best_score, best_est)) => match score.total_cmp(&best_score) {
                    Ordering::Greater => true,
                    Ordering::Equal => {
                        unit.estimated_secs.total_cmp(&best_est) == Ordering::Greater
                    }
                    Ordering::Less => false,
                },
            };
            if replace {
                best = Some((idx, score, unit.estimated_secs));
            }
        }

        best.map(|(idx, _, _)| idx)
    }
}

fn is_batch_compatible(seed: &WorkUnit, candidate: &WorkUnit) -> bool {
    if seed.affinity_imports.is_empty() && candidate.affinity_imports.is_empty() {
        return seed.conftest_dir == candidate.conftest_dir;
    }
    if seed.affinity_imports.is_empty() || candidate.affinity_imports.is_empty() {
        return false;
    }
    let shared = candidate
        .affinity_imports
        .iter()
        .filter(|imp| seed.affinity_imports.contains(imp))
        .count();
    if shared == 0 {
        return false;
    }
    let union = seed.affinity_imports.len() + candidate.affinity_imports.len() - shared;
    (shared as f64 / union as f64) >= MIN_BATCH_IMPORT_JACCARD
}

fn score_unit(
    unit: &WorkUnit,
    max_est: f64,
    my_imports: &HashSet<String>,
    my_conftests: &HashSet<String>,
    claimed_imports: &HashMap<String, usize>,
) -> f64 {
    let mut own_overlap = 0.0_f64;
    let mut other_overlap = 0.0_f64;

    if !unit.affinity_imports.is_empty() {
        let total = unit.affinity_imports.len() as f64;
        let mut shared_mine = 0usize;
        let mut claimed_other = 0usize;

        for imp in &unit.affinity_imports {
            if my_imports.contains(imp) {
                shared_mine += 1;
            } else if claimed_imports.get(imp).copied().unwrap_or(0) > 0 {
                claimed_other += 1;
            }
        }
        own_overlap += shared_mine as f64 / total;
        other_overlap += claimed_other as f64 / total;
    }

    if !unit.conftest_dir.is_empty() && my_conftests.contains(&unit.conftest_dir) {
        own_overlap += 0.25;
    }

    unit.estimated_secs + own_overlap * max_est * AFFINITY_BONUS_WEIGHT
        - other_overlap * max_est * OTHER_CLAIM_PENALTY
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(target: &str, est: f64, imports: &[&str], conftest: &str) -> WorkUnit {
        WorkUnit {
            target: target.to_string(),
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
            affinity_imports: std::collections::BTreeSet::new(),
            conftest_dir: String::new(),
            is_serial: false,
            test_nodes: std::collections::BTreeSet::new(),
            split_safe: true,
        }
    }

    fn plan_with_loads(loads: &[f64], unit_count: usize) -> ExecutionPlan {
        let parallel_buckets = loads
            .iter()
            .enumerate()
            .map(|(id, &estimated_secs)| crate::planner::Bucket {
                id,
                files: vec![format!("tests/test_{id}.py")],
                estimated_secs,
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
            split_files: 0,
            split_test_count: 0,
        }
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

        let sel = resolve_scheduler_mode(SchedulerMode::Auto, &tests, &cache, &plan);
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

        let sel = resolve_scheduler_mode(SchedulerMode::Auto, &tests, &cache, &plan);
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

        let sel = resolve_scheduler_mode(SchedulerMode::Auto, &tests, &cache, &plan);
        assert_eq!(sel.mode, SchedulerMode::Dynamic);
        assert!(sel.describe().contains("skewed shard balance"));
    }

    #[test]
    fn resolve_scheduler_mode_should_respect_explicit_override() {
        let tests = vec![test_file("tests/test_0.py")];
        let plan = plan_with_loads(&[1.0, 1.0], 4);

        let dyn_sel =
            resolve_scheduler_mode(SchedulerMode::Dynamic, &tests, &TimingCache::new(), &plan);
        assert_eq!(dyn_sel.mode, SchedulerMode::Dynamic);
        let static_sel =
            resolve_scheduler_mode(SchedulerMode::Static, &tests, &TimingCache::new(), &plan);
        assert_eq!(static_sel.mode, SchedulerMode::Static);
    }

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
        let batch = queue.pop_batch(0);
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
        let batch = queue.pop_batch(0);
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
        let batch = queue.pop_batch(0);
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
        let batch = queue.pop_batch(0);
        let targets: Vec<&str> = batch.iter().map(|u| u.target.as_str()).collect();
        assert_eq!(targets, vec!["tests/a/test_1.py"]);
    }
}
