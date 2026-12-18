use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use crate::planner::WorkUnit;

/// Execution scheduler strategy for parallel tests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum SchedulerMode {
    /// Dynamic work-stealing queue backed by persistent warm Python workers.
    #[default]
    Dynamic,
    /// Classic static LPT + import-affinity pre-assigned shards.
    Static,
}

impl SchedulerMode {
    /// Parse a scheduler mode name (`"dynamic"` or `"static"`, case-insensitive).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "dynamic" => Some(Self::Dynamic),
            "static" => Some(Self::Static),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dynamic => "dynamic",
            Self::Static => "static",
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

/// Central LPT + import-affinity work-stealing queue shared across persistent workers.
///
/// Pending work units are kept in longest-processing-time (LPT) order. Whenever a worker
/// requests its next unit, the queue scores each pending item by its estimated duration
/// plus an affinity bonus for imports and `conftest.py` directories already warm in that
/// worker, minus a small penalty for imports exclusively warm in other workers.
#[derive(Debug)]
pub struct WorkQueue {
    pending: Vec<WorkUnit>,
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
        let my_imports = &mut self.worker_imports[worker_id];
        for imp in &unit.affinity_imports {
            if my_imports.insert(imp.clone()) {
                *self.claimed_imports.entry(imp.clone()).or_insert(0) += 1;
            }
        }
        if !unit.conftest_dir.is_empty() {
            self.worker_conftests[worker_id].insert(unit.conftest_dir.clone());
        }

        Some(unit)
    }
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
    fn scheduler_mode_parse_should_accept_dynamic_and_static_case_insensitively() {
        assert_eq!(
            SchedulerMode::parse("dynamic"),
            Some(SchedulerMode::Dynamic)
        );
        assert_eq!(SchedulerMode::parse("STATIC"), Some(SchedulerMode::Static));
        assert_eq!(SchedulerMode::parse(" unknown "), None);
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
}
