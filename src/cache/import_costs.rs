//! Symmetric, spike-resistant non-negative estimator for per-library import costs.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::{TimingCache, BASE_COLLECTION_KEY, IMPORT_COST_PREFIX, MAX_STARTUP_OVERHEAD_SECS};

const IMPORT_COST_EMA_ALPHA: f64 = 0.3;
const IMPORT_PRIOR_RIDGE: f64 = 0.05;
const BASE_PRIOR_RIDGE_NO_EMPTY: f64 = 0.5;
const IMPORT_NEW_RIDGE: f64 = 1e-3;
const BASE_NEW_RIDGE: f64 = 0.05;
const IMPORT_FIT_MAX_ITERS: usize = 400;
const IMPORT_FIT_TOL: f64 = 1e-7;
/// Positive-residual Huber transition threshold (seconds). Rows whose observed
/// collection time exceeds prediction by more than this contribute bounded linear
/// gradient so one CPU-starved sample cannot drag clean rows upward.
const POSITIVE_HUBER_DELTA_SECS: f64 = 0.35;
/// Maximum single-library cost (seconds) committed from a cold or reset fit so an
/// uncorroborated collection spike cannot poison the next warm auto-tuning run.
const COLD_MAX_IMPORT_COST_SECS: f64 = 5.0;
/// Absolute upper bound (seconds) for any single library's cached import cost.
const MAX_IMPORT_COST_SECS: f64 = 8.0;
/// Upper bound (seconds) for baseline pytest collection overhead without new imports.
const MAX_BASE_COLLECTION_SECS: f64 = 3.0;
/// Warm-update upward spike dampening parameters: cap the EMA target for a
/// non-contradicted prior at `prev * WARM_UPWARD_SPIKE_MULT + add`.
const WARM_UPWARD_SPIKE_MULT: f64 = 2.0;
const WARM_UPWARD_IMPORT_ADD_SECS: f64 = 1.0;
const WARM_UPWARD_BASE_ADD_SECS: f64 = 0.5;
const CONTRADICTION_MIN_SECS: f64 = 0.15;
const CONTRADICTION_RATIO: f64 = 0.85;

#[derive(Clone, Copy)]
struct CostBounds {
    cold_max: f64,
    hard_max: f64,
    warm_upward_add: f64,
}

const IMPORT_COST_BOUNDS: CostBounds = CostBounds {
    cold_max: COLD_MAX_IMPORT_COST_SECS,
    hard_max: MAX_IMPORT_COST_SECS,
    warm_upward_add: WARM_UPWARD_IMPORT_ADD_SECS,
};

const BASE_COLLECTION_BOUNDS: CostBounds = CostBounds {
    cold_max: MAX_BASE_COLLECTION_SECS,
    hard_max: MAX_BASE_COLLECTION_SECS,
    warm_upward_add: WARM_UPWARD_BASE_ADD_SECS,
};

#[derive(Clone, Copy)]
enum CostUpdateKind {
    Cold,
    Warm { prev: f64 },
    Contradicted { direct_upper_bound: Option<f64> },
}

fn is_lower_bound_contradiction(prior: f64, observed_upper: f64) -> bool {
    prior - observed_upper > CONTRADICTION_MIN_SECS && observed_upper < prior * CONTRADICTION_RATIO
}

fn commit_fitted_cost(fitted: f64, kind: CostUpdateKind, bounds: CostBounds) -> f64 {
    match kind {
        CostUpdateKind::Cold => fitted.clamp(0.0, bounds.cold_max),
        CostUpdateKind::Contradicted { direct_upper_bound } => {
            let bounded = direct_upper_bound.map_or(fitted, |upper| fitted.min(upper));
            bounded.clamp(0.0, bounds.cold_max)
        }
        CostUpdateKind::Warm { prev } => {
            let prev = prev.clamp(0.0, bounds.hard_max);
            let upward_cap =
                (prev * WARM_UPWARD_SPIKE_MULT + bounds.warm_upward_add).min(bounds.hard_max);
            let damped_target = fitted.clamp(0.0, upward_cap);
            ((1.0 - IMPORT_COST_EMA_ALPHA) * prev + IMPORT_COST_EMA_ALPHA * damped_target)
                .clamp(0.0, bounds.hard_max)
        }
    }
}

fn compute_asymmetric_huber_row_grads(
    rows: &[(Vec<usize>, f64)],
    point: &[f64],
    row_grads: &mut [f64],
) {
    for ((indices, y), grad) in rows.iter().zip(row_grads.iter_mut()) {
        let pred: f64 = indices.iter().map(|&idx| point[idx]).sum();
        // Derivative of asymmetric Huber loss w.r.t. prediction: quadratic when over-predicting
        // or within delta (hard lower-bound signal), bounded at -delta for large positive spikes.
        *grad = (pred - y).max(-POSITIVE_HUBER_DELTA_SECS);
    }
}

/// Minimize the ridge-regularized asymmetric-Huber objective over `[0, MAX_STARTUP_OVERHEAD_SECS]`
/// using diagonally preconditioned FISTA with adaptive gradient restart.
///
/// Every gradient update reads only the synchronized iterate `z`, so collinear columns with
/// identical priors and ridge weights receive bit-for-bit identical estimates regardless of
/// alphabetical variable order.
fn solve_symmetric_huber_nnls(
    rows: &[(Vec<usize>, f64)],
    adj: &[Vec<usize>],
    prior_vals: &[f64],
    lambdas: &[f64],
    initial_w: Vec<f64>,
) -> Vec<f64> {
    let num_vars = initial_w.len();
    let num_rows = rows.len();
    // Exact separable diagonal majorizer from Jensen's inequality on each binary row:
    // L_j = lambda_j + sum_{r in adj[j]} |R_r|.
    let lip: Vec<f64> = (0..num_vars)
        .map(|var_idx| {
            let row_weight: f64 = adj[var_idx]
                .iter()
                .map(|&row_idx| rows[row_idx].0.len() as f64)
                .sum();
            lambdas[var_idx] + row_weight
        })
        .collect();

    let mut w = initial_w;
    let mut z = w.clone();
    let mut w_next = vec![0.0_f64; num_vars];
    let mut row_grads = vec![0.0_f64; num_rows];
    let mut t = 1.0_f64;

    for _ in 0..IMPORT_FIT_MAX_ITERS {
        compute_asymmetric_huber_row_grads(rows, &z, &mut row_grads);

        let mut restart_dot = 0.0_f64;
        let mut max_step = 0.0_f64;
        let mut max_grad_step = 0.0_f64;

        for var_idx in 0..num_vars {
            if adj[var_idx].is_empty() {
                w_next[var_idx] = w[var_idx];
                continue;
            }
            let data_grad: f64 = adj[var_idx].iter().map(|&r| row_grads[r]).sum();
            let grad = lambdas[var_idx] * (z[var_idx] - prior_vals[var_idx]) + data_grad;
            let next = (z[var_idx] - grad / lip[var_idx]).clamp(0.0, MAX_STARTUP_OVERHEAD_SECS);
            w_next[var_idx] = next;
            let grad_step = z[var_idx] - next;
            let move_step = next - w[var_idx];
            restart_dot += lip[var_idx] * grad_step * move_step;
            max_grad_step = max_grad_step.max(grad_step.abs());
            max_step = max_step.max(move_step.abs());
        }

        if restart_dot > 0.0 {
            // Momentum overshot: restart from `w` with a guaranteed-monotone MM step.
            z.copy_from_slice(&w);
            t = 1.0;
            compute_asymmetric_huber_row_grads(rows, &z, &mut row_grads);
            max_step = 0.0;
            for var_idx in 0..num_vars {
                if adj[var_idx].is_empty() {
                    continue;
                }
                let data_grad: f64 = adj[var_idx].iter().map(|&r| row_grads[r]).sum();
                let grad = lambdas[var_idx] * (w[var_idx] - prior_vals[var_idx]) + data_grad;
                let next = (w[var_idx] - grad / lip[var_idx]).clamp(0.0, MAX_STARTUP_OVERHEAD_SECS);
                max_step = max_step.max((next - w[var_idx]).abs());
                w[var_idx] = next;
                z[var_idx] = next;
            }
            if max_step < IMPORT_FIT_TOL {
                break;
            }
            continue;
        }

        let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
        let beta = (t - 1.0) / t_next;
        for var_idx in 0..num_vars {
            z[var_idx] = w_next[var_idx] + beta * (w_next[var_idx] - w[var_idx]);
            w[var_idx] = w_next[var_idx];
        }
        t = t_next;

        if max_step < IMPORT_FIT_TOL && max_grad_step < IMPORT_FIT_TOL {
            break;
        }
    }

    w
}

/// One Python process's newly imported affinity libraries paired with its measured
/// `_TimingPlugin` collection duration (seconds).
#[derive(Debug, Clone, PartialEq)]
pub struct CollectionSample {
    pub imports: Vec<String>,
    pub secs: f64,
}

/// Return cached per-library import/collection cost estimates (seconds) stored under
/// [`IMPORT_COST_PREFIX`].
pub fn cached_import_costs(cache: &TimingCache) -> BTreeMap<String, f64> {
    cache
        .range::<str, _>((
            std::ops::Bound::Included(IMPORT_COST_PREFIX),
            std::ops::Bound::Unbounded,
        ))
        .take_while(|(k, _)| k.starts_with(IMPORT_COST_PREFIX))
        .filter_map(|(k, &v)| {
            if !v.is_finite() || v < 0.0 {
                return None;
            }
            let lib = k.strip_prefix(IMPORT_COST_PREFIX)?;
            (!lib.is_empty()).then(|| (lib.to_string(), v))
        })
        .collect()
}

/// Return the cached baseline pytest collection overhead (seconds), if present and valid.
pub fn cached_base_collection(cache: &TimingCache) -> Option<f64> {
    cache
        .get(BASE_COLLECTION_KEY)
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
}

/// Fit and EMA-smooth per-library import/collection costs and baseline collection overhead
/// from observed `CollectionSample`s using symmetric, spike-resistant non-negative fitting.
///
/// Only libraries appearing in `samples` are updated; previously cached libraries absent
/// from a partial (e.g. `--changed`) run remain untouched.
#[cfg(test)]
pub fn update_import_costs(cache: &mut TimingCache, samples: &[CollectionSample]) {
    update_import_costs_excluding(cache, samples, &BTreeSet::new());
}

/// Update `cache`'s `__meta__/base_collection_secs` and `__meta__/import_cost/<lib>` entries
/// from observed `CollectionSample`s using symmetric, spike-resistant non-negative fitting,
/// excluding any library names in `excluded_libs` (such as local test packages, #190) and
/// removing stale entries for them.
pub fn update_import_costs_excluding(
    cache: &mut TimingCache,
    samples: &[CollectionSample],
    excluded_libs: &BTreeSet<String>,
) {
    for lib in excluded_libs {
        cache.remove(&format!("{IMPORT_COST_PREFIX}{lib}"));
    }
    let valid_samples: Vec<(&[String], f64)> = samples
        .iter()
        .filter(|s| s.secs.is_finite() && s.secs >= 0.0)
        .map(|s| {
            (
                s.imports.as_slice(),
                s.secs.clamp(0.0, MAX_STARTUP_OVERHEAD_SECS),
            )
        })
        .collect();
    if valid_samples.is_empty() {
        return;
    }

    let num_rows = valid_samples.len();
    let mut lib_row_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut lib_min_raw_y: HashMap<&str, f64> = HashMap::new();
    let mut min_raw_y_all = f64::INFINITY;
    let mut has_truly_empty_sample = false;
    let mut deduped_samples: Vec<(Vec<&str>, f64)> = Vec::with_capacity(num_rows);

    for &(imports, y) in &valid_samples {
        min_raw_y_all = min_raw_y_all.min(y);
        let mut unique: Vec<&str> = imports
            .iter()
            .map(String::as_str)
            .filter(|s| !s.is_empty() && !excluded_libs.contains(*s))
            .collect();
        unique.sort_unstable();
        unique.dedup();
        if unique.is_empty() {
            has_truly_empty_sample = true;
        }
        for &imp in &unique {
            *lib_row_counts.entry(imp).or_insert(0) += 1;
            lib_min_raw_y
                .entry(imp)
                .and_modify(|cur| *cur = cur.min(y))
                .or_insert(y);
        }
        deduped_samples.push((unique, y));
    }

    let existing_costs = cached_import_costs(cache);
    let base_prior = cached_base_collection(cache);

    // Partition libraries into active (identifiable in this batch), frozen (ubiquitous
    // with a non-contradicted prior), and excluded (unidentifiable without a prior, or
    // ubiquitous with a prior contradicted by a faster observed sample).
    let mut active_libs: Vec<&str> = Vec::new();
    let mut frozen_prior_sum = 0.0_f64;
    let mut frozen_libs: Vec<&str> = Vec::new();
    let single_sample_multi_import = num_rows == 1 && deduped_samples[0].0.len() > 1;

    for (&lib, &count) in &lib_row_counts {
        let prior = existing_costs.get(lib).copied();
        let min_y = lib_min_raw_y.get(lib).copied().unwrap_or(f64::INFINITY);
        let directly_contradicted = prior.is_some_and(|p| is_lower_bound_contradiction(p, min_y));
        let is_ubiquitous = count == num_rows;

        if is_ubiquitous {
            match prior {
                None => {
                    // Indistinguishable from the baseline intercept; do not commit a bogus cost.
                    continue;
                }
                Some(_) if directly_contradicted => {
                    // Drop a physically impossible prior for an unidentifiable ubiquitous library
                    // so it stops poisoning future regressions and shard scoring.
                    cache.remove(&format!("{IMPORT_COST_PREFIX}{lib}"));
                    continue;
                }
                Some(p) if num_rows > 1 || single_sample_multi_import => {
                    // Hold an existing non-contradicted ubiquitous prior steady rather than
                    // letting it absorb the shared minimum collection time of sibling libraries.
                    frozen_libs.push(lib);
                    frozen_prior_sum += p.clamp(0.0, MAX_IMPORT_COST_SECS);
                    continue;
                }
                Some(_) => {
                    // Explicit single-sample, single-library partial update: allow fitting against
                    // the stiff baseline prior.
                }
            }
        }
        active_libs.push(lib);
    }

    if !frozen_libs.is_empty() && is_lower_bound_contradiction(frozen_prior_sum, min_raw_y_all) {
        for lib in frozen_libs.drain(..) {
            cache.remove(&format!("{IMPORT_COST_PREFIX}{lib}"));
        }
        frozen_prior_sum = 0.0;
    }

    // If no active libraries remain and there is no genuinely import-free sample, avoid
    // pushing uncached library import costs into `base_collection_secs`.
    if active_libs.is_empty() && !has_truly_empty_sample {
        return;
    }

    let lib_index: HashMap<&str, usize> = active_libs
        .iter()
        .enumerate()
        .map(|(idx, &name)| (name, idx))
        .collect();
    let base_idx = active_libs.len();
    let num_vars = base_idx + 1;

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); num_vars];
    let mut rows: Vec<(Vec<usize>, f64)> = Vec::with_capacity(num_rows);
    let mut raw_row_contradictions: Vec<Vec<usize>> = Vec::new();

    for (row_idx, (unique_imports, y_raw)) in deduped_samples.iter().enumerate() {
        let mut indices: Vec<usize> = unique_imports
            .iter()
            .filter_map(|imp| lib_index.get(imp).copied())
            .collect();
        indices.push(base_idx);
        for &var_idx in &indices {
            adj[var_idx].push(row_idx);
        }

        // Non-negativity guarantees any sum of known priors in a row is a lower bound
        // on the row's observed collection time, even when uncached libraries also appear.
        let sum_known_priors: f64 = unique_imports
            .iter()
            .filter_map(|imp| existing_costs.get(*imp))
            .sum::<f64>()
            + base_prior.unwrap_or(0.0);
        if sum_known_priors > 0.0 && is_lower_bound_contradiction(sum_known_priors, *y_raw) {
            raw_row_contradictions.push(indices.clone());
        }

        let y_adj = (y_raw - frozen_prior_sum).max(0.0);
        rows.push((indices, y_adj));
    }

    let mut priors: Vec<Option<f64>> = Vec::with_capacity(num_vars);
    let mut min_raw_ys: Vec<f64> = Vec::with_capacity(num_vars);
    let mut directly_contradicted: Vec<bool> = vec![false; num_vars];
    let mut contradicted: Vec<bool> = vec![false; num_vars];

    for (idx, &lib) in active_libs.iter().enumerate() {
        let prior = existing_costs.get(lib).copied();
        let min_y = lib_min_raw_y.get(lib).copied().unwrap_or(f64::INFINITY);
        priors.push(prior);
        min_raw_ys.push(min_y);
        if prior.is_some_and(|p| is_lower_bound_contradiction(p, min_y)) {
            directly_contradicted[idx] = true;
            contradicted[idx] = true;
        }
    }
    priors.push(base_prior);
    min_raw_ys.push(min_raw_y_all);
    if base_prior.is_some_and(|p| is_lower_bound_contradiction(p, min_raw_y_all)) {
        directly_contradicted[base_idx] = true;
        contradicted[base_idx] = true;
    }
    for indices in raw_row_contradictions {
        for var_idx in indices {
            contradicted[var_idx] = true;
        }
    }

    let has_empty_sample = rows.iter().any(|(indices, _)| indices.len() == 1);
    let mut lambdas: Vec<f64> = Vec::with_capacity(num_vars);
    let mut prior_vals: Vec<f64> = Vec::with_capacity(num_vars);
    for (idx, &prior) in priors.iter().enumerate() {
        let is_base = idx == base_idx;
        let lam = if contradicted[idx] || prior.is_none() {
            if is_base {
                BASE_NEW_RIDGE
            } else {
                IMPORT_NEW_RIDGE
            }
        } else if is_base && !has_empty_sample {
            BASE_PRIOR_RIDGE_NO_EMPTY
        } else {
            IMPORT_PRIOR_RIDGE
        };
        lambdas.push(lam);
        let hard_max = if is_base {
            MAX_BASE_COLLECTION_SECS
        } else {
            MAX_IMPORT_COST_SECS
        };
        prior_vals.push(if contradicted[idx] {
            0.0
        } else {
            prior.unwrap_or(0.0).clamp(0.0, hard_max)
        });
    }

    let initial_w = prior_vals.clone();
    let w = solve_symmetric_huber_nnls(&rows, &adj, &prior_vals, &lambdas, initial_w);

    for (idx, &lib) in active_libs.iter().enumerate() {
        let kind = if contradicted[idx] {
            CostUpdateKind::Contradicted {
                direct_upper_bound: directly_contradicted[idx].then_some(min_raw_ys[idx]),
            }
        } else if let Some(prev) = priors[idx] {
            CostUpdateKind::Warm { prev }
        } else {
            CostUpdateKind::Cold
        };
        let updated = commit_fitted_cost(w[idx], kind, IMPORT_COST_BOUNDS);
        cache.insert(format!("{IMPORT_COST_PREFIX}{lib}"), updated);
    }
    let base_kind = if contradicted[base_idx] {
        CostUpdateKind::Contradicted {
            direct_upper_bound: directly_contradicted[base_idx].then_some(min_raw_ys[base_idx]),
        }
    } else if let Some(prev) = priors[base_idx] {
        CostUpdateKind::Warm { prev }
    } else {
        CostUpdateKind::Cold
    };
    let updated_base = commit_fitted_cost(w[base_idx], base_kind, BASE_COLLECTION_BOUNDS);
    cache.insert(BASE_COLLECTION_KEY.to_string(), updated_base);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_import_costs_should_recover_per_library_costs_and_ema_smooth() {
        let mut cache = TimingCache::new();
        let samples = vec![
            CollectionSample {
                imports: vec!["bizapp".to_string(), "pandas".to_string()],
                secs: 1.00,
            },
            CollectionSample {
                imports: Vec::new(),
                secs: 0.04,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string(), "polars".to_string()],
                secs: 1.12,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string(), "openpyxl".to_string()],
                secs: 0.56,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string()],
                secs: 0.08,
            },
        ];

        update_import_costs(&mut cache, &samples);
        let costs = cached_import_costs(&cache);
        let base = cached_base_collection(&cache).expect("base collection secs");
        assert!((base - 0.04).abs() < 0.02, "base={base}");
        assert!((costs["bizapp"] - 0.04).abs() < 0.02, "costs={costs:?}");
        assert!((costs["openpyxl"] - 0.48).abs() < 0.03, "costs={costs:?}");
        assert!((costs["pandas"] - 0.92).abs() < 0.03, "costs={costs:?}");
        assert!((costs["polars"] - 1.04).abs() < 0.03, "costs={costs:?}");

        // Partial update only touching `polars` must preserve other cached libraries.
        let prev_pandas = costs["pandas"];
        let prev_polars = costs["polars"];
        update_import_costs(
            &mut cache,
            &[CollectionSample {
                imports: vec!["polars".to_string()],
                secs: 2.04,
            }],
        );
        let updated = cached_import_costs(&cache);
        assert!((updated["pandas"] - prev_pandas).abs() < 1e-6);
        assert!(updated["polars"] > prev_polars + 0.2);
    }

    #[test]
    fn update_import_costs_should_not_misattribute_collinear_ubiquitous_import() {
        let mut cache = TimingCache::new();
        // Every sample contains ubiquitous `bizapp` (e.g. empty __init__.py) with no
        // import-free sample; `bizapp` must not absorb the shared minimum collection cost
        // or clamp `polars` to 0.0.
        let samples = vec![
            CollectionSample {
                imports: vec!["bizapp".to_string(), "pandas".to_string()],
                secs: 4.20,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string(), "polars".to_string()],
                secs: 1.00,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string(), "openpyxl".to_string()],
                secs: 1.56,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string()],
                secs: 0.08,
            },
        ];

        update_import_costs(&mut cache, &samples);
        let costs = cached_import_costs(&cache);
        let base = cached_base_collection(&cache).expect("base collection secs");
        assert!(
            !costs.contains_key("bizapp"),
            "ubiquitous unidentifiable bizapp must not be written: {costs:?}"
        );
        assert!((base - 0.08).abs() < 0.02, "base={base}");
        assert!((costs["polars"] - 0.92).abs() < 0.03, "costs={costs:?}");
        assert!((costs["openpyxl"] - 1.48).abs() < 0.03, "costs={costs:?}");
        assert!((costs["pandas"] - 4.12).abs() < 0.03, "costs={costs:?}");

        // Even without a `[bizapp]`-only sample, `polars` must never be clamped to 0.0.
        let mut cache_no_unit = TimingCache::new();
        update_import_costs(&mut cache_no_unit, &samples[..3]);
        let costs_no_unit = cached_import_costs(&cache_no_unit);
        assert!(!costs_no_unit.contains_key("bizapp"));
        assert!(
            costs_no_unit["polars"] > 0.85,
            "polars should not be clamped near 0: {costs_no_unit:?}"
        );
        assert!(
            costs_no_unit["pandas"] > costs_no_unit["openpyxl"]
                && costs_no_unit["openpyxl"] > costs_no_unit["polars"],
            "expected pandas > openpyxl > polars: {costs_no_unit:?}"
        );
    }

    #[test]
    fn update_import_costs_should_recover_from_contradictory_lower_bound_samples() {
        let mut cache = TimingCache::new();
        // Seed the poisoned Run #1 cache reported in issue #68.
        cache.insert(format!("{IMPORT_COST_PREFIX}bizapp"), 2.0048);
        cache.insert(format!("{IMPORT_COST_PREFIX}polars"), 0.0);
        cache.insert(format!("{IMPORT_COST_PREFIX}pandas"), 4.1958);
        cache.insert(format!("{IMPORT_COST_PREFIX}openpyxl"), 1.5657);
        cache.insert(BASE_COLLECTION_KEY.to_string(), 0.0048);

        let fresh_samples = vec![
            CollectionSample {
                imports: vec!["bizapp".to_string(), "pandas".to_string()],
                secs: 2.00,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string(), "polars".to_string()],
                secs: 1.00,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string(), "openpyxl".to_string()],
                secs: 0.55,
            },
            CollectionSample {
                imports: vec!["bizapp".to_string()],
                secs: 0.08,
            },
        ];

        update_import_costs(&mut cache, &fresh_samples);
        let costs = cached_import_costs(&cache);
        let base = cached_base_collection(&cache).expect("base collection secs");
        assert!(
            !costs.contains_key("bizapp"),
            "contradicted ubiquitous bizapp prior should be evicted: {costs:?}"
        );
        assert!((base - 0.08).abs() < 0.03, "base={base}");
        assert!((costs["polars"] - 0.92).abs() < 0.05, "costs={costs:?}");
        assert!((costs["openpyxl"] - 0.47).abs() < 0.05, "costs={costs:?}");
        assert!((costs["pandas"] - 1.92).abs() < 0.05, "costs={costs:?}");
    }

    #[test]
    fn update_import_costs_should_split_collinear_non_ubiquitous_group_symmetrically() {
        let group = [
            "dotenv", "lightgbm", "openai", "pandas", "sklearn", "xgboost", "yfinance",
        ];
        let mut with_plotly: Vec<String> = group.iter().map(|s| (*s).to_string()).collect();
        with_plotly.push("plotly".to_string());
        let samples = vec![
            CollectionSample {
                imports: group.iter().map(|s| (*s).to_string()).collect(),
                secs: 25.10,
            },
            CollectionSample {
                imports: with_plotly,
                secs: 28.80,
            },
            CollectionSample {
                imports: Vec::new(),
                secs: 0.10,
            },
        ];

        let mut cache = TimingCache::new();
        update_import_costs(&mut cache, &samples);
        let costs = cached_import_costs(&cache);
        let base = cached_base_collection(&cache).expect("base collection secs");

        assert!((base - 0.10).abs() < 0.03, "base={base}");
        assert!((costs["plotly"] - 3.70).abs() < 0.05, "costs={costs:?}");
        let expected_share = 25.00 / 7.0;
        for lib in group {
            assert!(
                (costs[lib] - expected_share).abs() < 0.05,
                "expected {lib} near {expected_share:.3}s, got {:.4}s ({costs:?})",
                costs[lib]
            );
            assert!(
                (costs[lib] - costs[group[0]]).abs() < 1e-9,
                "collinear libraries must be bit-for-bit symmetric: {costs:?}"
            );
        }

        // Renaming the first library alphabetically to sort last must yield the exact same share.
        let renamed_samples: Vec<CollectionSample> = samples
            .into_iter()
            .map(|s| CollectionSample {
                imports: s
                    .imports
                    .into_iter()
                    .map(|imp| {
                        if imp == "dotenv" {
                            "zzz_dotenv".to_string()
                        } else {
                            imp
                        }
                    })
                    .collect(),
                secs: s.secs,
            })
            .collect();
        let mut renamed_cache = TimingCache::new();
        update_import_costs(&mut renamed_cache, &renamed_samples);
        let renamed_costs = cached_import_costs(&renamed_cache);
        assert!(
            (renamed_costs["zzz_dotenv"] - costs["dotenv"]).abs() < 1e-9,
            "alphabetical order must not change attribution: orig={costs:?}, renamed={renamed_costs:?}"
        );
    }

    #[test]
    fn update_import_costs_should_dampen_in_batch_collection_spike() {
        let mut cache = TimingCache::new();
        let samples = vec![
            CollectionSample {
                imports: Vec::new(),
                secs: 0.05,
            },
            CollectionSample {
                imports: vec!["pandas".to_string()],
                secs: 1.90,
            },
            CollectionSample {
                imports: vec!["pandas".to_string()],
                secs: 2.00,
            },
            CollectionSample {
                imports: vec!["pandas".to_string()],
                secs: 25.00,
            },
        ];

        update_import_costs(&mut cache, &samples);
        let costs = cached_import_costs(&cache);
        let base = cached_base_collection(&cache).expect("base collection secs");
        assert!((base - 0.05).abs() < 0.10, "base={base}");
        assert!(
            costs["pandas"] < 2.40 && costs["pandas"] > 1.75,
            "single spiked row should be damped instead of averaging to ~9.6s: {costs:?}"
        );

        // Cross-row spike on a combined import set must not drag isolated clean rows upward.
        let mut cross_cache = TimingCache::new();
        let cross_samples = vec![
            CollectionSample {
                imports: Vec::new(),
                secs: 0.05,
            },
            CollectionSample {
                imports: vec!["dotenv".to_string()],
                secs: 0.13,
            },
            CollectionSample {
                imports: vec!["pandas".to_string()],
                secs: 1.95,
            },
            CollectionSample {
                imports: vec!["dotenv".to_string(), "pandas".to_string()],
                secs: 25.00,
            },
        ];
        update_import_costs(&mut cross_cache, &cross_samples);
        let cross_costs = cached_import_costs(&cross_cache);
        assert!(
            cross_costs["dotenv"] < 0.60,
            "cross-row spike poisoned dotenv: {cross_costs:?}"
        );
        assert!(
            cross_costs["pandas"] < 2.50,
            "cross-row spike poisoned pandas: {cross_costs:?}"
        );
    }

    #[test]
    fn update_import_costs_should_clamp_uncorroborated_cold_collection_spike() {
        let mut cache = TimingCache::new();
        let samples = vec![
            CollectionSample {
                imports: Vec::new(),
                secs: 12.0,
            },
            CollectionSample {
                imports: vec!["dotenv".to_string()],
                secs: 37.0,
            },
        ];

        update_import_costs(&mut cache, &samples);
        let costs = cached_import_costs(&cache);
        let base = cached_base_collection(&cache).expect("base collection secs");
        assert!(
            base <= MAX_BASE_COLLECTION_SECS + 1e-9,
            "base collection spike should be clamped: {base}"
        );
        assert!(
            costs["dotenv"] <= COLD_MAX_IMPORT_COST_SECS + 1e-9,
            "cold single-library spike should be clamped: {costs:?}"
        );
    }

    #[test]
    fn update_import_costs_should_dampen_single_run_warm_collection_spike() {
        let mut cache = TimingCache::new();
        cache.insert(BASE_COLLECTION_KEY.to_string(), 0.05);
        cache.insert(format!("{IMPORT_COST_PREFIX}dotenv"), 0.08);

        // One CPU-starved run spikes `dotenv` from 0.08s to 25.0s.
        update_import_costs(
            &mut cache,
            &[
                CollectionSample {
                    imports: Vec::new(),
                    secs: 0.05,
                },
                CollectionSample {
                    imports: vec!["dotenv".to_string()],
                    secs: 25.00,
                },
            ],
        );
        let after_spike = cached_import_costs(&cache);
        assert!(
            after_spike["dotenv"] < 0.50,
            "warm single-run spike should be strongly damped: {after_spike:?}"
        );

        // Next clean run contradicts the elevated estimate and snaps back near 0.08s.
        update_import_costs(
            &mut cache,
            &[
                CollectionSample {
                    imports: Vec::new(),
                    secs: 0.05,
                },
                CollectionSample {
                    imports: vec!["dotenv".to_string()],
                    secs: 0.13,
                },
            ],
        );
        let recovered = cached_import_costs(&cache);
        assert!(
            (recovered["dotenv"] - 0.08).abs() < 0.03,
            "clean follow-up run should immediately recover: {recovered:?}"
        );
    }

    #[test]
    fn update_import_costs_should_heal_legacy_collinear_poisoned_cache() {
        let mut cache = TimingCache::new();
        // Seed the poisoned 0.3.0 cache reported in issue #170.
        cache.insert(BASE_COLLECTION_KEY.to_string(), 0.05);
        cache.insert(format!("{IMPORT_COST_PREFIX}dotenv"), 25.0391);
        cache.insert(format!("{IMPORT_COST_PREFIX}plotly"), 3.7284);
        for lib in [
            "lightgbm", "openai", "pandas", "sklearn", "xgboost", "yfinance",
        ] {
            cache.insert(format!("{IMPORT_COST_PREFIX}{lib}"), 0.0);
        }

        let group = [
            "dotenv", "lightgbm", "openai", "pandas", "sklearn", "xgboost", "yfinance",
        ];
        update_import_costs(
            &mut cache,
            &[
                CollectionSample {
                    imports: Vec::new(),
                    secs: 0.05,
                },
                CollectionSample {
                    imports: group.iter().map(|s| (*s).to_string()).collect(),
                    secs: 14.05,
                },
            ],
        );
        let healed = cached_import_costs(&cache);
        for lib in group {
            assert!(
                (healed[lib] - 2.0).abs() < 0.05,
                "expected poisoned collinear group to heal symmetrically near 2.0s: {healed:?}"
            );
        }
    }

    #[test]
    fn update_import_costs_excluding_should_drop_local_test_package_and_attribute_real_lib() {
        let mut cache = TimingCache::new();
        cache.insert(format!("{IMPORT_COST_PREFIX}tests"), 0.2074);
        let excluded = std::collections::BTreeSet::from(["tests".to_string()]);

        update_import_costs_excluding(
            &mut cache,
            &[
                CollectionSample {
                    imports: vec!["tests".to_string()],
                    secs: 0.05,
                },
                CollectionSample {
                    imports: vec!["tests".to_string(), "rich".to_string()],
                    secs: 0.25,
                },
            ],
            &excluded,
        );

        let costs = cached_import_costs(&cache);
        assert!(
            !costs.contains_key("tests"),
            "excluded local test package must not remain in import_costs: {costs:?}"
        );
        assert!(
            (costs["rich"] - 0.20).abs() < 0.05,
            "expected real library cost to be attributed to rich: {costs:?}"
        );
    }
}
