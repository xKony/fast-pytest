//! Non-negative projected coordinate descent estimator for per-library import costs.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::{TimingCache, BASE_COLLECTION_KEY, IMPORT_COST_PREFIX, MAX_STARTUP_OVERHEAD_SECS};

const IMPORT_COST_EMA_ALPHA: f64 = 0.3;
const IMPORT_PRIOR_RIDGE: f64 = 0.05;
const BASE_PRIOR_RIDGE_NO_EMPTY: f64 = 0.5;
const IMPORT_NEW_RIDGE: f64 = 1e-3;
const BASE_NEW_RIDGE: f64 = 0.05;
const IMPORT_FIT_MAX_ITERS: usize = 60;
const IMPORT_FIT_TOL: f64 = 1e-6;
const CONTRADICTION_MIN_SECS: f64 = 0.15;
const CONTRADICTION_RATIO: f64 = 0.85;

fn is_lower_bound_contradiction(prior: f64, observed_upper: f64) -> bool {
    prior - observed_upper > CONTRADICTION_MIN_SECS && observed_upper < prior * CONTRADICTION_RATIO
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
/// from observed `CollectionSample`s using non-negative projected coordinate descent.
///
/// Only libraries appearing in `samples` are updated; previously cached libraries absent
/// from a partial (e.g. `--changed`) run remain untouched.
pub fn update_import_costs(cache: &mut TimingCache, samples: &[CollectionSample]) {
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
            .filter(|s| !s.is_empty())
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
    let mut frozen_libs: HashSet<&str> = HashSet::new();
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
                    frozen_libs.insert(lib);
                    frozen_prior_sum += p;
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

        // Check whether the sum of all priors covering this row (including frozen ubiquitous
        // libraries) significantly exceeds the observed collection time.
        let all_libs_have_prior = unique_imports
            .iter()
            .all(|imp| frozen_libs.contains(imp) || existing_costs.contains_key(*imp));
        if all_libs_have_prior {
            if let Some(bp) = base_prior {
                let sum_p: f64 = unique_imports
                    .iter()
                    .filter_map(|imp| existing_costs.get(*imp))
                    .sum::<f64>()
                    + bp;
                if is_lower_bound_contradiction(sum_p, *y_raw) {
                    raw_row_contradictions.push(indices.clone());
                }
            }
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
    let mut w: Vec<f64> = Vec::with_capacity(num_vars);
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
        w.push(if contradicted[idx] {
            0.0
        } else {
            prior.unwrap_or(0.0)
        });
    }

    let mut residuals: Vec<f64> = rows
        .iter()
        .map(|(indices, y)| y - indices.iter().map(|&idx| w[idx]).sum::<f64>())
        .collect();

    for _ in 0..IMPORT_FIT_MAX_ITERS {
        let mut max_delta = 0.0_f64;
        for var_idx in 0..num_vars {
            if adj[var_idx].is_empty() {
                continue;
            }
            let prior_val = if contradicted[var_idx] {
                0.0
            } else {
                priors[var_idx].unwrap_or(0.0)
            };
            let lam = lambdas[var_idx];
            let mut num = lam * prior_val;
            let mut den = lam;
            for &row_idx in &adj[var_idx] {
                num += residuals[row_idx] + w[var_idx];
                den += 1.0;
            }
            let new_w = (num / den).clamp(0.0, MAX_STARTUP_OVERHEAD_SECS);
            let delta = new_w - w[var_idx];
            if delta != 0.0 {
                w[var_idx] = new_w;
                for &row_idx in &adj[var_idx] {
                    residuals[row_idx] -= delta;
                }
                max_delta = max_delta.max(delta.abs());
            }
        }
        if max_delta < IMPORT_FIT_TOL {
            break;
        }
    }

    for (idx, &lib) in active_libs.iter().enumerate() {
        let updated = if contradicted[idx] {
            if directly_contradicted[idx] {
                w[idx].min(min_raw_ys[idx])
            } else {
                w[idx]
            }
        } else {
            match priors[idx] {
                Some(prev) => (1.0 - IMPORT_COST_EMA_ALPHA) * prev + IMPORT_COST_EMA_ALPHA * w[idx],
                None => w[idx],
            }
        };
        cache.insert(format!("{IMPORT_COST_PREFIX}{lib}"), updated);
    }
    let updated_base = if contradicted[base_idx] {
        if directly_contradicted[base_idx] {
            w[base_idx].min(min_raw_ys[base_idx])
        } else {
            w[base_idx]
        }
    } else {
        match priors[base_idx] {
            Some(prev) => {
                (1.0 - IMPORT_COST_EMA_ALPHA) * prev + IMPORT_COST_EMA_ALPHA * w[base_idx]
            }
            None => w[base_idx],
        }
    };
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
}
