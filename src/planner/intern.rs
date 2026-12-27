use std::collections::{BTreeMap, HashMap, HashSet};

use crate::cache::target_file_key;
use crate::discovery::TestFile;
use crate::imports::import_idf_weight;

use super::{FileProfile, WorkUnit};

/// Compact, contiguous bit table storing `rows` bitsets of `num_bits` bits each.
pub(super) struct BitTable {
    words_per_row: usize,
    data: Vec<u64>,
}

impl BitTable {
    pub(super) fn new(rows: usize, num_bits: usize) -> Self {
        let words_per_row = num_bits.div_ceil(64);
        Self {
            words_per_row,
            data: vec![0; rows * words_per_row],
        }
    }

    pub(super) fn clear_prefix(&mut self, rows: usize) {
        let len = (rows * self.words_per_row).min(self.data.len());
        self.data[..len].fill(0);
    }

    pub(super) fn contains(&self, row: usize, bit: usize) -> bool {
        let offset = row * self.words_per_row + (bit >> 6);
        (self.data[offset] & (1_u64 << (bit & 63))) != 0
    }

    pub(super) fn insert(&mut self, row: usize, bit: usize) -> bool {
        let offset = row * self.words_per_row + (bit >> 6);
        let mask = 1_u64 << (bit & 63);
        let word = &mut self.data[offset];
        let is_new = (*word & mask) == 0;
        *word |= mask;
        is_new
    }
}

/// String-free interned tables shared across bucket-packing calls so scoring uses
/// dense slice indexing and bit tests instead of repeated string hashing.
pub(super) struct PackingContext<'a> {
    pub(super) import_names: Vec<&'a str>,
    pub(super) conftest_names: Vec<&'a str>,
    pub(super) import_weights: Vec<f64>,
    pub(super) import_costs: Vec<Option<f64>>,
    pub(super) positive_cost_imports: Vec<(usize, f64)>,
    pub(super) import_pool: Vec<usize>,
}

impl PackingContext<'_> {
    pub(super) fn num_imports(&self) -> usize {
        self.import_names.len()
    }

    pub(super) fn num_conftests(&self) -> usize {
        self.conftest_names.len()
    }

    pub(super) fn unit_import_ids(&self, unit: &InternedUnit<'_>) -> &[usize] {
        &self.import_pool[unit.import_start..unit.import_start + unit.import_len]
    }
}

#[derive(Clone, Copy)]
pub(super) struct InternedUnit<'a> {
    pub(super) target: &'a str,
    pub(super) extra_targets: &'a [String],
    pub(super) estimated_secs: f64,
    pub(super) import_start: usize,
    pub(super) import_len: usize,
    pub(super) raw_import_len: usize,
    pub(super) conftest_id: Option<usize>,
    pub(super) dominant_unknown: Option<usize>,
    pub(super) empty_import_secs: f64,
    pub(super) total_weight: f64,
    pub(super) has_unknown_positive_import: bool,
}

pub(super) struct PendingUnitMeta<'a> {
    target: &'a str,
    extra_targets: &'a [String],
    estimated_secs: f64,
    import_start: usize,
    import_len: usize,
    raw_import_len: usize,
    conftest_id: Option<usize>,
}

pub(super) struct PackingBuilder<'a> {
    import_ids: HashMap<&'a str, usize>,
    import_names: Vec<&'a str>,
    conftest_ids: HashMap<&'a str, usize>,
    conftest_names: Vec<&'a str>,
    import_pool: Vec<usize>,
    file_imports: HashMap<&'a str, HashSet<usize>>,
}

impl<'a> PackingBuilder<'a> {
    pub(super) fn new(estimated_files: usize) -> Self {
        Self {
            import_ids: HashMap::new(),
            import_names: Vec::new(),
            conftest_ids: HashMap::new(),
            conftest_names: Vec::new(),
            import_pool: Vec::new(),
            file_imports: HashMap::with_capacity(estimated_files),
        }
    }

    fn intern_import(&mut self, name: &'a str) -> usize {
        if let Some(&id) = self.import_ids.get(name) {
            return id;
        }
        let id = self.import_names.len();
        self.import_names.push(name);
        self.import_ids.insert(name, id);
        id
    }

    fn intern_conftest(&mut self, dir: &'a str) -> Option<usize> {
        if dir.is_empty() {
            return None;
        }
        if let Some(&id) = self.conftest_ids.get(dir) {
            return Some(id);
        }
        let id = self.conftest_names.len();
        self.conftest_names.push(dir);
        self.conftest_ids.insert(dir, id);
        Some(id)
    }

    pub(super) fn push_unit(
        &mut self,
        target: &'a str,
        extra_targets: &'a [String],
        estimated_secs: f64,
        imports: impl IntoIterator<Item = &'a str>,
        conftest_dir: &'a str,
    ) -> PendingUnitMeta<'a> {
        let import_start = self.import_pool.len();
        let mut raw_import_len = 0usize;
        for imp in imports {
            let id = self.intern_import(imp);
            self.import_pool.push(id);
            raw_import_len += 1;
        }
        let slice = &mut self.import_pool[import_start..];
        slice.sort_unstable();
        let unique_len = dedup_sorted_prefix(slice);
        self.import_pool.truncate(import_start + unique_len);

        let seen = self
            .file_imports
            .entry(target_file_key(target))
            .or_default();
        for &id in &self.import_pool[import_start..import_start + unique_len] {
            seen.insert(id);
        }

        let conftest_id = self.intern_conftest(conftest_dir);
        PendingUnitMeta {
            target,
            extra_targets,
            estimated_secs,
            import_start,
            import_len: unique_len,
            raw_import_len,
            conftest_id,
        }
    }

    pub(super) fn finish(
        self,
        pending: Vec<PendingUnitMeta<'a>>,
        import_costs_map: &BTreeMap<String, f64>,
    ) -> (PackingContext<'a>, Vec<InternedUnit<'a>>) {
        let num_imports = self.import_names.len();
        let total_docs = self.file_imports.len();
        let mut import_doc_freq = vec![0usize; num_imports];
        for seen in self.file_imports.values() {
            for &id in seen {
                import_doc_freq[id] += 1;
            }
        }
        // Compute IDF weights across distinct source files so splitting one heavy-import
        // file into many node IDs does not collapse that library's IDF weight.
        let import_weights: Vec<f64> = import_doc_freq
            .into_iter()
            .map(|df| import_idf_weight(df, total_docs))
            .collect();

        let mut import_costs = Vec::with_capacity(num_imports);
        let mut positive_cost_imports = Vec::new();
        for (id, &name) in self.import_names.iter().enumerate() {
            let cost = import_costs_map.get(name).copied();
            if let Some(c) = cost {
                if c > 0.0 {
                    positive_cost_imports.push((id, c));
                }
            }
            import_costs.push(cost);
        }

        let ctx = PackingContext {
            import_names: self.import_names,
            conftest_names: self.conftest_names,
            import_weights,
            import_costs,
            positive_cost_imports,
            import_pool: self.import_pool,
        };

        let units: Vec<InternedUnit<'a>> = pending
            .into_iter()
            .map(|m| {
                let imp_ids = &ctx.import_pool[m.import_start..m.import_start + m.import_len];
                let (
                    dominant_unknown,
                    empty_import_secs,
                    total_weight,
                    has_unknown_positive_import,
                ) = compute_unit_import_meta(&ctx, imp_ids);
                InternedUnit {
                    target: m.target,
                    extra_targets: m.extra_targets,
                    estimated_secs: m.estimated_secs,
                    import_start: m.import_start,
                    import_len: m.import_len,
                    raw_import_len: m.raw_import_len,
                    conftest_id: m.conftest_id,
                    dominant_unknown,
                    empty_import_secs,
                    total_weight,
                    has_unknown_positive_import,
                }
            })
            .collect();

        (ctx, units)
    }
}

fn dedup_sorted_prefix(slice: &mut [usize]) -> usize {
    if slice.len() <= 1 {
        return slice.len();
    }
    let mut write = 1usize;
    for read in 1..slice.len() {
        if slice[read] != slice[write - 1] {
            slice[write] = slice[read];
            write += 1;
        }
    }
    write
}

pub(super) fn compute_unit_import_meta(
    ctx: &PackingContext<'_>,
    imp_ids: &[usize],
) -> (Option<usize>, f64, f64, bool) {
    let mut empty_import_secs = 0.0_f64;
    let mut total_weight = 0.0_f64;
    let mut has_unknown_positive_import = false;
    let mut best_unknown: Option<(usize, f64)> = None;

    for &imp_id in imp_ids {
        let known_cost = ctx.import_costs[imp_id];
        if let Some(cost) = known_cost {
            empty_import_secs += cost;
        }
        let weight = ctx.import_weights[imp_id];
        if weight > 0.0 {
            total_weight += weight;
            if known_cost.is_none() {
                has_unknown_positive_import = true;
                let replace = match best_unknown {
                    None => true,
                    Some((best_id, best_w)) => {
                        weight > best_w + 1e-12
                            || ((weight - best_w).abs() <= 1e-12
                                && ctx.import_names[imp_id] < ctx.import_names[best_id])
                    }
                };
                if replace {
                    best_unknown = Some((imp_id, weight));
                }
            }
        }
    }

    (
        best_unknown.map(|(id, _)| id),
        empty_import_secs,
        total_weight,
        has_unknown_positive_import,
    )
}

pub(super) fn build_packing_context_for_tests<'a>(
    parallel_tests: &[&'a TestFile],
    profiles: &[FileProfile<'a>],
    import_costs: &BTreeMap<String, f64>,
) -> (PackingContext<'a>, Vec<InternedUnit<'a>>) {
    let mut builder = PackingBuilder::new(parallel_tests.len());
    let mut pending = Vec::with_capacity(parallel_tests.len());
    for (&test, profile) in parallel_tests.iter().zip(profiles) {
        pending.push(builder.push_unit(
            test.key.as_str(),
            &[],
            profile.est,
            test.affinity_imports.iter().map(String::as_str),
            test.conftest_dir.as_str(),
        ));
    }
    builder.finish(pending, import_costs)
}

pub(super) fn build_packing_context_for_units<'a>(
    work_units: &'a [WorkUnit],
    import_costs: &BTreeMap<String, f64>,
) -> (PackingContext<'a>, Vec<InternedUnit<'a>>) {
    let mut builder = PackingBuilder::new(work_units.len());
    let mut pending = Vec::with_capacity(work_units.len());
    for unit in work_units {
        pending.push(builder.push_unit(
            unit.target.as_str(),
            unit.grouped_targets.as_slice(),
            unit.estimated_secs,
            unit.affinity_imports.iter().map(String::as_str),
            unit.conftest_dir.as_str(),
        ));
    }
    builder.finish(pending, import_costs)
}

pub(super) fn sort_interned_units_lpt(units: &mut [InternedUnit<'_>]) {
    // LPT order: longest estimated duration first; on ties, place units with more imports
    // first so they seed buckets before pure-unit files.
    units.sort_by(|a, b| {
        b.estimated_secs
            .total_cmp(&a.estimated_secs)
            .then_with(|| b.raw_import_len.cmp(&a.raw_import_len))
            .then_with(|| a.target.cmp(b.target))
    });
}
