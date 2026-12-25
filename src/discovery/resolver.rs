//! Demand-driven memoized local Python module resolver and parallel BFS prewarmer.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::paths::{read_python_source, should_skip_dir};
use super::{map_maybe_parallel, PARALLEL_READ_THRESHOLD};
use crate::imports::extract_import_targets;

const TOP_PKG_ROOT_FILE: u8 = 1 << 0;
const TOP_PKG_ROOT_DIR: u8 = 1 << 1;
const TOP_PKG_SRC_FILE: u8 = 1 << 2;
const TOP_PKG_SRC_DIR: u8 = 1 << 3;

/// Cached entries of a single directory scanned on demand by [`LocalModuleResolver`].
struct DirListing {
    /// Stems of `.py` files in this directory (e.g. `"foo"` for `foo.py`, `"__init__"` for `__init__.py`).
    py_stems: HashSet<String>,
    /// Non-ignored subdirectory names in this directory.
    subdirs: HashSet<String>,
}

/// Demand-driven, memoized resolver for local Python module imports.
///
/// Indexes top-level entries of `root` and `root/src` once up front so third-party
/// imports require zero `stat()` syscalls, then lazily caches `read_dir()` listings
/// per traversed package directory so probing non-module imported symbols (functions,
/// classes, constants) requires zero filesystem syscalls.
pub(super) struct LocalModuleResolver<'a> {
    root: &'a Path,
    norecursedirs: &'a [String],
    top_pkgs: HashMap<String, u8>,
    dir_cache: HashMap<String, Option<DirListing>>,
    module_imports: HashMap<String, Option<Arc<BTreeSet<String>>>>,
}

impl<'a> LocalModuleResolver<'a> {
    pub(super) fn new(root: &'a Path, norecursedirs: &'a [String]) -> Self {
        let mut top_pkgs: HashMap<String, u8> = HashMap::new();
        let mut dir_cache: HashMap<String, Option<DirListing>> = HashMap::new();

        if let Some(root_listing) = Self::read_dir_listing(root, root, norecursedirs) {
            Self::record_top_pkgs(
                &mut top_pkgs,
                &root_listing,
                TOP_PKG_ROOT_FILE,
                TOP_PKG_ROOT_DIR,
            );
            dir_cache.insert(String::new(), Some(root_listing));
        } else {
            dir_cache.insert(String::new(), None);
        }

        if let Some(src_listing) = Self::read_dir_listing(root, &root.join("src"), norecursedirs) {
            Self::record_top_pkgs(
                &mut top_pkgs,
                &src_listing,
                TOP_PKG_SRC_FILE,
                TOP_PKG_SRC_DIR,
            );
            dir_cache.insert("src".to_string(), Some(src_listing));
        } else {
            dir_cache.insert("src".to_string(), None);
        }

        Self {
            root,
            norecursedirs,
            top_pkgs,
            dir_cache,
            module_imports: HashMap::new(),
        }
    }

    fn record_top_pkgs(
        top_pkgs: &mut HashMap<String, u8>,
        listing: &DirListing,
        file_bit: u8,
        dir_bit: u8,
    ) {
        for dir_name in &listing.subdirs {
            *top_pkgs.entry(dir_name.clone()).or_insert(0) |= dir_bit;
        }
        for stem in &listing.py_stems {
            *top_pkgs.entry(stem.clone()).or_insert(0) |= file_bit;
        }
    }

    fn read_dir_listing(root: &Path, dir: &Path, norecursedirs: &[String]) -> Option<DirListing> {
        let entries = fs::read_dir(dir).ok()?;
        let mut py_stems = HashSet::new();
        let mut subdirs = HashSet::new();
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            let file_name = entry.file_name();
            let name = file_name.to_string_lossy();
            if ft.is_dir() {
                if !should_skip_dir(root, &entry.path(), &name, norecursedirs) {
                    subdirs.insert(name.into_owned());
                }
            } else if ft.is_file() || (ft.is_symlink() && entry.path().is_file()) {
                if let Some(stem) = name.strip_suffix(".py") {
                    if !stem.is_empty() {
                        py_stems.insert(stem.to_string());
                    }
                }
            }
        }
        Some(DirListing { py_stems, subdirs })
    }

    fn get_dir_listing(&mut self, rel_dir: &str) -> Option<&DirListing> {
        if !self.dir_cache.contains_key(rel_dir) {
            let full_dir = if rel_dir.is_empty() {
                self.root.to_path_buf()
            } else {
                self.root.join(rel_dir)
            };
            let listing = Self::read_dir_listing(self.root, &full_dir, self.norecursedirs);
            self.dir_cache.insert(rel_dir.to_string(), listing);
        }
        self.dir_cache.get(rel_dir).and_then(Option::as_ref)
    }

    fn probe_in_base(&mut self, base_prefix: &str, parts: &[&str]) -> Option<(PathBuf, String)> {
        let (&last, parents) = parts.split_last()?;
        let mut dir_key = String::from(base_prefix);
        for &seg in parents {
            let has_subdir = self
                .get_dir_listing(&dir_key)
                .is_some_and(|listing| listing.subdirs.contains(seg));
            if !has_subdir {
                return None;
            }
            if !dir_key.is_empty() {
                dir_key.push('/');
            }
            dir_key.push_str(seg);
        }

        let listing = self.get_dir_listing(&dir_key)?;
        let (has_py, has_subdir) = (
            listing.py_stems.contains(last),
            listing.subdirs.contains(last),
        );

        if has_py {
            let rel_key = if dir_key.is_empty() {
                format!("{last}.py")
            } else {
                format!("{dir_key}/{last}.py")
            };
            let full_path = self.root.join(&rel_key);
            return Some((full_path, rel_key));
        }

        if has_subdir {
            let sub_dir_key = if dir_key.is_empty() {
                last.to_string()
            } else {
                format!("{dir_key}/{last}")
            };
            let has_init = self
                .get_dir_listing(&sub_dir_key)
                .is_some_and(|listing| listing.py_stems.contains("__init__"));
            if has_init {
                let rel_key = format!("{sub_dir_key}/__init__.py");
                let full_path = self.root.join(&rel_key);
                return Some((full_path, rel_key));
            }
        }

        None
    }

    /// Probe candidate `.py` / `__init__.py` paths for `target` under `root` and
    /// `root/src` using cached per-directory listings.
    fn probe_candidate_path(&mut self, target: &str) -> Option<(PathBuf, String)> {
        let parts: Vec<&str> = target.split('.').collect();
        let &top = parts.first()?;
        let &mask = self.top_pkgs.get(top)?;
        if parts
            .iter()
            .any(|p| p.is_empty() || *p == "." || *p == ".." || p.contains(['/', '\\']))
        {
            return None;
        }

        let check_root = if parts.len() == 1 {
            mask & (TOP_PKG_ROOT_FILE | TOP_PKG_ROOT_DIR) != 0
        } else {
            mask & TOP_PKG_ROOT_DIR != 0
        };
        if check_root {
            if let Some(found) = self.probe_in_base("", &parts) {
                return Some(found);
            }
        }

        let check_src = if parts.len() == 1 {
            mask & (TOP_PKG_SRC_FILE | TOP_PKG_SRC_DIR) != 0
        } else {
            mask & TOP_PKG_SRC_DIR != 0
        };
        if check_src {
            if let Some(found) = self.probe_in_base("src", &parts) {
                return Some(found);
            }
        }

        None
    }

    fn is_cached(&self, target: &str) -> bool {
        self.module_imports.contains_key(target)
    }

    fn seed_module_imports(&mut self, target: &str, imports: Option<BTreeSet<String>>) {
        self.module_imports
            .insert(target.to_string(), imports.map(Arc::new));
    }

    pub(super) fn lookup(&mut self, target: &str) -> Option<Arc<BTreeSet<String>>> {
        let top = target.split('.').next()?;
        if !self.top_pkgs.contains_key(top) {
            return None;
        }
        if let Some(cached) = self.module_imports.get(target) {
            return cached.as_ref().map(Arc::clone);
        }
        let parsed = self.probe_candidate_path(target).and_then(|(path, key)| {
            let source = read_python_source(&path).ok()?;
            Some(Arc::new(extract_import_targets(&source, &key)))
        });
        let result = parsed.as_ref().map(Arc::clone);
        self.module_imports.insert(target.to_string(), parsed);
        result
    }
}

/// Collect every local module target reachable within the same transitive depth budget as
/// [`crate::imports::expand_affinity_and_gui_imports`], probing and reading uncached modules
/// in parallel batches. The resolver cache is filled before expansion so the serial BFS
/// becomes pure in-memory pointer-chasing.
pub(super) fn prewarm_transitive_local_modules(
    resolver: &mut LocalModuleResolver<'_>,
    seed_targets: &[&BTreeSet<String>],
) {
    let mut frontier: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for targets in seed_targets {
        for target in *targets {
            if resolver.is_cached(target) || !seen.insert(target.clone()) {
                continue;
            }
            frontier.push(target.clone());
        }
    }

    for depth in 0..crate::imports::MAX_TRANSITIVE_IMPORT_DEPTH {
        if frontier.is_empty() {
            break;
        }
        let mut pending: Vec<(String, PathBuf, String)> = Vec::new();
        for target in frontier.drain(..) {
            if resolver.is_cached(&target) {
                continue;
            }
            if let Some((path, key)) = resolver.probe_candidate_path(&target) {
                pending.push((target, path, key));
            } else {
                resolver.seed_module_imports(&target, None);
            }
        }
        if pending.is_empty() {
            continue;
        }
        let parsed =
            map_maybe_parallel(&pending, PARALLEL_READ_THRESHOLD, |(target, path, key)| {
                let imports = read_python_source(path)
                    .ok()
                    .map(|source| extract_import_targets(&source, key));
                (target.as_str(), imports)
            });
        let enqueue_children = depth + 1 < crate::imports::MAX_TRANSITIVE_IMPORT_DEPTH;
        for (target, imports) in parsed {
            if enqueue_children {
                if let Some(imports) = &imports {
                    for child in imports.iter() {
                        if !resolver.is_cached(child) && seen.insert(child.clone()) {
                            frontier.push(child.clone());
                        }
                    }
                }
            }
            resolver.seed_module_imports(target, imports);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imports::expand_affinity_and_gui_imports;

    #[test]
    fn prewarm_transitive_local_modules_should_match_serial_expansion_across_parallel_bfs_levels() {
        let guard = crate::process::TempDir::create().expect("create temp dir");
        let root = guard.path();
        // 24 direct modules each chaining through 2 more hops to 72 local files, so the
        // BFS level batches cross PARALLEL_READ_THRESHOLD (16) and run on worker threads.
        fs::create_dir_all(root.join("pkg")).unwrap();
        for i in 0..24 {
            let direct = format!("pkg.d{i}");
            let mid = format!("pkg.m{i}");
            let leaf = format!("pkg.l{i}");
            fs::write(root.join(format!("pkg/d{i}.py")), format!("import {mid}\n")).unwrap();
            fs::write(
                root.join(format!("pkg/m{i}.py")),
                format!("import {leaf}\n"),
            )
            .unwrap();
            fs::write(
                root.join(format!("pkg/l{i}.py")),
                format!("import heavy_{i}\nfrom pkg import shared\n"),
            )
            .unwrap();
            let _ = (direct, leaf);
        }
        fs::write(root.join("pkg/__init__.py"), "import shared_top\n").unwrap();

        fs::create_dir_all(root.join("tests")).unwrap();
        for i in 0..24 {
            fs::write(
                root.join(format!("tests/test_{i}.py")),
                format!("import pkg.d{i}\ndef test_{i}(): pass\n"),
            )
            .unwrap();
        }

        // Serial oracle expansion using a fresh resolver with no prewarm.
        let seeds: Vec<BTreeSet<String>> = (0..24)
            .map(|i| BTreeSet::from([format!("pkg.d{i}")]))
            .collect();
        let mut serial_resolver = LocalModuleResolver::new(root, &[]);
        let serial_results: Vec<(BTreeSet<String>, BTreeSet<String>)> = seeds
            .iter()
            .map(|seed| {
                expand_affinity_and_gui_imports(seed, |target| serial_resolver.lookup(target))
            })
            .collect();

        let norecursedirs: Vec<String> = Vec::new();
        let mut prewarm_resolver = LocalModuleResolver::new(root, &norecursedirs);
        let seed_sets: Vec<BTreeSet<String>> = seeds;
        let seed_refs: Vec<&BTreeSet<String>> = seed_sets.iter().collect();
        prewarm_transitive_local_modules(&mut prewarm_resolver, &seed_refs);
        let parallel_results: Vec<(BTreeSet<String>, BTreeSet<String>)> = seed_sets
            .iter()
            .map(|seed| {
                expand_affinity_and_gui_imports(seed, |target| prewarm_resolver.lookup(target))
            })
            .collect();

        assert_eq!(parallel_results, serial_results);
        for (i, (affinity, gui)) in parallel_results.iter().enumerate() {
            assert!(
                affinity.contains(&format!("heavy_{i}")),
                "missing transitive third-party import for {i}: {affinity:?}"
            );
            assert!(!affinity.contains(&format!("heavy_{}", (i + 1) % 24)));
            assert!(gui.is_empty());
        }
    }

    #[test]
    fn local_module_resolver_should_respect_norecursedirs_and_probe_directly() {
        let guard = crate::process::TempDir::create().expect("create temp dir");
        let root = guard.path();
        fs::create_dir_all(root.join("ignored_pkg")).unwrap();
        fs::create_dir_all(root.join("pkg/sub_ignored")).unwrap();
        fs::create_dir_all(root.join("pkg/valid")).unwrap();
        fs::create_dir_all(root.join("src")).unwrap();

        fs::write(root.join("ignored_pkg/__init__.py"), "import polars\n").unwrap();
        fs::write(root.join("pkg/sub_ignored/mod.py"), "import duckdb\n").unwrap();
        fs::write(root.join("pkg/valid/mod.py"), "import openpyxl\n").unwrap();
        fs::write(root.join("shadow.py"), "import pandas\n").unwrap();
        fs::write(root.join("src/shadow.py"), "import numpy\n").unwrap();

        let norecursedirs = vec!["ignored_pkg".to_string(), "sub_ignored".to_string()];
        let mut resolver = LocalModuleResolver::new(root, &norecursedirs);

        assert!(resolver.lookup("ignored_pkg").is_none());
        assert!(resolver.lookup("pkg.sub_ignored.mod").is_none());
        let valid = resolver.lookup("pkg.valid.mod").expect("valid module");
        assert!(valid.contains("openpyxl"));

        // Non-module symbol returns None and caches miss.
        assert!(resolver.lookup("pkg.valid.mod.some_func").is_none());
        assert!(resolver.is_cached("pkg.valid.mod.some_func"));
        // Probing a symbol under a `.py` file never inserts a dir_cache entry for `pkg/valid/mod`.
        assert!(!resolver.dir_cache.contains_key("pkg/valid/mod"));
        assert!(resolver.dir_cache.contains_key("pkg/valid"));

        // Root module takes precedence over src/ module of the same name.
        let shadow = resolver.lookup("shadow").expect("shadow module");
        assert!(shadow.contains("pandas"));
        assert!(!shadow.contains("numpy"));
    }
}
