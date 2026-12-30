mod lexer;
mod stdlib;

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::gui::classify_gui_import_target;

#[cfg(test)]
pub(crate) use lexer::for_each_logical_code_line;
pub(crate) use lexer::{for_each_logical_code_line_with_all_strings, split_unquoted_semicolons};
pub use stdlib::is_stdlib;

/// Canonical Python module path derived from a normalized relative `.py` file key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModulePath {
    parts: Vec<String>,
    pub is_init: bool,
}

impl ModulePath {
    pub fn from_file_key(file_key: &str) -> Option<Self> {
        let trimmed = file_key.strip_suffix(".py")?;
        let mut parts: Vec<&str> = trimmed.split('/').collect();
        if parts.first() == Some(&"src") && parts.len() > 1 {
            parts.remove(0);
        }
        let is_init = parts.last() == Some(&"__init__");
        if is_init {
            parts.pop();
        }
        if parts.is_empty() {
            return None;
        }
        Some(Self {
            parts: parts.into_iter().map(String::from).collect(),
            is_init,
        })
    }

    pub fn canonical(&self) -> String {
        self.parts.join(".")
    }

    /// Package segments used as the anchor for resolving relative imports from this file.
    pub fn package_parts(&self) -> &[String] {
        if self.is_init {
            &self.parts
        } else {
            &self.parts[..self.parts.len().saturating_sub(1)]
        }
    }
}

/// Extract top-level non-stdlib module names for import-affinity bucketing.
#[cfg(test)]
pub fn extract_affinity_imports(source: &str, file_key: &str) -> BTreeSet<String> {
    let targets = extract_import_targets(source, file_key);
    affinity_imports_from_targets(&targets)
}

/// Maximum local-module import hops to follow when propagating transitive third-party imports.
pub(crate) const MAX_TRANSITIVE_IMPORT_DEPTH: usize = 4;

/// Derive top-level non-stdlib affinity imports from already-parsed dotted import targets.
pub fn affinity_imports_from_targets(targets: &BTreeSet<String>) -> BTreeSet<String> {
    targets
        .iter()
        .filter_map(|target| target.split('.').next())
        .filter(|top| !is_stdlib(top))
        .map(String::from)
        .collect()
}

/// Expand `direct_targets` into affinity imports by propagating non-stdlib top-level imports
/// through local project modules up to [`MAX_TRANSITIVE_IMPORT_DEPTH`] hops.
///
/// `lookup_local` returns `Some(targets)` when a dotted target resolves to a local `.py` module
/// (and `None` for third-party or unresolved symbol targets). Targets are scanned in reverse
/// order so deeper resolved modules (e.g. `bizapp.excel_verifier`) shadow their bare parent
/// (`bizapp`), avoiding pulling in unrelated re-exports from package `__init__.py` files.
#[cfg(test)]
pub(crate) fn expand_affinity_imports<F>(
    direct_targets: &BTreeSet<String>,
    lookup_local: F,
) -> BTreeSet<String>
where
    F: FnMut(&str) -> Option<Arc<BTreeSet<String>>>,
{
    expand_affinity_and_gui_imports(direct_targets, lookup_local).0
}

/// Expand `direct_targets` into `(affinity_imports, gui_imports)` by propagating imports
/// through local project modules up to [`MAX_TRANSITIVE_IMPORT_DEPTH`] hops.
///
/// Unlike `affinity_imports`, `gui_imports` also records stdlib GUI modules such as
/// `tkinter` and `turtle` so live-display serialization catches them too.
pub(crate) fn expand_affinity_and_gui_imports<F>(
    direct_targets: &BTreeSet<String>,
    mut lookup_local: F,
) -> (BTreeSet<String>, BTreeSet<String>)
where
    F: FnMut(&str) -> Option<Arc<BTreeSet<String>>>,
{
    let mut affinity = affinity_imports_from_targets(direct_targets);
    let mut gui_imports = BTreeSet::new();
    for target in direct_targets {
        if let Some((gui_name, _)) = classify_gui_import_target(target) {
            gui_imports.insert(gui_name.to_string());
        }
    }
    let mut visited: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut queue: std::collections::VecDeque<(Arc<BTreeSet<String>>, usize)> =
        std::collections::VecDeque::new();

    enqueue_local_targets(
        direct_targets,
        0,
        &mut visited,
        &mut affinity,
        &mut gui_imports,
        &mut queue,
        &mut lookup_local,
    );

    while let Some((child_targets, depth)) = queue.pop_front() {
        enqueue_local_targets(
            &child_targets,
            depth,
            &mut visited,
            &mut affinity,
            &mut gui_imports,
            &mut queue,
            &mut lookup_local,
        );
    }

    (affinity, gui_imports)
}

fn enqueue_local_targets<F>(
    targets: &BTreeSet<String>,
    depth: usize,
    visited: &mut std::collections::HashSet<String>,
    affinity: &mut BTreeSet<String>,
    gui_imports: &mut BTreeSet<String>,
    queue: &mut std::collections::VecDeque<(Arc<BTreeSet<String>>, usize)>,
    lookup_local: &mut F,
) where
    F: FnMut(&str) -> Option<Arc<BTreeSet<String>>>,
{
    let mut resolved_prefixes: Vec<&str> = Vec::new();
    for target in targets.iter().rev() {
        let Some(top) = target.split('.').next() else {
            continue;
        };
        if is_stdlib(top) {
            continue;
        }
        let shadowed = resolved_prefixes.iter().any(|prefix| {
            prefix.starts_with(target.as_str())
                && prefix.as_bytes().get(target.len()) == Some(&b'.')
        });
        if shadowed {
            continue;
        }
        if visited.contains(target.as_str()) {
            resolved_prefixes.push(target.as_str());
            continue;
        }
        let Some(child_targets) = lookup_local(target) else {
            continue;
        };
        resolved_prefixes.push(target.as_str());
        visited.insert(target.clone());
        for child in child_targets.iter() {
            if let Some(child_top) = child.split('.').next() {
                if !is_stdlib(child_top) {
                    affinity.insert(child_top.to_string());
                }
            }
            if let Some((gui_name, _)) = classify_gui_import_target(child) {
                gui_imports.insert(gui_name.to_string());
            }
        }
        if depth + 1 < MAX_TRANSITIVE_IMPORT_DEPTH {
            queue.push_back((child_targets, depth + 1));
        }
    }
}

/// Compute inverse document frequency (IDF) weight for an affinity import across
/// `total_docs` distinct source files so ubiquitous local packages do not dominate
/// heavy third-party libraries during clustering and batch compatibility checks.
pub(crate) fn import_idf_weight(doc_freq: usize, total_docs: usize) -> f64 {
    if total_docs == 0 {
        return 0.0;
    }
    let df = doc_freq.min(total_docs);
    ((total_docs as f64 + 1.0) / (df as f64 + 1.0))
        .ln()
        .max(0.0)
}

/// Stateful extractor for dotted Python import targets fed one logical code line at a time.
pub(crate) struct ImportTargetExtractor {
    module_path: Option<ModulePath>,
    active_from_base: Option<String>,
    type_checking_indent: Option<usize>,
    targets: BTreeSet<String>,
}

impl ImportTargetExtractor {
    pub(crate) fn new(importer_file_key: &str) -> Self {
        Self {
            module_path: ModulePath::from_file_key(importer_file_key),
            active_from_base: None,
            type_checking_indent: None,
            targets: BTreeSet::new(),
        }
    }

    pub(crate) fn process_line(&mut self, raw_code: &str) {
        let line = raw_code.trim();
        if line.is_empty() {
            return;
        }
        let indent = leading_indent(raw_code);
        if let Some(tc_indent) = self.type_checking_indent {
            if indent > tc_indent {
                return;
            }
            self.type_checking_indent = None;
        }
        if let Some(inline_body) = strip_type_checking_if(line) {
            self.active_from_base = None;
            if inline_body.is_empty() {
                self.type_checking_indent = Some(indent);
            }
            return;
        }
        for statement in split_unquoted_semicolons(line) {
            self.process_statement(statement.trim());
        }
    }

    fn process_statement(&mut self, line: &str) {
        if line.is_empty() {
            return;
        }

        if let Some(base) = self.active_from_base.as_deref() {
            let (chunk, ended) = match line.split_once(')') {
                Some((before, _)) => (before.trim(), true),
                None => (line, false),
            };
            collect_from_imported_names(base, chunk, &mut self.targets);
            if ended {
                self.active_from_base = None;
            }
            return;
        }

        if let Some(rest) = line.strip_prefix("import ") {
            for part in rest.split(',') {
                let token = part.split_whitespace().next().unwrap_or("");
                if is_valid_dotted_ident(token) {
                    self.targets.insert(token.to_string());
                }
            }
        } else if let Some(rest) = line.strip_prefix("from ") {
            let Some((raw_mod, raw_names)) = rest.split_once(" import ") else {
                return;
            };
            let raw_mod = raw_mod.trim();
            let resolved_base = if raw_mod.starts_with('.') {
                let pkg_parts = self
                    .module_path
                    .as_ref()
                    .map(ModulePath::package_parts)
                    .unwrap_or(&[]);
                resolve_relative_module(pkg_parts, raw_mod)
            } else if is_valid_dotted_ident(raw_mod) {
                Some(raw_mod.to_string())
            } else {
                None
            };

            let Some(base) = resolved_base else {
                return;
            };

            if !base.is_empty() {
                self.targets.insert(base.clone());
            }

            let names_part = raw_names.trim();
            if let Some(after_open) = names_part.strip_prefix('(') {
                let (chunk, ended) = match after_open.split_once(')') {
                    Some((before, _)) => (before.trim(), true),
                    None => (after_open, false),
                };
                collect_from_imported_names(&base, chunk, &mut self.targets);
                if !ended {
                    self.active_from_base = Some(base);
                }
            } else {
                collect_from_imported_names(&base, names_part, &mut self.targets);
            }
        }
    }

    pub(crate) fn finish(self) -> BTreeSet<String> {
        self.targets
    }
}

/// Extract full dotted import targets from Python source text, resolving relative imports
/// against `importer_file_key` (e.g. `"rich/progress.py"` -> package `"rich"`).
pub fn extract_import_targets(source: &str, importer_file_key: &str) -> BTreeSet<String> {
    let mut extractor = ImportTargetExtractor::new(importer_file_key);
    lexer::for_each_logical_code_line(source, |raw_code| extractor.process_line(raw_code));
    extractor.finish()
}

fn collect_from_imported_names(base: &str, names_chunk: &str, targets: &mut BTreeSet<String>) {
    for part in names_chunk.split(',') {
        let token = part.split_whitespace().next().unwrap_or("");
        if token == "*" || !is_valid_ident(token) {
            continue;
        }
        if base.is_empty() {
            targets.insert(token.to_string());
        } else {
            targets.insert(format!("{base}.{token}"));
        }
    }
}

fn resolve_relative_module(pkg_parts: &[String], raw_mod: &str) -> Option<String> {
    let dots = raw_mod.bytes().take_while(|&b| b == b'.').count();
    if dots == 0 {
        return None;
    }
    let up = dots - 1;
    if up >= pkg_parts.len() {
        return None;
    }
    let mut base: Vec<&str> = pkg_parts[..pkg_parts.len() - up]
        .iter()
        .map(String::as_str)
        .collect();
    let remainder = &raw_mod[dots..];
    if !remainder.is_empty() {
        if !is_valid_dotted_ident(remainder) {
            return None;
        }
        base.extend(remainder.split('.'));
    }
    Some(base.join("."))
}

fn leading_indent(line: &str) -> usize {
    let mut width = 0usize;
    for b in line.bytes() {
        match b {
            b' ' => width += 1,
            b'\t' => width += 4,
            _ => break,
        }
    }
    width
}

/// Returns `Some(inline_body)` when `line` starts an `if TYPE_CHECKING:` (or
/// `if typing.TYPE_CHECKING:`) guard whose body never executes at runtime.
fn strip_type_checking_if(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("if ")?;
    let (cond, body) = rest.split_once(':')?;
    let cond = cond.trim();
    let is_tc = cond == "TYPE_CHECKING"
        || cond
            .strip_suffix(".TYPE_CHECKING")
            .is_some_and(is_valid_dotted_ident);
    is_tc.then_some(body.trim())
}

fn is_valid_ident(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn is_valid_dotted_ident(s: &str) -> bool {
    !s.is_empty() && s.split('.').all(is_valid_ident)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_affinity_imports_should_filter_stdlib_and_support_multiline_from() {
        let src = r#"
import os, sys as system
import fastapi.routing
from sqlalchemy.orm import (
    Session,
)
# import commented_out
"#;
        let imports = extract_affinity_imports(src, "tests/test_api.py");
        assert!(!imports.contains("os"));
        assert!(!imports.contains("sys"));
        assert!(imports.contains("fastapi"));
        assert!(imports.contains("sqlalchemy"));
        assert!(!imports.contains("commented_out"));
    }

    #[test]
    fn extract_import_targets_should_preserve_dotted_and_relative_paths() {
        let src = r#"
import rich.bar
from rich.table import Table
from rich import (
    box,
    console as rich_console,
)
from .tag import TaggedJSONSerializer
from ..utils import helper
"#;
        let targets = extract_import_targets(src, "src/flask/json/provider.py");
        assert!(targets.contains("rich.bar"));
        assert!(targets.contains("rich.table"));
        assert!(targets.contains("rich.table.Table"));
        assert!(targets.contains("rich.box"));
        assert!(targets.contains("rich.console"));
        assert!(targets.contains("flask.json.tag"));
        assert!(targets.contains("flask.json.tag.TaggedJSONSerializer"));
        assert!(targets.contains("flask.utils"));
        assert!(targets.contains("flask.utils.helper"));
        assert!(!targets.contains("rich.other"));
    }

    #[test]
    fn module_path_should_distinguish_leaf_init_and_src_modules() {
        let leaf = ModulePath::from_file_key("rich/bar.py").unwrap();
        assert_eq!(leaf.canonical(), "rich.bar");
        assert!(!leaf.is_init);
        assert_eq!(leaf.package_parts(), &["rich"]);

        let src_leaf = ModulePath::from_file_key("src/flask/json/tag.py").unwrap();
        assert_eq!(src_leaf.canonical(), "flask.json.tag");
        assert!(!src_leaf.is_init);
        assert_eq!(src_leaf.package_parts(), &["flask", "json"]);

        let src_init = ModulePath::from_file_key("src/flask/json/__init__.py").unwrap();
        assert_eq!(src_init.canonical(), "flask.json");
        assert!(src_init.is_init);
        assert_eq!(src_init.package_parts(), &["flask", "json"]);

        let top_src = ModulePath::from_file_key("src.py").unwrap();
        assert_eq!(top_src.canonical(), "src");
        assert!(top_src.package_parts().is_empty());
    }

    #[test]
    fn extract_import_targets_should_ignore_imports_in_triple_quoted_strings() {
        let src = r#"
"""
Example usage:
from fake_pkg import (
    unclosed_multiline
"""
import real_pkg
'''
from also_fake import (
    something
'''
from another_real import helper
"#;
        let targets = extract_import_targets(src, "tests/test_docstrings.py");
        assert!(targets.contains("real_pkg"));
        assert!(targets.contains("another_real"));
        assert!(targets.contains("another_real.helper"));
        assert!(!targets.contains("fake_pkg"));
        assert!(!targets.contains("also_fake"));
        assert!(!targets.contains("fake_pkg.unclosed_multiline"));
    }

    #[test]
    fn extract_import_targets_should_handle_backslash_line_continuations() {
        let src = "\
from pkg.sub import \\
    foo, bar
import alpha, \\
    beta as b
";
        let targets = extract_import_targets(src, "tests/test_cont.py");
        assert!(targets.contains("pkg.sub"));
        assert!(targets.contains("pkg.sub.foo"));
        assert!(targets.contains("pkg.sub.bar"));
        assert!(targets.contains("alpha"));
        assert!(targets.contains("beta"));
    }

    #[test]
    fn import_idf_weight_should_zero_ubiquitous_and_rank_rarer_imports_higher() {
        assert_eq!(import_idf_weight(0, 0), 0.0);
        assert_eq!(import_idf_weight(70, 70), 0.0);
        assert_eq!(import_idf_weight(75, 70), 0.0);

        let w_ubiquitous = import_idf_weight(65, 70);
        let w_common = import_idf_weight(18, 70);
        let w_rare = import_idf_weight(2, 70);
        assert!(w_ubiquitous > 0.0 && w_ubiquitous < 0.15);
        assert!(w_common > w_ubiquitous);
        assert!(w_rare > w_common);
    }

    #[test]
    fn expand_affinity_imports_should_propagate_transitively_and_shadow_parent_init() {
        let mut graph: std::collections::HashMap<&str, Arc<BTreeSet<String>>> =
            std::collections::HashMap::new();
        graph.insert(
            "bizapp",
            Arc::new(
                ["pandas".to_string(), "polars".to_string()]
                    .into_iter()
                    .collect(),
            ),
        );
        graph.insert(
            "bizapp.excel_verifier",
            Arc::new(
                ["bizapp.io_helpers".to_string(), "pathlib".to_string()]
                    .into_iter()
                    .collect(),
            ),
        );
        graph.insert(
            "bizapp.io_helpers",
            Arc::new(
                ["openpyxl".to_string(), "bizapp.excel_verifier".to_string()]
                    .into_iter()
                    .collect(),
            ),
        );
        graph.insert(
            "bizapp.rules",
            Arc::new(["math".to_string()].into_iter().collect()),
        );

        let verifier_targets: BTreeSet<String> = [
            "bizapp".to_string(),
            "bizapp.excel_verifier".to_string(),
            "bizapp.excel_verifier.diff_workbooks".to_string(),
        ]
        .into_iter()
        .collect();
        let verifier_affinity =
            expand_affinity_imports(&verifier_targets, |m| graph.get(m).map(Arc::clone));
        assert!(verifier_affinity.contains("bizapp"));
        assert!(verifier_affinity.contains("openpyxl"));
        assert!(!verifier_affinity.contains("pandas"));
        assert!(!verifier_affinity.contains("polars"));

        let rules_targets: BTreeSet<String> = ["bizapp".to_string(), "bizapp.rules".to_string()]
            .into_iter()
            .collect();
        let rules_affinity =
            expand_affinity_imports(&rules_targets, |m| graph.get(m).map(Arc::clone));
        assert!(rules_affinity.contains("bizapp"));
        assert!(!rules_affinity.contains("openpyxl"));
        assert!(!rules_affinity.contains("pandas"));
    }

    #[test]
    fn expand_affinity_imports_should_not_relookup_visited_nodes_in_diamond_graph() {
        let mut graph: std::collections::HashMap<&str, Arc<BTreeSet<String>>> =
            std::collections::HashMap::new();
        graph.insert(
            "pkg",
            Arc::new(["unwanted_parent".to_string()].into_iter().collect()),
        );
        graph.insert(
            "pkg.a",
            Arc::new(["pkg.shared".to_string()].into_iter().collect()),
        );
        graph.insert(
            "pkg.b",
            Arc::new(
                ["pkg".to_string(), "pkg.shared".to_string()]
                    .into_iter()
                    .collect(),
            ),
        );
        graph.insert(
            "pkg.shared",
            Arc::new(["polars".to_string()].into_iter().collect()),
        );

        let mut lookups: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        let direct: BTreeSet<String> = ["pkg.a".to_string(), "pkg.b".to_string()]
            .into_iter()
            .collect();
        let affinity = expand_affinity_imports(&direct, |m| {
            *lookups.entry(m.to_string()).or_default() += 1;
            graph.get(m).map(Arc::clone)
        });
        assert!(affinity.contains("polars"));
        assert!(!affinity.contains("unwanted_parent"));
        assert_eq!(lookups.get("pkg.shared").copied(), Some(1));
    }

    #[test]
    fn expand_affinity_imports_should_respect_max_depth() {
        let mut graph: std::collections::HashMap<&str, Arc<BTreeSet<String>>> =
            std::collections::HashMap::new();
        graph.insert("m0", Arc::new(["m1".to_string()].into_iter().collect()));
        graph.insert("m1", Arc::new(["m2".to_string()].into_iter().collect()));
        graph.insert("m2", Arc::new(["m3".to_string()].into_iter().collect()));
        graph.insert("m3", Arc::new(["m4".to_string()].into_iter().collect()));
        graph.insert(
            "m4",
            Arc::new(["too_deep".to_string()].into_iter().collect()),
        );

        let direct: BTreeSet<String> = ["m0".to_string()].into_iter().collect();
        let affinity = expand_affinity_imports(&direct, |m| graph.get(m).map(Arc::clone));
        assert!(affinity.contains("m4"));
        assert!(!affinity.contains("too_deep"));
    }

    #[test]
    fn resolve_relative_module_should_reject_imports_beyond_top_level_package() {
        let pkg = vec!["pkg".to_string(), "sub".to_string()];
        assert!(resolve_relative_module(&pkg, "..").is_some());
        assert!(resolve_relative_module(&pkg, ".").is_some());
        assert!(resolve_relative_module(&pkg, "...").is_none());
        assert!(resolve_relative_module(&pkg, "...x").is_none());
        assert!(resolve_relative_module(&[], ".").is_none());

        let src = "from ... import z\nfrom . import x\n";
        let targets = extract_import_targets(src, "pkg/sub/mod.py");
        assert!(!targets.contains("z"));
        assert!(targets.contains("pkg.sub"));
        assert!(targets.contains("pkg.sub.x"));

        let top_level = extract_import_targets("from . import x\n", "mod.py");
        assert!(!top_level.contains("x"));
    }

    #[test]
    fn extract_import_targets_should_parse_semicolon_separated_imports() {
        let src =
            "import sys; import pandas\nfrom pkg import a; import b\nfrom pkg2 import c; d = 1\n";
        let targets = extract_import_targets(src, "tests/test_semi.py");
        assert!(targets.contains("sys"));
        assert!(targets.contains("pandas"));
        assert!(targets.contains("pkg"));
        assert!(targets.contains("pkg.a"));
        assert!(targets.contains("b"));
        assert!(targets.contains("pkg2.c"));
        assert!(!targets.contains("d"));
    }

    #[test]
    fn extract_import_targets_should_skip_type_checking_blocks() {
        let src = r#"
from typing import TYPE_CHECKING
import real_top

if TYPE_CHECKING:
    import _typeshed
    from fake_stub import (
        Foo,
        Bar,
    )
    if True:
        import nested_fake
else:
    import runtime_fallback

if typing.TYPE_CHECKING: import inline_fake
import after_tc
"#;
        let targets = extract_import_targets(src, "tests/test_tc.py");
        assert!(targets.contains("real_top"));
        assert!(targets.contains("runtime_fallback"));
        assert!(targets.contains("after_tc"));
        assert!(!targets.contains("_typeshed"));
        assert!(!targets.contains("fake_stub"));
        assert!(!targets.contains("nested_fake"));
        assert!(!targets.contains("inline_fake"));
    }

    #[test]
    fn expand_affinity_and_gui_imports_should_detect_direct_stdlib_and_transitive_gui() {
        let mut graph: std::collections::HashMap<&str, Arc<BTreeSet<String>>> =
            std::collections::HashMap::new();
        graph.insert(
            "myapp.ui",
            Arc::new(
                ["PySide6.QtWidgets".to_string(), "tkinter".to_string()]
                    .into_iter()
                    .collect(),
            ),
        );

        let direct_tk: BTreeSet<String> = ["tkinter.ttk".to_string()].into_iter().collect();
        let (aff_tk, gui_tk) =
            expand_affinity_and_gui_imports(&direct_tk, |m| graph.get(m).map(Arc::clone));
        assert!(aff_tk.is_empty());
        assert!(gui_tk.contains("tkinter"));

        let direct_trans: BTreeSet<String> = ["myapp.ui".to_string()].into_iter().collect();
        let (aff_trans, gui_trans) =
            expand_affinity_and_gui_imports(&direct_trans, |m| graph.get(m).map(Arc::clone));
        assert!(aff_trans.contains("PySide6"));
        assert!(!aff_trans.contains("tkinter"));
        assert!(gui_trans.contains("PySide6"));
        assert!(gui_trans.contains("tkinter"));
    }
}
