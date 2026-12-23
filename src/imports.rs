use std::collections::BTreeSet;
use std::sync::Arc;

use crate::gui::classify_gui_module;

/// Python standard library modules excluded from third-party import affinity signatures.
const STDLIB_MODULES: &[&str] = &[
    "__future__",
    "abc",
    "argparse",
    "array",
    "ast",
    "asyncio",
    "atexit",
    "base64",
    "bdb",
    "binascii",
    "bisect",
    "builtins",
    "bz2",
    "cProfile",
    "calendar",
    "cmath",
    "cmd",
    "code",
    "codecs",
    "codeop",
    "collections",
    "colorsys",
    "compileall",
    "concurrent",
    "configparser",
    "contextlib",
    "contextvars",
    "copy",
    "copyreg",
    "csv",
    "ctypes",
    "curses",
    "dataclasses",
    "datetime",
    "dbm",
    "decimal",
    "difflib",
    "dis",
    "doctest",
    "email",
    "encodings",
    "enum",
    "errno",
    "faulthandler",
    "fcntl",
    "filecmp",
    "fileinput",
    "fnmatch",
    "fractions",
    "ftplib",
    "functools",
    "gc",
    "getopt",
    "getpass",
    "gettext",
    "glob",
    "graphlib",
    "grp",
    "gzip",
    "hashlib",
    "heapq",
    "hmac",
    "html",
    "http",
    "imaplib",
    "importlib",
    "inspect",
    "io",
    "ipaddress",
    "itertools",
    "json",
    "keyword",
    "linecache",
    "locale",
    "logging",
    "lzma",
    "mailbox",
    "marshal",
    "math",
    "mimetypes",
    "mmap",
    "modulefinder",
    "msvcrt",
    "multiprocessing",
    "netrc",
    "numbers",
    "operator",
    "optparse",
    "os",
    "pathlib",
    "pdb",
    "pickle",
    "pickletools",
    "pkgutil",
    "platform",
    "plistlib",
    "poplib",
    "posix",
    "posixpath",
    "pprint",
    "profile",
    "pstats",
    "pty",
    "pwd",
    "py_compile",
    "pyclbr",
    "pydoc",
    "pytest",
    "queue",
    "quopri",
    "random",
    "re",
    "readline",
    "reprlib",
    "resource",
    "rlcompleter",
    "runpy",
    "sched",
    "secrets",
    "select",
    "selectors",
    "shelve",
    "shlex",
    "shutil",
    "signal",
    "site",
    "smtplib",
    "socket",
    "socketserver",
    "sqlite3",
    "ssl",
    "stat",
    "statistics",
    "string",
    "stringprep",
    "struct",
    "subprocess",
    "symtable",
    "sys",
    "sysconfig",
    "syslog",
    "tabnanny",
    "tarfile",
    "tempfile",
    "termios",
    "textwrap",
    "threading",
    "time",
    "timeit",
    "tkinter",
    "token",
    "tokenize",
    "tomllib",
    "trace",
    "traceback",
    "tracemalloc",
    "tty",
    "turtle",
    "types",
    "typing",
    "unicodedata",
    "unittest",
    "urllib",
    "uuid",
    "venv",
    "warnings",
    "wave",
    "weakref",
    "webbrowser",
    "winreg",
    "winsound",
    "wsgiref",
    "xml",
    "xmlrpc",
    "zipapp",
    "zipfile",
    "zipimport",
    "zlib",
    "zoneinfo",
];

pub fn is_stdlib(module: &str) -> bool {
    STDLIB_MODULES.binary_search(&module).is_ok()
}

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
        if let Some(top) = target.split('.').next() {
            if classify_gui_module(top).is_some() {
                gui_imports.insert(top.to_string());
            }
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
                if classify_gui_module(child_top).is_some() {
                    gui_imports.insert(child_top.to_string());
                }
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

/// Iterate over logical Python code lines with comments, string literals, and
/// triple-quoted strings stripped, joining trailing `\` line continuations.
///
/// Fast-paths lines without `#`, `"`, `'`, or active triple-quoted/continuation state
/// to avoid copying into a scratch buffer.
pub(crate) fn for_each_logical_code_line(source: &str, on_line: impl FnMut(&str)) {
    for_each_logical_code_line_with_all_strings(source, on_line, |_, _| {}, |_, _| {});
}

/// Iterate over logical Python code lines while also notifying `on_string(code_before, content)`
/// for each closed single-line string literal outside comments and triple-quoted strings.
///
/// `code_before` contains the stripped code preceding the string literal on the current line
/// (or the accumulated continuation prefix when the literal opens right after a `\` break).
#[cfg(test)]
pub(crate) fn for_each_logical_code_line_with_strings(
    source: &str,
    on_line: impl FnMut(&str),
    on_string: impl FnMut(&str, &str),
) {
    for_each_logical_code_line_with_all_strings(source, on_line, on_string, |_, _| {});
}

/// Like [`for_each_logical_code_line_with_strings`], but also invokes `on_triple(code_before,
/// content)` for closed triple-quoted string literals. `code_before` is the code preceding the
/// opening triple quote on the line where the literal opened.
pub(crate) fn for_each_logical_code_line_with_all_strings(
    source: &str,
    mut on_line: impl FnMut(&str),
    mut on_string: impl FnMut(&str, &str),
    mut on_triple: impl FnMut(&str, &str),
) {
    let mut in_triple: Option<u8> = None;
    let mut continued = String::new();
    let mut code_chunk = String::new();
    let mut triple_content = String::new();
    let mut triple_code_before = String::new();

    for raw_line in source.lines() {
        let bytes = raw_line.as_bytes();
        if in_triple.is_none() && !bytes.iter().any(|&b| matches!(b, b'#' | b'"' | b'\'')) {
            let trimmed_end = raw_line.trim_end_matches([' ', '\t', '\r']);
            if let Some(without_bs) = trimmed_end.strip_suffix('\\') {
                continued.push_str(without_bs);
                continued.push(' ');
                continue;
            }
            if !continued.is_empty() {
                continued.push_str(raw_line);
                on_line(&continued);
                continued.clear();
            } else {
                on_line(raw_line);
            }
            continue;
        }

        code_chunk.clear();
        let len = bytes.len();
        let mut i = 0;
        let mut seg_start = 0;
        let mut hit_comment = false;

        while i < len {
            if let Some(q) = in_triple {
                if bytes[i] == b'\\' {
                    let end = (i + 2).min(len);
                    triple_content.push_str(&raw_line[i..end]);
                    i = end;
                    continue;
                }
                if i + 2 < len && bytes[i] == q && bytes[i + 1] == q && bytes[i + 2] == q {
                    in_triple = None;
                    on_triple(&triple_code_before, &triple_content);
                    triple_content.clear();
                    triple_code_before.clear();
                    i += 3;
                    seg_start = i;
                    continue;
                }
                let ch = raw_line[i..].chars().next().unwrap_or(' ');
                triple_content.push(ch);
                i += ch.len_utf8();
                continue;
            }

            match bytes[i] {
                b'#' => {
                    code_chunk.push_str(&raw_line[seg_start..i]);
                    seg_start = len;
                    hit_comment = true;
                    break;
                }
                b'"' | b'\'' => {
                    let q = bytes[i];
                    code_chunk.push_str(&raw_line[seg_start..i]);
                    if i + 2 < len && bytes[i + 1] == q && bytes[i + 2] == q {
                        in_triple = Some(q);
                        triple_code_before =
                            if !continued.is_empty() && code_chunk.trim().is_empty() {
                                continued.clone()
                            } else {
                                code_chunk.clone()
                            };
                        triple_content.clear();
                        i += 3;
                        seg_start = len;
                    } else {
                        // Skip single-line string literal contents while exposing them to `on_string`.
                        let content_start = i + 1;
                        let mut content_end = None;
                        i = content_start;
                        while i < len {
                            if bytes[i] == b'\\' {
                                i = (i + 2).min(len);
                                continue;
                            }
                            if bytes[i] == q {
                                content_end = Some(i);
                                i += 1;
                                break;
                            }
                            i += 1;
                        }
                        if let Some(end) = content_end {
                            let code_before =
                                if !continued.is_empty() && code_chunk.trim().is_empty() {
                                    continued.as_str()
                                } else {
                                    code_chunk.as_str()
                                };
                            on_string(code_before, &raw_line[content_start..end]);
                        }
                        code_chunk.push(' ');
                        seg_start = i;
                    }
                }
                _ => {
                    i += 1;
                }
            }
        }

        if in_triple.is_none() && seg_start < len {
            code_chunk.push_str(&raw_line[seg_start..]);
        }

        let trimmed_end = code_chunk.trim_end_matches([' ', '\t', '\r']);
        if in_triple.is_none() && !hit_comment && trimmed_end.ends_with('\\') {
            let without_bs = &trimmed_end[..trimmed_end.len() - 1];
            continued.push_str(without_bs);
            continued.push(' ');
            continue;
        }

        if !continued.is_empty() {
            continued.push_str(&code_chunk);
            on_line(&continued);
            continued.clear();
        } else {
            on_line(&code_chunk);
        }
    }

    if !continued.is_empty() {
        on_line(&continued);
    }
}

/// Stateful extractor for dotted Python import targets fed one logical code line at a time.
pub(crate) struct ImportTargetExtractor {
    module_path: Option<ModulePath>,
    active_from_base: Option<String>,
    targets: BTreeSet<String>,
}

impl ImportTargetExtractor {
    pub(crate) fn new(importer_file_key: &str) -> Self {
        Self {
            module_path: ModulePath::from_file_key(importer_file_key),
            active_from_base: None,
            targets: BTreeSet::new(),
        }
    }

    pub(crate) fn process_line(&mut self, raw_code: &str) {
        let line = raw_code.trim();
        if line.is_empty() {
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
    for_each_logical_code_line(source, |raw_code| extractor.process_line(raw_code));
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

fn split_unquoted_semicolons(line: &str) -> Vec<&str> {
    let bytes = line.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0;
    let mut i = 0;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        if let Some(q) = quote {
            if bytes[i] == b'\\' {
                i = (i + 2).min(bytes.len());
                continue;
            }
            if bytes[i] == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        match bytes[i] {
            b'\'' | b'"' => {
                quote = Some(bytes[i]);
                i += 1;
            }
            b';' => {
                parts.push(&line[start..i]);
                start = i + 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    parts.push(&line[start..]);
    parts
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
    fn stdlib_modules_should_be_strictly_sorted_in_ascii_order() {
        for pair in STDLIB_MODULES.windows(2) {
            assert!(
                pair[0] < pair[1],
                "STDLIB_MODULES out of ASCII order: {:?} >= {:?}",
                pair[0],
                pair[1]
            );
        }
        assert!(is_stdlib("cProfile"));
        assert!(is_stdlib("__future__"));
        assert!(is_stdlib("zoneinfo"));
        assert!(!is_stdlib("numpy"));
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
    fn for_each_logical_code_line_with_strings_should_handle_fast_path_and_continuations() {
        let src = "\
import alpha
x = 'hello' # comment
y = \"\"\"
multi
\"\"\"
@pytest.fixture(scope = \\
    \"module\")
def f(): pass
";
        let mut lines = Vec::new();
        let mut strings = Vec::new();
        for_each_logical_code_line_with_strings(
            src,
            |line| lines.push(line.to_string()),
            |before, content| strings.push((before.trim().to_string(), content.to_string())),
        );
        assert!(lines.contains(&"import alpha".to_string()));
        assert!(lines.contains(&"def f(): pass".to_string()));
        assert_eq!(
            strings,
            vec![
                ("x =".to_string(), "hello".to_string()),
                ("@pytest.fixture(scope =".to_string(), "module".to_string()),
            ]
        );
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
