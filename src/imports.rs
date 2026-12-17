use std::collections::BTreeSet;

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
    "cProfile",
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
    STDLIB_MODULES.contains(&module)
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
pub fn extract_affinity_imports(source: &str, file_key: &str) -> BTreeSet<String> {
    extract_import_targets(source, file_key)
        .into_iter()
        .filter_map(|target| target.split('.').next().map(String::from))
        .filter(|top| !is_stdlib(top))
        .collect()
}

/// Extract full dotted import targets from Python source text, resolving relative imports
/// against `importer_file_key` (e.g. `"rich/progress.py"` -> package `"rich"`).
pub fn extract_import_targets(source: &str, importer_file_key: &str) -> BTreeSet<String> {
    let mut targets = BTreeSet::new();
    let module_path = ModulePath::from_file_key(importer_file_key);
    let pkg_parts = module_path
        .as_ref()
        .map(ModulePath::package_parts)
        .unwrap_or(&[]);
    let mut active_from_base: Option<String> = None;

    for raw_line in source.lines() {
        let before_comment = raw_line.split('#').next().unwrap_or("").trim();
        if before_comment.is_empty() {
            continue;
        }

        if let Some(base) = active_from_base.as_deref() {
            let ended = before_comment.contains(')');
            let chunk = before_comment.trim_end_matches(')').trim();
            collect_from_imported_names(base, chunk, &mut targets);
            if ended {
                active_from_base = None;
            }
            continue;
        }

        if let Some(rest) = before_comment.strip_prefix("import ") {
            for part in rest.split(',') {
                let token = part.split_whitespace().next().unwrap_or("");
                if is_valid_dotted_ident(token) {
                    targets.insert(token.to_string());
                }
            }
        } else if let Some(rest) = before_comment.strip_prefix("from ") {
            let Some((raw_mod, raw_names)) = rest.split_once(" import ") else {
                continue;
            };
            let raw_mod = raw_mod.trim();
            let resolved_base = if raw_mod.starts_with('.') {
                resolve_relative_module(pkg_parts, raw_mod)
            } else if is_valid_dotted_ident(raw_mod) {
                Some(raw_mod.to_string())
            } else {
                None
            };

            let Some(base) = resolved_base else {
                continue;
            };

            if !base.is_empty() {
                targets.insert(base.clone());
            }

            let names_part = raw_names.trim();
            if let Some(after_open) = names_part.strip_prefix('(') {
                let ended = after_open.contains(')');
                let chunk = after_open.split(')').next().unwrap_or("").trim();
                collect_from_imported_names(&base, chunk, &mut targets);
                if !ended {
                    active_from_base = Some(base);
                }
            } else {
                collect_from_imported_names(&base, names_part, &mut targets);
            }
        }
    }

    targets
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
    if up > pkg_parts.len() {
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
}
