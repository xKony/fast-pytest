//! Filesystem path normalization, root containment, walking, target resolution, and globbing.

use std::borrow::Cow;
use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::pytest_config::PytestConfig;

/// Normalize a relative path to forward slashes so cache keys are cross-platform.
pub fn normalize_rel_path(path: &Path) -> String {
    let mut parts = Vec::new();
    for comp in path.components() {
        match comp {
            Component::Normal(os) => parts.push(os.to_string_lossy().into_owned()),
            Component::ParentDir => {
                parts.pop();
            }
            Component::CurDir | Component::RootDir | Component::Prefix(_) => {}
        }
    }
    parts.join("/")
}

/// Read a Python source file as text, falling back to lossy UTF-8 decoding so files
/// with legacy encodings (e.g. latin-1) or non-UTF-8 fixture bytes do not fail discovery.
pub fn read_python_source(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    Ok(match String::from_utf8(bytes) {
        Ok(s) => s,
        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
    })
}

/// Match a pytest `fnmatch_ex`-style pattern against a file name and root-relative
/// `/`-separated path. Patterns without separators match the basename; patterns with
/// separators match the full path (relative to root or under any directory).
pub(crate) fn path_matches_pattern(pattern: &str, name: &str, rel_key: &str) -> bool {
    if pattern.contains(['/', '\\']) {
        let normalized = pattern.replace('\\', "/");
        if wildcard_match(&normalized, rel_key) {
            return true;
        }
        let prefixed = format!("*/{normalized}");
        wildcard_match(&prefixed, rel_key)
    } else {
        wildcard_match(pattern, name)
    }
}

/// Returns true if a test filename/path matches any configured `python_files` pattern.
pub(crate) fn matches_python_files(patterns: &[String], name: &str, rel_key: &str) -> bool {
    patterns
        .iter()
        .any(|pattern| path_matches_pattern(pattern, name, rel_key))
}

fn is_virtualenv_dir(dir: &Path) -> bool {
    dir.join("pyvenv.cfg").is_file() || dir.join("conda-meta").join("history").is_file()
}

/// Decide whether pytest would skip a directory during collection.
pub(super) fn should_skip_dir(
    root: &Path,
    dir: &Path,
    name: &str,
    norecursedirs: &[String],
) -> bool {
    if name == "__pycache__" {
        return true;
    }
    if is_virtualenv_dir(dir) {
        return true;
    }
    let rel = relative_to_root(root, dir).unwrap_or(Cow::Borrowed(dir));
    let rel_key = normalize_rel_path(&rel);
    norecursedirs
        .iter()
        .any(|pattern| path_matches_pattern(pattern, name, &rel_key))
}

/// Returns true if `dir` (or any directory between `root` and `dir`, inclusive) would be
/// pruned by `norecursedirs` when walking from `root`.
pub(crate) fn dir_is_pruned_from_root(root: &Path, dir: &Path, norecursedirs: &[String]) -> bool {
    let Some(rel) = relative_to_root(root, dir) else {
        return false;
    };
    let mut current = root.to_path_buf();
    for component in rel.components() {
        current.push(component.as_os_str());
        let Some(name) = current.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if should_skip_dir(root, &current, name, norecursedirs) {
            return true;
        }
    }
    false
}

/// Recursively walk `dir`, invoking `on_file` for each file entry while skipping
/// pytest's `norecursedirs` and virtualenv roots, and never following directory symlinks.
pub fn walk_files(
    root: &Path,
    dir: &Path,
    norecursedirs: &[String],
    on_file: &mut impl FnMut(&Path, &str),
) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;

    for entry in entries {
        let entry = entry.map_err(|e| format!("failed to read dir entry: {e}"))?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|e| format!("failed to read file type for {}: {e}", path.display()))?;
        let file_name = entry.file_name();
        let name = file_name.to_string_lossy();

        if file_type.is_dir() {
            if should_skip_dir(root, &path, &name, norecursedirs) {
                continue;
            }
            walk_files(root, &path, norecursedirs, on_file)?;
        } else if file_type.is_file() || (file_type.is_symlink() && path.is_file()) {
            on_file(&path, &name);
        }
    }

    Ok(())
}

/// Resolve the directories/files to walk based on explicit `search_paths` or
/// `pytest_cfg.testpaths`, preserving any pytest `::node` suffix attached to an
/// explicit positional file target.
pub fn resolve_walk_targets(
    root: &Path,
    search_paths: &[PathBuf],
    pytest_cfg: &PytestConfig,
) -> Result<Vec<(PathBuf, Option<String>)>, String> {
    if search_paths.is_empty() {
        let configured: Vec<(PathBuf, Option<String>)> = pytest_cfg
            .testpaths
            .iter()
            .map(|p| root.join(p))
            .filter(|p| p.exists())
            .map(|p| (p, None))
            .collect();
        if configured.is_empty() {
            Ok(vec![(root.to_path_buf(), None)])
        } else {
            Ok(configured)
        }
    } else {
        let mut explicit = Vec::with_capacity(search_paths.len());
        for p in search_paths {
            let raw = p.to_string_lossy();
            let (path_part, node_suffix) = split_node_id_target(&raw);
            let path = Path::new(path_part);
            let full = if path.is_absolute() {
                path.to_path_buf()
            } else {
                root.join(path)
            };
            if !full.exists() {
                return Err(format!("search path does not exist: {}", p.display()));
            }
            if !path_is_within_root(root, &full) {
                return Err(format!("search path is outside --root: {}", p.display()));
            }
            let full = rebase_path_under_root(root, &full);
            explicit.push((full, node_suffix.map(str::to_string)));
        }
        Ok(explicit)
    }
}

fn lexical_path_is_within_root(root: &Path, full: &Path) -> bool {
    let Ok(rel) = full.strip_prefix(root) else {
        return false;
    };
    let mut depth = 0i32;
    for component in rel.components() {
        match component {
            Component::Normal(_) => depth += 1,
            Component::ParentDir => {
                depth -= 1;
                if depth < 0 {
                    return false;
                }
            }
            Component::CurDir | Component::RootDir | Component::Prefix(_) => {}
        }
    }
    true
}

/// True when `full` is `root` or lies beneath it. Existing paths are compared after
/// canonicalization so symlink aliases (e.g. macOS `/var` vs `/private/var`) match; when
/// either path cannot be canonicalized, fall back to a lexical comparison.
pub(super) fn path_is_within_root(root: &Path, full: &Path) -> bool {
    if let (Ok(canon_root), Ok(canon_full)) = (fs::canonicalize(root), fs::canonicalize(full)) {
        return lexical_path_is_within_root(&canon_root, &canon_full);
    }
    lexical_path_is_within_root(root, full)
}

/// Compute `path` relative to `root`, resolving symlink/canonicalization differences
/// (such as macOS `/var` vs `/private/var`) when lexical stripping fails.
pub(crate) fn relative_to_root<'a>(root: &Path, path: &'a Path) -> Option<Cow<'a, Path>> {
    if let Ok(rel) = path.strip_prefix(root) {
        return Some(Cow::Borrowed(rel));
    }
    let canon_root = fs::canonicalize(root).ok()?;
    let canon_path = fs::canonicalize(path).ok()?;
    canon_path
        .strip_prefix(&canon_root)
        .ok()
        .map(|rel| Cow::Owned(rel.to_path_buf()))
}

/// Re-express `full` under `root`'s spelling after validation so downstream
/// `strip_prefix(root)` and `root.join(...)` stay consistent across symlink aliases.
fn rebase_path_under_root(root: &Path, full: &Path) -> PathBuf {
    match relative_to_root(root, full) {
        Some(rel) => root.join(rel.as_ref()),
        None => full.to_path_buf(),
    }
}

/// Split a positional pytest target into `(filesystem_part, node_suffix)` when it is a
/// node ID such as `tests/test_a.py::test_ok` or `tests/test_a.py::TestX::test_y`.
pub(crate) fn split_node_id_target(raw: &str) -> (&str, Option<&str>) {
    match raw.split_once("::") {
        Some((path_part, node_part)) if !path_part.is_empty() && !node_part.is_empty() => {
            (path_part, Some(&raw[path_part.len()..]))
        }
        _ => (raw, None),
    }
}

/// Glob matcher matching Python `fnmatch` semantics: `*`, `?`, and `[...]` character
/// classes (including ranges and `!` negation). Matching is case-insensitive on Windows
/// to mirror `os.path.normcase`.
pub fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    wildcard_match_chars(&p, &t)
}

fn char_eq(pattern: char, text: char) -> bool {
    if cfg!(windows) {
        pattern.eq_ignore_ascii_case(&text)
    } else {
        pattern == text
    }
}

fn char_in_range(text: char, start: char, end: char) -> bool {
    if cfg!(windows) {
        let text = text.to_ascii_lowercase();
        start.to_ascii_lowercase() <= text && text <= end.to_ascii_lowercase()
    } else {
        start <= text && text <= end
    }
}

/// Returns `Some(next_pattern_index)` if `pattern[start..]` starts with a valid
/// `[...]` class that matches `text`, else `None`.
fn match_char_class(pattern: &[char], start: usize, text: char) -> Option<usize> {
    if pattern.get(start) != Some(&'[') {
        return None;
    }
    let mut j = start + 1;
    let mut negated = false;
    if pattern.get(j) == Some(&'!') {
        negated = true;
        j += 1;
    }
    if pattern.get(j) == Some(&']') {
        j += 1;
    }
    while j < pattern.len() && pattern[j] != ']' {
        j += 1;
    }
    if j >= pattern.len() {
        return None;
    }
    let content = &pattern[start + 1 + usize::from(negated)..j];
    let mut matched = false;
    let mut i = 0;
    while i < content.len() {
        if i + 2 < content.len() && content[i + 1] == '-' {
            if char_in_range(text, content[i], content[i + 2]) {
                matched = true;
                break;
            }
            i += 3;
        } else {
            if char_eq(content[i], text) {
                matched = true;
                break;
            }
            i += 1;
        }
    }
    if matched != negated {
        Some(j + 1)
    } else {
        None
    }
}

fn wildcard_match_chars(pattern: &[char], text: &[char]) -> bool {
    if pattern.is_empty() {
        return text.is_empty();
    }
    match pattern[0] {
        '*' => {
            let mut rest = &pattern[1..];
            while rest.first() == Some(&'*') {
                rest = &rest[1..];
            }
            if rest.is_empty() {
                return true;
            }
            (0..=text.len()).any(|skip| wildcard_match_chars(rest, &text[skip..]))
        }
        '?' => !text.is_empty() && wildcard_match_chars(&pattern[1..], &text[1..]),
        '[' => {
            if let Some(next) = text
                .first()
                .and_then(|&tc| match_char_class(pattern, 0, tc))
            {
                wildcard_match_chars(&pattern[next..], &text[1..])
            } else {
                !text.is_empty()
                    && pattern[0] == text[0]
                    && wildcard_match_chars(&pattern[1..], &text[1..])
            }
        }
        pc => {
            !text.is_empty()
                && char_eq(pc, text[0])
                && wildcard_match_chars(&pattern[1..], &text[1..])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wildcard_match_should_match_glob_patterns() {
        assert!(wildcard_match(
            "*excel*",
            "tests/reports/test_excel_export.py"
        ));
        assert!(wildcard_match(
            "tests/db/*.py",
            "tests/db/test_migrations.py"
        ));
        assert!(!wildcard_match("tests/db/*.py", "tests/unit/test_math.py"));
    }

    #[test]
    fn wildcard_match_should_support_fnmatch_character_classes_and_path_patterns() {
        assert!(wildcard_match("env[12]", "env1"));
        assert!(wildcard_match("env[12]", "env2"));
        assert!(!wildcard_match("env[12]", "env3"));
        assert!(!wildcard_match("[!a]bc", "d/bc"));
        assert!(wildcard_match("[!a]bc", "dbc"));
        assert!(wildcard_match("[a-c]x", "bx"));
        assert!(wildcard_match("[]a]", "]"));
        assert!(wildcard_match("[", "["));

        assert!(path_matches_pattern("tests/skip", "skip", "tests/skip"));
        assert!(!path_matches_pattern(
            "tests/skip",
            "test_a.py",
            "tests/test_a.py"
        ));
        assert!(path_matches_pattern("*/skip", "skip", "tests/skip"));
        assert!(path_matches_pattern("env[12]", "env1", "pkg/env1"));
        assert!(!path_matches_pattern("env[12]", "env3", "pkg/env3"));
        assert!(path_matches_pattern(
            "tests/skip",
            "skip",
            "other/tests/skip"
        ));
    }
}
