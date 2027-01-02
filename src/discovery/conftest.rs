//! `conftest.py` metadata extraction, ancestor lookups, and `collect_ignore` rule evaluation.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use super::analysis::{has_conftest_split_blocking_scope, source_uses_pytest_qt_fixture};
use super::collect_ignore::parse_conftest_collect_ignores;
use super::paths::{normalize_rel_path, wildcard_match};
use crate::gui::classify_gui_import_target;
use crate::imports::extract_import_targets;

/// Statically extracted metadata from a `conftest.py` file.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct ConftestMetadata {
    pub(crate) blocks_splitting: bool,
    pub(crate) collect_ignore: Vec<String>,
    pub(crate) collect_ignore_glob: Vec<String>,
    pub(crate) gui_imports: BTreeSet<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ConftestIgnoreRule {
    /// Conftest directory relative to root (`""` for root).
    conftest_dir: String,
    /// Normalized root-relative path or glob.
    pattern: String,
}

/// Normalized `collect_ignore` and `collect_ignore_glob` rules collected from `conftest.py` files.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct ConftestIgnoreRules {
    paths: Vec<ConftestIgnoreRule>,
    globs: Vec<ConftestIgnoreRule>,
}

impl ConftestIgnoreRules {
    pub(crate) fn push(
        &mut self,
        conftest_dir: &str,
        collect_ignore: &[String],
        collect_ignore_glob: &[String],
    ) {
        for raw in collect_ignore {
            let norm = normalize_conftest_entry(conftest_dir, raw);
            if !norm.is_empty() {
                self.paths.push(ConftestIgnoreRule {
                    conftest_dir: conftest_dir.to_string(),
                    pattern: norm,
                });
            }
        }
        for raw in collect_ignore_glob {
            let norm = normalize_conftest_entry(conftest_dir, raw);
            if !norm.is_empty() {
                self.globs.push(ConftestIgnoreRule {
                    conftest_dir: conftest_dir.to_string(),
                    pattern: norm,
                });
            }
        }
    }

    #[cfg(test)]
    fn is_ignored(&self, file_key: &str) -> bool {
        self.is_ignored_with_bypass(file_key, &BTreeSet::new())
    }

    /// Like [`Self::is_ignored`], but directory-pattern rules that would prune an explicitly
    /// targeted initial directory are bypassed for files under that directory, matching
    /// pytest's `Session.isinitpath` handling.
    pub(crate) fn is_ignored_with_bypass(
        &self,
        file_key: &str,
        initial_dirs: &BTreeSet<String>,
    ) -> bool {
        if self.paths.is_empty() && self.globs.is_empty() {
            return false;
        }
        let bypassed = |dir: &str| {
            initial_dirs
                .iter()
                .any(|initial| path_is_within(initial, dir) && path_is_within(file_key, initial))
        };
        // `initial_dirs` contains root-relative slash-separated keys of explicitly passed dirs.
        for rule in &self.paths {
            if !path_is_within(file_key, &rule.conftest_dir) {
                continue;
            }
            if file_key == rule.pattern {
                return true;
            }
            if file_key
                .strip_prefix(rule.pattern.as_str())
                .is_some_and(|rest| rest.starts_with('/'))
                && !bypassed(&rule.pattern)
            {
                return true;
            }
        }
        for rule in &self.globs {
            if !path_is_within(file_key, &rule.conftest_dir) {
                continue;
            }
            if wildcard_match(&rule.pattern, file_key) {
                return true;
            }
            let mut cursor = file_key;
            while let Some(slash) = cursor.rfind('/') {
                let dir = &cursor[..slash];
                if wildcard_match(&rule.pattern, dir) && !bypassed(dir) {
                    return true;
                }
                cursor = dir;
            }
        }
        false
    }
}

/// True when `key` is `dir` itself or a descendant path of `dir` (`""` = repository root).
fn path_is_within(key: &str, dir: &str) -> bool {
    if dir.is_empty() {
        return true;
    }
    key == dir
        || key
            .strip_prefix(dir)
            .is_some_and(|rest| rest.starts_with('/'))
}

fn normalize_conftest_entry(conftest_dir: &str, entry: &str) -> String {
    let trimmed = entry.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let normalized_entry = trimmed.replace('\\', "/");
    let joined = if conftest_dir.is_empty() {
        PathBuf::from(normalized_entry)
    } else {
        Path::new(conftest_dir).join(normalized_entry)
    };
    normalize_rel_path(&joined)
}

/// Extract split-blocking fixture scope, top-level literal `collect_ignore` /
/// `collect_ignore_glob` entries, direct GUI imports (including `pytest-qt` fixtures),
/// and raw import targets (for transitive local-module GUI expansion) from a `conftest.py`.
pub(crate) fn analyze_conftest_with_imports(
    source: &str,
    conftest_key: &str,
) -> (ConftestMetadata, BTreeSet<String>) {
    let (collect_ignore, collect_ignore_glob) = parse_conftest_collect_ignores(source);
    let import_targets = extract_import_targets(source, conftest_key);
    let mut gui_imports: BTreeSet<String> = import_targets
        .iter()
        .filter_map(|target| classify_gui_import_target(target).map(|(name, _)| name.to_string()))
        .collect();
    if source_uses_pytest_qt_fixture(source) {
        gui_imports.insert("pytestqt".to_string());
    }
    let meta = ConftestMetadata {
        blocks_splitting: has_conftest_split_blocking_scope(source),
        collect_ignore,
        collect_ignore_glob,
        gui_imports,
    };
    (meta, import_targets)
}

/// Extract static metadata from a `conftest.py` source file (used when import targets
/// were already extracted separately).
pub(crate) fn analyze_conftest(source: &str, conftest_key: &str) -> ConftestMetadata {
    analyze_conftest_with_imports(source, conftest_key).0
}

pub(crate) fn find_nearest_conftest(key: &str, conftest_dirs: &BTreeSet<String>) -> String {
    let mut cursor = key;
    while let Some(slash) = cursor.rfind('/') {
        let dir = &cursor[..slash];
        if conftest_dirs.contains(dir) {
            return dir.to_string();
        }
        cursor = dir;
    }
    String::new()
}

pub(crate) fn has_ancestor_in(key: &str, dirs: &BTreeSet<String>) -> bool {
    if dirs.is_empty() {
        return false;
    }
    let mut cursor = key;
    while let Some(slash) = cursor.rfind('/') {
        let dir = &cursor[..slash];
        if dirs.contains(dir) {
            return true;
        }
        cursor = dir;
    }
    dirs.contains("")
}

pub(super) fn add_ancestor_conftest_gui_imports(
    file_key: &str,
    conftest_gui_imports: &BTreeMap<String, BTreeSet<String>>,
    target: &mut BTreeSet<String>,
) {
    if conftest_gui_imports.is_empty() {
        return;
    }
    let file_key = file_key.split("::").next().unwrap_or(file_key);
    let mut cursor = Path::new(file_key).parent();
    while let Some(dir) = cursor {
        let norm_dir = normalize_rel_path(dir);
        if let Some(imports) = conftest_gui_imports.get(&norm_dir) {
            target.extend(imports.iter().cloned());
        }
        cursor = dir.parent();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conftest_ignore_rules_should_scope_to_conftest_dir_and_bypass_explicit_dir_pruning() {
        let mut rules = ConftestIgnoreRules::default();
        rules.push("tests", &["../other/test_x.py".to_string()], &[]);
        assert!(!rules.is_ignored("other/test_x.py"));
        assert!(!rules.is_ignored("tests/test_a.py"));

        let mut rules = ConftestIgnoreRules::default();
        rules.push("", &["ignored_dir".to_string()], &[]);
        assert!(rules.is_ignored("ignored_dir/test_x.py"));
        let initial_dirs: BTreeSet<String> = ["ignored_dir".to_string()].into_iter().collect();
        assert!(!rules.is_ignored_with_bypass("ignored_dir/test_x.py", &initial_dirs));
        assert!(rules.is_ignored_with_bypass("ignored_dir/test_x.py", &BTreeSet::new()));
    }

    #[test]
    fn conftest_ignore_rules_should_match_paths_dirs_and_globs_within_scope() {
        let ignore = vec![
            "test_ig_1.py".to_string(),
            "sub/test_ig_2.py".to_string(),
            "ignored_dir".to_string(),
            "test_extra.py".to_string(),
        ];
        let ignore_glob = vec!["*_slow.py".to_string(), "legacy/*".to_string()];
        let mut rules = ConftestIgnoreRules::default();
        rules.push("tests", &ignore, &ignore_glob);
        assert!(rules.is_ignored("tests/test_ig_1.py"));
        assert!(rules.is_ignored("tests/sub/test_ig_2.py"));
        assert!(rules.is_ignored("tests/ignored_dir/nested/test_x.py"));
        assert!(rules.is_ignored("tests/test_extra.py"));
        assert!(rules.is_ignored("tests/unit/test_db_slow.py"));
        assert!(rules.is_ignored("tests/legacy/test_old.py"));
        assert!(!rules.is_ignored("tests/test_real.py"));
        assert!(!rules.is_ignored("other/test_ig_1.py"));
    }
}
