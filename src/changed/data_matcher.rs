//! Indexed `O(|src|)` matcher for changed non-Python data, fixture, and reference files.

#[cfg(test)]
mod tests;

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

/// Generic directory names excluded from parent-directory fallback matching for non-Python files.
const GENERIC_PARENT_DIRS: &[&str] = &[
    "tests", "test", "src", "app", "docs", ".github", "scripts", "bench",
];

/// Directory-listing API calls that indicate a Python file dynamically loads files from a directory.
const DIR_SCAN_MARKERS: &[&str] = &[
    "glob(", "rglob(", "iterdir(", "listdir(", "scandir(", "os.walk(",
];

/// Threshold above which multi-pattern hash scanning replaces per-item substring checks.
const LINEAR_SCAN_THRESHOLD: usize = 8;

/// Grouped, indexed matcher for changed non-Python data/fixture/reference files.
///
/// Groups entries by extension and unique parent directory and indexes ASCII word stems,
/// template prefixes, and directory tokens so scanning stays `O(|src|)` even when hundreds
/// of non-Python files change in a single branch.
pub(super) struct ChangedDataMatcher {
    count: usize,
    /// Changed non-Python paths in matcher-index order.
    files: Vec<String>,
    has_direct_match: Vec<AtomicBool>,
    ext_groups: Vec<ExtGroup>,
    /// Trie over present-extension suffixes for a single scan per source file.
    ext_trie: Vec<ExtTrieNode>,
    extensionless: Vec<ExtensionlessEntry>,
    global_word_prefixes: HashMap<String, Vec<(usize, usize)>>,
    min_global_prefix_len: usize,
    max_global_prefix_len: usize,
    dir_groups: Vec<DirGroup>,
    dir_name_to_id: HashMap<Vec<u8>, usize>,
    min_dir_len: usize,
    max_dir_len: usize,
    fallback_dir_ids: Vec<usize>,
}

struct ExtTrieNode {
    children: Vec<(u8, usize)>,
    group: Option<usize>,
}

struct ExtGroup {
    ext: String,
    stem_to_ids: HashMap<String, Vec<usize>>,
    min_stem_len: usize,
    max_stem_len: usize,
    fallback_direct: Vec<(usize, String)>,
    small_word_prefixes: Vec<(String, Vec<usize>)>,
    has_large_word_prefixes: bool,
    fallback_prefixes: Vec<(String, Vec<usize>)>,
    dir_ids: Vec<usize>,
}

struct ExtensionlessEntry {
    idx: usize,
    file_name: String,
    template_prefixes: Vec<String>,
}

struct DirGroup {
    name: String,
    members: Vec<(usize, Option<usize>)>,
}

impl ChangedDataMatcher {
    pub(super) fn from_changed_files(changed_files: &BTreeSet<String>) -> Self {
        let mut ext_to_idx: HashMap<String, usize> = HashMap::new();
        let mut ext_groups: Vec<ExtGroup> = Vec::new();
        let mut ext_word_prefixes: Vec<HashMap<String, Vec<usize>>> = Vec::new();
        let mut ext_fallback_prefixes: Vec<HashMap<String, Vec<usize>>> = Vec::new();
        let mut ext_dir_seen: Vec<HashSet<usize>> = Vec::new();
        let mut extensionless: Vec<ExtensionlessEntry> = Vec::new();

        let mut dir_to_id: HashMap<String, usize> = HashMap::new();
        let mut dir_groups: Vec<DirGroup> = Vec::new();
        let mut dir_name_to_id: HashMap<Vec<u8>, usize> = HashMap::new();
        let mut min_dir_len = usize::MAX;
        let mut max_dir_len = 0;
        let mut fallback_dir_ids: Vec<usize> = Vec::new();

        let mut count = 0usize;
        let mut files: Vec<String> = Vec::new();

        for changed in changed_files {
            let Some(df) = ChangedDataFile::from_changed_path(changed) else {
                continue;
            };
            let idx = count;
            count += 1;
            files.push(changed.clone());

            let ext_idx = df.ext.as_ref().map(|ext| {
                if let Some(&i) = ext_to_idx.get(ext) {
                    i
                } else {
                    let i = ext_groups.len();
                    ext_to_idx.insert(ext.clone(), i);
                    ext_groups.push(ExtGroup {
                        ext: ext.clone(),
                        stem_to_ids: HashMap::new(),
                        min_stem_len: usize::MAX,
                        max_stem_len: 0,
                        fallback_direct: Vec::new(),
                        small_word_prefixes: Vec::new(),
                        has_large_word_prefixes: false,
                        fallback_prefixes: Vec::new(),
                        dir_ids: Vec::new(),
                    });
                    ext_word_prefixes.push(HashMap::new());
                    ext_fallback_prefixes.push(HashMap::new());
                    ext_dir_seen.push(HashSet::new());
                    i
                }
            });

            if let Some(dir_name) = df.parent_dir_name {
                let dir_id = if let Some(&id) = dir_to_id.get(&dir_name) {
                    id
                } else {
                    let id = dir_groups.len();
                    if dir_name
                        .bytes()
                        .any(|b| matches!(b, b'\'' | b'"' | b'/' | b'\\'))
                    {
                        fallback_dir_ids.push(id);
                    } else {
                        min_dir_len = min_dir_len.min(dir_name.len());
                        max_dir_len = max_dir_len.max(dir_name.len());
                        dir_name_to_id.insert(dir_name.as_bytes().to_vec(), id);
                    }
                    dir_to_id.insert(dir_name.clone(), id);
                    dir_groups.push(DirGroup {
                        name: dir_name,
                        members: Vec::new(),
                    });
                    id
                };
                dir_groups[dir_id].members.push((idx, ext_idx));
                if let Some(i) = ext_idx {
                    if ext_dir_seen[i].insert(dir_id) {
                        ext_groups[i].dir_ids.push(dir_id);
                    }
                }
            }

            if let Some(i) = ext_idx {
                let group = &mut ext_groups[i];
                if let Some(stem) = df
                    .file_name
                    .strip_suffix(group.ext.as_str())
                    .filter(|s| !s.is_empty() && s.bytes().all(is_filename_word_byte))
                {
                    group.min_stem_len = group.min_stem_len.min(stem.len());
                    group.max_stem_len = group.max_stem_len.max(stem.len());
                    group
                        .stem_to_ids
                        .entry(stem.to_string())
                        .or_default()
                        .push(idx);
                } else {
                    group.fallback_direct.push((idx, df.file_name));
                }

                for pfx in df.template_prefixes {
                    if !pfx.is_empty() && pfx.bytes().all(is_filename_word_byte) {
                        ext_word_prefixes[i].entry(pfx).or_default().push(idx);
                    } else {
                        ext_fallback_prefixes[i].entry(pfx).or_default().push(idx);
                    }
                }
            } else {
                extensionless.push(ExtensionlessEntry {
                    idx,
                    file_name: df.file_name,
                    template_prefixes: df.template_prefixes,
                });
            }
        }

        let mut global_word_prefixes: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
        let mut min_global_prefix_len = usize::MAX;
        let mut max_global_prefix_len = 0;

        for (i, group) in ext_groups.iter_mut().enumerate() {
            let word_map = std::mem::take(&mut ext_word_prefixes[i]);
            if word_map.len() > LINEAR_SCAN_THRESHOLD {
                group.has_large_word_prefixes = true;
                for (pfx, ids) in word_map {
                    min_global_prefix_len = min_global_prefix_len.min(pfx.len());
                    max_global_prefix_len = max_global_prefix_len.max(pfx.len());
                    let entry = global_word_prefixes.entry(pfx).or_default();
                    for id in ids {
                        entry.push((id, i));
                    }
                }
            } else {
                group.small_word_prefixes = word_map.into_iter().collect();
            }
            group.fallback_prefixes = std::mem::take(&mut ext_fallback_prefixes[i])
                .into_iter()
                .collect();
        }

        let has_direct_match = (0..count).map(|_| AtomicBool::new(false)).collect();
        let ext_trie = build_ext_trie(&ext_groups);

        Self {
            count,
            files,
            has_direct_match,
            ext_groups,
            ext_trie,
            extensionless,
            global_word_prefixes,
            min_global_prefix_len,
            max_global_prefix_len,
            dir_groups,
            dir_name_to_id,
            min_dir_len,
            max_dir_len,
            fallback_dir_ids,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.count
    }

    /// Path of the changed non-Python file at matcher index `idx`.
    pub(super) fn changed_file(&self, idx: usize) -> &str {
        &self.files[idx]
    }

    pub(super) fn is_empty(&self) -> bool {
        self.count == 0
    }

    fn mark_direct(&self, idx: usize, direct_hits: &mut Vec<usize>) {
        self.has_direct_match[idx].store(true, Ordering::Relaxed);
        direct_hits.push(idx);
    }

    fn dir_group_has_open_member(
        &self,
        dir_id: usize,
        has_dir_scan: bool,
        ext_present: &[bool],
    ) -> bool {
        self.dir_groups[dir_id]
            .members
            .iter()
            .any(|&(idx, ext_idx)| {
                !self.has_direct_match[idx].load(Ordering::Relaxed)
                    && (has_dir_scan || ext_idx.is_some_and(|i| ext_present[i]))
            })
    }

    fn emit_dir_hits(
        &self,
        dir_id: usize,
        has_dir_scan: bool,
        ext_present: &[bool],
        dir_hits: &mut Vec<usize>,
    ) {
        for &(idx, ext_idx) in &self.dir_groups[dir_id].members {
            if !self.has_direct_match[idx].load(Ordering::Relaxed)
                && (has_dir_scan || ext_idx.is_some_and(|i| ext_present[i]))
            {
                dir_hits.push(idx);
            }
        }
    }

    pub(super) fn match_source(
        &self,
        src: &str,
        direct_hits: &mut Vec<usize>,
        dir_hits: &mut Vec<usize>,
    ) {
        MATCH_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            self.match_source_with_scratch(src, &mut scratch, direct_hits, dir_hits);
        });
    }

    fn match_source_with_scratch(
        &self,
        src: &str,
        scratch: &mut MatchScratch,
        direct_hits: &mut Vec<usize>,
        dir_hits: &mut Vec<usize>,
    ) {
        let bytes = src.as_bytes();
        scratch.ext_present.clear();
        scratch.ext_present.resize(self.ext_groups.len(), false);
        let mut any_ext_present = false;
        let mut need_global_prefix_scan = false;

        // 1. Single pass over source dot positions via the extension trie: mark every
        //    extension group present in `src` and record direct stem matches.
        for dot in 0..bytes.len() {
            if bytes[dot] != b'.' {
                continue;
            }
            let mut node = 0usize;
            for (offset, &b) in bytes[dot..].iter().enumerate() {
                let Some((_, child)) = self.ext_trie[node]
                    .children
                    .iter()
                    .find(|(edge, _)| *edge == b)
                else {
                    break;
                };
                node = *child;
                let Some(group_idx) = self.ext_trie[node].group else {
                    continue;
                };
                let group = &self.ext_groups[group_idx];
                scratch.ext_present[group_idx] = true;
                any_ext_present = true;
                if group.stem_to_ids.is_empty() {
                    continue;
                }
                let ext_start = dot;
                let ext_end = ext_start + group.ext.len();
                debug_assert_eq!(ext_end - dot, offset + 1);
                let end_ok = ext_end == bytes.len()
                    || !(is_filename_word_byte(bytes[ext_end]) || bytes[ext_end] == b'.');
                if end_ok {
                    let mut s = ext_start;
                    while s > 0 && is_filename_word_byte(bytes[s - 1]) {
                        s -= 1;
                    }
                    let stem_len = ext_start - s;
                    if stem_len >= group.min_stem_len && stem_len <= group.max_stem_len {
                        if let Some(ids) = group.stem_to_ids.get(&src[s..ext_start]) {
                            for &idx in ids {
                                self.mark_direct(idx, direct_hits);
                            }
                        }
                    }
                }
            }
        }

        // 1b. Direct fallback matches and template prefixes for extensions present in `src`.
        for (i, group) in self.ext_groups.iter().enumerate() {
            if !scratch.ext_present[i] {
                continue;
            }
            for (idx, file_name) in &group.fallback_direct {
                if contains_filename_token(src, file_name) {
                    self.mark_direct(*idx, direct_hits);
                }
            }

            if group.has_large_word_prefixes {
                need_global_prefix_scan = true;
            } else {
                for (pfx, ids) in &group.small_word_prefixes {
                    if contains_template_prefix(src, pfx) {
                        for &idx in ids {
                            self.mark_direct(idx, direct_hits);
                        }
                    }
                }
            }

            for (pfx, ids) in &group.fallback_prefixes {
                if contains_template_prefix(src, pfx) {
                    for &idx in ids {
                        self.mark_direct(idx, direct_hits);
                    }
                }
            }
        }

        // Single-pass scan for template prefixes when any active extension has many distinct prefixes.
        if need_global_prefix_scan {
            for (end, &b) in bytes.iter().enumerate() {
                if !matches!(b, b'{' | b'%' | b'\'' | b'"') {
                    continue;
                }
                let mut s = end;
                while s > 0 && is_filename_word_byte(bytes[s - 1]) {
                    s -= 1;
                }
                let len = end - s;
                if len >= self.min_global_prefix_len && len <= self.max_global_prefix_len {
                    if let Some(entries) = self.global_word_prefixes.get(&src[s..end]) {
                        for &(idx, ext_idx) in entries {
                            if scratch.ext_present[ext_idx] {
                                self.mark_direct(idx, direct_hits);
                            }
                        }
                    }
                }
            }
        }

        // 2. Extensionless files (typically rare).
        for entry in &self.extensionless {
            if contains_filename_token(src, &entry.file_name)
                || entry
                    .template_prefixes
                    .iter()
                    .any(|pfx| contains_template_prefix(src, pfx))
            {
                self.mark_direct(entry.idx, direct_hits);
            }
        }

        // 3. Parent-directory fallback matches (deduplicated per unique directory name).
        if self.dir_groups.is_empty() {
            return;
        }
        let has_dir_scan = DIR_SCAN_MARKERS.iter().any(|m| src.contains(m));
        if !has_dir_scan && !any_ext_present {
            return;
        }

        let mut use_linear_scan = false;
        scratch.candidate_dirs_small.clear();
        if has_dir_scan {
            if self.dir_groups.len() > LINEAR_SCAN_THRESHOLD {
                use_linear_scan = true;
            } else {
                for dir_id in 0..self.dir_groups.len() {
                    scratch.candidate_dirs_small.push(dir_id);
                }
            }
        } else {
            // Only consider directories linked to extensions actually present in `src`.
            for (i, group) in self.ext_groups.iter().enumerate() {
                if !scratch.ext_present[i] {
                    continue;
                }
                if scratch.candidate_dirs_small.len() + group.dir_ids.len() > LINEAR_SCAN_THRESHOLD
                {
                    use_linear_scan = true;
                    break;
                }
                for &dir_id in &group.dir_ids {
                    if !scratch.candidate_dirs_small.contains(&dir_id) {
                        scratch.candidate_dirs_small.push(dir_id);
                    }
                }
            }
        }

        if use_linear_scan {
            if !self.dir_name_to_id.is_empty() {
                scratch.matched_dirs.clear();
                let mut seg_start: Option<usize> = None;
                for (i, &b) in bytes.iter().enumerate() {
                    if matches!(b, b'\'' | b'"' | b'/' | b'\\') {
                        if let Some(start) = seg_start {
                            let len = i - start;
                            if len >= self.min_dir_len && len <= self.max_dir_len {
                                if let Some(&dir_id) = self.dir_name_to_id.get(&bytes[start..i]) {
                                    if scratch.matched_dirs.insert(dir_id) {
                                        self.emit_dir_hits(
                                            dir_id,
                                            has_dir_scan,
                                            &scratch.ext_present,
                                            dir_hits,
                                        );
                                    }
                                }
                            }
                        }
                        seg_start = Some(i + 1);
                    }
                }
            }
            for &dir_id in &self.fallback_dir_ids {
                if self.dir_group_has_open_member(dir_id, has_dir_scan, &scratch.ext_present)
                    && contains_dir_token(src, &self.dir_groups[dir_id].name)
                {
                    self.emit_dir_hits(dir_id, has_dir_scan, &scratch.ext_present, dir_hits);
                }
            }
        } else {
            for &dir_id in &scratch.candidate_dirs_small {
                if self.dir_group_has_open_member(dir_id, has_dir_scan, &scratch.ext_present)
                    && contains_dir_token(src, &self.dir_groups[dir_id].name)
                {
                    self.emit_dir_hits(dir_id, has_dir_scan, &scratch.ext_present, dir_hits);
                }
            }
        }
    }
}

#[derive(Default)]
struct MatchScratch {
    ext_present: Vec<bool>,
    candidate_dirs_small: Vec<usize>,
    matched_dirs: HashSet<usize>,
}

thread_local! {
    static MATCH_SCRATCH: RefCell<MatchScratch> = RefCell::new(MatchScratch::default());
}

fn build_ext_trie(ext_groups: &[ExtGroup]) -> Vec<ExtTrieNode> {
    let mut trie = vec![ExtTrieNode {
        children: Vec::new(),
        group: None,
    }];
    for (group_idx, group) in ext_groups.iter().enumerate() {
        let mut node = 0usize;
        for &b in group.ext.as_bytes() {
            let child = if let Some(&(_, child)) =
                trie[node].children.iter().find(|(edge, _)| *edge == b)
            {
                child
            } else {
                let child = trie.len();
                trie.push(ExtTrieNode {
                    children: Vec::new(),
                    group: None,
                });
                trie[node].children.push((b, child));
                child
            };
            node = child;
        }
        trie[node].group = Some(group_idx);
    }
    trie
}

/// Precomputed match patterns for a changed non-Python data/fixture/reference file
/// (e.g. `.xlsx`, `.csv`, `.json`, `.yaml`, `.sql`, golden snapshots).
struct ChangedDataFile {
    file_name: String,
    ext: Option<String>,
    template_prefixes: Vec<String>,
    parent_dir_name: Option<String>,
}

impl ChangedDataFile {
    fn from_changed_path(changed_path: &str) -> Option<Self> {
        if changed_path.ends_with(".py") {
            return None;
        }
        let path = Path::new(changed_path);
        let file_name = path.file_name()?.to_str()?.to_string();
        if file_name.is_empty() {
            return None;
        }

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .filter(|e| !e.is_empty())
            .map(|e| format!(".{e}"));

        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&file_name);
        let template_prefixes = extract_template_prefixes(stem);

        let parent_dir_name = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .filter(|name| {
                name.len() >= 3
                    && !GENERIC_PARENT_DIRS
                        .iter()
                        .any(|g| g.eq_ignore_ascii_case(name))
            })
            .map(ToString::to_string);

        Some(Self {
            file_name,
            ext,
            template_prefixes,
            parent_dir_name,
        })
    }

    /// True if `src` directly references this file by exact filename or by a dynamic
    /// filename template (e.g. `f"ref_sales_q{quarter}.xlsx"`, `f"ledger_{entity}.xlsx"`).
    #[cfg(test)]
    fn matches_direct(&self, src: &str) -> bool {
        let has_ext = self.ext.as_deref().is_some_and(|ext| src.contains(ext));
        if self.ext.is_some() && !has_ext {
            return false;
        }
        if contains_filename_token(src, &self.file_name) {
            return true;
        }
        if self.template_prefixes.is_empty() {
            return false;
        }
        self.template_prefixes
            .iter()
            .any(|pfx| contains_template_prefix(src, pfx))
    }

    /// Fallback match when no Python file references this file's name directly:
    /// true if `src` references its parent directory name as a path/quoted token AND
    /// mentions either this file's extension or a directory-scanning call (`glob`, `iterdir`, etc.).
    #[cfg(test)]
    fn matches_parent_dir(&self, src: &str) -> bool {
        let dir_hit = self
            .parent_dir_name
            .as_deref()
            .is_some_and(|dir| contains_dir_token(src, dir));
        if !dir_hit {
            return false;
        }
        if let Some(ext) = &self.ext {
            if src.contains(ext.as_str()) {
                return true;
            }
        }
        DIR_SCAN_MARKERS.iter().any(|m| src.contains(m))
    }
}

fn extract_template_prefixes(stem: &str) -> Vec<String> {
    let mut prefixes = Vec::new();
    let trimmed_digits = stem.trim_end_matches(|c: char| c.is_ascii_digit());
    if trimmed_digits.len() != stem.len() && trimmed_digits.len() >= 3 {
        prefixes.push(trimmed_digits.to_string());
    }
    let base = if trimmed_digits.len() >= 3 {
        trimmed_digits.trim_end_matches(['_', '-'])
    } else {
        stem
    };
    if let Some(sep_idx) = base.rfind(['_', '-']) {
        let pfx = &base[..=sep_idx];
        if pfx.len() >= 3 && !prefixes.iter().any(|p| p == pfx) {
            prefixes.push(pfx.to_string());
        }
    }
    prefixes
}

fn is_filename_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

/// Advance `idx` past the UTF-8 character starting at `idx` in `src`.
fn next_char_offset(src: &str, idx: usize) -> usize {
    idx + src[idx..].chars().next().map_or(1, char::len_utf8)
}

fn contains_filename_token(src: &str, file_name: &str) -> bool {
    let bytes = src.as_bytes();
    let mut offset = 0;
    while let Some(rel) = src[offset..].find(file_name) {
        let start = offset + rel;
        let end = start + file_name.len();
        let start_ok = start == 0 || !is_filename_word_byte(bytes[start - 1]);
        let end_ok =
            end == bytes.len() || !(is_filename_word_byte(bytes[end]) || bytes[end] == b'.');
        if start_ok && end_ok {
            return true;
        }
        offset = next_char_offset(src, start);
    }
    false
}

fn contains_template_prefix(src: &str, prefix: &str) -> bool {
    let bytes = src.as_bytes();
    let mut offset = 0;
    while let Some(rel) = src[offset..].find(prefix) {
        let start = offset + rel;
        let end = start + prefix.len();
        let start_ok = start == 0 || !is_filename_word_byte(bytes[start - 1]);
        let next_ok = end < bytes.len() && matches!(bytes[end], b'{' | b'%' | b'\'' | b'"');
        if start_ok && next_ok {
            return true;
        }
        offset = next_char_offset(src, start);
    }
    false
}

fn contains_dir_token(src: &str, dir_name: &str) -> bool {
    let bytes = src.as_bytes();
    let is_delim = |b: u8| matches!(b, b'\'' | b'"' | b'/' | b'\\');
    let mut offset = 0;
    while let Some(rel) = src[offset..].find(dir_name) {
        let start = offset + rel;
        let end = start + dir_name.len();
        let start_ok = start > 0 && is_delim(bytes[start - 1]);
        let end_ok = end < bytes.len() && is_delim(bytes[end]);
        if start_ok && end_ok {
            return true;
        }
        offset = next_char_offset(src, start);
    }
    false
}
