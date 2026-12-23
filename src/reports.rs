use std::borrow::Cow;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::AtomicBool;

use crate::process::{run_child_cancellable, run_child_cancellable_with_stdin};
use crate::runner::{chunk_for_cmdline, PytestCmd, MAX_CMDLINE_LEN};
use crate::worker::{push_json_string, resolve_python_worker_cmd, PythonWorkerCmd};

/// Aggregated pytest outcome counts across one or more shards.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct TestCounts {
    pub passed: usize,
    pub failed: usize,
    pub errors: usize,
    pub skipped: usize,
    pub xfailed: usize,
    pub xpassed: usize,
    pub deselected: usize,
    pub rerun: usize,
    pub subtests_passed: usize,
}

impl TestCounts {
    pub fn merge(&mut self, other: &Self) {
        self.passed += other.passed;
        self.failed += other.failed;
        self.errors += other.errors;
        self.skipped += other.skipped;
        self.xfailed += other.xfailed;
        self.xpassed += other.xpassed;
        self.deselected += other.deselected;
        self.rerun += other.rerun;
        self.subtests_passed += other.subtests_passed;
    }

    /// Format a compact pytest-style breakdown, e.g. `"1 failed, 99 passed, 2 skipped"`.
    pub fn format_summary(&self) -> Option<String> {
        let mut parts = Vec::new();
        if self.failed > 0 {
            parts.push(format!("{} failed", self.failed));
        }
        if self.errors > 0 {
            let label = if self.errors == 1 { "error" } else { "errors" };
            parts.push(format!("{} {label}", self.errors));
        }
        if self.passed > 0 {
            parts.push(format!("{} passed", self.passed));
        }
        if self.skipped > 0 {
            parts.push(format!("{} skipped", self.skipped));
        }
        if self.xfailed > 0 {
            parts.push(format!("{} xfailed", self.xfailed));
        }
        if self.xpassed > 0 {
            parts.push(format!("{} xpassed", self.xpassed));
        }
        if self.deselected > 0 {
            parts.push(format!("{} deselected", self.deselected));
        }
        if self.rerun > 0 {
            parts.push(format!("{} rerun", self.rerun));
        }
        if self.subtests_passed > 0 {
            let label = if self.subtests_passed == 1 {
                "subtest passed"
            } else {
                "subtests passed"
            };
            parts.push(format!("{} {label}", self.subtests_passed));
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(", "))
        }
    }
}

/// Strip ANSI escape sequences (CSI `\x1b[...m`) from a line, borrowing when none are present.
fn strip_ansi(input: &str) -> Cow<'_, str> {
    if !input.contains('\x1b') {
        return Cow::Borrowed(input);
    }
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for c in chars.by_ref() {
                if ('@'..='~').contains(&c) {
                    break;
                }
            }
        } else {
            out.push(ch);
        }
    }
    Cow::Owned(out)
}

/// Parse pytest summary lines from shard stdout (handling multi-chunk outputs and ANSI colors).
///
/// Only final summary lines are accepted: banner-wrapped lines such as
/// `=== 1 failed, 5 passed in 1.23s ===` (the default pytest output, and what each
/// multi-chunk invocation ends with), or the very last non-empty line (pytest `-q`).
/// This keeps test-printed output like `1 passed in 0.01s` from corrupting the counts.
///
/// Recognizes lines such as:
/// - `12 passed in 0.45s`
/// - `=== 1 failed, 5 passed, 2 skipped, 1 warning in 1.23s ===`
/// - `=== 2 errors in 0.10s (0:00:00) ===`
pub fn parse_pytest_summary_counts(stdout: &str) -> TestCounts {
    let mut totals = TestCounts::default();
    let lines: Vec<&str> = stdout.lines().collect();
    let last_non_empty = lines
        .iter()
        .rposition(|line| !strip_ansi(line).trim().is_empty());

    for (idx, raw_line) in lines.iter().enumerate() {
        if !raw_line.contains(" in ") {
            continue;
        }
        let clean = strip_ansi(raw_line);
        let trimmed_raw = clean.trim();
        let is_banner = trimmed_raw.starts_with('=') && trimmed_raw.ends_with('=');
        if !is_banner && Some(idx) != last_non_empty {
            continue;
        }
        let trimmed = trimmed_raw.trim_matches('=').trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some(before_in) = strip_pytest_duration_suffix(trimmed) else {
            continue;
        };

        let mut line_counts = TestCounts::default();
        let mut matched_any = false;
        let mut all_valid = true;

        for segment in before_in.split(',') {
            let seg = segment.trim();
            if seg.is_empty() {
                all_valid = false;
                break;
            }
            let mut parts = seg.split_whitespace();
            let (Some(num_str), Some(label1)) = (parts.next(), parts.next()) else {
                all_valid = false;
                break;
            };
            let label2 = parts.next();
            if parts.next().is_some() {
                all_valid = false;
                break;
            }
            let Ok(n) = num_str.parse::<usize>() else {
                all_valid = false;
                break;
            };
            match (label1, label2) {
                ("passed", None) => {
                    line_counts.passed += n;
                    matched_any = true;
                }
                ("failed", None) => {
                    line_counts.failed += n;
                    matched_any = true;
                }
                ("error" | "errors", None) => {
                    line_counts.errors += n;
                    matched_any = true;
                }
                ("skipped", None) => {
                    line_counts.skipped += n;
                    matched_any = true;
                }
                ("xfailed", None) => {
                    line_counts.xfailed += n;
                    matched_any = true;
                }
                ("xpassed", None) => {
                    line_counts.xpassed += n;
                    matched_any = true;
                }
                ("deselected", None) => {
                    line_counts.deselected += n;
                    matched_any = true;
                }
                ("rerun", None) => {
                    line_counts.rerun += n;
                    matched_any = true;
                }
                ("subtest" | "subtests", Some("passed")) => {
                    line_counts.subtests_passed += n;
                    matched_any = true;
                }
                ("subtest" | "subtests", Some("failed")) => {
                    line_counts.failed += n;
                    matched_any = true;
                }
                ("subtest" | "subtests", Some("skipped")) => {
                    line_counts.skipped += n;
                    matched_any = true;
                }
                ("subtest" | "subtests", Some("xfailed")) => {
                    line_counts.xfailed += n;
                    matched_any = true;
                }
                ("subtest" | "subtests", Some("xpassed")) => {
                    line_counts.xpassed += n;
                    matched_any = true;
                }
                ("warning" | "warnings" | "subtest" | "subtests", None) => {
                    matched_any = true;
                }
                _ => {
                    all_valid = false;
                    break;
                }
            }
        }

        if all_valid && matched_any {
            totals.merge(&line_counts);
        }
    }

    totals
}

/// If `trimmed` ends with ` in <float>s` (optionally followed by ` (H:MM:SS)`), return the prefix.
fn strip_pytest_duration_suffix(trimmed: &str) -> Option<&str> {
    let idx = trimmed.rfind(" in ")?;
    let suffix = trimmed[idx + 4..].trim();
    let duration_token = suffix.split_whitespace().next()?;
    let secs_str = duration_token.strip_suffix('s')?;
    if secs_str.is_empty() || !secs_str.chars().all(|c| c.is_ascii_digit() || c == '.') {
        return None;
    }
    if secs_str.parse::<f64>().is_err() {
        return None;
    }
    Some(trimmed[..idx].trim())
}

/// Extract `--junitxml` / `--junit-xml` from forwarded pytest arguments so `fast-pytest`
/// can isolate per-shard JUnit XML files and merge them into the requested output path.
pub fn extract_junitxml_arg(
    extra_args: &[String],
) -> Result<(Option<String>, Vec<String>), String> {
    let mut extracted = None;
    let mut remaining = Vec::with_capacity(extra_args.len());
    let mut iter = extra_args.iter();

    while let Some(arg) = iter.next() {
        if let Some(val) = arg
            .strip_prefix("--junitxml=")
            .or_else(|| arg.strip_prefix("--junit-xml="))
        {
            if val.trim().is_empty() {
                return Err("missing value for --junitxml".to_string());
            }
            extracted = Some(val.to_string());
        } else if matches!(arg.as_str(), "--junitxml" | "--junit-xml") {
            let val = iter
                .next()
                .ok_or_else(|| "missing value for --junitxml".to_string())?;
            if val.trim().is_empty() || val.starts_with('-') {
                return Err("missing value for --junitxml".to_string());
            }
            extracted = Some(val.clone());
        } else {
            remaining.push(arg.clone());
        }
    }

    Ok((extracted, remaining))
}

/// Extract `--junitxml` / `--junit-xml` across every effective pytest argument source
/// in evaluation order (later sources win), returning the selected path and each source
/// with the flag stripped so shards never write to a shared report path.
pub fn extract_junitxml_sources(
    sources: &[Vec<String>],
) -> Result<(Option<String>, Vec<Vec<String>>), String> {
    let mut extracted = None;
    let mut sanitized = Vec::with_capacity(sources.len());
    for source in sources {
        let (path, remaining) = extract_junitxml_arg(source)?;
        if path.is_some() {
            extracted = path;
        }
        sanitized.push(remaining);
    }
    Ok((extracted, sanitized))
}

/// Merge multiple shard JUnit XML documents into a single valid `<testsuites>` XML document.
///
/// Each shard's `<testsuite ...>...</testsuite>` element is preserved verbatim inside a
/// top-level `<testsuites>` wrapper with aggregated `tests`, `errors`, `failures`, `skipped`,
/// and `time` attributes.
pub fn merge_junit_xml(xml_documents: &[String]) -> String {
    let mut suites = Vec::new();
    let mut total_tests: u64 = 0;
    let mut total_errors: u64 = 0;
    let mut total_failures: u64 = 0;
    let mut total_skipped: u64 = 0;
    let mut total_time: f64 = 0.0;

    for doc in xml_documents {
        for suite in extract_testsuite_elements(doc) {
            if let Some(open_end) = find_tag_end(suite) {
                let open_tag = &suite[..open_end];
                total_tests += parse_xml_u64_attr(open_tag, "tests").unwrap_or(0);
                total_errors += parse_xml_u64_attr(open_tag, "errors").unwrap_or(0);
                total_failures += parse_xml_u64_attr(open_tag, "failures").unwrap_or(0);
                total_skipped += parse_xml_u64_attr(open_tag, "skipped").unwrap_or(0);
                total_time += parse_xml_f64_attr(open_tag, "time").unwrap_or(0.0);
            }
            suites.push(suite);
        }
    }

    let capacity = xml_documents.iter().map(String::len).sum::<usize>() + 256;
    let mut out = String::with_capacity(capacity);
    out.push_str("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n");
    let _ = writeln!(
        out,
        "<testsuites name=\"fast-pytest\" tests=\"{total_tests}\" errors=\"{total_errors}\" failures=\"{total_failures}\" skipped=\"{total_skipped}\" time=\"{total_time:.3}\">"
    );
    for suite in suites {
        out.push_str("  ");
        out.push_str(suite);
        out.push('\n');
    }
    out.push_str("</testsuites>\n");
    out
}

/// Merge shard JUnit XML documents and write the result to `output_path`.
pub fn write_merged_junit_xml(xml_documents: &[String], output_path: &Path) -> Result<(), String> {
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create JUnit XML directory {}: {e}",
                    parent.display()
                )
            })?;
        }
    }
    let merged = merge_junit_xml(xml_documents);
    fs::write(output_path, merged).map_err(|e| {
        format!(
            "failed to write merged JUnit XML {}: {e}",
            output_path.display()
        )
    })
}

/// Return the byte index of the `>` that ends the tag starting at `s`, respecting
/// single- and double-quoted attribute values (which may contain `>`).
pub(crate) fn find_tag_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'<') {
        return None;
    }
    let mut quote: Option<u8> = None;
    let mut i = 1;
    while i < bytes.len() {
        let b = bytes[i];
        match quote {
            Some(q) => {
                if b == q {
                    quote = None;
                }
            }
            None => match b {
                b'"' | b'\'' => quote = Some(b),
                b'>' => return Some(i),
                _ => {}
            },
        }
        i += 1;
    }
    None
}

fn is_tag_name_boundary(after_name: &str) -> bool {
    matches!(
        after_name.as_bytes().first().copied(),
        None | Some(b' ' | b'\t' | b'\r' | b'\n' | b'>' | b'/')
    )
}

/// If `s` begins a comment, CDATA section, processing instruction, or declaration,
/// return the byte length of that construct (consuming to EOF if unterminated).
fn skip_xml_special(s: &str) -> Option<usize> {
    if let Some(rest) = s.strip_prefix("<!--") {
        return Some(
            rest.find("-->")
                .map_or(s.len(), |i| "<!--".len() + i + "-->".len()),
        );
    }
    if let Some(rest) = s.strip_prefix("<![CDATA[") {
        return Some(
            rest.find("]]>")
                .map_or(s.len(), |i| "<![CDATA[".len() + i + "]]>".len()),
        );
    }
    if let Some(rest) = s.strip_prefix("<?") {
        return Some(
            rest.find("?>")
                .map_or(s.len(), |i| "<?".len() + i + "?>".len()),
        );
    }
    if s.starts_with("<!") {
        let bytes = s.as_bytes();
        let mut quote: Option<u8> = None;
        let mut bracket_depth = 0usize;
        let mut i = 2;
        while i < bytes.len() {
            let b = bytes[i];
            match quote {
                Some(q) => {
                    if b == q {
                        quote = None;
                    }
                }
                None => match b {
                    b'"' | b'\'' => quote = Some(b),
                    b'[' => bracket_depth += 1,
                    b']' => bracket_depth = bracket_depth.saturating_sub(1),
                    b'>' if bracket_depth == 0 => return Some(i + 1),
                    _ => {}
                },
            }
            i += 1;
        }
        return Some(s.len());
    }
    None
}

/// Extract top-level `<testsuite>` elements (including nested suites verbatim) while
/// ignoring comments, CDATA, processing instructions, and quoted `>` in attributes.
fn extract_testsuite_elements(doc: &str) -> Vec<&str> {
    let mut elements = Vec::new();
    let mut pos = 0usize;
    while pos < doc.len() {
        let Some(rel_lt) = doc[pos..].find('<') else {
            break;
        };
        let lt = pos + rel_lt;
        let rest = &doc[lt..];
        if let Some(skip) = skip_xml_special(rest) {
            pos = lt + skip;
            continue;
        }
        if let Some(after) = rest.strip_prefix("<testsuite") {
            if is_tag_name_boundary(after) {
                let Some(tag_end_rel) = find_tag_end(rest) else {
                    break;
                };
                let tag_end = lt + tag_end_rel;
                let open_tag = &doc[lt..tag_end];
                if open_tag.trim_end().ends_with('/') {
                    elements.push(&doc[lt..=tag_end]);
                    pos = tag_end + 1;
                    continue;
                }
                if let Some(end) = find_matching_testsuite_close(doc, tag_end + 1) {
                    elements.push(&doc[lt..end]);
                    pos = end;
                    continue;
                }
                break;
            }
        }
        if let Some(end_rel) = find_tag_end(rest) {
            pos = lt + end_rel + 1;
        } else {
            pos = lt + 1;
        }
    }
    elements
}

/// Starting after an opening `<testsuite ...>` tag, scan to the matching `</testsuite>`,
/// tracking nested suites while skipping comments, CDATA, and quoted attribute values.
fn find_matching_testsuite_close(doc: &str, mut pos: usize) -> Option<usize> {
    let mut depth = 1usize;
    while pos < doc.len() {
        let rel_lt = doc[pos..].find('<')?;
        let lt = pos + rel_lt;
        let rest = &doc[lt..];
        if let Some(skip) = skip_xml_special(rest) {
            pos = lt + skip;
            continue;
        }
        if let Some(after) = rest.strip_prefix("</testsuite") {
            if is_tag_name_boundary(after) {
                let end_rel = find_tag_end(rest)?;
                depth -= 1;
                if depth == 0 {
                    return Some(lt + end_rel + 1);
                }
                pos = lt + end_rel + 1;
                continue;
            }
        }
        if let Some(after) = rest.strip_prefix("<testsuite") {
            if is_tag_name_boundary(after) {
                let end_rel = find_tag_end(rest)?;
                let open_tag = &rest[..end_rel];
                if !open_tag.trim_end().ends_with('/') {
                    depth += 1;
                }
                pos = lt + end_rel + 1;
                continue;
            }
        }
        if let Some(end_rel) = find_tag_end(rest) {
            pos = lt + end_rel + 1;
        } else {
            pos = lt + 1;
        }
    }
    None
}

/// Unescape XML character and entity references in an attribute value, borrowing when
/// the value contains no `&`.
pub(crate) fn unescape_xml_attr(raw: &str) -> Cow<'_, str> {
    if !raw.contains('&') {
        return Cow::Borrowed(raw);
    }
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        let Some(semi) = after.find(';') else {
            out.push('&');
            rest = after;
            continue;
        };
        let entity = &after[..semi];
        let decoded = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            _ => decode_numeric_ref(entity),
        };
        match decoded {
            Some(ch) => {
                out.push(ch);
                rest = &after[semi + 1..];
            }
            None => {
                out.push('&');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    Cow::Owned(out)
}

fn decode_numeric_ref(entity: &str) -> Option<char> {
    let digits = entity.strip_prefix('#')?;
    let (radix, digits) = match digits
        .strip_prefix('x')
        .or_else(|| digits.strip_prefix('X'))
    {
        Some(hex) => (16, hex),
        None => (10, digits),
    };
    if digits.is_empty() {
        return None;
    }
    let value = u32::from_str_radix(digits, radix).ok()?;
    char::from_u32(value)
}

/// Iterate over XML attributes on an opening tag slice in a single linear pass.
///
/// Attribute values are XML-unescaped before being passed to the callback.
pub(crate) fn for_each_xml_attr<'a>(tag: &'a str, mut on_attr: impl FnMut(&'a str, Cow<'a, str>)) {
    let bytes = tag.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    // Skip the opening tag name (e.g. `<testcase`).
    while i < len && !bytes[i].is_ascii_whitespace() {
        i += 1;
    }

    while i < len {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len || bytes[i] == b'/' || bytes[i] == b'>' {
            break;
        }
        let name_start = i;
        while i < len && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' && bytes[i] != b'>' {
            i += 1;
        }
        let name_end = i;
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len || bytes[i] != b'=' {
            continue;
        }
        i += 1;
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }
        let quote = bytes[i];
        if quote != b'"' && quote != b'\'' {
            while i < len && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' {
                i += 1;
            }
            continue;
        }
        let val_start = i + 1;
        let Some(rel_end) = tag[val_start..].find(quote as char) else {
            break;
        };
        let val_end = val_start + rel_end;
        on_attr(
            &tag[name_start..name_end],
            unescape_xml_attr(&tag[val_start..val_end]),
        );
        i = val_end + 1;
    }
}

fn extract_xml_attr<'a>(tag: &'a str, attr: &str) -> Option<Cow<'a, str>> {
    let mut found = None;
    for_each_xml_attr(tag, |name, val| {
        if found.is_none() && name == attr {
            found = Some(val);
        }
    });
    found
}

fn parse_xml_u64_attr(tag: &str, attr: &str) -> Option<u64> {
    extract_xml_attr(tag, attr)?.as_ref().parse::<u64>().ok()
}

fn parse_xml_f64_attr(tag: &str, attr: &str) -> Option<f64> {
    let v = extract_xml_attr(tag, attr)?.as_ref().parse::<f64>().ok()?;
    if v.is_finite() && v >= 0.0 {
        Some(v)
    } else {
        None
    }
}

/// Configuration extracted from `pytest-cov` arguments in `extra_args`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoverageConfig {
    pub reports: Vec<String>,
    pub fail_under: Option<String>,
    pub append: bool,
    pub rcfile: Option<String>,
    pub no_cov_on_fail: bool,
    pub precision: Option<String>,
}

/// Inspect `extra_args` for `pytest-cov` flags (`--cov`, `--cov=...`).
///
/// When coverage is active (and `--no-cov` is not present):
/// - Strips `--cov-report`, `--cov-fail-under`, `--cov-append`, `--no-cov-on-fail`, and
///   `--cov-precision` from per-shard arguments so parallel workers don't overwrite report
///   files (`coverage.xml`, `htmlcov/`) or fail on partial shard coverage.
/// - Injects `--cov-report=` into per-shard arguments so `pytest-cov` only records its
///   isolated `COVERAGE_FILE` data.
/// - Returns a `CoverageConfig` describing how to combine and report after all shards finish.
#[allow(dead_code)]
pub fn extract_coverage_config(extra_args: &[String]) -> (Option<CoverageConfig>, Vec<String>) {
    let has_no_cov = extra_args.iter().any(|a| a == "--no-cov");
    let has_cov = !has_no_cov
        && extra_args
            .iter()
            .any(|a| a == "--cov" || a.starts_with("--cov="));

    if !has_cov {
        return (None, extra_args.to_vec());
    }

    let mut reports = Vec::new();
    let mut fail_under = None;
    let mut append = false;
    let mut rcfile = None;
    let mut no_cov_on_fail = false;
    let mut precision = None;
    let mut shard_args = Vec::with_capacity(extra_args.len() + 1);
    let mut saw_explicit_report = false;

    let mut iter = extra_args.iter();
    while let Some(arg) = iter.next() {
        if let Some(val) = arg.strip_prefix("--cov-report=") {
            saw_explicit_report = true;
            if !val.trim().is_empty() {
                reports.push(val.to_string());
            }
        } else if arg == "--cov-report" {
            saw_explicit_report = true;
            if let Some(val) = iter.next() {
                if !val.trim().is_empty() {
                    reports.push(val.clone());
                }
            }
        } else if let Some(val) = arg.strip_prefix("--cov-fail-under=") {
            if !val.trim().is_empty() {
                fail_under = Some(val.to_string());
            }
        } else if arg == "--cov-fail-under" {
            if let Some(val) = iter.next() {
                if !val.trim().is_empty() {
                    fail_under = Some(val.clone());
                }
            }
        } else if let Some(val) = arg.strip_prefix("--cov-precision=") {
            if !val.trim().is_empty() {
                precision = Some(val.to_string());
            }
        } else if arg == "--cov-precision" {
            if let Some(val) = iter.next() {
                if !val.trim().is_empty() {
                    precision = Some(val.clone());
                }
            }
        } else if arg == "--cov-append" {
            append = true;
            // Don't pass --cov-append to shards since each batch writes to its own temp file.
        } else if arg == "--no-cov-on-fail" {
            no_cov_on_fail = true;
            // Only the finalizer needs to know whether to skip reports on test failure.
        } else if let Some(val) = arg.strip_prefix("--cov-config=") {
            if !val.trim().is_empty() {
                rcfile = Some(val.to_string());
            }
            shard_args.push(arg.clone());
        } else if arg == "--cov-config" {
            shard_args.push(arg.clone());
            if let Some(val) = iter.next() {
                if !val.trim().is_empty() {
                    rcfile = Some(val.clone());
                }
                shard_args.push(val.clone());
            }
        } else {
            shard_args.push(arg.clone());
        }
    }

    if !saw_explicit_report {
        reports.push("term".to_string());
    }

    // Disable per-shard report rendering; we combine and render once after all shards complete.
    shard_args.push("--cov-report=".to_string());

    (
        Some(CoverageConfig {
            reports,
            fail_under,
            append,
            rcfile,
            no_cov_on_fail,
            precision,
        }),
        shard_args,
    )
}

/// Resolve `pytest-cov` configuration across every effective pytest argument source.
///
/// Sources are passed in pytest evaluation order (config `addopts`, `PYTEST_ADDOPTS`,
/// embedded `pytest_cmd` args, forwarded `--` args). When coverage is enabled in any
/// source (and not disabled by a later `--no-cov`), report/fail-under flags are stripped
/// from every source and the merged configuration is returned with each source sanitized.
/// When coverage is not active, sources are returned unchanged.
pub fn extract_coverage_config_sources(
    sources: &[Vec<String>],
) -> (Option<CoverageConfig>, Vec<Vec<String>>) {
    let has_cov = sources
        .iter()
        .flat_map(|s| s.iter())
        .any(|a| a == "--cov" || a.starts_with("--cov="));
    let has_no_cov = sources
        .iter()
        .flat_map(|s| s.iter())
        .any(|a| a == "--no-cov");
    if !has_cov || has_no_cov {
        return (None, sources.to_vec());
    }

    let mut reports = Vec::new();
    let mut fail_under = None;
    let mut append = false;
    let mut rcfile = None;
    let mut no_cov_on_fail = false;
    let mut precision = None;
    let mut saw_explicit_report = false;
    let mut sanitized = Vec::with_capacity(sources.len());

    for source in sources {
        let mut shard_args = Vec::with_capacity(source.len());
        let mut iter = source.iter();
        while let Some(arg) = iter.next() {
            if let Some(val) = arg.strip_prefix("--cov-report=") {
                saw_explicit_report = true;
                if !val.trim().is_empty() {
                    reports.push(val.to_string());
                }
            } else if arg == "--cov-report" {
                saw_explicit_report = true;
                if let Some(val) = iter.next() {
                    if !val.trim().is_empty() {
                        reports.push(val.clone());
                    }
                }
            } else if let Some(val) = arg.strip_prefix("--cov-fail-under=") {
                if !val.trim().is_empty() {
                    fail_under = Some(val.to_string());
                }
            } else if arg == "--cov-fail-under" {
                if let Some(val) = iter.next() {
                    if !val.trim().is_empty() {
                        fail_under = Some(val.clone());
                    }
                }
            } else if let Some(val) = arg.strip_prefix("--cov-precision=") {
                if !val.trim().is_empty() {
                    precision = Some(val.to_string());
                }
            } else if arg == "--cov-precision" {
                if let Some(val) = iter.next() {
                    if !val.trim().is_empty() {
                        precision = Some(val.clone());
                    }
                }
            } else if arg == "--cov-append" {
                append = true;
            } else if arg == "--no-cov-on-fail" {
                no_cov_on_fail = true;
            } else if let Some(val) = arg.strip_prefix("--cov-config=") {
                if !val.trim().is_empty() {
                    rcfile = Some(val.to_string());
                }
                shard_args.push(arg.clone());
            } else if arg == "--cov-config" {
                shard_args.push(arg.clone());
                if let Some(val) = iter.next() {
                    if !val.trim().is_empty() {
                        rcfile = Some(val.clone());
                    }
                    shard_args.push(val.clone());
                }
            } else {
                shard_args.push(arg.clone());
            }
        }
        sanitized.push(shard_args);
    }

    if !saw_explicit_report {
        reports.push("term".to_string());
    }

    (
        Some(CoverageConfig {
            reports,
            fail_under,
            append,
            rcfile,
            no_cov_on_fail,
            precision,
        }),
        sanitized,
    )
}

/// Derive a `python -m coverage` (or `coverage`) command matching the active `PytestCmd`.
fn build_coverage_cmd(pytest_cmd: &PytestCmd) -> (PathBuf, Vec<String>) {
    if let Some(mut py) = resolve_python_worker_cmd(pytest_cmd) {
        py.prefix_args.push("-m".to_string());
        py.prefix_args.push("coverage".to_string());
        return (py.program, py.prefix_args);
    }

    // Fallback to `coverage` on PATH.
    (PathBuf::from("coverage"), Vec::new())
}

/// Split `paths` into contiguous chunks so each `coverage combine` invocation stays
/// within `max_cmdline_len`.
#[cfg(test)]
fn chunk_paths_for_cmdline<'a>(
    paths: &'a [&'a PathBuf],
    base_len: usize,
    max_cmdline_len: usize,
) -> Vec<&'a [&'a PathBuf]> {
    chunk_for_cmdline(paths, base_len, max_cmdline_len, |p| p.as_os_str().len())
}

/// Exit code returned by [`COVERAGE_FINALIZE_SCRIPT`] (and `coverage report`) when
/// coverage finishes successfully except `--cov-fail-under` was not met.
const COVERAGE_FAIL_UNDER_EXIT_CODE: i32 = 2;

/// Embedded Python runner that combines shard coverage files, renders all requested
/// `--cov-report` outputs, and enforces `--cov-fail-under` inside a single Python process.
const COVERAGE_FINALIZE_SCRIPT: &str = r#"import io
import json
import os
import sys

FAIL_UNDER_EXIT_CODE = 2
NO_DATA_WARNING = "\nWARNING: Failed to generate report: No data to report.\n\n"


def check_fail_under(total, fail_under, cov):
    precision = getattr(cov.config, "precision", 0)
    try:
        from coverage.results import should_fail_under

        return not should_fail_under(total, fail_under, precision), precision
    except Exception:
        return total >= fail_under, precision


def main():
    payload = json.loads(sys.stdin.read())
    data_files = payload.get("data_files", [])
    append = bool(payload.get("append", False))
    rcfile = payload.get("rcfile")
    reports = payload.get("reports", [])
    raw_fail_under = payload.get("fail_under")
    raw_precision = payload.get("precision")

    precision = None
    if raw_precision is not None:
        try:
            precision = int(raw_precision)
        except (TypeError, ValueError):
            sys.stderr.write(f"invalid --cov-precision value: {raw_precision!r}\n")
            return 1

    fail_under = None
    if raw_fail_under is not None:
        try:
            fail_under = float(raw_fail_under)
        except ValueError:
            sys.stderr.write(f"invalid --cov-fail-under value: {raw_fail_under!r}\n")
            return 1

    try:
        import coverage
        try:
            from coverage.exceptions import NoDataError
        except Exception:
            try:
                from coverage.misc import NoDataError
            except Exception:
                class NoDataError(Exception):
                    pass
    except Exception as exc:
        sys.stderr.write(f"failed to import coverage: {exc}\n")
        return 1

    config_file = rcfile if rcfile else True
    try:
        # Do not pass data_file so coverage resolves COVERAGE_FILE / rcfile data_file itself.
        cov = coverage.Coverage(config_file=config_file)
        if precision is not None:
            cov.config.precision = precision
        if append and os.path.exists(cov.config.data_file):
            cov.load()
        cov.combine(data_paths=data_files, strict=True, keep=False)
        cov.save()
    except NoDataError:
        sys.stdout.write(NO_DATA_WARNING)
        return 0
    except Exception as exc:
        sys.stderr.write(f"coverage combine failed: {exc}\n")
        return 1

    if fail_under is None:
        cfg_fail_under = getattr(cov.config, "fail_under", 0)
        try:
            if cfg_fail_under is not None and float(cfg_fail_under) > 0:
                fail_under = float(cfg_fail_under)
        except (TypeError, ValueError):
            pass

    passed_threshold = True
    checked_fail_under = False

    for spec in reports:
        kind = spec["kind"]
        target = spec.get("target")
        try:
            if kind in ("term", "term-missing"):
                kwargs = {"file": sys.stdout}
                if kind == "term-missing":
                    kwargs["show_missing"] = True
                if target == "skip-covered":
                    kwargs["skip_covered"] = True
                if precision is not None:
                    kwargs["precision"] = precision
                total = cov.report(**kwargs)
                if fail_under is not None:
                    checked_fail_under = True
                    ok, precision_digits = check_fail_under(total, fail_under, cov)
                    if not ok:
                        passed_threshold = False
                        sys.stdout.write(
                            f"Coverage failure: total of {total:.{precision_digits}f} is less than fail-under={fail_under:.2f}\n"
                        )
            elif kind in ("markdown", "markdown-append"):
                report_path = target or "coverage.md"
                mode = "a" if kind == "markdown-append" else "w"
                kwargs = {"output_format": "markdown"}
                if precision is not None:
                    kwargs["precision"] = precision
                with open(report_path, mode, encoding="utf-8") as fh:
                    kwargs["file"] = fh
                    total = cov.report(**kwargs)
                if fail_under is not None:
                    checked_fail_under = True
                    ok, precision_digits = check_fail_under(total, fail_under, cov)
                    if not ok:
                        passed_threshold = False
                        sys.stdout.write(
                            f"Coverage failure: total of {total:.{precision_digits}f} is less than fail-under={fail_under:.2f}\n"
                        )
            elif kind == "xml":
                kwargs = {"outfile": target} if target else {}
                cov.xml_report(**kwargs)
            elif kind == "html":
                kwargs = {"directory": target} if target else {}
                if precision is not None:
                    kwargs["precision"] = precision
                cov.html_report(**kwargs)
            elif kind == "json":
                kwargs = {"outfile": target} if target else {}
                cov.json_report(**kwargs)
            elif kind == "lcov":
                kwargs = {"outfile": target} if target else {}
                cov.lcov_report(**kwargs)
            elif kind == "annotate":
                kwargs = {"directory": target} if target else {}
                cov.annotate(**kwargs)
        except NoDataError:
            sys.stdout.write(NO_DATA_WARNING)
            return 0
        except Exception as exc:
            sys.stderr.write(f"coverage {kind} failed: {exc}\n")
            return 1

    if fail_under is not None and not checked_fail_under:
        buf = io.StringIO()
        try:
            kwargs = {"file": buf}
            if precision is not None:
                kwargs["precision"] = precision
            total = cov.report(**kwargs)
        except NoDataError:
            sys.stdout.write(NO_DATA_WARNING)
            return 0
        except Exception as exc:
            sys.stderr.write(f"failed to check coverage threshold: {exc}\n")
            return 1
        ok, precision_digits = check_fail_under(total, fail_under, cov)
        if not ok:
            text = buf.getvalue()
            if text.strip():
                sys.stdout.write(text)
            sys.stdout.write(
                f"Coverage failure: total of {total:.{precision_digits}f} is less than fail-under={fail_under:.2f}\n"
            )
            passed_threshold = False

    return 0 if passed_threshold else FAIL_UNDER_EXIT_CODE


if __name__ == "__main__":
    sys.exit(main())
"#;

fn encode_coverage_payload(cov_cfg: &CoverageConfig, data_files: &[&PathBuf]) -> String {
    let mut json = String::with_capacity(256 + data_files.len() * 64);
    json.push_str(r#"{"data_files":["#);
    for (i, path) in data_files.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        push_json_string(&mut json, &path.to_string_lossy());
    }
    json.push_str(r#"],"append":"#);
    json.push_str(if cov_cfg.append { "true" } else { "false" });
    json.push_str(r#","rcfile":"#);
    match &cov_cfg.rcfile {
        Some(rc) => push_json_string(&mut json, rc),
        None => json.push_str("null"),
    }
    json.push_str(r#","fail_under":"#);
    match &cov_cfg.fail_under {
        Some(min) => push_json_string(&mut json, min),
        None => json.push_str("null"),
    }
    json.push_str(r#","precision":"#);
    match &cov_cfg.precision {
        Some(p) => push_json_string(&mut json, p),
        None => json.push_str("null"),
    }
    json.push_str(r#","reports":["#);
    for (i, spec) in cov_cfg.reports.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        let (kind, target) = match spec.split_once(':') {
            Some((k, t)) => (k, Some(t)),
            None => (spec.as_str(), None),
        };
        json.push_str(r#"{"kind":"#);
        push_json_string(&mut json, kind);
        json.push_str(r#","target":"#);
        match target {
            Some(t) => push_json_string(&mut json, t),
            None => json.push_str("null"),
        }
        json.push('}');
    }
    json.push_str("]}");
    json
}

fn finalize_coverage_single_process(
    py_cmd: &PythonWorkerCmd,
    cov_cfg: &CoverageConfig,
    existing: &[&PathBuf],
    root: &Path,
    temp_dir: &Path,
    cancel: &AtomicBool,
) -> Result<bool, String> {
    let script_path = temp_dir.join("fast_pytest_coverage.py");
    fs::write(&script_path, COVERAGE_FINALIZE_SCRIPT).map_err(|e| {
        format!(
            "failed to write coverage finalizer script {}: {e}",
            script_path.display()
        )
    })?;

    let payload = encode_coverage_payload(cov_cfg, existing);

    let mut cmd = Command::new(&py_cmd.program);
    cmd.args(&py_cmd.prefix_args);
    cmd.arg(&script_path);
    cmd.current_dir(root);
    cmd.env("PYTHONUTF8", "1");

    let abort = AtomicBool::new(false);
    let Some((status, stdout_bytes, stderr_bytes)) = run_child_cancellable_with_stdin(
        &mut cmd,
        "coverage finalizer",
        &py_cmd.program,
        Some(payload.as_bytes()),
        cancel,
        &abort,
    )?
    else {
        return Err("coverage finalization aborted".to_string());
    };

    let stdout = String::from_utf8_lossy(&stdout_bytes);
    let stderr = String::from_utf8_lossy(&stderr_bytes);
    if !stdout.trim().is_empty() {
        println!("{}", stdout.trim_end());
    }
    if !stderr.trim().is_empty() {
        eprintln!("{}", stderr.trim_end());
    }

    if status.success() || is_coverage_no_data_message(&format!("{stderr} {stdout}")) {
        return Ok(true);
    }
    if status.code() == Some(COVERAGE_FAIL_UNDER_EXIT_CODE) {
        return Ok(false);
    }
    Err(format!(
        "coverage finalization failed with status {status}: {}{}",
        stderr.trim(),
        if stderr.trim().is_empty() {
            stdout.trim()
        } else {
            ""
        }
    ))
}

/// Combine isolated per-shard coverage files into the target `.coverage` file and render
/// any requested `--cov-report` outputs.
///
/// Uses a single Python process via the `coverage.Coverage` API when a Python interpreter
/// can be resolved from `pytest_cmd`, falling back to chunked `coverage` CLI invocations
/// for custom wrappers.
///
/// Returns `Ok(true)` if coverage succeeded (and met `--cov-fail-under` if set), or
/// `Ok(false)` if `--cov-fail-under` failed.
pub fn finalize_coverage(
    cov_cfg: &CoverageConfig,
    data_files: &[PathBuf],
    root: &Path,
    pytest_cmd: &PytestCmd,
    resolved_python: Option<&PythonWorkerCmd>,
    temp_dir: &Path,
    cancel: &AtomicBool,
) -> Result<bool, String> {
    let existing: Vec<&PathBuf> = data_files.iter().filter(|p| p.is_file()).collect();
    if existing.is_empty() {
        println!("\nWARNING: Failed to generate report: No data to report.\n");
        return Ok(true);
    }

    let owned_py;
    let py_cmd = match resolved_python {
        Some(cmd) => Some(cmd),
        None => {
            owned_py = resolve_python_worker_cmd(pytest_cmd);
            owned_py.as_ref()
        }
    };
    if let Some(py_cmd) = py_cmd {
        return finalize_coverage_single_process(
            py_cmd, cov_cfg, &existing, root, temp_dir, cancel,
        );
    }

    let target_cov_file = resolve_target_coverage_file(root, cov_cfg.rcfile.as_deref());
    finalize_coverage_cli_with_budget(
        cov_cfg,
        &existing,
        &target_cov_file,
        root,
        pytest_cmd,
        MAX_CMDLINE_LEN,
        cancel,
    )
}

fn resolve_target_coverage_file(root: &Path, rcfile: Option<&str>) -> PathBuf {
    if let Ok(v) = env::var("COVERAGE_FILE") {
        if !v.trim().is_empty() {
            return PathBuf::from(v);
        }
    }
    if let Some(configured) = configured_coverage_data_file(root, rcfile) {
        return root.join(configured);
    }
    root.join(".coverage")
}

fn configured_coverage_data_file(root: &Path, rcfile: Option<&str>) -> Option<String> {
    // pytest-cov passes `.coveragerc` by default, which coverage.py treats as "search"
    // (COVERAGE_RCFILE still wins in that case).
    let explicit_rcfile = rcfile.filter(|rc| *rc != ".coveragerc");
    if let Some(rc) = explicit_rcfile {
        let path = root.join(rc);
        return if path.is_file() {
            read_coverage_data_file_from_config(&path)
        } else {
            None
        };
    }
    if let Ok(env_rc) = env::var("COVERAGE_RCFILE") {
        if !env_rc.trim().is_empty() {
            let path = root.join(env_rc.trim());
            return if path.is_file() {
                read_coverage_data_file_from_config(&path)
            } else {
                None
            };
        }
    }
    for path in coverage_rcfile_candidates(root) {
        if !path.is_file() || !config_file_is_selected(&path) {
            continue;
        }
        // coverage.py stops at the first config file selected by its search.
        return read_coverage_data_file_from_config(&path);
    }
    None
}

fn coverage_rcfile_candidates(root: &Path) -> Vec<PathBuf> {
    vec![
        root.join(".coveragerc"),
        root.join(".coveragerc.toml"),
        root.join("setup.cfg"),
        root.join("tox.ini"),
        root.join("pyproject.toml"),
    ]
}

fn config_file_is_selected(path: &Path) -> bool {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if name == ".coveragerc" || name == ".coveragerc.toml" {
        return true;
    }
    let Ok(text) = fs::read_to_string(path) else {
        return false;
    };
    if name == "pyproject.toml" {
        return text
            .lines()
            .any(|line| line.trim().starts_with("[tool.coverage."));
    }
    text.lines()
        .any(|line| line.trim().starts_with("[coverage:"))
}

fn read_coverage_data_file_from_config(path: &Path) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if name.ends_with(".toml") {
        return parse_toml_coverage_data_file(&text);
    }
    let section = if name == "setup.cfg" || name == "tox.ini" {
        "coverage:run"
    } else {
        "run"
    };
    let mut in_section = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_section = line[1..line.len() - 1].trim() == section;
            continue;
        }
        if !in_section {
            continue;
        }
        if let Some((k, v)) = line.split_once('=').or_else(|| line.split_once(':')) {
            if k.trim() == "data_file" {
                let v = v
                    .split('#')
                    .next()
                    .unwrap_or(v)
                    .trim()
                    .trim_matches(['"', '\'']);
                if !v.is_empty() {
                    return Some(v.to_string());
                }
            }
        }
    }
    None
}

fn parse_toml_coverage_data_file(text: &str) -> Option<String> {
    let mut in_section = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let header = line[1..line.len() - 1].trim();
            in_section = matches!(header, "run" | "tool.coverage.run");
            continue;
        }
        if !in_section {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            if k.trim() == "data_file" {
                let v = v.trim().trim_matches(['"', '\'']);
                if !v.is_empty() {
                    return Some(v.to_string());
                }
            }
        }
    }
    None
}

fn is_coverage_no_data_message(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("no data to report")
        || lower.contains("no data to combine")
        || lower.contains("no usable data files")
}

#[cfg(test)]
fn finalize_coverage_with_budget(
    cov_cfg: &CoverageConfig,
    data_files: &[PathBuf],
    root: &Path,
    pytest_cmd: &PytestCmd,
    max_cmdline_len: usize,
) -> Result<bool, String> {
    let existing: Vec<&PathBuf> = data_files.iter().filter(|p| p.is_file()).collect();
    if existing.is_empty() {
        return Ok(true);
    }
    let target_cov_file = resolve_target_coverage_file(root, cov_cfg.rcfile.as_deref());
    let cancel = AtomicBool::new(false);
    finalize_coverage_cli_with_budget(
        cov_cfg,
        &existing,
        &target_cov_file,
        root,
        pytest_cmd,
        max_cmdline_len,
        &cancel,
    )
}

fn finalize_coverage_cli_with_budget(
    cov_cfg: &CoverageConfig,
    existing: &[&PathBuf],
    target_cov_file: &Path,
    root: &Path,
    pytest_cmd: &PytestCmd,
    max_cmdline_len: usize,
    cancel: &AtomicBool,
) -> Result<bool, String> {
    let (cov_prog, cov_prefix_args) = build_coverage_cmd(pytest_cmd);
    let abort = AtomicBool::new(false);

    // 1. Combine shard coverage files into the target coverage file, chunking invocations
    //    within `max_cmdline_len` so large suites never exceed OS command-line limits.
    let base_len = cov_prog.as_os_str().len()
        + cov_prefix_args.iter().map(|a| a.len() + 3).sum::<usize>()
        + " combine --append ".len()
        + cov_cfg
            .rcfile
            .as_ref()
            .map_or(0, |rc| "--rcfile=".len() + rc.len() + 3);
    let chunks = chunk_for_cmdline(existing, base_len, max_cmdline_len, |p| p.as_os_str().len());

    for (chunk_idx, chunk) in chunks.into_iter().enumerate() {
        let mut combine = Command::new(&cov_prog);
        combine.args(&cov_prefix_args);
        combine.arg("combine");
        if cov_cfg.append || chunk_idx > 0 {
            combine.arg("--append");
        }
        if let Some(rc) = &cov_cfg.rcfile {
            combine.arg(format!("--rcfile={rc}"));
        }
        for file in chunk {
            combine.arg(file);
        }
        combine.current_dir(root);
        combine.env("COVERAGE_FILE", target_cov_file);
        combine.env("PYTHONUTF8", "1");

        let Some((combine_status, combine_stdout, combine_stderr)) =
            run_child_cancellable(&mut combine, "coverage combine", &cov_prog, cancel, &abort)?
        else {
            return Err("coverage combine aborted".to_string());
        };
        if !combine_status.success() {
            let stderr = String::from_utf8_lossy(&combine_stderr);
            let stdout = String::from_utf8_lossy(&combine_stdout);
            if is_coverage_no_data_message(&format!("{stderr} {stdout}")) {
                println!("\nWARNING: Failed to generate report: No data to report.\n");
                return Ok(true);
            }
            return Err(format!(
                "coverage combine failed: {}{}",
                stderr.trim(),
                if stderr.trim().is_empty() {
                    stdout.trim()
                } else {
                    ""
                }
            ));
        }
    }

    // 2. Render requested reports (and enforce --cov-fail-under if set).
    let mut passed_threshold = true;
    let mut checked_fail_under = false;

    for spec in &cov_cfg.reports {
        let (kind, target) = match spec.split_once(':') {
            Some((k, t)) => (k, Some(t)),
            None => (spec.as_str(), None),
        };

        let mut cmd = Command::new(&cov_prog);
        cmd.args(&cov_prefix_args);
        cmd.current_dir(root);
        cmd.env("COVERAGE_FILE", target_cov_file);
        cmd.env("PYTHONUTF8", "1");

        match kind {
            "term" | "term-missing" => {
                cmd.arg("report");
                if kind == "term-missing" {
                    cmd.arg("-m");
                }
                if target == Some("skip-covered") {
                    cmd.arg("--skip-covered");
                }
                if let Some(p) = &cov_cfg.precision {
                    cmd.arg(format!("--precision={p}"));
                }
                if let Some(min) = &cov_cfg.fail_under {
                    cmd.arg(format!("--fail-under={min}"));
                    checked_fail_under = true;
                }
            }
            "markdown" | "markdown-append" => {
                cmd.arg("report").arg("--format=markdown");
                if let Some(p) = &cov_cfg.precision {
                    cmd.arg(format!("--precision={p}"));
                }
            }
            "xml" => {
                cmd.arg("xml");
                if let Some(out_file) = target {
                    cmd.arg("-o").arg(out_file);
                }
            }
            "html" => {
                cmd.arg("html");
                if let Some(out_dir) = target {
                    cmd.arg("-d").arg(out_dir);
                }
            }
            "json" => {
                cmd.arg("json");
                if let Some(out_file) = target {
                    cmd.arg("-o").arg(out_file);
                }
            }
            "lcov" => {
                cmd.arg("lcov");
                if let Some(out_file) = target {
                    cmd.arg("-o").arg(out_file);
                }
            }
            "annotate" => {
                cmd.arg("annotate");
                if let Some(out_dir) = target {
                    cmd.arg("-d").arg(out_dir);
                }
            }
            _ => continue,
        }

        if let Some(rc) = &cov_cfg.rcfile {
            cmd.arg(format!("--rcfile={rc}"));
        }

        let label = format!("coverage {kind}");
        let Some((status, stdout_bytes, stderr_bytes)) =
            run_child_cancellable(&mut cmd, &label, &cov_prog, cancel, &abort)?
        else {
            return Err(format!("coverage {kind} aborted"));
        };
        let stdout = String::from_utf8_lossy(&stdout_bytes);
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        if is_coverage_no_data_message(&format!("{stderr} {stdout}")) {
            println!("\nWARNING: Failed to generate report: No data to report.\n");
            return Ok(true);
        }
        if matches!(kind, "markdown" | "markdown-append") && status.success() {
            let report_path = target.unwrap_or("coverage.md");
            let write_result = if kind == "markdown-append" {
                fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(root.join(report_path))
                    .and_then(|mut f| f.write_all(stdout.as_bytes()))
            } else {
                fs::write(root.join(report_path), stdout.as_bytes())
            };
            write_result
                .map_err(|e| format!("failed to write markdown report {report_path}: {e}"))?;
        } else if !stdout.trim().is_empty() {
            println!("{}", stdout.trim_end());
        }
        if !stderr.trim().is_empty() {
            eprintln!("{}", stderr.trim_end());
        }
        if !status.success() {
            if matches!(kind, "term" | "term-missing") && cov_cfg.fail_under.is_some() {
                passed_threshold = false;
            } else {
                return Err(format!("coverage {kind} failed with status {status}"));
            }
        }
    }

    // If --cov-fail-under was set without a term report, run a silent threshold check.
    if let Some(min) = &cov_cfg.fail_under {
        if !checked_fail_under {
            let mut cmd = Command::new(&cov_prog);
            cmd.args(&cov_prefix_args);
            cmd.arg("report").arg(format!("--fail-under={min}"));
            if let Some(rc) = &cov_cfg.rcfile {
                cmd.arg(format!("--rcfile={rc}"));
            }
            cmd.current_dir(root);
            cmd.env("COVERAGE_FILE", target_cov_file);
            cmd.env("PYTHONUTF8", "1");
            let Some((status, stdout_bytes, stderr_bytes)) = run_child_cancellable(
                &mut cmd,
                "coverage threshold check",
                &cov_prog,
                cancel,
                &abort,
            )?
            else {
                return Err("coverage threshold check aborted".to_string());
            };
            let stdout = String::from_utf8_lossy(&stdout_bytes);
            let stderr = String::from_utf8_lossy(&stderr_bytes);
            if is_coverage_no_data_message(&format!("{stderr} {stdout}")) {
                println!("\nWARNING: Failed to generate report: No data to report.\n");
                return Ok(true);
            }
            if !status.success() {
                if !stdout.trim().is_empty() {
                    println!("{}", stdout.trim_end());
                }
                passed_threshold = false;
            }
        }
    }

    Ok(passed_threshold)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_pytest_summary_counts_should_sum_multiple_chunks_and_strip_ansi() {
        let out = "\
============================= test session starts =============================
collected 15 items

tests/test_a.py .....s..xX.                                              [100%]

\x1b[32m=== 10 passed, 1 skipped, 1 xfailed, 1 xpassed, 2 warnings in 0.45s ===\x1b[0m
tests/test_b.py .F
=== 1 failed, 1 passed, 1 error, 3 deselected in 1.20s (0:00:01) ===
";
        let counts = parse_pytest_summary_counts(out);
        assert_eq!(counts.passed, 11);
        assert_eq!(counts.failed, 1);
        assert_eq!(counts.errors, 1);
        assert_eq!(counts.skipped, 1);
        assert_eq!(counts.xfailed, 1);
        assert_eq!(counts.xpassed, 1);
        assert_eq!(counts.deselected, 3);
        assert_eq!(
            counts.format_summary().as_deref(),
            Some("1 failed, 1 error, 11 passed, 1 skipped, 1 xfailed, 1 xpassed, 3 deselected")
        );
    }

    #[test]
    fn parse_pytest_summary_counts_should_parse_pytest9_subtests_separately() {
        let out = "=== 779 passed, 21217 subtests passed in 33.05s ===\n";
        let counts = parse_pytest_summary_counts(out);
        assert_eq!(counts.passed, 779);
        assert_eq!(counts.subtests_passed, 21217);
        assert_eq!(
            counts.format_summary().as_deref(),
            Some("779 passed, 21217 subtests passed")
        );

        let singular = parse_pytest_summary_counts("1 passed, 1 subtest passed in 0.12s\n");
        assert_eq!(singular.passed, 1);
        assert_eq!(singular.subtests_passed, 1);
        assert_eq!(
            singular.format_summary().as_deref(),
            Some("1 passed, 1 subtest passed")
        );
    }

    #[test]
    fn parse_pytest_summary_counts_should_ignore_non_summary_lines() {
        let out = "SHARD=0 ARG=tests/test_a.py\nJUNIT_COUNT=1\nno tests ran in 0.01s\n";
        let counts = parse_pytest_summary_counts(out);
        assert_eq!(counts, TestCounts::default());
        assert_eq!(counts.format_summary(), None);
    }

    #[test]
    fn parse_pytest_summary_counts_should_ignore_test_printed_summary_lines() {
        // Regression for #157: a test printing a summary-like line must not be counted
        // alongside the real final pytest summary.
        let default_out = "\
test_a.py F                                                                [100%]
================================== FAILURES ===================================
__________________________________ test_fail __________________________________
---------------------------- Captured stdout call -----------------------------
1 passed in 0.01s
=========================== short test summary info ===========================
FAILED test_a.py::test_fail - assert False
============================== 1 failed in 0.44s ==============================
";
        let counts = parse_pytest_summary_counts(default_out);
        assert_eq!(counts.failed, 1);
        assert_eq!(counts.passed, 0);

        let compact_out = "\
F                                                                        [100%]
----------------------------------- Captured stdout -----------------------------------
1 passed in 0.01s
1 failed in 0.10s
";
        let counts = parse_pytest_summary_counts(compact_out);
        assert_eq!(counts.failed, 1);
        assert_eq!(counts.passed, 0);

        // A test printing a summary-looking line as captured output followed by the real
        // banner summary must also not double-count.
        let mixed_out = "\
F                                                                        [100%]
1 passed in 0.01s
=== 2 failed in 0.50s ===
";
        let counts = parse_pytest_summary_counts(mixed_out);
        assert_eq!(counts.failed, 2);
        assert_eq!(counts.passed, 0);
    }

    #[test]
    fn merge_junit_xml_should_handle_quoted_gt_comments_cdata_and_nested_suites() {
        let doc = r#"<?xml version="1.0" encoding="utf-8"?>
<testsuites name="pytest tests">
<!-- <testsuite name="commented" tests="99" time="99.0"><testcase name="ghost"/></testsuite> -->
<testsuite name="suite>name" tests="2" errors="0" failures="0" skipped="0" time="1.5">
  <testcase classname="tests.test_a" name="test_one" time="0.5">
    <system-out><![CDATA[literal </testsuite> and <testsuite name="fake" tests="50" time="50.0">]]></system-out>
  </testcase>
  <testsuite name="nested>suite" tests="1" time="0.5">
    <testcase classname="tests.test_a" name="test_nested" time="0.5"/>
  </testsuite>
</testsuite>
<testsuite name="self>closing" tests="3" time="0.5"/>
</testsuites>"#
            .to_string();

        let merged = merge_junit_xml(&[doc]);
        assert!(
            merged.contains(
                "<testsuites name=\"fast-pytest\" tests=\"5\" errors=\"0\" failures=\"0\" skipped=\"0\" time=\"2.000\">"
            ),
            "{merged}"
        );
        assert_eq!(
            merged.matches("<testsuite name=\"nested>suite\"").count(),
            1,
            "nested suites must be preserved verbatim inside their outer suite:\n{merged}"
        );
        assert!(merged.contains("name=\"suite>name\""), "{merged}");
        assert!(merged.contains("name=\"self>closing\""), "{merged}");
        assert!(merged.contains("name=\"nested>suite\""), "{merged}");
        assert!(!merged.contains("commented"), "{merged}");
        assert_eq!(
            merged.matches("name=\"fake\"").count(),
            1,
            "CDATA content must be preserved verbatim, not treated as a suite:\n{merged}"
        );
        assert!(merged.contains("<![CDATA[literal </testsuite>"), "{merged}");
    }

    #[test]
    fn for_each_xml_attr_should_unescape_attribute_values() {
        let tag = r#"<testcase classname="a&amp;b.test_x" name="test_&lt;x&gt;&quot;&apos;&#38;&#x26;" time="0.5"/>"#;
        let mut attrs = Vec::new();
        for_each_xml_attr(tag, |name, val| {
            attrs.push((name.to_string(), val.into_owned()))
        });
        assert_eq!(
            attrs,
            vec![
                ("classname".to_string(), "a&b.test_x".to_string()),
                ("name".to_string(), "test_<x>\"'&&".to_string()),
                ("time".to_string(), "0.5".to_string()),
            ]
        );
        // Unknown/incomplete entities are preserved rather than dropped.
        assert_eq!(
            unescape_xml_attr("a&unknown;b&c&#xZZ;").as_ref(),
            "a&unknown;b&c&#xZZ;"
        );
    }
    #[test]
    fn merge_junit_xml_should_combine_suites_and_sum_totals() {
        let doc1 = r#"<?xml version="1.0" encoding="utf-8"?><testsuites name="pytest tests"><testsuite name="pytest" errors="0" failures="1" skipped="1" tests="3" time="1.250"><testcase classname="tests.test_a" name="test_1" time="0.5"/><testcase classname="tests.test_a" name="test_2" time="0.75"><failure message="boom">trace</failure></testcase></testsuite></testsuites>"#.to_string();
        let doc2 = r#"<?xml version="1.0" encoding="utf-8"?><testsuite name="pytest" errors="1" failures="0" skipped="0" tests="2" time="0.750"><testcase classname="tests.test_b" name="test_3" time="0.75"/></testsuite>"#.to_string();

        let merged = merge_junit_xml(&[doc1, doc2]);
        assert!(merged.contains(
            "<testsuites name=\"fast-pytest\" tests=\"5\" errors=\"1\" failures=\"1\" skipped=\"1\" time=\"2.000\">"
        ));
        assert!(merged.contains("classname=\"tests.test_a\""));
        assert!(merged.contains("<failure message=\"boom\">trace</failure>"));
        assert!(merged.contains("classname=\"tests.test_b\""));
        assert!(merged.ends_with("</testsuites>\n"));
    }

    #[test]
    fn extract_junitxml_arg_should_handle_equals_and_separate_forms() {
        let args = vec![
            "-q".to_string(),
            "--junitxml=reports/out.xml".to_string(),
            "--tb=short".to_string(),
        ];
        let (path, rest) = extract_junitxml_arg(&args).expect("extract junitxml");
        assert_eq!(path.as_deref(), Some("reports/out.xml"));
        assert_eq!(rest, vec!["-q", "--tb=short"]);

        let args2 = vec![
            "--junit-xml".to_string(),
            "ci.xml".to_string(),
            "-v".to_string(),
        ];
        let (path2, rest2) = extract_junitxml_arg(&args2).expect("extract junit-xml");
        assert_eq!(path2.as_deref(), Some("ci.xml"));
        assert_eq!(rest2, vec!["-v"]);
    }

    #[test]
    fn extract_junitxml_arg_should_reject_missing_empty_and_option_like_values() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        for args in [
            to_vec(&["--junitxml"]),
            to_vec(&["--junitxml", ""]),
            to_vec(&["--junitxml", "   "]),
            to_vec(&["--junitxml="]),
            to_vec(&["--junitxml", "--dry-run"]),
            to_vec(&["--junitxml", "-q"]),
            to_vec(&["--junit-xml"]),
            to_vec(&["--junit-xml", ""]),
            to_vec(&["--junit-xml="]),
            to_vec(&["--junit-xml", "--tb=short"]),
        ] {
            let err =
                extract_junitxml_arg(&args).expect_err(&format!("expected error for {args:?}"));
            assert_eq!(err, "missing value for --junitxml", "args: {args:?}");
        }
    }

    #[test]
    fn extract_coverage_config_should_strip_reports_and_fail_under_for_shards() {
        let args = vec![
            "--cov=mypkg".to_string(),
            "--cov-report=term-missing".to_string(),
            "--cov-report".to_string(),
            "xml:cov.xml".to_string(),
            "--cov-fail-under=80".to_string(),
            "--cov-precision=2".to_string(),
            "--cov-append".to_string(),
            "--no-cov-on-fail".to_string(),
            "--cov-config=.coveragerc".to_string(),
            "-q".to_string(),
        ];
        let (cfg, shard_args) = extract_coverage_config(&args);
        let cfg = cfg.expect("expected CoverageConfig");
        assert_eq!(cfg.reports, vec!["term-missing", "xml:cov.xml"]);
        assert_eq!(cfg.fail_under.as_deref(), Some("80"));
        assert!(cfg.append);
        assert_eq!(cfg.rcfile.as_deref(), Some(".coveragerc"));
        assert_eq!(cfg.precision.as_deref(), Some("2"));
        assert!(cfg.no_cov_on_fail);
        assert_eq!(
            shard_args,
            vec![
                "--cov=mypkg",
                "--cov-config=.coveragerc",
                "-q",
                "--cov-report="
            ]
        );
    }

    #[test]
    fn extract_coverage_config_should_keep_no_cov_on_fail_enabled_for_coverage() {
        let args = vec!["--cov=mypkg".to_string(), "--no-cov-on-fail".to_string()];
        let (cfg, shard_args) = extract_coverage_config(&args);
        let cfg = cfg.expect("coverage must remain enabled");
        assert!(cfg.no_cov_on_fail);
        assert_eq!(cfg.reports, vec!["term"]);
        assert_eq!(shard_args, vec!["--cov=mypkg", "--cov-report="]);
    }

    #[test]
    fn coverage_data_file_resolution_should_honor_config_precedence() {
        let temp_dir = crate::process::TempDir::create().expect("create temp dir");
        let root = temp_dir.path();
        assert_eq!(
            resolve_target_coverage_file(root, None),
            root.join(".coverage")
        );

        fs::write(root.join(".coveragerc"), "[run]\ndata_file = custom.cov\n")
            .expect("write .coveragerc");
        assert_eq!(
            resolve_target_coverage_file(root, None),
            root.join("custom.cov")
        );
        assert_eq!(
            resolve_target_coverage_file(root, Some(".coveragerc")),
            root.join("custom.cov")
        );

        fs::write(root.join("custom_rc"), "[run]\ndata_file = explicit.cov\n")
            .expect("write custom rcfile");
        assert_eq!(
            resolve_target_coverage_file(root, Some("custom_rc")),
            root.join("explicit.cov")
        );

        // COVERAGE_FILE env overrides config data_file.
        let prev = env::var_os("COVERAGE_FILE");
        env::set_var("COVERAGE_FILE", root.join("env.cov"));
        assert_eq!(
            resolve_target_coverage_file(root, Some("custom_rc")),
            root.join("env.cov")
        );
        match prev {
            Some(v) => env::set_var("COVERAGE_FILE", v),
            None => env::remove_var("COVERAGE_FILE"),
        }

        // pyproject.toml fallback when .coveragerc is absent.
        fs::remove_file(root.join(".coveragerc")).expect("remove .coveragerc");
        fs::write(
            root.join("pyproject.toml"),
            "[tool.pytest.ini_options]\ntestpaths = [\"tests\"]\n",
        )
        .expect("write unrelated pyproject");
        assert_eq!(
            resolve_target_coverage_file(root, None),
            root.join(".coverage")
        );
        fs::write(
            root.join("pyproject.toml"),
            "[tool.coverage.run]\ndata_file = \"py.cov\"\n",
        )
        .expect("write coverage pyproject");
        assert_eq!(
            resolve_target_coverage_file(root, None),
            root.join("py.cov")
        );
    }

    #[test]
    fn extract_junitxml_sources_should_strip_and_take_last_across_sources() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let sources = vec![
            to_vec(&["--junitxml=from-addopts.xml", "-q"]),
            to_vec(&["--junitxml", "from-cmd.xml"]),
            to_vec(&["-x"]),
        ];
        let (path, sanitized) = extract_junitxml_sources(&sources).expect("extract sources");
        assert_eq!(path.as_deref(), Some("from-cmd.xml"));
        assert_eq!(
            sanitized,
            vec![to_vec(&["-q"]), to_vec(&[]), to_vec(&["-x"])]
        );

        let err =
            extract_junitxml_sources(&[to_vec(&["--junitxml=ok.xml"]), to_vec(&["--junitxml"])])
                .expect_err("missing value must error");
        assert_eq!(err, "missing value for --junitxml");
    }

    #[test]
    fn extract_coverage_config_sources_should_merge_and_sanitize_all_sources() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let sources = vec![
            to_vec(&["--cov=pkg", "--cov-report=xml:cov.xml", "-q"]),
            to_vec(&["--cov-report=term-missing"]),
            to_vec(&["--cov-fail-under=90", "-n", "auto"]),
            to_vec(&["--cov-append"]),
        ];
        let (cfg, sanitized) = extract_coverage_config_sources(&sources);
        let cfg = cfg.expect("coverage config");
        assert_eq!(cfg.reports, vec!["xml:cov.xml", "term-missing"]);
        assert_eq!(cfg.fail_under.as_deref(), Some("90"));
        assert!(cfg.append);
        assert_eq!(
            sanitized,
            vec![
                to_vec(&["--cov=pkg", "-q"]),
                to_vec(&[]),
                to_vec(&["-n", "auto"]),
                to_vec(&[])
            ]
        );
    }

    #[test]
    fn extract_coverage_config_sources_should_disable_when_no_cov_present() {
        let sources = vec![
            vec![
                "--cov=pkg".to_string(),
                "--cov-report=xml:cov.xml".to_string(),
            ],
            vec!["--no-cov".to_string()],
        ];
        let (cfg, sanitized) = extract_coverage_config_sources(&sources);
        assert!(cfg.is_none());
        assert_eq!(sanitized, sources);
    }

    #[test]
    fn extract_coverage_config_should_return_none_when_no_cov_or_disabled() {
        let (cfg1, rest1) = extract_coverage_config(&["-q".to_string()]);
        assert!(cfg1.is_none());
        assert_eq!(rest1, vec!["-q"]);

        let args2 = vec!["--cov=mypkg".to_string(), "--no-cov".to_string()];
        let (cfg2, rest2) = extract_coverage_config(&args2);
        assert!(cfg2.is_none());
        assert_eq!(rest2, args2);
    }

    #[test]
    fn chunk_paths_for_cmdline_should_respect_budget_and_preserve_all_paths() {
        let owned: Vec<PathBuf> = (0..10)
            .map(|i| PathBuf::from(format!("/tmp/fast-pytest/coverage-w0-u{i:03}")))
            .collect();
        let refs: Vec<&PathBuf> = owned.iter().collect();

        // Each path is 34 chars + 3 = 37 chars; base 30 + 2 paths = 104 <= 110, 3 paths = 141 > 110.
        let chunks = chunk_paths_for_cmdline(&refs, 30, 110);
        assert_eq!(chunks.len(), 5);
        assert!(chunks.iter().all(|c| c.len() == 2));
        let flattened: Vec<&PathBuf> = chunks.into_iter().flat_map(|c| c.iter().copied()).collect();
        assert_eq!(flattened, refs);
    }

    #[test]
    fn finalize_coverage_should_chunk_combine_invocations_and_append_subsequent_chunks() {
        let temp_dir = crate::process::TempDir::create().expect("create temp dir");
        let dir = temp_dir.path();

        let log_file = dir.join("combine-calls.log");
        let stub = if cfg!(windows) {
            let script = dir.join("fake_python.cmd");
            let body = format!(
                "@echo off\r\necho %*>>\"{}\"\r\nexit /b 0\r\n",
                log_file.display()
            );
            fs::write(&script, body).expect("write fake_python.cmd");
            script
        } else {
            #[cfg(unix)]
            use std::os::unix::fs::PermissionsExt;
            let script = dir.join("fake_python.sh");
            let body = format!(
                "#!/bin/sh\necho \"$*\" >> \"{}\"\nexit 0\n",
                log_file.display()
            );
            fs::write(&script, body).expect("write fake_python.sh");
            #[cfg(unix)]
            fs::set_permissions(&script, fs::Permissions::from_mode(0o755))
                .expect("chmod fake_python.sh");
            script
        };

        let mut data_files = Vec::new();
        for i in 0..8 {
            let path = dir.join(format!("coverage-shard-{i:02}"));
            fs::write(&path, b"cov").expect("write dummy cov file");
            data_files.push(path);
        }

        let cov_cfg = CoverageConfig {
            reports: Vec::new(),
            fail_under: None,
            append: false,
            rcfile: None,
            no_cov_on_fail: false,
            precision: None,
        };
        let pytest_cmd = PytestCmd::new(&stub, vec!["-m".to_string(), "pytest".to_string()]);

        // Small budget forces multiple `coverage combine` invocations.
        let ok = finalize_coverage_with_budget(&cov_cfg, &data_files, dir, &pytest_cmd, 180)
            .expect("finalize_coverage_with_budget");
        assert!(ok);

        let log_text = fs::read_to_string(&log_file).expect("read combine-calls.log");
        let lines: Vec<&str> = log_text.lines().filter(|l| !l.trim().is_empty()).collect();
        assert!(
            lines.len() >= 2,
            "expected multiple chunked combine calls, got:\n{log_text}"
        );
        assert!(
            !lines[0].contains("--append"),
            "first chunk should not pass --append when cov_cfg.append is false: {}",
            lines[0]
        );
        for line in &lines[1..] {
            assert!(
                line.contains("--append"),
                "subsequent chunks must pass --append: {line}"
            );
        }
        for i in 0..8 {
            let marker = format!("coverage-shard-{i:02}");
            assert!(
                log_text.contains(&marker),
                "missing {marker} in combine calls:\n{log_text}"
            );
        }
    }

    #[test]
    fn build_coverage_cmd_should_reuse_python_resolver_and_fallback_to_coverage() {
        let py_cmd = PytestCmd::new(
            "/venv/bin/python",
            vec!["-m".to_string(), "pytest".to_string(), "-q".to_string()],
        );
        assert_eq!(
            build_coverage_cmd(&py_cmd),
            (
                PathBuf::from("/venv/bin/python"),
                vec!["-m".to_string(), "coverage".to_string()],
            )
        );

        let uv_cmd = PytestCmd::new(
            "uv",
            vec![
                "run".to_string(),
                "--no-sync".to_string(),
                "pytest".to_string(),
            ],
        );
        assert_eq!(
            build_coverage_cmd(&uv_cmd),
            (
                PathBuf::from("uv"),
                vec![
                    "run".to_string(),
                    "--no-sync".to_string(),
                    "python".to_string(),
                    "-m".to_string(),
                    "coverage".to_string(),
                ],
            )
        );

        let wrapper_cmd = PytestCmd::new("/custom/my-pytest-wrapper", vec![]);
        assert_eq!(
            build_coverage_cmd(&wrapper_cmd),
            (PathBuf::from("coverage"), Vec::new())
        );
    }

    #[test]
    fn build_coverage_cmd_should_not_duplicate_python_for_uv_run_python_module_pytest() {
        let uv_no_sync = PytestCmd::new(
            "uv",
            vec![
                "run".to_string(),
                "--no-sync".to_string(),
                "python".to_string(),
                "-m".to_string(),
                "pytest".to_string(),
            ],
        );
        assert_eq!(
            build_coverage_cmd(&uv_no_sync),
            (
                PathBuf::from("uv"),
                vec![
                    "run".to_string(),
                    "--no-sync".to_string(),
                    "python".to_string(),
                    "-m".to_string(),
                    "coverage".to_string(),
                ],
            )
        );

        let uv_with_extra = PytestCmd::new(
            "uv",
            vec![
                "run".to_string(),
                "python".to_string(),
                "-m".to_string(),
                "pytest".to_string(),
                "-q".to_string(),
            ],
        );
        assert_eq!(
            build_coverage_cmd(&uv_with_extra),
            (
                PathBuf::from("uv"),
                vec![
                    "run".to_string(),
                    "python".to_string(),
                    "-m".to_string(),
                    "coverage".to_string(),
                ],
            )
        );
    }

    #[test]
    fn encode_coverage_payload_should_escape_paths_and_serialize_all_fields() {
        let p1 = PathBuf::from(r"C:\tmp\cov-0");
        let p2 = PathBuf::from(r#"C:\tmp\cov "1""#);
        let refs = [&p1, &p2];
        let cfg = CoverageConfig {
            reports: vec![
                "term-missing:skip-covered".to_string(),
                "xml:reports/cov.xml".to_string(),
                "html".to_string(),
            ],
            fail_under: Some("80".to_string()),
            append: true,
            rcfile: Some("pyproject.toml".to_string()),
            no_cov_on_fail: false,
            precision: Some("2".to_string()),
        };

        let json = encode_coverage_payload(&cfg, &refs);
        assert!(json.contains(r#""data_files":["C:\\tmp\\cov-0","C:\\tmp\\cov \"1\""]"#));
        assert!(json.contains(r#""append":true"#));
        assert!(json.contains(r#""rcfile":"pyproject.toml""#));
        assert!(json.contains(r#""fail_under":"80""#));
        assert!(json.contains(r#""precision":"2""#));
        assert!(json.contains(r#"{"kind":"term-missing","target":"skip-covered"}"#));
        assert!(json.contains(r#"{"kind":"xml","target":"reports/cov.xml"}"#));
        assert!(json.contains(r#"{"kind":"html","target":null}"#));
    }

    #[test]
    fn finalize_coverage_single_process_should_combine_render_all_reports_and_check_fail_under() {
        let python = if Command::new("python").arg("--version").output().is_ok() {
            "python"
        } else if Command::new("python3").arg("--version").output().is_ok() {
            "python3"
        } else {
            eprintln!("skipping python single-process coverage test: python not found");
            return;
        };

        let dir = crate::process::TempDir::create().expect("create temp dir");
        let pkg_dir = dir.path().join("coverage");
        fs::create_dir_all(&pkg_dir).expect("create fake coverage pkg");
        let log_path = dir.path().join("calls.json");

        fs::write(
            pkg_dir.join("results.py"),
            "def should_fail_under(total, fail_under, precision):\n    return round(total, precision) < fail_under\n",
        )
        .expect("write fake results.py");
        fs::write(
            pkg_dir.join("__init__.py"),
            r#"import json, os, types

class Coverage:
    def __init__(self, data_file=None, config_file=True):
        self.data_file = data_file or ".coverage"
        self.config_file = config_file
        cfg_fail_under = float(os.environ.get("FAKE_COV_CONFIG_FAIL_UNDER", "0"))
        self.config = types.SimpleNamespace(precision=1, fail_under=cfg_fail_under, data_file=self.data_file)
        self.calls = []
        self._total = float(os.environ.get("FAKE_COV_TOTAL", "85.0"))

    def _record(self, name, **kwargs):
        self.calls.append({"op": name, **kwargs})
        with open(os.environ["FAKE_COV_LOG"], "w", encoding="utf-8") as fh:
            json.dump({"data_file": self.data_file, "config_file": self.config_file, "calls": self.calls}, fh)

    def load(self):
        self._record("load")

    def combine(self, data_paths=None, strict=False, keep=False):
        if os.environ.get("FAKE_COV_COMBINE_FAIL") == "1":
            raise RuntimeError("boom combine")
        self._record("combine", data_paths=list(data_paths or []), strict=strict, keep=keep)

    def save(self):
        self._record("save")

    def report(self, file=None, show_missing=False, skip_covered=False, precision=None, output_format=None):
        self._record(
            "report",
            show_missing=show_missing,
            skip_covered=skip_covered,
            precision=precision,
            output_format=output_format,
        )
        if file is not None:
            if output_format == "markdown":
                file.write("| Name | Stmts | Miss | Cover |\n")
            else:
                file.write(f"TOTAL {self._total:.1f}%\n")
        return self._total

    def xml_report(self, outfile=None):
        self._record("xml_report", outfile=outfile)
        return self._total

    def html_report(self, directory=None, precision=None):
        self._record("html_report", directory=directory, precision=precision)
        return self._total

    def json_report(self, outfile=None):
        self._record("json_report", outfile=outfile)
        return self._total

    def lcov_report(self, outfile=None):
        self._record("lcov_report", outfile=outfile)
        return self._total

    def annotate(self, directory=None):
        self._record("annotate", directory=directory)
"#,
        )
        .expect("write fake coverage/__init__.py");

        let d0 = dir.path().join("cov-0");
        let d1 = dir.path().join("cov-1");
        fs::write(&d0, b"0").expect("write cov-0");
        fs::write(&d1, b"1").expect("write cov-1");
        let target = dir.path().join(".coverage");
        fs::write(&target, b"existing").expect("write existing .coverage");

        // Run directly via python with PYTHONPATH pointing to our fake package.
        let prev_pythonpath = env::var_os("PYTHONPATH");
        let prev_log = env::var_os("FAKE_COV_LOG");
        let prev_total = env::var_os("FAKE_COV_TOTAL");
        let prev_fail = env::var_os("FAKE_COV_COMBINE_FAIL");
        let prev_cfg_fail_under = env::var_os("FAKE_COV_CONFIG_FAIL_UNDER");

        env::set_var("PYTHONPATH", dir.path());
        env::set_var("FAKE_COV_LOG", &log_path);
        env::set_var("FAKE_COV_TOTAL", "85.0");
        env::remove_var("FAKE_COV_COMBINE_FAIL");
        env::remove_var("FAKE_COV_CONFIG_FAIL_UNDER");

        let py_cmd = PythonWorkerCmd {
            program: PathBuf::from(python),
            prefix_args: Vec::new(),
            extra_pytest_args: Vec::new(),
        };
        let cfg = CoverageConfig {
            reports: vec![
                "term-missing:skip-covered".to_string(),
                "xml:reports/cov.xml".to_string(),
                "html:htmlcov".to_string(),
                "json:cov.json".to_string(),
                "lcov:cov.lcov".to_string(),
                "annotate:ann".to_string(),
            ],
            fail_under: Some("80".to_string()),
            append: true,
            rcfile: Some("pyproject.toml".to_string()),
            no_cov_on_fail: false,
            precision: Some("2".to_string()),
        };

        let cancel = AtomicBool::new(false);
        let ok = finalize_coverage_single_process(
            &py_cmd,
            &cfg,
            &[&d0, &d1],
            dir.path(),
            dir.path(),
            &cancel,
        )
        .expect("single-process coverage pass");
        assert!(ok);

        let log_json = fs::read_to_string(&log_path).expect("read fake coverage log");
        let ops: Vec<&str> = log_json
            .split("\"op\": \"")
            .skip(1)
            .filter_map(|part| part.split('"').next())
            .collect();
        assert_eq!(
            ops,
            vec![
                "load",
                "combine",
                "save",
                "report",
                "xml_report",
                "html_report",
                "json_report",
                "lcov_report",
                "annotate",
            ]
        );
        assert!(log_json.contains("\"config_file\": \"pyproject.toml\""));
        assert!(log_json.contains("\"show_missing\": true"));
        assert!(log_json.contains("\"skip_covered\": true"));
        assert!(log_json.contains("\"outfile\": \"reports/cov.xml\""));
        assert!(log_json.contains("\"directory\": \"htmlcov\""));
        assert!(log_json.contains("\"outfile\": \"cov.json\""));
        assert!(log_json.contains("\"outfile\": \"cov.lcov\""));
        assert!(log_json.contains("\"directory\": \"ann\""));

        // Verify silent fail-under check (no term report) returns Ok(false).
        env::set_var("FAKE_COV_TOTAL", "50.0");
        let silent_cfg = CoverageConfig {
            reports: vec!["xml:reports/cov.xml".to_string()],
            fail_under: Some("80".to_string()),
            append: false,
            rcfile: None,
            no_cov_on_fail: false,
            precision: None,
        };
        let threshold_ok = finalize_coverage_single_process(
            &py_cmd,
            &silent_cfg,
            &[&d0],
            dir.path(),
            dir.path(),
            &cancel,
        )
        .expect("silent fail-under check should return Ok(false)");
        assert!(!threshold_ok);

        // Verify fail_under from coverage config file is honored when CLI flag is omitted.
        env::set_var("FAKE_COV_CONFIG_FAIL_UNDER", "80.0");
        let config_threshold_cfg = CoverageConfig {
            reports: vec!["xml:reports/cov.xml".to_string()],
            fail_under: None,
            append: false,
            rcfile: None,
            no_cov_on_fail: false,
            precision: None,
        };
        let config_threshold_ok = finalize_coverage_single_process(
            &py_cmd,
            &config_threshold_cfg,
            &[&d0],
            dir.path(),
            dir.path(),
            &cancel,
        )
        .expect("config fail_under check should return Ok(false)");
        assert!(!config_threshold_ok);
        env::remove_var("FAKE_COV_CONFIG_FAIL_UNDER");

        // Verify combine errors propagate as Err.
        env::set_var("FAKE_COV_COMBINE_FAIL", "1");
        let err = finalize_coverage_single_process(
            &py_cmd,
            &silent_cfg,
            &[&d0],
            dir.path(),
            dir.path(),
            &cancel,
        )
        .expect_err("combine failure should return Err");
        assert!(err.contains("boom combine"), "unexpected error: {err}");

        // Verify cancellation returns interrupted error without spawning.
        let cancelled = AtomicBool::new(true);
        let cancel_err = finalize_coverage_single_process(
            &py_cmd,
            &silent_cfg,
            &[&d0],
            dir.path(),
            dir.path(),
            &cancelled,
        )
        .expect_err("cancelled coverage finalizer should return Err");
        assert!(
            cancel_err.contains("interrupted"),
            "unexpected error: {cancel_err}"
        );

        match prev_pythonpath {
            Some(v) => env::set_var("PYTHONPATH", v),
            None => env::remove_var("PYTHONPATH"),
        }
        match prev_log {
            Some(v) => env::set_var("FAKE_COV_LOG", v),
            None => env::remove_var("FAKE_COV_LOG"),
        }
        match prev_total {
            Some(v) => env::set_var("FAKE_COV_TOTAL", v),
            None => env::remove_var("FAKE_COV_TOTAL"),
        }
        match prev_fail {
            Some(v) => env::set_var("FAKE_COV_COMBINE_FAIL", v),
            None => env::remove_var("FAKE_COV_COMBINE_FAIL"),
        }
        match prev_cfg_fail_under {
            Some(v) => env::set_var("FAKE_COV_CONFIG_FAIL_UNDER", v),
            None => env::remove_var("FAKE_COV_CONFIG_FAIL_UNDER"),
        }
    }
}
