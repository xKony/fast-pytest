use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::runner::{PytestCmd, MAX_CMDLINE_LEN};
use crate::worker::resolve_python_worker_cmd;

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
}

impl TestCounts {
    pub fn merge(&mut self, other: &TestCounts) {
        self.passed += other.passed;
        self.failed += other.failed;
        self.errors += other.errors;
        self.skipped += other.skipped;
        self.xfailed += other.xfailed;
        self.xpassed += other.xpassed;
        self.deselected += other.deselected;
        self.rerun += other.rerun;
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
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(", "))
        }
    }
}

/// Strip ANSI escape sequences (CSI `\x1b[...m`) from a line.
fn strip_ansi(input: &str) -> String {
    if !input.contains('\x1b') {
        return input.to_string();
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
    out
}

/// Parse pytest summary lines from shard stdout (handling multi-chunk outputs and ANSI colors).
///
/// Recognizes lines such as:
/// - `12 passed in 0.45s`
/// - `=== 1 failed, 5 passed, 2 skipped, 1 warning in 1.23s ===`
/// - `=== 2 errors in 0.10s (0:00:00) ===`
pub fn parse_pytest_summary_counts(stdout: &str) -> TestCounts {
    let mut totals = TestCounts::default();

    for raw_line in stdout.lines() {
        let clean = strip_ansi(raw_line);
        let trimmed = clean.trim().trim_matches('=').trim();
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
            let (Some(num_str), Some(label), None) = (parts.next(), parts.next(), parts.next())
            else {
                all_valid = false;
                break;
            };
            let Ok(n) = num_str.parse::<usize>() else {
                all_valid = false;
                break;
            };
            match label {
                "passed" => {
                    line_counts.passed += n;
                    matched_any = true;
                }
                "failed" => {
                    line_counts.failed += n;
                    matched_any = true;
                }
                "error" | "errors" => {
                    line_counts.errors += n;
                    matched_any = true;
                }
                "skipped" => {
                    line_counts.skipped += n;
                    matched_any = true;
                }
                "xfailed" => {
                    line_counts.xfailed += n;
                    matched_any = true;
                }
                "xpassed" => {
                    line_counts.xpassed += n;
                    matched_any = true;
                }
                "deselected" => {
                    line_counts.deselected += n;
                    matched_any = true;
                }
                "rerun" => {
                    line_counts.rerun += n;
                    matched_any = true;
                }
                "warning" | "warnings" | "subtests" => {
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
pub fn extract_junitxml_arg(extra_args: &[String]) -> (Option<String>, Vec<String>) {
    let mut extracted = None;
    let mut remaining = Vec::with_capacity(extra_args.len());
    let mut iter = extra_args.iter();

    while let Some(arg) = iter.next() {
        if let Some(val) = arg
            .strip_prefix("--junitxml=")
            .or_else(|| arg.strip_prefix("--junit-xml="))
        {
            if !val.trim().is_empty() {
                extracted = Some(val.to_string());
            }
        } else if matches!(arg.as_str(), "--junitxml" | "--junit-xml") {
            if let Some(val) = iter.next() {
                if !val.trim().is_empty() {
                    extracted = Some(val.clone());
                }
            }
        } else {
            remaining.push(arg.clone());
        }
    }

    (extracted, remaining)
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
            if let Some(open_end) = suite.find('>') {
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

    let mut out = String::from("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n");
    out.push_str(&format!(
        "<testsuites name=\"fast-pytest\" tests=\"{total_tests}\" errors=\"{total_errors}\" failures=\"{total_failures}\" skipped=\"{total_skipped}\" time=\"{total_time:.3}\">\n"
    ));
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

fn extract_testsuite_elements(doc: &str) -> Vec<&str> {
    let mut elements = Vec::new();
    let mut cursor = doc;

    while let Some(start) = find_testsuite_open(cursor) {
        let from_open = &cursor[start..];
        let Some(tag_end) = from_open.find('>') else {
            break;
        };
        let is_self_closing = from_open[..tag_end].trim_end().ends_with('/');
        if is_self_closing {
            elements.push(&from_open[..=tag_end]);
            cursor = &from_open[tag_end + 1..];
        } else if let Some(close_idx) = from_open.find("</testsuite>") {
            let end = close_idx + "</testsuite>".len();
            elements.push(&from_open[..end]);
            cursor = &from_open[end..];
        } else {
            break;
        }
    }

    elements
}

fn find_testsuite_open(s: &str) -> Option<usize> {
    const NEEDLE: &str = "<testsuite";
    let mut offset = 0;
    while let Some(rel) = s[offset..].find(NEEDLE) {
        let idx = offset + rel;
        let after = idx + NEEDLE.len();
        let next_byte = s.as_bytes().get(after).copied();
        if matches!(next_byte, Some(b' ' | b'\t' | b'\r' | b'\n' | b'>' | b'/')) {
            return Some(idx);
        }
        offset = after;
    }
    None
}

pub(crate) fn extract_xml_attr<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    let bytes = tag.as_bytes();
    let mut offset = 0;
    while let Some(rel) = tag[offset..].find(attr) {
        let idx = offset + rel;
        let after = idx + attr.len();
        if idx > 0 && bytes[idx - 1].is_ascii_whitespace() && tag[after..].starts_with("=\"") {
            let val_start = after + 2;
            let rest = &tag[val_start..];
            let end = rest.find('"')?;
            return Some(&rest[..end]);
        }
        offset = idx + 1;
    }
    None
}

fn parse_xml_u64_attr(tag: &str, attr: &str) -> Option<u64> {
    extract_xml_attr(tag, attr)?.parse::<u64>().ok()
}

fn parse_xml_f64_attr(tag: &str, attr: &str) -> Option<f64> {
    let v = extract_xml_attr(tag, attr)?.parse::<f64>().ok()?;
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
}

/// Inspect `extra_args` for `pytest-cov` flags (`--cov`, `--cov=...`).
///
/// When coverage is active (and `--no-cov` is not present):
/// - Strips `--cov-report` and `--cov-fail-under` from per-shard arguments so parallel
///   workers don't overwrite report files (`coverage.xml`, `htmlcov/`) or fail on partial
///   shard coverage.
/// - Injects `--cov-report=` into per-shard arguments so `pytest-cov` only records its
///   isolated `COVERAGE_FILE` data.
/// - Returns a `CoverageConfig` describing how to combine and report after all shards finish.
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
        } else if arg == "--cov-append" {
            append = true;
            // Don't pass --cov-append to shards since each shard writes to its own temp file.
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
        }),
        shard_args,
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
fn chunk_paths_for_cmdline<'a>(
    paths: &'a [&'a PathBuf],
    base_len: usize,
    max_cmdline_len: usize,
) -> Vec<&'a [&'a PathBuf]> {
    if paths.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut start = 0;
    let mut current_len = base_len;

    for (idx, path) in paths.iter().enumerate() {
        let arg_cost = path.as_os_str().len() + 3;
        if idx > start && current_len + arg_cost > max_cmdline_len {
            chunks.push(&paths[start..idx]);
            start = idx;
            current_len = base_len + arg_cost;
        } else {
            current_len += arg_cost;
        }
    }
    chunks.push(&paths[start..]);
    chunks
}

/// Combine isolated per-shard coverage files into the target `.coverage` file and render
/// any requested `--cov-report` outputs.
///
/// Returns `Ok(true)` if coverage succeeded (and met `--cov-fail-under` if set), or
/// `Ok(false)` if `--cov-fail-under` failed.
pub fn finalize_coverage(
    cov_cfg: &CoverageConfig,
    data_files: &[PathBuf],
    root: &Path,
    pytest_cmd: &PytestCmd,
) -> Result<bool, String> {
    finalize_coverage_with_budget(cov_cfg, data_files, root, pytest_cmd, MAX_CMDLINE_LEN)
}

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

    let (cov_prog, cov_prefix_args) = build_coverage_cmd(pytest_cmd);
    let target_cov_file = env::var("COVERAGE_FILE")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join(".coverage"));

    // 1. Combine shard coverage files into the target coverage file, chunking invocations
    //    within `max_cmdline_len` so large suites never exceed OS command-line limits.
    let base_len = cov_prog.as_os_str().len()
        + cov_prefix_args.iter().map(|a| a.len() + 3).sum::<usize>()
        + " combine --append ".len()
        + cov_cfg
            .rcfile
            .as_ref()
            .map_or(0, |rc| "--rcfile=".len() + rc.len() + 3);
    let chunks = chunk_paths_for_cmdline(&existing, base_len, max_cmdline_len);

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
        combine.env("COVERAGE_FILE", &target_cov_file);
        combine.env("PYTHONUTF8", "1");

        let combine_out = combine.output().map_err(|e| {
            format!(
                "failed to run coverage combine via `{}`: {e}",
                cov_prog.display()
            )
        })?;
        if !combine_out.status.success() {
            let stderr = String::from_utf8_lossy(&combine_out.stderr);
            let stdout = String::from_utf8_lossy(&combine_out.stdout);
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
        cmd.env("COVERAGE_FILE", &target_cov_file);
        cmd.env("PYTHONUTF8", "1");

        match kind {
            "term" => {
                cmd.arg("report");
                if let Some(t) = target {
                    if t == "skip-covered" {
                        cmd.arg("--skip-covered");
                    }
                }
                if let Some(min) = &cov_cfg.fail_under {
                    cmd.arg(format!("--fail-under={min}"));
                    checked_fail_under = true;
                }
            }
            "term-missing" => {
                cmd.arg("report").arg("-m");
                if let Some(t) = target {
                    if t == "skip-covered" {
                        cmd.arg("--skip-covered");
                    }
                }
                if let Some(min) = &cov_cfg.fail_under {
                    cmd.arg(format!("--fail-under={min}"));
                    checked_fail_under = true;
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

        let output = cmd
            .output()
            .map_err(|e| format!("failed to run coverage {kind}: {e}"))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        if !stdout.trim().is_empty() {
            println!("{}", stdout.trim_end());
        }
        if !stderr.trim().is_empty() {
            eprintln!("{}", stderr.trim_end());
        }
        if !output.status.success() {
            if matches!(kind, "term" | "term-missing") && cov_cfg.fail_under.is_some() {
                passed_threshold = false;
            } else {
                return Err(format!(
                    "coverage {kind} failed with status {}",
                    output.status
                ));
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
            cmd.env("COVERAGE_FILE", &target_cov_file);
            cmd.env("PYTHONUTF8", "1");
            let output = cmd
                .output()
                .map_err(|e| format!("failed to check coverage threshold: {e}"))?;
            if !output.status.success() {
                let stdout = String::from_utf8_lossy(&output.stdout);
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
    fn parse_pytest_summary_counts_should_ignore_non_summary_lines() {
        let out = "SHARD=0 ARG=tests/test_a.py\nJUNIT_COUNT=1\nno tests ran in 0.01s\n";
        let counts = parse_pytest_summary_counts(out);
        assert_eq!(counts, TestCounts::default());
        assert_eq!(counts.format_summary(), None);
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
        let (path, rest) = extract_junitxml_arg(&args);
        assert_eq!(path.as_deref(), Some("reports/out.xml"));
        assert_eq!(rest, vec!["-q", "--tb=short"]);

        let args2 = vec![
            "--junit-xml".to_string(),
            "ci.xml".to_string(),
            "-v".to_string(),
        ];
        let (path2, rest2) = extract_junitxml_arg(&args2);
        assert_eq!(path2.as_deref(), Some("ci.xml"));
        assert_eq!(rest2, vec!["-v"]);
    }

    #[test]
    fn extract_coverage_config_should_strip_reports_and_fail_under_for_shards() {
        let args = vec![
            "--cov=mypkg".to_string(),
            "--cov-report=term-missing".to_string(),
            "--cov-report".to_string(),
            "xml:cov.xml".to_string(),
            "--cov-fail-under=80".to_string(),
            "--cov-append".to_string(),
            "--cov-config=.coveragerc".to_string(),
            "-q".to_string(),
        ];
        let (cfg, shard_args) = extract_coverage_config(&args);
        let cfg = cfg.expect("expected CoverageConfig");
        assert_eq!(cfg.reports, vec!["term-missing", "xml:cov.xml"]);
        assert_eq!(cfg.fail_under.as_deref(), Some("80"));
        assert!(cfg.append);
        assert_eq!(cfg.rcfile.as_deref(), Some(".coveragerc"));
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
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "fast-pytest-cov-chunk-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");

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
        };
        let pytest_cmd = PytestCmd::new(&stub, vec!["-m".to_string(), "pytest".to_string()]);

        // Small budget forces multiple `coverage combine` invocations.
        let ok = finalize_coverage_with_budget(&cov_cfg, &data_files, &dir, &pytest_cmd, 180)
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

        let _ = fs::remove_dir_all(&dir);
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
}
