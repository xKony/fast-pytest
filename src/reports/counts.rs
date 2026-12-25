use std::borrow::Cow;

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
}
