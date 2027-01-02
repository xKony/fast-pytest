//! Conservative static file pre-filtering for simple positive `-k` expressions (#186).
//!
//! Only narrows candidate files when we can prove a file cannot match any `-k` term:
//! falls back to full collection for `not`/`and` expressions, inspection or coverage
//! modes, dynamic `conftest.py` hooks, inherited external test classes, star imports,
//! imported `test_*`/`Test*` symbols, module-level metaprogramming, or dynamic/external
//! `parametrize` arguments.

use std::collections::HashSet;
use std::path::Path;

use crate::imports::for_each_logical_code_line;
use crate::pytest_config::scan_pytest_short_flags;

use super::{map_maybe_parallel, read_python_source, TestFile, PARALLEL_READ_THRESHOLD};

/// Extract simple positive OR-separated `-k` filter terms (lowercased ASCII) across
/// pytest argument sources in evaluation order.
///
/// Returns `None` if no `-k` flag is active, if any source enables inspection/coverage/
/// `--pyargs` modes, or if the `-k` expression uses `not`, `and`, or non-trivial syntax.
pub fn extract_simple_k_terms(sources: &[&[String]]) -> Option<Vec<String>> {
    let mut last_k_expr: Option<&str> = None;

    for args in sources {
        let mut iter = args.iter();
        while let Some(arg) = iter.next() {
            let s = arg.as_str();
            if s == "--" {
                break;
            }
            if s == "-o" || s == "--override-ini" {
                iter.next();
                continue;
            }
            if is_k_prefilter_blocking_flag(s) {
                return None;
            }
            if s == "-k" {
                let next = iter.next()?;
                last_k_expr = Some(next.as_str());
                continue;
            }
            if let Some(expr) = s.strip_prefix("-k") {
                if !expr.is_empty() {
                    last_k_expr = Some(expr);
                    continue;
                }
            }
            if s.starts_with('-') && !s.starts_with("--") && s.len() > 2 {
                if let Some(expr) = extract_bundled_short_k(s, &mut iter) {
                    last_k_expr = Some(expr);
                    continue;
                }
            }
            let scan = scan_pytest_short_flags(s);
            if scan.has_inspection {
                return None;
            }
            if scan.consumes_next {
                iter.next();
            }
        }
    }

    parse_simple_positive_k_terms(last_k_expr?)
}

fn is_k_prefilter_blocking_flag(s: &str) -> bool {
    matches!(
        s,
        "-h" | "--help"
            | "-V"
            | "--version"
            | "--collect-only"
            | "--co"
            | "--setup-only"
            | "--setup-plan"
            | "--fixtures"
            | "--funcargs"
            | "--fixtures-per-test"
            | "--markers"
            | "--cache-show"
            | "--pyargs"
            | "--cov"
            | "--doctest-modules"
    ) || s.starts_with("--cov=")
        || s.starts_with("--cache-show=")
}

fn extract_bundled_short_k<'a>(
    flag: &'a str,
    iter: &mut std::slice::Iter<'a, String>,
) -> Option<&'a str> {
    let bytes = flag.as_bytes();
    let mut i = 1usize;
    while i < bytes.len() {
        let ch = bytes[i];
        match ch {
            b'k' => {
                let rest = &flag[i + 1..];
                return if rest.is_empty() {
                    iter.next().map(String::as_str)
                } else {
                    Some(rest)
                };
            }
            // Other value-taking short options consume the rest of the token.
            b'm' | b'o' | b'c' | b'p' | b'W' | b'r' | b'n' => return None,
            _ => i += 1,
        }
    }
    None
}

fn strip_balanced_outer_parens(mut s: &str) -> &str {
    loop {
        let trimmed = s.trim();
        if !(trimmed.starts_with('(') && trimmed.ends_with(')')) {
            return trimmed;
        }
        let inner = &trimmed[1..trimmed.len() - 1];
        let mut depth = 0i32;
        let mut balanced = true;
        for b in inner.bytes() {
            match b {
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth < 0 {
                        balanced = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if balanced && depth == 0 {
            s = inner;
        } else {
            return trimmed;
        }
    }
}

/// Parse strictly positive simple identifier / `or`-disjunction `-k` expressions.
fn parse_simple_positive_k_terms(expr: &str) -> Option<Vec<String>> {
    let trimmed = strip_balanced_outer_parens(expr);
    if trimmed.is_empty() {
        return None;
    }

    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if tokens.is_empty() {
        return None;
    }

    // Tokens must alternate: <term> ("or" <term>)*
    let mut terms = Vec::new();
    for (idx, &tok) in tokens.iter().enumerate() {
        if idx % 2 == 1 {
            if tok != "or" {
                return None;
            }
            continue;
        }
        let clean = strip_balanced_outer_parens(tok);
        if clean.len() < 2
            || matches!(clean, "not" | "and" | "or")
            || !clean
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        {
            return None;
        }
        terms.push(clean.to_ascii_lowercase());
    }
    if tokens.len().is_multiple_of(2) || terms.is_empty() {
        return None;
    }
    Some(terms)
}

/// Conservatively filter `tests` to files that may match `terms` (lowercased ASCII `-k`
/// terms), returning `(kept_tests, skipped_count)`.
pub fn filter_tests_by_k_terms(
    root: &Path,
    tests: Vec<TestFile>,
    terms: &[String],
) -> (Vec<TestFile>, usize) {
    if tests.is_empty() || terms.is_empty() {
        return (tests, 0);
    }
    if any_ancestor_conftest_blocks_k_prefilter(root, &tests) {
        return (tests, 0);
    }

    let keep_flags = map_maybe_parallel(&tests, PARALLEL_READ_THRESHOLD, |test| {
        test_file_may_match_k_terms(root, test, terms)
    });

    let total = tests.len();
    let kept: Vec<TestFile> = tests
        .into_iter()
        .zip(keep_flags)
        .filter_map(|(test, keep)| keep.then_some(test))
        .collect();
    let skipped = total - kept.len();
    (kept, skipped)
}

fn any_ancestor_conftest_blocks_k_prefilter(root: &Path, tests: &[TestFile]) -> bool {
    let mut checked_dirs: HashSet<String> = HashSet::new();
    for test in tests {
        let mut dir = test.key.as_str();
        loop {
            let parent = match dir.rfind('/') {
                Some(idx) => &dir[..idx],
                None => "",
            };
            if checked_dirs.insert(parent.to_string()) {
                let conftest_path = if parent.is_empty() {
                    root.join("conftest.py")
                } else {
                    root.join(parent).join("conftest.py")
                };
                if conftest_path.is_file() {
                    match read_python_source(&conftest_path) {
                        Ok(src) => {
                            if conftest_source_blocks_k_prefilter(&src) {
                                return true;
                            }
                        }
                        Err(_) => return true,
                    }
                }
            }
            if parent.is_empty() {
                break;
            }
            dir = parent;
        }
    }
    false
}

fn conftest_source_blocks_k_prefilter(src: &str) -> bool {
    src.contains("pytest_generate_tests")
        || src.contains("pytest_collection_modifyitems")
        || src.contains("pytest_pycollect_makeitem")
        || src.contains("pytest_collect_file")
        || src.contains("pytest_itemcollected")
        || src.contains("add_marker")
        || src.contains(" import *")
}

fn test_file_may_match_k_terms(root: &Path, test: &TestFile, terms: &[String]) -> bool {
    let key_lower = test.key.to_ascii_lowercase();
    if terms.iter().any(|term| key_lower.contains(term.as_str())) {
        return true;
    }

    let Ok(source) = read_python_source(&root.join(&test.key)) else {
        return true;
    };
    let source_lower = source.to_ascii_lowercase();
    if terms
        .iter()
        .any(|term| source_lower.contains(term.as_str()))
    {
        return true;
    }

    source_has_conservative_k_bailout(&source)
}

/// Return `true` when `source` contains constructs that could expose test names, class
/// names, markers, or parametrize IDs not spelled literally in `source`.
fn source_has_conservative_k_bailout(source: &str) -> bool {
    if source.contains("pytest_generate_tests") || source.contains("pytest_pycollect_makeitem") {
        return true;
    }

    let mut locally_defined_classes: HashSet<String> = HashSet::new();
    let mut external_test_bases: Vec<String> = Vec::new();
    let mut bailout = false;

    for_each_logical_code_line(source, |line| {
        if bailout {
            return;
        }
        let indent = line
            .bytes()
            .take_while(|b| matches!(b, b' ' | b'\t'))
            .count();
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return;
        }

        // Star imports or importing `test_*` / `Test*` / `pytestmark` symbols from another module.
        if trimmed.starts_with("from ") {
            if let Some((_, imported)) = trimmed.split_once(" import ") {
                let imported = imported.trim().trim_matches(|c| c == '(' || c == ')');
                for part in imported.split(',') {
                    let sym = part.split(" as ").last().unwrap_or(part).trim();
                    if sym == "*"
                        || sym.starts_with("test_")
                        || sym.starts_with("Test")
                        || sym == "pytestmark"
                    {
                        bailout = true;
                        return;
                    }
                }
            }
        }

        // Module-level dynamic generation or external `pytestmark` binding.
        if indent == 0 {
            if trimmed.starts_with("exec(")
                || trimmed.starts_with("eval(")
                || trimmed.starts_with("setattr(")
                || trimmed.contains("globals()[")
                || trimmed.contains("globals().")
            {
                bailout = true;
                return;
            }
            if let Some(rhs) = trimmed
                .strip_prefix("pytestmark")
                .map(str::trim_start)
                .and_then(|r| r.strip_prefix('='))
            {
                let rhs = rhs.trim();
                if !rhs.starts_with("pytest.mark.")
                    && !rhs.starts_with("mark.")
                    && !rhs.starts_with('[')
                    && !rhs.starts_with('(')
                {
                    bailout = true;
                    return;
                }
            }
        }

        // Check class declarations for inherited test classes.
        if let Some(rest) = trimmed.strip_prefix("class ") {
            let name_end = rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(rest.len());
            let class_name = &rest[..name_end];
            if !class_name.is_empty() {
                locally_defined_classes.insert(class_name.to_string());
                let after_name = rest[name_end..].trim_start();
                if let Some(bases_inner) = after_name
                    .strip_prefix('(')
                    .and_then(|r| r.split_once(')').map(|(inner, _)| inner))
                {
                    let is_test_cls_name = class_name.starts_with("Test");
                    for raw_base in bases_inner.split(',') {
                        let base = raw_base.trim();
                        if base.is_empty() || base.contains('=') {
                            continue;
                        }
                        if matches!(base, "object" | "unittest.TestCase" | "TestCase") {
                            continue;
                        }
                        if is_test_cls_name || base.contains("Test") || base.contains("Case") {
                            external_test_bases.push(base.to_string());
                        }
                    }
                }
            }
        }

        // Check `parametrize(...)` calls for dynamic `ids=` or non-literal argvalues.
        if trimmed.contains("parametrize(") && parametrize_call_may_hide_ids(trimmed) {
            bailout = true;
        }
    });

    if bailout {
        return true;
    }

    // Keep if any test class inherits from a base not defined in this same file.
    external_test_bases
        .iter()
        .any(|base| !locally_defined_classes.contains(base))
}

/// Conservatively return `true` if a `parametrize(...)` line uses `ids=` or passes a
/// non-literal `argvalues` expression (e.g., an imported list or function call) whose
/// runtime parameter IDs might match `-k` without appearing in this file.
fn parametrize_call_may_hide_ids(line: &str) -> bool {
    let Some(pos) = line.find("parametrize(") else {
        return false;
    };
    let after = &line[pos + "parametrize(".len()..];
    if after.contains("ids=") || after.contains("ids =") {
        return true;
    }
    // Find the first comma outside quotes/parens separating `argnames` from `argvalues`.
    let mut depth = 0i32;
    let mut in_quote: Option<u8> = None;
    let mut escaped = false;
    let mut comma_idx = None;
    for (idx, b) in after.bytes().enumerate() {
        if let Some(q) = in_quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                in_quote = None;
            }
            continue;
        }
        match b {
            b'\'' | b'"' => in_quote = Some(b),
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                if depth == 0 {
                    break;
                }
                depth -= 1;
            }
            b',' if depth == 0 => {
                comma_idx = Some(idx);
                break;
            }
            _ => {}
        }
    }
    let Some(c_idx) = comma_idx else {
        return true;
    };
    let mut argvalues = after[c_idx + 1..].trim_start();
    if let Some(stripped) = argvalues
        .strip_prefix("argvalues")
        .map(str::trim_start)
        .and_then(|r| r.strip_prefix('='))
    {
        argvalues = stripped.trim_start();
    }
    // Literal containers or `range(...)` must only contain literal values; any runtime
    // identifier (e.g., imported constants, `pytest.param(..., id=EXT_ID)`, helper calls,
    // or f-strings) could synthesize parameter IDs not spelled literally in this file.
    if !(argvalues.starts_with('[')
        || argvalues.starts_with('(')
        || argvalues.starts_with('{')
        || argvalues.starts_with('"')
        || argvalues.starts_with('\'')
        || argvalues.starts_with("range("))
    {
        return true;
    }
    contains_non_literal_identifier(argvalues)
}

/// Return `true` if `expr` contains any Python identifier outside string literals other
/// than `True`, `False`, `None`, `range`, or pure non-f-string literal prefixes (`b`/`r`/`u`).
fn contains_non_literal_identifier(expr: &str) -> bool {
    let bytes = expr.as_bytes();
    let mut i = 0usize;
    let mut in_quote: Option<u8> = None;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                in_quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'\'' || b == b'"' {
            in_quote = Some(b);
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &expr[start..i];
            let followed_by_quote = i < bytes.len() && matches!(bytes[i], b'\'' | b'"');
            if followed_by_quote {
                let is_pure_prefix = matches!(
                    ident,
                    "b" | "B"
                        | "r"
                        | "R"
                        | "u"
                        | "U"
                        | "rb"
                        | "br"
                        | "RB"
                        | "BR"
                        | "rB"
                        | "Rb"
                        | "bR"
                        | "Br"
                );
                if is_pure_prefix {
                    continue;
                }
                return true;
            }
            if !matches!(ident, "True" | "False" | "None" | "range") {
                return true;
            }
            continue;
        }
        i += 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use std::fs;

    use crate::process::TempDir;

    use super::*;

    fn to_args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    fn make_file(key: &str) -> TestFile {
        TestFile {
            key: key.to_string(),
            affinity_imports: Default::default(),
            gui_imports: Default::default(),
            is_gui_serial: false,
            conftest_dir: String::new(),
            is_serial: false,
            test_nodes: Default::default(),
            fixture_groups: Vec::new(),
            split_safe: true,
            parametrize_range_hint: 0,
            cold_cost_hint_ms: 0,
        }
    }

    #[test]
    fn extract_simple_k_terms_should_accept_positive_or_and_reject_complex_or_blocking_flags() {
        assert_eq!(
            extract_simple_k_terms(&[&to_args(&["-k", "test_static_files"])]),
            Some(vec!["test_static_files".to_string()])
        );
        assert_eq!(
            extract_simple_k_terms(&[&to_args(&["-kTestAlpha or TestBeta"])]),
            Some(vec!["testalpha".to_string(), "testbeta".to_string()])
        );
        assert_eq!(
            extract_simple_k_terms(&[&to_args(&["-qk", "(foo_bar or baz-1)"])]),
            Some(vec!["foo_bar".to_string(), "baz-1".to_string()])
        );
        // Last -k wins across sources.
        assert_eq!(
            extract_simple_k_terms(&[
                &to_args(&["-k", "not slow"]),
                &to_args(&["-k", "test_fast"]),
            ]),
            Some(vec!["test_fast".to_string()])
        );

        // Negation, `and`, brackets, single-char tokens, coverage, and collect-only fall back.
        assert_eq!(
            extract_simple_k_terms(&[&to_args(&["-k", "not test_slow"])]),
            None
        );
        assert_eq!(
            extract_simple_k_terms(&[&to_args(&["-k", "test_a and test_b"])]),
            None
        );
        assert_eq!(
            extract_simple_k_terms(&[&to_args(&["-k", "test_a[0]"])]),
            None
        );
        assert_eq!(
            extract_simple_k_terms(&[&to_args(&["-k", "test_a", "--cov=pkg"])]),
            None
        );
        assert_eq!(
            extract_simple_k_terms(&[&to_args(&["-k", "test_a", "--collect-only"])]),
            None
        );
        assert_eq!(extract_simple_k_terms(&[&to_args(&["-q"])]), None);
    }

    #[test]
    fn filter_tests_by_k_terms_should_prune_unrelated_and_keep_inherited_dynamic_or_external_param_files(
    ) {
        let tmp = TempDir::create().expect("temp dir");
        let tests_dir = tmp.path().join("tests");
        fs::create_dir_all(&tests_dir).expect("mkdir tests");

        fs::write(
            tests_dir.join("test_match.py"),
            "def test_static_files():\n    assert True\n",
        )
        .expect("write match");
        fs::write(
            tests_dir.join("test_unrelated.py"),
            "import pytest\n@pytest.mark.parametrize('x', [1, 2])\ndef test_other(x):\n    assert x > 0\n",
        )
        .expect("write unrelated");
        fs::write(
            tests_dir.join("test_inherited.py"),
            "from base_cases import BaseSuite\nclass TestChild(BaseSuite):\n    pass\n",
        )
        .expect("write inherited");
        fs::write(
            tests_dir.join("test_ext_param.py"),
            "import pytest\nfrom helpers import CASES\n@pytest.mark.parametrize('x', CASES)\ndef test_case(x):\n    assert x\n",
        )
        .expect("write ext_param");
        fs::write(
            tests_dir.join("test_const_in_list_param.py"),
            "import pytest\nfrom helpers import MY_CONST\n@pytest.mark.parametrize('x', [MY_CONST, 'other'])\ndef test_const_case(x):\n    assert x\n",
        )
        .expect("write const_in_list_param");
        fs::write(
            tests_dir.join("test_dynamic.py"),
            "def pytest_generate_tests(metafunc):\n    pass\ndef test_gen(val):\n    pass\n",
        )
        .expect("write dynamic");
        fs::write(
            tests_dir.join("test_marker.py"),
            "import pytest\n@pytest.mark.static_files\ndef test_marked():\n    assert True\n",
        )
        .expect("write marker");

        let all = vec![
            make_file("tests/test_match.py"),
            make_file("tests/test_unrelated.py"),
            make_file("tests/test_inherited.py"),
            make_file("tests/test_ext_param.py"),
            make_file("tests/test_const_in_list_param.py"),
            make_file("tests/test_dynamic.py"),
            make_file("tests/test_marker.py"),
        ];

        let (kept, skipped) =
            filter_tests_by_k_terms(tmp.path(), all.clone(), &["static_files".to_string()]);
        let kept_keys: Vec<&str> = kept.iter().map(|t| t.key.as_str()).collect();
        assert_eq!(skipped, 1);
        assert!(!kept_keys.contains(&"tests/test_unrelated.py"));
        assert!(kept_keys.contains(&"tests/test_match.py"));
        assert!(kept_keys.contains(&"tests/test_inherited.py"));
        assert!(kept_keys.contains(&"tests/test_ext_param.py"));
        assert!(kept_keys.contains(&"tests/test_const_in_list_param.py"));
        assert!(kept_keys.contains(&"tests/test_dynamic.py"));
        assert!(kept_keys.contains(&"tests/test_marker.py"));

        // Adding a conftest.py with pytest_collection_modifyitems disables pre-filtering completely.
        fs::write(
            tests_dir.join("conftest.py"),
            "def pytest_collection_modifyitems(items):\n    pass\n",
        )
        .expect("write conftest");
        let (kept_all, skipped_conftest) =
            filter_tests_by_k_terms(tmp.path(), all, &["static_files".to_string()]);
        assert_eq!(skipped_conftest, 0);
        assert_eq!(kept_all.len(), 7);
    }
}
