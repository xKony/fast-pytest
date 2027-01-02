//! Single-pass lexical analysis of Python test files (imports, serial markers, split safety).

use std::cell::Cell;
use std::collections::BTreeSet;

#[cfg(test)]
use crate::imports::for_each_logical_code_line;
use crate::imports::{
    for_each_logical_code_line_with_all_strings, split_unquoted_semicolons, ImportTargetExtractor,
};

/// Combined output from a single-pass lexical analysis of a Python test file.
pub(crate) struct AnalyzedPythonFile {
    pub(crate) import_targets: BTreeSet<String>,
    pub(crate) is_serial: bool,
    pub(crate) test_nodes: BTreeSet<String>,
    /// Groups of >= 2 test node IDs that share a `scope="module"` or `scope="class"` fixture
    /// and must stay in the same pytest invocation when the file is split.
    pub(crate) fixture_groups: Vec<Vec<String>>,
    pub(crate) split_safe: bool,
    pub(crate) uses_qt_fixture: bool,
    /// Sum of literal integer counts from `parametrize(..., range(N))` decorators
    /// so cold-start estimates reflect collection-heavy stress/parametrized files.
    pub(crate) parametrize_range_hint: usize,
    /// General cold-start cost hint (milliseconds) derived from static runtime cues
    /// (subprocess/network/TLS imports, password KDFs, threading) so
    /// heavy low-test-count files bubble near the top of LPT on cold runs (#192).
    pub(crate) cold_cost_hint_ms: u32,
}

/// Analyze imports, serial marker, fixture scopes, and split-safe test nodes in a single lexer pass.
pub(crate) fn analyze_python_source(
    source: &str,
    file_key: &str,
    serial_pattern_matched: bool,
) -> AnalyzedPythonFile {
    analyze_python_source_inner(source, file_key, serial_pattern_matched, true)
}

/// Analyze serial marker, fixture scopes, and split-safe test nodes without extracting
/// import targets.
#[cfg(test)]
fn analyze_python_test_metadata(
    source: &str,
    file_key: &str,
    serial_pattern_matched: bool,
) -> AnalyzedPythonFile {
    analyze_python_source_inner(source, file_key, serial_pattern_matched, false)
}

fn analyze_python_source_inner(
    source: &str,
    file_key: &str,
    serial_pattern_matched: bool,
    extract_imports: bool,
) -> AnalyzedPythonFile {
    let mut import_extractor = extract_imports.then(|| ImportTargetExtractor::new(file_key));
    let check_test_serial = !serial_pattern_matched
        && (source.contains("mark.serial")
            || source.contains("from pytest import")
            || source.contains("import pytest"));
    let check_test_scope = !serial_pattern_matched && source.contains("scope");
    let check_qt_fixture =
        source.contains("qtbot") || source.contains("qapp") || source.contains("qtmodeltester");
    let check_param_range = source.contains("parametrize") && source.contains("range(");
    let has_kdf_cue = source.contains("pbkdf2")
        || source.contains("scrypt")
        || source.contains("bcrypt")
        || source.contains("argon2");
    let maybe_positional_scoped_fixture = !serial_pattern_matched
        && source.contains("fixture")
        && (source.contains("\"module\"")
            || source.contains("'module'")
            || source.contains("\"class\"")
            || source.contains("'class'")
            || source.contains("\"session\"")
            || source.contains("'session'")
            || source.contains("\"package\"")
            || source.contains("'package'"));
    let mut split_analyzer = (!serial_pattern_matched).then(|| SplitAnalyzer::new(file_key));

    let mut found_serial = serial_pattern_matched;
    let mut qt_scanner = PytestQtFixtureScanner::default();
    let mut parametrize_range_hint = 0usize;
    let found_hard_blocking_scope = Cell::new(false);
    let found_groupable_scope = Cell::new(false);
    let mut serial_aliases = SerialAliases::default();

    let record_scope = |code_before: &str, content: &str| {
        if !check_test_scope || found_hard_blocking_scope.get() {
            return;
        }
        if is_fixture_scope_assignment(code_before, content, FixtureScopeCheck::SessionOrPackage) {
            found_hard_blocking_scope.set(true);
        } else if is_fixture_scope_assignment(
            code_before,
            content,
            FixtureScopeCheck::ModuleOrClass,
        ) {
            found_groupable_scope.set(true);
        }
    };
    for_each_logical_code_line_with_all_strings(
        source,
        |line| {
            if let Some(extractor) = import_extractor.as_mut() {
                extractor.process_line(line);
            }
            serial_aliases.observe_line(line);
            if check_test_serial && !found_serial && line_has_serial_marker(line, &serial_aliases) {
                found_serial = true;
            }
            if check_qt_fixture {
                qt_scanner.observe_line(line);
            }
            if check_param_range && line.contains("parametrize") && line.contains("range(") {
                parametrize_range_hint =
                    parametrize_range_hint.saturating_add(extract_parametrize_range_sum(line));
            }
            if !found_serial {
                if let Some(analyzer) = split_analyzer.as_mut() {
                    analyzer.process_line(line);
                }
            }
        },
        |code_before, content| record_scope(code_before, content),
        |code_before, content| record_scope(code_before, content),
    );

    let (test_nodes, fixture_groups, split_safe) = if found_serial {
        (BTreeSet::new(), Vec::new(), false)
    } else if let Some(analyzer) = split_analyzer {
        let (nodes, safe) = analyzer.finish();
        resolve_split_safety_and_groups(
            source,
            file_key,
            nodes,
            safe,
            found_hard_blocking_scope.get(),
            found_groupable_scope.get() || maybe_positional_scoped_fixture,
        )
    } else {
        (BTreeSet::new(), Vec::new(), false)
    };

    let import_targets = import_extractor
        .map(ImportTargetExtractor::finish)
        .unwrap_or_default();
    let cold_cost_hint_ms = compute_cold_cost_hint_ms(&import_targets, has_kdf_cue);

    AnalyzedPythonFile {
        import_targets,
        is_serial: found_serial,
        test_nodes,
        fixture_groups,
        split_safe,
        uses_qt_fixture: qt_scanner.found,
        parametrize_range_hint,
        cold_cost_hint_ms,
    }
}

/// Compute a bounded cold-start duration hint (milliseconds) from general structural
/// runtime-cost signals (subprocess/network/TLS imports, password KDFs, threading) so
/// slow low-test-count files are prioritized ahead of fast unit files on cold runs (#192).
fn compute_cold_cost_hint_ms(import_targets: &BTreeSet<String>, has_kdf_cue: bool) -> u32 {
    let mut has_process_or_server = false;
    let mut has_network = false;
    let mut has_tls = false;
    let mut has_concurrency = false;

    for target in import_targets {
        let top = target.split('.').next().unwrap_or(target.as_str());
        match top {
            "subprocess" | "multiprocessing" | "socketserver" => has_process_or_server = true,
            "socket" | "smtplib" | "ftplib" | "xmlrpc" => has_network = true,
            "ssl" => has_tls = true,
            "threading" => has_concurrency = true,
            "http" => {
                if target == "http.server" || target.starts_with("http.server.") {
                    has_process_or_server = true;
                } else if target == "http.client" || target.starts_with("http.client.") {
                    has_network = true;
                }
            }
            "urllib" if target == "urllib.request" || target.starts_with("urllib.request.") => {
                has_network = true;
            }
            "concurrent"
                if target == "concurrent.futures" || target.starts_with("concurrent.futures.") =>
            {
                has_concurrency = true;
            }
            _ => {}
        }
    }

    let mut ms = 0u32;
    if has_process_or_server {
        ms += 800;
    }
    if has_network {
        ms += 700;
    }
    if has_tls {
        ms += 500;
    }
    if has_concurrency {
        ms += 250;
    }
    if has_kdf_cue {
        ms += 900;
    }
    ms.min(3_000)
}

/// Extract the sum of positive integer literals from `range(N)` calls appearing on a
/// `parametrize(...)` decorator line (supporting optional `_` digit separators).
fn extract_parametrize_range_sum(line: &str) -> usize {
    let mut total = 0usize;
    let mut rest = line;
    while let Some(pos) = rest.find("range(") {
        let after = &rest[pos + "range(".len()..];
        let trimmed = after.trim_start();
        let digits: String = trimmed
            .bytes()
            .take_while(|b| b.is_ascii_digit() || *b == b'_')
            .filter(|b| b.is_ascii_digit())
            .map(char::from)
            .collect();
        let remainder = trimmed
            .trim_start_matches(|c: char| c.is_ascii_digit() || c == '_')
            .trim_start();
        if !digits.is_empty() && remainder.starts_with(')') {
            if let Ok(n) = digits.parse::<usize>() {
                total = total.saturating_add(n);
            }
        }
        rest = after;
    }
    total
}

/// Returns true if `line` defines a Python function taking a `pytest-qt` fixture parameter
/// (`qtbot`, `qapp`, or `qtmodeltester`), catching GUI tests that never directly import Qt.
pub(crate) fn line_uses_pytest_qt_fixture(line: &str) -> bool {
    let trimmed = line.trim();
    let Some(rest) = trimmed
        .strip_prefix("async def ")
        .or_else(|| trimmed.strip_prefix("def "))
    else {
        return false;
    };
    let Some(open_paren) = rest.find('(') else {
        return false;
    };
    let after_open = &rest[open_paren + 1..];
    let mut depth = 1usize;
    let mut close_idx = None;
    for (idx, b) in after_open.bytes().enumerate() {
        match b {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 && b == b')' {
                    close_idx = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let params = match close_idx {
        Some(idx) => &after_open[..idx],
        None => after_open,
    };

    let mut nested = 0usize;
    let mut start = 0usize;
    for (idx, b) in params.bytes().enumerate() {
        match b {
            b'(' | b'[' | b'{' => nested += 1,
            b')' | b']' | b'}' => nested = nested.saturating_sub(1),
            b',' if nested == 0 => {
                if param_is_pytest_qt_fixture(&params[start..idx]) {
                    return true;
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    param_is_pytest_qt_fixture(&params[start..])
}

fn param_is_pytest_qt_fixture(raw_param: &str) -> bool {
    let name = raw_param
        .split([':', '='])
        .next()
        .unwrap_or("")
        .trim()
        .trim_start_matches('*');
    matches!(name, "qtbot" | "qapp" | "qtmodeltester")
}

fn update_sig_paren_depth(mut depth: usize, s: &str) -> usize {
    for b in s.bytes() {
        match b {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 && b == b')' {
                    return 0;
                }
            }
            _ => {}
        }
    }
    depth
}

#[derive(Default)]
struct PytestQtFixtureScanner {
    found: bool,
    pending_sig: String,
    paren_depth: usize,
}

impl PytestQtFixtureScanner {
    fn observe_line(&mut self, line: &str) {
        if self.found {
            return;
        }
        let trimmed = line.trim();
        if self.paren_depth > 0 {
            if self.pending_sig.len() + trimmed.len() > 8192 {
                self.pending_sig.clear();
                self.paren_depth = 0;
                return;
            }
            if !self.pending_sig.is_empty() {
                self.pending_sig.push(' ');
            }
            self.pending_sig.push_str(trimmed);
            self.paren_depth = update_sig_paren_depth(self.paren_depth, trimmed);
            if self.paren_depth == 0 {
                if line_uses_pytest_qt_fixture(&self.pending_sig) {
                    self.found = true;
                }
                self.pending_sig.clear();
            }
            return;
        }
        let Some(rest) = trimmed
            .strip_prefix("async def ")
            .or_else(|| trimmed.strip_prefix("def "))
        else {
            return;
        };
        let Some(open_paren) = rest.find('(') else {
            return;
        };
        let depth = update_sig_paren_depth(1, &rest[open_paren + 1..]);
        if depth == 0 {
            if line_uses_pytest_qt_fixture(trimmed) {
                self.found = true;
            }
        } else {
            self.pending_sig.clear();
            self.pending_sig.push_str(trimmed);
            self.paren_depth = depth;
        }
    }
}

/// Returns true if any function definition in `source` takes a `pytest-qt` fixture parameter.
pub(crate) fn source_uses_pytest_qt_fixture(source: &str) -> bool {
    if !source.contains("qtbot") && !source.contains("qapp") && !source.contains("qtmodeltester") {
        return false;
    }
    let mut scanner = PytestQtFixtureScanner::default();
    for_each_logical_code_line_with_all_strings(
        source,
        |line| scanner.observe_line(line),
        |_, _| {},
        |_, _| {},
    );
    scanner.found
}

fn resolve_split_safety_and_groups(
    source: &str,
    file_key: &str,
    nodes: BTreeSet<String>,
    base_safe: bool,
    hard_blocking_scope: bool,
    needs_fixture_analysis: bool,
) -> (BTreeSet<String>, Vec<Vec<String>>, bool) {
    if !base_safe || hard_blocking_scope {
        return (nodes, Vec::new(), false);
    }
    if !needs_fixture_analysis {
        return (nodes, Vec::new(), true);
    }
    if nodes.len() < 2 {
        return (nodes, Vec::new(), false);
    }
    match super::fixture_groups::analyze_scoped_fixture_groups(source, file_key, &nodes) {
        Some(groups) => (nodes, groups, true),
        None => (nodes, Vec::new(), false),
    }
}

#[derive(Debug, Default)]
struct SerialAliases {
    pytest_names: BTreeSet<String>,
    mark_names: BTreeSet<String>,
}

impl SerialAliases {
    fn observe_line(&mut self, line: &str) {
        let trimmed = line.trim();
        for statement in split_unquoted_semicolons(trimmed) {
            let statement = statement.trim();
            if let Some(rest) = statement.strip_prefix("import ") {
                for part in rest.split(',') {
                    let mut tokens = part.split_whitespace();
                    let Some(module) = tokens.next() else {
                        continue;
                    };
                    if module == "pytest" {
                        let alias = match tokens.next() {
                            Some("as") => tokens.next(),
                            _ => None,
                        };
                        self.pytest_names
                            .insert(alias.unwrap_or("pytest").to_string());
                    }
                }
            } else if let Some(rest) = statement.strip_prefix("from ") {
                if let Some((module, names)) = rest.split_once(" import ") {
                    if module.trim() == "pytest" {
                        for part in names.split(',') {
                            let mut tokens = part.split_whitespace();
                            let Some(name) = tokens.next() else {
                                continue;
                            };
                            let alias = match tokens.next() {
                                Some("as") => tokens.next(),
                                _ => None,
                            };
                            match name {
                                "mark" => {
                                    self.mark_names.insert(alias.unwrap_or("mark").to_string());
                                }
                                "pytest" => {
                                    self.pytest_names
                                        .insert(alias.unwrap_or("pytest").to_string());
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }
}

fn line_has_serial_marker(line: &str, aliases: &SerialAliases) -> bool {
    fn contains_ident_path(line: &str, needle: &str) -> bool {
        let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        let bytes = line.as_bytes();
        let mut start = 0;
        while let Some(rel) = line[start..].find(needle) {
            let idx = start + rel;
            let before_ok = idx == 0 || !is_ident(bytes[idx - 1]);
            let after_idx = idx + needle.len();
            let after_ok = after_idx == bytes.len() || !is_ident(bytes[after_idx]);
            if before_ok && after_ok {
                return true;
            }
            start = idx + 1;
        }
        false
    }

    if contains_ident_path(line, "pytest.mark.serial") {
        return true;
    }
    for pytest_name in &aliases.pytest_names {
        if contains_ident_path(line, &format!("{pytest_name}.mark.serial")) {
            return true;
        }
    }
    for mark_name in &aliases.mark_names {
        if contains_ident_path(line, &format!("{mark_name}.serial")) {
            return true;
        }
    }
    false
}

/// Returns true if a test file opts into serial execution via `@pytest.mark.serial`
/// or `pytestmark = pytest.mark.serial`, ignoring comments, strings, and prefix matches
/// like `pytest.mark.serializer`. Also recognizes aliased `pytest` and `mark` imports.
#[cfg(test)]
fn has_serial_marker(source: &str) -> bool {
    if !source.contains("mark.serial")
        && !source.contains("from pytest import")
        && !source.contains("import pytest")
    {
        return false;
    }
    let mut aliases = SerialAliases::default();
    let mut found = false;
    for_each_logical_code_line(source, |line| {
        if !found {
            aliases.observe_line(line);
            if line_has_serial_marker(line, &aliases) {
                found = true;
            }
        }
    });
    found
}

#[derive(Debug, PartialEq, Eq)]
enum ScopeKind {
    TestClass(String),
    Other,
}

struct SplitAnalyzer<'a> {
    file_key: &'a str,
    scope_stack: Vec<(usize, ScopeKind)>,
    test_nodes: BTreeSet<String>,
    split_safe: bool,
}

impl<'a> SplitAnalyzer<'a> {
    fn new(file_key: &'a str) -> Self {
        Self {
            file_key,
            scope_stack: Vec::new(),
            test_nodes: BTreeSet::new(),
            split_safe: true,
        }
    }

    fn process_line(&mut self, raw_line: &str) {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            return;
        }

        let indent = leading_indent_width(raw_line);
        // Closing delimiters from multiline expressions should not pop enclosing scopes.
        let is_closing_delim = matches!(trimmed.as_bytes()[0], b')' | b']' | b'}');
        if !is_closing_delim {
            while let Some(&(top_indent, _)) = self.scope_stack.last() {
                if indent <= top_indent {
                    self.scope_stack.pop();
                } else {
                    break;
                }
            }
        }

        let in_other = self
            .scope_stack
            .iter()
            .any(|(_, k)| matches!(k, ScopeKind::Other));
        if contains_dynamic_test_hook(trimmed)
            || (!in_other && contains_module_level_dynamic_test_hook(trimmed))
        {
            self.split_safe = false;
        }

        if let Some(rest) = trimmed.strip_prefix("class ") {
            if let Some((class_name, bases)) = parse_class_header(rest) {
                if !in_other && class_name.starts_with("Test") {
                    if has_custom_base_class(bases) || class_header_has_unclosed_base_list(rest) {
                        self.split_safe = false;
                    }
                    self.scope_stack
                        .push((indent, ScopeKind::TestClass(class_name.to_string())));
                } else {
                    self.scope_stack.push((indent, ScopeKind::Other));
                }
            }
            return;
        }

        let fn_rest = trimmed
            .strip_prefix("async def ")
            .or_else(|| trimmed.strip_prefix("def "));
        if let Some(rest) = fn_rest {
            if let Some(fn_name) = parse_python_ident(rest) {
                if is_scoped_lifecycle_hook(fn_name) {
                    self.split_safe = false;
                }

                if !in_other {
                    if fn_name == "__init__" && !self.scope_stack.is_empty() {
                        self.split_safe = false;
                    } else if fn_name.starts_with("test") {
                        let mut node_id =
                            String::with_capacity(self.file_key.len() + fn_name.len() + 8);
                        node_id.push_str(self.file_key);
                        for (_, kind) in &self.scope_stack {
                            if let ScopeKind::TestClass(cls) = kind {
                                node_id.push_str("::");
                                node_id.push_str(cls);
                            }
                        }
                        node_id.push_str("::");
                        node_id.push_str(fn_name);
                        self.test_nodes.insert(node_id);
                    }
                }
            }
            self.scope_stack.push((indent, ScopeKind::Other));
        }
    }

    fn finish(self) -> (BTreeSet<String>, bool) {
        (self.test_nodes, self.split_safe)
    }
}

/// Statically extract base pytest node IDs from Python test source and determine whether
/// the file is safe to split across workers.
#[cfg(test)]
fn analyze_test_file_for_splitting(
    source: &str,
    file_key: &str,
    is_serial: bool,
) -> (BTreeSet<String>, bool) {
    if is_serial {
        return (BTreeSet::new(), false);
    }

    let check_scope = source.contains("scope");
    let maybe_positional_scoped_fixture = source.contains("fixture(")
        && (source.contains("\"module\"")
            || source.contains("'module'")
            || source.contains("\"class\"")
            || source.contains("'class'")
            || source.contains("\"session\"")
            || source.contains("'session'")
            || source.contains("\"package\"")
            || source.contains("'package'"));
    let found_hard_blocking_scope = Cell::new(false);
    let found_groupable_scope = Cell::new(false);
    let mut analyzer = SplitAnalyzer::new(file_key);

    let record_scope = |code_before: &str, content: &str| {
        if !check_scope || found_hard_blocking_scope.get() {
            return;
        }
        if is_fixture_scope_assignment(code_before, content, FixtureScopeCheck::SessionOrPackage) {
            found_hard_blocking_scope.set(true);
        } else if is_fixture_scope_assignment(
            code_before,
            content,
            FixtureScopeCheck::ModuleOrClass,
        ) {
            found_groupable_scope.set(true);
        }
    };
    for_each_logical_code_line_with_all_strings(
        source,
        |line| analyzer.process_line(line),
        |code_before, content| record_scope(code_before, content),
        |code_before, content| record_scope(code_before, content),
    );

    let (test_nodes, split_safe) = analyzer.finish();
    let (nodes, _, safe) = resolve_split_safety_and_groups(
        source,
        file_key,
        test_nodes,
        split_safe,
        found_hard_blocking_scope.get(),
        found_groupable_scope.get() || maybe_positional_scoped_fixture,
    );
    (nodes, safe)
}

pub(super) fn leading_indent_width(line: &str) -> usize {
    let mut width = 0;
    for b in line.bytes() {
        match b {
            b' ' => width += 1,
            b'\t' => width += 4,
            _ => break,
        }
    }
    width
}

pub(super) fn parse_python_ident(s: &str) -> Option<&str> {
    let s = s.trim_start();
    let end = s
        .char_indices()
        .find(|&(_, c)| !(c.is_alphanumeric() || c == '_'))
        .map_or(s.len(), |(idx, _)| idx);
    if end == 0 {
        None
    } else {
        Some(&s[..end])
    }
}

pub(super) fn parse_class_header(rest: &str) -> Option<(&str, &str)> {
    let name = parse_python_ident(rest)?;
    let after_name = rest.trim_start()[name.len()..].trim_start();
    if let Some(in_parens) = after_name.strip_prefix('(') {
        let bases = in_parens.split(')').next().unwrap_or("");
        Some((name, bases))
    } else {
        Some((name, ""))
    }
}

fn class_header_has_unclosed_base_list(rest: &str) -> bool {
    let Some(name) = parse_python_ident(rest) else {
        return false;
    };
    let after_name = rest.trim_start()[name.len()..].trim_start();
    after_name
        .strip_prefix('(')
        .is_some_and(|in_parens| !in_parens.contains(')'))
}

fn has_custom_base_class(bases: &str) -> bool {
    bases
        .split(',')
        .map(str::trim)
        .filter(|b| !b.is_empty())
        .any(|b| !matches!(b, "object" | "TestCase" | "unittest.TestCase"))
}

fn is_scoped_lifecycle_hook(fn_name: &str) -> bool {
    matches!(
        fn_name,
        "setup_module"
            | "teardown_module"
            | "setup_class"
            | "teardown_class"
            | "setUpModule"
            | "tearDownModule"
            | "setUpClass"
            | "tearDownClass"
            | "pytest_generate_tests"
    )
}

pub(super) fn contains_call_token(line: &str, needle: &str) -> bool {
    let bytes = line.as_bytes();
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut offset = 0;
    while let Some(rel) = line[offset..].find(needle) {
        let idx = offset + rel;
        if idx == 0 || !is_ident(bytes[idx - 1]) {
            return true;
        }
        offset = idx + 1;
    }
    false
}

fn contains_dynamic_test_hook(line: &str) -> bool {
    line.contains("pytest_generate_tests")
        || line.contains("globals()[")
        || contains_call_token(line, "exec(")
}

/// Match `setattr(...)` only at module/class scope (excluding `monkeypatch.setattr(...)`
/// and local helper `setattr(obj, k, v)` inside function bodies, which do not synthesize
/// pytest test items and previously blocked splitting files like `test_termui.py`).
fn contains_module_level_dynamic_test_hook(line: &str) -> bool {
    contains_call_token(line, "setattr(")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FixtureScopeCheck {
    /// Match `module`, `class`, `session`, and `package`.
    AnyNonFunction,
    /// Match `session` and `package` (always block full-file splitting).
    SessionOrPackage,
    /// Match `module` and `class` (eligible for fixture-aware group splitting).
    ModuleOrClass,
    /// Match `module`, `class`, and `package` (used for ancestor `conftest.py` files;
    /// `session` fixtures already execute once per worker shard).
    ConftestNonSession,
}

/// Returns true if an ancestor `conftest.py` defines a `module`, `class`, or `package`
/// scoped fixture that would run repeatedly if a test file under it were split.
pub(super) fn has_conftest_split_blocking_scope(source: &str) -> bool {
    has_fixture_scope(source, FixtureScopeCheck::ConftestNonSession)
}

/// Returns true if `source` contains a non-function fixture scope (`module`, `class`,
/// `session`, or `package`) in code outside comments and triple-quoted docstrings.
#[cfg(test)]
fn has_non_function_fixture_scope(source: &str) -> bool {
    has_fixture_scope(source, FixtureScopeCheck::AnyNonFunction)
}

fn has_fixture_scope(source: &str, check: FixtureScopeCheck) -> bool {
    if !source.contains("scope") {
        return false;
    }

    let found = Cell::new(false);
    let check_value = |code_before: &str, content: &str| {
        if !found.get() && is_fixture_scope_assignment(code_before, content, check) {
            found.set(true);
        }
    };
    for_each_logical_code_line_with_all_strings(
        source,
        |_| {},
        |code_before, content| check_value(code_before, content),
        |code_before, content| check_value(code_before, content),
    );
    found.get()
}

pub(super) fn is_fixture_scope_assignment(
    code_before: &str,
    string_content: &str,
    check: FixtureScopeCheck,
) -> bool {
    let matches_value = match check {
        FixtureScopeCheck::AnyNonFunction => {
            matches!(string_content, "module" | "class" | "session" | "package")
        }
        FixtureScopeCheck::SessionOrPackage => matches!(string_content, "session" | "package"),
        FixtureScopeCheck::ModuleOrClass => matches!(string_content, "module" | "class"),
        FixtureScopeCheck::ConftestNonSession => {
            matches!(string_content, "module" | "class" | "package")
        }
    };
    if !matches_value {
        return false;
    }

    let Some(before_eq) = code_before.trim_end().strip_suffix('=') else {
        return false;
    };
    let Some(before_scope) = before_eq.trim_end().strip_suffix("scope") else {
        return false;
    };
    !before_scope
        .chars()
        .next_back()
        .is_some_and(|c| c.is_alphanumeric() || c == '_')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contains_dynamic_test_hook_should_match_non_ident_boundaries() {
        assert!(contains_dynamic_test_hook("exec('def test_a(): pass')"));
        assert!(contains_dynamic_test_hook("(exec('x'))"));
        assert!(contains_module_level_dynamic_test_hook(
            "x=setattr(cls, 'test_a', fn)"
        ));
        assert!(contains_dynamic_test_hook("globals()['test_a'] = fn"));
        assert!(!contains_dynamic_test_hook("cursor.execute('SELECT 1')"));
        assert!(!contains_dynamic_test_hook("my_exec('foo')"));
        assert!(!contains_module_level_dynamic_test_hook(
            "custom_setattr(a, b, c)"
        ));
    }

    #[test]
    fn analyze_test_file_should_allow_splitting_with_setattr_inside_function_body() {
        let src = r#"
def _helper(obj, key, value):
    setattr(obj, key, value)

def test_one(monkeypatch):
    monkeypatch.setattr("os.name", "posix")
    assert True

def test_two():
    assert True
"#;
        let (nodes, safe) = analyze_test_file_for_splitting(src, "tests/test_attr.py", false);
        assert!(safe);
        assert_eq!(nodes.len(), 2);

        let mod_src = r#"
setattr(object, "test_dynamic", lambda: None)

def test_one():
    assert True
"#;
        let (_, mod_safe) = analyze_test_file_for_splitting(mod_src, "tests/test_mod.py", false);
        assert!(!mod_safe);
    }

    #[test]
    fn has_serial_marker_should_detect_decorator_and_pytestmark() {
        assert!(has_serial_marker(
            "@pytest.mark.serial\ndef test_excel(): pass"
        ));
        assert!(has_serial_marker("pytestmark = pytest.mark.serial"));
        assert!(has_serial_marker("pytestmark = [pytest.mark.serial]"));
        assert!(has_serial_marker(
            "@pytest.mark.serial()\ndef test_x(): pass"
        ));
        assert!(!has_serial_marker("def test_fast(): pass"));
    }

    #[test]
    fn has_serial_marker_should_ignore_comments_docstrings_and_longer_names() {
        assert!(!has_serial_marker(
            "# @pytest.mark.serial\ndef test_a(): pass"
        ));
        assert!(!has_serial_marker(
            "\"\"\"@pytest.mark.serial\"\"\"\ndef test_b(): pass"
        ));
        assert!(!has_serial_marker(
            "msg = 'pytest.mark.serial'\ndef test_c(): pass"
        ));
        assert!(!has_serial_marker(
            "@pytest.mark.serializer\ndef test_d(): pass"
        ));
        assert!(!has_serial_marker(
            "custom_pytest.mark.serial = True\ndef test_e(): pass"
        ));
    }

    #[test]
    fn analyze_test_file_for_splitting_should_extract_functions_async_and_class_methods() {
        let src = r#"
import pytest

@pytest.mark.parametrize("x", [1, 2, 3])
def test_param(x):
    assert x > 0

async def test_async_case():
    assert True

class TestMath:
    def helper(self):
        return 1

    def test_add(self):
        def test_nested_ignored():
            pass
        assert True

    async def test_sub(self):
        assert True

class HelperClass:
    def test_not_collected(self):
        pass
"#;
        let (nodes, safe) = analyze_test_file_for_splitting(src, "tests/test_sample.py", false);
        assert!(safe);
        let expected: BTreeSet<String> = [
            "tests/test_sample.py::test_param",
            "tests/test_sample.py::test_async_case",
            "tests/test_sample.py::TestMath::test_add",
            "tests/test_sample.py::TestMath::test_sub",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        assert_eq!(nodes, expected);
    }

    #[test]
    fn analyze_test_file_for_splitting_should_disable_split_for_scoped_fixtures_and_hooks() {
        let module_fixture = r#"
import pytest

@pytest.fixture(scope="module")
def shared_db():
    return object()

def test_one(shared_db): pass
def test_two(shared_db): pass
"#;
        assert!(!analyze_test_file_for_splitting(module_fixture, "tests/t.py", false).1);

        let class_fixture = "@pytest.fixture(scope='class')\ndef cls_fix(): pass\ndef test_a(): pass\ndef test_b(): pass\n";
        assert!(analyze_test_file_for_splitting(class_fixture, "tests/t.py", false).1);

        let autouse_module = "@pytest.fixture(scope='module', autouse=True)\ndef mod_fix(): pass\ndef test_a(): pass\ndef test_b(): pass\n";
        assert!(!analyze_test_file_for_splitting(autouse_module, "tests/t.py", false).1);

        let session_fixture = "@pytest.fixture(scope = \"session\")\ndef sess_fix(): pass\ndef test_a(): pass\ndef test_b(): pass\n";
        assert!(!analyze_test_file_for_splitting(session_fixture, "tests/t.py", false).1);

        let setup_module = "def setup_module(): pass\ndef test_a(): pass\ndef test_b(): pass\n";
        assert!(!analyze_test_file_for_splitting(setup_module, "tests/t.py", false).1);

        let func_fixture = "@pytest.fixture(scope=\"function\")\ndef f(): pass\ndef test_a(): pass\ndef test_b(): pass\n";
        assert!(analyze_test_file_for_splitting(func_fixture, "tests/t.py", false).1);
    }

    #[test]
    fn analyze_test_file_for_splitting_should_ignore_scope_strings_in_comments_and_docstrings() {
        let src = r#"
"""
Example: @pytest.fixture(scope="module")
"""
# scope="session"
msg = 'scope="class"'

def test_a():
    assert msg

def test_b():
    assert True
"#;
        let (nodes, safe) = analyze_test_file_for_splitting(src, "tests/test_doc.py", false);
        assert!(safe);
        assert_eq!(nodes.len(), 2);
    }

    #[test]
    fn analyze_test_file_for_splitting_should_disable_split_for_serial_and_custom_base_classes() {
        let simple = "def test_a(): pass\ndef test_b(): pass\n";
        assert!(!analyze_test_file_for_splitting(simple, "tests/t.py", true).1);

        let inherited = "class TestSub(BaseTestMixin):\n    def test_a(self): pass\n    def test_b(self): pass\n";
        assert!(!analyze_test_file_for_splitting(inherited, "tests/t.py", false).1);

        let unittest_ok = "class TestUnit(unittest.TestCase):\n    def test_a(self): pass\n    def test_b(self): pass\n";
        assert!(analyze_test_file_for_splitting(unittest_ok, "tests/t.py", false).1);
    }

    #[test]
    fn has_non_function_fixture_scope_should_handle_non_ascii_identifiers_without_panicking() {
        let safe_non_ascii = r#"
# mentions scope in a comment
π = 3.14
caféscope = "module"

def test_café():
    assert π > 3

def test_naïve():
    assert caféscope == "module"
"#;
        assert!(!has_non_function_fixture_scope(safe_non_ascii));
        assert!(analyze_test_file_for_splitting(safe_non_ascii, "tests/test_utf8.py", false).1);

        let scoped_non_ascii = r#"
π = 3.14

@pytest.fixture(scope="module")
def shared_café():
    return π

def test_café(shared_café):
    assert shared_café > 3
"#;
        assert!(has_non_function_fixture_scope(scoped_non_ascii));
        assert!(!analyze_test_file_for_splitting(scoped_non_ascii, "tests/test_utf8.py", false).1);
    }

    #[test]
    fn has_conftest_split_blocking_scope_should_allow_session_and_block_module_class_package() {
        assert!(!has_conftest_split_blocking_scope(
            "@pytest.fixture(scope='session')\ndef db(): pass\n"
        ));
        assert!(!has_conftest_split_blocking_scope(
            "@pytest.fixture(scope='function')\ndef tmp(): pass\n"
        ));
        assert!(has_conftest_split_blocking_scope(
            "@pytest.fixture(scope='module')\ndef mod(): pass\n"
        ));
        assert!(has_conftest_split_blocking_scope(
            "@pytest.fixture(scope=\"class\")\ndef cls(): pass\n"
        ));
        assert!(has_conftest_split_blocking_scope(
            "@pytest.fixture(scope=\"package\")\ndef pkg(): pass\n"
        ));
        assert!(!has_conftest_split_blocking_scope(
            "# scope='module'\n\"\"\"scope='package'\"\"\"\n"
        ));
    }

    #[test]
    fn parse_python_ident_and_class_header_should_preserve_unicode_names_and_bases() {
        assert_eq!(parse_python_ident("test_café():"), Some("test_café"));
        assert_eq!(
            parse_class_header("TestCafé(CustomMixin):"),
            Some(("TestCafé", "CustomMixin"))
        );

        let src = r#"
def test_café():
    pass

class TestCafé(CustomMixin):
    def test_über(self):
        pass
"#;
        let (nodes, split_safe) = analyze_test_file_for_splitting(src, "test_utf8.py", false);
        assert!(!split_safe, "custom base class must block splitting");
        assert!(nodes.contains("test_utf8.py::test_café"));
        assert!(nodes.contains("test_utf8.py::TestCafé::test_über"));
    }

    #[test]
    fn analyze_python_source_should_match_individual_analyzers_in_single_pass() {
        let src = r#"
import numpy as np
from pkg.sub import helper

@pytest.fixture(scope="module")
def db():
    return object()

def test_one(db):
    assert np is not None

class TestGroup:
    def test_two(self):
        assert helper()
"#;
        let analyzed = analyze_python_source(src, "tests/test_single.py", false);
        assert_eq!(
            analyzed.import_targets,
            crate::imports::extract_import_targets(src, "tests/test_single.py")
        );
        assert_eq!(analyzed.is_serial, has_serial_marker(src));
        let (nodes, safe) =
            analyze_test_file_for_splitting(src, "tests/test_single.py", analyzed.is_serial);
        assert_eq!(analyzed.test_nodes, nodes);
        assert_eq!(analyzed.split_safe, safe);
        assert!(analyzed.split_safe);
        assert!(analyzed.fixture_groups.is_empty());
        assert_eq!(analyzed.test_nodes.len(), 2);

        let serial_src = "import pandas\n@pytest.mark.serial\ndef test_s(): pass\n";
        let serial_analyzed = analyze_python_source(serial_src, "tests/test_s.py", false);
        assert!(serial_analyzed.is_serial);
        assert!(!serial_analyzed.split_safe);
        assert!(serial_analyzed.test_nodes.is_empty());
        assert!(serial_analyzed.import_targets.contains("pandas"));
    }

    #[test]
    fn analyze_python_test_metadata_should_skip_import_extraction_and_keep_metadata() {
        let src = "\
import pandas
import openpyxl

def test_one():
    pass

def test_two():
    pass
";
        let meta = analyze_python_test_metadata(src, "tests/test_meta.py", false);
        assert!(meta.import_targets.is_empty());
        assert!(!meta.is_serial);
        assert!(meta.split_safe);
        assert_eq!(meta.test_nodes.len(), 2);
    }

    #[test]
    fn fixture_scope_should_detect_triple_quoted_scope_strings() {
        let single_line_shared = "@pytest.fixture(scope=\"\"\"module\"\"\" )\ndef db(): pass\ndef test_a(db): pass\ndef test_b(db): pass\n";
        assert!(!analyze_test_file_for_splitting(single_line_shared, "tests/t.py", false).1);
        assert!(has_conftest_split_blocking_scope(single_line_shared));

        let single_line_unused = "@pytest.fixture(scope=\"\"\"module\"\"\" )\ndef db(): pass\ndef test_a(): pass\ndef test_b(): pass\n";
        assert!(analyze_test_file_for_splitting(single_line_unused, "tests/t.py", false).1);

        let multiline = "@pytest.fixture(\n    scope=\"\"\"class\"\"\"\n)\ndef db(): pass\n";
        assert!(has_conftest_split_blocking_scope(multiline));

        // Triple-quoted docstrings mentioning scope remain ignored.
        let docstring = "\"\"\"\nExample: @pytest.fixture(scope=\"\"\"module\"\"\")\n\"\"\"\ndef test_a(): pass\ndef test_b(): pass\n";
        assert!(analyze_test_file_for_splitting(docstring, "tests/t.py", false).1);
    }

    #[test]
    fn serial_marker_should_detect_aliased_pytest_and_mark_imports() {
        assert!(has_serial_marker(
            "from pytest import mark\n@mark.serial\ndef test_a(): pass\n"
        ));
        assert!(has_serial_marker(
            "import pytest as pt\n@pytestmark_marker\n"
                .replace("@pytestmark_marker", "@pt.mark.serial")
                .as_str()
        ));
        assert!(has_serial_marker(
            "from pytest import mark as m\n@m.serial\ndef test_a(): pass\n"
        ));
        assert!(!has_serial_marker(
            "from pytest import mark\n@mark.serializer\ndef test_a(): pass\n"
        ));
    }

    #[test]
    fn split_analyzer_should_recognize_pytest_default_test_prefix_and_multiline_class_bases() {
        let src = "def testfoo(): pass\ndef test_bar(): pass\nclass Tests:\n    def testmethod(self): pass\n";
        let (nodes, safe) = analyze_test_file_for_splitting(src, "tests/test_p.py", false);
        assert!(safe);
        assert!(nodes.contains("tests/test_p.py::testfoo"));
        assert!(nodes.contains("tests/test_p.py::test_bar"));
        assert!(nodes.contains("tests/test_p.py::Tests::testmethod"));

        let multiline_bases = "class TestExample(\n    BaseMixin,\n):\n    def test_a(self): pass\n    def test_b(self): pass\n";
        let (_, safe) = analyze_test_file_for_splitting(multiline_bases, "tests/test_p.py", false);
        assert!(!safe);
    }

    #[test]
    fn extract_parametrize_range_sum_should_parse_literal_counts_with_underscores() {
        assert_eq!(
            extract_parametrize_range_sum("@pytest.mark.parametrize('_', range(10_000))"),
            10_000
        );
        assert_eq!(
            extract_parametrize_range_sum("@pytest.mark.parametrize('a', range( 250 ))"),
            250
        );
        assert_eq!(
            extract_parametrize_range_sum("@pytest.mark.parametrize('a', range(1, 10))"),
            0
        );
        assert_eq!(
            extract_parametrize_range_sum("@pytest.mark.parametrize('a', range(n))"),
            0
        );
    }

    #[test]
    fn line_uses_pytest_qt_fixture_should_handle_malformed_closers_and_defaults() {
        assert!(!line_uses_pytest_qt_fixture("def f(]):"));
        assert!(!line_uses_pytest_qt_fixture("def f(}):"));
        assert!(line_uses_pytest_qt_fixture("def test_w(qtbot=None):"));
        assert!(line_uses_pytest_qt_fixture("async def test_q(qapp):"));
    }

    #[test]
    fn multiline_pytest_qt_fixture_signatures_should_be_detected_in_tests_and_conftest() {
        let test_src = "\
def test_widget(
    qtbot,
    tmp_path,
) -> None:
    pass
";
        let analysis = analyze_python_source(test_src, "tests/test_widget.py", false);
        assert!(
            analysis.uses_qt_fixture,
            "multiline test signature taking qtbot should be detected"
        );
        assert!(source_uses_pytest_qt_fixture(test_src));

        let conftest_src = "\
import pytest

@pytest.fixture
def widget_helper(
    tmp_path,
    qtbot: object,
):
    return qtbot
";
        assert!(
            source_uses_pytest_qt_fixture(conftest_src),
            "multiline conftest fixture taking qtbot should be detected"
        );
    }
}
