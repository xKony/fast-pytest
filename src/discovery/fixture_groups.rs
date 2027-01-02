//! Scoped-fixture dependency analysis for fixture-aware test file splitting (#169).
//!
//! When a test file defines `scope="module"` or `scope="class"` fixtures, only tests
//! that depend on the same scoped fixture instance (directly, via `usefixtures`, or
//! transitively through another fixture) must stay grouped in a single pytest invocation.
//! Any ambiguous or dynamic construct conservatively returns `None` so the caller keeps
//! the entire file unsplit.

use std::collections::{BTreeMap, BTreeSet};

use super::analysis::{
    contains_call_token, is_fixture_scope_assignment, leading_indent_width, parse_class_header,
    parse_python_ident, FixtureScopeCheck,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FixtureScope {
    Function,
    Class,
    Module,
}

#[derive(Debug)]
struct FixtureSpec {
    scope: FixtureScope,
    autouse: bool,
    name: Option<String>,
}

#[derive(Debug)]
struct FixtureDef {
    name: String,
    owner_class: Option<String>,
    scope: FixtureScope,
    autouse: bool,
    deps: BTreeSet<String>,
}

#[derive(Debug)]
struct TestDef {
    node_id: String,
    owner_class: Option<String>,
    deps: BTreeSet<String>,
}

#[derive(Debug, Default)]
struct FixtureAliases {
    pytest_names: BTreeSet<String>,
    fixture_names: BTreeSet<String>,
    unsafe_alias: bool,
}

impl FixtureAliases {
    fn observe_statement(&mut self, stmt: &str) {
        let trimmed = stmt.trim();
        for part in trimmed.split(';') {
            let part = part.trim();
            if let Some(rest) = part.strip_prefix("import ") {
                for item in rest.split(',') {
                    let mut tokens = item.split_whitespace();
                    match tokens.next() {
                        Some("pytest") => {
                            let alias = match tokens.next() {
                                Some("as") => tokens.next(),
                                _ => None,
                            };
                            self.pytest_names
                                .insert(alias.unwrap_or("pytest").to_string());
                        }
                        Some("_pytest.fixtures") => {
                            self.unsafe_alias = true;
                        }
                        _ => {}
                    }
                }
            } else if let Some(rest) = part.strip_prefix("from ") {
                if let Some((module, names)) = rest.split_once(" import ") {
                    let module = module.trim();
                    if module == "pytest" || module == "_pytest.fixtures" {
                        let names = names.trim().trim_start_matches('(').trim_end_matches(')');
                        for item in names.split(',') {
                            let mut tokens = item.split_whitespace();
                            let Some(name) = tokens.next() else {
                                continue;
                            };
                            if name == "*" {
                                self.unsafe_alias = true;
                                continue;
                            }
                            let alias = match tokens.next() {
                                Some("as") => tokens.next(),
                                _ => None,
                            };
                            match name {
                                "fixture" => {
                                    self.fixture_names
                                        .insert(alias.unwrap_or("fixture").to_string());
                                }
                                "pytest" if module == "pytest" => {
                                    self.pytest_names
                                        .insert(alias.unwrap_or("pytest").to_string());
                                }
                                _ => {}
                            }
                        }
                    } else if module == "_pytest" && contains_ident(names, "fixtures") {
                        self.unsafe_alias = true;
                    }
                }
            }
        }
    }

    fn is_fixture_callee(&self, callee: &str) -> bool {
        if callee == "fixture" || callee == "pytest.fixture" || self.fixture_names.contains(callee)
        {
            return true;
        }
        if let Some((prefix, attr)) = callee.rsplit_once('.') {
            return attr == "fixture" && self.pytest_names.contains(prefix);
        }
        false
    }

    fn has_non_decorator_fixture_ref(&self, code_only: &str) -> bool {
        for part in code_only.split(';') {
            let part = part.trim();
            if part.starts_with("import ") || part.starts_with("from ") {
                continue;
            }
            if contains_ident(part, "pytest.fixture") {
                return true;
            }
            for name in &self.pytest_names {
                if contains_ident(part, &format!("{name}.fixture")) {
                    return true;
                }
            }
            for name in &self.fixture_names {
                if contains_ident(part, name) {
                    return true;
                }
            }
        }
        false
    }
}

#[derive(Debug)]
struct ClassScopeFrame {
    path: String,
    usefixtures: BTreeSet<String>,
}

#[derive(Debug)]
enum AnalyzerFrame {
    TestClass(ClassScopeFrame),
    Other,
}

#[derive(Debug)]
struct LogicalStmt {
    indent: usize,
    /// Full statement text with comments and non-expression docstrings stripped,
    /// keeping string literal quotes and contents intact for decorator parsing.
    text: String,
}

/// Partition `expected_test_nodes` into safe fixture-dependency groups when a file defines
/// `scope="module"` or `scope="class"` fixtures.
///
/// Returns `Some(groups)` when splitting is sound and yields at least 2 independent work
/// units (`groups` contains every connected component of size >= 2). Returns `None` when
/// any construct is ambiguous/unsafe or all tests collapse into a single group.
pub(super) fn analyze_scoped_fixture_groups(
    source: &str,
    file_key: &str,
    expected_test_nodes: &BTreeSet<String>,
) -> Option<Vec<Vec<String>>> {
    let stmts = collect_logical_statements(source)?;
    let mut aliases = FixtureAliases::default();
    let mut scope_stack: Vec<(usize, AnalyzerFrame)> = Vec::new();
    let mut pending_fixture: Option<FixtureSpec> = None;
    let mut pending_usefixtures: BTreeSet<String> = BTreeSet::new();
    let mut pending_decorator_indent: Option<usize> = None;
    let mut fixtures: Vec<FixtureDef> = Vec::new();
    let mut tests: Vec<TestDef> = Vec::new();

    for stmt in stmts {
        let trimmed = stmt.text.trim();
        if trimmed.is_empty() {
            continue;
        }
        let code_only = strip_string_contents(trimmed);

        if contains_call_token(&code_only, "getfixturevalue(") {
            return None;
        }
        if let Some(after_at) = trimmed.strip_prefix('@') {
            if let Some(prev_indent) = pending_decorator_indent {
                if prev_indent != stmt.indent {
                    return None;
                }
            } else {
                pending_decorator_indent = Some(stmt.indent);
            }
            let (callee, args_opt) = parse_decorator_header(after_at.trim())?;
            if aliases.is_fixture_callee(callee) {
                if pending_fixture.is_some() {
                    return None;
                }
                pending_fixture = Some(parse_fixture_spec(args_opt)?);
            } else if is_usefixtures_callee(callee) {
                let args = args_opt?;
                parse_usefixtures_args(args, &mut pending_usefixtures)?;
            } else if has_non_function_scope_string(trimmed)
                || aliases.has_non_decorator_fixture_ref(&code_only)
                || contains_ident(&code_only, "usefixtures")
            {
                return None;
            }
            continue;
        }

        let has_pending = pending_fixture.is_some() || !pending_usefixtures.is_empty();
        if has_pending && pending_decorator_indent != Some(stmt.indent) {
            return None;
        }

        let is_class = trimmed.starts_with("class ");
        let is_def = trimmed.starts_with("def ") || trimmed.starts_with("async def ");

        if !is_class && !is_def {
            if has_pending {
                return None;
            }
            if has_non_function_scope_string(trimmed)
                || aliases.has_non_decorator_fixture_ref(&code_only)
                || contains_ident(&code_only, "usefixtures")
            {
                return None;
            }
            // Pop scopes when a non-header statement appears at an outer indentation level.
            if !matches!(trimmed.as_bytes()[0], b')' | b']' | b'}') {
                while let Some(&(top_indent, _)) = scope_stack.last() {
                    if stmt.indent <= top_indent {
                        scope_stack.pop();
                    } else {
                        break;
                    }
                }
            }
            aliases.observe_statement(&code_only);
            if aliases.unsafe_alias {
                return None;
            }
            continue;
        }

        while let Some(&(top_indent, _)) = scope_stack.last() {
            if stmt.indent <= top_indent {
                scope_stack.pop();
            } else {
                break;
            }
        }

        let dec_fixture = pending_fixture.take();
        let dec_usefixtures = std::mem::take(&mut pending_usefixtures);
        pending_decorator_indent = None;

        let in_other = scope_stack
            .iter()
            .any(|(_, f)| matches!(f, AnalyzerFrame::Other));
        let enclosing_class = current_class_frame(&scope_stack);

        if is_class {
            if dec_fixture.is_some() {
                return None;
            }
            let rest = trimmed.strip_prefix("class ")?;
            let (class_name, _) = parse_class_header(rest)?;
            if !in_other && class_name.starts_with("Test") {
                let mut usefixtures = enclosing_class
                    .map(|c| c.usefixtures.clone())
                    .unwrap_or_default();
                usefixtures.extend(dec_usefixtures);
                let path = match enclosing_class {
                    Some(parent) => format!("{}::{class_name}", parent.path),
                    None => class_name.to_string(),
                };
                scope_stack.push((
                    stmt.indent,
                    AnalyzerFrame::TestClass(ClassScopeFrame { path, usefixtures }),
                ));
            } else {
                scope_stack.push((stmt.indent, AnalyzerFrame::Other));
            }
            continue;
        }

        let fn_rest = trimmed
            .strip_prefix("async def ")
            .or_else(|| trimmed.strip_prefix("def "))?;
        let fn_name = parse_python_ident(fn_rest)?;

        if let Some(spec) = dec_fixture {
            if in_other || !dec_usefixtures.is_empty() {
                return None;
            }
            let owner_class = enclosing_class.map(|c| c.path.clone());
            let deps = parse_def_param_names(fn_rest, owner_class.is_some())?;
            fixtures.push(FixtureDef {
                name: spec.name.unwrap_or_else(|| fn_name.to_string()),
                owner_class,
                scope: spec.scope,
                autouse: spec.autouse,
                deps,
            });
        } else if !in_other && fn_name.starts_with("test") {
            let mut node_id = String::with_capacity(file_key.len() + fn_name.len() + 16);
            node_id.push_str(file_key);
            if let Some(cls) = enclosing_class {
                node_id.push_str("::");
                node_id.push_str(&cls.path);
            }
            node_id.push_str("::");
            node_id.push_str(fn_name);

            let owner_class = enclosing_class.map(|c| c.path.clone());
            let mut deps = parse_def_param_names(fn_rest, owner_class.is_some())?;
            if let Some(cls) = enclosing_class {
                deps.extend(cls.usefixtures.iter().cloned());
            }
            deps.extend(dec_usefixtures);
            tests.push(TestDef {
                node_id,
                owner_class,
                deps,
            });
        }

        scope_stack.push((stmt.indent, AnalyzerFrame::Other));
    }

    if pending_fixture.is_some() || !pending_usefixtures.is_empty() {
        return None;
    }

    let parsed_nodes: BTreeSet<&str> = tests.iter().map(|t| t.node_id.as_str()).collect();
    if parsed_nodes.len() != expected_test_nodes.len()
        || !expected_test_nodes
            .iter()
            .all(|n| parsed_nodes.contains(n.as_str()))
    {
        return None;
    }

    build_fixture_groups(&fixtures, &tests)
}

fn current_class_frame(stack: &[(usize, AnalyzerFrame)]) -> Option<&ClassScopeFrame> {
    stack.iter().rev().find_map(|(_, frame)| match frame {
        AnalyzerFrame::TestClass(cls) => Some(cls),
        AnalyzerFrame::Other => None,
    })
}

fn build_fixture_groups(fixtures: &[FixtureDef], tests: &[TestDef]) -> Option<Vec<Vec<String>>> {
    if tests.len() < 2 {
        return None;
    }

    // Index fixture definitions by name (both module-level and class-level).
    let mut by_name: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (idx, fix) in fixtures.iter().enumerate() {
        by_name.entry(fix.name.as_str()).or_default().push(idx);
    }

    // Resolve direct fixture deps conservatively: include both matching class-local
    // definitions (same or ancestor class) and matching module-level definitions so
    // fixture overrides calling `super`/parent fixtures never drop a scoped dependency.
    let resolve_dep_ids = |dep_name: &str, owner_class: Option<&str>| -> Vec<usize> {
        let Some(candidates) = by_name.get(dep_name) else {
            return Vec::new();
        };
        candidates
            .iter()
            .copied()
            .filter(|&fid| match (&fixtures[fid].owner_class, owner_class) {
                (None, _) => true,
                (Some(fix_cls), Some(req_cls)) => class_is_same_or_descendant(req_cls, fix_cls),
                (Some(_), None) => false,
            })
            .collect()
    };

    // Transitive scoped roots for requesting fixture `start_id` from class context `ctx_class`.
    let collect_scoped_roots =
        |dep_names: &BTreeSet<String>,
         ctx_class: Option<&str>,
         out: &mut BTreeSet<(usize, Option<String>)>| {
            let mut visited = vec![false; fixtures.len()];
            let mut stack: Vec<usize> = Vec::new();
            for name in dep_names {
                stack.extend(resolve_dep_ids(name, ctx_class));
            }
            while let Some(fid) = stack.pop() {
                if visited[fid] {
                    continue;
                }
                visited[fid] = true;
                let fix = &fixtures[fid];
                match fix.scope {
                    FixtureScope::Module => {
                        out.insert((fid, None));
                    }
                    FixtureScope::Class => {
                        if let Some(cls) = ctx_class {
                            out.insert((fid, Some(cls.to_string())));
                        }
                    }
                    FixtureScope::Function => {}
                }
                for dep in &fix.deps {
                    stack.extend(resolve_dep_ids(dep, ctx_class));
                }
            }
        };

    // Module-level `autouse=True` fixture that is module-scoped or transitively reaches a
    // module-scoped fixture binds every test in the file together.
    let mut global_class_autouse: Vec<usize> = Vec::new();
    for (fid, fix) in fixtures.iter().enumerate() {
        if !fix.autouse || fix.owner_class.is_some() {
            continue;
        }
        if fix.scope == FixtureScope::Module {
            return None;
        }
        let mut roots = BTreeSet::new();
        // Check transitive deps without a class context first to catch any Module root.
        let mut seed_deps = fix.deps.clone();
        seed_deps.insert(fix.name.clone());
        collect_scoped_roots(&seed_deps, None, &mut roots);
        if roots
            .iter()
            .any(|&(id, _)| fixtures[id].scope == FixtureScope::Module)
        {
            return None;
        }
        // Also check whether this module-level autouse fixture is/reaches a Class-scoped fixture.
        if fix.scope == FixtureScope::Class {
            global_class_autouse.push(fid);
        } else {
            let mut probe = BTreeSet::new();
            collect_scoped_roots(&fix.deps, Some("__probe__"), &mut probe);
            if probe
                .iter()
                .any(|&(id, _)| fixtures[id].scope == FixtureScope::Class)
            {
                global_class_autouse.push(fid);
            }
        }
    }

    let mut uf = UnionFind::new(tests.len());
    let mut root_owner: BTreeMap<(usize, Option<String>), usize> = BTreeMap::new();

    for (test_idx, test) in tests.iter().enumerate() {
        let mut roots: BTreeSet<(usize, Option<String>)> = BTreeSet::new();
        let ctx_class = test.owner_class.as_deref();
        collect_scoped_roots(&test.deps, ctx_class, &mut roots);

        if let Some(cls) = ctx_class {
            for &fid in &global_class_autouse {
                let fix = &fixtures[fid];
                if fix.scope == FixtureScope::Class {
                    roots.insert((fid, Some(cls.to_string())));
                }
                collect_scoped_roots(&fix.deps, Some(cls), &mut roots);
            }
            for (fid, fix) in fixtures.iter().enumerate() {
                if !fix.autouse {
                    continue;
                }
                let Some(ref fix_cls) = fix.owner_class else {
                    continue;
                };
                if !class_is_same_or_descendant(cls, fix_cls) {
                    continue;
                }
                match fix.scope {
                    FixtureScope::Module => {
                        roots.insert((fid, None));
                    }
                    FixtureScope::Class => {
                        roots.insert((fid, Some(cls.to_string())));
                    }
                    FixtureScope::Function => {}
                }
                collect_scoped_roots(&fix.deps, Some(cls), &mut roots);
            }
        }

        for root in roots {
            if let Some(&first_idx) = root_owner.get(&root) {
                uf.union(first_idx, test_idx);
            } else {
                root_owner.insert(root, test_idx);
            }
        }
    }

    let mut components: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for (idx, test) in tests.iter().enumerate() {
        let rep = uf.find(idx);
        components
            .entry(rep)
            .or_default()
            .push(test.node_id.clone());
    }
    if components.len() < 2 {
        return None;
    }

    let mut groups: Vec<Vec<String>> = components
        .into_values()
        .filter(|c| c.len() >= 2)
        .map(|mut c| {
            c.sort_unstable();
            c
        })
        .collect();
    groups.sort_unstable_by(|a, b| a[0].cmp(&b[0]));
    Some(groups)
}

fn class_is_same_or_descendant(candidate: &str, ancestor: &str) -> bool {
    candidate == ancestor
        || candidate
            .strip_prefix(ancestor)
            .is_some_and(|rest| rest.starts_with("::"))
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

/// Collect logical Python statements while preserving quoted string contents inside code
/// and skipping comments and standalone triple-quoted docstrings.
fn collect_logical_statements(source: &str) -> Option<Vec<LogicalStmt>> {
    let mut stmts = Vec::new();
    let mut buf = String::new();
    let mut stmt_indent = 0usize;
    let mut depth = 0usize;
    let mut in_triple: Option<(u8, bool)> = None; // (quote, inside_expr)
    let mut continued = false;

    for raw_line in source.lines() {
        let line_indent = leading_indent_width(raw_line);
        let bytes = raw_line.as_bytes();
        let mut i = 0usize;
        let mut processed = String::new();
        let mut hit_comment = false;

        while i < bytes.len() {
            if let Some((q, keep)) = in_triple {
                if bytes[i] == b'\\' {
                    let start_esc = i;
                    i += 1;
                    if let Some(ch) = raw_line[i..].chars().next() {
                        i += ch.len_utf8();
                    }
                    if keep {
                        processed.push_str(&raw_line[start_esc..i]);
                    }
                    continue;
                }
                if i + 2 < bytes.len() && bytes[i] == q && bytes[i + 1] == q && bytes[i + 2] == q {
                    if keep {
                        processed.push_str(&raw_line[i..i + 3]);
                    }
                    in_triple = None;
                    i += 3;
                    continue;
                }
                let ch = raw_line[i..].chars().next().unwrap_or(' ');
                if keep {
                    processed.push(ch);
                }
                i += ch.len_utf8();
                continue;
            }

            match bytes[i] {
                b'#' => {
                    hit_comment = true;
                    break;
                }
                b'"' | b'\'' => {
                    let q = bytes[i];
                    if i + 2 < bytes.len() && bytes[i + 1] == q && bytes[i + 2] == q {
                        let keep = depth > 0 || continued || !processed.trim().is_empty();
                        if keep {
                            processed.push_str(&raw_line[i..i + 3]);
                        }
                        in_triple = Some((q, keep));
                        i += 3;
                    } else {
                        let start = i;
                        i += 1;
                        let mut closed = false;
                        while i < bytes.len() {
                            if bytes[i] == b'\\' {
                                i += 1;
                                if let Some(ch) = raw_line[i..].chars().next() {
                                    i += ch.len_utf8();
                                }
                                continue;
                            }
                            if bytes[i] == q {
                                i += 1;
                                closed = true;
                                break;
                            }
                            let ch = raw_line[i..].chars().next().unwrap_or(' ');
                            i += ch.len_utf8();
                        }
                        if !closed {
                            return None;
                        }
                        processed.push_str(&raw_line[start..i]);
                    }
                }
                b'(' | b'[' | b'{' => {
                    depth += 1;
                    processed.push(bytes[i] as char);
                    i += 1;
                }
                b')' | b']' | b'}' => {
                    depth = depth.saturating_sub(1);
                    processed.push(bytes[i] as char);
                    i += 1;
                }
                _ => {
                    let ch = raw_line[i..].chars().next().unwrap_or(' ');
                    processed.push(ch);
                    i += ch.len_utf8();
                }
            }
        }

        let trimmed_end = processed.trim_end_matches([' ', '\t', '\r']);
        let line_cont = !hit_comment && in_triple.is_none() && trimmed_end.ends_with('\\');
        let piece = if line_cont {
            &trimmed_end[..trimmed_end.len() - 1]
        } else {
            trimmed_end
        };

        if buf.is_empty() {
            if piece.trim().is_empty() {
                continued = line_cont;
                continue;
            }
            stmt_indent = line_indent;
            buf.push_str(piece);
        } else if !piece.trim().is_empty() {
            buf.push(' ');
            buf.push_str(piece.trim_start());
        }

        continued = line_cont;
        if depth == 0 && !continued && in_triple.is_none() {
            let text = std::mem::take(&mut buf);
            stmts.push(LogicalStmt {
                indent: stmt_indent,
                text,
            });
        }
    }

    if in_triple.is_some() || depth > 0 {
        return None;
    }
    if !buf.trim().is_empty() {
        stmts.push(LogicalStmt {
            indent: stmt_indent,
            text: buf,
        });
    }
    Some(stmts)
}

fn strip_string_contents(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if matches!(bytes[i], b'"' | b'\'') {
            let Some((_, next_i)) = read_string_literal(s, i) else {
                out.push(' ');
                break;
            };
            out.push(' ');
            i = next_i;
            continue;
        }
        let ch = s[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn has_non_function_scope_string(stmt: &str) -> bool {
    let bytes = stmt.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if matches!(bytes[i], b'"' | b'\'') {
            let code_before = &stmt[..i];
            if let Some((content, next_i)) = read_string_literal(stmt, i) {
                if is_fixture_scope_assignment(
                    code_before,
                    content,
                    FixtureScopeCheck::AnyNonFunction,
                ) {
                    return true;
                }
                i = next_i;
                continue;
            }
            return true;
        }
        let ch = stmt[i..].chars().next().unwrap_or(' ');
        i += ch.len_utf8();
    }
    false
}

fn read_string_literal(s: &str, start: usize) -> Option<(&str, usize)> {
    let bytes = s.as_bytes();
    let q = *bytes.get(start)?;
    if !matches!(q, b'"' | b'\'') {
        return None;
    }
    if start + 2 < bytes.len() && bytes[start + 1] == q && bytes[start + 2] == q {
        let content_start = start + 3;
        let mut i = content_start;
        while i + 2 < bytes.len() {
            if bytes[i] == b'\\' {
                i += 1;
                if let Some(ch) = s[i..].chars().next() {
                    i += ch.len_utf8();
                }
                continue;
            }
            if bytes[i] == q && bytes[i + 1] == q && bytes[i + 2] == q {
                return Some((&s[content_start..i], i + 3));
            }
            let ch = s[i..].chars().next().unwrap_or(' ');
            i += ch.len_utf8();
        }
        return None;
    }
    let content_start = start + 1;
    let mut i = content_start;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 1;
            if let Some(ch) = s[i..].chars().next() {
                i += ch.len_utf8();
            }
            continue;
        }
        if bytes[i] == q {
            return Some((&s[content_start..i], i + 1));
        }
        let ch = s[i..].chars().next().unwrap_or(' ');
        i += ch.len_utf8();
    }
    None
}

fn parse_string_literal_exact(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    let (content, end) = read_string_literal(trimmed, 0)?;
    if trimmed[end..].trim().is_empty() && !content.contains('\\') {
        Some(content)
    } else {
        None
    }
}

fn parse_decorator_header(s: &str) -> Option<(&str, Option<&str>)> {
    let mut end = 0usize;
    for (idx, ch) in s.char_indices() {
        if ch.is_alphanumeric() || ch == '_' || ch == '.' {
            end = idx + ch.len_utf8();
        } else {
            break;
        }
    }
    if end == 0 {
        return None;
    }
    let callee = &s[..end];
    let rest = s[end..].trim_start();
    if rest.is_empty() {
        return Some((callee, None));
    }
    let inner = rest.strip_prefix('(')?;
    let close_idx = find_matching_paren(inner)?;
    if !inner[close_idx + 1..].trim().is_empty() {
        return None;
    }
    Some((callee, Some(&inner[..close_idx])))
}

fn is_usefixtures_callee(callee: &str) -> bool {
    callee == "usefixtures" || callee.ends_with(".usefixtures")
}

fn parse_fixture_spec(args_opt: Option<&str>) -> Option<FixtureSpec> {
    let Some(args_str) = args_opt else {
        return Some(FixtureSpec {
            scope: FixtureScope::Function,
            autouse: false,
            name: None,
        });
    };
    let mut scope = FixtureScope::Function;
    let mut autouse = false;
    let mut name: Option<String> = None;
    let mut saw_positional = false;

    for arg in split_top_level_commas(args_str)? {
        let arg = arg.trim();
        if arg.is_empty() {
            continue;
        }
        if arg.starts_with('*') {
            return None;
        }
        if let Some((k, v)) = split_top_level_eq(arg) {
            let key = k.trim();
            let val = v.trim();
            match key {
                "scope" => {
                    scope = parse_fixture_scope_literal(val)?;
                }
                "autouse" => {
                    autouse = match val {
                        "True" => true,
                        "False" => false,
                        _ => return None,
                    };
                }
                "name" => {
                    name = Some(parse_string_literal_exact(val)?.to_string());
                }
                "params" | "ids" => {}
                _ => return None,
            }
        } else {
            if saw_positional {
                return None;
            }
            saw_positional = true;
            scope = parse_fixture_scope_literal(arg)?;
        }
    }

    Some(FixtureSpec {
        scope,
        autouse,
        name,
    })
}

fn parse_fixture_scope_literal(raw: &str) -> Option<FixtureScope> {
    match parse_string_literal_exact(raw)? {
        "function" => Some(FixtureScope::Function),
        "class" => Some(FixtureScope::Class),
        "module" => Some(FixtureScope::Module),
        _ => None,
    }
}

fn parse_usefixtures_args(args_str: &str, out: &mut BTreeSet<String>) -> Option<()> {
    for arg in split_top_level_commas(args_str)? {
        let arg = arg.trim();
        if arg.is_empty() {
            continue;
        }
        let lit = parse_string_literal_exact(arg)?;
        out.insert(lit.to_string());
    }
    Some(())
}

fn parse_def_param_names(fn_rest: &str, skip_self_or_cls: bool) -> Option<BTreeSet<String>> {
    let name = parse_python_ident(fn_rest)?;
    let after_name = fn_rest.trim_start()[name.len()..].trim_start();
    let in_parens = after_name.strip_prefix('(')?;
    let close_idx = find_matching_paren(in_parens)?;
    let params_str = &in_parens[..close_idx];

    let mut params = BTreeSet::new();
    let mut is_first = true;
    for raw in split_top_level_commas(params_str)? {
        let item = raw.trim();
        if item.is_empty() || item == "/" || item == "*" {
            continue;
        }
        if item.starts_with('*') {
            is_first = false;
            continue;
        }
        let param_name = parse_python_ident(item)?;
        if is_first && skip_self_or_cls && matches!(param_name, "self" | "cls") {
            is_first = false;
            continue;
        }
        is_first = false;
        params.insert(param_name.to_string());
    }
    Some(params)
}

fn find_matching_paren(after_open: &str) -> Option<usize> {
    let bytes = after_open.as_bytes();
    let mut depth = 1usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if matches!(bytes[i], b'"' | b'\'') {
            let (_, next_i) = read_string_literal(after_open, i)?;
            i = next_i;
            continue;
        }
        match bytes[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                depth -= 1;
                if depth == 0 {
                    return if bytes[i] == b')' { Some(i) } else { None };
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn split_top_level_commas(s: &str) -> Option<Vec<&str>> {
    let bytes = s.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if matches!(bytes[i], b'"' | b'\'') {
            let (_, next_i) = read_string_literal(s, i)?;
            i = next_i;
            continue;
        }
        match bytes[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                depth = depth.checked_sub(1)?;
            }
            b',' if depth == 0 => {
                parts.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    if depth != 0 {
        return None;
    }
    parts.push(&s[start..]);
    Some(parts)
}

fn split_top_level_eq(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if matches!(bytes[i], b'"' | b'\'') {
            let (_, next_i) = read_string_literal(s, i)?;
            i = next_i;
            continue;
        }
        match bytes[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b'=' if depth == 0 => {
                let prev = i.checked_sub(1).and_then(|p| bytes.get(p)).copied();
                let next = bytes.get(i + 1).copied();
                if matches!(prev, Some(b'=' | b'!' | b'<' | b'>')) || next == Some(b'=') {
                    i += 1;
                    continue;
                }
                return Some((&s[..i], &s[i + 1..]));
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn contains_ident(s: &str, needle: &str) -> bool {
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let bytes = s.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = s[start..].find(needle) {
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

#[cfg(test)]
mod tests {
    use super::super::analysis::analyze_python_source;

    #[test]
    fn analyze_scoped_fixtures_should_group_only_module_fixture_consumers() {
        let src = r#"
import pytest

@pytest.fixture(scope="module")
def synthetic_dataset():
    return object()

class TestMeta:
    def test_schema(self, synthetic_dataset):
        assert synthetic_dataset is not None

    def test_eval(self, synthetic_dataset):
        assert synthetic_dataset is not None

    def test_fit(self, synthetic_dataset):
        assert synthetic_dataset is not None

class TestOther:
    def test_fast_a(self):
        assert True

    def test_fast_b(self):
        assert True

def test_standalone():
    assert True
"#;
        let analyzed = analyze_python_source(src, "tests/test_meta.py", false);
        assert!(analyzed.split_safe);
        assert_eq!(analyzed.test_nodes.len(), 6);
        assert_eq!(
            analyzed.fixture_groups,
            vec![vec![
                "tests/test_meta.py::TestMeta::test_eval".to_string(),
                "tests/test_meta.py::TestMeta::test_fit".to_string(),
                "tests/test_meta.py::TestMeta::test_schema".to_string(),
            ]]
        );
    }

    #[test]
    fn analyze_scoped_fixtures_should_follow_transitive_deps_and_merge_overlapping_groups() {
        let src = r#"
import pytest

@pytest.fixture(scope="module")
def m1():
    return 1

@pytest.fixture(scope="module")
def m2():
    return 2

@pytest.fixture
def wrap_m1(m1):
    return m1

def test_uses_wrap(wrap_m1): pass
def test_bridge(m1, m2): pass
def test_uses_m2(m2): pass
def test_free(): pass
"#;
        let analyzed = analyze_python_source(src, "tests/t.py", false);
        assert!(analyzed.split_safe);
        assert_eq!(
            analyzed.fixture_groups,
            vec![vec![
                "tests/t.py::test_bridge".to_string(),
                "tests/t.py::test_uses_m2".to_string(),
                "tests/t.py::test_uses_wrap".to_string(),
            ]]
        );
    }

    #[test]
    fn analyze_scoped_fixtures_should_keep_disjoint_module_and_class_scopes_separate() {
        let module_src = r#"
import pytest

@pytest.fixture(scope="module", params=[1, 2])
def m1(): return 1

@pytest.fixture(scope="module")
def m2(): return 2

def test_a(m1): pass
def test_b(m1): pass
def test_c(m2): pass
def test_d(m2): pass
"#;
        let analyzed = analyze_python_source(module_src, "tests/m.py", false);
        assert!(analyzed.split_safe);
        assert_eq!(
            analyzed.fixture_groups,
            vec![
                vec![
                    "tests/m.py::test_a".to_string(),
                    "tests/m.py::test_b".to_string()
                ],
                vec![
                    "tests/m.py::test_c".to_string(),
                    "tests/m.py::test_d".to_string()
                ],
            ]
        );

        let class_src = r#"
import pytest

@pytest.fixture(scope="class")
def cls_db(): return 1

class TestA:
    def test_1(self, cls_db): pass
    def test_2(self, cls_db): pass
    def test_free(self): pass

class TestB:
    def test_3(self, cls_db): pass
    def test_4(self, cls_db): pass
"#;
        let analyzed_cls = analyze_python_source(class_src, "tests/c.py", false);
        assert!(analyzed_cls.split_safe);
        assert_eq!(
            analyzed_cls.fixture_groups,
            vec![
                vec![
                    "tests/c.py::TestA::test_1".to_string(),
                    "tests/c.py::TestA::test_2".to_string(),
                ],
                vec![
                    "tests/c.py::TestB::test_3".to_string(),
                    "tests/c.py::TestB::test_4".to_string(),
                ],
            ]
        );
    }

    #[test]
    fn analyze_scoped_fixtures_should_honor_class_autouse_and_usefixtures() {
        let src = r#"
import pytest

@pytest.fixture(scope="module")
def shared(): return 1

class TestGroup:
    @pytest.fixture(scope="class", autouse=True)
    def setup_cls(self): pass

    def test_1(self): pass
    def test_2(self): pass

@pytest.mark.usefixtures("shared")
class TestMarked:
    def test_m1(self): pass
    def test_m2(self): pass

@pytest.mark.usefixtures("shared")
def test_fn(): pass

def test_independent(): pass
"#;
        let analyzed = analyze_python_source(src, "tests/u.py", false);
        assert!(analyzed.split_safe);
        assert_eq!(
            analyzed.fixture_groups,
            vec![
                vec![
                    "tests/u.py::TestGroup::test_1".to_string(),
                    "tests/u.py::TestGroup::test_2".to_string(),
                ],
                vec![
                    "tests/u.py::TestMarked::test_m1".to_string(),
                    "tests/u.py::TestMarked::test_m2".to_string(),
                    "tests/u.py::test_fn".to_string(),
                ],
            ]
        );
    }

    #[test]
    fn analyze_scoped_fixtures_should_support_aliased_multiline_and_utf8() {
        let src = r#"
from pytest import (
    fixture as fx,
)

π = 3.14

@fx(
    scope="module",
    name="db_café",
)
def _raw_db():
    return π

def test_café(
    db_café: float,
):
    assert db_café > 3

def test_über(db_café):
    assert db_café > 3

def test_plain():
    assert True
"#;
        let analyzed = analyze_python_source(src, "tests/utf8.py", false);
        assert!(analyzed.split_safe);
        assert_eq!(
            analyzed.fixture_groups,
            vec![vec![
                "tests/utf8.py::test_café".to_string(),
                "tests/utf8.py::test_über".to_string(),
            ]]
        );
    }

    #[test]
    fn analyze_scoped_fixtures_should_fallback_on_ambiguous_or_global_autouse_constructs() {
        let global_transitive_autouse = r#"
import pytest

@pytest.fixture(scope="module")
def db(): return 1

@pytest.fixture(autouse=True)
def reset(db): pass

def test_a(): pass
def test_b(): pass
"#;
        assert!(!analyze_python_source(global_transitive_autouse, "tests/a.py", false).split_safe);

        let dynamic_getfixture = r#"
import pytest

@pytest.fixture(scope="module")
def db(): return 1

def test_a(request):
    request.getfixturevalue("db")

def test_b(): pass
"#;
        assert!(!analyze_python_source(dynamic_getfixture, "tests/b.py", false).split_safe);

        let non_literal_usefixtures = r#"
import pytest

@pytest.fixture(scope="module")
def db(): return 1

FIXES = ("db",)

@pytest.mark.usefixtures(*FIXES)
def test_a(): pass

def test_b(): pass
"#;
        assert!(!analyze_python_source(non_literal_usefixtures, "tests/c.py", false).split_safe);

        let non_decorator_fixture = r#"
import pytest

def _db(): return 1
db = pytest.fixture(scope="module")(_db)

def test_a(db): pass
def test_b(): pass
"#;
        assert!(!analyze_python_source(non_decorator_fixture, "tests/d.py", false).split_safe);

        let dynamic_autouse = r#"
import pytest

FLAG = True

@pytest.fixture(scope="module", autouse=FLAG)
def db(): return 1

def test_a(): pass
def test_b(): pass
"#;
        assert!(!analyze_python_source(dynamic_autouse, "tests/e.py", false).split_safe);

        let pytestmark_usefixtures = r#"
import pytest

@pytest.fixture(scope="module")
def db(): return 1

pytestmark = pytest.mark.usefixtures("db")

def test_a(): pass
def test_b(): pass
"#;
        assert!(!analyze_python_source(pytestmark_usefixtures, "tests/f.py", false).split_safe);

        let positional_module_all_shared = r#"
import pytest

@pytest.fixture("module")
def db(): return 1

def test_a(db): pass
def test_b(db): pass
"#;
        assert!(
            !analyze_python_source(positional_module_all_shared, "tests/g.py", false).split_safe
        );

        // Issue #209: pytest.param(..., marks=pytest.mark.usefixtures("db"))
        let param_usefixtures = r#"
import pytest

@pytest.fixture(scope="module")
def db(): return 1

@pytest.mark.parametrize("x", [pytest.param(1, marks=pytest.mark.usefixtures("db"))])
def test_a(x): pass

def test_b(db): pass
def test_c(): pass
"#;
        assert!(!analyze_python_source(param_usefixtures, "tests/h.py", false).split_safe);

        // Issue #209: uncalled fixture alias with positional scope
        let uncalled_alias = r#"
import pytest

my_fix = pytest.fixture

@my_fix("module")
def db(): return 1

def test_a(db): pass
def test_b(db): pass
def test_c(): pass
"#;
        assert!(!analyze_python_source(uncalled_alias, "tests/i.py", false).split_safe);

        // Issue #209: _pytest.fixtures import with positional module scope
        let internal_fixtures_import = r#"
from _pytest.fixtures import fixture as my_fix

@my_fix("module")
def db(): return 1

def test_a(db): pass
def test_b(db): pass
def test_c(): pass
"#;
        let analysis = analyze_python_source(internal_fixtures_import, "tests/j.py", false);
        assert!(analysis.split_safe);
        assert_eq!(
            analysis.fixture_groups,
            vec![vec![
                "tests/j.py::test_a".to_string(),
                "tests/j.py::test_b".to_string(),
            ]]
        );
    }
}
