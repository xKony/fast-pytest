//! Conservative static parser for top-level literal `collect_ignore` / `collect_ignore_glob`.

fn taint_collect_ignore_line(
    line: &str,
    scopes: &[CollectIgnoreScope],
    ignore: &mut Vec<String>,
    ignore_glob: &mut Vec<String>,
    ignore_tainted: &mut bool,
    glob_tainted: &mut bool,
) -> bool {
    scan_collect_ignore_line(line, scopes.last().copied(), |is_glob| {
        if is_glob {
            ignore_glob.clear();
            *glob_tainted = true;
        } else {
            ignore.clear();
            *ignore_tainted = true;
        }
    })
}

/// Statically parse top-level literal `collect_ignore` and `collect_ignore_glob`
/// definitions from `conftest.py`.
///
/// Only literal top-level assignments and literal top-level `+=` / `.append(...)`
/// updates are kept. Conditional or dynamic mutations, item mutations, and non-literal
/// updates conservatively disable static filtering for that variable so pytest's runtime
/// hook remains authoritative. Function-local plain reassignments do not clear the
/// module-level list.
pub(super) fn parse_conftest_collect_ignores(source: &str) -> (Vec<String>, Vec<String>) {
    if !source.contains("collect_ignore") {
        return (Vec::new(), Vec::new());
    }

    let mut ignore = Vec::new();
    let mut ignore_glob = Vec::new();
    let mut ignore_tainted = false;
    let mut glob_tainted = false;
    let mut scopes: Vec<CollectIgnoreScope> = Vec::new();

    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        // Skip leading blank lines and comments while tracking line-start column.
        let line_start = i;
        while i < len && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        let indent = i - line_start;
        if i >= len {
            break;
        }
        if bytes[i] == b'\r' || bytes[i] == b'\n' {
            i += 1;
            continue;
        }
        if bytes[i] == b'#' {
            i = skip_to_eol(bytes, i);
            continue;
        }
        pop_collect_ignore_scopes(&mut scopes, indent);
        let line_end = find_eol(bytes, i);
        let line = &source[i..line_end];
        let trimmed = line.trim();
        if try_skip_triple_string(bytes, i).is_some() {
            i = skip_statement_lines(bytes, i);
            continue;
        }

        if is_global_collect_ignore_declaration(trimmed) {
            mark_global_collect_ignore_declaration(trimmed, &mut scopes);
            i = skip_statement_lines(bytes, i);
            continue;
        }

        // Check for column-0 assignments / updates to `collect_ignore` or `collect_ignore_glob`.
        if indent == 0 {
            if let Some((is_glob, after_name)) = match_collect_ignore_var(source, i) {
                let target = if is_glob {
                    &mut ignore_glob
                } else {
                    &mut ignore
                };
                let tainted = if is_glob {
                    &mut glob_tainted
                } else {
                    &mut ignore_tainted
                };
                let mut p = skip_inline_ws(bytes, after_name);

                // Optional simple type annotation, e.g. `collect_ignore: list[str] = [...]`.
                if p < len && bytes[p] == b':' {
                    p = skip_type_annotation_to_eq(bytes, p + 1);
                }

                if p < len && bytes[p] == b'=' && bytes.get(p + 1) != Some(&b'=') {
                    p += 1;
                    if let Some((items, end_pos)) = parse_py_string_sequence(source, p) {
                        if !*tainted {
                            *target = items;
                        }
                        i = end_pos;
                        continue;
                    }
                    // Dynamic top-level reassignment replaces any earlier static list.
                    target.clear();
                    *tainted = true;
                    i = skip_statement_lines(bytes, p);
                    continue;
                } else if p + 1 < len && bytes[p] == b'+' && bytes[p + 1] == b'=' {
                    p += 2;
                    if let Some((items, end_pos)) = parse_py_string_sequence(source, p) {
                        if !*tainted {
                            target.extend(items);
                        }
                        i = end_pos;
                        continue;
                    }
                    target.clear();
                    *tainted = true;
                    i = skip_statement_lines(bytes, p);
                    continue;
                } else if source[p..].starts_with(".append(") {
                    let arg_start = p + ".append(".len();
                    if let Some((item, end_pos)) = parse_single_append_string(source, arg_start) {
                        if !*tainted {
                            target.push(item);
                        }
                        i = end_pos;
                        continue;
                    }
                    target.clear();
                    *tainted = true;
                    i = skip_statement_lines(bytes, p);
                    continue;
                } else if has_mutating_collect_ignore_op(&source[p..]) {
                    target.clear();
                    *tainted = true;
                    i = skip_statement_lines(bytes, i);
                    continue;
                }
            }
        }

        if !is_scope_header_line(trimmed)
            && taint_collect_ignore_line(
                line,
                &scopes,
                &mut ignore,
                &mut ignore_glob,
                &mut ignore_tainted,
                &mut glob_tainted,
            )
        {
            i = skip_statement_lines(bytes, i);
            continue;
        }

        if is_function_header(trimmed) {
            scopes.push(CollectIgnoreScope {
                indent,
                kind: CollectIgnoreScopeKind::Function,
                global_ignore: false,
                global_ignore_glob: false,
            });
        } else if trimmed.starts_with("class ") {
            scopes.push(CollectIgnoreScope {
                indent,
                kind: CollectIgnoreScopeKind::Class,
                global_ignore: false,
                global_ignore_glob: false,
            });
        }
        i = skip_statement_lines(bytes, i);
    }

    (ignore, ignore_glob)
}

#[derive(Debug, Clone, Copy)]
enum CollectIgnoreScopeKind {
    Function,
    Class,
}

#[derive(Debug, Clone, Copy)]
struct CollectIgnoreScope {
    indent: usize,
    kind: CollectIgnoreScopeKind,
    global_ignore: bool,
    global_ignore_glob: bool,
}

fn pop_collect_ignore_scopes(scopes: &mut Vec<CollectIgnoreScope>, indent: usize) {
    while let Some(top) = scopes.last() {
        if indent <= top.indent {
            scopes.pop();
        } else {
            break;
        }
    }
}

fn is_scope_header_line(trimmed: &str) -> bool {
    is_function_header(trimmed) || trimmed.starts_with("class ")
}

fn is_function_header(trimmed: &str) -> bool {
    trimmed.starts_with("def ") || trimmed.starts_with("async def ")
}

fn is_global_collect_ignore_declaration(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix("global ") else {
        return false;
    };
    rest.split([',', ' ', '\t'])
        .map(str::trim)
        .any(|name| name == "collect_ignore" || name == "collect_ignore_glob")
}

fn mark_global_collect_ignore_declaration(trimmed: &str, scopes: &mut [CollectIgnoreScope]) {
    let Some(scope) = scopes
        .iter_mut()
        .rev()
        .find(|scope| matches!(scope.kind, CollectIgnoreScopeKind::Function))
    else {
        return;
    };
    let Some(rest) = trimmed.strip_prefix("global ") else {
        return;
    };
    for name in rest.split([',', ' ', '\t']).map(str::trim) {
        match name {
            "collect_ignore" => scope.global_ignore = true,
            "collect_ignore_glob" => scope.global_ignore_glob = true,
            _ => {}
        }
    }
}

/// Returns true if `line` taints at least one collect-ignore variable, invoking `taint`.
fn scan_collect_ignore_line(
    line: &str,
    local_scope: Option<CollectIgnoreScope>,
    mut taint: impl FnMut(bool),
) -> bool {
    let mut any_tainted = false;
    for (is_glob, start, after) in find_collect_ignore_occurrences(line) {
        if collect_ignore_occurrence_taints(line, start, after, is_glob, local_scope) {
            taint(is_glob);
            any_tainted = true;
        }
    }
    any_tainted
}

fn collect_ignore_occurrence_taints(
    line: &str,
    start: usize,
    after: &str,
    is_glob: bool,
    local_scope: Option<CollectIgnoreScope>,
) -> bool {
    let code_before = line[..start].trim_end();
    let before_trim = code_before.trim_start();

    // `del collect_ignore` / `del collect_ignore[...]`
    let is_del = before_trim.strip_suffix("del").is_some_and(|prefix| {
        prefix.is_empty()
            || prefix
                .chars()
                .next_back()
                .is_none_or(|c| !(c.is_alphanumeric() || c == '_'))
    });
    let statement_boundary = before_trim.is_empty()
        || matches!(before_trim.chars().next_back(), Some(':' | ';'))
        || is_del;
    if !statement_boundary {
        return false;
    }

    let after = after.trim_start();
    let local_binding = match local_scope {
        Some(scope) => match scope.kind {
            CollectIgnoreScopeKind::Function => {
                if is_glob {
                    !scope.global_ignore_glob
                } else {
                    !scope.global_ignore
                }
            }
            CollectIgnoreScopeKind::Class => true,
        },
        None => false,
    };

    if is_del {
        return !matches!(
            local_scope.map(|scope| scope.kind),
            Some(CollectIgnoreScopeKind::Class)
        );
    }

    let is_plain_assignment =
        after.starts_with('=') && !after.starts_with("==") && !after.starts_with("=>");
    let is_augmented_assignment = starts_with_augmented_assignment(after);
    if is_plain_assignment || is_augmented_assignment {
        return !local_binding;
    }

    if after.starts_with('[') {
        return collect_ignore_subscript_assigns(after);
    }

    if let Some(after_dot) = after.strip_prefix('.') {
        let method_len = after_dot
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .map(char::len_utf8)
            .sum::<usize>();
        let method = &after_dot[..method_len];
        let rest = after_dot[method_len..].trim_start();
        if rest.starts_with('(') && is_mutating_collect_ignore_method(method) {
            return true;
        }
    }

    false
}

fn starts_with_augmented_assignment(after: &str) -> bool {
    const OPERATORS: &[&str] = &[
        "+=", "-=", "*=", "/=", "//=", "%=", "**=", "@=", "&=", "|=", "^=", "<<=", ">>=",
    ];
    OPERATORS.iter().any(|op| after.starts_with(op))
}

fn collect_ignore_subscript_assigns(after: &str) -> bool {
    let mut depth = 0usize;
    let chars = after.char_indices();
    for (idx, ch) in chars {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    let rest = after[idx + ch.len_utf8()..].trim_start();
                    return (rest.starts_with('=') && !rest.starts_with("=="))
                        || starts_with_augmented_assignment(rest);
                }
            }
            _ => {}
        }
    }
    false
}

fn is_mutating_collect_ignore_method(method: &str) -> bool {
    matches!(
        method,
        "append"
            | "extend"
            | "insert"
            | "remove"
            | "clear"
            | "pop"
            | "discard"
            | "add"
            | "update"
            | "difference_update"
            | "intersection_update"
            | "symmetric_difference_update"
            | "sort"
            | "reverse"
            | "__setitem__"
            | "__delitem__"
            | "__iadd__"
            | "__imul__"
    )
}

fn find_collect_ignore_occurrences(line: &str) -> Vec<(bool, usize, &str)> {
    let mut occurrences = Vec::new();
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut quote: Option<u8> = None;
    while i < len {
        if let Some(q) = quote {
            if bytes[i] == b'\\' {
                i = (i + 2).min(len);
                continue;
            }
            if bytes[i] == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if bytes[i] == b'#' {
            break;
        }
        if matches!(bytes[i], b'"' | b'\'') {
            quote = Some(bytes[i]);
            i += 1;
            continue;
        }
        if bytes[i] == b'c' {
            for (name, is_glob) in [("collect_ignore_glob", true), ("collect_ignore", false)] {
                if bytes[i..].starts_with(name.as_bytes()) {
                    let end = i + name.len();
                    let before_ok = i == 0
                        || !line[..i]
                            .chars()
                            .next_back()
                            .is_some_and(|c| c.is_alphanumeric() || c == '_');
                    let after_ok = end == len
                        || !line[end..]
                            .chars()
                            .next()
                            .is_some_and(|c| c.is_alphanumeric() || c == '_');
                    if before_ok && after_ok {
                        occurrences.push((is_glob, i, &line[end..]));
                        i = end;
                        break;
                    }
                }
            }
            if i < len && bytes[i] == b'c' {
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    occurrences
}

fn match_collect_ignore_var(source: &str, start: usize) -> Option<(bool, usize)> {
    let rest = &source[start..];
    for (name, is_glob) in [("collect_ignore_glob", true), ("collect_ignore", false)] {
        if let Some(after) = rest.strip_prefix(name) {
            if !after
                .chars()
                .next()
                .is_some_and(|c| c.is_alphanumeric() || c == '_')
            {
                return Some((is_glob, start + name.len()));
            }
        }
    }
    None
}

fn has_mutating_collect_ignore_op(after: &str) -> bool {
    after.starts_with(".remove(")
        || after.starts_with(".clear(")
        || after.starts_with(".pop(")
        || after.starts_with(".discard(")
}

fn find_eol(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
        i += 1;
    }
    i
}

fn skip_to_eol(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i] != b'\n' {
        i += 1;
    }
    if i < bytes.len() {
        i + 1
    } else {
        i
    }
}

fn skip_inline_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    i
}

fn skip_ws_and_comments(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            b'#' => i = skip_to_eol(bytes, i),
            _ => break,
        }
    }
    i
}

fn try_skip_triple_string(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    // Allow optional string prefix like `r"""` or `u"""`.
    while i < bytes.len() && matches!(bytes[i], b'r' | b'R' | b'u' | b'U') {
        i += 1;
    }
    if i + 2 >= bytes.len() {
        return None;
    }
    let q = bytes[i];
    if !matches!(q, b'"' | b'\'') || bytes[i + 1] != q || bytes[i + 2] != q {
        return None;
    }
    i += 3;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i = (i + 2).min(bytes.len());
            continue;
        }
        if i + 2 < bytes.len() && bytes[i] == q && bytes[i + 1] == q && bytes[i + 2] == q {
            return Some(i + 3);
        }
        i += 1;
    }
    Some(bytes.len())
}

fn skip_statement_lines(bytes: &[u8], mut i: usize) -> usize {
    let mut depth = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'#' => {
                i = skip_to_eol(bytes, i);
                if depth == 0 {
                    return i;
                }
            }
            b'"' | b'\'' => {
                if let Some(end) = try_skip_triple_string(bytes, i) {
                    i = end;
                } else {
                    let q = bytes[i];
                    i += 1;
                    while i < bytes.len() && bytes[i] != b'\n' {
                        if bytes[i] == b'\\' {
                            i = (i + 2).min(bytes.len());
                            continue;
                        }
                        if bytes[i] == q {
                            i += 1;
                            break;
                        }
                        i += 1;
                    }
                }
            }
            b'(' | b'[' | b'{' => {
                depth += 1;
                i += 1;
            }
            b')' | b']' | b'}' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'\n' => {
                i += 1;
                if depth == 0 {
                    return i;
                }
            }
            _ => i += 1,
        }
    }
    i
}

fn skip_type_annotation_to_eq(bytes: &[u8], mut i: usize) -> usize {
    let mut depth = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\n' | b'\r' | b'#' if depth == 0 => return i,
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b'=' if depth == 0 => return i,
            _ => {}
        }
        i += 1;
    }
    i
}

fn parse_py_string_literal(source: &str, start: usize) -> Option<(String, usize)> {
    let bytes = source.as_bytes();
    let mut i = start;
    let mut is_raw = false;
    while i < bytes.len() && matches!(bytes[i], b'r' | b'R' | b'u' | b'U') {
        if matches!(bytes[i], b'r' | b'R') {
            is_raw = true;
        }
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    let q = bytes[i];
    if !matches!(q, b'"' | b'\'') {
        return None;
    }
    // Reject triple-quoted strings here so only simple single-line literal entries match.
    if i + 2 < bytes.len() && bytes[i + 1] == q && bytes[i + 2] == q {
        return None;
    }
    i += 1;
    let mut out = String::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' || b == b'\r' {
            return None;
        }
        if b == b'\\' {
            if is_raw {
                let next = bytes.get(i + 1)?;
                if *next == q || *next == b'\\' {
                    out.push('\\');
                    out.push(*next as char);
                    i += 2;
                    continue;
                }
                out.push('\\');
                i += 1;
                continue;
            }
            let next = source[i + 1..].chars().next()?;
            match next {
                '\\' => out.push('\\'),
                '"' => out.push('"'),
                '\'' => out.push('\''),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                _ => return None,
            }
            i += 1 + next.len_utf8();
            continue;
        }
        if b == q {
            return Some((out, i + 1));
        }
        let ch = source[i..].chars().next()?;
        out.push(ch);
        i += ch.len_utf8();
    }
    None
}

fn parse_py_string_sequence(source: &str, start: usize) -> Option<(Vec<String>, usize)> {
    let bytes = source.as_bytes();
    let mut i = skip_inline_ws(bytes, start);
    let close = match bytes.get(i)? {
        b'[' => b']',
        b'(' => b')',
        b'{' => b'}',
        _ => return None,
    };
    i += 1;
    let mut items = Vec::new();
    loop {
        i = skip_ws_and_comments(bytes, i);
        if i >= bytes.len() {
            return None;
        }
        if bytes[i] == close {
            i += 1;
            break;
        }
        let (item, next_i) = parse_py_string_literal(source, i)?;
        items.push(item);
        i = skip_ws_and_comments(bytes, next_i);
        if i >= bytes.len() {
            return None;
        }
        if bytes[i] == b',' {
            i += 1;
        } else if bytes[i] == close {
            i += 1;
            break;
        } else {
            // Reject implicit concatenation, inline `if`, comprehensions, or `+` expressions.
            return None;
        }
    }
    // Require only whitespace or a trailing comment after the closing delimiter.
    let tail = skip_inline_ws(bytes, i);
    if tail < bytes.len() && !matches!(bytes[tail], b'\r' | b'\n' | b'#') {
        return None;
    }
    Some((items, skip_to_eol(bytes, tail)))
}

fn parse_single_append_string(source: &str, start: usize) -> Option<(String, usize)> {
    let bytes = source.as_bytes();
    let i = skip_ws_and_comments(bytes, start);
    let (item, next_i) = parse_py_string_literal(source, i)?;
    let mut p = skip_ws_and_comments(bytes, next_i);
    if bytes.get(p) != Some(&b')') {
        return None;
    }
    p = skip_inline_ws(bytes, p + 1);
    if p < bytes.len() && !matches!(bytes[p], b'\r' | b'\n' | b'#') {
        return None;
    }
    Some((item, skip_to_eol(bytes, p)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_conftest_collect_ignores_should_handle_literals_and_skip_dynamic_cases() {
        let src = r#"
"""Docstring mentioning collect_ignore = ['not_real.py']"""
# collect_ignore = ["commented.py"]
collect_ignore: list[str] = [
    "test_ig_1.py",  # ignored file
    'sub/test_ig_2.py',
]
collect_ignore += ["ignored_dir"]
collect_ignore.append("test_extra.py")
collect_ignore_glob = ["*_slow.py", r"legacy/*"]
"#;
        let (ignore, ignore_glob) = parse_conftest_collect_ignores(src);
        assert_eq!(
            ignore,
            vec![
                "test_ig_1.py",
                "sub/test_ig_2.py",
                "ignored_dir",
                "test_extra.py"
            ]
        );
        assert_eq!(ignore_glob, vec!["*_slow.py", "legacy/*"]);

        // Conditional assignment (with or without prior top-level assignment) is conservative.
        let conditional_only = r#"
if sys.platform == "win32":
    collect_ignore = ["test_posix.py"]
"#;
        assert!(parse_conftest_collect_ignores(conditional_only)
            .0
            .is_empty());

        let conditional_overwrite = r#"
collect_ignore = ["test_ig_1.py"]
if sys.platform == "win32":
    collect_ignore = ["test_posix.py"]
"#;
        assert!(parse_conftest_collect_ignores(conditional_overwrite)
            .0
            .is_empty());

        // Dynamic/tainted assignment must not produce stale static exclusions.
        let dynamic_src = r#"
collect_ignore = ["test_a.py"]
collect_ignore = [get_ignored()]
"#;
        assert!(parse_conftest_collect_ignores(dynamic_src).0.is_empty());

        let conditional_remove = r#"
collect_ignore = ["test_a.py"]
if keep_a:
    collect_ignore.remove("test_a.py")
"#;
        assert!(parse_conftest_collect_ignores(conditional_remove)
            .0
            .is_empty());
    }

    #[test]
    fn collect_ignore_dynamic_conditional_append_and_item_mutations_should_taint() {
        let dynamic_append = r#"
collect_ignore = ["test_a.py"]
collect_ignore.append(name)
"#;
        assert!(parse_conftest_collect_ignores(dynamic_append).0.is_empty());

        let conditional_append = r#"
collect_ignore = ["test_a.py"]
if True:
    collect_ignore.append("test_b.py")
"#;
        assert!(parse_conftest_collect_ignores(conditional_append)
            .0
            .is_empty());

        let conditional_inline =
            "collect_ignore = ['test_a.py']\nif True: collect_ignore.append('test_b.py')\n";
        assert!(parse_conftest_collect_ignores(conditional_inline)
            .0
            .is_empty());

        let del_item = "collect_ignore = ['test_a.py']\ndel collect_ignore[0]\n";
        assert!(parse_conftest_collect_ignores(del_item).0.is_empty());

        let assign_item = "collect_ignore = ['test_a.py']\ncollect_ignore[0] = 'test_b.py'\n";
        assert!(parse_conftest_collect_ignores(assign_item).0.is_empty());

        let non_literal_iadd =
            "collect_ignore = ['test_a.py']\nEXTRA = ['test_b.py']\ncollect_ignore += EXTRA\n";
        assert!(parse_conftest_collect_ignores(non_literal_iadd)
            .0
            .is_empty());
    }

    #[test]
    fn collect_ignore_function_local_reassignment_should_not_clear_module_list() {
        let src = r#"
collect_ignore = ["test_a.py"]
def helper():
    collect_ignore = ["local"]
"#;
        let (ignore, _) = parse_conftest_collect_ignores(src);
        assert_eq!(ignore, vec!["test_a.py".to_string()]);

        let with_global = r#"
collect_ignore = ["test_a.py"]
def helper():
    global collect_ignore
    collect_ignore = ["local"]
"#;
        assert!(parse_conftest_collect_ignores(with_global).0.is_empty());
    }
}
