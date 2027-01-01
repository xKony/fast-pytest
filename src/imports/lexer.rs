/// Iterate over logical Python code lines with comments, string literals, and
/// triple-quoted strings stripped, joining trailing `\` line continuations.
///
/// Fast-paths lines without `#`, `"`, `'`, or active triple-quoted/continuation state
/// to avoid copying into a scratch buffer.
pub(crate) fn for_each_logical_code_line(source: &str, on_line: impl FnMut(&str)) {
    for_each_logical_code_line_with_all_strings(source, on_line, |_, _| {}, |_, _| {});
}

/// Iterate over logical Python code lines while also notifying `on_string(code_before, content)`
/// for each closed single-line string literal outside comments and triple-quoted strings.
///
/// `code_before` contains the stripped code preceding the string literal on the current line
/// (or the accumulated continuation prefix when the literal opens right after a `\` break).
#[cfg(test)]
fn for_each_logical_code_line_with_strings(
    source: &str,
    on_line: impl FnMut(&str),
    on_string: impl FnMut(&str, &str),
) {
    for_each_logical_code_line_with_all_strings(source, on_line, on_string, |_, _| {});
}

/// Iterate over logical Python code lines while also notifying `on_string(code_before, content)`
/// for closed single-line string literals and `on_triple(code_before, content)` for closed
/// triple-quoted string literals. `code_before` is the code preceding the opening quote on the
/// line where the literal opened (or the accumulated continuation prefix after a `\` break).
pub(crate) fn for_each_logical_code_line_with_all_strings(
    source: &str,
    mut on_line: impl FnMut(&str),
    mut on_string: impl FnMut(&str, &str),
    mut on_triple: impl FnMut(&str, &str),
) {
    let mut in_triple: Option<u8> = None;
    let mut continued = String::new();
    let mut code_chunk = String::new();
    let mut triple_content = String::new();
    let mut triple_code_before = String::new();

    for raw_line in source.lines() {
        let bytes = raw_line.as_bytes();
        if in_triple.is_none() && !bytes.iter().any(|&b| matches!(b, b'#' | b'"' | b'\'')) {
            let trimmed_end = raw_line.trim_end_matches([' ', '\t', '\r']);
            if let Some(without_bs) = trimmed_end.strip_suffix('\\') {
                continued.push_str(without_bs);
                continued.push(' ');
                continue;
            }
            if !continued.is_empty() {
                continued.push_str(raw_line);
                on_line(&continued);
                continued.clear();
            } else {
                on_line(raw_line);
            }
            continue;
        }

        code_chunk.clear();
        let len = bytes.len();
        let mut i = 0;
        let mut seg_start = 0;
        let mut hit_comment = false;

        while i < len {
            if let Some(q) = in_triple {
                if bytes[i] == b'\\' {
                    let end = raw_line[i + 1..]
                        .chars()
                        .next()
                        .map_or(i + 1, |c| i + 1 + c.len_utf8());
                    triple_content.push_str(&raw_line[i..end]);
                    i = end;
                    continue;
                }
                if i + 2 < len && bytes[i] == q && bytes[i + 1] == q && bytes[i + 2] == q {
                    in_triple = None;
                    on_triple(&triple_code_before, &triple_content);
                    triple_content.clear();
                    triple_code_before.clear();
                    i += 3;
                    seg_start = i;
                    continue;
                }
                let ch = raw_line[i..].chars().next().unwrap_or(' ');
                triple_content.push(ch);
                i += ch.len_utf8();
                continue;
            }

            match bytes[i] {
                b'#' => {
                    code_chunk.push_str(&raw_line[seg_start..i]);
                    seg_start = len;
                    hit_comment = true;
                    break;
                }
                b'"' | b'\'' => {
                    let q = bytes[i];
                    code_chunk.push_str(&raw_line[seg_start..i]);
                    if i + 2 < len && bytes[i + 1] == q && bytes[i + 2] == q {
                        in_triple = Some(q);
                        triple_code_before.clear();
                        if !continued.is_empty() && code_chunk.trim().is_empty() {
                            triple_code_before.push_str(&continued);
                        } else {
                            triple_code_before.push_str(&code_chunk);
                        }
                        triple_content.clear();
                        i += 3;
                        seg_start = len;
                    } else {
                        // Skip single-line string literal contents while exposing them to `on_string`.
                        let content_start = i + 1;
                        let mut content_end = None;
                        i = content_start;
                        while i < len {
                            if bytes[i] == b'\\' {
                                i = (i + 2).min(len);
                                continue;
                            }
                            if bytes[i] == q {
                                content_end = Some(i);
                                i += 1;
                                break;
                            }
                            i += 1;
                        }
                        if let Some(end) = content_end {
                            let code_before =
                                if !continued.is_empty() && code_chunk.trim().is_empty() {
                                    continued.as_str()
                                } else {
                                    code_chunk.as_str()
                                };
                            on_string(code_before, &raw_line[content_start..end]);
                        }
                        code_chunk.push(' ');
                        seg_start = i;
                    }
                }
                _ => {
                    i += 1;
                }
            }
        }

        if in_triple.is_none() && seg_start < len {
            code_chunk.push_str(&raw_line[seg_start..]);
        }

        let trimmed_end = code_chunk.trim_end_matches([' ', '\t', '\r']);
        if in_triple.is_none() && !hit_comment && trimmed_end.ends_with('\\') {
            let without_bs = &trimmed_end[..trimmed_end.len() - 1];
            continued.push_str(without_bs);
            continued.push(' ');
            continue;
        }

        if !continued.is_empty() {
            continued.push_str(&code_chunk);
            on_line(&continued);
            continued.clear();
        } else {
            on_line(&code_chunk);
        }
    }

    if !continued.is_empty() {
        on_line(&continued);
    }
}

/// Split a logical Python line on `;` separators that lie outside single- or double-quoted strings.
pub(crate) fn split_unquoted_semicolons(line: &str) -> Vec<&str> {
    let bytes = line.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0;
    let mut i = 0;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        if let Some(q) = quote {
            if bytes[i] == b'\\' {
                i = (i + 2).min(bytes.len());
                continue;
            }
            if bytes[i] == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        match bytes[i] {
            b'\'' | b'"' => {
                quote = Some(bytes[i]);
                i += 1;
            }
            b';' => {
                parts.push(&line[start..i]);
                start = i + 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    parts.push(&line[start..]);
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn for_each_logical_code_line_with_strings_should_handle_fast_path_and_continuations() {
        let src = "\
import alpha
x = 'hello' # comment
y = \"\"\"
multi
\"\"\"
@pytest.fixture(scope = \\
    \"module\")
def f(): pass
";
        let mut lines = Vec::new();
        let mut strings = Vec::new();
        for_each_logical_code_line_with_strings(
            src,
            |line| lines.push(line.to_string()),
            |before, content| strings.push((before.trim().to_string(), content.to_string())),
        );
        assert!(lines.contains(&"import alpha".to_string()));
        assert!(lines.contains(&"def f(): pass".to_string()));
        assert_eq!(
            strings,
            vec![
                ("x =".to_string(), "hello".to_string()),
                ("@pytest.fixture(scope =".to_string(), "module".to_string()),
            ]
        );
    }

    #[test]
    fn triple_quoted_string_with_multibyte_utf8_escape_should_not_panic() {
        let src = "doc = \"\"\"\\é\"\"\"\npath = r\"\"\"C:\\über\\file\"\"\"\nimport ok\n";
        let mut lines = Vec::new();
        let mut triples = Vec::new();
        for_each_logical_code_line_with_all_strings(
            src,
            |line| lines.push(line.to_string()),
            |_, _| {},
            |_, content| triples.push(content.to_string()),
        );
        assert!(lines.contains(&"import ok".to_string()));
        assert_eq!(
            triples,
            vec!["\\é".to_string(), "C:\\über\\file".to_string()]
        );
    }
}
