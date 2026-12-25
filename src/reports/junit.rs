use std::borrow::Cow;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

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
fn merge_junit_xml(xml_documents: &[String]) -> String {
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
fn unescape_xml_attr(raw: &str) -> Cow<'_, str> {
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
