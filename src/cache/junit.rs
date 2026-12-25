//! Per-file and per-test duration extraction from pytest JUnit XML reports.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};

use super::target_file_key;
use crate::reports::{find_tag_end, for_each_xml_attr};

/// Per-file and per-test durations parsed from a shard's JUnit XML output.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ParsedJunitDurations {
    /// Total duration per normalized test file key (e.g. `"tests/test_a.py"`).
    pub file_durations: BTreeMap<String, f64>,
    /// Total duration per base pytest node ID (e.g. `"tests/test_a.py::test_fn"` or
    /// `"tests/test_a.py::TestClass::test_method"`), with parametrized variants
    /// (`test_fn[...]`) summed under their base node ID.
    pub test_durations: BTreeMap<String, f64>,
}

/// Parse per-file and per-test durations from pytest's JUnit XML output.
///
/// Maps each `<testcase ... classname="..." name="..." time="...">` (or `file="..."`)
/// back to the matching file key from `shard_targets` (which may contain plain file
/// paths or split `file.py::node_id` targets) using pre-indexed lookups.
pub fn parse_junit_durations(xml: &str, shard_targets: &[String]) -> ParsedJunitDurations {
    let mut parsed = ParsedJunitDurations::default();

    // Index normalized file keys -> (file_key, dotted module path) for O(depth) lookup.
    let mut file_index: HashMap<&str, (&str, String)> = HashMap::with_capacity(shard_targets.len());
    // Index exact dotted module paths (e.g. "tests.unit.test_math") -> file key.
    let mut module_index: HashMap<String, &str> = HashMap::with_capacity(shard_targets.len());
    // Index dot-separated module suffixes (e.g. "unit.test_math", "test_math") -> file key.
    let mut suffix_index: HashMap<String, &str> = HashMap::new();

    for target in shard_targets {
        let key = target_file_key(target);
        if file_index.contains_key(key) {
            continue;
        }
        let dotted = key.strip_suffix(".py").unwrap_or(key).replace('/', ".");
        let mut rest = dotted.as_str();
        while let Some(dot) = rest.find('.') {
            rest = &rest[dot + 1..];
            if !rest.is_empty() {
                suffix_index.entry(rest.to_string()).or_insert(key);
            }
        }
        module_index.insert(dotted.clone(), key);
        file_index.insert(key, (key, dotted));
    }

    let mut cursor = xml;
    while let Some(lt_rel) = cursor.find('<') {
        let rest = &cursor[lt_rel..];
        if let Some(after_cdata) = rest.strip_prefix("<![CDATA[") {
            cursor = after_cdata
                .find("]]>")
                .map_or("", |i| &after_cdata[i + 3..]);
            continue;
        }
        if let Some(after_comment) = rest.strip_prefix("<!--") {
            cursor = after_comment
                .find("-->")
                .map_or("", |i| &after_comment[i + 3..]);
            continue;
        }
        if let Some(skip_tag) = matched_skip_xml_tag(rest) {
            cursor = skip_xml_element(rest, skip_tag);
            continue;
        }
        if !is_xml_open_tag(rest, "testcase") {
            cursor = find_tag_end(rest).map_or(&rest[1..], |end| &rest[end + 1..]);
            continue;
        }
        let Some(end) = find_tag_end(rest) else {
            break;
        };
        let tag = &rest[..end];
        cursor = &rest[end + 1..];

        let mut time_attr: Option<Cow<'_, str>> = None;
        let mut classname_attr: Option<Cow<'_, str>> = None;
        let mut file_attr: Option<Cow<'_, str>> = None;
        let mut name_attr: Option<Cow<'_, str>> = None;
        for_each_xml_attr(tag, |attr, val| match attr {
            "time" => time_attr = Some(val),
            "classname" => classname_attr = Some(val),
            "file" => file_attr = Some(val),
            "name" => name_attr = Some(val),
            _ => {}
        });

        let Some(time_str) = time_attr else {
            continue;
        };
        let Ok(secs) = time_str.as_ref().parse::<f64>() else {
            continue;
        };
        if !secs.is_finite() || secs < 0.0 {
            continue;
        }

        let matched = file_attr
            .as_deref()
            .and_then(|raw| match_file_attr(raw, &file_index))
            .map(|(key, dotted)| {
                let class_suffix = classname_attr
                    .as_deref()
                    .and_then(|cn| extract_class_suffix(cn, dotted))
                    .unwrap_or("");
                (key, class_suffix)
            })
            .or_else(|| {
                let classname = classname_attr.as_deref()?;
                match_classname_attr(classname, &module_index, &suffix_index)
            });

        if let Some((key, class_suffix)) = matched {
            *parsed.file_durations.entry(key.to_string()).or_insert(0.0) += secs;

            if let Some(raw_name) = name_attr.as_deref() {
                if let Some(node_id) = build_base_node_id(key, class_suffix, raw_name) {
                    *parsed.test_durations.entry(node_id).or_insert(0.0) += secs;
                }
            }
        }
    }

    parsed
}

const SKIP_XML_ELEMENTS: &[&str] = &["system-out", "system-err", "failure", "error", "skipped"];

fn is_xml_open_tag(rest: &str, tag_name: &str) -> bool {
    let Some(after_lt) = rest.strip_prefix('<') else {
        return false;
    };
    let Some(after_name) = after_lt.strip_prefix(tag_name) else {
        return false;
    };
    matches!(
        after_name.as_bytes().first().copied(),
        Some(b' ' | b'\t' | b'\r' | b'\n' | b'>' | b'/')
    )
}

fn matched_skip_xml_tag(rest: &str) -> Option<&'static str> {
    SKIP_XML_ELEMENTS
        .iter()
        .copied()
        .find(|tag| is_xml_open_tag(rest, tag))
}

fn skip_xml_element<'a>(rest: &'a str, tag_name: &str) -> &'a str {
    let Some(open_end) = find_tag_end(rest) else {
        return "";
    };
    if rest[..open_end].trim_end().ends_with('/') {
        return &rest[open_end + 1..];
    }
    let close_prefix = format!("</{tag_name}");
    let mut cursor = &rest[open_end + 1..];
    while let Some(lt_rel) = cursor.find('<') {
        let cur = &cursor[lt_rel..];
        if let Some(after_cdata) = cur.strip_prefix("<![CDATA[") {
            cursor = after_cdata
                .find("]]>")
                .map_or("", |i| &after_cdata[i + 3..]);
            continue;
        }
        if let Some(after_comment) = cur.strip_prefix("<!--") {
            cursor = after_comment
                .find("-->")
                .map_or("", |i| &after_comment[i + 3..]);
            continue;
        }
        if cur.starts_with(&close_prefix) {
            if let Some(gt_rel) = find_tag_end(cur) {
                let name_and_attrs = &cur[close_prefix.len()..gt_rel];
                if name_and_attrs.trim().is_empty() {
                    return &cur[gt_rel + 1..];
                }
            }
        }
        cursor = &cur[1..];
    }
    ""
}

fn build_base_node_id(file_key: &str, class_suffix: &str, raw_name: &str) -> Option<String> {
    // Group parametrized variants like `test_add[1-2]` under their base node ID `test_add`.
    let base_name = raw_name.split('[').next()?.trim();
    if base_name.is_empty() || !base_name.chars().all(|c| c.is_alphanumeric() || c == '_') {
        return None;
    }

    if class_suffix.is_empty() {
        Some(format!("{file_key}::{base_name}"))
    } else {
        let mut node =
            String::with_capacity(file_key.len() + class_suffix.len() + base_name.len() + 4);
        node.push_str(file_key);
        for part in class_suffix.split('.') {
            if !part.is_empty() {
                node.push_str("::");
                node.push_str(part);
            }
        }
        node.push_str("::");
        node.push_str(base_name);
        Some(node)
    }
}

fn extract_class_suffix<'a>(classname: &'a str, dotted: &str) -> Option<&'a str> {
    if let Some(rest) = strip_module_prefix(classname, dotted) {
        return Some(rest);
    }
    let mut suffix = dotted;
    while let Some(dot) = suffix.find('.') {
        suffix = &suffix[dot + 1..];
        if let Some(rest) = strip_module_prefix(classname, suffix) {
            return Some(rest);
        }
    }
    None
}

fn strip_module_prefix<'a>(classname: &'a str, module: &str) -> Option<&'a str> {
    if classname == module {
        Some("")
    } else {
        classname
            .strip_prefix(module)
            .and_then(|rest| rest.strip_prefix('.'))
    }
}

fn match_file_attr<'a, 'b>(
    raw: &str,
    file_index: &'b HashMap<&str, (&'a str, String)>,
) -> Option<(&'a str, &'b str)> {
    let norm: Cow<'_, str> = if raw.contains('\\') {
        Cow::Owned(raw.replace('\\', "/"))
    } else {
        Cow::Borrowed(raw)
    };
    if let Some(&(key, ref dotted)) = file_index.get(norm.as_ref()) {
        return Some((key, dotted.as_str()));
    }
    let mut rest = norm.as_ref();
    while let Some(slash) = rest.find('/') {
        rest = &rest[slash + 1..];
        if let Some(&(key, ref dotted)) = file_index.get(rest) {
            return Some((key, dotted.as_str()));
        }
    }
    None
}

fn match_classname_attr<'a, 'b>(
    classname: &'b str,
    module_index: &HashMap<String, &'a str>,
    suffix_index: &HashMap<String, &'a str>,
) -> Option<(&'a str, &'b str)> {
    // 1. Exact dotted module match or dotted prefix (e.g. "tests.unit.test_math.TestOps").
    let mut prefix = classname;
    loop {
        if let Some(&key) = module_index.get(prefix) {
            let class_suffix = classname
                .get(prefix.len()..)
                .and_then(|s| s.strip_prefix('.'))
                .unwrap_or("");
            return Some((key, class_suffix));
        }
        match prefix.rfind('.') {
            Some(dot) => prefix = &prefix[..dot],
            None => break,
        }
    }

    // 2. Suffix match when pytest omits a leading package/testpath segment.
    let mut prefix = classname;
    loop {
        if let Some(&key) = suffix_index.get(prefix) {
            let class_suffix = classname
                .get(prefix.len()..)
                .and_then(|s| s.strip_prefix('.'))
                .unwrap_or("");
            return Some((key, class_suffix));
        }
        match prefix.rfind('.') {
            Some(dot) => prefix = &prefix[..dot],
            None => break,
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_junit_durations_should_sum_testcases_per_file() {
        let xml = r#"
<testsuites>
  <testsuite name="pytest" tests="3">
    <testcase classname="tests.unit.test_math" name="test_add" time="0.250" />
    <testcase classname="tests.unit.test_math.TestOps" name="test_mul" time="0.750" />
    <testcase classname="tests.api.test_users" name="test_get" time="1.500" />
  </testsuite>
</testsuites>
"#;
        let files = vec![
            "tests/unit/test_math.py".to_string(),
            "tests/api/test_users.py".to_string(),
        ];
        let durations = parse_junit_durations(xml, &files);
        assert!((durations.file_durations["tests/unit/test_math.py"] - 1.0).abs() < 1e-6);
        assert!((durations.file_durations["tests/api/test_users.py"] - 1.5).abs() < 1e-6);
        assert!(
            (durations.test_durations["tests/unit/test_math.py::test_add"] - 0.25).abs() < 1e-6
        );
        assert!(
            (durations.test_durations["tests/unit/test_math.py::TestOps::test_mul"] - 0.75).abs()
                < 1e-6
        );
        assert!((durations.test_durations["tests/api/test_users.py::test_get"] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn parse_junit_durations_should_group_parametrized_variants_and_handle_node_targets() {
        let xml = r#"
<testsuites>
  <testsuite name="pytest" tests="4">
    <testcase classname="tests.test_slow" name="test_param[a-1]" time="0.400" />
    <testcase classname="tests.test_slow" name="test_param[b-2]" time="0.600" />
    <testcase classname="tests.test_slow.TestGroup" name="test_method[x]" time="0.250" />
    <testcase classname="tests.test_slow.TestGroup" name="test_method[y]" time="0.750" />
  </testsuite>
</testsuites>
"#;
        let targets = vec![
            "tests/test_slow.py::test_param".to_string(),
            "tests/test_slow.py::TestGroup::test_method".to_string(),
        ];
        let parsed = parse_junit_durations(xml, &targets);
        assert!((parsed.file_durations["tests/test_slow.py"] - 2.0).abs() < 1e-6);
        assert!((parsed.test_durations["tests/test_slow.py::test_param"] - 1.0).abs() < 1e-6);
        assert!(
            (parsed.test_durations["tests/test_slow.py::TestGroup::test_method"] - 1.0).abs()
                < 1e-6
        );
    }

    #[test]
    fn parse_junit_durations_should_avoid_attr_and_path_suffix_collisions() {
        let xml = r#"
<testsuites>
  <testsuite name="pytest" tests="3">
    <testcase profile="wrong.py" file="sub/my_test_a.py" runtime="99.0" time="0.250" />
    <testcase file="/abs/repo/tests/test_a.py" time="1.250" />
    <testcase classname="unit.test_b.TestSuite" time="0.500" />
  </testsuite>
</testsuites>
"#;
        let files = vec![
            "test_a.py".to_string(),
            "tests/test_a.py".to_string(),
            "tests/unit/test_b.py".to_string(),
        ];
        let durations = parse_junit_durations(xml, &files);
        assert!(!durations.file_durations.contains_key("test_a.py"));
        assert!((durations.file_durations["tests/test_a.py"] - 1.25).abs() < 1e-6);
        assert!((durations.file_durations["tests/unit/test_b.py"] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn parse_junit_durations_should_unescape_xml_entities_in_file_and_classname_attributes() {
        let xml = r#"
<testsuites>
  <testsuite name="pytest" tests="4">
    <testcase classname="a&amp;b.test_x" name="test_one" time="0.500" />
    <testcase classname="a&amp;b.test_x.TestOps" name="test_mul" time="0.125" />
    <testcase file="dir&1/test_y.py" classname="dir&amp;1.test_y" name="test_two" time="0.250" />
    <testcase file="dir&#38;2/test_z.py" classname="dir&#38;2.test_z" name="test_three" time="0.125" />
  </testsuite>
</testsuites>
"#;
        let files = vec![
            "a&b/test_x.py".to_string(),
            "dir&1/test_y.py".to_string(),
            "dir&2/test_z.py".to_string(),
        ];
        let durations = parse_junit_durations(xml, &files);
        assert!((durations.file_durations["a&b/test_x.py"] - 0.625).abs() < 1e-6);
        assert!((durations.file_durations["dir&1/test_y.py"] - 0.250).abs() < 1e-6);
        assert!((durations.file_durations["dir&2/test_z.py"] - 0.125).abs() < 1e-6);
        assert!((durations.test_durations["a&b/test_x.py::test_one"] - 0.500).abs() < 1e-6);
        assert!(
            (durations.test_durations["a&b/test_x.py::TestOps::test_mul"] - 0.125).abs() < 1e-6
        );
        assert!((durations.test_durations["dir&1/test_y.py::test_two"] - 0.250).abs() < 1e-6);
    }

    #[test]
    fn parse_junit_durations_should_preserve_unicode_test_and_class_names() {
        let xml = r#"
<testsuites>
  <testsuite name="pytest" tests="2">
    <testcase file="tests/test_utf8.py" classname="tests.test_utf8" name="test_café[param]" time="0.250" />
    <testcase file="tests/test_utf8.py" classname="tests.test_utf8.TestCafé" name="test_über" time="0.500" />
  </testsuite>
</testsuites>
"#;
        let files = vec!["tests/test_utf8.py".to_string()];
        let parsed = parse_junit_durations(xml, &files);
        assert!((parsed.file_durations["tests/test_utf8.py"] - 0.75).abs() < 1e-6);
        assert!((parsed.test_durations["tests/test_utf8.py::test_café"] - 0.25).abs() < 1e-6);
        assert!(
            (parsed.test_durations["tests/test_utf8.py::TestCafé::test_über"] - 0.50).abs() < 1e-6
        );
    }

    #[test]
    fn parse_junit_durations_should_skip_cdata_and_output_elements() {
        let xml = r#"
<testsuites>
  <testsuite name="pytest" tests="1">
    <testcase classname="tests.test_real" name="test_ok" time="0.500">
      <system-out><![CDATA[printed <testcase file="tests/test_fake.py" name="test_bogus" time="999.0" />]]></system-out>
      <failure message="err">&lt;testcase file="tests/test_fake.py" time="500.0" /&gt;<testcase file="tests/test_fake.py" name="test_nested" time="100.0" /></failure>
    </testcase>
    <testcase classname="tests.test_real" name="test_skipped" time="0.250">
      <skipped message="x">&lt;skipped&gt;<testcase file="tests/test_fake.py" time="42.0" /></skipped>
    </testcase>
  </testsuite>
</testsuites>
"#;
        let files = vec![
            "tests/test_real.py".to_string(),
            "tests/test_fake.py".to_string(),
        ];
        let durations = parse_junit_durations(xml, &files);
        assert!((durations.file_durations["tests/test_real.py"] - 0.75).abs() < 1e-6);
        assert!(!durations.file_durations.contains_key("tests/test_fake.py"));
    }
}
