use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Cached per-file test durations (in seconds), keyed by normalized relative path.
pub type TimingCache = BTreeMap<String, f64>;

/// Returns true if pytest `extra_args` contain selection or early-exit flags that
/// would execute only a subset of tests and therefore poison full-file timing caches.
pub fn has_partial_run_flags(extra_args: &[String]) -> bool {
    extra_args.iter().any(|arg| {
        matches!(
            arg.as_str(),
            "-k" | "-m"
                | "-x"
                | "--exitfirst"
                | "--maxfail"
                | "--lf"
                | "--last-failed"
                | "--ff"
                | "--failed-first"
                | "--collect-only"
                | "--co"
        ) || arg.starts_with("-k")
            || arg.starts_with("-m")
            || arg.starts_with("--maxfail=")
    })
}

/// Load timing cache from JSON file, returning an empty map if missing or unreadable.
pub fn load_cache(path: &Path) -> TimingCache {
    let Ok(content) = fs::read_to_string(path) else {
        return BTreeMap::new();
    };
    parse_flat_json_map(&content)
}

/// Save timing cache atomically as a flat, deterministic JSON object.
pub fn save_cache(path: &Path, cache: &TimingCache) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create cache directory {}: {e}",
                    parent.display()
                )
            })?;
        }
    }

    let mut out = String::from("{\n");
    let total = cache.len();
    for (idx, (key, secs)) in cache.iter().enumerate() {
        let escaped = key.replace('\\', "\\\\").replace('"', "\\\"");
        let comma = if idx + 1 < total { "," } else { "" };
        out.push_str(&format!("  \"{escaped}\": {secs:.4}{comma}\n"));
    }
    out.push_str("}\n");

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(".fast-pytest-cache.json");
    let tmp_name = format!(".{file_name}.tmp-{}-{nanos}-{seq}", std::process::id());
    let tmp_path = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => std::path::PathBuf::from(tmp_name),
    };

    fs::write(&tmp_path, out)
        .map_err(|e| format!("failed to write temp cache {}: {e}", tmp_path.display()))?;

    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to replace cache {}: {e}",
            path.display()
        ));
    }

    Ok(())
}

fn parse_flat_json_map(content: &str) -> TimingCache {
    let mut map = BTreeMap::new();
    for line in content.lines() {
        let trimmed = line.trim().trim_end_matches(',');
        if !trimmed.starts_with('"') {
            continue;
        }
        let Some(colon) = trimmed.find("\":") else {
            continue;
        };
        let key = trimmed[1..colon]
            .replace("\\\"", "\"")
            .replace("\\\\", "\\");
        let val_str = trimmed[colon + 2..].trim();
        if let Ok(secs) = val_str.parse::<f64>() {
            if secs.is_finite() && secs >= 0.0 {
                map.insert(key, secs);
            }
        }
    }
    map
}

/// Parse per-file durations from pytest's JUnit XML output.
///
/// Maps each `<testcase ... classname="..." time="...">` (or `file="..."`) back to the
/// matching file key from `shard_files` using pre-indexed lookups.
pub fn parse_junit_durations(xml: &str, shard_files: &[String]) -> BTreeMap<String, f64> {
    let mut totals: BTreeMap<String, f64> = BTreeMap::new();

    // Index normalized file keys for O(depth) exact/suffix-at-'/' lookup.
    let mut file_index: HashMap<&str, &str> = HashMap::with_capacity(shard_files.len());
    // Index exact dotted module paths (e.g. "tests.unit.test_math") -> file key.
    let mut module_index: HashMap<String, &str> = HashMap::with_capacity(shard_files.len());
    // Index dot-separated module suffixes (e.g. "unit.test_math", "test_math") -> file key.
    let mut suffix_index: HashMap<String, &str> = HashMap::new();

    for key in shard_files {
        file_index.insert(key.as_str(), key.as_str());
        let dotted = key.strip_suffix(".py").unwrap_or(key).replace('/', ".");
        let mut rest = dotted.as_str();
        while let Some(dot) = rest.find('.') {
            rest = &rest[dot + 1..];
            if !rest.is_empty() {
                suffix_index.entry(rest.to_string()).or_insert(key.as_str());
            }
        }
        module_index.insert(dotted, key.as_str());
    }

    let mut cursor = xml;
    while let Some(start) = cursor.find("<testcase ") {
        let rest = &cursor[start..];
        let Some(end) = rest.find('>') else {
            break;
        };
        let tag = &rest[..end];
        cursor = &rest[end + 1..];

        let Some(time_str) = extract_xml_attr(tag, "time") else {
            continue;
        };
        let Ok(secs) = time_str.parse::<f64>() else {
            continue;
        };
        if !secs.is_finite() || secs < 0.0 {
            continue;
        }

        let matched_key = extract_xml_attr(tag, "file")
            .and_then(|raw| match_file_attr(raw, &file_index))
            .or_else(|| {
                let classname = extract_xml_attr(tag, "classname")?;
                match_classname_attr(classname, &module_index, &suffix_index)
            });

        if let Some(key) = matched_key {
            *totals.entry(key.to_string()).or_insert(0.0) += secs;
        }
    }

    totals
}

fn match_file_attr<'a>(raw: &str, file_index: &HashMap<&str, &'a str>) -> Option<&'a str> {
    let norm: Cow<'_, str> = if raw.contains('\\') {
        Cow::Owned(raw.replace('\\', "/"))
    } else {
        Cow::Borrowed(raw)
    };
    if let Some(&key) = file_index.get(norm.as_ref()) {
        return Some(key);
    }
    let mut rest = norm.as_ref();
    while let Some(slash) = rest.find('/') {
        rest = &rest[slash + 1..];
        if let Some(&key) = file_index.get(rest) {
            return Some(key);
        }
    }
    None
}

fn match_classname_attr<'a>(
    classname: &str,
    module_index: &HashMap<String, &'a str>,
    suffix_index: &HashMap<String, &'a str>,
) -> Option<&'a str> {
    // 1. Exact dotted module match or dotted prefix (e.g. "tests.unit.test_math.TestOps").
    let mut prefix = classname;
    loop {
        if let Some(&key) = module_index.get(prefix) {
            return Some(key);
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
            return Some(key);
        }
        match prefix.rfind('.') {
            Some(dot) => prefix = &prefix[..dot],
            None => break,
        }
    }

    None
}

fn extract_xml_attr<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    let bytes = tag.as_bytes();
    let mut offset = 0;
    while let Some(rel) = tag[offset..].find(attr) {
        let idx = offset + rel;
        let after = idx + attr.len();
        if idx > 0
            && bytes[idx - 1].is_ascii_whitespace()
            && tag[after..].starts_with("=\"")
        {
            let val_start = after + 2;
            let rest = &tag[val_start..];
            let end = rest.find('"')?;
            return Some(&rest[..end]);
        }
        offset = idx + 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_flat_json_map_should_roundtrip_entries() {
        let json = "{\n  \"tests/test_a.py\": 1.2500,\n  \"tests/test_b.py\": 0.4000\n}\n";
        let parsed = parse_flat_json_map(json);
        assert_eq!(parsed.len(), 2);
        assert!((parsed["tests/test_a.py"] - 1.25).abs() < 1e-6);
        assert!((parsed["tests/test_b.py"] - 0.40).abs() < 1e-6);
    }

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
        assert!((durations["tests/unit/test_math.py"] - 1.0).abs() < 1e-6);
        assert!((durations["tests/api/test_users.py"] - 1.5).abs() < 1e-6);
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
        assert!(!durations.contains_key("test_a.py"));
        assert!((durations["tests/test_a.py"] - 1.25).abs() < 1e-6);
        assert!((durations["tests/unit/test_b.py"] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn has_partial_run_flags_should_detect_selection_and_early_exit_flags() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        assert!(has_partial_run_flags(&to_vec(&["-k", "test_one"])));
        assert!(has_partial_run_flags(&to_vec(&["-ktest_one"])));
        assert!(has_partial_run_flags(&to_vec(&["-m", "smoke"])));
        assert!(has_partial_run_flags(&to_vec(&["-msmoke"])));
        assert!(has_partial_run_flags(&to_vec(&["-x"])));
        assert!(has_partial_run_flags(&to_vec(&["--exitfirst"])));
        assert!(has_partial_run_flags(&to_vec(&["--maxfail", "2"])));
        assert!(has_partial_run_flags(&to_vec(&["--maxfail=1"])));
        assert!(has_partial_run_flags(&to_vec(&["--lf"])));
        assert!(has_partial_run_flags(&to_vec(&["--last-failed"])));
        assert!(has_partial_run_flags(&to_vec(&["--ff"])));
        assert!(has_partial_run_flags(&to_vec(&["--failed-first"])));
        assert!(has_partial_run_flags(&to_vec(&["--collect-only"])));
        assert!(has_partial_run_flags(&to_vec(&["--co"])));

        assert!(!has_partial_run_flags(&to_vec(&["-q", "--tb=short", "-rx"])));
        assert!(!has_partial_run_flags(&[]));
    }

    #[test]
    fn save_cache_should_create_parent_dirs_and_roundtrip_atomically() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!(
            "fast-pytest-cache-atomic-{}-{nanos}",
            std::process::id()
        ));
        let cache_path = root.join("nested").join("dir").join("timings.json");

        let mut cache = BTreeMap::new();
        cache.insert("tests/test_a.py".to_string(), 1.25);
        save_cache(&cache_path, &cache).expect("initial save_cache");

        // Overwrite existing file atomically with updated values.
        cache.insert("tests/test_b.py".to_string(), 2.5);
        save_cache(&cache_path, &cache).expect("overwrite save_cache");

        let loaded = load_cache(&cache_path);
        assert_eq!(loaded.len(), 2);
        assert!((loaded["tests/test_a.py"] - 1.25).abs() < 1e-6);
        assert!((loaded["tests/test_b.py"] - 2.5).abs() < 1e-6);

        // No leftover temp files in parent directory.
        let leftover: Vec<_> = fs::read_dir(cache_path.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(leftover, vec!["timings.json".to_string()]);

        let _ = fs::remove_dir_all(&root);
    }
}
