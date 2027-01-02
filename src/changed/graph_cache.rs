//! Persistent sidecar cache storing per-file imports and metadata for `--changed`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use crate::cache::write_file_atomic;
use crate::discovery::ConftestMetadata;
use crate::json::{push_json_string, FlatJsonParser};

const CHANGED_GRAPH_CACHE_VERSION: u32 = 5;

/// Sidecar cache path derived from the timing cache file so `--changed` can reuse
/// parsed per-file import/test metadata across invocations without external crates.
pub(super) fn changed_graph_cache_path(cache_file: &Path) -> PathBuf {
    let mut os = cache_file.as_os_str().to_os_string();
    os.push(".changed-graph");
    PathBuf::from(os)
}

#[derive(Clone)]
pub(super) struct CachedTestMeta {
    pub(super) is_serial: bool,
    pub(super) test_nodes: BTreeSet<String>,
    pub(super) fixture_groups: Vec<Vec<String>>,
    pub(super) split_safe: bool,
    pub(super) uses_qt_fixture: bool,
    pub(super) parametrize_range_hint: usize,
    pub(super) cold_cost_hint_ms: u32,
}

#[derive(Clone)]
pub(super) struct ChangedGraphFileEntry {
    pub(super) size: u64,
    pub(super) mtime_ns: u128,
    pub(super) imports: BTreeSet<String>,
    pub(super) test_meta: Option<CachedTestMeta>,
    pub(super) conftest_meta: Option<ConftestMetadata>,
}

pub(super) struct ChangedGraphCache {
    pub(super) files: HashMap<String, ChangedGraphFileEntry>,
}

pub(super) fn file_stamp(path: &Path) -> Option<(u64, u128)> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    Some((meta.len(), mtime_ns))
}

fn write_string_array<'a>(out: &mut String, values: impl IntoIterator<Item = &'a str>) {
    out.push('[');
    for (idx, value) in values.into_iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_string(out, value);
    }
    out.push(']');
}

fn serialize_changed_graph_cache(files: &BTreeMap<String, ChangedGraphFileEntry>) -> String {
    let mut out = String::with_capacity(files.len() * 128 + 64);
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"version\": {CHANGED_GRAPH_CACHE_VERSION},");
    out.push_str("  \"files\": {");
    for (idx, (key, entry)) in files.iter().enumerate() {
        if idx == 0 {
            out.push('\n');
        } else {
            out.push_str(",\n");
        }
        out.push_str("    ");
        push_json_string(&mut out, key);
        out.push_str(": {\"size\": ");
        let _ = write!(out, "{}", entry.size);
        out.push_str(", \"mtime_ns\": ");
        let _ = write!(out, "{}", entry.mtime_ns);
        out.push_str(", \"imports\": ");
        write_string_array(&mut out, entry.imports.iter().map(String::as_str));
        out.push_str(", \"test\": ");
        match &entry.test_meta {
            None => out.push_str("null"),
            Some(meta) => {
                out.push_str("{\"is_serial\": ");
                out.push_str(if meta.is_serial { "true" } else { "false" });
                out.push_str(", \"split_safe\": ");
                out.push_str(if meta.split_safe { "true" } else { "false" });
                out.push_str(", \"uses_qt_fixture\": ");
                out.push_str(if meta.uses_qt_fixture {
                    "true"
                } else {
                    "false"
                });
                out.push_str(", \"parametrize_range_hint\": ");
                let _ = write!(out, "{}", meta.parametrize_range_hint);
                if meta.cold_cost_hint_ms > 0 {
                    out.push_str(", \"cold_cost_hint_ms\": ");
                    let _ = write!(out, "{}", meta.cold_cost_hint_ms);
                }
                out.push_str(", \"test_nodes\": ");
                write_string_array(&mut out, meta.test_nodes.iter().map(String::as_str));
                out.push_str(", \"fixture_groups\": [");
                for (g_idx, group) in meta.fixture_groups.iter().enumerate() {
                    if g_idx > 0 {
                        out.push(',');
                    }
                    write_string_array(&mut out, group.iter().map(String::as_str));
                }
                out.push_str("]}");
            }
        }
        out.push_str(", \"conftest\": ");
        match &entry.conftest_meta {
            None => out.push_str("null"),
            Some(meta) => {
                out.push_str("{\"blocks_splitting\": ");
                out.push_str(if meta.blocks_splitting {
                    "true"
                } else {
                    "false"
                });
                out.push_str(", \"collect_ignore\": ");
                write_string_array(&mut out, meta.collect_ignore.iter().map(String::as_str));
                out.push_str(", \"collect_ignore_glob\": ");
                write_string_array(
                    &mut out,
                    meta.collect_ignore_glob.iter().map(String::as_str),
                );
                out.push_str(", \"gui_imports\": ");
                write_string_array(&mut out, meta.gui_imports.iter().map(String::as_str));
                out.push('}');
            }
        }
        out.push('}');
    }
    if !files.is_empty() {
        out.push('\n');
    }
    out.push_str("  }\n}\n");
    out
}

fn parse_uint_token(parser: &mut FlatJsonParser<'_>) -> Option<u64> {
    let token = parser.parse_number_token();
    if token.is_empty() || !token.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    token.parse::<u64>().ok()
}

fn parse_bool(parser: &mut FlatJsonParser<'_>) -> Option<bool> {
    if parser.rest().starts_with("true") {
        for _ in 0..4 {
            parser.bump_byte()?;
        }
        Some(true)
    } else if parser.rest().starts_with("false") {
        for _ in 0..5 {
            parser.bump_byte()?;
        }
        Some(false)
    } else {
        None
    }
}

fn parse_string_collection<C: FromIterator<String>>(parser: &mut FlatJsonParser<'_>) -> Option<C> {
    parser.skip_ws();
    if parser.bump_byte()? != b'[' {
        return None;
    }
    let mut out = Vec::new();
    parser.skip_ws();
    if parser.peek() == Some(b']') {
        parser.bump_byte();
        return Some(out.into_iter().collect());
    }
    loop {
        parser.skip_ws();
        out.push(parser.parse_string()?);
        parser.skip_ws();
        match parser.bump_byte()? {
            b',' => continue,
            b']' => return Some(out.into_iter().collect()),
            _ => return None,
        }
    }
}

fn expect_json_colon(parser: &mut FlatJsonParser<'_>) -> Option<()> {
    parser.skip_ws();
    (parser.bump_byte()? == b':').then_some(())
}

fn parse_nullable_object(parser: &mut FlatJsonParser<'_>) -> Option<bool> {
    if parser.rest().starts_with("null") {
        for _ in 0..4 {
            parser.bump_byte()?;
        }
        Some(false)
    } else if parser.peek() == Some(b'{') {
        Some(true)
    } else {
        None
    }
}

fn parse_string_groups(parser: &mut FlatJsonParser<'_>) -> Option<Vec<Vec<String>>> {
    parser.skip_ws();
    if parser.bump_byte()? != b'[' {
        return None;
    }
    let mut groups = Vec::new();
    parser.skip_ws();
    if parser.peek() == Some(b']') {
        parser.bump_byte();
        return Some(groups);
    }
    loop {
        parser.skip_ws();
        groups.push(parse_string_collection(parser)?);
        parser.skip_ws();
        match parser.bump_byte()? {
            b',' => continue,
            b']' => return Some(groups),
            _ => return None,
        }
    }
}

fn parse_cached_test_meta(parser: &mut FlatJsonParser<'_>) -> Option<CachedTestMeta> {
    parser.skip_ws();
    if parser.bump_byte()? != b'{' {
        return None;
    }
    let mut is_serial = None;
    let mut split_safe = None;
    let mut uses_qt_fixture = None;
    let mut parametrize_range_hint = None;
    let mut cold_cost_hint_ms = 0u32;
    let mut test_nodes = None;
    let mut fixture_groups = None;
    loop {
        parser.skip_ws();
        match parser.peek()? {
            b'}' => {
                parser.bump_byte();
                break;
            }
            b'"' => {}
            _ => return None,
        }
        let field = parser.parse_string()?;
        expect_json_colon(parser)?;
        parser.skip_ws();
        match field.as_str() {
            "is_serial" => is_serial = Some(parse_bool(parser)?),
            "split_safe" => split_safe = Some(parse_bool(parser)?),
            "uses_qt_fixture" => uses_qt_fixture = Some(parse_bool(parser)?),
            "parametrize_range_hint" => {
                let raw = parser.parse_number_token();
                parametrize_range_hint = Some(raw.parse::<usize>().ok()?);
            }
            "cold_cost_hint_ms" => {
                let raw = parser.parse_number_token();
                cold_cost_hint_ms = raw.parse::<u32>().ok()?;
            }
            "test_nodes" => test_nodes = Some(parse_string_collection(parser)?),
            "fixture_groups" => fixture_groups = Some(parse_string_groups(parser)?),
            _ => return None,
        }
        parser.skip_ws();
        match parser.bump_byte()? {
            b',' => continue,
            b'}' => break,
            _ => return None,
        }
    }
    Some(CachedTestMeta {
        is_serial: is_serial?,
        test_nodes: test_nodes?,
        fixture_groups: fixture_groups?,
        split_safe: split_safe?,
        uses_qt_fixture: uses_qt_fixture?,
        parametrize_range_hint: parametrize_range_hint?,
        cold_cost_hint_ms,
    })
}

fn parse_cached_conftest_meta(parser: &mut FlatJsonParser<'_>) -> Option<ConftestMetadata> {
    parser.skip_ws();
    if parser.bump_byte()? != b'{' {
        return None;
    }
    let mut blocks_splitting = None;
    let mut collect_ignore = None;
    let mut collect_ignore_glob = None;
    let mut gui_imports = None;
    loop {
        parser.skip_ws();
        match parser.peek()? {
            b'}' => {
                parser.bump_byte();
                break;
            }
            b'"' => {}
            _ => return None,
        }
        let field = parser.parse_string()?;
        expect_json_colon(parser)?;
        parser.skip_ws();
        match field.as_str() {
            "blocks_splitting" => blocks_splitting = Some(parse_bool(parser)?),
            "collect_ignore" => collect_ignore = Some(parse_string_collection(parser)?),
            "collect_ignore_glob" => collect_ignore_glob = Some(parse_string_collection(parser)?),
            "gui_imports" => gui_imports = Some(parse_string_collection(parser)?),
            _ => return None,
        }
        parser.skip_ws();
        match parser.bump_byte()? {
            b',' => continue,
            b'}' => break,
            _ => return None,
        }
    }
    Some(ConftestMetadata {
        blocks_splitting: blocks_splitting?,
        collect_ignore: collect_ignore?,
        collect_ignore_glob: collect_ignore_glob?,
        gui_imports: gui_imports?,
    })
}

fn parse_changed_graph_file_entry(
    parser: &mut FlatJsonParser<'_>,
) -> Option<ChangedGraphFileEntry> {
    parser.skip_ws();
    if parser.bump_byte()? != b'{' {
        return None;
    }
    let mut size = None;
    let mut mtime_ns = None;
    let mut imports = None;
    let mut test_meta = None;
    let mut conftest_meta = None;
    loop {
        parser.skip_ws();
        match parser.peek()? {
            b'}' => {
                parser.bump_byte();
                break;
            }
            b'"' => {}
            _ => return None,
        }
        let field = parser.parse_string()?;
        expect_json_colon(parser)?;
        parser.skip_ws();
        match field.as_str() {
            "size" => size = Some(parse_uint_token(parser)?),
            "mtime_ns" => mtime_ns = Some(u128::from(parse_uint_token(parser)?)),
            "imports" => imports = Some(parse_string_collection(parser)?),
            "test" => {
                test_meta = if parse_nullable_object(parser)? {
                    Some(parse_cached_test_meta(parser)?)
                } else {
                    None
                }
            }
            "conftest" => {
                conftest_meta = if parse_nullable_object(parser)? {
                    Some(parse_cached_conftest_meta(parser)?)
                } else {
                    None
                }
            }
            _ => return None,
        }
        parser.skip_ws();
        match parser.bump_byte()? {
            b',' => continue,
            b'}' => break,
            _ => return None,
        }
    }
    Some(ChangedGraphFileEntry {
        size: size?,
        mtime_ns: mtime_ns?,
        imports: imports?,
        test_meta,
        conftest_meta,
    })
}

fn parse_changed_graph_cache(content: &str) -> Option<ChangedGraphCache> {
    let mut parser = FlatJsonParser::new(content);
    parser.skip_ws();
    if parser.bump_byte()? != b'{' {
        return None;
    }
    let mut version = None;
    let mut files = Some(HashMap::new());
    parser.skip_ws();
    if parser.peek() == Some(b'}') {
        return None;
    }
    loop {
        parser.skip_ws();
        if parser.peek()? != b'"' {
            return None;
        }
        let field = parser.parse_string()?;
        expect_json_colon(&mut parser)?;
        parser.skip_ws();
        match field.as_str() {
            "version" => version = Some(parse_uint_token(&mut parser)? as u32),
            "files" => {
                if parser.bump_byte()? != b'{' {
                    return None;
                }
                let files_map = files.as_mut()?;
                parser.skip_ws();
                if parser.peek() == Some(b'}') {
                    parser.bump_byte();
                } else {
                    loop {
                        parser.skip_ws();
                        let key = parser.parse_string()?;
                        expect_json_colon(&mut parser)?;
                        let entry = parse_changed_graph_file_entry(&mut parser)?;
                        files_map.insert(key, entry);
                        parser.skip_ws();
                        match parser.bump_byte()? {
                            b',' => continue,
                            b'}' => break,
                            _ => return None,
                        }
                    }
                }
            }
            _ => return None,
        }
        parser.skip_ws();
        match parser.bump_byte()? {
            b',' => continue,
            b'}' => break,
            _ => return None,
        }
    }
    parser.skip_ws();
    if !parser.rest().is_empty() || version? != CHANGED_GRAPH_CACHE_VERSION {
        return None;
    }
    Some(ChangedGraphCache {
        files: files.take()?,
    })
}

pub(super) fn load_changed_graph_cache(path: &Path) -> Option<ChangedGraphCache> {
    let content = fs::read_to_string(path).ok()?;
    parse_changed_graph_cache(&content)
}

pub(super) fn save_changed_graph_cache(
    path: &Path,
    files: &BTreeMap<String, ChangedGraphFileEntry>,
) -> Result<(), String> {
    let out = serialize_changed_graph_cache(files);
    write_file_atomic(path, &out, ".changed-graph", "changed-graph cache")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changed_graph_cache_should_roundtrip_parse_and_reject_corruption() {
        let mut cache_files = BTreeMap::new();
        cache_files.insert(
            "pkg/mod.py".to_string(),
            ChangedGraphFileEntry {
                size: 123,
                mtime_ns: 456,
                imports: BTreeSet::from(["pandas".to_string(), "pkg.helper".to_string()]),
                test_meta: Some(CachedTestMeta {
                    is_serial: true,
                    test_nodes: BTreeSet::from(["tests/test_x.py::test_a".to_string()]),
                    fixture_groups: vec![vec![
                        "tests/test_x.py::test_a".to_string(),
                        "tests/test_x.py::test_b".to_string(),
                    ]],
                    split_safe: false,
                    uses_qt_fixture: true,
                    parametrize_range_hint: 512,
                    cold_cost_hint_ms: 900,
                }),
                conftest_meta: Some(ConftestMetadata {
                    blocks_splitting: true,
                    collect_ignore: vec!["ignored.py".to_string()],
                    collect_ignore_glob: vec!["*_skip.py".to_string()],
                    gui_imports: BTreeSet::from(["tkinter".to_string()]),
                }),
            },
        );
        let serialized = serialize_changed_graph_cache(&cache_files);
        let parsed = parse_changed_graph_cache(&serialized).expect("valid cache");
        let entry = parsed.files.get("pkg/mod.py").expect("entry");
        assert_eq!(entry.size, 123);
        assert_eq!(entry.mtime_ns, 456);
        assert_eq!(
            entry.imports,
            BTreeSet::from(["pandas".to_string(), "pkg.helper".to_string()])
        );
        let test = entry.test_meta.as_ref().expect("test meta");
        assert!(test.is_serial);
        assert!(!test.split_safe);
        assert_eq!(test.parametrize_range_hint, 512);
        assert_eq!(
            test.test_nodes,
            BTreeSet::from(["tests/test_x.py::test_a".to_string()])
        );
        assert_eq!(
            test.fixture_groups,
            vec![vec![
                "tests/test_x.py::test_a".to_string(),
                "tests/test_x.py::test_b".to_string(),
            ]]
        );
        let conftest = entry.conftest_meta.as_ref().expect("conftest meta");
        assert!(conftest.blocks_splitting);
        assert_eq!(conftest.collect_ignore, vec!["ignored.py".to_string()]);
        assert_eq!(conftest.collect_ignore_glob, vec!["*_skip.py".to_string()]);

        let bad_extra_field = format!(
            "{{\"version\":{CHANGED_GRAPH_CACHE_VERSION},\"files\":{{\"a.py\":{{\"size\":1,\"mtime_ns\":2,\"imports\":[],\"test\":null,\"conftest\":{{\"blocks_splitting\":true,\"collect_ignore\":[],\"collect_ignore_glob\":[],\"extra\":1}}}}}}}}"
        );
        let bad_trailing = format!(
            "{{\"version\":{CHANGED_GRAPH_CACHE_VERSION},\"files\":{{\"a.py\":{{\"size\":1,\"mtime_ns\":2,\"imports\":[\"x\"],\"test\":null}}}}}} trailing"
        );
        for bad in [
            "",
            "{",
            "{\"version\":4,\"files\":{}}",
            "{\"version\":999,\"files\":{}}",
            bad_extra_field.as_str(),
            bad_trailing.as_str(),
        ] {
            assert!(
                parse_changed_graph_cache(bad).is_none(),
                "expected invalid cache to be rejected: {bad:?}"
            );
        }
        assert!(load_changed_graph_cache(Path::new("definitely-missing-changed-graph")).is_none());
    }
}
