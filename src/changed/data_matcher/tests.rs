use super::*;

#[test]
fn changed_data_file_should_match_exact_template_and_directory_fallback() {
    let sales = ChangedDataFile::from_changed_path("data/inputs/sales_q2.xlsx").unwrap();
    assert!(sales.matches_direct("df = load(inputs_dir / 'sales_q2.xlsx')"));
    assert!(sales.matches_direct("df = load(inputs_dir / f'sales_q{quarter}.xlsx')"));
    // Boundary check: `sales_q2.xlsx` must NOT match `ref_sales_q{quarter}.xlsx`.
    assert!(!sales.matches_direct("df = load(refs_dir / f'ref_sales_q{quarter}.xlsx')"));
    assert!(!sales.matches_direct("def test_unit(): assert 1 + 1 == 2"));

    let ledger = ChangedDataFile::from_changed_path("data/inputs/ledger_eu.xlsx").unwrap();
    assert!(ledger.matches_direct("p = inputs_dir / f'ledger_{entity}.xlsx'"));
    assert!(!ledger.matches_direct("p = refs_dir / f'ref_ledger_{entity}.xlsx'"));

    let globbed = ChangedDataFile::from_changed_path("data/golden_sheets/new_case.xlsx").unwrap();
    assert!(!globbed.matches_direct("for p in (ROOT / 'golden_sheets').glob('*.xlsx'): pass"));
    assert!(globbed.matches_parent_dir("for p in (ROOT / 'golden_sheets').glob('*.xlsx'): pass"));
    assert!(!globbed.matches_parent_dir("def test_unit(): assert True"));
}

#[test]
fn token_matchers_should_handle_non_ascii_filenames_prefixes_and_dirs_without_panicking() {
    // Rejected first occurrence forces advancing past a multi-byte UTF-8 character (`ü`).
    assert!(!contains_filename_token(
        "load('prefix_über.csv')",
        "über.csv"
    ));
    assert!(contains_filename_token(
        "load('prefix_über.csv', 'über.csv')",
        "über.csv"
    ));

    assert!(!contains_template_prefix("name = 'x_über_foo'", "über_"));
    assert!(contains_template_prefix(
        "a = 'x_über_foo'; b = f'über_{region}.csv'",
        "über_"
    ));

    assert!(!contains_dir_token(
        "path = 'données_backup/a.csv'",
        "données"
    ));
    assert!(contains_dir_token(
        "a = 'données_backup'; b = 'data/données/a.csv'",
        "données"
    ));
}

#[test]
fn changed_data_matcher_should_match_large_sets_and_edge_cases() {
    let mut changed = BTreeSet::new();
    // > LINEAR_SCAN_THRESHOLD distinct stems, template prefixes, and directories.
    for i in 0..16 {
        changed.insert(format!("bundle_{i:02}/item{i:02}_v1.json"));
    }
    // Fallback direct cases: dot in stem, space, non-ASCII, extensionless.
    changed.insert("dotted_dir/a.b.csv".to_string());
    changed.insert("spaced_dir/my data.csv".to_string());
    changed.insert("donn\u{00e9}es/r\u{00e9}sum\u{00e9}.csv".to_string());
    changed.insert("raw_dir/Makefile".to_string());

    let matcher = ChangedDataMatcher::from_changed_files(&changed);

    let check = |src: &str| -> (Vec<usize>, Vec<usize>) {
        let mut direct = Vec::new();
        let mut dir = Vec::new();
        matcher.match_source(src, &mut direct, &mut dir);
        (direct, dir)
    };

    // 1. Exact filename with word boundary check (and `cfg.item05_v1.json` dot prefix).
    let (d, dir) = check("load('ref_item05_v1.json')");
    assert!(
        d.is_empty() && dir.is_empty(),
        "must not match prefixed stem"
    );
    let (d, _) = check("load(cfg.item05_v1.json)");
    assert_eq!(d.len(), 1, "expected exact match after attribute dot");

    // 2. Large-set template prefix match (triggers global_word_prefixes scan).
    let (d, _) = check("p = f'item12_{env}.json'");
    assert_eq!(d.len(), 1, "expected template prefix match");
    let (d, _) = check("p = f'ref_item12_{env}.json'");
    assert!(d.is_empty(), "must not match prefixed template");

    // 3. Large-set directory linear scan match (with ext or DIR_SCAN_MARKERS).
    let (d, dir) = check("for f in Path('bundle_09').glob('*'): pass");
    assert!(
        d.is_empty() && !dir.is_empty(),
        "expected dir fallback via glob"
    );

    // 4. Non-ASCII dir fallback match BEFORE direct match, then verify direct matches.
    let (_, dir) = check("list(Path('donn\u{00e9}es').iterdir())");
    assert!(!dir.is_empty(), "expected non-ASCII dir fallback match");
    let (d, _) = check("open('a.b.csv')");
    assert_eq!(d.len(), 1, "expected dotted-stem match");
    let (d, _) = check("open('my data.csv')");
    assert_eq!(d.len(), 1, "expected spaced-filename match");
    let (d, _) = check("open('r\u{00e9}sum\u{00e9}.csv')");
    assert_eq!(d.len(), 1, "expected non-ASCII filename match");
    let (d, _) = check("read('Makefile')");
    assert_eq!(d.len(), 1, "expected extensionless filename match");
    let (_, dir_after) = check("list(Path('donn\u{00e9}es').iterdir())");
    assert!(
        dir_after.is_empty(),
        "dir fallback must be skipped after direct match"
    );
}

#[test]
fn changed_data_matcher_should_match_all_extension_groups_in_single_pass() {
    let mut changed = BTreeSet::new();
    for i in 0..4 {
        changed.insert(format!("data/input_{i}.csv"));
        changed.insert(format!("data/input_{i}.json"));
        changed.insert(format!("data/input_{i}.xlsx"));
    }
    // Mixed fallback-direct and template-prefix files across extensions.
    changed.insert("data/my report.csv".to_string());
    changed.insert("data/dotted.v2.json".to_string());
    changed.insert("data/a.b.xlsx".to_string());
    changed.insert("data/ledger_2024.csv".to_string());
    changed.insert("data/ledger_2024.json".to_string());

    let matcher = ChangedDataMatcher::from_changed_files(&changed);
    let mut direct = Vec::new();
    let mut dir = Vec::new();
    let src = concat!(
        "a = 'input_0.csv'; b = 'input_1.json'; c = 'input_2.xlsx'; ",
        "d = f'ledger_{year}.csv'; e = f'ledger_{year}.json'; ",
        "g = 'my report.csv'; h = 'dotted.v2.json'; i = 'a.b.xlsx'",
    );
    matcher.match_source(src, &mut direct, &mut dir);
    // Every single extension group must be marked present and its stems matched.
    for expected in [
        "data/input_0.csv",
        "data/input_1.json",
        "data/input_2.xlsx",
        "data/ledger_2024.csv",
        "data/ledger_2024.json",
        "data/my report.csv",
        "data/dotted.v2.json",
        "data/a.b.xlsx",
    ] {
        let idx = ChangedDataFile::from_changed_path(expected)
            .and_then(|df| {
                changed
                    .iter()
                    .position(|path| *path == expected)
                    .map(|pos| (df, pos))
            })
            .map(|(_, pos)| pos)
            .expect("changed path");
        assert!(
            direct.contains(&idx),
            "single-pass matcher missed {expected}; direct={direct:?}, changed={changed:?}"
        );
    }
    assert!(dir.is_empty(), "no directory fallback expected: {dir:?}");
}

#[test]
fn changed_data_matcher_should_skip_dir_fallback_once_direct_hit_exists() {
    let changed = BTreeSet::from(["golden_sheets/case_01.xlsx".to_string()]);
    let matcher = ChangedDataMatcher::from_changed_files(&changed);

    let mut direct = Vec::new();
    let mut dir = Vec::new();
    matcher.match_source("load('case_01.xlsx')", &mut direct, &mut dir);
    assert_eq!(direct, vec![0]);
    assert!(dir.is_empty());

    let mut direct2 = Vec::new();
    let mut dir2 = Vec::new();
    matcher.match_source(
        "list(Path('golden_sheets').glob('*.xlsx'))",
        &mut direct2,
        &mut dir2,
    );
    assert!(direct2.is_empty());
    assert!(dir2.is_empty());
}

#[test]
fn changed_data_matcher_should_match_fallback_tokens_across_multiple_extensions() {
    let mut changed = BTreeSet::new();
    changed.insert("data/my report.csv".to_string());
    changed.insert("data/dotted.v2.json".to_string());
    changed.insert("data/a.b.xlsx".to_string());
    changed.insert("data/ledger_2024.csv".to_string());
    changed.insert("data/ledger_2024.json".to_string());
    changed.insert("data/other_2024.xlsx".to_string());
    let matcher = ChangedDataMatcher::from_changed_files(&changed);

    let mut direct = Vec::new();
    let mut dir = Vec::new();
    let src = concat!(
        "p1 = 'my report.csv'\np2 = 'dotted.v2.json'\np3 = 'a.b.xlsx'\n",
        "p4 = f'ledger_{year}.csv'\np5 = f'ledger_{year}.json'\n",
        "p6 = f'other_{year}.xlsx'\n",
    );
    matcher.match_source(src, &mut direct, &mut dir);
    direct.sort_unstable();
    direct.dedup();
    let expected: Vec<usize> = (0..changed.len()).collect();
    assert_eq!(direct, expected);
    assert!(dir.is_empty());
}
