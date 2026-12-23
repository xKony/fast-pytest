//! TOML and INI parsers for pytest configuration files.

use super::cli::split_ini_args;
use super::{ConfigKey, PytestConfig};

fn unescape_toml_basic_char(escaped: char) -> char {
    match escaped {
        'n' => '\n',
        'r' => '\r',
        't' => '\t',
        '\\' => '\\',
        '"' => '"',
        other => other,
    }
}

pub(super) fn parse_toml_string_value(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.len() < 2 {
        return None;
    }
    let quote = trimmed.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    if !trimmed.ends_with(quote) {
        return None;
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    if quote == '\'' {
        return (!inner.contains('\'')).then(|| inner.to_string());
    }
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            let next_c = chars.next()?;
            out.push(unescape_toml_basic_char(next_c));
        } else if c == '"' {
            return None;
        } else {
            out.push(c);
        }
    }
    Some(out)
}

pub(super) fn strip_toml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_double => escaped = true,
            '"' if !in_single => in_double = !in_double,
            '\'' if !in_double => in_single = !in_single,
            '#' if !in_single && !in_double => return &line[..idx],
            _ => {}
        }
    }
    line
}

pub(super) fn contains_unquoted_close_bracket(line: &str) -> bool {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for ch in line.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_double => escaped = true,
            '"' if !in_single => in_double = !in_double,
            '\'' if !in_double => in_single = !in_single,
            ']' if !in_single && !in_double => return true,
            _ => {}
        }
    }
    false
}

pub(super) fn parse_toml_string_list(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch == ']' {
            break;
        }
        if ch == '"' || ch == '\'' {
            let quote = ch;
            let mut item = String::new();
            while let Some(c) = chars.next() {
                if c == '\\' && quote == '"' {
                    if let Some(next_c) = chars.next() {
                        item.push(unescape_toml_basic_char(next_c));
                    }
                } else if c == quote {
                    break;
                } else {
                    item.push(c);
                }
            }
            let trimmed = item.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
        }
    }
    out
}

/// Extract the raw section name inside `[...]` after stripping inline `#`/`;` comments.
fn parse_ini_section_header(trimmed: &str) -> Option<&str> {
    if !trimmed.starts_with('[') {
        return None;
    }
    let mut line = trimmed;
    for comment in ['#', ';'] {
        if let Some(idx) = line.find(comment) {
            line = &line[..idx];
        }
    }
    let line = line.trim_end();
    line.ends_with(']').then(|| &line[1..line.len() - 1])
}

pub(super) fn ini_has_section(content: &str, section_name: &str) -> bool {
    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }
        if parse_ini_section_header(trimmed) == Some(section_name) {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PyprojectSection {
    None,
    ToolPytest,
    IniOptions,
}

#[cfg(test)]
fn parse_pyproject_pytest_config(content: &str) -> PytestConfig {
    parse_pyproject_pytest_config_with_status(content).0
}

pub(super) fn parse_pyproject_pytest_config_with_status(content: &str) -> (PytestConfig, bool) {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut toml_cfg = PytestConfig::default();
    let mut ini_cfg = PytestConfig::default();
    let mut section = PyprojectSection::None;
    let mut active_array_key: Option<(PyprojectSection, ConfigKey)> = None;
    let mut array_buf = String::new();
    let mut saw_ini_options = false;
    let mut saw_native_tool_pytest_key = false;

    for raw_line in content.lines() {
        if section == PyprojectSection::None
            && active_array_key.is_none()
            && !raw_line.trim_start().starts_with('[')
        {
            continue;
        }
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if let Some((arr_section, key)) = active_array_key {
            array_buf.push(' ');
            array_buf.push_str(line);
            if contains_unquoted_close_bracket(line) {
                let target = match arr_section {
                    PyprojectSection::ToolPytest => &mut toml_cfg,
                    PyprojectSection::IniOptions => &mut ini_cfg,
                    PyprojectSection::None => unreachable!(),
                };
                target.set_list(key, parse_toml_string_list(&array_buf));
                active_array_key = None;
                array_buf.clear();
            }
            continue;
        }

        if line.starts_with('[') && line.ends_with(']') {
            let header = line[1..line.len() - 1].trim();
            section = match header {
                "tool.pytest" => PyprojectSection::ToolPytest,
                "tool.pytest.ini_options" => {
                    saw_ini_options = true;
                    PyprojectSection::IniOptions
                }
                _ => PyprojectSection::None,
            };
            continue;
        }

        if section == PyprojectSection::None {
            continue;
        }

        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let raw_key = k.trim();
        let val = v.trim();
        if section == PyprojectSection::ToolPytest {
            saw_native_tool_pytest_key = true;
        }
        let target = match section {
            PyprojectSection::ToolPytest => &mut toml_cfg,
            PyprojectSection::IniOptions => &mut ini_cfg,
            PyprojectSection::None => unreachable!(),
        };
        if raw_key == "cache_dir" {
            if let Some(parsed) = parse_toml_string_value(val) {
                let trimmed = parsed.trim();
                if !trimmed.is_empty() {
                    target.cache_dir = Some(trimmed.to_string());
                }
            }
            continue;
        }
        let Some(key) = ConfigKey::parse(raw_key) else {
            continue;
        };
        if val.starts_with('[') {
            if contains_unquoted_close_bracket(val) {
                target.set_list(key, parse_toml_string_list(val));
            } else {
                active_array_key = Some((section, key));
                array_buf.clear();
                array_buf.push_str(val);
            }
        } else {
            let raw_value = parse_toml_string_value(val)
                .unwrap_or_else(|| val.trim_matches(|c| c == '"' || c == '\'').to_string());
            target.set_list(key, split_ini_args(&raw_value));
        }
    }

    let loaded = saw_ini_options || saw_native_tool_pytest_key;
    // Pytest 9's native [tool.pytest] table takes precedence over legacy [tool.pytest.ini_options].
    let cfg = if !toml_cfg.is_empty() {
        toml_cfg
    } else {
        ini_cfg
    };
    (cfg, loaded)
}

/// Parse a dedicated pytest TOML config (`pytest.toml` / `.pytest.toml`) `[pytest]` table.
pub(super) fn parse_pytest_toml_config(content: &str) -> PytestConfig {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut cfg = PytestConfig::default();
    let mut in_section = false;
    let mut active_array_key: Option<ConfigKey> = None;
    let mut array_buf = String::new();

    for raw_line in content.lines() {
        if !in_section && active_array_key.is_none() && !raw_line.trim_start().starts_with('[') {
            continue;
        }
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if let Some(key) = active_array_key {
            array_buf.push(' ');
            array_buf.push_str(line);
            if contains_unquoted_close_bracket(line) {
                cfg.set_list(key, parse_toml_string_list(&array_buf));
                active_array_key = None;
                array_buf.clear();
            }
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_section = line[1..line.len() - 1].trim() == "pytest";
            continue;
        }
        if !in_section {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let raw_key = k.trim();
        let val = v.trim();
        if raw_key == "cache_dir" {
            if let Some(parsed) = parse_toml_string_value(val) {
                let trimmed = parsed.trim();
                if !trimmed.is_empty() {
                    cfg.cache_dir = Some(trimmed.to_string());
                }
            }
            continue;
        }
        let Some(key) = ConfigKey::parse(raw_key) else {
            continue;
        };
        if val.starts_with('[') {
            if contains_unquoted_close_bracket(val) {
                cfg.set_list(key, parse_toml_string_list(val));
            } else {
                active_array_key = Some(key);
                array_buf.clear();
                array_buf.push_str(val);
            }
        } else if let Some(parsed) = parse_toml_string_value(val) {
            cfg.set_list(key, split_ini_args(&parsed));
        }
    }
    cfg
}

enum IniActiveValue {
    Key(ConfigKey, String),
    CacheDir(String),
}

pub(super) fn parse_ini_pytest_config(content: &str, section_name: &str) -> PytestConfig {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut cfg = PytestConfig::default();
    let mut in_section = false;
    let mut active: Option<IniActiveValue> = None;

    fn flush(cfg: &mut PytestConfig, active: &mut Option<IniActiveValue>) {
        match active.take() {
            Some(IniActiveValue::Key(key, raw)) => {
                cfg.set_list(key, split_ini_args(&raw));
            }
            Some(IniActiveValue::CacheDir(raw)) => {
                let value = raw.trim();
                if !value.is_empty() {
                    cfg.cache_dir = Some(value.to_string());
                }
            }
            None => {}
        }
    }

    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }
        let is_indented = raw_line.starts_with(' ') || raw_line.starts_with('\t');
        if !is_indented {
            if let Some(raw_header) = parse_ini_section_header(trimmed) {
                flush(&mut cfg, &mut active);
                in_section = raw_header.trim() == section_name;
                continue;
            }
        }
        if !in_section {
            continue;
        }

        if is_indented {
            match active.as_mut() {
                Some(IniActiveValue::Key(_, raw) | IniActiveValue::CacheDir(raw)) => {
                    raw.push('\n');
                    raw.push_str(trimmed);
                }
                None => {}
            }
            continue;
        }

        flush(&mut cfg, &mut active);
        let parsed = match trimmed.split_once('=') {
            Some((k, v)) if !k.contains(':') => Some((k, v)),
            _ => trimmed.split_once(':'),
        };
        let Some((k, v)) = parsed else {
            continue;
        };
        let raw_key = k.trim();
        if raw_key == "cache_dir" {
            active = Some(IniActiveValue::CacheDir(v.trim().to_string()));
            continue;
        }
        if let Some(key) = ConfigKey::parse(raw_key) {
            active = Some(IniActiveValue::Key(key, v.trim().to_string()));
        }
    }
    flush(&mut cfg, &mut active);
    cfg
}

#[cfg(test)]
mod tests {
    use super::super::cli::PytestOverrides;
    use super::super::DEFAULT_NORECURSEDIRS;
    use super::*;

    #[test]
    fn parse_pyproject_pytest_config_should_extract_testpaths_and_norecursedirs() {
        let toml = r#"
[tool.pytest.ini_options]
testpaths = [
    "tests", # primary suite
    "integration_tests",
]
norecursedirs = ["examples", "build*"]
"#;
        let cfg = parse_pyproject_pytest_config(toml);
        assert_eq!(cfg.testpaths, vec!["tests", "integration_tests"]);
        assert_eq!(
            cfg.norecursedirs.as_deref(),
            Some(&["examples".to_string(), "build*".to_string()][..])
        );
    }

    #[test]
    fn parse_pyproject_pytest_config_should_support_native_tool_pytest_table() {
        let toml = r#"
[tool.pytest]
strict = true
testpaths = [
    "tests",
    "unit_tests",
]
norecursedirs = ["benchmarks", "dist*"]
addopts = ["-ra", "--import-mode=importlib"]
"#;
        let cfg = parse_pyproject_pytest_config(toml);
        assert_eq!(cfg.testpaths, vec!["tests", "unit_tests"]);
        assert_eq!(
            cfg.norecursedirs.as_deref(),
            Some(&["benchmarks".to_string(), "dist*".to_string()][..])
        );
    }

    #[test]
    fn parse_pyproject_pytest_config_should_prefer_tool_pytest_over_ini_options() {
        let toml = r#"
[tool.pytest.ini_options]
testpaths = ["legacy_tests"]
norecursedirs = ["legacy_skip"]

[tool.pytest]
testpaths = ["tests"]
"#;
        let cfg = parse_pyproject_pytest_config(toml);
        assert_eq!(cfg.testpaths, vec!["tests"]);
        assert!(cfg.norecursedirs.is_none());

        // When [tool.pytest] has no testpaths/norecursedirs, fall back to [tool.pytest.ini_options].
        let fallback_toml = r#"
[tool.pytest]
strict = true

[tool.pytest.ini_options]
testpaths = ["tests"]
"#;
        let fallback_cfg = parse_pyproject_pytest_config(fallback_toml);
        assert_eq!(fallback_cfg.testpaths, vec!["tests"]);
    }

    #[test]
    fn parse_ini_pytest_config_should_extract_multiline_testpaths() {
        let ini = r#"
[pytest]
testpaths =
    tests
    extra_tests
norecursedirs = examples dist
"#;
        let cfg = parse_ini_pytest_config(ini, "pytest");
        assert_eq!(cfg.testpaths, vec!["tests", "extra_tests"]);
        assert_eq!(
            cfg.norecursedirs.as_deref(),
            Some(&["examples".to_string(), "dist".to_string()][..])
        );
    }

    #[test]
    fn parse_configs_should_strip_leading_utf8_bom() {
        let bom_ini = "\u{feff}[pytest]\ntestpaths = tests\nnorecursedirs = dist\n";
        let ini_cfg = parse_ini_pytest_config(bom_ini, "pytest");
        assert_eq!(ini_cfg.testpaths, vec!["tests"]);
        assert_eq!(
            ini_cfg.norecursedirs.as_deref(),
            Some(&["dist".to_string()][..])
        );

        let bom_toml = "\u{feff}[tool.pytest.ini_options]\ntestpaths = [\"tests\"]\n";
        let toml_cfg = parse_pyproject_pytest_config(bom_toml);
        assert_eq!(toml_cfg.testpaths, vec!["tests"]);
    }

    #[test]
    fn parse_pyproject_should_handle_brackets_inside_quoted_toml_array_elements() {
        let toml = r#"
[tool.pytest.ini_options]
norecursedirs = ["[cache]", "dist", '[tmp]']
testpaths = [
    "[unit]",
    "integration",
]
"#;
        let cfg = parse_pyproject_pytest_config(toml);
        assert_eq!(
            cfg.norecursedirs.as_deref(),
            Some(
                &[
                    "[cache]".to_string(),
                    "dist".to_string(),
                    "[tmp]".to_string()
                ][..]
            )
        );
        assert_eq!(cfg.testpaths, vec!["[unit]", "integration"]);
    }

    #[test]
    fn parse_toml_string_value_should_decode_standard_escapes_and_preserve_literal_strings() {
        assert_eq!(
            parse_toml_string_value(r#""a\nb\rc\td\\e\"f""#).as_deref(),
            Some("a\nb\rc\td\\e\"f")
        );
        assert_eq!(
            parse_toml_string_value(r#"'a\nb\tc\\d'"#).as_deref(),
            Some(r"a\nb\tc\\d")
        );
    }

    #[test]
    fn parse_toml_string_list_should_decode_standard_escapes_in_basic_strings() {
        let list = parse_toml_string_list(r#"["a\nb", "c\td", "e\rf", "g\"h\\i", 'j\nk']"#);
        assert_eq!(list, vec!["a\nb", "c\td", "e\rf", "g\"h\\i", r"j\nk"]);
    }

    #[test]
    fn parse_toml_string_value_should_reject_embedded_unescaped_quotes() {
        assert_eq!(parse_toml_string_value(r#""a" "b""#), None);
        assert_eq!(parse_toml_string_value("'a' 'b'"), None);
        assert_eq!(parse_toml_string_value(r#""unclosed\""#), None);
    }

    #[test]
    fn parse_pytest_config_should_extract_addopts_from_toml_and_ini() {
        let toml = r#"
[tool.pytest.ini_options]
addopts = ["-ra", "-k", "test_one"]
"#;
        assert_eq!(
            parse_pyproject_pytest_config(toml).addopts,
            vec!["-ra", "-k", "test_one"]
        );

        let native = r#"
[tool.pytest]
addopts = "-q --maxfail=1"
"#;
        assert_eq!(
            parse_pyproject_pytest_config(native).addopts,
            vec!["-q", "--maxfail=1"]
        );

        let ini = "[pytest]\naddopts = -q -k 'test_one or test_two'\n";
        assert_eq!(
            parse_ini_pytest_config(ini, "pytest").addopts,
            vec!["-q", "-k", "test_one or test_two"]
        );

        let toml_dedicated = "[pytest]\naddopts = [\"--lf\"]\n";
        assert_eq!(
            parse_pytest_toml_config(toml_dedicated).addopts,
            vec!["--lf"]
        );

        let overrides =
            PytestOverrides::from_cli_args(&["-o".to_string(), "addopts=-x -q".to_string()]);
        assert_eq!(
            overrides.addopts,
            Some(vec!["-x".to_string(), "-q".to_string()])
        );
    }

    #[test]
    fn parse_pytest_config_should_extract_cache_dir_from_toml_and_ini() {
        let toml = r#"
[tool.pytest.ini_options]
cache_dir = ".cache/pytest"
"#;
        assert_eq!(
            parse_pyproject_pytest_config(toml).cache_dir.as_deref(),
            Some(".cache/pytest")
        );

        let ini = "[pytest]\ncache_dir = .my cache/pytest\n";
        assert_eq!(
            parse_ini_pytest_config(ini, "pytest").cache_dir.as_deref(),
            Some(".my cache/pytest")
        );
    }

    #[test]
    fn effective_norecursedirs_should_use_pytest_defaults_only_when_unset() {
        let unset = PytestConfig::default();
        let expected_defaults: Vec<String> = DEFAULT_NORECURSEDIRS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        assert_eq!(unset.effective_norecursedirs(), expected_defaults);

        let toml_empty = parse_pyproject_pytest_config("[tool.pytest]\nnorecursedirs = []\n");
        assert!(!toml_empty.is_empty());
        assert_eq!(toml_empty.norecursedirs, Some(Vec::new()));
        assert!(toml_empty.effective_norecursedirs().is_empty());

        let ini_empty = parse_ini_pytest_config("[pytest]\nnorecursedirs =\n", "pytest");
        assert!(!ini_empty.is_empty());
        assert_eq!(ini_empty.norecursedirs, Some(Vec::new()));
        assert!(ini_empty.effective_norecursedirs().is_empty());

        let custom = parse_ini_pytest_config("[pytest]\nnorecursedirs = custom_skip\n", "pytest");
        assert_eq!(custom.effective_norecursedirs(), vec!["custom_skip"]);

        // Explicit [tool.pytest] norecursedirs = [] wins over [tool.pytest.ini_options].
        let override_empty = parse_pyproject_pytest_config(
            "[tool.pytest.ini_options]\nnorecursedirs = [\"legacy\"]\n\n[tool.pytest]\nnorecursedirs = []\n",
        );
        assert_eq!(override_empty.norecursedirs, Some(Vec::new()));

        let ini_multiline =
            parse_ini_pytest_config("[pytest]\nnorecursedirs =\n    foo\n    bar\n", "pytest");
        assert_eq!(ini_multiline.effective_norecursedirs(), vec!["foo", "bar"]);
    }

    #[test]
    fn parse_ini_pytest_config_should_match_iniconfig_quoting_colon_and_header_comments() {
        let quoted = parse_ini_pytest_config("[pytest]\ntestpaths = \"my tests\"\n", "pytest");
        assert_eq!(quoted.testpaths, vec!["my tests"]);

        let colon = parse_ini_pytest_config("[pytest]\ntestpaths: unit\n", "pytest");
        assert_eq!(colon.testpaths, vec!["unit"]);

        let header_comment =
            parse_ini_pytest_config("[pytest] # comment\ntestpaths = unit\n", "pytest");
        assert_eq!(header_comment.testpaths, vec!["unit"]);

        let escaped =
            parse_ini_pytest_config("[pytest]\ntestpaths = 'a b' \"c\\\"d\" e\\ f\n", "pytest");
        assert_eq!(escaped.testpaths, vec!["a b", "c\"d", "e f"]);

        let multiline_quoted = parse_ini_pytest_config(
            "[pytest]\ntestpaths =\n    \"my tests\"\n    other\n",
            "pytest",
        );
        assert_eq!(multiline_quoted.testpaths, vec!["my tests", "other"]);

        let python_files =
            parse_ini_pytest_config("[pytest]\npython_files = check_*.py foo_*.py\n", "pytest");
        assert_eq!(
            python_files.python_files.as_deref(),
            Some(&["check_*.py".to_string(), "foo_*.py".to_string()][..])
        );
    }

    #[test]
    fn parse_toml_pytest_config_should_read_top_level_testpaths_and_python_files() {
        let toml = r#"
[pytest]
testpaths = ["tests", "unit tests"]
python_files = ["check_*.py"]

[tool.other]
testpaths = ["ignored"]
"#;
        let cfg = parse_pytest_toml_config(toml);
        assert_eq!(cfg.testpaths, vec!["tests", "unit tests"]);
        assert_eq!(
            cfg.python_files.as_deref(),
            Some(&["check_*.py".to_string()][..])
        );
    }
}
