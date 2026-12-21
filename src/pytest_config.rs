use std::fs;
use std::path::Path;

use crate::cache::scan_pytest_short_flags;
use crate::scheduler::SchedulerMode;

/// Pytest's default `norecursedirs` patterns (from `_pytest.python`).
pub const DEFAULT_NORECURSEDIRS: &[&str] = &[
    "*.egg",
    ".*",
    "_darcs",
    "build",
    "CVS",
    "dist",
    "node_modules",
    "venv",
    "{arch}",
];

/// Pytest configuration values read from `pytest.ini`, `pyproject.toml`, `tox.ini`, or `setup.cfg`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PytestConfig {
    pub testpaths: Vec<String>,
    /// `None` when unset (so pytest defaults apply); `Some(list)` when explicitly configured.
    pub norecursedirs: Option<Vec<String>>,
    pub cache_dir: Option<String>,
}

/// Project-level `fast-pytest` settings read from `[tool.fast-pytest]` in `pyproject.toml`.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct FastPytestConfig {
    pub jobs: Option<usize>,
    pub serial_patterns: Vec<String>,
    pub cache_file: Option<String>,
    pub no_cache: Option<bool>,
    pub junitxml: Option<String>,
    pub pytest: Option<String>,
    pub split_outliers: Option<bool>,
    pub split_threshold: Option<f64>,
    pub scheduler: Option<SchedulerMode>,
}

/// Load `[tool.fast-pytest]` settings from `<root>/pyproject.toml`, if present,
/// returning the raw file contents alongside the parsed config so callers can reuse
/// it when loading `[tool.pytest]` / `[tool.pytest.ini_options]` without a second disk read.
///
/// Emits a non-fatal warning to stderr for unrecognized keys to catch typos while
/// keeping configs forward-compatible across `fast-pytest` versions.
pub fn load_fast_pytest_config_with_source(
    root: &Path,
) -> Result<(FastPytestConfig, Option<String>), String> {
    let Ok(text) = fs::read_to_string(root.join("pyproject.toml")) else {
        return Ok((FastPytestConfig::default(), None));
    };
    let (cfg, warnings) = parse_fast_pytest_config_with_warnings(&text)?;
    for warning in warnings {
        eprintln!("fast-pytest: warning: {warning}");
    }
    Ok((cfg, Some(text)))
}

/// Parse `[tool.fast-pytest]` settings from `pyproject.toml` text.
#[cfg(test)]
pub fn parse_fast_pytest_config(content: &str) -> Result<FastPytestConfig, String> {
    parse_fast_pytest_config_with_warnings(content).map(|(cfg, _)| cfg)
}

/// Parse `[tool.fast-pytest]` settings from `pyproject.toml` text and collect
/// non-fatal warnings for unrecognized keys.
pub fn parse_fast_pytest_config_with_warnings(
    content: &str,
) -> Result<(FastPytestConfig, Vec<String>), String> {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut cfg = FastPytestConfig::default();
    let mut warnings = Vec::new();
    let mut in_section = false;
    let mut reading_serial_array = false;
    let mut array_buf = String::new();

    for raw_line in content.lines() {
        if !in_section && !reading_serial_array && !raw_line.trim_start().starts_with('[') {
            continue;
        }
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if reading_serial_array {
            array_buf.push(' ');
            array_buf.push_str(line);
            if contains_unquoted_close_bracket(line) {
                cfg.serial_patterns = parse_toml_string_list(&array_buf);
                reading_serial_array = false;
                array_buf.clear();
            }
            continue;
        }

        if line.starts_with('[') && line.ends_with(']') {
            let header = line[1..line.len() - 1].trim();
            in_section = header == "tool.fast-pytest";
            continue;
        }

        if !in_section {
            continue;
        }

        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();

        match key {
            "jobs" => {
                let parsed = val.parse::<usize>().map_err(|_| {
                    format!("invalid [tool.fast-pytest] jobs value in pyproject.toml: {val}")
                })?;
                if parsed == 0 {
                    return Err(
                        "[tool.fast-pytest] jobs in pyproject.toml must be at least 1".to_string(),
                    );
                }
                cfg.jobs = Some(parsed);
            }
            "serial_patterns" | "serial-patterns" => {
                if val.starts_with('[') {
                    if contains_unquoted_close_bracket(val) {
                        cfg.serial_patterns = parse_toml_string_list(val);
                    } else {
                        reading_serial_array = true;
                        array_buf.clear();
                        array_buf.push_str(val);
                    }
                } else if let Some(s) = parse_toml_string_value(val) {
                    if !s.trim().is_empty() {
                        cfg.serial_patterns = vec![s];
                    }
                } else {
                    return Err(format!(
                        "invalid [tool.fast-pytest] {key} value in pyproject.toml: {val}"
                    ));
                }
            }
            "cache_file" | "cache-file" => {
                let s = parse_toml_string_value(val).ok_or_else(|| {
                    format!("invalid [tool.fast-pytest] {key} value in pyproject.toml: {val}")
                })?;
                if !s.trim().is_empty() {
                    cfg.cache_file = Some(s);
                }
            }
            "no_cache" | "no-cache" => match val {
                "true" => cfg.no_cache = Some(true),
                "false" => cfg.no_cache = Some(false),
                _ => {
                    return Err(format!(
                        "invalid [tool.fast-pytest] {key} value in pyproject.toml: {val}"
                    ));
                }
            },
            "junitxml" | "junit-xml" => {
                let s = parse_toml_string_value(val).ok_or_else(|| {
                    format!("invalid [tool.fast-pytest] {key} value in pyproject.toml: {val}")
                })?;
                if !s.trim().is_empty() {
                    cfg.junitxml = Some(s);
                }
            }
            "pytest" => {
                let s = parse_toml_string_value(val).ok_or_else(|| {
                    format!("invalid [tool.fast-pytest] pytest value in pyproject.toml: {val}")
                })?;
                if !s.trim().is_empty() {
                    cfg.pytest = Some(s);
                }
            }
            "split_outliers" | "split-outliers" => match val {
                "true" => cfg.split_outliers = Some(true),
                "false" => cfg.split_outliers = Some(false),
                _ => {
                    return Err(format!(
                        "invalid [tool.fast-pytest] {key} value in pyproject.toml: {val}"
                    ));
                }
            },
            "split_threshold" | "split-threshold" => {
                let parsed = val.parse::<f64>().map_err(|_| {
                    format!("invalid [tool.fast-pytest] {key} value in pyproject.toml: {val}")
                })?;
                if !parsed.is_finite() || parsed < 1.0 {
                    return Err(format!(
                        "[tool.fast-pytest] {key} in pyproject.toml must be >= 1.0"
                    ));
                }
                cfg.split_threshold = Some(parsed);
            }
            "scheduler" => {
                let s = parse_toml_string_value(val).ok_or_else(|| {
                    format!("invalid [tool.fast-pytest] scheduler value in pyproject.toml: {val}")
                })?;
                let mode = SchedulerMode::parse(&s).ok_or_else(|| {
                    format!(
                        "invalid [tool.fast-pytest] scheduler value in pyproject.toml: {s} (expected \"auto\", \"dynamic\", or \"static\")"
                    )
                })?;
                cfg.scheduler = Some(mode);
            }
            _ => {
                warnings.push(format!("unknown [tool.fast-pytest] key '{key}'"));
            }
        }
    }

    if reading_serial_array {
        return Err(
            "unclosed [tool.fast-pytest] serial_patterns array in pyproject.toml".to_string(),
        );
    }

    Ok((cfg, warnings))
}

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

fn parse_toml_string_value(raw: &str) -> Option<String> {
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

impl PytestConfig {
    pub fn is_empty(&self) -> bool {
        self.testpaths.is_empty() && self.norecursedirs.is_none() && self.cache_dir.is_none()
    }

    /// Return the effective `norecursedirs` patterns, using pytest defaults when unset.
    pub fn effective_norecursedirs(&self) -> Vec<String> {
        match &self.norecursedirs {
            Some(configured) => configured.clone(),
            None => DEFAULT_NORECURSEDIRS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        }
    }

    fn set_list(&mut self, key: ConfigKey, values: Vec<String>) {
        match key {
            ConfigKey::Testpaths => self.testpaths = values,
            ConfigKey::Norecursedirs => self.norecursedirs = Some(values),
        }
    }

    fn list_mut(&mut self, key: ConfigKey) -> &mut Vec<String> {
        match key {
            ConfigKey::Testpaths => &mut self.testpaths,
            ConfigKey::Norecursedirs => self.norecursedirs.get_or_insert_with(Vec::new),
        }
    }
}

/// Extract the last CLI `-o <key>=<value>` / `--override-ini=<key>=<value>` override before `--`.
///
/// Preserves empty values (e.g. `-o norecursedirs=`) so callers can distinguish an explicit
/// clearing override from the key being absent.
pub fn extract_cli_ini_override(extra_args: &[String], key: &str) -> Option<String> {
    let mut result = None;
    let mut iter = extra_args.iter();
    while let Some(arg) = iter.next() {
        let s = arg.as_str();
        if s == "--" {
            break;
        }
        let override_val = if s == "-o" || s == "--override-ini" {
            iter.next().map(String::as_str)
        } else if let Some(rest) = s.strip_prefix("--override-ini=") {
            Some(rest)
        } else if let Some(rest) = s.strip_prefix("-o") {
            (!rest.is_empty()).then_some(rest)
        } else {
            None
        };
        if let Some(ov) = override_val {
            if let Some((ov_key, ov_val)) = ov.split_once('=') {
                if ov_key.trim() == key {
                    result = Some(ov_val.to_string());
                }
            }
            continue;
        }
        if scan_pytest_short_flags(s).consumes_next {
            iter.next();
        }
    }
    result
}

/// Extract the last CLI `-o norecursedirs=...` / `--override-ini=norecursedirs=...` override.
pub fn extract_cli_norecursedirs(extra_args: &[String]) -> Option<Vec<String>> {
    extract_cli_ini_override(extra_args, "norecursedirs")
        .map(|val| val.split_whitespace().map(String::from).collect())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfigKey {
    Testpaths,
    Norecursedirs,
}

impl ConfigKey {
    fn parse(raw: &str) -> Option<Self> {
        match raw {
            "testpaths" => Some(Self::Testpaths),
            "norecursedirs" => Some(Self::Norecursedirs),
            _ => None,
        }
    }
}

enum ConfigFormat {
    Pyproject,
    Ini(&'static str),
}

const CONFIG_SOURCES: &[(&str, ConfigFormat)] = &[
    ("pytest.ini", ConfigFormat::Ini("pytest")),
    ("pyproject.toml", ConfigFormat::Pyproject),
    ("tox.ini", ConfigFormat::Ini("pytest")),
    ("setup.cfg", ConfigFormat::Ini("tool:pytest")),
];

/// Read `testpaths` and `norecursedirs` from standard pytest config files in precedence order,
/// reusing `cached_pyproject` when `pyproject.toml` was already read by the caller.
pub fn load_pytest_config_with_cached_pyproject(
    root: &Path,
    cached_pyproject: Option<&str>,
) -> PytestConfig {
    for (filename, format) in CONFIG_SOURCES {
        let owned_text;
        let text = match format {
            ConfigFormat::Pyproject => match cached_pyproject {
                Some(cached) => cached,
                None => match fs::read_to_string(root.join(filename)) {
                    Ok(t) => {
                        owned_text = t;
                        &owned_text
                    }
                    Err(_) => continue,
                },
            },
            ConfigFormat::Ini(_) => match fs::read_to_string(root.join(filename)) {
                Ok(t) => {
                    owned_text = t;
                    &owned_text
                }
                Err(_) => continue,
            },
        };
        let cfg = match format {
            ConfigFormat::Pyproject => parse_pyproject_pytest_config(text),
            ConfigFormat::Ini(section) => parse_ini_pytest_config(text, section),
        };
        if !cfg.is_empty() {
            return cfg;
        }
    }
    PytestConfig::default()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PyprojectSection {
    None,
    ToolPytest,
    IniOptions,
}

pub fn parse_pyproject_pytest_config(content: &str) -> PytestConfig {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut toml_cfg = PytestConfig::default();
    let mut ini_cfg = PytestConfig::default();
    let mut section = PyprojectSection::None;
    let mut active_array_key: Option<(PyprojectSection, ConfigKey)> = None;
    let mut array_buf = String::new();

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
                "tool.pytest.ini_options" => PyprojectSection::IniOptions,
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
            let unquoted = val.trim_matches(|c| c == '"' || c == '\'');
            target.set_list(key, unquoted.split_whitespace().map(String::from).collect());
        }
    }

    // Pytest 9's native [tool.pytest] table takes precedence over legacy [tool.pytest.ini_options].
    if !toml_cfg.is_empty() {
        toml_cfg
    } else {
        ini_cfg
    }
}

pub fn parse_ini_pytest_config(content: &str, section_name: &str) -> PytestConfig {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut cfg = PytestConfig::default();
    let mut in_section = false;
    let mut active_key: Option<ConfigKey> = None;

    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            let header = trimmed[1..trimmed.len() - 1].trim();
            in_section = header == section_name;
            active_key = None;
            continue;
        }
        if !in_section {
            continue;
        }

        let is_indented = raw_line.starts_with(' ') || raw_line.starts_with('\t');
        if is_indented {
            if let Some(key) = active_key {
                cfg.list_mut(key)
                    .extend(trimmed.split_whitespace().map(String::from));
            }
            continue;
        }

        active_key = None;
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        let raw_key = k.trim();
        if raw_key == "cache_dir" {
            let value = v.trim();
            if !value.is_empty() {
                cfg.cache_dir = Some(value.to_string());
            }
            continue;
        }
        if let Some(key) = ConfigKey::parse(raw_key) {
            cfg.set_list(key, v.split_whitespace().map(String::from).collect());
            active_key = Some(key);
        }
    }

    cfg
}

fn strip_toml_comment(line: &str) -> &str {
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

fn contains_unquoted_close_bracket(line: &str) -> bool {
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

fn parse_toml_string_list(raw: &str) -> Vec<String> {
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

#[cfg(test)]
mod tests {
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
    fn parse_fast_pytest_config_should_extract_project_options() {
        let toml = r#"
[tool.pytest.ini_options]
testpaths = ["tests"]

[tool.fast-pytest]
jobs = 6
serial_patterns = [
    "*excel*", # shared workbook tests
    "tests/db/*",
]
cache_file = ".cache/fast-pytest.json"
no_cache = false
junitxml = "reports/junit.xml"
pytest = "uv run --no-sync pytest"
"#;
        let cfg = parse_fast_pytest_config(toml).expect("parse [tool.fast-pytest]");
        assert_eq!(cfg.jobs, Some(6));
        assert_eq!(cfg.serial_patterns, vec!["*excel*", "tests/db/*"]);
        assert_eq!(cfg.cache_file.as_deref(), Some(".cache/fast-pytest.json"));
        assert_eq!(cfg.no_cache, Some(false));
        assert_eq!(cfg.junitxml.as_deref(), Some("reports/junit.xml"));
        assert_eq!(cfg.pytest.as_deref(), Some("uv run --no-sync pytest"));
    }

    #[test]
    fn parse_fast_pytest_config_should_parse_and_validate_split_options() {
        let toml = r#"
[tool.fast-pytest]
split_outliers = false
split_threshold = 1.5
"#;
        let cfg = parse_fast_pytest_config(toml).expect("parse split options");
        assert_eq!(cfg.split_outliers, Some(false));
        assert_eq!(cfg.split_threshold, Some(1.5));

        let bad_threshold = "[tool.fast-pytest]\nsplit_threshold = 0.5\n";
        assert!(parse_fast_pytest_config(bad_threshold).is_err());

        let bad_bool = "[tool.fast-pytest]\nsplit-outliers = maybe\n";
        assert!(parse_fast_pytest_config(bad_bool).is_err());
    }

    #[test]
    fn parse_fast_pytest_config_should_support_kebab_case_and_reject_invalid_values() {
        let toml = r#"
[tool.fast-pytest]
serial-patterns = "*serial*"
cache-file = 'custom-cache.json'
no-cache = true
junit-xml = "out.xml"
"#;
        let cfg = parse_fast_pytest_config(toml).expect("parse kebab-case [tool.fast-pytest]");
        assert_eq!(cfg.serial_patterns, vec!["*serial*"]);
        assert_eq!(cfg.cache_file.as_deref(), Some("custom-cache.json"));
        assert_eq!(cfg.no_cache, Some(true));
        assert_eq!(cfg.junitxml.as_deref(), Some("out.xml"));

        let bad_jobs = "[tool.fast-pytest]\njobs = 0\n";
        assert!(parse_fast_pytest_config(bad_jobs).is_err());

        let bad_bool = "[tool.fast-pytest]\nno_cache = maybe\n";
        assert!(parse_fast_pytest_config(bad_bool).is_err());

        let dyn_cfg = parse_fast_pytest_config("[tool.fast-pytest]\nscheduler = \"static\"\n")
            .expect("parse scheduler = static");
        assert_eq!(dyn_cfg.scheduler, Some(SchedulerMode::Static));

        let bad_sched = "[tool.fast-pytest]\nscheduler = \"round-robin\"\n";
        assert!(parse_fast_pytest_config(bad_sched).is_err());
    }

    #[test]
    fn parse_fast_pytest_config_with_warnings_should_report_unknown_keys() {
        let toml = r#"
[tool.fast-pytest]
job = 4
split_treshold = 1.5
jobs = 2
"#;
        let (cfg, warnings) =
            parse_fast_pytest_config_with_warnings(toml).expect("unknown keys remain non-fatal");
        assert_eq!(cfg.jobs, Some(2));
        assert_eq!(
            warnings,
            vec![
                "unknown [tool.fast-pytest] key 'job'".to_string(),
                "unknown [tool.fast-pytest] key 'split_treshold'".to_string(),
            ]
        );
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
    fn parse_toml_string_value_should_reject_embedded_unescaped_quotes_and_unclosed_arrays() {
        assert_eq!(parse_toml_string_value(r#""a" "b""#), None);
        assert_eq!(parse_toml_string_value("'a' 'b'"), None);
        assert_eq!(parse_toml_string_value(r#""unclosed\""#), None);

        let unclosed_array = "[tool.fast-pytest]\nserial_patterns = [\n    \"*excel*\"\n";
        let err = parse_fast_pytest_config(unclosed_array)
            .expect_err("unclosed multiline serial_patterns should error");
        assert!(err.contains("unclosed"), "unexpected error: {err}");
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
    fn extract_cli_ini_override_and_norecursedirs_should_match_pytest_precedence() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();

        assert_eq!(extract_cli_norecursedirs(&to_vec(&["-q"])), None);
        assert_eq!(
            extract_cli_norecursedirs(&to_vec(&["-k", "norecursedirs=foo"])),
            None
        );
        assert_eq!(
            extract_cli_norecursedirs(&to_vec(&["--", "-o", "norecursedirs=ignored"])),
            None
        );
        assert_eq!(
            extract_cli_norecursedirs(&to_vec(&[
                "-o",
                "norecursedirs=first",
                "--override-ini=norecursedirs = .* worktrees",
            ])),
            Some(to_vec(&[".*", "worktrees"]))
        );
        assert_eq!(
            extract_cli_norecursedirs(&to_vec(&["-onorecursedirs="])),
            Some(Vec::new())
        );
        assert_eq!(
            extract_cli_norecursedirs(&to_vec(&["--override-ini", "norecursedirs=a b"])),
            Some(to_vec(&["a", "b"]))
        );
        assert_eq!(
            extract_cli_ini_override(&to_vec(&["-o", "cache_dir = .custom "]), "cache_dir")
                .as_deref(),
            Some(" .custom ")
        );
    }
}
