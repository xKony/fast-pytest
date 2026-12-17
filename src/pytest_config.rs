use std::fs;
use std::path::Path;

/// Pytest configuration values read from `pytest.ini`, `pyproject.toml`, `tox.ini`, or `setup.cfg`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PytestConfig {
    pub testpaths: Vec<String>,
    pub norecursedirs: Vec<String>,
}

impl PytestConfig {
    pub fn is_empty(&self) -> bool {
        self.testpaths.is_empty() && self.norecursedirs.is_empty()
    }

    fn list_mut(&mut self, key: ConfigKey) -> &mut Vec<String> {
        match key {
            ConfigKey::Testpaths => &mut self.testpaths,
            ConfigKey::Norecursedirs => &mut self.norecursedirs,
        }
    }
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

/// Read `testpaths` and `norecursedirs` from standard pytest config files in precedence order.
pub fn load_pytest_config(root: &Path) -> PytestConfig {
    for (filename, format) in CONFIG_SOURCES {
        let Ok(text) = fs::read_to_string(root.join(filename)) else {
            continue;
        };
        let cfg = match format {
            ConfigFormat::Pyproject => parse_pyproject_pytest_config(&text),
            ConfigFormat::Ini(section) => parse_ini_pytest_config(&text, section),
        };
        if !cfg.is_empty() {
            return cfg;
        }
    }
    PytestConfig::default()
}

pub fn parse_pyproject_pytest_config(content: &str) -> PytestConfig {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut cfg = PytestConfig::default();
    let mut in_section = false;
    let mut active_array_key: Option<ConfigKey> = None;
    let mut array_buf = String::new();

    for raw_line in content.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if let Some(key) = active_array_key {
            array_buf.push(' ');
            array_buf.push_str(line);
            if contains_unquoted_close_bracket(line) {
                *cfg.list_mut(key) = parse_toml_string_list(&array_buf);
                active_array_key = None;
                array_buf.clear();
            }
            continue;
        }

        if line.starts_with('[') && line.ends_with(']') {
            let header = line[1..line.len() - 1].trim();
            in_section = header == "tool.pytest.ini_options";
            continue;
        }

        if !in_section {
            continue;
        }

        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let Some(key) = ConfigKey::parse(k.trim()) else {
            continue;
        };
        let val = v.trim();
        if val.starts_with('[') {
            if contains_unquoted_close_bracket(val) {
                *cfg.list_mut(key) = parse_toml_string_list(val);
            } else {
                active_array_key = Some(key);
                array_buf.clear();
                array_buf.push_str(val);
            }
        } else {
            let unquoted = val.trim_matches(|c| c == '"' || c == '\'');
            *cfg.list_mut(key) = unquoted.split_whitespace().map(String::from).collect();
        }
    }

    cfg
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
        if let Some(key) = ConfigKey::parse(k.trim()) {
            *cfg.list_mut(key) = v.split_whitespace().map(String::from).collect();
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
    let mut chars = raw.chars().peekable();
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
                        item.push(next_c);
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
        assert_eq!(cfg.norecursedirs, vec!["examples", "build*"]);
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
        assert_eq!(cfg.norecursedirs, vec!["examples", "dist"]);
    }

    #[test]
    fn parse_configs_should_strip_leading_utf8_bom() {
        let bom_ini = "\u{feff}[pytest]\ntestpaths = tests\nnorecursedirs = dist\n";
        let ini_cfg = parse_ini_pytest_config(bom_ini, "pytest");
        assert_eq!(ini_cfg.testpaths, vec!["tests"]);
        assert_eq!(ini_cfg.norecursedirs, vec!["dist"]);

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
        assert_eq!(cfg.norecursedirs, vec!["[cache]", "dist", "[tmp]"]);
        assert_eq!(cfg.testpaths, vec!["[unit]", "integration"]);
    }
}
