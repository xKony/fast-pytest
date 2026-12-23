use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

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

/// Pytest's default `python_files` patterns (from `_pytest.python`).
pub const DEFAULT_PYTHON_FILES: &[&str] = &["test_*.py", "*_test.py"];

/// Pytest configuration values read from pytest's standard config files.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PytestConfig {
    pub testpaths: Vec<String>,
    /// `None` when unset (so pytest defaults apply); `Some(list)` when explicitly configured.
    pub norecursedirs: Option<Vec<String>>,
    /// `None` when unset (so pytest defaults apply); `Some(list)` when explicitly configured.
    pub python_files: Option<Vec<String>>,
    pub cache_dir: Option<String>,
    /// Configured `addopts` from the selected pytest config file, in order.
    pub addopts: Vec<String>,
}

/// Pytest CLI configuration overrides forwarded after `--`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PytestOverrides {
    /// Forwarded `-c` / `--config-file` path (relative paths resolve against the project root).
    pub config_file: Option<String>,
    pub testpaths: Option<Vec<String>>,
    pub norecursedirs: Option<Vec<String>>,
    pub python_files: Option<Vec<String>>,
    pub cache_dir: Option<String>,
    /// Forwarded `-o addopts=...` override, split like pytest's INI `args` values.
    pub addopts: Option<Vec<String>>,
}

impl PytestOverrides {
    /// Extract the last forwarded config file and `-o`/`--override-ini` values before `--`.
    pub fn from_cli_args(extra_args: &[String]) -> Self {
        let mut config_file = None;
        let mut iter = extra_args.iter();
        while let Some(arg) = iter.next() {
            let s = arg.as_str();
            if s == "--" {
                break;
            }
            if s == "-c" || s == "--config-file" {
                if let Some(val) = iter.next() {
                    if !val.trim().is_empty() {
                        config_file = Some(val.clone());
                    }
                }
                continue;
            }
            if let Some(rest) = s.strip_prefix("--config-file=") {
                if !rest.trim().is_empty() {
                    config_file = Some(rest.to_string());
                }
                continue;
            }
            if let Some(rest) = s.strip_prefix("-c") {
                if !rest.is_empty() {
                    config_file = Some(rest.to_string());
                }
                continue;
            }
            if scan_pytest_short_flags(s).consumes_next {
                iter.next();
            }
        }

        Self {
            config_file,
            testpaths: extract_cli_ini_override(extra_args, "testpaths")
                .map(|v| split_ini_args(&v)),
            norecursedirs: extract_cli_ini_override(extra_args, "norecursedirs")
                .map(|v| split_ini_args(&v)),
            python_files: extract_cli_ini_override(extra_args, "python_files")
                .map(|v| split_ini_args(&v)),
            cache_dir: extract_cli_ini_override(extra_args, "cache_dir")
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty()),
            addopts: extract_cli_ini_override(extra_args, "addopts").map(|v| split_ini_args(&v)),
        }
    }

    pub fn apply(&self, cfg: &mut PytestConfig) {
        if let Some(values) = &self.testpaths {
            cfg.testpaths = values.clone();
        }
        if let Some(values) = &self.norecursedirs {
            cfg.norecursedirs = Some(values.clone());
        }
        if let Some(values) = &self.python_files {
            cfg.python_files = Some(values.clone());
        }
        if let Some(value) = &self.cache_dir {
            cfg.cache_dir = Some(value.clone());
        }
        if let Some(values) = &self.addopts {
            cfg.addopts = values.clone();
        }
    }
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
        self.testpaths.is_empty()
            && self.norecursedirs.is_none()
            && self.python_files.is_none()
            && self.cache_dir.is_none()
            && self.addopts.is_empty()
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

    /// Return the effective `python_files` patterns, using pytest defaults when unset.
    pub fn effective_python_files(&self) -> Vec<String> {
        match &self.python_files {
            Some(configured) => configured.clone(),
            None => DEFAULT_PYTHON_FILES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        }
    }

    fn set_list(&mut self, key: ConfigKey, values: Vec<String>) {
        match key {
            ConfigKey::Testpaths => self.testpaths = values,
            ConfigKey::Norecursedirs => self.norecursedirs = Some(values),
            ConfigKey::PythonFiles => self.python_files = Some(values),
            ConfigKey::Addopts => self.addopts = values,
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
#[cfg(test)]
pub fn extract_cli_norecursedirs(extra_args: &[String]) -> Option<Vec<String>> {
    extract_cli_ini_override(extra_args, "norecursedirs").map(|val| split_ini_args(&val))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfigKey {
    Testpaths,
    Norecursedirs,
    PythonFiles,
    Addopts,
}

impl ConfigKey {
    fn parse(raw: &str) -> Option<Self> {
        match raw {
            "testpaths" => Some(Self::Testpaths),
            "norecursedirs" => Some(Self::Norecursedirs),
            "python_files" => Some(Self::PythonFiles),
            "addopts" => Some(Self::Addopts),
            _ => None,
        }
    }
}

/// Quote argument tokens for a pytest INI `args` value using POSIX `shlex.split`
/// semantics, so `split_ini_args(&join_ini_args(args)) == args`.
pub(crate) fn join_ini_args(args: &[String]) -> String {
    let mut out = String::new();
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        out.push('\'');
        for ch in arg.chars() {
            if ch == '\'' {
                // Close the single-quoted segment, add an escaped single quote, then reopen.
                out.push_str("'\"'\"'");
            } else {
                out.push(ch);
            }
        }
        out.push('\'');
    }
    out
}

/// Split a pytest INI `args` / `paths` value using POSIX `shlex.split` semantics.
pub(crate) fn split_ini_args(raw: &str) -> Vec<String> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Quote {
        None,
        Single,
        Double,
    }

    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut quote = Quote::None;
    let mut chars = raw.chars().peekable();

    while let Some(ch) = chars.next() {
        match quote {
            Quote::Single => {
                if ch == '\'' {
                    quote = Quote::None;
                } else {
                    current.push(ch);
                }
            }
            Quote::Double => {
                if ch == '\\' {
                    match chars.peek().copied() {
                        Some('"' | '\\') => {
                            if let Some(escaped) = chars.next() {
                                current.push(escaped);
                            }
                        }
                        Some(_) => current.push('\\'),
                        None => {}
                    }
                } else if ch == '"' {
                    quote = Quote::None;
                } else {
                    current.push(ch);
                }
            }
            Quote::None => {
                if ch == '\\' {
                    if let Some(escaped) = chars.next() {
                        current.push(escaped);
                        in_token = true;
                    }
                } else if ch == '\'' {
                    quote = Quote::Single;
                    in_token = true;
                } else if ch == '"' {
                    quote = Quote::Double;
                    in_token = true;
                } else if ch.is_whitespace() {
                    if in_token {
                        tokens.push(std::mem::take(&mut current));
                        in_token = false;
                    }
                } else {
                    current.push(ch);
                    in_token = true;
                }
            }
        }
    }
    if in_token || quote != Quote::None {
        tokens.push(current);
    }
    tokens
}

enum ConfigFormat {
    Pyproject,
    PytestToml,
    CustomToml,
    /// A dedicated pytest INI file (always selected when present).
    DedicatedIni(&'static str),
    /// A generic INI file selected only when the pytest section exists.
    Ini(&'static str),
}

const CONFIG_SOURCES: &[(&str, ConfigFormat)] = &[
    ("pytest.toml", ConfigFormat::PytestToml),
    (".pytest.toml", ConfigFormat::PytestToml),
    ("pytest.ini", ConfigFormat::DedicatedIni("pytest")),
    (".pytest.ini", ConfigFormat::DedicatedIni("pytest")),
    ("pyproject.toml", ConfigFormat::Pyproject),
    ("tox.ini", ConfigFormat::Ini("pytest")),
    ("setup.cfg", ConfigFormat::Ini("tool:pytest")),
];

fn ini_has_section(content: &str, section_name: &str) -> bool {
    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }
        if !trimmed.starts_with('[') {
            continue;
        }
        let mut line = trimmed;
        for comment in ['#', ';'] {
            if let Some(idx) = line.find(comment) {
                line = &line[..idx];
            }
        }
        let line = line.trim_end();
        if line.ends_with(']') && &line[1..line.len() - 1] == section_name {
            return true;
        }
    }
    false
}

fn parse_config_for_format(text: &str, format: &ConfigFormat) -> Option<PytestConfig> {
    match format {
        ConfigFormat::Pyproject => {
            let (cfg, loaded) = parse_pyproject_pytest_config_with_status(text);
            loaded.then_some(cfg)
        }
        ConfigFormat::PytestToml => Some(parse_pytest_toml_config(text)),
        ConfigFormat::CustomToml => {
            let (cfg, loaded) = parse_pyproject_pytest_config_with_status(text);
            if loaded {
                Some(cfg)
            } else {
                Some(parse_pytest_toml_config(text))
            }
        }
        ConfigFormat::DedicatedIni(section) => Some(parse_ini_pytest_config(text, section)),
        ConfigFormat::Ini(section) => {
            ini_has_section(text, section).then(|| parse_ini_pytest_config(text, section))
        }
    }
}

fn format_for_explicit_config(config_file: &str) -> Option<ConfigFormat> {
    let path = Path::new(config_file);
    let name = path.file_name()?.to_str()?;
    match name {
        "pytest.toml" | ".pytest.toml" => return Some(ConfigFormat::PytestToml),
        "pytest.ini" | ".pytest.ini" => return Some(ConfigFormat::DedicatedIni("pytest")),
        "pyproject.toml" => return Some(ConfigFormat::Pyproject),
        "tox.ini" => return Some(ConfigFormat::Ini("pytest")),
        "setup.cfg" => return Some(ConfigFormat::Ini("tool:pytest")),
        _ => {}
    }
    match path.extension().and_then(|ext| ext.to_str()) {
        Some("ini") => Some(ConfigFormat::Ini("pytest")),
        Some("cfg") => Some(ConfigFormat::Ini("tool:pytest")),
        Some("toml") => Some(ConfigFormat::CustomToml),
        _ => None,
    }
}

/// Read pytest config and apply forwarded CLI overrides (`-c`, `-o`/`--override-ini`).
pub fn load_pytest_config_with_overrides(
    root: &Path,
    cached_pyproject: Option<&str>,
    overrides: &PytestOverrides,
) -> PytestConfig {
    load_pytest_config_with_overrides_and_source(root, cached_pyproject, overrides).0
}

/// Like [`load_pytest_config_with_overrides`], also returning the selected config file.
///
/// The returned path is the explicit `-c`/`--config-file` value when given, otherwise the
/// root-level pytest config filename selected from [`CONFIG_SOURCES`], or `None` when no
/// root config file applies.
pub fn load_pytest_config_with_overrides_and_source(
    root: &Path,
    cached_pyproject: Option<&str>,
    overrides: &PytestOverrides,
) -> (PytestConfig, Option<String>) {
    let mut source = None;
    let mut cfg = if let Some(config_file) = &overrides.config_file {
        source = Some(config_file.clone());
        let path = Path::new(config_file);
        let full = if path.is_absolute() {
            path.to_path_buf()
        } else {
            root.join(path)
        };
        format_for_explicit_config(config_file)
            .and_then(|format| {
                fs::read_to_string(&full)
                    .ok()
                    .and_then(|text| parse_config_for_format(&text, &format))
            })
            .unwrap_or_default()
    } else {
        let mut selected = PytestConfig::default();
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
                _ => match fs::read_to_string(root.join(filename)) {
                    Ok(t) => {
                        owned_text = t;
                        &owned_text
                    }
                    Err(_) => continue,
                },
            };
            if let Some(cfg) = parse_config_for_format(text, format) {
                selected = cfg;
                source = Some((*filename).to_string());
                break;
            }
        }
        selected
    };
    overrides.apply(&mut cfg);
    (cfg, source)
}

/// Returns true if pytest would discover a config file (or fallback `setup.py` root) for
/// explicit target files that differs from `root`'s own config selection.
///
/// When `root` has no pytest config, bare `pytest` from `root` roots there, while passing
/// explicit files such as `tests/test_a.py` makes pytest walk up from each target and can
/// pick a nested config (e.g. `tests/pytest.ini`), an ancestor config, or an ancestor
/// `pyproject.toml`/`setup.py` fallback root.
pub fn explicit_targets_would_discover_foreign_config<'a>(
    root: &Path,
    targets: impl IntoIterator<Item = &'a str>,
) -> bool {
    if root
        .ancestors()
        .skip(1)
        .any(directory_triggers_pytest_root_discovery)
    {
        return true;
    }
    let mut checked: HashSet<PathBuf> = HashSet::new();
    for target in targets {
        let path = target.split("::").next().unwrap_or(target);
        let rel = Path::new(path);
        let rel = if rel.is_absolute() {
            match rel.strip_prefix(root) {
                Ok(p) => p,
                Err(_) => continue,
            }
        } else {
            rel
        };
        let Some(parent) = rel.parent() else {
            continue;
        };
        let mut current = root.to_path_buf();
        for component in parent.components() {
            current.push(component);
            if current == root || !checked.insert(current.clone()) {
                continue;
            }
            if directory_triggers_pytest_root_discovery(&current) {
                return true;
            }
        }
    }
    false
}

fn directory_triggers_pytest_root_discovery(dir: &Path) -> bool {
    // pytest records any `pyproject.toml` (even without a `[tool.pytest]` section) as
    // its fallback rootdir/config source, and falls back to directories containing
    // `setup.py` when no config file is found.
    if dir.join("setup.py").is_file() || dir.join("pyproject.toml").is_file() {
        return true;
    }
    CONFIG_SOURCES.iter().any(|(filename, format)| {
        fs::read_to_string(dir.join(filename))
            .ok()
            .is_some_and(|text| parse_config_for_format(&text, format).is_some())
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PyprojectSection {
    None,
    ToolPytest,
    IniOptions,
}

#[cfg(test)]
pub fn parse_pyproject_pytest_config(content: &str) -> PytestConfig {
    parse_pyproject_pytest_config_with_status(content).0
}

fn parse_pyproject_pytest_config_with_status(content: &str) -> (PytestConfig, bool) {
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
pub fn parse_pytest_toml_config(content: &str) -> PytestConfig {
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

pub fn parse_ini_pytest_config(content: &str, section_name: &str) -> PytestConfig {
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
        if !is_indented && trimmed.starts_with('[') {
            let mut header_line = trimmed;
            for comment in ['#', ';'] {
                if let Some(idx) = header_line.find(comment) {
                    header_line = &header_line[..idx];
                }
            }
            let header_line = header_line.trim_end();
            if header_line.ends_with(']') {
                flush(&mut cfg, &mut active);
                let header = header_line[1..header_line.len() - 1].trim();
                in_section = header == section_name;
                continue;
            }
        }
        if !in_section {
            continue;
        }

        if is_indented {
            match active.as_mut() {
                Some(IniActiveValue::Key(_, raw)) | Some(IniActiveValue::CacheDir(raw)) => {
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

    #[test]
    fn load_pytest_config_should_use_first_existing_config_in_pytest9_precedence() {
        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let root = tmp.path();

        // Higher-precedence pytest.ini with only unparsed keys must still win.
        fs::write(root.join("pytest.ini"), "[pytest]\naddopts = -q\n").unwrap();
        fs::write(
            root.join("pyproject.toml"),
            "[tool.pytest.ini_options]\ntestpaths = [\"tests\"]\n",
        )
        .unwrap();
        let cfg = load_pytest_config_with_overrides(root, None, &PytestOverrides::default());
        assert!(cfg.testpaths.is_empty());

        // pytest.toml outranks pytest.ini.
        fs::write(
            root.join("pytest.toml"),
            "[pytest]\ntestpaths = [\"from_toml\"]\n",
        )
        .unwrap();
        let cfg = load_pytest_config_with_overrides(root, None, &PytestOverrides::default());
        assert_eq!(cfg.testpaths, vec!["from_toml"]);

        // Forwarded -c and -o overrides apply on top of the selected file.
        let overrides = PytestOverrides::from_cli_args(&[
            "-c".to_string(),
            "pyproject.toml".to_string(),
            "-o".to_string(),
            "testpaths=cli_dir".to_string(),
        ]);
        let cfg = load_pytest_config_with_overrides(root, None, &overrides);
        assert_eq!(cfg.testpaths, vec!["cli_dir"]);
    }

    #[test]
    fn join_ini_args_should_round_trip_split_ini_args() {
        for case in [
            vec!["-q"],
            vec!["-k", "not slow", "--maxfail=1"],
            vec!["--cov-report=xml:cov.xml"],
            vec!["it's", "a \"quoted\" arg", ""],
            vec!["C:\\Program Files\\pytest.exe"],
        ] {
            let args: Vec<String> = case.iter().map(|s| (*s).to_string()).collect();
            let joined = join_ini_args(&args);
            assert_eq!(split_ini_args(&joined), args, "joined: {joined}");
        }
    }

    #[test]
    fn explicit_targets_would_discover_foreign_config_should_detect_nested_and_ancestor_roots() {
        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let root = tmp.path().join("proj");
        fs::create_dir_all(root.join("tests")).unwrap();
        let target = ["tests/test_a.py"];

        assert!(!explicit_targets_would_discover_foreign_config(
            &root, target
        ));

        fs::write(root.join("tests/pytest.ini"), "[pytest]\n").unwrap();
        assert!(explicit_targets_would_discover_foreign_config(
            &root, target
        ));
        fs::remove_file(root.join("tests/pytest.ini")).unwrap();

        // A nested pyproject.toml without pytest config still anchors rootdir.
        fs::write(
            root.join("tests/pyproject.toml"),
            "[project]\nname = \"nested\"\n",
        )
        .unwrap();
        assert!(explicit_targets_would_discover_foreign_config(
            &root, target
        ));
        fs::remove_file(root.join("tests/pyproject.toml")).unwrap();

        fs::write(root.join("tests/setup.py"), "").unwrap();
        assert!(explicit_targets_would_discover_foreign_config(
            &root, target
        ));

        let child = tmp.path().join("parent/child");
        fs::create_dir_all(child.join("tests")).unwrap();
        fs::write(tmp.path().join("parent/pytest.ini"), "[pytest]\n").unwrap();
        assert!(explicit_targets_would_discover_foreign_config(
            &child,
            ["tests/test_a.py"]
        ));
    }

    #[test]
    fn load_pytest_config_with_overrides_and_source_should_report_selected_file() {
        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let root = tmp.path();

        fs::write(root.join("pytest.ini"), "[pytest]\ntestpaths = tests\n").unwrap();
        let (cfg, source) =
            load_pytest_config_with_overrides_and_source(root, None, &PytestOverrides::default());
        assert_eq!(source.as_deref(), Some("pytest.ini"));
        assert_eq!(cfg.testpaths, vec!["tests"]);

        fs::remove_file(root.join("pytest.ini")).unwrap();
        fs::write(root.join("pyproject.toml"), "[project]\nname = \"x\"\n").unwrap();
        let (_, source) =
            load_pytest_config_with_overrides_and_source(root, None, &PytestOverrides::default());
        assert_eq!(source, None);

        fs::write(
            root.join("pyproject.toml"),
            "[tool.pytest.ini_options]\ntestpaths = [\"unit\"]\n",
        )
        .unwrap();
        let (cfg, source) =
            load_pytest_config_with_overrides_and_source(root, None, &PytestOverrides::default());
        assert_eq!(source.as_deref(), Some("pyproject.toml"));
        assert_eq!(cfg.testpaths, vec!["unit"]);

        fs::write(root.join("custom.ini"), "[pytest]\ntestpaths = custom\n").unwrap();
        let overrides =
            PytestOverrides::from_cli_args(&["-c".to_string(), "custom.ini".to_string()]);
        let (cfg, source) = load_pytest_config_with_overrides_and_source(root, None, &overrides);
        assert_eq!(source.as_deref(), Some("custom.ini"));
        assert_eq!(cfg.testpaths, vec!["custom"]);
    }

    #[test]
    fn pytest_overrides_should_parse_config_file_and_override_ini_values() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let parsed = PytestOverrides::from_cli_args(&to_vec(&[
            "--config-file",
            "custom.ini",
            "-o",
            "testpaths = \"my tests\" other",
            "--override-ini=python_files=check_*.py",
            "-o",
            "cache_dir=.cache/pytest",
        ]));
        assert_eq!(parsed.config_file.as_deref(), Some("custom.ini"));
        assert_eq!(parsed.testpaths, Some(to_vec(&["my tests", "other"])));
        assert_eq!(parsed.python_files, Some(to_vec(&["check_*.py"])));
        assert_eq!(parsed.cache_dir.as_deref(), Some(".cache/pytest"));

        let compact = PytestOverrides::from_cli_args(&to_vec(&["-ccustom.ini"]));
        assert_eq!(compact.config_file.as_deref(), Some("custom.ini"));

        let ignored_after_double_dash =
            PytestOverrides::from_cli_args(&to_vec(&["-k", "x", "--", "-c", "ignored.ini"]));
        assert_eq!(ignored_after_double_dash.config_file, None);
    }
}
