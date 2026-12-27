//! Project-level `[tool.fast-pytest]` loader and validator for `pyproject.toml`.

use std::fs;
use std::path::Path;

use super::parsers::{
    contains_unquoted_close_bracket, parse_toml_string_list, parse_toml_string_value,
    strip_toml_comment,
};
use crate::scheduler::SchedulerMode;
use crate::worker::ThreadsPerWorker;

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
    pub threads_per_worker: Option<ThreadsPerWorker>,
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
fn parse_fast_pytest_config(content: &str) -> Result<FastPytestConfig, String> {
    parse_fast_pytest_config_with_warnings(content).map(|(cfg, _)| cfg)
}

/// Parse `[tool.fast-pytest]` settings from `pyproject.toml` text and collect
/// non-fatal warnings for unrecognized keys.
fn parse_fast_pytest_config_with_warnings(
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
            "threads_per_worker" | "threads-per-worker" => {
                let raw = parse_toml_string_value(val).unwrap_or_else(|| val.to_string());
                let parsed = ThreadsPerWorker::parse(&raw).ok_or_else(|| {
                    format!(
                        "invalid [tool.fast-pytest] {key} value in pyproject.toml: {val} (expected \"auto\", \"off\", or an integer >= 1)"
                    )
                })?;
                cfg.threads_per_worker = Some(parsed);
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

#[cfg(test)]
mod tests {
    use super::*;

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

        let thr_auto =
            parse_fast_pytest_config("[tool.fast-pytest]\nthreads_per_worker = \"auto\"\n")
                .expect("parse threads_per_worker = auto");
        assert_eq!(thr_auto.threads_per_worker, Some(ThreadsPerWorker::Auto));

        let thr_num = parse_fast_pytest_config("[tool.fast-pytest]\nthreads-per-worker = 3\n")
            .expect("parse threads-per-worker = 3");
        assert_eq!(thr_num.threads_per_worker, Some(ThreadsPerWorker::Fixed(3)));

        let thr_off =
            parse_fast_pytest_config("[tool.fast-pytest]\nthreads_per_worker = \"off\"\n")
                .expect("parse threads_per_worker = off");
        assert_eq!(
            thr_off.threads_per_worker,
            Some(ThreadsPerWorker::Unbounded)
        );

        assert!(parse_fast_pytest_config("[tool.fast-pytest]\nthreads_per_worker = 0\n").is_err());
        assert!(
            parse_fast_pytest_config("[tool.fast-pytest]\nthreads_per_worker = \"maybe\"\n")
                .is_err()
        );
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
    fn parse_fast_pytest_config_should_reject_unclosed_serial_patterns_array() {
        let unclosed_array = "[tool.fast-pytest]\nserial_patterns = [\n    \"*excel*\"\n";
        let err = parse_fast_pytest_config(unclosed_array)
            .expect_err("unclosed multiline serial_patterns should error");
        assert!(err.contains("unclosed"), "unexpected error: {err}");
    }
}
