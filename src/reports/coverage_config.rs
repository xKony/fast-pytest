use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// Configuration extracted from `pytest-cov` arguments in `extra_args`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoverageConfig {
    pub reports: Vec<String>,
    pub fail_under: Option<String>,
    pub append: bool,
    pub rcfile: Option<String>,
    pub no_cov_on_fail: bool,
    pub precision: Option<String>,
}

/// Resolve `pytest-cov` configuration across every effective pytest argument source.
///
/// Sources are passed in pytest evaluation order (config `addopts`, `PYTEST_ADDOPTS`,
/// embedded `pytest_cmd` args, forwarded `--` args). When coverage is enabled in any
/// source (and not disabled by a later `--no-cov`), report/fail-under flags are stripped
/// from every source and the merged configuration is returned with each source sanitized.
/// When coverage is not active, sources are returned unchanged.
pub fn extract_coverage_config_sources(
    sources: &[Vec<String>],
) -> (Option<CoverageConfig>, Vec<Vec<String>>) {
    let has_cov = sources
        .iter()
        .flat_map(|s| s.iter())
        .any(|a| a == "--cov" || a.starts_with("--cov="));
    let has_no_cov = sources
        .iter()
        .flat_map(|s| s.iter())
        .any(|a| a == "--no-cov");
    if !has_cov || has_no_cov {
        return (None, sources.to_vec());
    }

    let mut reports = Vec::new();
    let mut fail_under = None;
    let mut append = false;
    let mut rcfile = None;
    let mut no_cov_on_fail = false;
    let mut precision = None;
    let mut saw_explicit_report = false;
    let mut sanitized = Vec::with_capacity(sources.len());

    for source in sources {
        let mut shard_args = Vec::with_capacity(source.len());
        let mut iter = source.iter();
        while let Some(arg) = iter.next() {
            if let Some(val) = arg.strip_prefix("--cov-report=") {
                saw_explicit_report = true;
                if !val.trim().is_empty() {
                    reports.push(val.to_string());
                }
            } else if arg == "--cov-report" {
                saw_explicit_report = true;
                if let Some(val) = iter.next() {
                    if !val.trim().is_empty() {
                        reports.push(val.clone());
                    }
                }
            } else if let Some(val) = arg.strip_prefix("--cov-fail-under=") {
                if !val.trim().is_empty() {
                    fail_under = Some(val.to_string());
                }
            } else if arg == "--cov-fail-under" {
                if let Some(val) = iter.next() {
                    if !val.trim().is_empty() {
                        fail_under = Some(val.clone());
                    }
                }
            } else if let Some(val) = arg.strip_prefix("--cov-precision=") {
                if !val.trim().is_empty() {
                    precision = Some(val.to_string());
                }
            } else if arg == "--cov-precision" {
                if let Some(val) = iter.next() {
                    if !val.trim().is_empty() {
                        precision = Some(val.clone());
                    }
                }
            } else if arg == "--cov-append" {
                append = true;
            } else if arg == "--no-cov-on-fail" {
                no_cov_on_fail = true;
            } else if let Some(val) = arg.strip_prefix("--cov-config=") {
                if !val.trim().is_empty() {
                    rcfile = Some(val.to_string());
                }
                shard_args.push(arg.clone());
            } else if arg == "--cov-config" {
                shard_args.push(arg.clone());
                if let Some(val) = iter.next() {
                    if !val.trim().is_empty() {
                        rcfile = Some(val.clone());
                    }
                    shard_args.push(val.clone());
                }
            } else {
                shard_args.push(arg.clone());
            }
        }
        sanitized.push(shard_args);
    }

    if !saw_explicit_report {
        reports.push("term".to_string());
    }

    (
        Some(CoverageConfig {
            reports,
            fail_under,
            append,
            rcfile,
            no_cov_on_fail,
            precision,
        }),
        sanitized,
    )
}

#[cfg(test)]
fn extract_coverage_config(extra_args: &[String]) -> (Option<CoverageConfig>, Vec<String>) {
    let (cfg, mut sources) = extract_coverage_config_sources(&[extra_args.to_vec()]);
    let mut shard_args = sources.pop().unwrap_or_default();
    if cfg.is_some() {
        shard_args.push("--cov-report=".to_string());
    }
    (cfg, shard_args)
}

pub(super) fn resolve_target_coverage_file(root: &Path, rcfile: Option<&str>) -> PathBuf {
    if let Ok(v) = env::var("COVERAGE_FILE") {
        if !v.trim().is_empty() {
            return PathBuf::from(v);
        }
    }
    if let Some(configured) = configured_coverage_data_file(root, rcfile) {
        return root.join(configured);
    }
    root.join(".coverage")
}

fn configured_coverage_data_file(root: &Path, rcfile: Option<&str>) -> Option<String> {
    // pytest-cov passes `.coveragerc` by default, which coverage.py treats as "search"
    // (COVERAGE_RCFILE still wins in that case).
    let explicit_rcfile = rcfile.filter(|rc| *rc != ".coveragerc");
    if let Some(rc) = explicit_rcfile {
        let path = root.join(rc);
        return if path.is_file() {
            read_coverage_data_file_from_config(&path)
        } else {
            None
        };
    }
    if let Ok(env_rc) = env::var("COVERAGE_RCFILE") {
        if !env_rc.trim().is_empty() {
            let path = root.join(env_rc.trim());
            return if path.is_file() {
                read_coverage_data_file_from_config(&path)
            } else {
                None
            };
        }
    }
    for path in coverage_rcfile_candidates(root) {
        if !path.is_file() || !config_file_is_selected(&path) {
            continue;
        }
        // coverage.py stops at the first config file selected by its search.
        return read_coverage_data_file_from_config(&path);
    }
    None
}

fn coverage_rcfile_candidates(root: &Path) -> Vec<PathBuf> {
    vec![
        root.join(".coveragerc"),
        root.join(".coveragerc.toml"),
        root.join("setup.cfg"),
        root.join("tox.ini"),
        root.join("pyproject.toml"),
    ]
}

fn config_file_is_selected(path: &Path) -> bool {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if name == ".coveragerc" || name == ".coveragerc.toml" {
        return true;
    }
    let Ok(text) = fs::read_to_string(path) else {
        return false;
    };
    if name == "pyproject.toml" {
        return text
            .lines()
            .any(|line| line.trim().starts_with("[tool.coverage."));
    }
    text.lines()
        .any(|line| line.trim().starts_with("[coverage:"))
}

fn read_coverage_data_file_from_config(path: &Path) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if name.ends_with(".toml") {
        return parse_toml_coverage_data_file(&text);
    }
    let section = if name == "setup.cfg" || name == "tox.ini" {
        "coverage:run"
    } else {
        "run"
    };
    let mut in_section = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_section = line[1..line.len() - 1].trim() == section;
            continue;
        }
        if !in_section {
            continue;
        }
        if let Some((k, v)) = line.split_once('=').or_else(|| line.split_once(':')) {
            if k.trim() == "data_file" {
                let v = v
                    .split('#')
                    .next()
                    .unwrap_or(v)
                    .trim()
                    .trim_matches(['"', '\'']);
                if !v.is_empty() {
                    return Some(v.to_string());
                }
            }
        }
    }
    None
}

fn parse_toml_coverage_data_file(text: &str) -> Option<String> {
    let mut in_section = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let header = line[1..line.len() - 1].trim();
            in_section = matches!(header, "run" | "tool.coverage.run");
            continue;
        }
        if !in_section {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            if k.trim() == "data_file" {
                let v = v.trim().trim_matches(['"', '\'']);
                if !v.is_empty() {
                    return Some(v.to_string());
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_coverage_config_should_strip_reports_and_fail_under_for_shards() {
        let args = vec![
            "--cov=mypkg".to_string(),
            "--cov-report=term-missing".to_string(),
            "--cov-report".to_string(),
            "xml:cov.xml".to_string(),
            "--cov-fail-under=80".to_string(),
            "--cov-precision=2".to_string(),
            "--cov-append".to_string(),
            "--no-cov-on-fail".to_string(),
            "--cov-config=.coveragerc".to_string(),
            "-q".to_string(),
        ];
        let (cfg, shard_args) = extract_coverage_config(&args);
        let cfg = cfg.expect("expected CoverageConfig");
        assert_eq!(cfg.reports, vec!["term-missing", "xml:cov.xml"]);
        assert_eq!(cfg.fail_under.as_deref(), Some("80"));
        assert!(cfg.append);
        assert_eq!(cfg.rcfile.as_deref(), Some(".coveragerc"));
        assert_eq!(cfg.precision.as_deref(), Some("2"));
        assert!(cfg.no_cov_on_fail);
        assert_eq!(
            shard_args,
            vec![
                "--cov=mypkg",
                "--cov-config=.coveragerc",
                "-q",
                "--cov-report="
            ]
        );
    }

    #[test]
    fn extract_coverage_config_should_keep_no_cov_on_fail_enabled_for_coverage() {
        let args = vec!["--cov=mypkg".to_string(), "--no-cov-on-fail".to_string()];
        let (cfg, shard_args) = extract_coverage_config(&args);
        let cfg = cfg.expect("coverage must remain enabled");
        assert!(cfg.no_cov_on_fail);
        assert_eq!(cfg.reports, vec!["term"]);
        assert_eq!(shard_args, vec!["--cov=mypkg", "--cov-report="]);
    }

    #[test]
    fn coverage_data_file_resolution_should_honor_config_precedence() {
        let temp_dir = crate::process::TempDir::create().expect("create temp dir");
        let root = temp_dir.path();
        assert_eq!(
            resolve_target_coverage_file(root, None),
            root.join(".coverage")
        );

        fs::write(root.join(".coveragerc"), "[run]\ndata_file = custom.cov\n")
            .expect("write .coveragerc");
        assert_eq!(
            resolve_target_coverage_file(root, None),
            root.join("custom.cov")
        );
        assert_eq!(
            resolve_target_coverage_file(root, Some(".coveragerc")),
            root.join("custom.cov")
        );

        fs::write(root.join("custom_rc"), "[run]\ndata_file = explicit.cov\n")
            .expect("write custom rcfile");
        assert_eq!(
            resolve_target_coverage_file(root, Some("custom_rc")),
            root.join("explicit.cov")
        );

        // COVERAGE_FILE env overrides config data_file.
        let prev = env::var_os("COVERAGE_FILE");
        env::set_var("COVERAGE_FILE", root.join("env.cov"));
        assert_eq!(
            resolve_target_coverage_file(root, Some("custom_rc")),
            root.join("env.cov")
        );
        match prev {
            Some(v) => env::set_var("COVERAGE_FILE", v),
            None => env::remove_var("COVERAGE_FILE"),
        }

        // pyproject.toml fallback when .coveragerc is absent.
        fs::remove_file(root.join(".coveragerc")).expect("remove .coveragerc");
        fs::write(
            root.join("pyproject.toml"),
            "[tool.pytest.ini_options]\ntestpaths = [\"tests\"]\n",
        )
        .expect("write unrelated pyproject");
        assert_eq!(
            resolve_target_coverage_file(root, None),
            root.join(".coverage")
        );
        fs::write(
            root.join("pyproject.toml"),
            "[tool.coverage.run]\ndata_file = \"py.cov\"\n",
        )
        .expect("write coverage pyproject");
        assert_eq!(
            resolve_target_coverage_file(root, None),
            root.join("py.cov")
        );
    }

    #[test]
    fn extract_coverage_config_sources_should_merge_and_sanitize_all_sources() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let sources = vec![
            to_vec(&["--cov=pkg", "--cov-report=xml:cov.xml", "-q"]),
            to_vec(&["--cov-report=term-missing"]),
            to_vec(&["--cov-fail-under=90", "-n", "auto"]),
            to_vec(&["--cov-append"]),
        ];
        let (cfg, sanitized) = extract_coverage_config_sources(&sources);
        let cfg = cfg.expect("coverage config");
        assert_eq!(cfg.reports, vec!["xml:cov.xml", "term-missing"]);
        assert_eq!(cfg.fail_under.as_deref(), Some("90"));
        assert!(cfg.append);
        assert_eq!(
            sanitized,
            vec![
                to_vec(&["--cov=pkg", "-q"]),
                to_vec(&[]),
                to_vec(&["-n", "auto"]),
                to_vec(&[])
            ]
        );
    }

    #[test]
    fn extract_coverage_config_sources_should_disable_when_no_cov_present() {
        let sources = vec![
            vec![
                "--cov=pkg".to_string(),
                "--cov-report=xml:cov.xml".to_string(),
            ],
            vec!["--no-cov".to_string()],
        ];
        let (cfg, sanitized) = extract_coverage_config_sources(&sources);
        assert!(cfg.is_none());
        assert_eq!(sanitized, sources);
    }

    #[test]
    fn extract_coverage_config_should_return_none_when_no_cov_or_disabled() {
        let (cfg1, rest1) = extract_coverage_config(&["-q".to_string()]);
        assert!(cfg1.is_none());
        assert_eq!(rest1, vec!["-q"]);

        let args2 = vec!["--cov=mypkg".to_string(), "--no-cov".to_string()];
        let (cfg2, rest2) = extract_coverage_config(&args2);
        assert!(cfg2.is_none());
        assert_eq!(rest2, args2);
    }
}
