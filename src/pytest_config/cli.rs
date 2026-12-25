//! Pytest CLI option scanning, `-o`/`--override-ini` extraction, and INI `args` quoting.

use super::PytestConfig;

/// Flags found inside a single pytest short-option cluster (e.g. `-qx`, `-rx`, `-qk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShortFlagScan {
    /// Cluster contains `-x` (`--exitfirst`) as a flag (not as an option value).
    pub(crate) has_fail_fast: bool,
    /// Cluster contains `-k` or `-m` as a selection flag.
    pub(crate) has_selection: bool,
    /// Cluster contains a non-executing inspection flag (`-h`/`-V`).
    pub(crate) has_inspection: bool,
    /// The final flag in the cluster expects a value in the next CLI argument.
    pub(crate) consumes_next: bool,
}

/// Inspect a single short-option token (e.g. `-qx`, `-rx`, `-qk`) using pytest/argparse
/// rules where value-taking short options swallow the remainder of the token or next arg.
pub(crate) fn scan_pytest_short_flags(arg: &str) -> ShortFlagScan {
    let none = ShortFlagScan {
        has_fail_fast: false,
        has_selection: false,
        has_inspection: false,
        consumes_next: false,
    };
    let Some(cluster) = arg.strip_prefix('-') else {
        return none;
    };
    if cluster.is_empty() || cluster.starts_with('-') {
        return none;
    }

    let bytes = cluster.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        let is_last = idx + 1 == bytes.len();
        match b {
            b'x' => {
                return ShortFlagScan {
                    has_fail_fast: true,
                    has_selection: false,
                    has_inspection: false,
                    consumes_next: false,
                };
            }
            b'k' | b'm' => {
                return ShortFlagScan {
                    has_fail_fast: false,
                    has_selection: true,
                    has_inspection: false,
                    consumes_next: is_last,
                };
            }
            b'h' | b'V' => {
                return ShortFlagScan {
                    has_fail_fast: false,
                    has_selection: false,
                    has_inspection: true,
                    consumes_next: false,
                };
            }
            // Value-taking pytest short options swallow the rest of the token (or next arg).
            b'r' | b'o' | b'c' | b'p' | b'W' | b'n' => {
                return ShortFlagScan {
                    has_fail_fast: false,
                    has_selection: false,
                    has_inspection: false,
                    consumes_next: is_last,
                };
            }
            _ => {}
        }
    }
    none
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
fn extract_cli_norecursedirs(extra_args: &[String]) -> Option<Vec<String>> {
    extract_cli_ini_override(extra_args, "norecursedirs").map(|val| split_ini_args(&val))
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

#[cfg(test)]
mod tests {
    use super::*;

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
