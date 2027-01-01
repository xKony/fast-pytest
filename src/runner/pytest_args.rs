use std::fs;
use std::path::{Path, PathBuf};

use crate::pytest_config::{
    extract_cli_ini_override, load_pytest_config_with_overrides, scan_pytest_short_flags,
    PytestOverrides,
};

/// Returns true if user-supplied pytest arguments already configure `--junitxml`.
fn has_junitxml_arg(extra_args: &[String]) -> bool {
    extra_args.iter().any(|arg| {
        matches!(arg.as_str(), "--junitxml" | "--junit-xml")
            || arg.starts_with("--junitxml=")
            || arg.starts_with("--junit-xml=")
    })
}

/// Returns true if any of the given pytest argument sources configures `--junitxml`.
pub(super) fn has_junitxml_arg_in_sources<'a>(
    sources: impl IntoIterator<Item = &'a [String]>,
) -> bool {
    sources.into_iter().any(has_junitxml_arg)
}

/// Returns true if pytest `extra_args` request fail-fast behavior (`-x`, bundled short
/// flags such as `-qx`, `--exitfirst`, `--maxfail=1` / `--maxfail 1`, or stepwise
/// modes `--sw` / `--stepwise` / `--sw-reset` / `--stepwise-reset`).
pub fn has_fail_fast_flag(extra_args: &[String]) -> bool {
    let mut iter = extra_args.iter();
    while let Some(arg) = iter.next() {
        let s = arg.as_str();
        match s {
            "--" => break,
            "-x" | "--exitfirst" | "--maxfail=1" | "--sw" | "--stepwise" | "--sw-reset"
            | "--stepwise-reset" => return true,
            "--maxfail" => {
                if iter.next().map(String::as_str) == Some("1") {
                    return true;
                }
            }
            _ => {
                let scan = scan_pytest_short_flags(s);
                if scan.has_fail_fast {
                    return true;
                }
                if scan.consumes_next {
                    iter.next();
                }
            }
        }
    }
    false
}

/// Returns true if pytest `extra_args` pass `--continue-on-collection-errors`.
pub fn has_continue_on_collection_errors_flag(extra_args: &[String]) -> bool {
    let mut iter = extra_args.iter();
    while let Some(arg) = iter.next() {
        let s = arg.as_str();
        match s {
            "--" => break,
            "--continue-on-collection-errors" => return true,
            "--override-ini" | "--maxfail" | "--rootdir" | "--confcutdir" | "--junitxml"
            | "--junit-xml" | "--basetemp" | "--deselect" | "--ignore" | "--ignore-glob"
            | "--color" | "--tb" | "--import-mode" | "--cov" | "--cov-report" | "--cov-config"
            | "--cov-fail-under" => {
                iter.next();
            }
            _ => {
                if scan_pytest_short_flags(s).consumes_next {
                    iter.next();
                }
            }
        }
    }
    false
}

/// Supporting files written inside `.pytest_cache` matching `_pytest.cacheprovider.CACHEDIR_FILES`.
const PYTEST_CACHEDIR_FILES: &[(&str, &[u8])] = &[
    (".gitignore", b"# Created by pytest automatically.\n*\n"),
    (
        "CACHEDIR.TAG",
        b"Signature: 8a477f597d28d172789f06886806bc55\n# This file is a cache directory tag created by pytest.\n# For information about cache directory tags, see:\n#\thttps://bford.io/cachedir/spec.html\n",
    ),
    (
        "README.md",
        b"# pytest cache directory #\n\nThis directory contains data from the pytest's cache plugin,\nwhich provides the `--lf` and `--ff` options, as well as the `cache` fixture.\n\n**Do not** commit this to version control.\n\nSee [the docs](https://docs.pytest.org/en/stable/how-to/cache.html) for more information.\n",
    ),
];

/// Returns true if pytest `extra_args` disable the built-in `cacheprovider` plugin.
pub(super) fn has_cacheprovider_disabled(extra_args: &[String]) -> bool {
    let mut iter = extra_args.iter();
    while let Some(arg) = iter.next() {
        let s = arg.as_str();
        if s == "--" {
            break;
        }
        if s == "-p" {
            if iter.next().map(String::as_str) == Some("no:cacheprovider") {
                return true;
            }
            continue;
        }
        if s == "-pno:cacheprovider" {
            return true;
        }
        if scan_pytest_short_flags(s).consumes_next {
            iter.next();
        }
    }
    false
}

/// Extract the last CLI `-o cache_dir=...` / `--override-ini=cache_dir=...` override.
fn extract_cli_cache_dir(extra_args: &[String]) -> Option<String> {
    extract_cli_ini_override(extra_args, "cache_dir")
        .map(|val| val.trim().to_string())
        .filter(|val| !val.is_empty())
}

/// Remove `--cache-clear` (before `--`) so the coordinator can clear the cache once
/// before concurrent workers start.
pub(super) fn strip_cache_clear_flag(extra_args: &[String]) -> (bool, Vec<String>) {
    let mut found = false;
    let mut filtered = Vec::with_capacity(extra_args.len());
    let mut iter = extra_args.iter();
    let mut after_double_dash = false;
    while let Some(arg) = iter.next() {
        if after_double_dash {
            filtered.push(arg.clone());
            continue;
        }
        let s = arg.as_str();
        if s == "--" {
            after_double_dash = true;
            filtered.push(arg.clone());
            continue;
        }
        if s == "--cache-clear" {
            found = true;
            continue;
        }
        let consumes_next = scan_pytest_short_flags(s).consumes_next;
        filtered.push(arg.clone());
        if consumes_next {
            if let Some(val) = iter.next() {
                filtered.push(val.clone());
            }
        }
    }
    (found, filtered)
}

/// Extract the last `--rootdir <path>` / `--rootdir=<path>` override before `--`.
fn extract_pytest_rootdir(extra_args: &[String]) -> Option<String> {
    let mut result = None;
    let mut iter = extra_args.iter();
    while let Some(arg) = iter.next() {
        let s = arg.as_str();
        if s == "--" {
            break;
        }
        if s == "--rootdir" {
            if let Some(value) = iter.next() {
                if !value.trim().is_empty() {
                    result = Some(value.clone());
                }
            }
            continue;
        }
        if let Some(value) = s.strip_prefix("--rootdir=") {
            if !value.trim().is_empty() {
                result = Some(value.to_string());
            }
            continue;
        }
        if s == "-o" || s == "--override-ini" {
            iter.next();
            continue;
        }
        if scan_pytest_short_flags(s).consumes_next {
            iter.next();
        }
    }
    result
}

/// Resolve pytest's effective rootdir path from an invocation root and `--rootdir` value.
fn resolve_pytest_rootdir(root: &Path, raw_rootdir: &str) -> PathBuf {
    let path = Path::new(raw_rootdir);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        root.join(path)
    }
}

/// Resolve the effective pytest cache directory matching `_pytest.cacheprovider.Cache`.
fn resolve_pytest_cache_dir(
    root: &Path,
    extra_args: &[String],
    configured_cache_dir: Option<&str>,
    tox_env_dir: Option<&Path>,
) -> PathBuf {
    let cli_override = extract_cli_cache_dir(extra_args);
    let raw = cli_override.as_deref().or(configured_cache_dir);
    if let Some(raw_path) = raw {
        let p = Path::new(raw_path);
        return if p.is_absolute() {
            p.to_path_buf()
        } else {
            root.join(p)
        };
    }
    if let Some(tox_dir) = tox_env_dir {
        tox_dir.join(".pytest_cache")
    } else {
        root.join(".pytest_cache")
    }
}

/// Best-effort pre-creation (and optional clearing) of pytest's cache directory before
/// spawning concurrent workers. Never creates a sibling temp dir in `root`.
pub(super) fn prepare_pytest_cache_dir(root: &Path, extra_args: &[String], clear_cache: bool) {
    let configured = if extract_cli_cache_dir(extra_args).is_none() {
        let mut overrides = PytestOverrides::from_cli_args(extra_args);
        overrides.cache_dir = None;
        load_pytest_config_with_overrides(root, None, &overrides).cache_dir
    } else {
        None
    };
    let tox_env_dir = std::env::var_os("TOX_ENV_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let pytest_rootdir = extract_pytest_rootdir(extra_args)
        .map(|raw| resolve_pytest_rootdir(root, &raw))
        .unwrap_or_else(|| root.to_path_buf());
    let cache_dir = resolve_pytest_cache_dir(
        &pytest_rootdir,
        extra_args,
        configured.as_deref(),
        tox_env_dir.as_deref(),
    );

    if !cache_dir.is_dir() {
        if fs::create_dir_all(&cache_dir).is_ok() {
            for (name, content) in PYTEST_CACHEDIR_FILES {
                let file_path = cache_dir.join(name);
                if !file_path.exists() {
                    let _ = fs::write(file_path, content);
                }
            }
        }
    } else if clear_cache {
        for sub in ["d", "v"] {
            let sub_dir = cache_dir.join(sub);
            if sub_dir.is_dir() {
                let _ = fs::remove_dir_all(sub_dir);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::process::TempDir;
    use crate::runner::{
        config_has_user_junitxml, config_has_user_junitxml_with_extra, PytestCmd, RunConfig,
    };
    use crate::scheduler::SchedulerMode;

    use super::*;

    #[test]
    fn has_junitxml_arg_in_sources_should_consider_multiple_sources() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let forwarded = to_vec(&["-q"]);
        let embedded = to_vec(&["--junitxml=user.xml"]);
        assert!(has_junitxml_arg_in_sources([
            forwarded.as_slice(),
            embedded.as_slice()
        ]));
        assert!(!has_junitxml_arg_in_sources([forwarded.as_slice()]));
    }

    #[test]
    fn config_has_user_junitxml_should_consider_python_worker_extra_args() {
        let tmp = TempDir::create().expect("create test temp dir");
        let config = RunConfig {
            root: tmp.path().to_path_buf(),
            pytest_cmd: PytestCmd::new("python", vec!["-m".to_string(), "pytest".to_string()]),
            extra_args: vec![],
            record_timings: false,
            junit_output: None,
            coverage: None,
            fail_fast: false,
            continue_on_collection_errors: false,
            scheduler: SchedulerMode::Static,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
            threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
            use_pool: false,
        };
        assert!(!config_has_user_junitxml(&config));
        assert!(config_has_user_junitxml_with_extra(
            &config,
            &["--junitxml=reports/user.xml".to_string()]
        ));
    }

    #[test]
    fn config_has_user_junitxml_should_consider_embedded_pytest_cmd_args() {
        let tmp = TempDir::create().expect("create test temp dir");
        let config = RunConfig {
            root: tmp.path().to_path_buf(),
            pytest_cmd: PytestCmd::new(
                "python",
                vec![
                    "-m".to_string(),
                    "pytest".to_string(),
                    "--junitxml=reports/user.xml".to_string(),
                ],
            ),
            extra_args: vec![],
            record_timings: false,
            junit_output: None,
            coverage: None,
            fail_fast: false,
            continue_on_collection_errors: false,
            scheduler: SchedulerMode::Static,
            explicit_files: Vec::new(),
            pytest_addopts_env: None,
            threads_per_worker: crate::worker::ThreadsPerWorker::Auto,
            use_pool: false,
        };
        assert!(config_has_user_junitxml(&config));
    }

    #[test]
    fn has_junitxml_arg_should_detect_user_junit_flags() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        assert!(has_junitxml_arg(&to_vec(&["--junitxml=report.xml"])));
        assert!(has_junitxml_arg(&to_vec(&["--junitxml", "report.xml"])));
        assert!(has_junitxml_arg(&to_vec(&["--junit-xml=report.xml"])));
        assert!(!has_junitxml_arg(&to_vec(&["-q", "--tb=short"])));
    }

    #[test]
    fn has_continue_on_collection_errors_flag_should_stop_at_double_dash() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        assert!(has_continue_on_collection_errors_flag(&to_vec(&[
            "--continue-on-collection-errors"
        ])));
        assert!(has_continue_on_collection_errors_flag(&to_vec(&[
            "-q",
            "--continue-on-collection-errors"
        ])));
        assert!(!has_continue_on_collection_errors_flag(&to_vec(&[
            "--",
            "--continue-on-collection-errors"
        ])));
        assert!(!has_continue_on_collection_errors_flag(&to_vec(&[
            "-k",
            "--continue-on-collection-errors"
        ])));
        assert!(!has_continue_on_collection_errors_flag(&to_vec(&[
            "-o",
            "key=--continue-on-collection-errors"
        ])));
        assert!(!has_continue_on_collection_errors_flag(&to_vec(&[
            "--override-ini",
            "--continue-on-collection-errors"
        ])));
        assert!(!has_continue_on_collection_errors_flag(&to_vec(&["-x"])));
    }

    #[test]
    fn has_fail_fast_flag_should_detect_exitfirst_and_maxfail_one() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        assert!(has_fail_fast_flag(&to_vec(&["-x"])));
        assert!(has_fail_fast_flag(&to_vec(&["-qx"])));
        assert!(has_fail_fast_flag(&to_vec(&["-qxs"])));
        assert!(has_fail_fast_flag(&to_vec(&["-o", "addopts=-q", "-qx"])));
        assert!(has_fail_fast_flag(&to_vec(&["--exitfirst"])));
        assert!(has_fail_fast_flag(&to_vec(&["--maxfail=1"])));
        assert!(has_fail_fast_flag(&to_vec(&["--maxfail", "1"])));
        assert!(has_fail_fast_flag(&to_vec(&["--sw"])));
        assert!(has_fail_fast_flag(&to_vec(&["--stepwise"])));
        assert!(has_fail_fast_flag(&to_vec(&["--sw-reset"])));
        assert!(has_fail_fast_flag(&to_vec(&["--stepwise-reset"])));
        assert!(!has_fail_fast_flag(&to_vec(&["--sw-skip"])));
        assert!(!has_fail_fast_flag(&to_vec(&["--stepwise-skip"])));
        assert!(!has_fail_fast_flag(&to_vec(&["--maxfail=2"])));
        assert!(!has_fail_fast_flag(&to_vec(&["-q", "--tb=short"])));
        assert!(!has_fail_fast_flag(&to_vec(&["-rx"])));
        assert!(!has_fail_fast_flag(&to_vec(&["-qrx"])));
        assert!(!has_fail_fast_flag(&to_vec(&["-k", "-x"])));
        assert!(!has_fail_fast_flag(&to_vec(&["-qmx"])));
        assert!(!has_fail_fast_flag(&to_vec(&["-o", "-x"])));
        assert!(!has_fail_fast_flag(&to_vec(&["-pno:xdist"])));
        assert!(!has_fail_fast_flag(&to_vec(&["-ctox.ini"])));
        assert!(!has_fail_fast_flag(&to_vec(&["--", "-x"])));
    }

    #[test]
    fn pytest_cache_dir_helpers_should_respect_overrides_and_cache_clear() {
        let to_vec = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let tmp = TempDir::create().expect("create test temp dir");
        let root = tmp.path();

        assert!(has_cacheprovider_disabled(&to_vec(&[
            "-p",
            "no:cacheprovider"
        ])));
        assert!(has_cacheprovider_disabled(&to_vec(&["-pno:cacheprovider"])));
        assert!(!has_cacheprovider_disabled(&to_vec(&[
            "-p",
            "no:xdist",
            "--",
            "-p",
            "no:cacheprovider"
        ])));

        assert_eq!(
            resolve_pytest_cache_dir(root, &[], None, None),
            root.join(".pytest_cache")
        );
        assert_eq!(
            resolve_pytest_cache_dir(root, &[], Some(".custom_cache"), None),
            root.join(".custom_cache")
        );
        assert_eq!(
            resolve_pytest_cache_dir(
                root,
                &to_vec(&["-o", "cache_dir=.cli_a", "--override-ini=cache_dir=.cli_b"]),
                Some(".custom_cache"),
                None,
            ),
            root.join(".cli_b")
        );
        assert_eq!(
            resolve_pytest_cache_dir(root, &[], None, Some(Path::new("/tox/env"))),
            PathBuf::from("/tox/env/.pytest_cache")
        );

        let (cleared, remaining) =
            strip_cache_clear_flag(&to_vec(&["-q", "--cache-clear", "--", "--cache-clear"]));
        assert!(cleared);
        assert_eq!(remaining, to_vec(&["-q", "--", "--cache-clear"]));

        // prepare_pytest_cache_dir creates supporting files and clears d/v on clear_cache.
        prepare_pytest_cache_dir(root, &[], false);
        assert!(root.join(".pytest_cache/.gitignore").is_file());
        assert!(root.join(".pytest_cache/CACHEDIR.TAG").is_file());
        assert!(root.join(".pytest_cache/README.md").is_file());
        fs::create_dir_all(root.join(".pytest_cache/v/cache")).unwrap();
        fs::write(root.join(".pytest_cache/v/cache/lastfailed"), "{}").unwrap();
        prepare_pytest_cache_dir(root, &[], true);
        assert!(!root.join(".pytest_cache/v").exists());
        assert!(root.join(".pytest_cache/.gitignore").is_file());
    }

    #[test]
    fn prepare_pytest_cache_dir_should_honor_rootdir_override() {
        let tmp = TempDir::create().expect("create test temp dir");
        let root = tmp.path();
        fs::create_dir_all(root.join("tests")).unwrap();

        prepare_pytest_cache_dir(root, &["--rootdir".to_string(), "tests".to_string()], false);
        assert!(root.join("tests/.pytest_cache/CACHEDIR.TAG").is_file());
        assert!(
            !root.join(".pytest_cache").exists(),
            "must pre-create cache under overridden rootdir, not invocation root"
        );

        fs::create_dir_all(root.join("alt/.pytest_cache/v")).unwrap();
        prepare_pytest_cache_dir(root, &["--rootdir=alt".to_string()], true);
        assert!(!root.join("alt/.pytest_cache/v").exists());
    }

    #[test]
    fn prepare_pytest_cache_dir_should_honor_forwarded_custom_config_file() {
        let tmp = TempDir::create().expect("create test temp dir");
        let root = tmp.path();
        fs::write(
            root.join("custom.ini"),
            "[pytest]\ncache_dir = .customcache\n",
        )
        .unwrap();
        prepare_pytest_cache_dir(root, &["-c".to_string(), "custom.ini".to_string()], false);
        assert!(root.join(".customcache/CACHEDIR.TAG").is_file());
        assert!(
            !root.join(".pytest_cache").exists(),
            "must not create stray .pytest_cache"
        );
    }
}
