use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::json::push_json_string;
use crate::runner::PytestCmd;

/// Python interpreter command derived from a [`PytestCmd`] for launching persistent warm workers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonWorkerCmd {
    pub program: PathBuf,
    pub prefix_args: Vec<String>,
    pub extra_pytest_args: Vec<String>,
}

/// Extract the pytest arguments embedded in `pytest_cmd` (excluding interpreter and
/// launcher tokens such as `-m pytest` or `uv run pytest`) so callers can inspect
/// selection, inspection, and fail-fast flags regardless of how pytest was invoked.
pub fn pytest_cmd_extra_args(pytest_cmd: &PytestCmd) -> Vec<String> {
    if pytest_cmd.args.len() >= 2 && pytest_cmd.args[0] == "-m" && pytest_cmd.args[1] == "pytest" {
        return pytest_cmd.args[2..].to_vec();
    }

    let prog_name = pytest_cmd
        .program
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if prog_name == "uv" || prog_name == "uv.exe" {
        if let Some(pos) = pytest_cmd.args.iter().position(|a| a == "pytest") {
            return pytest_cmd.args[pos + 1..].to_vec();
        }
        return Vec::new();
    }

    // Direct pytest executables and custom wrappers receive all args as pytest arguments.
    pytest_cmd.args.clone()
}

/// Replace the pytest arguments embedded in `pytest_cmd` while preserving its launcher
/// prefix (for example `<python> -m pytest` or `uv run --no-sync pytest`).
pub fn with_pytest_cmd_extra_args(pytest_cmd: &PytestCmd, extra: Vec<String>) -> PytestCmd {
    let args = &pytest_cmd.args;
    if args.len() >= 2 && args[0] == "-m" && args[1] == "pytest" {
        let mut updated = args[..2].to_vec();
        updated.extend(extra);
        return PytestCmd::new(pytest_cmd.program.clone(), updated);
    }

    let prog_name = pytest_cmd
        .program
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if prog_name == "uv" || prog_name == "uv.exe" {
        if let Some(pos) = args.iter().position(|a| a == "pytest") {
            let mut updated = args[..=pos].to_vec();
            updated.extend(extra);
            return PytestCmd::new(pytest_cmd.program.clone(), updated);
        }
        // No `pytest` token means there are no embedded pytest args to replace.
        return pytest_cmd.clone();
    }

    // Direct pytest executables and custom wrappers receive all args as pytest arguments.
    PytestCmd::new(pytest_cmd.program.clone(), extra)
}

/// Attempt to derive a Python interpreter invocation matching `pytest_cmd`.
///
/// Returns `None` for custom non-Python wrapper scripts so the runner can gracefully
/// fall back to classic static sharding.
pub fn resolve_python_worker_cmd(pytest_cmd: &PytestCmd) -> Option<PythonWorkerCmd> {
    // 1. `<python> -m pytest [extra...]`
    if pytest_cmd.args.len() >= 2 && pytest_cmd.args[0] == "-m" && pytest_cmd.args[1] == "pytest" {
        return Some(PythonWorkerCmd {
            program: pytest_cmd.program.clone(),
            prefix_args: Vec::new(),
            extra_pytest_args: pytest_cmd.args[2..].to_vec(),
        });
    }

    let prog_name = pytest_cmd
        .program
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    // 2. `uv run [--no-sync ...] pytest [extra...]` or `uv run [--no-sync ...] <python> -m pytest [extra...]`
    if prog_name == "uv" || prog_name == "uv.exe" {
        if let Some(pos) = pytest_cmd.args.iter().position(|a| a == "pytest") {
            let prefix_args = if pos >= 1 && pytest_cmd.args[pos - 1] == "-m" {
                // Keep the existing `<python>` token without appending another `python` after `-m`.
                pytest_cmd.args[..pos - 1].to_vec()
            } else {
                let mut args = Vec::with_capacity(pos + 1);
                args.extend_from_slice(&pytest_cmd.args[..pos]);
                args.push("python".to_string());
                args
            };
            return Some(PythonWorkerCmd {
                program: pytest_cmd.program.clone(),
                prefix_args,
                extra_pytest_args: pytest_cmd.args[pos + 1..].to_vec(),
            });
        }
        return None;
    }

    // 3. Direct pytest executable (`<venv>/Scripts/pytest.exe`, `<pyroot>/Scripts/pytest.exe`, or `<venv>/bin/pytest`).
    if is_pytest_binary_name(&prog_name) {
        if let Some(dir) = pytest_cmd
            .program
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
        {
            if let Some(py) = find_python_for_pytest_dir(dir) {
                return Some(PythonWorkerCmd {
                    program: py,
                    prefix_args: Vec::new(),
                    extra_pytest_args: pytest_cmd.args.clone(),
                });
            }
        } else if let Some(py) = find_python_for_path_pytest(&prog_name) {
            return Some(PythonWorkerCmd {
                program: py,
                prefix_args: Vec::new(),
                extra_pytest_args: pytest_cmd.args.clone(),
            });
        }
    }

    None
}

fn is_pytest_binary_name(name: &str) -> bool {
    matches!(name, "pytest" | "pytest.exe" | "py.test" | "py.test.exe")
}

fn find_sibling_python(dir: &Path) -> Option<PathBuf> {
    let candidates = if cfg!(windows) {
        ["python.exe", "python"]
    } else {
        ["python", "python3"]
    };
    candidates
        .into_iter()
        .map(|name| dir.join(name))
        .find(|p| p.is_file())
}

fn find_python_for_pytest_dir(dir: &Path) -> Option<PathBuf> {
    if let Some(py) = find_sibling_python(dir) {
        return Some(py);
    }
    // Standard python.org / global Windows installs place `pytest.exe` under
    // `<pyroot>\Scripts\pytest.exe` while `python.exe` lives in `<pyroot>\python.exe`.
    if cfg!(windows)
        && dir
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("scripts"))
    {
        if let Some(parent) = dir.parent() {
            let parent_dir = if parent.as_os_str().is_empty() {
                Path::new(".")
            } else {
                parent
            };
            if !parent_dir.join("pyvenv.cfg").is_file() {
                return find_sibling_python(parent_dir);
            }
        }
    }
    None
}

fn find_python_for_path_pytest(pytest_name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(pytest_name);
        let alt_exe = if cfg!(windows) && !pytest_name.ends_with(".exe") {
            Some(dir.join(format!("{pytest_name}.exe")))
        } else {
            None
        };
        let found = candidate.is_file() || alt_exe.as_ref().is_some_and(|p| p.is_file());
        if found {
            if let Some(py) = find_python_for_pytest_dir(&dir) {
                return Some(py);
            }
        }
    }
    None
}

/// Native math, DataFrame, and ML thread-pool environment variables auto-capped when
/// spawning multiple concurrent pytest workers so libraries defaulting to all cores
/// (e.g. `n_jobs=-1`, OpenMP, OpenBLAS, MKL, NumExpr, Polars) do not oversubscribe the CPU.
pub(crate) const NATIVE_THREAD_POOL_VARS: [&str; 6] = [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "LOKY_MAX_CPU_COUNT",
];

/// Policy for capping native thread-pool environment variables on worker processes.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ThreadsPerWorker {
    /// Automatically cap unset variables to `max(1, available_cores / concurrent_workers)`
    /// when more than 1 worker runs concurrently.
    #[default]
    Auto,
    /// Cap unset variables to a fixed positive thread count.
    Fixed(usize),
    /// Leave native thread-pool environment variables untouched.
    Unbounded,
}

impl ThreadsPerWorker {
    /// Parse a CLI or config value (`"auto"`, `"off"`, or a positive integer `>= 1`).
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("auto") {
            return Some(Self::Auto);
        }
        if trimmed.eq_ignore_ascii_case("off") {
            return Some(Self::Unbounded);
        }
        let n = trimmed.parse::<usize>().ok()?;
        (n >= 1).then_some(Self::Fixed(n))
    }

    /// Resolve the concrete per-worker thread limit, or `None` if no cap should be applied.
    pub fn resolve(self, concurrent_workers: usize, available_cores: usize) -> Option<usize> {
        match self {
            Self::Auto => {
                if concurrent_workers > 1 {
                    Some((available_cores.max(1) / concurrent_workers).max(1))
                } else {
                    None
                }
            }
            Self::Fixed(n) => Some(n.max(1)),
            Self::Unbounded => None,
        }
    }

    /// Human-readable description for `--dry-run` and `--verbose`.
    pub fn describe(self, concurrent_workers: usize, available_cores: usize) -> Option<String> {
        let limit = self.resolve(concurrent_workers, available_cores)?;
        let note = match self {
            Self::Auto => {
                format!("{limit} per worker (auto: {available_cores} cores / {concurrent_workers} workers)")
            }
            Self::Fixed(_) => format!("{limit} per worker (explicit via --threads-per-worker)"),
            Self::Unbounded => return None,
        };
        Some(note)
    }
}

pub(crate) fn compute_thread_pool_env_updates(
    policy: ThreadsPerWorker,
    concurrent_workers: usize,
    available_cores: usize,
    mut is_set: impl FnMut(&str) -> bool,
) -> Vec<(&'static str, String)> {
    let Some(limit) = policy.resolve(concurrent_workers, available_cores) else {
        return Vec::new();
    };
    let val = limit.to_string();
    NATIVE_THREAD_POOL_VARS
        .into_iter()
        .filter(|var| !is_set(var))
        .map(|var| (var, val.clone()))
        .collect()
}

/// Apply native thread-pool caps to `cmd` for any variable in [`NATIVE_THREAD_POOL_VARS`]
/// that is unset or empty in the current process environment.
pub(crate) fn apply_thread_pool_caps(
    cmd: &mut Command,
    concurrent_workers: usize,
    available_cores: usize,
    policy: ThreadsPerWorker,
) {
    let updates = compute_thread_pool_env_updates(
        policy,
        concurrent_workers,
        available_cores,
        |var| matches!(env::var_os(var), Some(v) if !v.is_empty()),
    );
    for (var, val) in updates {
        cmd.env(var, val);
    }
}

/// Publish explicit CLI file targets to the worker script so it does not filter them
/// through `pytest_ignore_collect` (#152).
pub(crate) fn apply_explicit_files_env(cmd: &mut Command, explicit_files: &[String]) {
    if explicit_files.is_empty() {
        return;
    }
    let mut json = String::from("[");
    for (i, path) in explicit_files.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        push_json_string(&mut json, path);
    }
    json.push(']');
    cmd.env("FAST_PYTEST_EXPLICIT_FILES", json);
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn with_pytest_cmd_extra_args_should_replace_only_embedded_pytest_args() {
        let py = PytestCmd::new(
            "python",
            vec![
                "-m".to_string(),
                "pytest".to_string(),
                "--junitxml=user.xml".to_string(),
                "-q".to_string(),
            ],
        );
        let updated = with_pytest_cmd_extra_args(&py, vec!["-x".to_string()]);
        assert_eq!(updated.program, py.program);
        assert_eq!(
            updated.args,
            vec!["-m".to_string(), "pytest".to_string(), "-x".to_string()]
        );
        assert_eq!(pytest_cmd_extra_args(&updated), vec!["-x".to_string()]);

        let uv = PytestCmd::new(
            "uv",
            vec![
                "run".to_string(),
                "--no-sync".to_string(),
                "pytest".to_string(),
                "--junitxml=user.xml".to_string(),
            ],
        );
        let updated_uv = with_pytest_cmd_extra_args(&uv, vec![]);
        assert_eq!(
            updated_uv.args,
            vec![
                "run".to_string(),
                "--no-sync".to_string(),
                "pytest".to_string()
            ]
        );

        let wrapper = PytestCmd::new(
            "sh",
            vec!["wrap.sh".to_string(), "--junitxml=x.xml".to_string()],
        );
        let updated_wrapper = with_pytest_cmd_extra_args(&wrapper, vec!["-q".to_string()]);
        assert_eq!(updated_wrapper.args, vec!["-q".to_string()]);
    }

    #[test]
    fn resolve_python_worker_cmd_should_handle_python_module_and_uv_invocations() {
        let py_mod = PytestCmd::new(
            "/usr/bin/python3",
            vec!["-m".into(), "pytest".into(), "-q".into()],
        );
        let resolved = resolve_python_worker_cmd(&py_mod).expect("python -m pytest");
        assert_eq!(resolved.program, PathBuf::from("/usr/bin/python3"));
        assert!(resolved.prefix_args.is_empty());
        assert_eq!(resolved.extra_pytest_args, vec!["-q"]);

        let uv_cmd = PytestCmd::new(
            "uv",
            vec!["run".into(), "--no-sync".into(), "pytest".into()],
        );
        let resolved_uv = resolve_python_worker_cmd(&uv_cmd).expect("uv run pytest");
        assert_eq!(resolved_uv.program, PathBuf::from("uv"));
        assert_eq!(resolved_uv.prefix_args, vec!["run", "--no-sync", "python"]);
        assert!(resolved_uv.extra_pytest_args.is_empty());
    }

    #[test]
    fn resolve_python_worker_cmd_should_preserve_python_for_uv_run_python_module_pytest() {
        let uv_no_sync = PytestCmd::new(
            "uv",
            vec![
                "run".into(),
                "--no-sync".into(),
                "python".into(),
                "-m".into(),
                "pytest".into(),
            ],
        );
        let resolved_no_sync =
            resolve_python_worker_cmd(&uv_no_sync).expect("uv run --no-sync python -m pytest");
        assert_eq!(resolved_no_sync.program, PathBuf::from("uv"));
        assert_eq!(
            resolved_no_sync.prefix_args,
            vec!["run", "--no-sync", "python"]
        );
        assert!(resolved_no_sync.extra_pytest_args.is_empty());

        let uv_with_extra = PytestCmd::new(
            "uv",
            vec![
                "run".into(),
                "python".into(),
                "-m".into(),
                "pytest".into(),
                "-q".into(),
            ],
        );
        let resolved_with_extra =
            resolve_python_worker_cmd(&uv_with_extra).expect("uv run python -m pytest -q");
        assert_eq!(resolved_with_extra.program, PathBuf::from("uv"));
        assert_eq!(resolved_with_extra.prefix_args, vec!["run", "python"]);
        assert_eq!(resolved_with_extra.extra_pytest_args, vec!["-q"]);
    }

    #[test]
    fn resolve_python_worker_cmd_should_find_sibling_venv_python_and_reject_custom_wrappers() {
        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let bin_dir = tmp.path().join("Scripts");
        fs::create_dir_all(&bin_dir).unwrap();
        let pytest_bin = bin_dir.join(if cfg!(windows) {
            "pytest.exe"
        } else {
            "pytest"
        });
        let python_bin = bin_dir.join(if cfg!(windows) {
            "python.exe"
        } else {
            "python"
        });
        fs::write(&pytest_bin, "").unwrap();
        fs::write(&python_bin, "").unwrap();

        let venv_cmd = PytestCmd::new(&pytest_bin, Vec::new());
        let resolved = resolve_python_worker_cmd(&venv_cmd).expect("venv sibling python");
        assert_eq!(resolved.program, python_bin);

        let custom = PytestCmd::new("sh", vec!["custom-wrapper.sh".into()]);
        assert!(resolve_python_worker_cmd(&custom).is_none());
    }

    #[cfg(windows)]
    #[test]
    fn resolve_python_worker_cmd_should_find_parent_python_for_windows_scripts_dir() {
        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let scripts_dir = tmp.path().join("Scripts");
        fs::create_dir_all(&scripts_dir).unwrap();
        let pytest_bin = scripts_dir.join("pytest.exe");
        let parent_python = tmp.path().join("python.exe");
        fs::write(&pytest_bin, "").unwrap();
        fs::write(&parent_python, "").unwrap();

        let global_cmd = PytestCmd::new(&pytest_bin, vec!["-q".into()]);
        let resolved = resolve_python_worker_cmd(&global_cmd).expect("global Scripts/pytest.exe");
        assert_eq!(resolved.program, parent_python);
        assert_eq!(resolved.extra_pytest_args, vec!["-q"]);

        // A venv root (`pyvenv.cfg` present) must not fall back to a stray parent python.exe.
        fs::write(tmp.path().join("pyvenv.cfg"), "").unwrap();
        assert!(resolve_python_worker_cmd(&global_cmd).is_none());
    }

    #[test]
    fn threads_per_worker_should_parse_resolve_and_preserve_user_env_vars() {
        assert_eq!(
            ThreadsPerWorker::parse("auto"),
            Some(ThreadsPerWorker::Auto)
        );
        assert_eq!(
            ThreadsPerWorker::parse("OFF"),
            Some(ThreadsPerWorker::Unbounded)
        );
        assert_eq!(
            ThreadsPerWorker::parse("3"),
            Some(ThreadsPerWorker::Fixed(3))
        );
        assert_eq!(ThreadsPerWorker::parse("0"), None);
        assert_eq!(ThreadsPerWorker::parse("invalid"), None);

        // Auto leaves single-worker runs uncapped and divides cores across concurrent workers.
        assert_eq!(ThreadsPerWorker::Auto.resolve(1, 12), None);
        assert_eq!(ThreadsPerWorker::Auto.resolve(4, 12), Some(3));
        assert_eq!(ThreadsPerWorker::Auto.resolve(6, 12), Some(2));
        assert_eq!(ThreadsPerWorker::Auto.resolve(16, 12), Some(1));
        assert_eq!(ThreadsPerWorker::Fixed(2).resolve(1, 12), Some(2));
        assert_eq!(ThreadsPerWorker::Unbounded.resolve(8, 12), None);

        let updates = compute_thread_pool_env_updates(ThreadsPerWorker::Auto, 4, 12, |var| {
            var == "OMP_NUM_THREADS" || var == "POLARS_MAX_THREADS"
        });
        let keys: Vec<&str> = updates.iter().map(|(k, _)| *k).collect();
        assert_eq!(
            keys,
            vec![
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "LOKY_MAX_CPU_COUNT",
            ]
        );
        assert!(updates.iter().all(|(_, v)| v == "3"));
    }
}
