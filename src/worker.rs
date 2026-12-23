use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::cache::{target_file_key, CollectionSample, FlatJsonParser};
use crate::planner::WorkUnit;
use crate::process::{append_output, ManagedChild};
use crate::progress::{LiveCounts, ProgressReporter};
use crate::reports::{parse_pytest_summary_counts, TestCounts};
use crate::runner::{
    config_has_user_junitxml_with_extra, PytestCmd, RunContext, RunOutcome, ShardResult,
};
use crate::scheduler::WorkQueue;

/// Embedded Python worker loop that imports `pytest` once and executes queued test units
/// over a line-delimited control protocol on duplicated stdio descriptors.
const WORKER_SCRIPT: &str = r#"import json
import os
from pathlib import Path
import sys
import time


def _rebind_closed_log_handlers(fallback_err) -> None:
    logging_mod = sys.modules.get("logging")
    if logging_mod is None:
        return
    stream_handler_cls = getattr(logging_mod, "StreamHandler", None)
    file_handler_cls = getattr(logging_mod, "FileHandler", ())
    if stream_handler_cls is None:
        return
    loggers = [logging_mod.root]
    manager = getattr(logging_mod.Logger, "manager", None)
    if manager is not None:
        loggers.extend(
            v
            for v in manager.loggerDict.values()
            if isinstance(v, logging_mod.Logger)
        )
    for logger in loggers:
        for handler in getattr(logger, "handlers", ()):
            if isinstance(handler, stream_handler_cls) and not isinstance(
                handler, file_handler_cls
            ):
                stream = getattr(handler, "stream", None)
                if stream is not None and getattr(stream, "closed", False):
                    handler.stream = fallback_err


def _split_nodeid(nodeid):
    raw_file, sep, rest = nodeid.partition("::")
    norm_file = raw_file.replace("\\", "/")
    if norm_file.startswith("./"):
        norm_file = norm_file[2:]
    if not sep:
        return norm_file, None
    base = rest.split("[", 1)[0].strip()
    if not base:
        return norm_file, None
    return norm_file, f"{norm_file}::{base}"


def _is_subtest_report(report) -> bool:
    return type(report).__name__ in ("SubtestReport", "SubTestReport")


def _path_key(path) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def _load_explicit_targets() -> set:
    raw = os.environ.pop("FAST_PYTEST_EXPLICIT_FILES", None)
    if not raw:
        return set()
    try:
        values = json.loads(raw)
    except Exception:
        return set()
    if not isinstance(values, list):
        return set()
    return {_path_key(v) for v in values if isinstance(v, str)}


def _filter_ignored_args(session, explicit_files) -> None:
    # Fast-pytest invokes pytest with individual discovered files, which makes them
    # initial paths and bypasses pytest_ignore_collect for directory-root discovery.
    # Filter those discovered paths as pytest would, but never filter targets that the
    # user explicitly passed (#152): direct pytest runs explicit initial paths even when
    # a hook would ignore them.
    config = getattr(session, "config", None)
    if config is None:
        return
    try:
        if config.getoption("pyargs", False):
            return
    except Exception:
        pass
    args = getattr(config, "args", None)
    if not args:
        return
    rootpath = getattr(config, "rootpath", None)
    inv_params = getattr(config, "invocation_params", None)
    inv_dir = getattr(inv_params, "dir", None) if inv_params is not None else None
    if rootpath is None or inv_dir is None:
        return

    root = os.path.abspath(str(rootpath))
    base_dir = os.path.abspath(str(inv_dir))
    ignore_cache = {}
    kept = []

    for arg in args:
        raw_path = arg.split("::", 1)[0]
        cand = os.path.join(base_dir, raw_path)
        if not os.path.exists(cand):
            kept.append(arg)
            continue
        cand_key = _path_key(cand)
        if cand_key in explicit_files:
            kept.append(arg)
            continue

        try:
            rel = os.path.relpath(cand, root)
        except ValueError:
            chain = [cand]
        else:
            if rel == "." or rel.startswith("..") or os.path.isabs(rel):
                chain = [cand]
            else:
                chain = []
                cur = root
                for part in Path(rel).parts:
                    cur = os.path.join(cur, part)
                    chain.append(cur)

        ignored = False
        for p in chain:
            cached = ignore_cache.get(p)
            if cached is None:
                try:
                    ihook = session.gethookproxy(Path(p).parent)
                    cached = bool(
                        ihook.pytest_ignore_collect(
                            collection_path=Path(p), config=config
                        )
                    )
                except Exception:
                    # Let pytest's normal collection surface any conftest import error.
                    cached = False
                ignore_cache[p] = cached
            if cached:
                ignored = True
                break
        if not ignored:
            kept.append(arg)

    if len(kept) != len(args):
        config.args[:] = kept


class _TimingPlugin:
    def __init__(self, record_timings: bool, progress_out=None, explicit_files=None) -> None:
        self.entered = False
        self.record_timings = record_timings
        self._progress_out = progress_out
        self._explicit_files = explicit_files or set()
        self._last_progress_ts = 0.0
        self.counts = {
            "passed": 0,
            "failed": 0,
            "errors": 0,
            "skipped": 0,
            "xfailed": 0,
            "xpassed": 0,
            "deselected": 0,
            "rerun": 0,
            "subtests_passed": 0,
        }
        self.file_durations = {}
        self.test_durations = {}
        self._collect_start = None
        self.collection_secs = 0.0
        self._last_nodeid = None
        self._last_split = ("", None)

    def pytest_configure(self, config) -> None:
        self.entered = True

    def pytest_sessionstart(self, session) -> None:
        self.entered = True
        _filter_ignored_args(session, self._explicit_files)
        self._collect_start = time.monotonic()

    def pytest_collection_finish(self, session) -> None:
        if self._collect_start is not None:
            self.collection_secs = max(0.0, time.monotonic() - self._collect_start)
            self._collect_start = None

    def pytest_collectreport(self, report) -> None:
        if getattr(report, "failed", False):
            self.counts["errors"] += 1

    def pytest_deselected(self, items) -> None:
        self.counts["deselected"] += len(items)

    def pytest_runtest_logreport(self, report) -> None:
        when = getattr(report, "when", None)
        outcome = getattr(report, "outcome", None)
        has_xfail = hasattr(report, "wasxfail")
        is_subtest = _is_subtest_report(report)

        if self.record_timings and not is_subtest:
            raw_dur = getattr(report, "duration", 0.0)
            try:
                dur = float(raw_dur)
            except (TypeError, ValueError):
                dur = 0.0
            if dur >= 0.0 and dur == dur and dur != float("inf"):
                nodeid = getattr(report, "nodeid", "")
                if nodeid == self._last_nodeid:
                    file_key, base_node = self._last_split
                else:
                    file_key, base_node = _split_nodeid(nodeid)
                    self._last_nodeid = nodeid
                    self._last_split = (file_key, base_node)
                if file_key:
                    self.file_durations[file_key] = self.file_durations.get(file_key, 0.0) + dur
                if base_node:
                    self.test_durations[base_node] = self.test_durations.get(base_node, 0.0) + dur

        if when == "call":
            if outcome == "rerun":
                self.counts["rerun"] += 1
            elif outcome == "passed":
                if has_xfail:
                    self.counts["xpassed"] += 1
                elif is_subtest:
                    self.counts["subtests_passed"] += 1
                else:
                    self.counts["passed"] += 1
            elif outcome == "failed":
                self.counts["failed"] += 1
            elif outcome == "skipped":
                self.counts["xfailed" if has_xfail else "skipped"] += 1
        elif when == "setup":
            if outcome == "failed":
                self.counts["errors"] += 1
            elif outcome == "skipped":
                self.counts["xfailed" if has_xfail else "skipped"] += 1
        elif when == "teardown":
            if outcome == "failed":
                self.counts["errors"] += 1

        if self._progress_out is not None and not is_subtest:
            should_emit = (
                when == "call"
                or (when in ("setup", "teardown") and outcome in ("failed", "skipped"))
            )
            if should_emit:
                now = time.monotonic()
                if outcome == "failed" or (now - self._last_progress_ts) >= 0.1:
                    self._last_progress_ts = now
                    nodeid = str(getattr(report, "nodeid", "")).replace("\r", " ").replace("\n", " ")
                    c = self.counts
                    try:
                        self._progress_out.write(
                            f"PROG {c['passed']} {c['failed']} {c['errors']} {c['skipped']} {nodeid}\n"
                        )
                        self._progress_out.flush()
                    except Exception:
                        self._progress_out = None

    def pytest_sessionfinish(self, session, exitstatus) -> None:
        if self._collect_start is not None:
            self.collection_secs = max(0.0, time.monotonic() - self._collect_start)
            self._collect_start = None

    def to_payload(self) -> dict:
        return {
            "c": self.counts,
            "f": self.file_durations,
            "t": self.test_durations,
            "collect": round(self.collection_secs, 6),
        }


def _invoke_pytest(
    pytest_mod,
    args,
    record_timings: bool,
    err_stream=None,
    progress_out=None,
    explicit_files=None,
):
    plugin = _TimingPlugin(
        record_timings=record_timings,
        progress_out=progress_out,
        explicit_files=explicit_files,
    )
    plugin_used = True
    exit_code = 1
    try:
        try:
            rc = pytest_mod.main(args, plugins=[plugin])
        except TypeError as exc:
            if not plugin.entered and "plugins" in str(exc):
                plugin_used = False
                rc = pytest_mod.main(args)
            else:
                raise
        exit_code = int(rc)
    except SystemExit as exc:
        code = exc.code
        exit_code = (
            int(code)
            if isinstance(code, int)
            else (0 if code is None else 1)
        )
    except BaseException as exc:
        target_err = err_stream if err_stream is not None else sys.stderr
        target_err.write(f"fast-pytest worker exception: {exc!r}\n")
        exit_code = 1
    return exit_code, (plugin if (plugin_used and plugin.entered) else None)


def _open_or_reset_fd(path: str, cached_path, cached_fd: int):
    if cached_fd >= 0 and cached_path == path:
        os.lseek(cached_fd, 0, os.SEEK_SET)
        os.ftruncate(cached_fd, 0)
        return cached_path, cached_fd
    if cached_fd >= 0:
        os.close(cached_fd)
    flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, 0o666)
    return path, fd


def _main() -> None:
    # Duplicate stdin/stdout for the coordinator protocol before redirecting fd 0/1 so
    # test, plugin, or C-extension output can never corrupt control messages.
    proto_in_fd = os.dup(0)
    proto_out_fd = os.dup(1)
    proto_in = os.fdopen(proto_in_fd, "r", encoding="utf-8", buffering=1)
    proto_out = os.fdopen(proto_out_fd, "w", encoding="utf-8", buffering=1)

    devnull_fd = os.open(os.devnull, os.O_RDWR)
    saved_stderr_fd = os.dup(2)
    os.dup2(devnull_fd, 0)
    os.dup2(devnull_fd, 1)

    # Keep sys.stdin/stdout/stderr bound to persistent wrappers around OS fds 0/1/2
    # (closefd=False) so modules that cache stream references at import time (such as
    # logging.StreamHandler) never hold a closed file handle across work units.
    persistent_in = open(0, "r", encoding="utf-8", closefd=False)
    persistent_out = open(
        1, "w", encoding="utf-8", errors="replace", newline="\n", closefd=False
    )
    persistent_err = open(
        2, "w", encoding="utf-8", errors="replace", newline="\n", closefd=False
    )
    sys.stdin = persistent_in
    sys.__stdin__ = persistent_in
    sys.stdout = persistent_out
    sys.__stdout__ = persistent_out
    sys.stderr = persistent_err
    sys.__stderr__ = persistent_err

    initial_cwd = os.getcwd()
    if initial_cwd not in sys.path:
        sys.path.insert(0, initial_cwd)

    explicit_files = _load_explicit_targets()

    import pytest

    proto_out.write("READY\n")
    proto_out.flush()

    cached_out_path = None
    cached_out_fd = -1
    cached_err_path = None
    cached_err_fd = -1

    try:
        for raw_line in proto_in:
            line = raw_line.strip()
            if not line:
                continue
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "shutdown":
                break
            if cmd != "run":
                continue

            args = req["args"]
            out_path = req["out_path"]
            err_path = req["err_path"]
            cov_file = req.get("cov_file")
            record_timings = bool(req.get("record_timings", True))

            if cov_file is not None:
                os.environ["COVERAGE_FILE"] = cov_file
            env_overrides = req.get("env")
            if isinstance(env_overrides, dict):
                for env_key, env_val in env_overrides.items():
                    os.environ[str(env_key)] = str(env_val)

            os.chdir(initial_cwd)

            if persistent_out.closed:
                persistent_out = open(
                    1, "w", encoding="utf-8", errors="replace", newline="\n", closefd=False
                )
            if persistent_err.closed:
                persistent_err = open(
                    2, "w", encoding="utf-8", errors="replace", newline="\n", closefd=False
                )

            cached_out_path, cached_out_fd = _open_or_reset_fd(
                out_path, cached_out_path, cached_out_fd
            )
            cached_err_path, cached_err_fd = _open_or_reset_fd(
                err_path, cached_err_path, cached_err_fd
            )

            t0 = time.monotonic()
            exit_code = 1
            active_plugin = None
            try:
                os.dup2(cached_out_fd, 1)
                os.dup2(cached_err_fd, 2)
                sys.stdout = persistent_out
                sys.__stdout__ = persistent_out
                sys.stderr = persistent_err
                sys.__stderr__ = persistent_err
                exit_code, active_plugin = _invoke_pytest(
                    pytest,
                    args,
                    record_timings,
                    err_stream=persistent_err,
                    progress_out=proto_out,
                    explicit_files=explicit_files,
                )
            finally:
                for stream in (sys.stdout, sys.stderr, persistent_out, persistent_err):
                    try:
                        stream.flush()
                    except Exception:
                        pass
                os.dup2(devnull_fd, 1)
                os.dup2(saved_stderr_fd, 2)
                sys.stdout = persistent_out
                sys.__stdout__ = persistent_out
                sys.stderr = persistent_err
                sys.__stderr__ = persistent_err
                _rebind_closed_log_handlers(persistent_err)

            elapsed = time.monotonic() - t0
            try:
                out_bytes = os.lseek(cached_out_fd, 0, os.SEEK_END)
            except OSError:
                out_bytes = -1
            try:
                err_bytes = os.lseek(cached_err_fd, 0, os.SEEK_END)
            except OSError:
                err_bytes = -1
            if active_plugin is not None:
                payload = json.dumps(
                    active_plugin.to_payload(),
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
                proto_out.write(
                    f"DONE {exit_code} {elapsed:.6f} {out_bytes} {err_bytes} {payload}\n"
                )
            else:
                proto_out.write(
                    f"DONE {exit_code} {elapsed:.6f} {out_bytes} {err_bytes}\n"
                )
            proto_out.flush()
    finally:
        if cached_out_fd >= 0:
            os.close(cached_out_fd)
        if cached_err_fd >= 0:
            os.close(cached_err_fd)


def _run_oneshot(argv) -> int:
    summary_path = argv[1]
    idx = 2
    record_timings = True
    if idx < len(argv) and argv[idx] == "--no-timings":
        record_timings = False
        idx += 1
    if idx < len(argv) and argv[idx] == "--":
        idx += 1
    args = argv[idx:]

    initial_cwd = os.getcwd()
    if initial_cwd not in sys.path:
        sys.path.insert(0, initial_cwd)

    explicit_files = _load_explicit_targets()

    import pytest

    exit_code, active_plugin = _invoke_pytest(
        pytest, args, record_timings, explicit_files=explicit_files
    )
    if active_plugin is not None:
        payload = json.dumps(
            active_plugin.to_payload(),
            separators=(",", ":"),
            ensure_ascii=False,
        )
        try:
            with open(summary_path, "w", encoding="utf-8") as fh:
                fh.write(payload)
        except OSError as exc:
            sys.stderr.write(f"fast-pytest: failed writing timing summary: {exc}\n")
    return exit_code


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--oneshot":
        sys.exit(_run_oneshot(sys.argv[1:]))
    _main()
"#;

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

/// Handle to a live warm Python worker retained after parallel work drains so the serial
/// lane can run without spawning a cold Python + pytest process.
pub(crate) struct WarmWorker {
    worker_id: usize,
    child: ManagedChild,
    stdin: ChildStdin,
    line_rx: mpsc::Receiver<std::io::Result<String>>,
    stderr_handle: Option<thread::JoinHandle<Vec<u8>>>,
    out_path: PathBuf,
    err_path: PathBuf,
    extra_pytest_args: Vec<String>,
    warmed_imports: HashSet<String>,
}

impl WarmWorker {
    /// Gracefully shut down the warm worker process and clean up its scratch files.
    pub(crate) fn shutdown(mut self) {
        let _ = writeln!(self.stdin, r#"{{"cmd":"shutdown"}}"#);
        let _ = self.stdin.flush();
        drop(self.stdin);
        let _ = self.child.wait();
        if let Some(handle) = self.stderr_handle.take() {
            let _ = handle.join();
        }
        let _ = fs::remove_file(&self.out_path);
        let _ = fs::remove_file(&self.err_path);
    }

    /// Execute the serial lane on this already-warm worker process, updating shard env vars
    /// to `PYTEST_SHARD_ID=serial` / `PYTEST_SHARD_COUNT=1`, then shut the worker down.
    pub(crate) fn run_serial(
        mut self,
        files: &[String],
        serial_affinity_imports: &[String],
        junit_path: &Path,
        ctx: &RunContext<'_>,
    ) -> Result<ShardResult, String> {
        let config = ctx.config;
        let worker_label = format!("serial (warm worker-{})", self.worker_id);

        if ctx.cancel.load(Ordering::SeqCst) {
            self.kill_and_cleanup();
            return Err("interrupted by signal".to_string());
        }
        if ctx.abort.load(Ordering::SeqCst) {
            self.shutdown();
            return Ok(empty_aborted_shard_result("serial".to_string()));
        }

        let start = Instant::now();
        let cov_file = config
            .coverage
            .as_ref()
            .map(|_| ctx.temp_dir.join("coverage-serial-0"));
        let env_overrides = [("PYTEST_SHARD_ID", "serial"), ("PYTEST_SHARD_COUNT", "1")];
        let exec = match self.run_single_request(
            &worker_label,
            files,
            junit_path,
            cov_file.as_deref(),
            &env_overrides,
            ctx,
        )? {
            Some(exec) => exec,
            None => {
                self.cleanup_after_exit();
                return Ok(empty_aborted_shard_result("serial".to_string()));
            }
        };

        let mut collection_samples = Vec::new();
        if exec.outcome == RunOutcome::Passed && config.record_timings && exec.had_plugin_payload {
            let mut new_imports: Vec<String> = serial_affinity_imports
                .iter()
                .filter(|imp| !self.warmed_imports.contains(imp.as_str()))
                .cloned()
                .collect();
            new_imports.sort_unstable();
            new_imports.dedup();
            collection_samples.push(CollectionSample {
                imports: new_imports,
                secs: exec.collection_secs,
            });
        }

        let elapsed = start.elapsed();
        if let Some(p) = ctx.progress {
            p.worker_finish_task(&worker_label, 0, LiveCounts::from_test_counts(&exec.counts));
        }
        self.shutdown();

        Ok(ShardResult {
            label: "serial".to_string(),
            outcome: exec.outcome,
            elapsed,
            stdout: exec.stdout,
            stderr: exec.stderr,
            counts: exec.counts,
            aborted: false,
            file_durations: exec.file_durations,
            test_durations: exec.test_durations,
            worker_startups: Vec::new(),
            startup_overheads: Vec::new(),
            collection_samples,
            junit_xmls: exec.junit_xmls,
            coverage_files: cov_file.into_iter().collect(),
        })
    }

    fn run_single_request(
        &mut self,
        worker_label: &str,
        targets: &[String],
        junit_path: &Path,
        cov_file: Option<&Path>,
        env_overrides: &[(&str, &str)],
        ctx: &RunContext<'_>,
    ) -> Result<Option<BatchExecResult>, String> {
        let config = ctx.config;
        let inject_junit = config.junit_output.is_some()
            && !config_has_user_junitxml_with_extra(config, &self.extra_pytest_args);

        let mut pytest_args = Vec::with_capacity(
            self.extra_pytest_args.len() + config.extra_args.len() + targets.len() + 1,
        );
        pytest_args.extend(self.extra_pytest_args.iter().cloned());
        if inject_junit {
            pytest_args.push(format!("--junitxml={}", junit_path.display()));
        }
        pytest_args.extend(config.extra_args.iter().cloned());
        pytest_args.extend(targets.iter().cloned());

        if let Some(p) = ctx.progress {
            p.worker_start_task(worker_label, &format_batch_label(targets));
        }
        let req_line = encode_run_request(
            &pytest_args,
            &self.out_path,
            &self.err_path,
            cov_file,
            config.record_timings,
            env_overrides,
        );
        if let Err(e) = writeln!(self.stdin, "{req_line}").and_then(|()| self.stdin.flush()) {
            self.child.kill_and_wait();
            let err_bytes = self
                .stderr_handle
                .take()
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            let _ = fs::remove_file(&self.out_path);
            let _ = fs::remove_file(&self.err_path);
            let err_text = String::from_utf8_lossy(&err_bytes);
            return Err(format!(
                "failed sending work to {worker_label}: {e}{}",
                format_stderr_suffix(&err_text)
            ));
        }

        let done_line = match recv_done_line(
            &self.line_rx,
            &mut self.child,
            worker_label,
            ctx.cancel,
            ctx.abort,
            ctx.progress,
        ) {
            Ok(ProtocolRead::Line(line)) => line,
            Ok(ProtocolRead::Aborted) => return Ok(None),
            Ok(ProtocolRead::Eof) => {
                let _ = self.child.wait();
                let err_bytes = self
                    .stderr_handle
                    .take()
                    .and_then(|h| h.join().ok())
                    .unwrap_or_default();
                let _ = fs::remove_file(&self.out_path);
                let _ = fs::remove_file(&self.err_path);
                let err_text = String::from_utf8_lossy(&err_bytes);
                return Err(format!(
                    "{worker_label} crashed while running `{}`{}",
                    format_batch_label(targets),
                    format_stderr_suffix(&err_text)
                ));
            }
            Err(e) => {
                self.cleanup_after_exit();
                return Err(e);
            }
        };

        let Some(done) = parse_done_line(&done_line) else {
            self.kill_and_cleanup();
            return Err(format!(
                "malformed protocol response from {worker_label}: {:?}",
                done_line.trim()
            ));
        };

        let outcome = RunOutcome::from_pytest_exit(done.exit_code);
        let mut combined_stdout = String::new();
        let mut combined_stderr = String::new();
        let batch_stdout = read_worker_output(&self.out_path, done.out_bytes);
        if let Some(ref out_str) = batch_stdout {
            append_output(&mut combined_stdout, out_str);
        }
        if let Some(err_str) = read_worker_output(&self.err_path, done.err_bytes) {
            append_output(&mut combined_stderr, &err_str);
        }

        let mut total_counts = TestCounts::default();
        let had_plugin_payload = done.counts.is_some();
        if let Some(counts) = done.counts {
            total_counts.merge(&counts);
        } else if let Some(ref out_str) = batch_stdout {
            total_counts.merge(&parse_pytest_summary_counts(out_str));
        }

        let mut file_durations = BTreeMap::new();
        let mut test_durations = BTreeMap::new();
        if outcome == RunOutcome::Passed && config.record_timings {
            record_filtered_durations(
                targets,
                done.file_durations,
                done.test_durations,
                &mut file_durations,
                &mut test_durations,
            );
        }

        let mut junit_xmls = Vec::new();
        if inject_junit {
            if let Ok(xml) = fs::read_to_string(junit_path) {
                junit_xmls.push(xml);
                let _ = fs::remove_file(junit_path);
            }
        }

        Ok(Some(BatchExecResult {
            outcome,
            stdout: combined_stdout,
            stderr: combined_stderr,
            counts: total_counts,
            had_plugin_payload,
            collection_secs: done.collection_secs,
            file_durations,
            test_durations,
            junit_xmls,
        }))
    }

    fn kill_and_cleanup(&mut self) {
        self.child.kill_and_wait();
        self.cleanup_after_exit();
    }

    fn cleanup_after_exit(&mut self) {
        if let Some(handle) = self.stderr_handle.take() {
            let _ = handle.join();
        }
        let _ = fs::remove_file(&self.out_path);
        let _ = fs::remove_file(&self.err_path);
    }
}

struct BatchExecResult {
    outcome: RunOutcome,
    stdout: String,
    stderr: String,
    counts: TestCounts,
    had_plugin_payload: bool,
    collection_secs: f64,
    file_durations: BTreeMap<String, f64>,
    test_durations: BTreeMap<String, f64>,
    junit_xmls: Vec<String>,
}

fn empty_aborted_shard_result(label: String) -> ShardResult {
    ShardResult {
        label,
        outcome: RunOutcome::Passed,
        elapsed: Duration::ZERO,
        stdout: String::new(),
        stderr: String::new(),
        counts: TestCounts::default(),
        aborted: true,
        file_durations: BTreeMap::new(),
        test_durations: BTreeMap::new(),
        worker_startups: Vec::new(),
        startup_overheads: Vec::new(),
        collection_samples: Vec::new(),
        junit_xmls: Vec::new(),
        coverage_files: Vec::new(),
    }
}

fn spawn_warm_worker(
    worker_id: usize,
    worker_count: usize,
    worker_label: &str,
    file_prefix: &str,
    python_cmd: &PythonWorkerCmd,
    script_path: &Path,
    ctx: &RunContext<'_>,
) -> Result<Option<(Box<WarmWorker>, f64)>, String> {
    let config = ctx.config;
    let cancel = ctx.cancel;
    let abort = ctx.abort;
    let out_path = ctx.temp_dir.join(format!("out-{file_prefix}.txt"));
    let err_path = ctx.temp_dir.join(format!("err-{file_prefix}.txt"));

    let spawn_start = Instant::now();
    let mut cmd = Command::new(&python_cmd.program);
    cmd.args(&python_cmd.prefix_args);
    cmd.arg(script_path);
    cmd.current_dir(&config.root);
    cmd.env("PYTEST_SHARD_ID", worker_id.to_string());
    cmd.env("PYTEST_SHARD_COUNT", worker_count.to_string());
    cmd.env("PYTHONUTF8", "1");
    if let Some(addopts) = &config.pytest_addopts_env {
        cmd.env("PYTEST_ADDOPTS", addopts);
    }
    apply_explicit_files_env(&mut cmd, &config.explicit_files);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = ManagedChild::spawn(&mut cmd, worker_label, &python_cmd.program)?;

    let stdin = child
        .take_stdin()
        .ok_or_else(|| format!("failed to open stdin pipe for {worker_label}"))?;
    let stdout = child
        .take_stdout()
        .ok_or_else(|| format!("failed to open stdout pipe for {worker_label}"))?;
    let mut stderr = child.take_stderr();

    let (line_tx, line_rx) = mpsc::channel::<std::io::Result<String>>();
    let _stdout_reader = thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    if line_tx.send(Ok(line)).is_err() {
                        break;
                    }
                }
                Err(e) => {
                    let _ = line_tx.send(Err(e));
                    break;
                }
            }
        }
    });

    let mut stderr_handle = Some(thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut pipe) = stderr {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    }));

    // Wait for READY signal from the warm worker.
    match recv_protocol_line(&line_rx, &mut child, worker_label, cancel, abort)? {
        ProtocolRead::Line(line) if line.trim() == "READY" => {}
        ProtocolRead::Aborted => {
            if let Some(handle) = stderr_handle.take() {
                let _ = handle.join();
            }
            return Ok(None);
        }
        ProtocolRead::Line(other) => {
            child.kill_and_wait();
            let err_bytes = stderr_handle
                .take()
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            let err_text = String::from_utf8_lossy(&err_bytes);
            return Err(format!(
                "unexpected handshake from {worker_label}: {:?}{}",
                other.trim(),
                format_stderr_suffix(&err_text)
            ));
        }
        ProtocolRead::Eof => {
            let _ = child.wait();
            let err_bytes = stderr_handle
                .take()
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            let err_text = String::from_utf8_lossy(&err_bytes);
            return Err(format!(
                "{worker_label} exited before becoming ready{}",
                format_stderr_suffix(&err_text)
            ));
        }
    }

    let startup_secs = spawn_start.elapsed().as_secs_f64();
    if let Some(p) = ctx.progress {
        p.worker_ready();
    }
    Ok(Some((
        Box::new(WarmWorker {
            worker_id,
            child,
            stdin,
            line_rx,
            stderr_handle,
            out_path,
            err_path,
            extra_pytest_args: python_cmd.extra_pytest_args.clone(),
            warmed_imports: HashSet::new(),
        }),
        startup_secs,
    )))
}

fn collect_batch_affinity_imports(
    targets: &[String],
    affinity_by_file: Option<&HashMap<&str, &[String]>>,
) -> (Vec<String>, bool) {
    let Some(affinity_map) = affinity_by_file else {
        return (Vec::new(), false);
    };
    let mut imports = Vec::new();
    let mut all_known = !targets.is_empty();
    for target in targets {
        if let Some(&imps) = affinity_map.get(target_file_key(target)) {
            imports.extend(imps.iter().cloned());
        } else {
            all_known = false;
        }
    }
    imports.sort_unstable();
    imports.dedup();
    (imports, all_known)
}

/// Run a single static shard inside a persistent warm Python worker process so the
/// process can be retained and reused for the serial lane after sibling shards finish.
pub(crate) fn run_static_bucket_warm(
    bucket_id: usize,
    total_shards: usize,
    files: &[String],
    junit_path: &Path,
    python_cmd: &PythonWorkerCmd,
    script_path: &Path,
    ctx: &RunContext<'_>,
) -> Result<(ShardResult, Option<WarmWorker>), String> {
    let label = format!("shard-{bucket_id}");
    if ctx.cancel.load(Ordering::SeqCst) {
        return Err("interrupted by signal".to_string());
    }
    if ctx.abort.load(Ordering::SeqCst) {
        return Ok((empty_aborted_shard_result(label), None));
    }

    let spawn_start = Instant::now();
    let Some((mut worker, startup_secs)) = spawn_warm_worker(
        bucket_id,
        total_shards,
        &label,
        &format!("static-{bucket_id}"),
        python_cmd,
        script_path,
        ctx,
    )?
    else {
        return Ok((empty_aborted_shard_result(label), None));
    };

    if ctx.cancel.load(Ordering::SeqCst) {
        worker.kill_and_cleanup();
        return Err("interrupted by signal".to_string());
    }
    if ctx.abort.load(Ordering::SeqCst) {
        worker.shutdown();
        return Ok((empty_aborted_shard_result(label), None));
    }

    let cov_file = ctx
        .config
        .coverage
        .as_ref()
        .map(|_| ctx.temp_dir.join(format!("coverage-{bucket_id}-0")));
    let exec = match worker.run_single_request(
        &label,
        files,
        junit_path,
        cov_file.as_deref(),
        &[],
        ctx,
    )? {
        Some(exec) => exec,
        None => {
            worker.cleanup_after_exit();
            return Ok((empty_aborted_shard_result(label), None));
        }
    };

    let (bucket_imports, all_known) = collect_batch_affinity_imports(files, ctx.affinity_by_file);
    let mut collection_samples = Vec::new();
    if exec.outcome == RunOutcome::Passed
        && ctx.config.record_timings
        && exec.had_plugin_payload
        && all_known
    {
        collection_samples.push(CollectionSample {
            imports: bucket_imports.clone(),
            secs: exec.collection_secs,
        });
    }
    // Keep sys.modules warmth across the subsequent serial run even if a test failed.
    for imp in bucket_imports {
        worker.warmed_imports.insert(imp);
    }

    let worker_startups = if exec.outcome == RunOutcome::Passed {
        vec![startup_secs]
    } else {
        Vec::new()
    };
    if let Some(p) = ctx.progress {
        p.worker_finish_task(&label, 1, LiveCounts::from_test_counts(&exec.counts));
    }

    let retain_worker = if ctx.config.fail_fast && exec.outcome == RunOutcome::Failed {
        ctx.abort.store(true, Ordering::SeqCst);
        false
    } else {
        !ctx.abort.load(Ordering::SeqCst)
    };
    let retained = if retain_worker {
        Some(*worker)
    } else {
        worker.shutdown();
        None
    };

    Ok((
        ShardResult {
            label,
            outcome: exec.outcome,
            elapsed: spawn_start.elapsed(),
            stdout: exec.stdout,
            stderr: exec.stderr,
            counts: exec.counts,
            aborted: false,
            file_durations: exec.file_durations,
            test_durations: exec.test_durations,
            worker_startups,
            startup_overheads: Vec::new(),
            collection_samples,
            junit_xmls: exec.junit_xmls,
            coverage_files: cov_file.into_iter().collect(),
        },
        retained,
    ))
}

/// Result returned by a single persistent worker thread upon completion.
pub struct WorkerRunOutcome {
    pub shard: Option<ShardResult>,
    pub failed_files: HashSet<String>,
    pub(crate) serial_worker: Option<WarmWorker>,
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

/// Write the embedded Python worker/timing-plugin script into `temp_dir` and return its path.
pub(crate) fn write_worker_script(temp_dir: &Path) -> Result<PathBuf, String> {
    let script_path = temp_dir.join("fast_pytest_worker.py");
    fs::write(&script_path, WORKER_SCRIPT).map_err(|e| {
        format!(
            "failed to write persistent worker script {}: {e}",
            script_path.display()
        )
    })?;
    Ok(script_path)
}

/// Accumulate plugin-reported file and test durations restricted to files in `targets`.
pub(crate) fn record_filtered_durations(
    targets: &[String],
    raw_file_durations: BTreeMap<String, f64>,
    raw_test_durations: BTreeMap<String, f64>,
    file_durations: &mut BTreeMap<String, f64>,
    test_durations: &mut BTreeMap<String, f64>,
) {
    let target_file_keys: HashSet<&str> = targets.iter().map(|t| target_file_key(t)).collect();
    for (k, v) in raw_file_durations {
        if target_file_keys.contains(k.as_str()) {
            *file_durations.entry(k).or_insert(0.0) += v;
        }
    }
    for (k, v) in raw_test_durations {
        if target_file_keys.contains(target_file_key(&k)) {
            *test_durations.entry(k).or_insert(0.0) += v;
        }
    }
}

fn sum_matching_file_durations(
    targets: &[String],
    raw_file_durations: &BTreeMap<String, f64>,
) -> (f64, bool) {
    let target_file_keys: HashSet<&str> = targets.iter().map(|t| target_file_key(t)).collect();
    let mut sum = 0.0_f64;
    let mut matched = false;
    for (k, &v) in raw_file_durations {
        if target_file_keys.contains(k.as_str()) {
            sum += v;
            matched = true;
        }
    }
    (sum, matched)
}

/// Outcome returned by [`run_dynamic_pool`] after all parallel worker processes exit.
pub(crate) struct DynamicPoolOutcome {
    pub failed_files: HashSet<String>,
    pub serial_worker: Option<WarmWorker>,
}

/// Configuration options for [`run_dynamic_pool`].
pub(crate) struct DynamicPoolOptions<'a> {
    pub(crate) serial_imports: Option<&'a HashSet<&'a str>>,
    pub(crate) enable_cold_calibration: bool,
}

/// Run `work_units` across up to `worker_count` persistent Python worker processes pulling
/// affinity-matched batches from a shared LPT + import-affinity work-stealing queue.
///
/// When `options.serial_imports` is `Some`, one started worker whose warmed imports best
/// overlap the serial lane is kept alive and returned after all sibling workers have exited.
pub(crate) fn run_dynamic_pool<F>(
    work_units: &[WorkUnit],
    worker_count: usize,
    python_cmd: &PythonWorkerCmd,
    script_path: &Path,
    options: DynamicPoolOptions<'_>,
    ctx: &RunContext<'_>,
    mut on_worker_finish: F,
) -> Result<DynamicPoolOutcome, String>
where
    F: FnMut(ShardResult),
{
    let enable_cold_calibration = options.enable_cold_calibration;
    let mut work_queue = WorkQueue::new_with_serial_imports(
        work_units.to_vec(),
        worker_count,
        options.serial_imports,
    );
    if enable_cold_calibration {
        work_queue.enable_cold_calibration();
    }
    let queue = Mutex::new(work_queue);
    let mut failed_files = HashSet::new();
    let mut serial_worker: Option<WarmWorker> = None;
    let mut first_err: Option<String> = None;

    thread::scope(|s| {
        let (tx, rx) = mpsc::channel::<Result<WorkerRunOutcome, String>>();
        let queue_ref = &queue;

        for worker_id in 0..worker_count {
            let tx_clone = tx.clone();
            s.spawn(move || {
                let res = run_persistent_worker(
                    worker_id,
                    worker_count,
                    queue_ref,
                    enable_cold_calibration,
                    python_cmd,
                    script_path,
                    ctx,
                );
                let _ = tx_clone.send(res);
            });
        }
        drop(tx);

        for res in rx {
            match res {
                Ok(outcome) => {
                    failed_files.extend(outcome.failed_files);
                    if let Some(worker) = outcome.serial_worker {
                        if let Some(prev) = serial_worker.replace(worker) {
                            prev.shutdown();
                        }
                    }
                    if let Some(sr) = outcome.shard {
                        if ctx.config.fail_fast && sr.outcome == RunOutcome::Failed {
                            ctx.abort.store(true, Ordering::SeqCst);
                        }
                        // Stream the result to the accumulator immediately instead of retaining
                        // every worker's captured stdout/stderr until the pool finishes (#163).
                        on_worker_finish(sr);
                    }
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                        ctx.abort.store(true, Ordering::SeqCst);
                    }
                }
            }
        }
    });

    if let Some(err) = first_err {
        if let Some(worker) = serial_worker {
            worker.shutdown();
        }
        return Err(err);
    }

    if ctx.cancel.load(Ordering::SeqCst) || ctx.abort.load(Ordering::SeqCst) {
        if let Some(worker) = serial_worker.take() {
            worker.shutdown();
        }
    }

    Ok(DynamicPoolOutcome {
        failed_files,
        serial_worker,
    })
}

enum ProtocolRead {
    Line(String),
    Aborted,
    Eof,
}

fn run_persistent_worker(
    worker_id: usize,
    worker_count: usize,
    queue: &Mutex<WorkQueue>,
    enable_cold_calibration: bool,
    python_cmd: &PythonWorkerCmd,
    script_path: &Path,
    ctx: &RunContext<'_>,
) -> Result<WorkerRunOutcome, String> {
    let config = ctx.config;
    let temp_dir = ctx.temp_dir;
    let cancel = ctx.cancel;
    let abort = ctx.abort;
    let worker_label = format!("worker-{worker_id}");
    let inject_junit = config.junit_output.is_some()
        && !config_has_user_junitxml_with_extra(config, &python_cmd.extra_pytest_args);

    let spawn_start = Instant::now();
    let Some((worker, startup_secs)) = spawn_warm_worker(
        worker_id,
        worker_count,
        &worker_label,
        &format!("w{worker_id}"),
        python_cmd,
        script_path,
        ctx,
    )?
    else {
        return Ok(WorkerRunOutcome {
            shard: None,
            failed_files: HashSet::new(),
            serial_worker: None,
        });
    };
    let WarmWorker {
        worker_id,
        mut child,
        mut stdin,
        line_rx,
        mut stderr_handle,
        out_path,
        err_path,
        extra_pytest_args: _,
        mut warmed_imports,
    } = *worker;

    let mut unit_outcomes = Vec::new();
    let mut combined_stdout = String::new();
    let mut combined_stderr = String::new();
    let mut total_counts = TestCounts::default();
    let mut file_durations = BTreeMap::new();
    let mut test_durations = BTreeMap::new();
    let mut collection_samples = Vec::new();
    let mut junit_xmls = Vec::new();
    let worker_cov_file = config
        .coverage
        .as_ref()
        .map(|_| temp_dir.join(format!("coverage-w{worker_id}")));
    let mut failed_files = HashSet::new();
    let mut completed_units = 0usize;
    let mut batch_seq = 0usize;
    let mut aborted = false;
    let mut serial_worker: Option<WarmWorker> = None;

    loop {
        if cancel.load(Ordering::SeqCst) {
            child.kill_and_wait();
            return Err("interrupted by signal".to_string());
        }
        if abort.load(Ordering::SeqCst) {
            child.kill_and_wait();
            aborted = true;
            break;
        }

        let (dispatched, keep_for_serial) = {
            let mut guard = queue
                .lock()
                .map_err(|_| format!("{worker_label}: work queue lock poisoned"))?;
            let dispatched = guard.pop_batch(worker_id);
            let keep_for_serial =
                dispatched.is_none() && completed_units > 0 && guard.claim_serial_role(worker_id);
            (dispatched, keep_for_serial)
        };
        let Some(dispatched) = dispatched else {
            if keep_for_serial {
                serial_worker = Some(WarmWorker {
                    worker_id,
                    child,
                    stdin,
                    line_rx,
                    stderr_handle,
                    out_path: out_path.clone(),
                    err_path: err_path.clone(),
                    extra_pytest_args: python_cmd.extra_pytest_args.clone(),
                    warmed_imports,
                });
            } else {
                let _ = writeln!(stdin, r#"{{"cmd":"shutdown"}}"#);
                let _ = stdin.flush();
                drop(stdin);
                let _ = child.wait();
                if let Some(handle) = stderr_handle.take() {
                    let _ = handle.join();
                }
            }
            break;
        };
        let batch_is_pure = dispatched.is_pure;
        let batch = dispatched.units;

        let mut batch_new_imports: Vec<String> = Vec::new();
        for unit in &batch {
            for imp in &*unit.affinity_imports {
                if !warmed_imports.contains(imp.as_str()) {
                    batch_new_imports.push(imp.clone());
                }
            }
        }
        batch_new_imports.sort_unstable();
        batch_new_imports.dedup();
        let batch_estimated_sum: f64 = batch.iter().map(|u| u.estimated_secs).sum();
        let batch_targets: Vec<String> = batch.into_iter().map(|u| u.target).collect();
        let current_seq = batch_seq;
        batch_seq += 1;
        let unit_junit_path =
            inject_junit.then(|| temp_dir.join(format!("junit-w{worker_id}-u{current_seq}.xml")));

        let mut pytest_args = Vec::with_capacity(
            python_cmd.extra_pytest_args.len() + config.extra_args.len() + batch_targets.len() + 2,
        );
        pytest_args.extend(python_cmd.extra_pytest_args.iter().cloned());
        if let Some(ref junit_path) = unit_junit_path {
            pytest_args.push(format!("--junitxml={}", junit_path.display()));
        }
        if current_seq > 0 && worker_cov_file.is_some() {
            pytest_args.push("--cov-append".to_string());
        }
        pytest_args.extend(config.extra_args.iter().cloned());
        pytest_args.extend(batch_targets.iter().cloned());

        if let Some(p) = ctx.progress {
            p.worker_start_task(&worker_label, &format_batch_label(&batch_targets));
        }
        let req_line = encode_run_request(
            &pytest_args,
            &out_path,
            &err_path,
            worker_cov_file.as_deref(),
            config.record_timings,
            &[],
        );
        if let Err(e) = writeln!(stdin, "{req_line}").and_then(|()| stdin.flush()) {
            child.kill_and_wait();
            mark_failed_batch(&mut failed_files, &batch_targets);
            let err_bytes = stderr_handle
                .take()
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            let err_text = String::from_utf8_lossy(&err_bytes);
            return Err(format!(
                "failed sending work to {worker_label}: {e}{}",
                format_stderr_suffix(&err_text)
            ));
        }

        let done_line = match recv_done_line(
            &line_rx,
            &mut child,
            &worker_label,
            cancel,
            abort,
            ctx.progress,
        ) {
            Ok(ProtocolRead::Line(line)) => line,
            Ok(ProtocolRead::Aborted) => {
                mark_failed_batch(&mut failed_files, &batch_targets);
                aborted = true;
                break;
            }
            Ok(ProtocolRead::Eof) => {
                let _ = child.wait();
                mark_failed_batch(&mut failed_files, &batch_targets);
                let err_bytes = stderr_handle
                    .take()
                    .and_then(|h| h.join().ok())
                    .unwrap_or_default();
                let err_text = String::from_utf8_lossy(&err_bytes);
                return Err(format!(
                    "{worker_label} crashed while running `{}`{}",
                    format_batch_label(&batch_targets),
                    format_stderr_suffix(&err_text)
                ));
            }
            Err(e) => {
                mark_failed_batch(&mut failed_files, &batch_targets);
                return Err(e);
            }
        };

        let Some(done) = parse_done_line(&done_line) else {
            child.kill_and_wait();
            mark_failed_batch(&mut failed_files, &batch_targets);
            return Err(format!(
                "malformed protocol response from {worker_label}: {:?}",
                done_line.trim()
            ));
        };

        completed_units += batch_targets.len();
        let unit_outcome = RunOutcome::from_pytest_exit(done.exit_code);
        unit_outcomes.push(unit_outcome);

        let batch_stdout = read_worker_output(&out_path, done.out_bytes);
        if let Some(ref out_str) = batch_stdout {
            append_output(&mut combined_stdout, out_str);
        }
        if let Some(err_str) = read_worker_output(&err_path, done.err_bytes) {
            append_output(&mut combined_stderr, &err_str);
        }

        let had_plugin_payload = done.counts.is_some();
        let batch_counts = if let Some(counts) = done.counts {
            counts
        } else if let Some(ref out_str) = batch_stdout {
            parse_pytest_summary_counts(out_str)
        } else {
            TestCounts::default()
        };
        total_counts.merge(&batch_counts);
        if let Some(p) = ctx.progress {
            p.worker_finish_task(
                &worker_label,
                batch_targets.len(),
                LiveCounts::from_test_counts(&batch_counts),
            );
        }

        if unit_outcome != RunOutcome::Passed {
            mark_failed_batch(&mut failed_files, &batch_targets);
        } else if config.record_timings {
            let need_overhead = current_seq > 0 && batch_new_imports.is_empty();
            if had_plugin_payload && (need_overhead || enable_cold_calibration) {
                let (testcase_sum, matched) =
                    sum_matching_file_durations(&batch_targets, &done.file_durations);
                if matched {
                    if let Ok(mut guard) = queue.lock() {
                        if need_overhead {
                            let warm_overhead = (done.elapsed_secs - testcase_sum).max(0.0);
                            guard.record_batch_overhead(warm_overhead);
                        }
                        if enable_cold_calibration {
                            guard.record_cold_duration_sample(
                                batch_is_pure,
                                batch_estimated_sum,
                                testcase_sum,
                            );
                        }
                    }
                }
            }
            record_filtered_durations(
                &batch_targets,
                done.file_durations,
                done.test_durations,
                &mut file_durations,
                &mut test_durations,
            );
            if had_plugin_payload {
                collection_samples.push(CollectionSample {
                    imports: batch_new_imports.clone(),
                    secs: done.collection_secs,
                });
            }
        }
        // Keep sys.modules warmth across batches even if a test failed after collection.
        for imp in batch_new_imports {
            warmed_imports.insert(imp);
        }

        if let Some(unit_junit_path) = unit_junit_path {
            if let Ok(xml) = fs::read_to_string(&unit_junit_path) {
                junit_xmls.push(xml);
                let _ = fs::remove_file(&unit_junit_path);
            }
        }

        if config.fail_fast && unit_outcome == RunOutcome::Failed {
            abort.store(true, Ordering::SeqCst);
            let _ = writeln!(stdin, r#"{{"cmd":"shutdown"}}"#);
            let _ = stdin.flush();
            drop(stdin);
            let _ = child.wait();
            if let Some(handle) = stderr_handle.take() {
                let _ = handle.join();
            }
            break;
        }
    }

    if serial_worker.is_none() {
        let _ = fs::remove_file(&out_path);
        let _ = fs::remove_file(&err_path);
    }

    if completed_units == 0 {
        if let Some(worker) = serial_worker {
            worker.shutdown();
        }
        return Ok(WorkerRunOutcome {
            shard: None,
            failed_files,
            serial_worker: None,
        });
    }

    let elapsed = spawn_start.elapsed();
    let outcome = RunOutcome::aggregate(&unit_outcomes);
    if aborted {
        file_durations.clear();
        test_durations.clear();
        collection_samples.clear();
    }
    let worker_startups = if outcome == RunOutcome::Passed && !aborted {
        vec![startup_secs]
    } else {
        Vec::new()
    };
    let unit_word = if completed_units == 1 {
        "unit"
    } else {
        "units"
    };
    let label = if aborted {
        format!("worker-{worker_id} ({completed_units} {unit_word}, aborted)")
    } else {
        format!("worker-{worker_id} ({completed_units} {unit_word})")
    };

    let coverage_files = worker_cov_file.into_iter().collect();

    Ok(WorkerRunOutcome {
        shard: Some(ShardResult {
            label,
            outcome,
            elapsed,
            stdout: combined_stdout,
            stderr: combined_stderr,
            counts: total_counts,
            aborted,
            file_durations,
            test_durations,
            worker_startups,
            startup_overheads: Vec::new(),
            collection_samples,
            junit_xmls,
            coverage_files,
        }),
        failed_files,
        serial_worker,
    })
}

fn recv_done_line(
    rx: &mpsc::Receiver<std::io::Result<String>>,
    child: &mut ManagedChild,
    label: &str,
    cancel: &AtomicBool,
    abort: &AtomicBool,
    progress: Option<&ProgressReporter>,
) -> Result<ProtocolRead, String> {
    loop {
        match recv_protocol_line(rx, child, label, cancel, abort)? {
            ProtocolRead::Line(line) => {
                if let Some((counts, nodeid)) = parse_prog_line(&line) {
                    if let Some(p) = progress {
                        p.worker_update_live(label, counts, nodeid);
                    }
                    continue;
                }
                return Ok(ProtocolRead::Line(line));
            }
            other => return Ok(other),
        }
    }
}

fn parse_prog_line(line: &str) -> Option<(LiveCounts, &str)> {
    let trimmed = line.trim_end_matches(['\r', '\n']);
    let rest = trimmed.strip_prefix("PROG ")?;
    let (p_tok, rest) = split_next_token(rest);
    let (f_tok, rest) = split_next_token(rest);
    let (e_tok, rest) = split_next_token(rest);
    let (s_tok, nodeid) = split_next_token(rest);
    let counts = LiveCounts {
        passed: p_tok.parse().ok()?,
        failed: f_tok.parse().ok()?,
        errors: e_tok.parse().ok()?,
        skipped: s_tok.parse().ok()?,
    };
    Some((counts, nodeid.trim()))
}

fn recv_protocol_line(
    rx: &mpsc::Receiver<std::io::Result<String>>,
    child: &mut ManagedChild,
    label: &str,
    cancel: &AtomicBool,
    abort: &AtomicBool,
) -> Result<ProtocolRead, String> {
    loop {
        if cancel.load(Ordering::SeqCst) {
            child.kill_and_wait();
            return Err("interrupted by signal".to_string());
        }
        if abort.load(Ordering::SeqCst) {
            child.kill_and_wait();
            return Ok(ProtocolRead::Aborted);
        }
        match rx.recv_timeout(Duration::from_millis(25)) {
            Ok(Ok(line)) => return Ok(ProtocolRead::Line(line)),
            Ok(Err(e)) => {
                child.kill_and_wait();
                return Err(format!("I/O error reading from {label}: {e}"));
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(ProtocolRead::Eof),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
}

fn mark_failed_batch(failed_files: &mut HashSet<String>, targets: &[String]) {
    for target in targets {
        failed_files.insert(target_file_key(target).to_string());
    }
}

fn format_batch_label(targets: &[String]) -> String {
    match targets {
        [] => String::new(),
        [only] => only.clone(),
        [first, rest @ ..] => format!("{first} (+{} more)", rest.len()),
    }
}

fn format_stderr_suffix(stderr: &str) -> String {
    let trimmed = stderr.trim();
    if trimmed.is_empty() {
        String::new()
    } else {
        format!("\n{trimmed}")
    }
}

/// Parsed JSON summary produced by `_TimingPlugin.to_payload()`.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct TimingPayload {
    pub collection_secs: f64,
    pub counts: Option<TestCounts>,
    pub file_durations: BTreeMap<String, f64>,
    pub test_durations: BTreeMap<String, f64>,
}

fn normalize_worker_newlines(content: String) -> String {
    if !content.contains("\r\n") {
        return content;
    }
    content.replace("\r\r\n", "\n").replace("\r\n", "\n")
}

fn read_worker_output(path: &Path, known_bytes: Option<u64>) -> Option<String> {
    if known_bytes == Some(0) {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    let decoded = match String::from_utf8(bytes) {
        Ok(s) => s,
        Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
    };
    Some(normalize_worker_newlines(decoded))
}

/// Parsed response from a persistent worker's `DONE` protocol line.
#[derive(Debug, Clone, PartialEq)]
struct DonePayload {
    exit_code: i32,
    elapsed_secs: f64,
    out_bytes: Option<u64>,
    err_bytes: Option<u64>,
    collection_secs: f64,
    counts: Option<TestCounts>,
    file_durations: BTreeMap<String, f64>,
    test_durations: BTreeMap<String, f64>,
}

fn split_next_token(s: &str) -> (&str, &str) {
    match s.find(char::is_whitespace) {
        Some(idx) => (&s[..idx], s[idx..].trim_start()),
        None => (s, ""),
    }
}

fn parse_done_line(line: &str) -> Option<DonePayload> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("DONE ")?.trim_start();
    let (code_str, after_code) = split_next_token(rest);
    let exit_code = code_str.parse::<i32>().ok()?;

    let (elapsed_str, after_elapsed) = split_next_token(after_code);
    let elapsed_secs = elapsed_str
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0);

    // Optional `<out_bytes> <err_bytes>` tokens precede the JSON timing payload.
    // Negative byte counts represent unknown size (fallback to reading the file).
    let (out_bytes, err_bytes, json_str) =
        if after_elapsed.is_empty() || after_elapsed.starts_with('{') {
            (None, None, after_elapsed)
        } else {
            let (out_tok, after_out) = split_next_token(after_elapsed);
            let (err_tok, after_err) = split_next_token(after_out);
            let parse_opt_size = |tok: &str| -> Option<Option<u64>> {
                let signed = tok.parse::<i64>().ok()?;
                Some((signed >= 0).then_some(signed as u64))
            };
            if let (Some(ob), Some(eb)) = (parse_opt_size(out_tok), parse_opt_size(err_tok)) {
                (ob, eb, after_err)
            } else {
                (None, None, after_elapsed)
            }
        };

    let timing = (!json_str.is_empty())
        .then(|| parse_timing_payload_json(json_str))
        .flatten()
        .unwrap_or_default();

    Some(DonePayload {
        exit_code,
        elapsed_secs,
        out_bytes,
        err_bytes,
        collection_secs: timing.collection_secs,
        counts: timing.counts,
        file_durations: timing.file_durations,
        test_durations: timing.test_durations,
    })
}

pub(crate) fn parse_timing_payload_json(json: &str) -> Option<TimingPayload> {
    let mut parser = FlatJsonParser::new(json);
    parser.skip_ws();
    if parser.bump_byte()? != b'{' {
        return None;
    }

    let mut out = TimingPayload::default();
    loop {
        parser.skip_ws();
        match parser.peek() {
            Some(b'}') => {
                parser.bump_byte();
                return Some(out);
            }
            Some(b'"') => {}
            _ => return None,
        }
        let field = parser.parse_string()?;
        parser.skip_ws();
        if parser.bump_byte()? != b':' {
            return None;
        }
        parser.skip_ws();

        match field.as_str() {
            "c" => {
                out.counts = Some(parse_counts_object(&mut parser)?);
            }
            "f" => {
                out.file_durations = parser.parse_f64_map()?;
            }
            "t" => {
                out.test_durations = parser.parse_f64_map()?;
            }
            "collect" => {
                if let Ok(secs) = parser.parse_number_token().parse::<f64>() {
                    if secs.is_finite() && secs >= 0.0 {
                        out.collection_secs = secs;
                    }
                }
            }
            _ => return None,
        }

        parser.skip_ws();
        match parser.bump_byte() {
            Some(b',') => continue,
            Some(b'}') => return Some(out),
            _ => return None,
        }
    }
}

fn parse_counts_object(parser: &mut FlatJsonParser<'_>) -> Option<TestCounts> {
    parser.skip_ws();
    if parser.bump_byte()? != b'{' {
        return None;
    }
    let mut counts = TestCounts::default();
    loop {
        parser.skip_ws();
        match parser.peek() {
            Some(b'}') => {
                parser.bump_byte();
                return Some(counts);
            }
            Some(b'"') => {}
            _ => return None,
        }
        let key = parser.parse_string()?;
        parser.skip_ws();
        if parser.bump_byte()? != b':' {
            return None;
        }
        parser.skip_ws();
        let val = parser.parse_number_token().parse::<usize>().ok()?;
        match key.as_str() {
            "passed" => counts.passed = val,
            "failed" => counts.failed = val,
            "errors" => counts.errors = val,
            "skipped" => counts.skipped = val,
            "xfailed" => counts.xfailed = val,
            "xpassed" => counts.xpassed = val,
            "deselected" => counts.deselected = val,
            "rerun" => counts.rerun = val,
            "subtests_passed" => counts.subtests_passed = val,
            _ => {}
        }
        parser.skip_ws();
        match parser.bump_byte() {
            Some(b',') => continue,
            Some(b'}') => return Some(counts),
            _ => return None,
        }
    }
}

fn encode_run_request(
    args: &[String],
    out_path: &Path,
    err_path: &Path,
    cov_file: Option<&Path>,
    record_timings: bool,
    env_overrides: &[(&str, &str)],
) -> String {
    let mut json = String::from(r#"{"cmd":"run","args":["#);
    for (i, arg) in args.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        push_json_string(&mut json, arg);
    }
    json.push_str(r#"],"out_path":"#);
    push_json_string(&mut json, &out_path.to_string_lossy());
    json.push_str(r#","err_path":"#);
    push_json_string(&mut json, &err_path.to_string_lossy());
    if let Some(cov) = cov_file {
        json.push_str(r#","cov_file":"#);
        push_json_string(&mut json, &cov.to_string_lossy());
    }
    if !record_timings {
        json.push_str(r#","record_timings":false"#);
    }
    if !env_overrides.is_empty() {
        json.push_str(r#","env":{"#);
        for (i, (k, v)) in env_overrides.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            push_json_string(&mut json, k);
            json.push(':');
            push_json_string(&mut json, v);
        }
        json.push('}');
    }
    json.push('}');
    json
}

pub(crate) fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str(r#"\""#),
            '\\' => out.push_str(r#"\\"#),
            '\n' => out.push_str(r#"\n"#),
            '\r' => out.push_str(r#"\r"#),
            '\t' => out.push_str(r#"\t"#),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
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
    fn encode_run_request_should_escape_windows_paths_and_quotes() {
        let req = encode_run_request(
            &["-k".into(), r#"foo"bar"#.into()],
            Path::new(r"C:\tmp\out.txt"),
            Path::new(r"C:\tmp\err.txt"),
            Some(Path::new(r"C:\tmp\.cov")),
            true,
            &[],
        );
        assert!(req.contains(r#""cmd":"run""#));
        assert!(req.contains(r#"foo\"bar"#));
        assert!(req.contains(r#"C:\\tmp\\out.txt"#));
        assert!(req.contains(r#""cov_file":"C:\\tmp\\.cov""#));
        assert!(!req.contains("record_timings"));
        assert!(!req.contains(r#""env":"#));

        let req_no_timings = encode_run_request(
            &[],
            Path::new("out.txt"),
            Path::new("err.txt"),
            None,
            false,
            &[("PYTEST_SHARD_ID", "serial"), ("PYTEST_SHARD_COUNT", "1")],
        );
        assert!(req_no_timings.contains(r#""record_timings":false"#));
        assert!(req_no_timings
            .contains(r#""env":{"PYTEST_SHARD_ID":"serial","PYTEST_SHARD_COUNT":"1"}"#));
    }

    #[test]
    fn parse_done_line_should_extract_exit_code_and_json_payload() {
        let plain = parse_done_line("DONE 0 0.123456\n").expect("plain DONE");
        assert_eq!(plain.exit_code, 0);
        assert!((plain.elapsed_secs - 0.123456).abs() < 1e-6);
        assert!(plain.counts.is_none());

        assert_eq!(
            parse_done_line("DONE 5 0.010000").map(|d| d.exit_code),
            Some(5)
        );
        assert_eq!(parse_done_line("DONE 1 1.5").map(|d| d.exit_code), Some(1));
        assert!(parse_done_line("READY\n").is_none());
        assert!(parse_done_line("DONE abc 0.1").is_none());

        let with_json = parse_done_line(
            r#"DONE 0 0.500000 {"c":{"passed":3,"failed":1,"errors":0,"skipped":2,"xfailed":1,"xpassed":0,"deselected":4,"rerun":1,"subtests_passed":12},"f":{"tests/a.py":0.25},"t":{"tests/a.py::test_one":0.15,"tests/a.py::test_two":0.10},"collect":0.08}"#,
        )
        .expect("DONE with json");
        assert_eq!(with_json.exit_code, 0);
        assert!((with_json.collection_secs - 0.08).abs() < 1e-6);
        assert_eq!(
            with_json.counts,
            Some(TestCounts {
                passed: 3,
                failed: 1,
                errors: 0,
                skipped: 2,
                xfailed: 1,
                xpassed: 0,
                deselected: 4,
                rerun: 1,
                subtests_passed: 12,
            })
        );
        assert_eq!(with_json.file_durations.get("tests/a.py"), Some(&0.25));
        assert_eq!(
            with_json.test_durations.get("tests/a.py::test_one"),
            Some(&0.15)
        );
    }

    #[test]
    fn parse_done_line_should_parse_optional_byte_counts_and_skip_zero_byte_reads() {
        let with_sizes = parse_done_line(r#"DONE 0 0.250000 0 128 {"collect":0.05}"#)
            .expect("DONE with byte counts and json");
        assert_eq!(with_sizes.out_bytes, Some(0));
        assert_eq!(with_sizes.err_bytes, Some(128));
        assert!((with_sizes.collection_secs - 0.05).abs() < 1e-6);

        let unknown_size = parse_done_line("DONE 0 0.100000 -1 0\n").expect("DONE with -1 size");
        assert_eq!(unknown_size.out_bytes, None);
        assert_eq!(unknown_size.err_bytes, Some(0));

        let tmp = crate::process::TempDir::create().expect("create temp dir");
        let nonempty = tmp.path().join("out.txt");
        fs::write(&nonempty, "hello").expect("write out.txt");
        assert_eq!(read_worker_output(&nonempty, Some(0)), None);
        assert_eq!(
            read_worker_output(&nonempty, Some(5)).as_deref(),
            Some("hello")
        );
        assert_eq!(
            read_worker_output(&nonempty, None).as_deref(),
            Some("hello")
        );

        let crlf_file = tmp.path().join("crlf.txt");
        fs::write(&crlf_file, "line1\r\r\nline2\r\nline3\n").expect("write crlf.txt");
        assert_eq!(
            read_worker_output(&crlf_file, None).as_deref(),
            Some("line1\nline2\nline3\n")
        );

        let non_utf8_file = tmp.path().join("non_utf8.txt");
        fs::write(&non_utf8_file, b"BEFORE\xff\xfeAFTER\r\nLINE2\n").expect("write non_utf8.txt");
        assert_eq!(
            read_worker_output(&non_utf8_file, Some(22)).as_deref(),
            Some("BEFORE\u{FFFD}\u{FFFD}AFTER\nLINE2\n")
        );
    }

    #[test]
    fn parse_prog_line_should_extract_live_counts_and_nodeid() {
        let (counts, nodeid) =
            parse_prog_line("PROG 12 1 0 2 tests/test_meta.py::TestMeta::test_fit\n")
                .expect("valid PROG line");
        assert_eq!(
            counts,
            LiveCounts {
                passed: 12,
                failed: 1,
                errors: 0,
                skipped: 2,
            }
        );
        assert_eq!(nodeid, "tests/test_meta.py::TestMeta::test_fit");

        let (counts_no_node, empty_node) = parse_prog_line("PROG 3 0 0 0\r\n").expect("no nodeid");
        assert_eq!(counts_no_node.passed, 3);
        assert_eq!(empty_node, "");

        assert!(parse_prog_line("DONE 0 0.5\n").is_none());
        assert!(parse_prog_line("PROG bad 0 0 0 x\n").is_none());
    }
}
