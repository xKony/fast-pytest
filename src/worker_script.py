import json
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
        self._invocation_dir = os.getcwd()
        self._rootdir = None
        self._file_key_cache = {}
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
        self._mod_collect_t0 = {}
        self._mod_first_item_ts = {}
        self._mod_item_gen_secs = {}
        self._mod_item_counts = {}
        self._total_import_secs = 0.0
        self._total_item_gen_secs = 0.0
        self._last_mod_collect_end = None
        self._last_nodeid = None
        self._last_split = ("", None)

    def pytest_configure(self, config) -> None:
        self.entered = True
        inv_params = getattr(config, "invocation_params", None)
        inv_dir = getattr(inv_params, "dir", None) if inv_params is not None else None
        if inv_dir:
            self._invocation_dir = os.path.abspath(str(inv_dir))
        rootpath = getattr(config, "rootpath", None)
        if rootpath is not None:
            self._rootdir = os.path.abspath(str(rootpath))

    def _normalize_file_key(self, raw_file: str) -> str:
        cached = self._file_key_cache.get(raw_file)
        if cached is not None:
            return cached
        norm = raw_file.replace("\\", "/")
        if norm.startswith("./"):
            norm = norm[2:]
        # pytest nodeids are relative to the session rootdir (which can be a
        # subdirectory such as `tests/`); fast-pytest cache keys are relative
        # to the invocation directory. When both match, skip the per-file stat.
        if not os.path.isabs(raw_file) and (
            self._rootdir == self._invocation_dir
            or os.path.exists(os.path.join(self._invocation_dir, raw_file))
        ):
            self._file_key_cache[raw_file] = norm
            return norm
        if os.path.isabs(raw_file):
            resolved = raw_file
        else:
            resolved = os.path.join(self._rootdir or self._invocation_dir, raw_file)
        try:
            rel = os.path.relpath(resolved, self._invocation_dir).replace("\\", "/")
        except ValueError:
            rel = None
        if rel and rel != "." and rel != ".." and not rel.startswith("../"):
            self._file_key_cache[raw_file] = rel
            return rel
        self._file_key_cache[raw_file] = norm
        return norm

    def _split_report_nodeid(self, nodeid: str):
        raw_file, sep, rest = nodeid.partition("::")
        norm_file = self._normalize_file_key(raw_file)
        if not sep:
            return norm_file, None
        base = rest.split("[", 1)[0].strip()
        if not base:
            return norm_file, None
        return norm_file, f"{norm_file}::{base}"

    def pytest_sessionstart(self, session) -> None:
        self.entered = True
        _filter_ignored_args(session, self._explicit_files)
        self._collect_start = time.monotonic()

    def pytest_make_collect_report(self, collector):
        is_mod = type(collector).__name__ == "Module"
        if is_mod:
            self._mod_collect_t0[collector.nodeid] = time.monotonic()
        yield
        if is_mod:
            t1 = time.monotonic()
            nid = collector.nodeid
            t0 = self._mod_collect_t0.pop(nid, t1)
            fi = self._mod_first_item_ts.pop(nid, None)
            if fi is None:
                self._total_import_secs += max(0.0, t1 - t0)
            else:
                self._total_import_secs += max(0.0, fi - t0)
                item_gen = max(0.0, t1 - fi)
                self._total_item_gen_secs += item_gen
                if self.record_timings and item_gen > 0.0:
                    file_key = self._normalize_file_key(nid)
                    self._mod_item_gen_secs[file_key] = (
                        self._mod_item_gen_secs.get(file_key, 0.0) + item_gen
                    )
            self._last_mod_collect_end = t1

    def pytest_pycollect_makeitem(self, collector, name, obj) -> None:
        if type(collector).__name__ == "Module":
            nid = collector.nodeid
            if nid not in self._mod_first_item_ts:
                self._mod_first_item_ts[nid] = time.monotonic()

    def pytest_collection_modifyitems(self, session, config, items) -> None:
        if self.record_timings and len(items) > 200:
            counts = self._mod_item_counts
            for item in items:
                raw_file = item.nodeid.partition("::")[0]
                file_key = self._normalize_file_key(raw_file)
                counts[file_key] = counts.get(file_key, 0) + 1

    def pytest_collection_finish(self, session) -> None:
        if self._collect_start is not None:
            now = time.monotonic()
            total_collect = max(0.0, now - self._collect_start)
            modify_overhead = (
                max(0.0, now - self._last_mod_collect_end)
                if self._last_mod_collect_end is not None
                else 0.0
            )
            # Attribute per-file parametrization/item-generation time (and any large
            # modifyitems/deselection pass) to file durations rather than shared import
            # costs so files like parametrized 30k-item modules don't poison import_cost/*.
            if self.record_timings:
                for file_key, secs in self._mod_item_gen_secs.items():
                    self.file_durations[file_key] = (
                        self.file_durations.get(file_key, 0.0) + secs
                    )
                if modify_overhead >= 0.05 and self._mod_item_counts:
                    total_items = sum(self._mod_item_counts.values())
                    if total_items > 0:
                        for file_key, cnt in self._mod_item_counts.items():
                            share = modify_overhead * (cnt / total_items)
                            self.file_durations[file_key] = (
                                self.file_durations.get(file_key, 0.0) + share
                            )
            non_import = self._total_item_gen_secs + (
                modify_overhead if modify_overhead >= 0.05 and self._mod_item_counts else 0.0
            )
            self.collection_secs = max(0.0, total_collect - non_import)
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
                    file_key, base_node = self._split_report_nodeid(nodeid)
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


_HOOKS_DECORATED = False


def _ensure_plugin_hooks(pytest_mod) -> None:
    global _HOOKS_DECORATED
    if _HOOKS_DECORATED:
        return
    hookimpl = getattr(pytest_mod, "hookimpl", None)
    if hookimpl is not None:
        _TimingPlugin.pytest_make_collect_report = hookimpl(hookwrapper=True)(
            _TimingPlugin.pytest_make_collect_report
        )
        _TimingPlugin.pytest_pycollect_makeitem = hookimpl(tryfirst=True)(
            _TimingPlugin.pytest_pycollect_makeitem
        )
        _TimingPlugin.pytest_collection_modifyitems = hookimpl(tryfirst=True)(
            _TimingPlugin.pytest_collection_modifyitems
        )
    _HOOKS_DECORATED = True


def _invoke_pytest(
    pytest_mod,
    args,
    record_timings: bool,
    err_stream=None,
    progress_out=None,
    explicit_files=None,
):
    _ensure_plugin_hooks(pytest_mod)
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
