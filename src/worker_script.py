import json
import os
import sys
import time


_VALUE_FLAGS = frozenset({
    "-k",
    "-m",
    "-o",
    "-c",
    "-p",
    "-W",
    "--rootdir",
    "--confcutdir",
    "--junitxml",
    "--override-ini",
    "--color",
    "--tb",
    "--maxfail",
    "--basetemp",
    "--cov",
    "--cov-report",
    "--cov-config",
    "--cov-fail-under",
    "--ignore",
    "--ignore-glob",
    "--deselect",
    "--import-mode",
    "--asyncio-mode",
    "--log-level",
    "--log-format",
    "--log-date-format",
    "--log-cli-level",
})


def _norm_target_key(target: str) -> str:
    norm = target.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _is_worth_caching_params(total_dur: float, instances: dict) -> bool:
    """Return True when an unsplit parametrized base node is slow and heavy enough
    to justify persisting individual `__param__/` durations (#195)."""
    count = len(instances)
    if count < 2 or total_dur < 0.50:
        return False
    max_dur = 0.0
    slow_count = 0
    for d in instances.values():
        if d > max_dur:
            max_dur = d
        if d >= 0.05:
            slow_count += 1
    # Require meaningful single-instance duration and parallelizable headroom outside
    # the slowest instance (splitting cannot finish faster than max_dur).
    if max_dur < 0.05 or (total_dur - max_dur) < 0.20:
        return False
    # For high-cardinality functions (>32 params), require at least two genuinely slow
    # instances so a single transient spike on a 1ms param does not persist hundreds of keys.
    if count > 32 and slow_count < 2:
        return False
    return True


def _param_base_of(nkey: str):
    sep_idx = nkey.find("::")
    if sep_idx < 0:
        return None
    bracket_idx = nkey.find("[", sep_idx + 2)
    if bracket_idx < 0:
        return None
    base = nkey[:bracket_idx]
    return base if base[sep_idx + 2 :].strip() else None


def _has_explicit_nodeid_args(args) -> bool:
    skip_next = False
    after_double_dash = False
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if not after_double_dash and arg == "--":
            after_double_dash = True
            continue
        if not after_double_dash and arg.startswith("-"):
            if "=" not in arg and arg in _VALUE_FLAGS:
                skip_next = True
            continue
        if "::" in arg:
            return True
    return False


def _collect_explicit_param_bases(args) -> set:
    bases = set()
    skip_next = False
    after_double_dash = False
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if not after_double_dash and arg == "--":
            after_double_dash = True
            continue
        if not after_double_dash and arg.startswith("-"):
            if "=" not in arg and arg in _VALUE_FLAGS:
                skip_next = True
            continue
        if "::" in arg and "[" in arg:
            base = _param_base_of(_norm_target_key(arg))
            if base is not None:
                bases.add(base)
    return bases


def _collapse_nodeid_args(args, param_guard_bases=None):
    """Collapse 2+ explicit `file.py::...` nodeids from the same file (or any single
    param-split nodeid guarded for drift detection) into one file arg plus an O(1)
    collection filter so pytest collects and imports each file once."""
    if not args:
        return args, None
    guard_bases = param_guard_bases or ()
    whole_files = set()
    nodeid_groups = {}
    target_indices = []
    skip_next = False
    after_double_dash = False
    for idx, arg in enumerate(args):
        if skip_next:
            skip_next = False
            continue
        if not after_double_dash and arg == "--":
            after_double_dash = True
            continue
        if not after_double_dash and arg.startswith("-"):
            if "=" not in arg and arg in _VALUE_FLAGS:
                skip_next = True
            continue
        if "::" in arg:
            file_part = arg.split("::", 1)[0]
            if file_part.endswith(".py"):
                fkey = _norm_target_key(file_part)
                nodeid_groups.setdefault(fkey, []).append((idx, arg, _norm_target_key(arg)))
                target_indices.append((idx, fkey))
        elif arg.endswith(".py"):
            whole_files.add(_norm_target_key(arg))

    collapsible = {
        fkey
        for fkey, entries in nodeid_groups.items()
        if fkey not in whole_files
        and (
            len(entries) >= 2
            or (
                guard_bases
                and any(_param_base_of(nkey) in guard_bases for _, _, nkey in entries)
            )
        )
    }
    if not collapsible:
        return args, None

    exact_nodeids = set()
    base_nodeids = set()
    for fkey in collapsible:
        for _, _, nkey in nodeid_groups[fkey]:
            exact_nodeids.add(nkey)
            if "[" not in nkey:
                base_nodeids.add(nkey)

    emitted_files = set()
    new_args = []
    idx_to_fkey = dict(target_indices)
    for idx, arg in enumerate(args):
        fkey = idx_to_fkey.get(idx)
        if fkey in collapsible:
            if fkey not in emitted_files:
                emitted_files.add(fkey)
                new_args.append(arg.split("::", 1)[0])
        else:
            new_args.append(arg)

    # Files NOT collapsed (either whole_files or single explicit nodeid args) pass through.
    passthrough_files = set(whole_files)
    passthrough_exact = set()
    passthrough_base = set()
    for fkey, entries in nodeid_groups.items():
        if fkey not in collapsible:
            for _, _, nkey in entries:
                passthrough_exact.add(nkey)
                if "[" not in nkey:
                    passthrough_base.add(nkey)

    exact_nodeids |= passthrough_exact
    base_nodeids |= passthrough_base
    return new_args, (passthrough_files, exact_nodeids, base_nodeids)


def _item_matches_nodeid_filter(nodeid: str, nodeid_filter, normalize_file=None) -> bool:
    whole_files, exact_nodeids, base_nodeids = nodeid_filter
    if normalize_file is not None:
        raw_file, sep, rest = nodeid.partition("::")
        file_key = _norm_target_key(normalize_file(raw_file))
        nkey = _norm_target_key(f"{file_key}::{rest}") if sep else file_key
    else:
        nkey = _norm_target_key(nodeid)
        file_key, sep, _ = nkey.partition("::")
    if nkey in exact_nodeids:
        return True
    if file_key in whole_files:
        return True
    if not sep:
        return False
    base = nkey.split("[", 1)[0]
    if base in base_nodeids:
        return True
    # Match class/nested-class targets like `file.py::TestCls`.
    prefix = base
    while "::" in prefix:
        prefix = prefix.rsplit("::", 1)[0]
        if prefix == file_key:
            break
        if prefix in base_nodeids:
            return True
    return False


_NEGATED_MARK_RE = None


def _parse_negated_markexpr(expr: str) -> frozenset:
    """Parse `-m` expressions that are strictly conjunctions of `not <ident>` clauses."""
    if not expr or not expr.strip():
        return frozenset()
    import re

    global _NEGATED_MARK_RE
    if _NEGATED_MARK_RE is None:
        _NEGATED_MARK_RE = re.compile(r"^\s*not\s+([A-Za-z_][A-Za-z0-9_]*)\s*$")
    text = expr.strip()
    while text.startswith("(") and text.endswith(")"):
        inner = text[1:-1].strip()
        depth = 0
        balanced = True
        for ch in inner:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    balanced = False
                    break
        if not balanced or depth != 0:
            break
        text = inner
    parts = re.split(r"\band\b", text)
    negated = set()
    for part in parts:
        p = part.strip()
        if p.startswith("(") and p.endswith(")"):
            p = p[1:-1].strip()
        m = _NEGATED_MARK_RE.match(p)
        if m is None:
            return frozenset()
        negated.add(m.group(1))
    return frozenset(negated)


def _iter_marks(obj):
    marks = getattr(obj, "pytestmark", ())
    if not marks:
        return ()
    if isinstance(marks, (list, tuple)):
        return marks
    return (marks,)


def _has_custom_collection_hooks(collector, timing_plugin) -> bool:
    """Return True when any non-built-in plugin or conftest implements hooks that can
    dynamically generate tests or alter markers/deselection."""
    config = getattr(collector, "config", None)
    pm = getattr(config, "pluginmanager", None) if config is not None else None
    hook = getattr(pm, "hook", None) if pm is not None else None
    if hook is None:
        return True
    for hname in ("pytest_generate_tests", "pytest_collection_modifyitems"):
        h = getattr(hook, hname, None)
        if h is None:
            continue
        for impl in h.get_hookimpls():
            plugin = impl.plugin
            if plugin is timing_plugin:
                continue
            mod = getattr(plugin, "__module__", None) or getattr(plugin, "__name__", "")
            if not str(mod).startswith("_pytest."):
                return True
    return False


def _static_parametrize_deselect_count(collector, obj, negated_marks: frozenset) -> int:
    """Return the exact item count (>= 16) when `obj` is guaranteed deselected by `-m`
    and uses only plain sized `parametrize` containers, or 0 to fall back to pytest."""
    if not negated_marks or isinstance(obj, type) or not callable(obj):
        return 0
    mod = getattr(collector, "module", None)
    cls_obj = getattr(collector, "obj", None) if type(collector).__name__ == "Class" else None
    if hasattr(mod, "pytest_generate_tests") or (
        cls_obj is not None and hasattr(cls_obj, "pytest_generate_tests")
    ):
        return 0
    # Class/module-level parametrize needs normal pytest collection.
    for owner in (mod, cls_obj):
        if owner is None:
            continue
        for mk in _iter_marks(owner):
            if getattr(mk, "name", None) == "parametrize":
                return 0
    fn_marks = _iter_marks(obj)
    if not fn_marks:
        return 0
    matched = False
    param_count = 1
    for owner in (mod, cls_obj, obj):
        if owner is None:
            continue
        for mk in _iter_marks(owner):
            mname = getattr(mk, "name", None)
            if mname in negated_marks:
                matched = True
            elif owner is obj and mname == "parametrize":
                args = getattr(mk, "args", ())
                kwargs = getattr(mk, "kwargs", {})
                if len(args) >= 2:
                    argvalues = args[1]
                elif "argvalues" in kwargs:
                    argvalues = kwargs["argvalues"]
                else:
                    return 0
                if not isinstance(argvalues, (list, tuple, range, set, frozenset, dict)):
                    return 0
                n = len(argvalues)
                if n == 0:
                    return 0
                param_count *= n
    if not matched or param_count < 16:
        return 0
    return param_count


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


_PARAM_GUARDS_CACHE = (None, {})


def _load_param_guards() -> dict:
    global _PARAM_GUARDS_CACHE
    path = os.environ.get("FAST_PYTEST_PARAM_GUARDS") or None
    if path == _PARAM_GUARDS_CACHE[0]:
        return _PARAM_GUARDS_CACHE[1]
    if not path:
        _PARAM_GUARDS_CACHE = (None, {})
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except Exception:
        _PARAM_GUARDS_CACHE = (path, {})
        return {}
    if not isinstance(raw, dict):
        _PARAM_GUARDS_CACHE = (path, {})
        return {}
    guards = {}
    for base, ids in raw.items():
        if isinstance(base, str) and isinstance(ids, list) and len(ids) >= 2:
            norm_ids = [_norm_target_key(i) for i in ids if isinstance(i, str)]
            if len(norm_ids) >= 2:
                guards[_norm_target_key(base)] = (norm_ids[0], frozenset(norm_ids))
    _PARAM_GUARDS_CACHE = (path, guards)
    return guards


_CONFTEST_IGNORE_SCAN_CACHE = {}


def _conftest_may_ignore(directory: str) -> bool:
    cached = _CONFTEST_IGNORE_SCAN_CACHE.get(directory)
    if cached is not None:
        return cached
    conftest = os.path.join(directory, "conftest.py")
    if not os.path.isfile(conftest):
        _CONFTEST_IGNORE_SCAN_CACHE[directory] = False
        return False
    try:
        with open(conftest, "r", encoding="utf-8", errors="ignore") as fh:
            src = fh.read()
    except OSError:
        _CONFTEST_IGNORE_SCAN_CACHE[directory] = True
        return True
    may_ignore = (
        "pytest_ignore_collect" in src
        or "collect_ignore" in src
        or " import *" in src
    )
    _CONFTEST_IGNORE_SCAN_CACHE[directory] = may_ignore
    return may_ignore


def _needs_ignore_filtering(session, config, raw_args, base_dir: str, root: str) -> bool:
    try:
        if config.getoption("ignore", None) or config.getoption("ignore_glob", None):
            return True
    except Exception:
        return True
    pm = getattr(config, "pluginmanager", None)
    hook = getattr(pm, "hook", None) if pm is not None else None
    ig_hook = getattr(hook, "pytest_ignore_collect", None) if hook is not None else None
    if ig_hook is None:
        return True
    for impl in ig_hook.get_hookimpls():
        mod = getattr(impl.plugin, "__module__", None) or getattr(impl.plugin, "__name__", "")
        if not str(mod).startswith("_pytest."):
            return True
    # Check unique ancestor directories (from target dir up to root) for any conftest.py
    # that defines pytest_ignore_collect, collect_ignore(_glob), or star-imports (#236).
    checked_dirs = set()
    root_norm = os.path.normcase(os.path.normpath(root))
    for arg in raw_args:
        raw_path = arg.split("::", 1)[0]
        cand = os.path.abspath(os.path.join(base_dir, raw_path))
        cur = os.path.dirname(cand)
        while cur:
            key = os.path.normcase(cur)
            if key in checked_dirs:
                break
            checked_dirs.add(key)
            if _conftest_may_ignore(cur):
                return True
            if key == root_norm:
                break
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    return False


def _filter_ignored_args_list(session, raw_args, explicit_files) -> list:
    # Fast-pytest invokes pytest with individual discovered files, which makes them
    # initial paths and bypasses pytest_ignore_collect for directory-root discovery.
    # Filter those discovered paths as pytest would, but never filter targets that the
    # user explicitly passed (#152): direct pytest runs explicit initial paths even when
    # a hook would ignore them.
    config = getattr(session, "config", None)
    if config is None:
        return list(raw_args)
    try:
        if config.getoption("pyargs", False):
            return list(raw_args)
    except Exception:
        pass
    if not raw_args:
        return []
    rootpath = getattr(config, "rootpath", None)
    inv_params = getattr(config, "invocation_params", None)
    inv_dir = getattr(inv_params, "dir", None) if inv_params is not None else None
    if rootpath is None or inv_dir is None:
        return list(raw_args)

    root = os.path.abspath(str(rootpath))
    base_dir = os.path.abspath(str(inv_dir))
    if not _needs_ignore_filtering(session, config, raw_args, base_dir, root):
        return list(raw_args)
    from pathlib import Path

    ignore_cache = {}
    kept = []

    for arg in raw_args:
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

    return kept


def _filter_ignored_args(session, explicit_files) -> None:
    config = getattr(session, "config", None)
    if config is None:
        return
    args = getattr(config, "args", None)
    if not args:
        return
    kept = _filter_ignored_args_list(session, args, explicit_files)
    if len(kept) != len(args):
        config.args[:] = kept


def _rebind_dir_fixtures(collector, seen_dirs: dict) -> None:
    # pytest 9 keys FixtureManager maps by Directory object identity rather than nodeid.
    # When perform_collect() runs again in a streaming session it creates fresh Directory
    # nodes while conftest modules stay cached in pluginmanager, so transfer registered
    # fixture definitions and autouse lists from the previous Directory instance.
    session = getattr(collector, "session", None)
    fm = getattr(session, "_fixturemanager", None) if session is not None else None
    if fm is None:
        return
    n2f = getattr(fm, "_arg2node2fixturedefs", None)
    autouse = getattr(fm, "_node_autousenames", None)
    if n2f is None and autouse is None:
        return
    path = getattr(collector, "path", None)
    if path is None:
        return
    prev = seen_dirs.get(path)
    if prev is None:
        seen_dirs[path] = collector
        return
    if prev is collector:
        return
    if n2f is not None:
        for dmap in n2f.values():
            if prev in dmap:
                old_defs = dmap.pop(prev)
                if collector in dmap:
                    existing = dmap[collector]
                    for fdef in old_defs:
                        if fdef not in existing:
                            existing.append(fdef)
                else:
                    dmap[collector] = old_defs
    if autouse is not None and prev in autouse:
        old_auto = autouse.pop(prev)
        if collector in autouse:
            existing_auto = autouse[collector]
            for name in old_auto:
                if name not in existing_auto:
                    existing_auto.append(name)
        else:
            autouse[collector] = old_auto
    seen_dirs[path] = collector


def _flush_streams(persistent_out, persistent_err) -> None:
    for stream in (sys.stdout, sys.stderr, persistent_out, persistent_err):
        try:
            stream.flush()
        except Exception:
            pass


_WIN32_STD_HANDLES = {0: 0xFFFFFFF6, 1: 0xFFFFFFF5, 2: 0xFFFFFFF4}


def _sync_win32_std_handles_after_dup2() -> None:
    """Keep Win32's PEB standard handles in sync with CRT fds 0/1/2 on Windows.

    Under PEP 773 Python Install Manager (`pymanager`) launchers on Windows, UCRT's
    `_dup2` closes the previous OS handle for fd 0/1/2 without calling `SetStdHandle`,
    leaving `GetStdHandle(STD_OUTPUT_HANDLE)` pointing at a closed handle and causing
    Win32 API callers (such as `colorama` during pytest startup or tests running under
    `FDCapture`) to raise `OSError(22, 'Windows Error 0xc0000008')`
    (`STATUS_INVALID_HANDLE`).
    """
    if os.name != "nt":
        return
    try:
        import ctypes
        import msvcrt

        kernel32 = ctypes.WinDLL("kernel32")
        get_std_handle = kernel32.GetStdHandle
        get_std_handle.argtypes = [ctypes.c_uint32]
        get_std_handle.restype = ctypes.c_void_p
        set_std_handle = kernel32.SetStdHandle
        set_std_handle.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        set_std_handle.restype = ctypes.c_int
        get_osfhandle = msvcrt.get_osfhandle

        if get_std_handle(0xFFFFFFF5) == get_osfhandle(1):
            return

        for fd, std_id in _WIN32_STD_HANDLES.items():
            try:
                set_std_handle(std_id, get_osfhandle(fd))
            except OSError:
                pass

        orig_dup2 = os.dup2

        def _synced_dup2(fd, fd2, inheritable=True):
            ret = orig_dup2(fd, fd2, inheritable)
            std_id = _WIN32_STD_HANDLES.get(fd2)
            if std_id is not None:
                try:
                    set_std_handle(std_id, get_osfhandle(fd2))
                except OSError:
                    pass
            return ret

        os.dup2 = _synced_dup2
    except Exception:
        pass


def _stat_fd_size(fd: int) -> int:
    try:
        return os.lseek(fd, 0, os.SEEK_END)
    except OSError:
        return -1


class _StreamController:
    def __init__(
        self,
        pytest_mod,
        proto_in,
        proto_out,
        initial_cwd: str,
        devnull_fd: int,
        saved_stderr_fd: int,
        persistent_out,
        persistent_err,
        out_path: str,
        err_path: str,
        cached_out_path,
        cached_out_fd: int,
        cached_err_path,
        cached_err_fd: int,
        batch_t0: float,
    ) -> None:
        self.pytest_mod = pytest_mod
        self.proto_in = proto_in
        self.proto_out = proto_out
        self.initial_cwd = initial_cwd
        self.devnull_fd = devnull_fd
        self.saved_stderr_fd = saved_stderr_fd
        self.persistent_out = persistent_out
        self.persistent_err = persistent_err
        self.out_path = out_path
        self.err_path = err_path
        self.cached_out_path = cached_out_path
        self.cached_out_fd = cached_out_fd
        self.cached_err_path = cached_err_path
        self.cached_err_fd = cached_err_fd
        self.batch_t0 = batch_t0
        self.seen_dirs = {}
        self.pending_batch = True
        self.skip_initial_collect = False
        self.end_cmd = ""
        self.total_collected = 0
        self.should_exit_loop = False

    def activate_outputs(self, out_path: str, err_path: str) -> None:
        self.out_path = out_path
        self.err_path = err_path
        if self.persistent_out.closed:
            self.persistent_out = open(
                1, "w", encoding="utf-8", errors="replace", newline="\n", closefd=False
            )
        if self.persistent_err.closed:
            self.persistent_err = open(
                2, "w", encoding="utf-8", errors="replace", newline="\n", closefd=False
            )
        self.cached_out_path, self.cached_out_fd = _open_or_reset_fd(
            out_path, self.cached_out_path, self.cached_out_fd
        )
        self.cached_err_path, self.cached_err_fd = _open_or_reset_fd(
            err_path, self.cached_err_path, self.cached_err_fd
        )
        os.dup2(self.cached_out_fd, 1)
        os.dup2(self.cached_err_fd, 2)
        sys.stdout = self.persistent_out
        sys.__stdout__ = self.persistent_out
        sys.stderr = self.persistent_err
        sys.__stderr__ = self.persistent_err

    def deactivate_outputs(self):
        _flush_streams(self.persistent_out, self.persistent_err)
        os.dup2(self.devnull_fd, 1)
        os.dup2(self.saved_stderr_fd, 2)
        sys.stdout = self.persistent_out
        sys.__stdout__ = self.persistent_out
        sys.stderr = self.persistent_err
        sys.__stderr__ = self.persistent_err
        _rebind_closed_log_handlers(self.persistent_err)
        return _stat_fd_size(self.cached_out_fd), _stat_fd_size(self.cached_err_fd)

    def emit_done(
        self,
        exit_code: int,
        plugin,
        stream_ended: bool = False,
        worker_error: bool = False,
    ) -> None:
        self.pending_batch = False
        out_bytes, err_bytes = self.deactivate_outputs()
        elapsed = time.monotonic() - self.batch_t0
        payload_obj = None
        if plugin is not None and plugin.entered:
            payload_obj = plugin.to_payload()
        if stream_ended or worker_error:
            if payload_obj is None:
                payload_obj = {}
            if stream_ended:
                payload_obj["se"] = 1
            if worker_error:
                payload_obj["werr"] = 1
        if payload_obj is not None:
            payload = json.dumps(
                payload_obj,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            self.proto_out.write(
                f"DONE {exit_code} {elapsed:.6f} {out_bytes} {err_bytes} {payload}\n"
            )
        else:
            self.proto_out.write(
                f"DONE {exit_code} {elapsed:.6f} {out_bytes} {err_bytes}\n"
            )
        self.proto_out.flush()

    def emit_session_done(self, exit_code: int) -> None:
        out_bytes, err_bytes = self.deactivate_outputs()
        self.proto_out.write(f"SESSION_DONE {exit_code} {out_bytes} {err_bytes}\n")
        self.proto_out.flush()

    def read_next_command(self):
        for raw_line in self.proto_in:
            line = raw_line.strip()
            if not line:
                continue
            return json.loads(line)
        return None


class _TimingPlugin:
    def __init__(
        self,
        record_timings: bool,
        progress_out=None,
        explicit_files=None,
        stream=None,
    ) -> None:
        self.entered = False
        self.record_timings = record_timings
        self._progress_out = progress_out
        self._explicit_files = explicit_files or set()
        self._stream = stream
        self._last_progress_ts = 0.0
        self._invocation_dir = os.getcwd()
        self._rootdir = None
        self._file_key_cache = {}
        self._init_batch_state()

    def _init_batch_state(self) -> None:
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
        self._param_by_base = {}
        self._param_guards = {}
        self._param_invalidated = set()
        self._explicit_param_bases = set()
        self._collect_start = None
        self.collection_secs = 0.0
        self._mod_collect_t0 = {}
        self._mod_first_item_ts = {}
        self._mod_import_secs = {}
        self._mod_item_gen_secs = {}
        self._mod_item_counts = {}
        self._total_import_secs = 0.0
        self._total_item_gen_secs = 0.0
        self._last_mod_collect_end = None
        self._last_nodeid = None
        self._last_split = ("", None, None)
        self._collect_failed = False
        self._collectonly = False
        self._negated_marks = frozenset()
        self._shard_nodeid_filter = None
        self._has_explicit_nodeids = False

    def _reset_batch_state(self, record_timings: bool) -> None:
        self.record_timings = record_timings
        saved_collectonly = getattr(self, "_collectonly", False)
        saved_negated = getattr(self, "_negated_marks", frozenset())
        self._init_batch_state()
        self._collectonly = saved_collectonly
        self._negated_marks = saved_negated
        self._shard_nodeid_filter = None
        self._has_explicit_nodeids = False

    def pytest_configure(self, config) -> None:
        self.entered = True
        inv_params = getattr(config, "invocation_params", None)
        inv_dir = getattr(inv_params, "dir", None) if inv_params is not None else None
        if inv_dir:
            self._invocation_dir = os.path.abspath(str(inv_dir))
        rootpath = getattr(config, "rootpath", None)
        if rootpath is not None:
            self._rootdir = os.path.abspath(str(rootpath))
        opt = getattr(config, "option", None)
        self._collectonly = bool(getattr(opt, "collectonly", False)) if opt is not None else False
        markexpr = (getattr(opt, "markexpr", "") or "") if opt is not None else ""
        has_deselect = bool(getattr(opt, "deselect", None)) if opt is not None else False
        self._negated_marks = (
            frozenset()
            if (self._collectonly or has_deselect)
            else _parse_negated_markexpr(markexpr)
        )
        if self._negated_marks and opt is not None and getattr(opt, "strict_markers", False):
            # Let pytest validate unknown markers via normal collection.
            registered = set()
            for line in config.getini("markers") or ():
                mname = str(line).split(":", 1)[0].split("(", 1)[0].strip()
                if mname:
                    registered.add(mname)
            if not self._negated_marks.issubset(registered):
                self._negated_marks = frozenset()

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
            return norm_file, None, None
        bracket_idx = rest.find("[")
        if bracket_idx >= 0:
            base = rest[:bracket_idx].strip()
            if not base:
                return norm_file, None, None
            return norm_file, f"{norm_file}::{base}", f"{norm_file}::{rest}"
        base = rest.strip()
        if not base:
            return norm_file, None, None
        return norm_file, f"{norm_file}::{base}", None

    def pytest_sessionstart(self, session) -> None:
        self.entered = True
        _filter_ignored_args(session, self._explicit_files)
        if self._stream is not None:
            cfg = getattr(session, "config", None)
            if cfg is not None and not getattr(cfg, "args", None):
                self._stream.skip_initial_collect = True
        self._collect_start = time.monotonic()

    def pytest_collection(self, session):
        if self._stream is not None and self._stream.skip_initial_collect:
            session.items = []
            session.testscollected = 0
            return True
        return None

    def pytest_runtestloop(self, session):
        stream = self._stream
        if stream is None:
            return None
        if getattr(session.config.option, "collectonly", False):
            return None

        prev_testsfailed = getattr(session, "testsfailed", 0)
        batch_collected = len(session.items)
        batch_error_code = None
        batch_worker_error = False

        while True:
            cont_on_err = bool(
                getattr(session.config.option, "continue_on_collection_errors", False)
            )
            if self._collect_failed and not cont_on_err:
                batch_error_code = 2
            elif getattr(session, "testsfailed", 0) > prev_testsfailed and not cont_on_err and batch_collected == 0:
                batch_error_code = 2
            else:
                try:
                    items = session.items
                    last_idx = len(items) - 1
                    for i, item in enumerate(items):
                        nextitem = items[i + 1] if i < last_idx else None
                        item.config.hook.pytest_runtest_protocol(
                            item=item, nextitem=nextitem
                        )
                        if session.shouldfail or session.shouldstop:
                            break
                except (KeyboardInterrupt, SystemExit):
                    batch_error_code = 2
                except BaseException as exc:
                    stream.persistent_err.write(
                        f"fast-pytest worker exception: {exc!r}\n"
                    )
                    batch_error_code = 1
                    batch_worker_error = True

            stream.total_collected += batch_collected
            batch_failed_delta = getattr(session, "testsfailed", 0) - prev_testsfailed
            if batch_error_code is not None:
                exit_code = batch_error_code
            elif (
                batch_failed_delta > 0
                or self.counts["failed"] > 0
                or self.counts["errors"] > 0
                or bool(session.shouldfail)
                or bool(session.shouldstop)
            ):
                exit_code = 1
            elif batch_collected == 0:
                exit_code = 5
            else:
                exit_code = 0

            stream.emit_done(exit_code, self, worker_error=batch_worker_error)

            req = stream.read_next_command()
            if req is None:
                stream.end_cmd = "eof"
                stream.should_exit_loop = True
                break
            cmd = req.get("cmd")
            if cmd == "shutdown" or cmd == "finish":
                stream.end_cmd = cmd
                stream.should_exit_loop = True
                break
            if cmd != "run_batch":
                continue

            stream.pending_batch = True
            batch_worker_error = False

            env_overrides = req.get("env")
            if isinstance(env_overrides, dict):
                for env_key, env_val in env_overrides.items():
                    os.environ[str(env_key)] = str(env_val)
            os.chdir(stream.initial_cwd)
            out_path = req["out_path"]
            err_path = req["err_path"]
            stream.activate_outputs(out_path, err_path)
            stream.batch_t0 = time.monotonic()
            self._reset_batch_state(bool(req.get("record_timings", True)))
            session.shouldfail = False
            session.shouldstop = False
            self._collect_failed = False
            prev_testsfailed = getattr(session, "testsfailed", 0)
            batch_error_code = None
            batch_collected = 0

            raw_args = req.get("args") or []
            filtered_args = _filter_ignored_args_list(
                session, raw_args, self._explicit_files
            )
            param_guards = _load_param_guards()
            self._param_guards = param_guards
            self._explicit_param_bases = _collect_explicit_param_bases(filtered_args)
            self._has_explicit_nodeids = _has_explicit_nodeid_args(filtered_args)
            collect_args, nodeid_filter = _collapse_nodeid_args(filtered_args, param_guards)
            self._shard_nodeid_filter = nodeid_filter
            session.items = []
            self._collect_start = time.monotonic()
            if collect_args:
                try:
                    session.perform_collect(args=collect_args)
                    batch_collected = len(session.items)
                except stream.pytest_mod.UsageError as exc:
                    stream.persistent_err.write(f"ERROR: {exc}\n")
                    batch_error_code = 4
                except (KeyboardInterrupt, SystemExit):
                    batch_error_code = 2
                except BaseException as exc:
                    stream.persistent_err.write(
                        f"fast-pytest collection exception: {exc!r}\n"
                    )
                    batch_error_code = 2
                finally:
                    self._shard_nodeid_filter = None
            else:
                self._shard_nodeid_filter = None
                self._collect_start = None

        session.testscollected = stream.total_collected
        stream.activate_outputs(stream.out_path, stream.err_path)
        return True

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
                mod_imp = max(0.0, t1 - t0)
                self._total_import_secs += mod_imp
            else:
                mod_imp = max(0.0, fi - t0)
                self._total_import_secs += mod_imp
                item_gen = max(0.0, t1 - fi)
                self._total_item_gen_secs += item_gen
                if self.record_timings and item_gen > 0.0:
                    file_key = self._normalize_file_key(nid)
                    self._mod_item_gen_secs[file_key] = (
                        self._mod_item_gen_secs.get(file_key, 0.0) + item_gen
                    )
            if self.record_timings and mod_imp > 0.0:
                file_key = self._normalize_file_key(nid)
                self._mod_import_secs[file_key] = (
                    self._mod_import_secs.get(file_key, 0.0) + mod_imp
                )
            self._last_mod_collect_end = t1
        elif self._stream is not None and isinstance(
            collector, self._stream.pytest_mod.Directory
        ):
            _rebind_dir_fixtures(collector, self._stream.seen_dirs)

    def pytest_pycollect_makeitem(self, collector, name, obj):
        if type(collector).__name__ == "Module":
            nid = collector.nodeid
            if nid not in self._mod_first_item_ts:
                self._mod_first_item_ts[nid] = time.monotonic()
        if (
            self._negated_marks
            and self._shard_nodeid_filter is None
            and not self._has_explicit_nodeids
        ):
            skipped_count = _static_parametrize_deselect_count(
                collector, obj, self._negated_marks
            )
            if skipped_count > 0:
                istestfn = getattr(collector, "istestfunction", None)
                is_test = (
                    bool(istestfn(obj, name))
                    if callable(istestfn)
                    else name.startswith("test")
                )
                if is_test and not _has_custom_collection_hooks(collector, self):
                    self.counts["deselected"] += skipped_count
                    return []
        return None

    def pytest_collection_modifyitems(self, session, config, items) -> None:
        if self._shard_nodeid_filter is not None:
            filt = self._shard_nodeid_filter
            extra_allowed = set()
            if self._param_guards:
                exact_nodeids = filt[1]
                active_bases = {
                    base
                    for nid in exact_nodeids
                    if (base := _param_base_of(nid)) in self._param_guards
                }
                if active_bases:
                    mark_expr = None
                    mark_matcher_cls = None
                    kw_expr = None
                    kw_matcher_cls = None
                    opt = getattr(config, "option", None)
                    raw_markexpr = (getattr(opt, "markexpr", "") or "") if opt is not None else ""
                    raw_keyword = (getattr(opt, "keyword", "") or "") if opt is not None else ""
                    if raw_markexpr or raw_keyword:
                        try:
                            from _pytest.mark import KeywordMatcher, MarkMatcher
                            from _pytest.mark.expression import Expression

                            if raw_markexpr:
                                mark_expr = Expression.compile(raw_markexpr)
                                mark_matcher_cls = MarkMatcher
                            if raw_keyword:
                                kw_expr = Expression.compile(raw_keyword)
                                kw_matcher_cls = KeywordMatcher
                        except Exception:
                            mark_expr = None
                            kw_expr = None

                    actual_by_base = {base: set() for base in active_bases}
                    for item in items:
                        _, base_node, param_node = self._split_report_nodeid(item.nodeid)
                        if param_node is not None and base_node in actual_by_base:
                            if mark_expr is not None and not mark_expr.evaluate(
                                mark_matcher_cls.from_markers(item.iter_markers())
                            ):
                                continue
                            if kw_expr is not None and not kw_expr.evaluate(
                                kw_matcher_cls.from_item(item)
                            ):
                                continue
                            actual_by_base[base_node].add(param_node)
                    for base_node, actual_ids in actual_by_base.items():
                        owner_id, expected_ids = self._param_guards[base_node]
                        if actual_ids != expected_ids:
                            self._param_invalidated.add(base_node)
                            if owner_id in exact_nodeids:
                                extra_allowed.update(actual_ids - expected_ids)
            if extra_allowed:
                items[:] = [
                    it
                    for it in items
                    if _item_matches_nodeid_filter(
                        it.nodeid, filt, self._normalize_file_key
                    )
                    or self._split_report_nodeid(it.nodeid)[2] in extra_allowed
                ]
            else:
                items[:] = [
                    it
                    for it in items
                    if _item_matches_nodeid_filter(
                        it.nodeid, filt, self._normalize_file_key
                    )
                ]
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
            self._collect_failed = True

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
                    file_key, base_node, param_node = self._last_split
                else:
                    file_key, base_node, param_node = self._split_report_nodeid(nodeid)
                    self._last_nodeid = nodeid
                    self._last_split = (file_key, base_node, param_node)
                if file_key:
                    self.file_durations[file_key] = self.file_durations.get(file_key, 0.0) + dur
                if base_node:
                    self.test_durations[base_node] = self.test_durations.get(base_node, 0.0) + dur
                    if param_node is not None:
                        bucket = self._param_by_base.get(base_node)
                        if bucket is None:
                            bucket = {}
                            self._param_by_base[base_node] = bucket
                        param_suffix = param_node[len(base_node) :]
                        bucket[param_suffix] = bucket.get(param_suffix, 0.0) + dur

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
        slow_params = {}
        if self._param_by_base:
            for base_node, instances in self._param_by_base.items():
                if base_node in self._explicit_param_bases:
                    # Emit all observed instances when a parametrized base node was split
                    # across shards so Rust aggregates the complete set without dropping
                    # single-instance shards (#193).
                    for suffix, dur in instances.items():
                        slow_params[f"{base_node}{suffix}"] = dur
                    continue
                total_dur = self.test_durations.get(base_node, 0.0)
                if _is_worth_caching_params(total_dur, instances):
                    for suffix, dur in instances.items():
                        slow_params[f"{base_node}{suffix}"] = dur
        payload = {
            "c": self.counts,
            "f": self.file_durations,
            "t": self.test_durations,
            "collect": round(self.collection_secs, 6),
        }
        if self._mod_import_secs:
            payload["mc"] = {
                k: round(v, 6) for k, v in self._mod_import_secs.items()
            }
        if slow_params:
            payload["p"] = slow_params
        if self._param_invalidated:
            payload["pi"] = sorted(self._param_invalidated)
        return payload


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
        _TimingPlugin.pytest_collection = hookimpl(tryfirst=True)(
            _TimingPlugin.pytest_collection
        )
        _TimingPlugin.pytest_runtestloop = hookimpl(tryfirst=True)(
            _TimingPlugin.pytest_runtestloop
        )
    _HOOKS_DECORATED = True


def _invoke_pytest(
    pytest_mod,
    args,
    record_timings: bool,
    err_stream=None,
    progress_out=None,
    explicit_files=None,
    stream=None,
):
    _ensure_plugin_hooks(pytest_mod)
    param_guards = _load_param_guards()
    nodeid_filter = None
    run_args = args
    if getattr(pytest_mod, "hookimpl", None) is not None:
        run_args, nodeid_filter = _collapse_nodeid_args(args, param_guards)
    plugin = _TimingPlugin(
        record_timings=record_timings,
        progress_out=progress_out,
        explicit_files=explicit_files,
        stream=stream,
    )
    plugin._shard_nodeid_filter = nodeid_filter
    plugin._param_guards = param_guards
    plugin._explicit_param_bases = _collect_explicit_param_bases(args)
    plugin._has_explicit_nodeids = _has_explicit_nodeid_args(args)
    plugin_used = True
    exit_code = 1
    worker_error = False
    try:
        try:
            rc = pytest_mod.main(run_args, plugins=[plugin])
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
        worker_error = True
    return exit_code, (plugin if (plugin_used and plugin.entered) else None), worker_error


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
    _sync_win32_std_handles_after_dup2()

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

    if os.environ.pop("FAST_PYTEST_POOL_STANDBY", None) == "1":
        # Standby workers pre-import pytest internals and stdlib modules commonly
        # loaded during pytest_configure while parked in the background (no user code).
        for _mod in (
            "_pytest.config",
            "_pytest.main",
            "_pytest.runner",
            "_pytest.python",
            "_pytest.fixtures",
            "_pytest.capture",
            "_pytest.terminal",
            "_pytest.assertion.rewrite",
            "_pytest.junitxml",
            "_pytest.doctest",
            "_pytest.monkeypatch",
            "_pytest.tmpdir",
            "_pytest.logging",
            "_pytest.unittest",
            "_pytest.stepwise",
            "_pytest.cacheprovider",
            "_pytest.warnings",
            "_pytest.recwarn",
            "_pytest.skipping",
            "_pytest.mark",
            "_pytest.nodes",
            "_pytest.reports",
            "asyncio",
            "concurrent.futures",
            "ctypes",
            "difflib",
            "doctest",
            "cmd",
            "code",
            "csv",
            "json",
            "xml.etree.ElementTree",
            "unittest",
            "ssl",
            "socket",
            "pickle",
            "tempfile",
            "shutil",
            "platform",
        ):
            try:
                __import__(_mod)
            except Exception:
                pass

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
            if cmd == "finish":
                proto_out.write("SESSION_DONE 0 0 0\n")
                proto_out.flush()
                break
            if cmd not in ("run", "stream_start"):
                continue

            args = req["args"]
            out_path = req["out_path"]
            err_path = req["err_path"]
            cov_file = req.get("cov_file")
            record_timings = bool(req.get("record_timings", True))

            env_overrides = req.get("env")
            if req.get("sync_env") and isinstance(env_overrides, dict):
                # Standby pool workers inherit the daemon's environment at boot; replace it
                # with the caller's exact snapshot on acquisition so set, overridden, and
                # unset env vars match non-pool runs (#184).
                os.environ.clear()
            if isinstance(env_overrides, dict):
                for env_key, env_val in env_overrides.items():
                    os.environ[str(env_key)] = str(env_val)
            if cov_file is not None:
                os.environ["COVERAGE_FILE"] = cov_file

            os.chdir(initial_cwd)

            if cmd == "stream_start":
                stream = _StreamController(
                    pytest_mod=pytest,
                    proto_in=proto_in,
                    proto_out=proto_out,
                    initial_cwd=initial_cwd,
                    devnull_fd=devnull_fd,
                    saved_stderr_fd=saved_stderr_fd,
                    persistent_out=persistent_out,
                    persistent_err=persistent_err,
                    out_path=out_path,
                    err_path=err_path,
                    cached_out_path=cached_out_path,
                    cached_out_fd=cached_out_fd,
                    cached_err_path=cached_err_path,
                    cached_err_fd=cached_err_fd,
                    batch_t0=time.monotonic(),
                )
                exit_code = 1
                active_plugin = None
                worker_error = False
                try:
                    stream.activate_outputs(out_path, err_path)
                    exit_code, active_plugin, worker_error = _invoke_pytest(
                        pytest,
                        args,
                        record_timings,
                        err_stream=stream.persistent_err,
                        progress_out=proto_out,
                        explicit_files=explicit_files,
                        stream=stream,
                    )
                finally:
                    cached_out_path = stream.cached_out_path
                    cached_out_fd = stream.cached_out_fd
                    cached_err_path = stream.cached_err_path
                    cached_err_fd = stream.cached_err_fd
                    persistent_out = stream.persistent_out
                    persistent_err = stream.persistent_err
                if stream.pending_batch:
                    stream.emit_done(
                        exit_code,
                        active_plugin,
                        stream_ended=True,
                        worker_error=worker_error,
                    )
                if stream.end_cmd in ("shutdown", "finish", "eof"):
                    stream.emit_session_done(exit_code)
                    break
                continue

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
            worker_error = False
            try:
                os.dup2(cached_out_fd, 1)
                os.dup2(cached_err_fd, 2)
                sys.stdout = persistent_out
                sys.__stdout__ = persistent_out
                sys.stderr = persistent_err
                sys.__stderr__ = persistent_err
                exit_code, active_plugin, worker_error = _invoke_pytest(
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
            payload_obj = active_plugin.to_payload() if active_plugin is not None else None
            if worker_error:
                if payload_obj is None:
                    payload_obj = {}
                payload_obj["werr"] = 1
            if payload_obj is not None:
                payload = json.dumps(
                    payload_obj,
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
    mode = argv[0]
    summary_target = argv[1]
    use_marker = mode == "--oneshot-marker"
    idx = 2
    record_timings = True
    if idx < len(argv) and argv[idx] == "--no-timings":
        record_timings = False
        idx += 1
    if idx + 1 < len(argv) and argv[idx] == "--args-file":
        try:
            with open(argv[idx + 1], "r", encoding="utf-8") as fh:
                loaded_args = json.load(fh)
        except OSError as exc:
            sys.stderr.write(f"fast-pytest: failed reading args file: {exc}\n")
            return 2
        if not isinstance(loaded_args, list):
            sys.stderr.write("fast-pytest: invalid --args-file payload\n")
            return 2
        args = [str(a) for a in loaded_args]
    else:
        if idx < len(argv) and argv[idx] == "--":
            idx += 1
        args = argv[idx:]

    initial_cwd = os.getcwd()
    if initial_cwd not in sys.path:
        sys.path.insert(0, initial_cwd)

    explicit_files = _load_explicit_targets()
    saved_out_fd = os.dup(1) if use_marker else -1

    import pytest

    try:
        exit_code, active_plugin, _ = _invoke_pytest(
            pytest, args, record_timings, explicit_files=explicit_files
        )
        if active_plugin is not None:
            payload = json.dumps(
                active_plugin.to_payload(),
                separators=(",", ":"),
                ensure_ascii=False,
            )
            if use_marker:
                for stream in (sys.stdout, sys.stderr):
                    try:
                        stream.flush()
                    except Exception:
                        pass
                encoded = f"\n{summary_target}{payload}\n".encode("utf-8")
                view = memoryview(encoded)
                written = 0
                while written < len(encoded):
                    written += os.write(saved_out_fd, view[written:])
            else:
                try:
                    with open(summary_target, "w", encoding="utf-8") as fh:
                        fh.write(payload)
                except OSError as exc:
                    sys.stderr.write(f"fast-pytest: failed writing timing summary: {exc}\n")
    finally:
        if saved_out_fd >= 0:
            try:
                os.close(saved_out_fd)
            except OSError:
                pass
    return exit_code


def _entry() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] in ("--oneshot", "--oneshot-marker"):
        sys.exit(_run_oneshot(sys.argv[1:]))
    _main()


if __name__ == "__main__":
    _entry()
