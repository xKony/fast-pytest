"""Execute sequential pytest, optional xdist, and fast-pytest runs with telemetry."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .env_info import (
    CpuSampler,
    capture_env_snapshot,
    capture_process_tree_snapshot,
    run_monitored_subprocess,
)
from .parity import (
    counts_signature,
    diff_junit_reports,
    format_parity_diff_summary,
    has_junitxml_flag,
    normalize_counts_for_junit_comparison,
    parse_junit_report,
)
from .repo_setup import RepoSpec, clone_or_update_repo, ensure_venv

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_COUNT_RE = re.compile(
    r"\b(\d+)\s+(?:(subtests?)\s+)?(passed|failed|errors?|skipped|xfailed|xpassed|deselected|rerun|reruns)\b",
    re.IGNORECASE,
)
_DRY_RUN_HEADER_RE = re.compile(
    r"(\d+)\s+test files?.*?(\d+)\s+parallel.*?(\d+)\s+serial", re.IGNORECASE
)
_FAST_SUMMARY_RE = re.compile(r"^fast-pytest:\s+.*?\(([^)]+)\)\s+in\s+([\d.]+)s.*$", re.MULTILINE)
_FAST_PLANNED_RE = re.compile(r"^fast-pytest:\s+planned\s+(.+)$", re.MULTILINE)
_FAST_SPLIT_RE = re.compile(r"\((\d+\s+split\s+into\s+\d+\s+tests?)\)", re.IGNORECASE)
_FAST_SCHED_DYNAMIC_RE = re.compile(r"across\s+\d+\s+dynamic\s+worker", re.IGNORECASE)
_FAST_SCHED_STATIC_RE = re.compile(r"into\s+\d+\s+parallel\s+shard", re.IGNORECASE)
_FAST_SERIAL_COUNT_RE = re.compile(r"\+\s*(\d+)\s+serial\s+file", re.IGNORECASE)
_FAST_SHARD_LINE_RE = re.compile(
    r"^\[(PASS|FAIL|SKIP|TIMEOUT)\]\s+(shard-\d+|worker-\d+|serial|gui)"
    r"(?:\s+\((\d+)\s+units?(?:,\s*(aborted))?\))?\s+\(([\d.]+)s\)",
    re.MULTILINE,
)
_FAST_CRASH_RE = re.compile(r"worker-\d+\s+crashed.*$", re.MULTILINE | re.IGNORECASE)


@dataclass(frozen=True)
class BinarySpec:
    label: str
    path: Path
    version: str | None = None
    sha256: str | None = None


@dataclass
class RunConfig:
    repo: RepoSpec
    work_dir: Path
    results_dir: Path
    binaries: list[BinarySpec]
    jobs: int = 4
    high_jobs: int | None = None
    schedulers: list[str] = field(default_factory=lambda: ["auto"])
    repeat: int = 3
    with_xdist: bool = False
    xdist_modes: list[str] = field(default_factory=lambda: ["load", "loadfile", "worksteal"])
    xdist_jobs: list[int] | None = None
    include_no_split: bool = False
    skip_seq: bool = False
    skip_setup: bool = False
    update_repo: bool = False
    python_version: str | None = None
    extras: list[str] | None = None
    dependency_groups: list[str] | None = None
    requirements: list[str] | None = None
    pip_packages: list[str] = field(default_factory=list)
    installer: str = "auto"
    serial_patterns: list[str] = field(default_factory=list)
    pytest_args: list[str] = field(default_factory=list)
    env_overrides: dict[str, str] = field(default_factory=dict)
    changed_file: str | None = None
    verify_junit: bool = True
    timeout_secs: float = 600.0
    dry_run_only: bool = False
    require_ac: bool = False
    run_label: str | None = None
    notes: str | None = None


def default_fast_pytest_path(repo_root: Path) -> Path:
    exe_name = "fast-pytest.exe" if sys.platform == "win32" else "fast-pytest"
    release_bin = repo_root / "target" / "release" / exe_name
    if release_bin.is_file():
        return release_bin
    on_path = shutil.which("fast-pytest")
    if on_path:
        return Path(on_path)
    return release_bin


def _sha256_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def resolve_binary(raw: str) -> BinarySpec:
    """Resolve 'label=path' or 'path' into a verified BinarySpec with version + SHA-256."""
    if "=" in raw:
        label, path_str = raw.split("=", 1)
        label = label.strip()
        path = Path(path_str.strip())
    else:
        path = Path(raw.strip())
        label = path.stem

    if not path.is_file():
        found = shutil.which(str(path))
        if found:
            path = Path(found)
        else:
            raise FileNotFoundError(f"fast-pytest binary not found: {path}")

    path = path.resolve()
    version: str | None = None
    try:
        proc = subprocess.run(
            [str(path), "--version"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            version = proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass

    return BinarySpec(
        label=label or (version or path.stem),
        path=path,
        version=version,
        sha256=_sha256_file(path),
    )


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _parse_counts_from_text(text: str) -> tuple[dict[str, int] | None, str | None]:
    clean = _strip_ansi(text)
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    fast_match = list(_FAST_SUMMARY_RE.finditer(clean))
    if fast_match:
        m = fast_match[-1]
        return _extract_count_dict(m.group(1)), m.group(0).strip()

    # Fall back to the last pytest summary line (e.g. "=== 12 passed, 1 skipped in 0.42s ===").
    for line in reversed(lines[-20:]):
        if line.startswith("collected "):
            continue
        if " in " in line and _COUNT_RE.search(line):
            counts = _extract_count_dict(line)
            if counts:
                return counts, line
    return None, None


def _extract_count_dict(fragment: str) -> dict[str, int] | None:
    counts: dict[str, int] = {}
    for num_str, subtest_prefix, key in _COUNT_RE.findall(fragment):
        key_low = key.lower()
        norm = "errors" if key_low.startswith("error") else ("rerun" if key_low.startswith("rerun") else key_low)
        if subtest_prefix:
            norm = f"subtests_{norm}"
        counts[norm] = counts.get(norm, 0) + int(num_str)
    return counts or None


def _inspect_cache(cache_file: Path | None) -> dict[str, Any] | None:
    if cache_file is None:
        return None
    empty = {
        "file_entries": 0,
        "test_entries": 0,
        "meta_entries": 0,
        "param_entries": 0,
        "param_cnt_entries": 0,
        "param_fp_entries": 0,
    }
    if not cache_file.is_file():
        return {"exists": False, **empty}
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"exists": True, "parse_error": True, **empty}
    if not isinstance(data, dict):
        return {"exists": True, "parse_error": True, **empty}
    meta_entries = 0
    param_entries = 0
    param_cnt_entries = 0
    param_fp_entries = 0
    file_entries = 0
    test_entries = 0
    for key in data:
        if key.startswith("__meta__/"):
            meta_entries += 1
        elif key.startswith("__param__/"):
            param_entries += 1
        elif key.startswith("__param_cnt__/"):
            param_cnt_entries += 1
        elif key.startswith("__param_fp__/"):
            param_fp_entries += 1
        elif "::" in key:
            test_entries += 1
        else:
            file_entries += 1
    return {
        "exists": True,
        "file_entries": file_entries,
        "test_entries": test_entries,
        "meta_entries": meta_entries,
        "param_entries": param_entries,
        "param_cnt_entries": param_cnt_entries,
        "param_fp_entries": param_fp_entries,
    }


def _parse_fast_run_telemetry(text: str) -> dict[str, Any]:
    clean = _strip_ansi(text)
    info: dict[str, Any] = {}

    planned_match = _FAST_PLANNED_RE.search(clean)
    if planned_match:
        planned = planned_match.group(0).strip()
        info["planned_line"] = planned
        split_m = _FAST_SPLIT_RE.search(planned)
        if split_m:
            info["split_summary"] = split_m.group(1)
        serial_m = _FAST_SERIAL_COUNT_RE.search(planned)
        if serial_m:
            info["serial_file_count"] = int(serial_m.group(1))
        if _FAST_SCHED_DYNAMIC_RE.search(planned):
            info["scheduler_used"] = "dynamic"
        elif _FAST_SCHED_STATIC_RE.search(planned):
            info["scheduler_used"] = "static"

    for line in clean.splitlines():
        s = line.strip()
        if s.startswith("scheduler:"):
            raw_sched = s.split(":", 1)[1].strip()
            info["scheduler_line"] = raw_sched
            if "(" in raw_sched and raw_sched.endswith(")"):
                mode_part, reason_part = raw_sched.split("(", 1)
                info.setdefault("scheduler_used", mode_part.strip())
                info["scheduler_reason"] = reason_part[:-1].strip()
            else:
                info.setdefault("scheduler_used", raw_sched)
            break

    shards: list[dict[str, Any]] = []
    parallel_secs: list[float] = []
    serial_secs: float | None = None
    for m in _FAST_SHARD_LINE_RE.finditer(clean):
        status, name, units_str, aborted, secs_str = m.groups()
        secs = float(secs_str)
        entry: dict[str, Any] = {"name": name, "status": status, "seconds": secs}
        if units_str is not None:
            entry["units"] = int(units_str)
        if aborted:
            entry["aborted"] = True
        shards.append(entry)
        if name == "serial":
            serial_secs = secs
        elif name.startswith(("shard-", "worker-")):
            parallel_secs.append(secs)

    if shards:
        info["shards"] = shards
        stats: dict[str, Any] = {"serial_seconds": serial_secs}
        if parallel_secs:
            min_s = round(min(parallel_secs), 3)
            max_s = round(max(parallel_secs), 3)
            stats["count"] = len(parallel_secs)
            stats["min_seconds"] = min_s
            stats["max_seconds"] = max_s
            stats["imbalance_ratio"] = round(max_s / min_s, 2) if min_s > 0 else None
        info["shard_stats"] = stats

    crashes = [m.group(0).strip() for m in _FAST_CRASH_RE.finditer(clean)]
    if crashes:
        info["worker_crashes"] = crashes

    return info


def _tail(text: str, max_lines: int = 25) -> str:
    lines = _strip_ansi(text).splitlines()
    return "\n".join(lines[-max_lines:])


def _parse_dry_run_info(output: str) -> dict[str, Any]:
    clean = _strip_ansi(output)
    info: dict[str, Any] = {"raw": clean.strip()}
    match = _DRY_RUN_HEADER_RE.search(clean)
    if match:
        info["test_files"] = int(match.group(1))
        info["parallel_shards"] = int(match.group(2))
        info["serial_items"] = int(match.group(3))
    for line in clean.splitlines():
        s = line.strip()
        if s.startswith("workers:"):
            info["workers"] = s.split(":", 1)[1].strip()
        elif s.startswith("scheduler:"):
            info["scheduler"] = s.split(":", 1)[1].strip()
    tele = _parse_fast_run_telemetry(clean)
    for k in ("planned_line", "split_summary", "serial_file_count", "scheduler_used", "scheduler_reason"):
        if k in tele and k not in info:
            info[k] = tele[k]
    return info


def _safe_filename(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_") or "step"


_HANG_SITECUSTOMIZE_SRC = """\
import atexit
import faulthandler
import os
import sys
import time

_fp_hang_dir = os.environ.get("FP_HANG_DUMP_DIR")
_fp_hang_after_raw = os.environ.get("FP_HANG_DUMP_AFTER", "0")
try:
    _fp_hang_after = float(_fp_hang_after_raw)
except ValueError:
    _fp_hang_after = 0.0

if _fp_hang_dir and _fp_hang_after > 0:
    try:
        _fp_pid = os.getpid()
        _fp_shard = os.environ.get("PYTEST_SHARD_ID", "nosid")
        _fp_base = os.path.join(_fp_hang_dir, f"pid{_fp_pid}-shard{_fp_shard}")
        with open(_fp_base + ".meta", "w", encoding="utf-8") as _fp_mf:
            _fp_mf.write(
                f"time={time.time()}\\n"
                f"pid={_fp_pid}\\n"
                f"ppid={os.getppid()}\\n"
                f"shard={_fp_shard}\\n"
                f"argv={sys.argv!r}\\n"
            )
        _fp_hang_fh = open(_fp_base + ".trace", "w", encoding="utf-8", buffering=1)
        faulthandler.dump_traceback_later(_fp_hang_after, repeat=False, file=_fp_hang_fh)

        def _fp_hang_cancel() -> None:
            try:
                faulthandler.cancel_dump_traceback_later()
                _fp_hang_fh.close()
            except Exception:
                pass

        atexit.register(_fp_hang_cancel)
    except Exception:
        pass
"""


def _save_hang_artifacts(
    label: str,
    log_dir: Path,
    dump_dir: Path,
    proc_tree_snapshot: str | None,
) -> Path | None:
    hang_dir = log_dir / "_hangs" / _safe_filename(label)
    wrote_any = False
    try:
        hang_dir.mkdir(parents=True, exist_ok=True)
        if proc_tree_snapshot:
            (hang_dir / "process_tree.txt").write_text(proc_tree_snapshot, encoding="utf-8")
            wrote_any = True
        for path in sorted(dump_dir.iterdir()):
            if not path.is_file():
                continue
            if path.suffix == ".meta":
                shutil.copy2(path, hang_dir / path.name)
                wrote_any = True
            elif path.suffix == ".trace" and path.stat().st_size > 0:
                shutil.copy2(path, hang_dir / path.name)
                wrote_any = True
    except OSError:
        return None
    if not wrote_any:
        try:
            hang_dir.rmdir()
        except OSError:
            pass
        return None
    return hang_dir


def _execute_step(
    label: str,
    cmd: list[str],
    *,
    cwd: Path,
    timeout_secs: float,
    log_dir: Path,
    junit_path: Path | None = None,
    cache_file: Path | None = None,
    expect_warm: bool = False,
    env_overrides: dict[str, str] | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cache_before = _inspect_cache(cache_file)
    start_wall = time.perf_counter()
    timed_out = False
    stdout = ""
    stderr = ""
    exit_code: int | None = None
    hang_dump_dir: Path | None = None

    with tempfile.TemporaryDirectory(prefix="fp-hang-") as hang_tmp:
        hang_tmp_path = Path(hang_tmp)
        site_dir = hang_tmp_path / "site"
        dump_dir = hang_tmp_path / "dumps"
        site_dir.mkdir()
        dump_dir.mkdir()
        (site_dir / "sitecustomize.py").write_text(_HANG_SITECUSTOMIZE_SRC, encoding="utf-8")

        proc_env = os.environ.copy()
        if env_overrides:
            proc_env.update(env_overrides)
        existing_py = proc_env.get("PYTHONPATH", "")
        proc_env["PYTHONPATH"] = (
            f"{site_dir}{os.pathsep}{existing_py}" if existing_py else str(site_dir)
        )
        proc_env["FP_HANG_DUMP_DIR"] = str(dump_dir)
        # Fire faulthandler before the hard kill so live Python thread stacks survive.
        dump_after = max(0.25, timeout_secs * 0.75)
        proc_env["FP_HANG_DUMP_AFTER"] = f"{dump_after:.2f}"

        tree_snapshot: list[str] = []

        def _on_timeout(root_pid: int) -> None:
            tree_snapshot.append(capture_process_tree_snapshot(root_pid))

        with CpuSampler(interval_secs=0.25) as sampler:
            exit_code, stdout, stderr, timed_out, proc_metrics = run_monitored_subprocess(
                cmd,
                cwd=cwd,
                env=proc_env,
                timeout_secs=timeout_secs,
                on_timeout=_on_timeout,
            )

        if timed_out:
            hang_dump_dir = _save_hang_artifacts(
                label,
                log_dir,
                dump_dir,
                tree_snapshot[0] if tree_snapshot else None,
            )

    elapsed = round(time.perf_counter() - start_wall, 3)
    cache_after = _inspect_cache(cache_file)
    telemetry = sampler.summary
    proc_cpu = proc_metrics.get("proc_cpu_seconds")
    proc_metrics["proc_cpu_avg_cores"] = (
        round(proc_cpu / elapsed, 2) if proc_cpu is not None and elapsed > 0 else None
    )

    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{_safe_filename(label)}.log"
    try:
        env_header = f"ENV: {json.dumps(env_overrides, sort_keys=True)}\n" if env_overrides else ""
        log_file.write_text(
            f"{env_header}$ {' '.join(cmd)}\n\n--- STDOUT ---\n{stdout}\n\n--- STDERR ---\n{stderr}\n",
            encoding="utf-8",
        )
    except OSError:
        pass

    combined_out = stdout + "\n" + stderr
    stdout_counts, stdout_summary_line = _parse_counts_from_text(combined_out)
    junit_parsed = parse_junit_report(junit_path) if junit_path else None
    junit_counts = dict(junit_parsed["counts"]) if junit_parsed is not None else None
    counts = junit_counts if junit_counts is not None else stdout_counts
    counts_source = "junitxml" if junit_counts is not None else ("stdout" if stdout_counts else None)

    result: dict[str, Any] = {
        "label": label,
        "command": cmd,
        "exit_code": exit_code,
        "wall_seconds": elapsed,
        "timed_out": timed_out,
        "counts": counts,
        "counts_source": counts_source,
        "stdout_counts": stdout_counts,
        "stdout_summary_line": stdout_summary_line,
        "junit_counts": junit_counts,
        "junit_file": str(junit_path) if junit_parsed is not None and junit_path else None,
        "log_file": str(log_file),
        **telemetry,
        **proc_metrics,
    }
    if hang_dump_dir is not None:
        result["hang_dump_dir"] = str(hang_dump_dir)
    if cache_before is not None:
        result["cache_before"] = cache_before
    if cache_after is not None:
        result["cache_after"] = cache_after
    if expect_warm and cache_before is not None:
        if not cache_before.get("exists"):
            result["not_warm"] = True
            result["not_warm_reason"] = (
                "cache file missing before warm run (e.g. partial-run flags like -m/-k disabled recording)"
            )
        elif cache_before.get("file_entries", 0) == 0:
            result["not_warm"] = True
            result["not_warm_reason"] = "cache file contained 0 file timing entries before warm run"

    if meta and meta.get("kind") in ("fast-pytest", "changed"):
        sched_info = _parse_fast_run_telemetry(combined_out)
        if sched_info:
            result["scheduler_info"] = sched_info
            if sched_info.get("worker_crashes"):
                result["worker_crashed"] = True
                result["worker_crashes"] = sched_info["worker_crashes"]

    if junit_parsed is not None:
        result["_junit_parsed"] = junit_parsed
    if meta:
        result.update(meta)
    if exit_code != 0 or timed_out:
        result["stdout_tail"] = _tail(stdout)
        result["stderr_tail"] = _tail(stderr)
    return result


def _run_with_repeats(
    label: str,
    cmd_factory: Any,
    *,
    repeat: int,
    cwd: Path,
    timeout_secs: float,
    log_dir: Path,
    junit_dir: Path | None = None,
    before_each: Any | None = None,
    junit_enabled: bool = False,
    cache_file: Path | None = None,
    expect_warm: bool = False,
    env_overrides: dict[str, str] | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    def _junit_path_for(step_label: str) -> Path | None:
        if not junit_enabled:
            return None
        if junit_dir is not None:
            junit_dir.mkdir(parents=True, exist_ok=True)
            return junit_dir / f"{_safe_filename(step_label)}.xml"
        return Path(tempfile.mkdtemp(prefix="fp-junit-")) / "junit.xml"

    if repeat <= 1:
        if before_each:
            before_each()
        junit_path = _junit_path_for(label)
        cmd = cmd_factory(junit_path)
        res = _execute_step(
            label,
            cmd,
            cwd=cwd,
            timeout_secs=timeout_secs,
            log_dir=log_dir,
            junit_path=junit_path,
            cache_file=cache_file,
            expect_warm=expect_warm,
            env_overrides=env_overrides,
            meta=meta,
        )
        res["_trials"] = [res]
        return res

    trials: list[dict[str, Any]] = []
    for idx in range(1, repeat + 1):
        if before_each:
            before_each()
        trial_label = f"{label} [run {idx}/{repeat}]"
        print(f"    -> {trial_label}", flush=True)
        junit_path = _junit_path_for(trial_label)
        cmd = cmd_factory(junit_path)
        res = _execute_step(
            trial_label,
            cmd,
            cwd=cwd,
            timeout_secs=timeout_secs,
            log_dir=log_dir,
            junit_path=junit_path,
            cache_file=cache_file,
            expect_warm=expect_warm,
            env_overrides=env_overrides,
            meta=meta,
        )
        trials.append(res)

    times = [t["wall_seconds"] for t in trials]
    median_time = round(statistics.median(times), 3)
    mean_time = statistics.fmean(times)
    stdev_time = round(statistics.stdev(times), 3) if len(times) > 1 else 0.0
    cv_pct = round((stdev_time / mean_time) * 100.0, 1) if mean_time > 0 else 0.0
    cpu_avgs = [t["cpu_avg_pct"] for t in trials if t.get("cpu_avg_pct") is not None]
    cpu_peaks = [t["cpu_peak_pct"] for t in trials if t.get("cpu_peak_pct") is not None]
    cpu_meds = [t["cpu_median_pct"] for t in trials if t.get("cpu_median_pct") is not None]
    ram_peaks = [t["peak_ram_mb"] for t in trials if t.get("peak_ram_mb") is not None]
    proc_cpus = [t["proc_cpu_seconds"] for t in trials if t.get("proc_cpu_seconds") is not None]
    proc_users = [t["proc_user_seconds"] for t in trials if t.get("proc_user_seconds") is not None]
    proc_kernels = [t["proc_kernel_seconds"] for t in trials if t.get("proc_kernel_seconds") is not None]
    # Use the trial closest to the median as the representative record.
    rep = min(trials, key=lambda t: abs(t["wall_seconds"] - median_time)).copy()
    rep["label"] = label
    rep["wall_seconds"] = median_time
    if cpu_avgs:
        rep["cpu_avg_pct"] = round(statistics.fmean(cpu_avgs), 1)
    if cpu_meds:
        rep["cpu_median_pct"] = round(statistics.median(cpu_meds), 1)
    if cpu_peaks:
        rep["cpu_peak_pct"] = round(max(cpu_peaks), 1)
    if ram_peaks:
        rep["peak_ram_mb"] = round(max(ram_peaks), 1)
    if proc_cpus:
        med_proc_cpu = round(statistics.median(proc_cpus), 3)
        rep["proc_cpu_seconds"] = med_proc_cpu
        rep["proc_cpu_avg_cores"] = round(med_proc_cpu / median_time, 2) if median_time > 0 else None
    if proc_users:
        rep["proc_user_seconds"] = round(statistics.median(proc_users), 3)
    if proc_kernels:
        rep["proc_kernel_seconds"] = round(statistics.median(proc_kernels), 3)
    rep["power_changed"] = any(t.get("power_changed") for t in trials)
    if any(t.get("not_warm") for t in trials):
        rep["not_warm"] = True
        rep["not_warm_reason"] = next(
            (t.get("not_warm_reason") for t in trials if t.get("not_warm_reason")),
            "cache empty before warm trial",
        )
    all_crashes: list[str] = []
    for t in trials:
        for line in t.get("worker_crashes") or []:
            if line not in all_crashes:
                all_crashes.append(line)
    if all_crashes:
        rep["worker_crashed"] = True
        rep["worker_crashes"] = all_crashes
    rep["repeat_stats"] = {
        "count": repeat,
        "median_seconds": median_time,
        "mean_seconds": round(mean_time, 3),
        "stdev_seconds": stdev_time,
        "cv_pct": cv_pct,
        "min_seconds": min(times),
        "max_seconds": max(times),
        "runs": times,
        "exit_codes": [t["exit_code"] for t in trials],
        "cpu_avg_runs": cpu_avgs,
        "peak_ram_mb_runs": ram_peaks,
        "proc_cpu_runs": proc_cpus,
    }
    rep["_trials"] = trials
    return rep


def _build_fast_pytest_cmd(
    binary: BinarySpec,
    *,
    jobs: int,
    scheduler: str,
    cache_file: Path,
    serial_patterns: list[str],
    pytest_args: list[str],
    junit_path: Path | None = None,
    changed: bool = False,
    no_split: bool = False,
) -> list[str]:
    cmd = [
        str(binary.path),
        "-j",
        str(jobs),
        "--scheduler",
        scheduler,
        "--cache-file",
        str(cache_file),
    ]
    if no_split:
        cmd.append("--no-split")
    if changed:
        cmd.append("--changed")
    for pat in serial_patterns:
        cmd.extend(["--serial-pattern", pat])
    if junit_path is not None:
        cmd.extend(["--junitxml", str(junit_path)])
    if pytest_args:
        cmd.append("--")
        cmd.extend(pytest_args)
    return cmd


def _build_dry_run_cmd(
    binary: BinarySpec,
    *,
    jobs: int,
    scheduler: str,
    cache_file: Path,
    serial_patterns: list[str],
    pytest_args: list[str],
) -> list[str]:
    """Build the dry-run command using the same configuration as measured runs."""
    cmd = _build_fast_pytest_cmd(
        binary,
        jobs=jobs,
        scheduler=scheduler,
        cache_file=cache_file,
        serial_patterns=serial_patterns,
        pytest_args=pytest_args,
    )
    cache_idx = cmd.index("--cache-file")
    cmd.insert(cache_idx + 2, "--dry-run")
    return cmd


def _run_changed_smoke(
    binary: BinarySpec,
    repo_dir: Path,
    rel_file: str,
    *,
    jobs: int,
    cache_file: Path,
    serial_patterns: list[str],
    pytest_args: list[str],
    timeout_secs: float,
    log_dir: Path,
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    target = repo_dir / rel_file
    if not target.is_file():
        print(f"  [SKIP] --changed target not found: {rel_file}", flush=True)
        return None

    # Refuse to touch a file with pre-existing local modifications.
    clean_check = subprocess.run(
        ["git", "diff", "--quiet", "--", rel_file],
        cwd=str(repo_dir),
        check=False,
    )
    if clean_check.returncode != 0:
        print(
            f"  [SKIP] --changed target has local modifications: {rel_file}",
            flush=True,
        )
        return None

    original = target.read_bytes()
    label = f"fast-pytest[{binary.label}] --changed ({rel_file})"
    print(f"  ==> {label}", flush=True)
    try:
        with open(target, "ab") as fh:
            fh.write(b"\n# fast-pytest orchestrator --changed probe\n")
        cmd = _build_fast_pytest_cmd(
            binary,
            jobs=jobs,
            scheduler="auto",
            cache_file=cache_file,
            serial_patterns=serial_patterns,
            pytest_args=pytest_args,
            changed=True,
        )
        return _execute_step(
            label,
            cmd,
            cwd=repo_dir,
            timeout_secs=timeout_secs,
            log_dir=log_dir,
            cache_file=cache_file,
            env_overrides=env_overrides,
            meta={
                "kind": "changed",
                "binary_label": binary.label,
                "binary_version": binary.version,
                "binary_sha256": binary.sha256,
                "changed_file": rel_file,
            },
        )
    finally:
        target.write_bytes(original)
        subprocess.run(
            ["git", "checkout", "--", rel_file],
            cwd=str(repo_dir),
            capture_output=True,
            check=False,
        )


def run_repo_benchmark(cfg: RunConfig) -> dict[str, Any]:
    """Run the full clone -> setup -> dry-run -> benchmark -> verify pipeline for one repo."""
    env = capture_env_snapshot()
    if cfg.require_ac and env["power"].get("ac_online") is False:
        raise RuntimeError(
            "Aborting: --require-ac is set and the system is currently running on battery."
        )

    print(f"==> Cloning/preparing {cfg.repo.slug} ...", flush=True)
    repo_info = clone_or_update_repo(cfg.repo, cfg.work_dir, update=cfg.update_repo)
    repo_dir = Path(repo_info["dir"])
    print(
        f"    {repo_info['slug']} @ {repo_info['short_sha']} ({repo_info['branch']})",
        flush=True,
    )

    print("==> Setting up venv & dependencies ...", flush=True)
    venv_info = ensure_venv(
        repo_dir,
        python_version=cfg.python_version,
        extras=cfg.extras,
        dependency_groups=cfg.dependency_groups,
        requirements=cfg.requirements,
        pip_packages=cfg.pip_packages,
        with_xdist=cfg.with_xdist,
        skip_install=cfg.skip_setup,
        installer=cfg.installer,
    )
    venv_py = Path(venv_info["python_exe"])
    py_vers = venv_info["versions"]
    print(
        f"    Python {py_vers.get('python')} | pytest {py_vers.get('pytest')} | installer: {venv_info['installer']}",
        flush=True,
    )

    run_stamp = env["timestamp_utc"].replace(":", "").replace("-", "").replace("+0000", "Z")
    log_dir = cfg.results_dir / "_logs" / f"{run_stamp}_{cfg.repo.dir_name}_{repo_info['short_sha']}"
    junit_dir = log_dir / "_junit"
    cache_dir = log_dir / "_caches"
    cache_dir.mkdir(parents=True, exist_ok=True)
    proc_env = None
    if cfg.env_overrides:
        proc_env = os.environ.copy()
        proc_env.update(cfg.env_overrides)

    base_pytest_args = cfg.pytest_args or ["-q"]

    # Dry-run discovery report for each binary. The report is keyed by binary
    # label (backward-compatible rendering), so when multiple schedulers are
    # configured the dry-run uses the first one.
    dry_runs: dict[str, Any] = {}
    dry_scheduler = cfg.schedulers[0] if cfg.schedulers else "auto"
    for binary in cfg.binaries:
        dry_cache_file = (
            cache_dir / f"{_safe_filename(binary.label)}_{dry_scheduler}.json"
        )
        dry_cmd = _build_dry_run_cmd(
            binary,
            jobs=cfg.jobs,
            scheduler=dry_scheduler,
            cache_file=dry_cache_file,
            serial_patterns=cfg.serial_patterns,
            pytest_args=base_pytest_args,
        )
        proc = subprocess.run(
            dry_cmd,
            cwd=str(repo_dir),
            env=proc_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60.0,
            check=False,
        )
        dry_runs[binary.label] = _parse_dry_run_info(proc.stdout + "\n" + proc.stderr)
        dry_runs[binary.label]["exit_code"] = proc.returncode

    steps: list[dict[str, Any]] = []
    baseline_step: dict[str, Any] | None = None
    if not cfg.dry_run_only:
        junit_enabled = cfg.verify_junit and not has_junitxml_flag(base_pytest_args)

        # 1. Sequential pytest baseline
        if not cfg.skip_seq:
            label = "pytest (sequential)"
            print(f"  ==> {label}", flush=True)
            seq_res = _run_with_repeats(
                label,
                lambda jp: [
                    str(venv_py),
                    "-m",
                    "pytest",
                    *(["--junitxml", str(jp)] if jp else []),
                    *base_pytest_args,
                ],
                repeat=cfg.repeat,
                cwd=repo_dir,
                timeout_secs=cfg.timeout_secs,
                log_dir=log_dir,
                junit_dir=junit_dir,
                junit_enabled=junit_enabled,
                env_overrides=cfg.env_overrides,
                meta={"kind": "baseline"},
            )
            baseline_step = seq_res
            _evaluate_step_parity(seq_res, baseline_step)
            steps.append(seq_res)
            _print_step_line(seq_res)

        # 2. Optional pytest-xdist matrix across worker counts and --dist modes
        if cfg.with_xdist:
            if py_vers.get("pytest_xdist"):
                xdist_job_list = _unique_ints(
                    cfg.xdist_jobs if cfg.xdist_jobs else [cfg.jobs, cfg.high_jobs]
                )
                for jobs_val in xdist_job_list:
                    for dist_mode in cfg.xdist_modes:
                        label = f"pytest-xdist -n {jobs_val} --dist {dist_mode}"
                        print(f"  ==> {label}", flush=True)
                        xdist_res = _run_with_repeats(
                            label,
                            lambda jp, j=jobs_val, dm=dist_mode: [
                                str(venv_py),
                                "-m",
                                "pytest",
                                "-n",
                                str(j),
                                "--dist",
                                dm,
                                *(["--junitxml", str(jp)] if jp else []),
                                *base_pytest_args,
                            ],
                            repeat=cfg.repeat,
                            cwd=repo_dir,
                            timeout_secs=cfg.timeout_secs,
                            log_dir=log_dir,
                            junit_dir=junit_dir,
                            junit_enabled=junit_enabled,
                            env_overrides=cfg.env_overrides,
                            meta={
                                "kind": "xdist",
                                "jobs": jobs_val,
                                "dist_mode": dist_mode,
                            },
                        )
                        _evaluate_step_parity(xdist_res, baseline_step)
                        steps.append(xdist_res)
                        _print_step_line(xdist_res)
            else:
                print("  [SKIP] pytest-xdist not installed in target venv", flush=True)

        # 3. fast-pytest matrix across each binary x scheduler x jobs
        for binary in cfg.binaries:
            for sched in cfg.schedulers:
                cache_file = cache_dir / f"{_safe_filename(binary.label)}_{sched}.json"
                meta_base = {
                    "kind": "fast-pytest",
                    "binary_label": binary.label,
                    "binary_version": binary.version,
                    "binary_sha256": binary.sha256,
                    "scheduler": sched,
                }

                # Cold run (fresh cache cleared before each trial so it warms cleanly for next step)
                cold_label = f"fast-pytest[{binary.label}] -j {cfg.jobs} ({sched}, cold)"
                print(f"  ==> {cold_label}", flush=True)
                cold_res = _run_with_repeats(
                    cold_label,
                    lambda jp, b=binary, s=sched, cf=cache_file: _build_fast_pytest_cmd(
                        b,
                        jobs=cfg.jobs,
                        scheduler=s,
                        cache_file=cf,
                        serial_patterns=cfg.serial_patterns,
                        pytest_args=base_pytest_args,
                        junit_path=jp,
                    ),
                    repeat=cfg.repeat,
                    cwd=repo_dir,
                    timeout_secs=cfg.timeout_secs,
                    log_dir=log_dir,
                    junit_dir=junit_dir,
                    before_each=lambda cf=cache_file: cf.unlink(missing_ok=True),
                    junit_enabled=junit_enabled,
                    cache_file=cache_file,
                    env_overrides=cfg.env_overrides,
                    meta={**meta_base, "jobs": cfg.jobs, "cache": "cold"},
                )
                _evaluate_step_parity(cold_res, baseline_step)
                steps.append(cold_res)
                _print_step_line(cold_res)

                # Warm run (reusing timing cache populated by cold run)
                warm_label = f"fast-pytest[{binary.label}] -j {cfg.jobs} ({sched}, warm)"
                print(f"  ==> {warm_label}", flush=True)
                warm_res = _run_with_repeats(
                    warm_label,
                    lambda jp, b=binary, s=sched, cf=cache_file: _build_fast_pytest_cmd(
                        b,
                        jobs=cfg.jobs,
                        scheduler=s,
                        cache_file=cf,
                        serial_patterns=cfg.serial_patterns,
                        pytest_args=base_pytest_args,
                        junit_path=jp,
                    ),
                    repeat=cfg.repeat,
                    cwd=repo_dir,
                    timeout_secs=cfg.timeout_secs,
                    log_dir=log_dir,
                    junit_dir=junit_dir,
                    junit_enabled=junit_enabled,
                    cache_file=cache_file,
                    expect_warm=True,
                    env_overrides=cfg.env_overrides,
                    meta={**meta_base, "jobs": cfg.jobs, "cache": "warm"},
                )
                _evaluate_step_parity(warm_res, baseline_step)
                steps.append(warm_res)
                _print_step_line(warm_res)

                # Optional --no-split warm comparison
                if cfg.include_no_split:
                    ns_label = f"fast-pytest[{binary.label}] -j {cfg.jobs} ({sched}, warm, --no-split)"
                    print(f"  ==> {ns_label}", flush=True)
                    ns_res = _run_with_repeats(
                        ns_label,
                        lambda jp, b=binary, s=sched, cf=cache_file: _build_fast_pytest_cmd(
                            b,
                            jobs=cfg.jobs,
                            scheduler=s,
                            cache_file=cf,
                            serial_patterns=cfg.serial_patterns,
                            pytest_args=base_pytest_args,
                            junit_path=jp,
                            no_split=True,
                        ),
                        repeat=cfg.repeat,
                        cwd=repo_dir,
                        timeout_secs=cfg.timeout_secs,
                        log_dir=log_dir,
                        junit_dir=junit_dir,
                        junit_enabled=junit_enabled,
                        cache_file=cache_file,
                        expect_warm=True,
                        env_overrides=cfg.env_overrides,
                        meta={**meta_base, "jobs": cfg.jobs, "cache": "warm", "no_split": True},
                    )
                    _evaluate_step_parity(ns_res, baseline_step)
                    steps.append(ns_res)
                    _print_step_line(ns_res)

                # Optional high-jobs warm run
                if cfg.high_jobs and cfg.high_jobs != cfg.jobs:
                    hi_label = f"fast-pytest[{binary.label}] -j {cfg.high_jobs} ({sched}, warm)"
                    print(f"  ==> {hi_label}", flush=True)
                    hi_res = _run_with_repeats(
                        hi_label,
                        lambda jp, b=binary, s=sched, cf=cache_file, hj=cfg.high_jobs: _build_fast_pytest_cmd(
                            b,
                            jobs=hj,
                            scheduler=s,
                            cache_file=cf,
                            serial_patterns=cfg.serial_patterns,
                            pytest_args=base_pytest_args,
                            junit_path=jp,
                        ),
                        repeat=cfg.repeat,
                        cwd=repo_dir,
                        timeout_secs=cfg.timeout_secs,
                        log_dir=log_dir,
                        junit_dir=junit_dir,
                        junit_enabled=junit_enabled,
                        cache_file=cache_file,
                        expect_warm=True,
                        env_overrides=cfg.env_overrides,
                        meta={**meta_base, "jobs": cfg.high_jobs, "cache": "warm"},
                    )
                    _evaluate_step_parity(hi_res, baseline_step)
                    steps.append(hi_res)
                    _print_step_line(hi_res)

            # Optional --changed smoke test (once per binary)
            if cfg.changed_file:
                chg_cache = cache_dir / f"{_safe_filename(binary.label)}_auto.json"
                chg_res = _run_changed_smoke(
                    binary,
                    repo_dir,
                    cfg.changed_file,
                    jobs=cfg.jobs,
                    cache_file=chg_cache,
                    serial_patterns=cfg.serial_patterns,
                    pytest_args=base_pytest_args,
                    timeout_secs=cfg.timeout_secs,
                    log_dir=log_dir,
                    env_overrides=cfg.env_overrides,
                )
                if chg_res is not None:
                    _evaluate_step_parity(chg_res, baseline_step)
                    steps.append(chg_res)
                    _print_step_line(chg_res)

    # Compute speedups and strip internal parsed JUnit payloads before serializing.
    baseline = next((s for s in steps if s.get("kind") == "baseline"), None)
    base_secs = baseline["wall_seconds"] if baseline else None

    for step in steps:
        secs = step.get("wall_seconds") or 0.0
        if base_secs and base_secs > 0 and secs > 0 and step is not baseline:
            step["speedup_vs_seq"] = round(base_secs / secs, 2)
        else:
            step["speedup_vs_seq"] = 1.0 if step is baseline else None
        if "count_match" not in step:
            _evaluate_step_parity(step, baseline)
        _strip_internal_fields(step)

    return {
        "schema_version": 1,
        "run_label": cfg.run_label,
        "notes": cfg.notes,
        "env": env,
        "repo": repo_info,
        "venv": venv_info,
        "config": {
            "jobs": cfg.jobs,
            "high_jobs": cfg.high_jobs,
            "schedulers": cfg.schedulers,
            "repeat": cfg.repeat,
            "with_xdist": cfg.with_xdist,
            "xdist_modes": cfg.xdist_modes if cfg.with_xdist else [],
            "xdist_jobs": cfg.xdist_jobs if cfg.with_xdist else [],
            "include_no_split": cfg.include_no_split,
            "serial_patterns": cfg.serial_patterns,
            "pytest_args": cfg.pytest_args,
            "env_overrides": dict(sorted(cfg.env_overrides.items())),
            "skip_seq": cfg.skip_seq,
            "dependency_groups": cfg.dependency_groups,
            "pip_packages": cfg.pip_packages,
            "changed_file": cfg.changed_file,
            "verify_junit": cfg.verify_junit,
            "timeout_secs": cfg.timeout_secs,
            "binaries": [
                {
                    "label": b.label,
                    "path": str(b.path),
                    "version": b.version,
                    "sha256": b.sha256,
                }
                for b in cfg.binaries
            ],
        },
        "dry_runs": dry_runs,
        "results": steps,
    }


def _unique_ints(values: list[int | None]) -> list[int]:
    out: list[int] = []
    for v in values:
        if v is not None and v not in out:
            out.append(v)
    return out


def _strip_internal_fields(step: dict[str, Any]) -> None:
    step.pop("_junit_parsed", None)
    trials = step.pop("_trials", None)
    if isinstance(trials, list):
        for t in trials:
            t.pop("_junit_parsed", None)
            t.pop("_trials", None)


def _check_stdout_vs_junit(step: dict[str, Any], trials: list[dict[str, Any]]) -> None:
    """Flag when a step's stdout summary disagrees with its own JUnit XML core counts."""
    trial_count = len(trials)
    for idx, t in enumerate(trials, start=1):
        stdout_counts = t.get("stdout_counts")
        junit_counts = t.get("junit_counts")
        if stdout_counts is None or junit_counts is None:
            continue
        # Pytest JUnit XML counts xpassed tests as passed while the stdout
        # summary reports xpassed separately; normalize before comparing.
        stdout_norm = normalize_counts_for_junit_comparison(stdout_counts)
        junit_norm = normalize_counts_for_junit_comparison(junit_counts)
        if counts_signature(stdout_norm) != counts_signature(junit_norm):
            step["stdout_summary_mismatch"] = True
            if "stdout_summary_diff" not in step:
                step["stdout_summary_diff"] = {
                    "trial_index": idx,
                    "trial_count": trial_count,
                    "stdout_line": t.get("stdout_summary_line"),
                    "stdout_counts": stdout_counts,
                    "junit_counts": junit_counts,
                    "junit_file": t.get("junit_file"),
                    "log_file": t.get("log_file"),
                }


def _evaluate_step_parity(step: dict[str, Any], baseline: dict[str, Any] | None) -> None:
    """Compare every trial of `step` against `baseline` using per-test JUnit XML (or counts)."""
    trials = step.get("_trials") or [step]
    _check_stdout_vs_junit(step, trials)

    if step.get("kind") == "changed" or baseline is None:
        step["count_match"] = None
        return

    trial_count = len(trials)
    base_trials = baseline.get("_trials") or [baseline]
    base_ref = next((t for t in base_trials if t.get("_junit_parsed") is not None), base_trials[0])
    base_parsed = base_ref.get("_junit_parsed")
    base_sig = counts_signature(base_ref.get("counts") or baseline.get("counts"))

    # For baseline itself, check internal consistency across repeat trials to surface flakiness.
    if step is baseline:
        if trial_count <= 1:
            step["count_match"] = True
            return
        trial_statuses: list[str] = []
        first_diff: dict[str, Any] | None = None
        first_diff_junit: str | None = None
        flaky = False
        for idx, t in enumerate(trials, start=1):
            t_parsed = t.get("_junit_parsed")
            if base_parsed is not None and t_parsed is not None:
                diff = diff_junit_reports(base_parsed, t_parsed)
                trial_statuses.append(format_parity_diff_summary(diff))
                if not diff["exact_match"]:
                    flaky = True
                    if first_diff is None:
                        diff["trial_index"] = idx
                        diff["trial_count"] = trial_count
                        first_diff = diff
                        first_diff_junit = t.get("junit_file")
            else:
                t_sig = counts_signature(t.get("counts"))
                if t_sig is not None and base_sig is not None:
                    ok = t_sig == base_sig
                    trial_statuses.append("OK" if ok else "COUNT MISMATCH")
                    if not ok:
                        flaky = True
                else:
                    trial_statuses.append("-")
        step["count_match"] = True
        step["baseline_flaky"] = flaky
        if flaky:
            step["parity_trials"] = trial_statuses
            step["baseline_junit_file"] = base_ref.get("junit_file")
            if first_diff is not None:
                step["parity_diff"] = first_diff
                step["parity_junit_file"] = first_diff_junit
        return

    all_matched: list[bool] = []
    trial_statuses = []
    first_diff = None
    first_diff_junit = None
    saw_junit_diff = False
    rep_junit_file = step.get("junit_file")
    median_trial_matched: bool | None = None

    for idx, t in enumerate(trials, start=1):
        t_parsed = t.get("_junit_parsed")
        if base_parsed is not None and t_parsed is not None:
            saw_junit_diff = True
            diff = diff_junit_reports(base_parsed, t_parsed)
            ok = bool(diff["exact_match"])
            all_matched.append(ok)
            trial_statuses.append(format_parity_diff_summary(diff))
            if t.get("junit_file") == rep_junit_file:
                median_trial_matched = ok
            if not ok and first_diff is None:
                diff["trial_index"] = idx
                diff["trial_count"] = trial_count
                first_diff = diff
                first_diff_junit = t.get("junit_file")
        else:
            t_sig = counts_signature(t.get("counts"))
            if t_sig is not None and base_sig is not None:
                ok = t_sig == base_sig
                all_matched.append(ok)
                trial_statuses.append("OK" if ok else "COUNT MISMATCH")
                if t.get("junit_file") == rep_junit_file:
                    median_trial_matched = ok
            else:
                trial_statuses.append("-")

    if not all_matched:
        step["count_match"] = None
        return

    overall_ok = all(all_matched)
    step["count_match"] = overall_ok
    step["parity_mode"] = "junitxml" if saw_junit_diff else "counts"
    if trial_count > 1:
        step["parity_trials"] = trial_statuses
    if not overall_ok:
        step["baseline_junit_file"] = base_ref.get("junit_file")
        if first_diff is not None:
            step["parity_diff"] = first_diff
            step["parity_junit_file"] = first_diff_junit
        if median_trial_matched is True:
            step["non_median_mismatch"] = True


def _print_step_line(step: dict[str, Any]) -> None:
    status = "OK" if step.get("exit_code") == 0 else ("TIMEOUT" if step.get("timed_out") else f"FAIL({step.get('exit_code')})")
    cpu = (
        f"sys cpu {step['cpu_avg_pct']}%/{step['cpu_peak_pct']}%"
        if step.get("cpu_avg_pct") is not None
        else "sys cpu n/a"
    )
    proc_bits: list[str] = []
    if step.get("proc_cpu_seconds") is not None:
        cores = step.get("proc_cpu_avg_cores")
        cores_str = f" ({cores:.2f}c)" if cores is not None else ""
        proc_bits.append(f"proc cpu {step['proc_cpu_seconds']:.2f}s{cores_str}")
    if step.get("peak_ram_mb") is not None:
        proc_bits.append(f"peak ram {step['peak_ram_mb']:.1f} MB")
    res_str = " | ".join([cpu, *proc_bits])
    spread = ""
    if step.get("repeat_stats"):
        rs = step["repeat_stats"]
        spread = f" (med/{rs['count']}, ±{rs['stdev_seconds']:.2f}s, {rs['min_seconds']:.2f}-{rs['max_seconds']:.2f}s)"
    parity_str = ""
    if step.get("baseline_flaky"):
        parity_str = " | BASELINE FLAKY"
    elif step.get("count_match") is False:
        if step.get("parity_diff"):
            parity_str = f" | PARITY {format_parity_diff_summary(step['parity_diff'])}"
        else:
            parity_str = " | PARITY MISMATCH (counts)"
    elif step.get("count_match") is True:
        parity_str = " | parity OK"
    if step.get("stdout_summary_mismatch"):
        parity_str += " | STDOUT!=JUNIT"
    if step.get("not_warm"):
        parity_str += " [NOT WARM!]"
    if step.get("worker_crashed"):
        parity_str += " [WORKER CRASH!]"
    sched_info = step.get("scheduler_info") or {}
    ss = sched_info.get("shard_stats") or {}
    if ss.get("imbalance_ratio") is not None:
        parity_str += f" | skew {ss['imbalance_ratio']:.2f}x ({ss['min_seconds']:.1f}-{ss['max_seconds']:.1f}s)"
    drift = " [POWER CHANGED!]" if step.get("power_changed") else ""
    print(f"    [{status}] {step['wall_seconds']:.2f}s{spread} | {res_str}{parity_str}{drift}", flush=True)


def parse_extra_pytest_args(raw: str | None) -> list[str]:
    if not raw:
        return []
    return shlex.split(raw, posix=(sys.platform != "win32"))
