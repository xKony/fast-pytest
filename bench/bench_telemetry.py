#!/usr/bin/env python3
"""Measure wall time, process-tree memory, and CPU usage for benchmark steps.

Zero-dependency helper shared by ``run_bench.ps1`` and ``run_excel_bench.ps1``.

Windows (primary target)
------------------------
Commands are launched inside a Win32 Job Object
(``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE``), so every descendant worker inherits
membership automatically. Exact per-job user/kernel CPU time and peak committed
memory come from ``QueryInformationJobObject``. In addition, a process-tree
sampler uses Toolhelp32 + ``K32GetProcessMemoryInfo`` to sample the *summed
working set* (RSS) of the root process and all live descendants every
``--interval`` seconds, tracking the peak (and average) summed working set plus
a per-process peak working set breakdown.

Notes / limitations on Windows:
- Working set is the Windows equivalent of RSS. The sampled tree peak can miss
  a spike shorter than the sample interval (default 50 ms); the Job Object's
  ``peak_commit_mb`` (committed memory, not resident) is also reported as a
  secondary upper-bound metric.
- A process started before Job Object assignment (a tiny race right after
  ``CreateProcess``) would escape job CPU accounting, though tree sampling
  still sees it while alive.

Linux / macOS
-------------
Total CPU time comes from ``resource.getrusage(RUSAGE_CHILDREN)`` deltas
(user + system) and tree RSS is sampled from ``/proc`` (Linux) or ``ps``
(macOS). There is no combined peak-commit metric. Per-worker CPU is only
available on Linux (``/proc/<pid>/stat``); macOS reports per-worker peak RSS.

CLI::

    python bench_telemetry.py --cwd <dir> -- <argv...> [--then <argv...> ...]

Prints one JSON object to stdout. The child's output is discarded on success
(and its tail is included in ``output_tail`` on failure) so callers can print a
clean summary table. Multiple commands separated by ``--then`` run sequentially
with short-circuit on the first non-zero exit code (matching how the PowerShell
scripts run pytest-xdist's parallel pass followed by its serial pass) and are
measured as one combined benchmark step.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wintypes
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

_MIB = 1024.0 * 1024.0
_OUTPUT_TAIL_BYTES = 4000


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _read_output_tail(fh: Any) -> str | None:
    try:
        fh.flush()
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        if size <= 0:
            return None
        fh.seek(max(0, size - _OUTPUT_TAIL_BYTES))
        data = fh.read(_OUTPUT_TAIL_BYTES)
        if isinstance(data, bytes):
            data = data.decode("utf-8", errors="replace")
        return data.strip() or None
    except (OSError, ValueError):
        return None


def _logical_cpu_count() -> int:
    if sys.platform == "win32":
        try:
            k32 = ctypes.windll.kernel32
            k32.GetActiveProcessorCount.argtypes = [wintypes.WORD]
            k32.GetActiveProcessorCount.restype = wintypes.DWORD
            count = int(k32.GetActiveProcessorCount(0xFFFF))
            if count > 0:
                return count
        except (AttributeError, OSError):
            pass
    try:
        return int(os.cpu_count() or 1)
    except (OSError, ValueError):
        return 1


def _update_worker(
    stats: dict[int, dict[str, Any]],
    roots: set[int],
    *,
    pid: int,
    parent_pid: int | None,
    name: str | None,
    role: str,
    peak_working_set_mb: float | None,
    cpu_user_seconds: float | None = None,
    cpu_system_seconds: float | None = None,
) -> None:
    entry = stats.get(pid)
    if entry is None:
        entry = {
            "pid": pid,
            "parent_pid": parent_pid,
            "name": name or "",
            "role": role,
            "peak_working_set_mb": 0.0,
            "cpu_user_seconds": None,
            "cpu_system_seconds": None,
            "cpu_total_seconds": None,
        }
        stats[pid] = entry
    if parent_pid is not None:
        entry["parent_pid"] = parent_pid
    if name:
        entry["name"] = name
    if pid in roots:
        entry["role"] = "root"
    elif entry.get("role") != "root":
        entry["role"] = role
    if peak_working_set_mb is not None and peak_working_set_mb > entry["peak_working_set_mb"]:
        entry["peak_working_set_mb"] = round(peak_working_set_mb, 2)
    if cpu_user_seconds is not None:
        prev = entry["cpu_user_seconds"] or 0.0
        entry["cpu_user_seconds"] = round(max(prev, cpu_user_seconds), 3)
    if cpu_system_seconds is not None:
        prev = entry["cpu_system_seconds"] or 0.0
        entry["cpu_system_seconds"] = round(max(prev, cpu_system_seconds), 3)
    if entry["cpu_user_seconds"] is not None or entry["cpu_system_seconds"] is not None:
        entry["cpu_total_seconds"] = round(
            (entry["cpu_user_seconds"] or 0.0) + (entry["cpu_system_seconds"] or 0.0), 3
        )


# ---------------------------------------------------------------------------
# Windows implementation
# ---------------------------------------------------------------------------

_JOB_OBJECT_BASIC_ACCOUNTING_INFO = 1
_JOB_OBJECT_EXTENDED_LIMIT_INFO = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_PROCESS_QUERY_INFORMATION = 0x0400
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_PROCESS_VM_READ = 0x0010
_TH32CS_SNAPPROCESS = 0x00000002


class _FILE_TIME(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", wintypes.DWORD),
        ("dwHighDateTime", wintypes.DWORD),
    ]


def _filetime_to_int(ft: _FILE_TIME) -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


class _JOB_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _JOB_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOB_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _JOB_BASIC_ACCOUNTING_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", ctypes.c_longlong),
        ("TotalKernelTime", ctypes.c_longlong),
        ("ThisPeriodTotalUserTime", ctypes.c_longlong),
        ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
        ("TotalPageFaultCount", wintypes.DWORD),
        ("TotalProcesses", wintypes.DWORD),
        ("ActiveProcesses", wintypes.DWORD),
        ("TotalTerminatedProcesses", wintypes.DWORD),
    ]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


def _win_configure_api() -> Any:
    k32 = ctypes.windll.kernel32
    k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    k32.SetInformationJobObject.restype = wintypes.BOOL
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.AssignProcessToJobObject.restype = wintypes.BOOL
    k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k32.TerminateJobObject.restype = wintypes.BOOL
    k32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    k32.QueryInformationJobObject.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.GetProcessTimes.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_FILE_TIME),
        ctypes.POINTER(_FILE_TIME),
        ctypes.POINTER(_FILE_TIME),
        ctypes.POINTER(_FILE_TIME),
    ]
    k32.GetProcessTimes.restype = wintypes.BOOL
    k32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    k32.Process32FirstW.restype = wintypes.BOOL
    k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    k32.Process32NextW.restype = wintypes.BOOL
    return k32


def _win_is_invalid_handle(handle: Any) -> bool:
    if not handle:
        return True
    try:
        value = int(handle)
    except (TypeError, ValueError):
        return True
    return value in (0, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF)


def _win_create_job(k32: Any) -> int | None:
    raw = k32.CreateJobObjectW(None, None)
    if _win_is_invalid_handle(raw):
        return None
    job_handle = int(raw)
    lim = _JOB_EXTENDED_LIMIT_INFORMATION()
    lim.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    k32.SetInformationJobObject(
        job_handle,
        _JOB_OBJECT_EXTENDED_LIMIT_INFO,
        ctypes.byref(lim),
        ctypes.sizeof(lim),
    )
    return job_handle


def _win_assign_job(k32: Any, job_handle: int | None, proc: Any) -> bool:
    if job_handle is None:
        return False
    try:
        proc_handle = int(proc._handle)  # type: ignore[attr-defined]
    except (AttributeError, TypeError, ValueError):
        return False
    try:
        return bool(k32.AssignProcessToJobObject(job_handle, proc_handle))
    except OSError:
        return False


def _win_query_job(k32: Any, job_handle: int) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "peak_commit_mb": None,
        "cpu_user_seconds": None,
        "cpu_system_seconds": None,
        "total_processes": None,
        "active_processes": None,
    }
    ext = _JOB_EXTENDED_LIMIT_INFORMATION()
    ret_len = wintypes.DWORD(0)
    if k32.QueryInformationJobObject(
        job_handle,
        _JOB_OBJECT_EXTENDED_LIMIT_INFO,
        ctypes.byref(ext),
        ctypes.sizeof(ext),
        ctypes.byref(ret_len),
    ):
        peak_bytes = max(int(ext.PeakJobMemoryUsed), int(ext.PeakProcessMemoryUsed))
        if peak_bytes > 0:
            metrics["peak_commit_mb"] = round(peak_bytes / _MIB, 2)

    acct = _JOB_BASIC_ACCOUNTING_INFORMATION()
    ret_len = wintypes.DWORD(0)
    if k32.QueryInformationJobObject(
        job_handle,
        _JOB_OBJECT_BASIC_ACCOUNTING_INFO,
        ctypes.byref(acct),
        ctypes.sizeof(acct),
        ctypes.byref(ret_len),
    ):
        user_s = max(0.0, int(acct.TotalUserTime) / 1e7)
        kernel_s = max(0.0, int(acct.TotalKernelTime) / 1e7)
        metrics["cpu_user_seconds"] = round(user_s, 3)
        metrics["cpu_system_seconds"] = round(kernel_s, 3)
        metrics["total_processes"] = int(acct.TotalProcesses)
        metrics["active_processes"] = int(acct.ActiveProcesses)
    return metrics


def _win_snapshot_processes(k32: Any) -> dict[int, tuple[int, str]]:
    snap = k32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if _win_is_invalid_handle(snap):
        return {}
    processes: dict[int, tuple[int, str]] = {}
    entry = _PROCESSENTRY32W()
    entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
    try:
        ok = k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            processes[int(entry.th32ProcessID)] = (
                int(entry.th32ParentProcessID),
                str(entry.szExeFile),
            )
            ok = k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snap)
    return processes


def _win_open_process(k32: Any, pid: int) -> int | None:
    for access in (
        _PROCESS_QUERY_INFORMATION | _PROCESS_VM_READ,
        _PROCESS_QUERY_LIMITED_INFORMATION | _PROCESS_VM_READ,
    ):
        try:
            handle = k32.OpenProcess(access, False, pid)
        except OSError:
            handle = None
        if not _win_is_invalid_handle(handle):
            return int(handle)
    return None


def _win_process_sample(k32: Any, pid: int) -> dict[str, float] | None:
    handle = _win_open_process(k32, pid)
    if handle is None:
        return None
    try:
        result: dict[str, float] = {}
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            result["working_set_mb"] = int(pmc.WorkingSetSize) / _MIB
            result["peak_working_set_mb"] = int(pmc.PeakWorkingSetSize) / _MIB
        created = _FILE_TIME()
        exited = _FILE_TIME()
        kernel = _FILE_TIME()
        user = _FILE_TIME()
        if k32.GetProcessTimes(
            handle,
            ctypes.byref(created),
            ctypes.byref(exited),
            ctypes.byref(kernel),
            ctypes.byref(user),
        ):
            result["cpu_user_seconds"] = max(0.0, _filetime_to_int(user) / 1e7)
            result["cpu_system_seconds"] = max(0.0, _filetime_to_int(kernel) / 1e7)
        return result
    finally:
        try:
            k32.CloseHandle(handle)
        except OSError:
            pass


def _win_sample_tree(
    k32: Any,
    root_pid: int,
    stats: dict[int, dict[str, Any]],
    roots: set[int],
) -> tuple[float | None, int]:
    processes = _win_snapshot_processes(k32)
    if root_pid not in processes:
        return None, 0

    children: dict[int, list[int]] = {}
    for pid, (ppid, _name) in processes.items():
        children.setdefault(ppid, []).append(pid)

    tree: list[int] = []
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        tree.append(cur)
        stack.extend(children.get(cur, ()))

    total_mb = 0.0
    counted = 0
    for pid in tree:
        ppid, name = processes.get(pid, (0, ""))
        sample = _win_process_sample(k32, pid)
        if sample is None:
            continue
        counted += 1
        total_mb += sample.get("working_set_mb", 0.0)
        role = "root" if pid in roots else "worker"
        _update_worker(
            stats,
            roots,
            pid=pid,
            parent_pid=ppid,
            name=name,
            role=role,
            peak_working_set_mb=max(
                sample.get("peak_working_set_mb", 0.0),
                sample.get("working_set_mb", 0.0),
            ),
            cpu_user_seconds=sample.get("cpu_user_seconds"),
            cpu_system_seconds=sample.get("cpu_system_seconds"),
        )
    if counted == 0:
        return None, 0
    return total_mb, counted


def _win_kill_tree(k32: Any, job_handle: int | None, proc: Any) -> None:
    terminated = False
    if job_handle is not None:
        try:
            terminated = bool(k32.TerminateJobObject(job_handle, 1))
        except OSError:
            terminated = False
    if not terminated:
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            proc.kill()
        except OSError:
            pass


def _run_windows(
    commands: list[list[str]],
    cwd: str,
    interval: float,
    timeout: float | None,
) -> dict[str, Any]:
    k32 = _win_configure_api()
    job_handle: int | None = None
    try:
        job_handle = _win_create_job(k32)
    except OSError:
        job_handle = None

    stats: dict[int, dict[str, Any]] = {}
    roots: set[int] = set()
    samples: list[float] = []
    max_concurrent = 0
    command_records: list[dict[str, Any]] = []
    output_tail: str | None = None
    timed_out_any = False
    assigned_count = 0
    all_assigned = False
    overall_start = time.monotonic()

    try:
        for cmd in commands:
            if not cmd:
                continue
            cmd_start = time.monotonic()
            timed_out = False
            exit_code = -1
            with tempfile.TemporaryFile() as out:
                proc = subprocess.Popen(
                    cmd,
                    cwd=cwd,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                )
                root_pid = proc.pid
                roots.add(root_pid)
                if _win_assign_job(k32, job_handle, proc):
                    assigned_count += 1
                deadline = cmd_start + timeout if timeout is not None else None
                while True:
                    total_mb, counted = _win_sample_tree(k32, root_pid, stats, roots)
                    if total_mb is not None:
                        samples.append(total_mb)
                        if counted > max_concurrent:
                            max_concurrent = counted
                    code = proc.poll()
                    if code is not None:
                        break
                    if deadline is not None and time.monotonic() >= deadline:
                        timed_out = True
                        timed_out_any = True
                        _win_kill_tree(k32, job_handle, proc)
                        break
                    time.sleep(interval)
                returncode = proc.wait()
                cmd_end = time.monotonic()
                if timed_out:
                    exit_code = -1
                else:
                    exit_code = returncode if returncode is not None else -1
                if exit_code != 0 and output_tail is None:
                    output_tail = _read_output_tail(out)
            command_records.append(
                {
                    "argv": cmd,
                    "exit_code": exit_code,
                    "wall_seconds": round(cmd_end - cmd_start, 3),
                    "timed_out": timed_out,
                }
            )
            if exit_code != 0:
                break

        wall_seconds = time.monotonic() - overall_start
        all_assigned = assigned_count == len(command_records) and bool(command_records)
        job_metrics: dict[str, Any] = {
            "peak_commit_mb": None,
            "cpu_user_seconds": None,
            "cpu_system_seconds": None,
            "total_processes": None,
            "active_processes": None,
        }
        if job_handle is not None:
            try:
                job_metrics = _win_query_job(k32, job_handle)
            except OSError:
                pass
    finally:
        if job_handle is not None:
            try:
                k32.CloseHandle(job_handle)
            except OSError:
                pass

    cpu_user: float | None = None
    cpu_system: float | None = None
    cpu_source: str | None = None
    if all_assigned and job_metrics["cpu_user_seconds"] is not None:
        cpu_user = job_metrics["cpu_user_seconds"]
        cpu_system = job_metrics["cpu_system_seconds"]
        cpu_source = "win32_job"
    elif stats:
        observed_user = sum(st.get("cpu_user_seconds") or 0.0 for st in stats.values())
        observed_sys = sum(st.get("cpu_system_seconds") or 0.0 for st in stats.values())
        if observed_user > 0 or observed_sys > 0:
            cpu_user = round(observed_user, 3)
            cpu_system = round(observed_sys, 3)
            cpu_source = "win32_process_sampled"

    last_exit = command_records[-1]["exit_code"] if command_records else -1
    return _build_result(
        wall_seconds=wall_seconds,
        cpu_user=cpu_user,
        cpu_system=cpu_system,
        cpu_source=cpu_source,
        peak_working_set=(
            max(samples) if samples else None
        ),
        average_working_set=(
            sum(samples) / len(samples) if samples else None
        ),
        peak_commit_mb=job_metrics["peak_commit_mb"] if all_assigned else None,
        max_concurrent=max_concurrent,
        stats=stats,
        command_records=command_records,
        exit_code=last_exit,
        timed_out=timed_out_any,
        output_tail=output_tail,
        memory_source=(
            "win32_job+working_set"
            if (all_assigned and job_metrics["peak_commit_mb"] is not None)
            else "win32_working_set"
        ),
        total_processes=job_metrics["total_processes"] if all_assigned else None,
    )


# ---------------------------------------------------------------------------
# POSIX (Linux / macOS) implementation
# ---------------------------------------------------------------------------


def _posix_process_tree(
    processes: dict[int, tuple[int, str, float | None, float | None, float | None]],
    root_pid: int,
) -> list[int] | None:
    if root_pid not in processes:
        return None
    children: dict[int, list[int]] = {}
    for pid, (ppid, _name, _rss, _u, _s) in processes.items():
        children.setdefault(ppid, []).append(pid)
    tree: list[int] = []
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        tree.append(cur)
        stack.extend(children.get(cur, ()))
    return tree


def _linux_snapshot() -> dict[int, tuple[int, str, float | None, float | None, float | None]]:
    """Return pid -> (ppid, name, rss_mb, cpu_user_s, cpu_system_s)."""
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        ticks = float(os.sysconf("SC_CLK_TCK"))
    except (AttributeError, OSError, ValueError):
        return {}
    entries: dict[int, tuple[int, str, float | None, float | None, float | None]] = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return {}
    for name in names:
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as fh:
                line = fh.read()
        except OSError:
            continue
        lparen = line.find("(")
        rparen = line.rfind(")")
        if lparen < 0 or rparen < 0:
            continue
        comm = line[lparen + 1 : rparen]
        rest = line[rparen + 2 :].split()
        if len(rest) < 22:
            continue
        try:
            ppid = int(rest[1])
            utime = int(rest[11])
            stime = int(rest[12])
            rss_pages = int(rest[21])
        except ValueError:
            continue
        entries[pid] = (
            ppid,
            comm,
            max(0, rss_pages) * page_size / _MIB,
            utime / ticks if ticks > 0 else None,
            stime / ticks if ticks > 0 else None,
        )
    return entries


def _macos_snapshot() -> dict[int, tuple[int, str, float | None, float | None, float | None]]:
    try:
        proc = subprocess.run(
            ["ps", "-axo", "pid=,ppid=,rss=,comm="],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if proc.returncode != 0:
        return {}
    entries: dict[int, tuple[int, str, float | None, float | None, float | None]] = {}
    for line in proc.stdout.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
            rss_kb = int(parts[2])
        except ValueError:
            continue
        comm = parts[3] if len(parts) > 3 else ""
        entries[pid] = (ppid, comm, rss_kb / 1024.0, None, None)
    return entries


def _posix_sample_tree(
    root_pid: int,
    stats: dict[int, dict[str, Any]],
    roots: set[int],
) -> tuple[float | None, int]:
    if sys.platform.startswith("linux"):
        snapshot = _linux_snapshot()
    elif sys.platform == "darwin":
        snapshot = _macos_snapshot()
    else:
        return None, 0
    tree = _posix_process_tree(snapshot, root_pid)
    if not tree:
        return None, 0
    total_mb = 0.0
    counted = 0
    for pid in tree:
        ppid, name, rss_mb, cpu_user, cpu_sys = snapshot[pid]
        if rss_mb is None:
            continue
        counted += 1
        total_mb += rss_mb
        _update_worker(
            stats,
            roots,
            pid=pid,
            parent_pid=ppid,
            name=os.path.basename(name) if name else "",
            role="root" if pid in roots else "worker",
            peak_working_set_mb=rss_mb,
            cpu_user_seconds=cpu_user,
            cpu_system_seconds=cpu_sys,
        )
    if counted == 0:
        return None, 0
    return total_mb, counted


def _run_posix(
    commands: list[list[str]],
    cwd: str,
    interval: float,
    timeout: float | None,
) -> dict[str, Any]:
    try:
        import resource
    except ImportError:
        resource = None  # type: ignore[assignment]

    stats: dict[int, dict[str, Any]] = {}
    roots: set[int] = set()
    samples: list[float] = []
    max_concurrent = 0
    command_records: list[dict[str, Any]] = []
    output_tail: str | None = None
    timed_out_any = False
    cpu_user_total = 0.0
    cpu_system_total = 0.0
    have_rusage = resource is not None
    overall_start = time.monotonic()

    for cmd in commands:
        if not cmd:
            continue
        cmd_start = time.monotonic()
        timed_out = False
        exit_code = -1
        with tempfile.TemporaryFile() as out:
            ru_before = (
                resource.getrusage(resource.RUSAGE_CHILDREN)
                if resource is not None
                else None
            )
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            root_pid = proc.pid
            roots.add(root_pid)
            deadline = cmd_start + timeout if timeout is not None else None
            while True:
                total_mb, counted = _posix_sample_tree(root_pid, stats, roots)
                if total_mb is not None:
                    samples.append(total_mb)
                    if counted > max_concurrent:
                        max_concurrent = counted
                code = proc.poll()
                if code is not None:
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    timed_out = True
                    timed_out_any = True
                    try:
                        os.killpg(os.getpgid(root_pid), signal.SIGKILL)
                    except OSError:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                    break
                time.sleep(interval)
            returncode = proc.wait()
            cmd_end = time.monotonic()
            ru_after = (
                resource.getrusage(resource.RUSAGE_CHILDREN)
                if resource is not None
                else None
            )
            if ru_before is not None and ru_after is not None:
                cpu_user_total += max(0.0, ru_after.ru_utime - ru_before.ru_utime)
                cpu_system_total += max(0.0, ru_after.ru_stime - ru_before.ru_stime)
            else:
                have_rusage = False
            if timed_out:
                exit_code = -1
            else:
                exit_code = returncode if returncode is not None else -1
            if exit_code != 0 and output_tail is None:
                output_tail = _read_output_tail(out)
        command_records.append(
            {
                "argv": cmd,
                "exit_code": exit_code,
                "wall_seconds": round(cmd_end - cmd_start, 3),
                "timed_out": timed_out,
            }
        )
        if exit_code != 0:
            break

    wall_seconds = time.monotonic() - overall_start
    cpu_user: float | None = None
    cpu_system: float | None = None
    cpu_source: str | None = None
    if have_rusage and resource is not None:
        cpu_user = round(cpu_user_total, 3)
        cpu_system = round(cpu_system_total, 3)
        cpu_source = "posix_rusage"
    elif stats:
        observed_user = sum(st.get("cpu_user_seconds") or 0.0 for st in stats.values())
        observed_sys = sum(st.get("cpu_system_seconds") or 0.0 for st in stats.values())
        if observed_user > 0 or observed_sys > 0:
            cpu_user = round(observed_user, 3)
            cpu_system = round(observed_sys, 3)
            cpu_source = "proc_sampled"

    last_exit = command_records[-1]["exit_code"] if command_records else -1
    return _build_result(
        wall_seconds=wall_seconds,
        cpu_user=cpu_user,
        cpu_system=cpu_system,
        cpu_source=cpu_source,
        peak_working_set=(max(samples) if samples else None),
        average_working_set=(sum(samples) / len(samples) if samples else None),
        peak_commit_mb=None,
        max_concurrent=max_concurrent,
        stats=stats,
        command_records=command_records,
        exit_code=last_exit,
        timed_out=timed_out_any,
        output_tail=output_tail,
        memory_source="linux_proc" if sys.platform.startswith("linux") else "macos_ps",
        total_processes=len(stats),
    )


# ---------------------------------------------------------------------------
# Result assembly and CLI
# ---------------------------------------------------------------------------


def _build_result(
    *,
    wall_seconds: float,
    cpu_user: float | None,
    cpu_system: float | None,
    cpu_source: str | None,
    peak_working_set: float | None,
    average_working_set: float | None,
    peak_commit_mb: float | None,
    max_concurrent: int,
    stats: dict[int, dict[str, Any]],
    command_records: list[dict[str, Any]],
    exit_code: int,
    timed_out: bool,
    output_tail: str | None,
    memory_source: str,
    total_processes: int | None,
) -> dict[str, Any]:
    logical_cpus = _logical_cpu_count()
    cpu_total: float | None = None
    if cpu_user is not None or cpu_system is not None:
        cpu_total = round((cpu_user or 0.0) + (cpu_system or 0.0), 3)
    avg_cpu_percent: float | None = None
    avg_cpu_machine_percent: float | None = None
    cores_used: float | None = None
    if cpu_total is not None and wall_seconds > 0:
        cores_used = round(cpu_total / wall_seconds, 2)
        avg_cpu_percent = round(100.0 * cpu_total / wall_seconds, 1)
        avg_cpu_machine_percent = round(
            100.0 * cpu_total / wall_seconds / max(1, logical_cpus), 1
        )
    workers = sorted(
        stats.values(),
        key=lambda item: (
            0 if item.get("role") == "root" else 1,
            -float(item.get("peak_working_set_mb") or 0.0),
            int(item.get("pid") or 0),
        ),
    )
    return {
        "platform": sys.platform,
        "logical_cpus": logical_cpus,
        "wall_seconds": round(wall_seconds, 3),
        "exit_code": exit_code,
        "timed_out": timed_out,
        "cpu_user_seconds": round(cpu_user, 3) if cpu_user is not None else None,
        "cpu_system_seconds": round(cpu_system, 3) if cpu_system is not None else None,
        "cpu_total_seconds": cpu_total,
        "cores_used": cores_used,
        "avg_cpu_percent": avg_cpu_percent,
        "avg_cpu_machine_percent": avg_cpu_machine_percent,
        "cpu_source": cpu_source,
        "peak_working_set_mb": (
            round(peak_working_set, 2) if peak_working_set is not None else None
        ),
        "average_working_set_mb": (
            round(average_working_set, 2)
            if average_working_set is not None
            else None
        ),
        "peak_commit_mb": round(peak_commit_mb, 2) if peak_commit_mb is not None else None,
        "memory_source": memory_source,
        "max_concurrent_processes": max_concurrent,
        "total_processes": total_processes,
        "unique_processes": len(stats),
        "commands": command_records,
        "workers": workers,
        "output_tail": output_tail,
    }


def _split_commands(tokens: list[str]) -> list[list[str]]:
    commands: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        if token == "--then":
            if current:
                commands.append(current)
            current = []
        else:
            current.append(token)
    if current:
        commands.append(current)
    return commands


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw_args:
        sep = raw_args.index("--")
        option_args = raw_args[:sep]
        command_tokens = raw_args[sep + 1 :]
    else:
        option_args = raw_args
        command_tokens = []

    parser = argparse.ArgumentParser(
        prog="bench_telemetry.py",
        description="Run a command and report process-tree CPU and memory metrics as JSON.",
    )
    parser.add_argument("--cwd", default=".", help="Working directory for the command(s).")
    parser.add_argument(
        "--interval",
        type=float,
        default=0.05,
        help="Process-tree sampling interval in seconds (default: 0.05).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Per-command timeout in seconds (default: none).",
    )
    parser.add_argument("--label", default="", help="Optional label echoed in the JSON result.")
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to also write the JSON result to.",
    )
    opts = parser.parse_args(option_args)

    commands = _split_commands(command_tokens)
    if not commands:
        parser.error("expected a command after '--'")

    interval = max(0.01, float(opts.interval))
    if sys.platform == "win32":
        result = _run_windows(commands, opts.cwd, interval, opts.timeout)
    else:
        result = _run_posix(commands, opts.cwd, interval, opts.timeout)
    if opts.label:
        result["label"] = opts.label

    payload = json.dumps(result, separators=(",", ":"))
    if opts.json_out:
        with open(opts.json_out, "w", encoding="utf-8") as fh:
            fh.write(payload + "\n")
    sys.stdout.write(payload + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
