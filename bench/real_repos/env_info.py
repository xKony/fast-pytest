"""Cross-platform host, CPU, memory, and power-plan telemetry (desktop & laptop)."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import datetime as dt
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

# Standard Windows 10/11 effective power-mode overlay GUIDs.
_WIN_OVERLAY_GUIDS: dict[str, str] = {
    "961cc777-2547-4f9d-8174-7d86181b8a7a": "Best Power Efficiency",
    "00000000-0000-0000-0000-000000000000": "Balanced",
    "3af9b8d9-7c97-431d-ad78-34a8bfea439f": "Better Performance",
    "ded574b5-45a0-4f42-8737-46345c09c238": "Best Performance",
}

_WIN_SCHEME_RE = re.compile(
    r"GUID:\s*([0-9a-fA-F-]+)\s*\(([^)]+)\)"
)


class _WinSystemPowerStatus(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", wintypes.DWORD),
        ("BatteryFullLifeTime", wintypes.DWORD),
    ]


class _WinMemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _WinFileTime(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", wintypes.DWORD),
        ("dwHighDateTime", wintypes.DWORD),
    ]


class _WinJobBasicAccountingInfo(ctypes.Structure):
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


class _WinJobBasicLimitInfo(ctypes.Structure):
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


class _WinIoCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _WinJobExtendedLimitInfo(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _WinJobBasicLimitInfo),
        ("IoInfo", _WinIoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _WinProcessMemoryCounters(ctypes.Structure):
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


_JOB_OBJECT_BASIC_ACCOUNTING_INFO = 1
_JOB_OBJECT_EXTENDED_LIMIT_INFO = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000


class _WinGuid(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_ulong),
        ("Data2", ctypes.c_ushort),
        ("Data3", ctypes.c_ushort),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    def to_str(self) -> str:
        tail = bytes(self.Data4)
        return str(
            uuid.UUID(
                fields=(
                    self.Data1,
                    self.Data2,
                    self.Data3,
                    tail[0],
                    tail[1],
                    int.from_bytes(tail[2:], "big"),
                )
            )
        ).lower()


def _run_text(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _read_first_line(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.readline().strip()
    except OSError:
        return None


def _win_filetime_to_int(ft: _WinFileTime) -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


def _sample_cpu_counters() -> tuple[int, int] | None:
    """Return (idle, total) cumulative OS CPU ticks, or None if unavailable."""
    if sys.platform == "win32":
        idle = _WinFileTime()
        kernel = _WinFileTime()
        user = _WinFileTime()
        ok = ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
        )
        if not ok:
            return None
        idle_val = _win_filetime_to_int(idle)
        # On Windows, kernel time includes idle time.
        total_val = _win_filetime_to_int(kernel) + _win_filetime_to_int(user)
        return idle_val, total_val

    if sys.platform.startswith("linux"):
        line = _read_first_line("/proc/stat")
        if not line or not line.startswith("cpu "):
            return None
        parts = line.split()[1:]
        try:
            nums = [int(p) for p in parts]
        except ValueError:
            return None
        if len(nums) < 4:
            return None
        idle_val = nums[3] + (nums[4] if len(nums) > 4 else 0)
        total_val = sum(nums)
        return idle_val, total_val

    return None


class CpuSampler:
    """Sample system-wide CPU utilization while running a benchmark step."""

    def __init__(self, interval_secs: float = 0.25) -> None:
        self._interval = interval_secs
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[float] = []
        self._lock = threading.Lock()
        self._power_before: dict[str, Any] = {}
        self._power_after: dict[str, Any] = {}

    def __enter__(self) -> "CpuSampler":
        self._power_before = capture_power_info()
        self._stop.clear()
        self._samples = []
        if _sample_cpu_counters() is not None:
            self._thread = threading.Thread(
                target=self._loop, name="cpu-sampler", daemon=True
            )
            self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._power_after = capture_power_info()

    def _loop(self) -> None:
        prev = _sample_cpu_counters()
        if prev is None:
            return
        while not self._stop.wait(self._interval):
            cur = _sample_cpu_counters()
            if cur is None:
                continue
            d_idle = cur[0] - prev[0]
            d_total = cur[1] - prev[1]
            prev = cur
            if d_total > 0:
                busy_pct = max(0.0, min(100.0, 100.0 * (d_total - d_idle) / d_total))
                with self._lock:
                    self._samples.append(round(busy_pct, 1))

    @property
    def summary(self) -> dict[str, Any]:
        with self._lock:
            samples = list(self._samples)
        avg_pct = round(sum(samples) / len(samples), 1) if samples else None
        peak_pct = round(max(samples), 1) if samples else None
        if samples:
            ordered = sorted(samples)
            mid = len(ordered) // 2
            med_pct = (
                round(ordered[mid], 1)
                if len(ordered) % 2 == 1
                else round((ordered[mid - 1] + ordered[mid]) / 2.0, 1)
            )
        else:
            med_pct = None
        # Keep JSON compact on very long runs while preserving the curve shape.
        if len(samples) > 120:
            step = len(samples) / 120.0
            stored_samples = [samples[int(i * step)] for i in range(120)]
        else:
            stored_samples = samples
        changed = _power_state_changed(self._power_before, self._power_after)
        return {
            "cpu_avg_pct": avg_pct,
            "cpu_median_pct": med_pct,
            "cpu_peak_pct": peak_pct,
            "cpu_sample_count": len(samples),
            "cpu_samples": stored_samples,
            "power_before": self._power_before,
            "power_after": self._power_after,
            "power_changed": changed,
        }


def _power_state_changed(before: dict[str, Any], after: dict[str, Any]) -> bool:
    keys = ("ac_online", "plan_name", "overlay_mode", "battery_saver")
    return any(before.get(k) != after.get(k) for k in keys)


_MIB = 1024.0 * 1024.0


def _win_configure_job_api() -> Any:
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
    k32.GetProcessTimes.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_WinFileTime),
        ctypes.POINTER(_WinFileTime),
        ctypes.POINTER(_WinFileTime),
        ctypes.POINTER(_WinFileTime),
    ]
    k32.GetProcessTimes.restype = wintypes.BOOL
    k32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_WinProcessMemoryCounters),
        wintypes.DWORD,
    ]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    return k32


def _win_query_job_metrics(k32: Any, job_handle: int) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "peak_ram_mb": None,
        "proc_cpu_seconds": None,
        "proc_user_seconds": None,
        "proc_kernel_seconds": None,
        "proc_metrics_source": None,
    }
    ext = _WinJobExtendedLimitInfo()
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
            metrics["peak_ram_mb"] = round(peak_bytes / _MIB, 1)
            metrics["proc_metrics_source"] = "win32_job"

    acct = _WinJobBasicAccountingInfo()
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
        metrics["proc_user_seconds"] = round(user_s, 3)
        metrics["proc_kernel_seconds"] = round(kernel_s, 3)
        metrics["proc_cpu_seconds"] = round(user_s + kernel_s, 3)
        metrics["proc_metrics_source"] = "win32_job"

    return metrics


def _win_query_process_metrics(k32: Any, proc_handle: int) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "peak_ram_mb": None,
        "proc_cpu_seconds": None,
        "proc_user_seconds": None,
        "proc_kernel_seconds": None,
        "proc_metrics_source": None,
    }
    pmc = _WinProcessMemoryCounters()
    pmc.cb = ctypes.sizeof(pmc)
    if k32.K32GetProcessMemoryInfo(proc_handle, ctypes.byref(pmc), pmc.cb):
        peak_bytes = max(int(pmc.PeakPagefileUsage), int(pmc.PeakWorkingSetSize))
        if peak_bytes > 0:
            metrics["peak_ram_mb"] = round(peak_bytes / _MIB, 1)
            metrics["proc_metrics_source"] = "win32_process"

    created = _WinFileTime()
    exited = _WinFileTime()
    kernel = _WinFileTime()
    user = _WinFileTime()
    if k32.GetProcessTimes(
        proc_handle,
        ctypes.byref(created),
        ctypes.byref(exited),
        ctypes.byref(kernel),
        ctypes.byref(user),
    ):
        user_s = max(0.0, _win_filetime_to_int(user) / 1e7)
        kernel_s = max(0.0, _win_filetime_to_int(kernel) / 1e7)
        metrics["proc_user_seconds"] = round(user_s, 3)
        metrics["proc_kernel_seconds"] = round(kernel_s, 3)
        metrics["proc_cpu_seconds"] = round(user_s + kernel_s, 3)
        metrics["proc_metrics_source"] = "win32_process"

    return metrics


def _sample_linux_tree_rss_mb(root_pid: int) -> float | None:
    """Sum VmRSS (in MiB) for root_pid and all current descendants via /proc."""
    children: dict[int, list[int]] = {}
    alive: set[int] = set()
    try:
        entries = os.listdir("/proc")
    except OSError:
        return None
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        stat_line = _read_first_line(f"/proc/{pid}/stat")
        if not stat_line:
            continue
        rparen = stat_line.rfind(")")
        if rparen < 0:
            continue
        rest = stat_line[rparen + 2 :].split()
        if len(rest) < 2:
            continue
        try:
            ppid = int(rest[1])
        except ValueError:
            continue
        alive.add(pid)
        children.setdefault(ppid, []).append(pid)

    if root_pid not in alive:
        return None

    tree_pids: list[int] = []
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        tree_pids.append(cur)
        stack.extend(children.get(cur, ()))

    total_kb = 0
    for pid in tree_pids:
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            total_kb += int(parts[1])
                        break
        except OSError:
            continue
    return round(total_kb / 1024.0, 1) if total_kb > 0 else None


def _sample_macos_tree_rss_mb(root_pid: int) -> float | None:
    """Sum RSS (in MiB) for root_pid and all current descendants via ps."""
    out = _run_text(["ps", "-axo", "pid=,ppid=,rss="], timeout=2.0)
    if not out:
        return None
    children: dict[int, list[int]] = {}
    rss_kb: dict[int, int] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
            kb = int(parts[2])
        except ValueError:
            continue
        rss_kb[pid] = kb
        children.setdefault(ppid, []).append(pid)

    if root_pid not in rss_kb:
        return None

    total_kb = 0
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        total_kb += rss_kb.get(cur, 0)
        stack.extend(children.get(cur, ()))
    return round(total_kb / 1024.0, 1) if total_kb > 0 else None


class _PosixTreeRamSampler:
    """Background sampler for aggregate process-tree RSS on Linux/macOS."""

    def __init__(self, root_pid: int, interval_secs: float = 0.1) -> None:
        self._root_pid = root_pid
        self._interval = interval_secs
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak_mb: float | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        if not (sys.platform.startswith("linux") or sys.platform == "darwin"):
            return
        self._thread = threading.Thread(
            target=self._loop, name="ram-tree-sampler", daemon=True
        )
        self._thread.start()

    def stop(self) -> float | None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._lock:
            return self._peak_mb

    def _sample_once(self) -> float | None:
        if sys.platform.startswith("linux"):
            return _sample_linux_tree_rss_mb(self._root_pid)
        if sys.platform == "darwin":
            return _sample_macos_tree_rss_mb(self._root_pid)
        return None

    def _loop(self) -> None:
        while True:
            val = self._sample_once()
            if val is not None:
                with self._lock:
                    if self._peak_mb is None or val > self._peak_mb:
                        self._peak_mb = val
            if self._stop.wait(self._interval):
                break


def _collect_tree_pids(root_pid: int, children_by_ppid: dict[int, list[int]]) -> set[int]:
    tree: set[int] = set()
    stack = [root_pid]
    while stack:
        cur = stack.pop()
        if cur in tree:
            continue
        tree.add(cur)
        stack.extend(children_by_ppid.get(cur, ()))
    return tree


def _win_snapshot_toolhelp() -> list[tuple[int, int, str]]:
    """List (pid, ppid, exe_name) via Win32 ToolHelp32 without spawning PowerShell/WMI."""
    th32cs_snapprocess = 0x00000002
    invalid_handle = ctypes.c_void_p(-1).value
    max_path = 260

    class _ProcessEntry32W(ctypes.Structure):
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
            ("szExeFile", wintypes.WCHAR * max_path),
        ]

    k32 = ctypes.windll.kernel32
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    k32.Process32FirstW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessEntry32W)]
    k32.Process32FirstW.restype = wintypes.BOOL
    k32.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessEntry32W)]
    k32.Process32NextW.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = wintypes.BOOL

    snap = k32.CreateToolhelp32Snapshot(th32cs_snapprocess, 0)
    if not snap or snap == invalid_handle:
        return []
    entries: list[tuple[int, int, str]] = []
    try:
        entry = _ProcessEntry32W()
        entry.dwSize = ctypes.sizeof(_ProcessEntry32W)
        ok = k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            entries.append((int(entry.th32ProcessID), int(entry.th32ParentProcessID), entry.szExeFile))
            ok = k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snap)
    return entries


def _win_best_effort_cmdlines(pids: set[int], timeout: float) -> dict[int, str]:
    if not pids:
        return {}
    pid_filter = " OR ".join(f"ProcessId={pid}" for pid in sorted(pids))
    try:
        raw = _run_text(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                (
                    f"Get-CimInstance Win32_Process -Filter '{pid_filter}' | "
                    "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
                ),
            ],
            timeout=timeout,
        )
    except UnicodeError:
        return {}
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}
    rows = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
    out: dict[int, str] = {}
    for row in rows:
        try:
            pid = int(row.get("ProcessId"))
        except (TypeError, ValueError):
            continue
        cmd = row.get("CommandLine")
        if isinstance(cmd, str) and cmd:
            out[pid] = cmd
    return out


def capture_process_tree_snapshot(root_pid: int, timeout: float = 5.0) -> str:
    """Return a human-readable snapshot of ``root_pid`` and its live descendants."""
    if sys.platform == "win32":
        entries = _win_snapshot_toolhelp()
        if not entries:
            return f"failed to snapshot Windows process tree for root PID {root_pid}\n"
        children: dict[int, list[int]] = {}
        by_pid: dict[int, tuple[int, str]] = {}
        for pid, ppid, name in entries:
            by_pid[pid] = (ppid, name)
            children.setdefault(ppid, []).append(pid)
        tree_pids = _collect_tree_pids(root_pid, children)
        cmdlines = _win_best_effort_cmdlines(tree_pids, timeout=timeout)
        lines = [f"root_pid={root_pid} matched={len(tree_pids)}"]
        for pid in sorted(tree_pids):
            meta = by_pid.get(pid)
            if meta is None:
                continue
            ppid, name = meta
            cmd = cmdlines.get(pid, "")
            suffix = f" cmd={cmd}" if cmd else ""
            lines.append(f"pid={pid} ppid={ppid} name={name}{suffix}")
        return "\n".join(lines) + "\n"

    raw = _run_text(["ps", "-axo", "pid,ppid,stat,args"], timeout=timeout)
    if not raw:
        return f"failed to snapshot POSIX process tree for root PID {root_pid}\n"
    children = {}
    by_pid_text: dict[int, str] = {}
    for line in raw.splitlines()[1:]:
        parts = line.strip().split(None, 3)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
        except ValueError:
            continue
        children.setdefault(ppid, []).append(pid)
        by_pid_text[pid] = line.strip()
    tree_pids = sorted(_collect_tree_pids(root_pid, children))
    lines = [f"root_pid={root_pid} matched={len(tree_pids)}"]
    for pid in tree_pids:
        if pid in by_pid_text:
            lines.append(by_pid_text[pid])
    return "\n".join(lines) + "\n"


def run_monitored_subprocess(
    cmd: list[str],
    *,
    cwd: Path | str,
    env: dict[str, str] | None = None,
    timeout_secs: float | None = None,
    on_timeout: Callable[[int], None] | None = None,
) -> tuple[int, str, str, bool, dict[str, Any]]:
    """Run a command and capture process-tree peak RAM (MiB) and CPU time (seconds).

    Returns ``(exit_code, stdout, stderr, timed_out, proc_metrics)``.
    """
    metrics: dict[str, Any] = {
        "peak_ram_mb": None,
        "proc_cpu_seconds": None,
        "proc_user_seconds": None,
        "proc_kernel_seconds": None,
        "proc_metrics_source": None,
    }

    if sys.platform == "win32":
        k32 = _win_configure_job_api()
        job_handle: int | None = None
        assigned_to_job = False
        try:
            raw_job = k32.CreateJobObjectW(None, None)
            if raw_job:
                job_handle = int(raw_job)
                lim = _WinJobExtendedLimitInfo()
                lim.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                k32.SetInformationJobObject(
                    job_handle,
                    _JOB_OBJECT_EXTENDED_LIMIT_INFO,
                    ctypes.byref(lim),
                    ctypes.sizeof(lim),
                )
        except OSError:
            job_handle = None

        timed_out = False
        stdout = ""
        stderr = ""
        exit_code = -1
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            proc_handle = int(proc._handle)  # type: ignore[attr-defined]
            if job_handle is not None:
                try:
                    assigned_to_job = bool(
                        k32.AssignProcessToJobObject(job_handle, proc_handle)
                    )
                except OSError:
                    assigned_to_job = False

            try:
                stdout, stderr = proc.communicate(timeout=timeout_secs)
                exit_code = proc.returncode if proc.returncode is not None else -1
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                exit_code = -1
                if on_timeout is not None:
                    try:
                        on_timeout(proc.pid)
                    except Exception:
                        pass
                terminated_tree = False
                if assigned_to_job and job_handle is not None:
                    try:
                        terminated_tree = bool(k32.TerminateJobObject(job_handle, 1))
                    except OSError:
                        terminated_tree = False
                if not terminated_tree:
                    proc.kill()
                out_rem, err_rem = proc.communicate()
                stdout = (
                    (exc.stdout if isinstance(exc.stdout, str) else "") + (out_rem or "")
                )
                stderr = (
                    (exc.stderr if isinstance(exc.stderr, str) else "") + (err_rem or "")
                )

            if assigned_to_job and job_handle is not None:
                metrics = _win_query_job_metrics(k32, job_handle)
            if metrics.get("peak_ram_mb") is None or metrics.get("proc_cpu_seconds") is None:
                fallback = _win_query_process_metrics(k32, proc_handle)
                for key, val in fallback.items():
                    if metrics.get(key) is None and val is not None:
                        metrics[key] = val
        finally:
            if job_handle is not None:
                try:
                    k32.CloseHandle(job_handle)
                except OSError:
                    pass

        return exit_code, stdout, stderr, timed_out, metrics

    # POSIX (Linux / macOS)
    ru_before = None
    try:
        import resource

        ru_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    except (ImportError, OSError):
        ru_before = None

    timed_out = False
    stdout = ""
    stderr = ""
    exit_code = -1
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    ram_sampler = _PosixTreeRamSampler(proc.pid, interval_secs=0.1)
    ram_sampler.start()
    try:
        stdout, stderr = proc.communicate(timeout=timeout_secs)
        exit_code = proc.returncode if proc.returncode is not None else -1
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code = -1
        if on_timeout is not None:
            try:
                on_timeout(proc.pid)
            except Exception:
                pass
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            proc.kill()
        out_rem, err_rem = proc.communicate()
        stdout = (exc.stdout if isinstance(exc.stdout, str) else "") + (out_rem or "")
        stderr = (exc.stderr if isinstance(exc.stderr, str) else "") + (err_rem or "")
    finally:
        peak_ram = ram_sampler.stop()

    if peak_ram is not None:
        metrics["peak_ram_mb"] = peak_ram
        metrics["proc_metrics_source"] = (
            "linux_proc" if sys.platform.startswith("linux") else "macos_ps"
        )

    if ru_before is not None:
        try:
            import resource

            ru_after = resource.getrusage(resource.RUSAGE_CHILDREN)
            user_s = max(0.0, ru_after.ru_utime - ru_before.ru_utime)
            kernel_s = max(0.0, ru_after.ru_stime - ru_before.ru_stime)
            metrics["proc_user_seconds"] = round(user_s, 3)
            metrics["proc_kernel_seconds"] = round(kernel_s, 3)
            metrics["proc_cpu_seconds"] = round(user_s + kernel_s, 3)
            if metrics["proc_metrics_source"] is None:
                metrics["proc_metrics_source"] = "posix_rusage"
        except (ImportError, OSError):
            pass

    return exit_code, stdout, stderr, timed_out, metrics


def _capture_windows_power() -> dict[str, Any]:
    info: dict[str, Any] = {
        "has_battery": None,
        "ac_online": None,
        "source": "Unknown",
        "battery_percent": None,
        "battery_saver": None,
        "plan_name": None,
        "plan_guid": None,
        "overlay_mode": None,
        "overlay_guid": None,
        "warnings": [],
    }

    status = _WinSystemPowerStatus()
    if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        # BatteryFlag 128 = no system battery (desktop PC); 255 = unknown.
        if status.BatteryFlag == 128:
            info["has_battery"] = False
        elif status.BatteryFlag != 255:
            info["has_battery"] = True

        if status.ACLineStatus == 1:
            info["ac_online"] = True
            info["source"] = "AC"
        elif status.ACLineStatus == 0:
            info["ac_online"] = False
            info["source"] = "Battery"
        elif info["has_battery"] is False:
            info["ac_online"] = True
            info["source"] = "AC"

        if info["has_battery"] is not False and status.BatteryLifePercent <= 100:
            info["battery_percent"] = int(status.BatteryLifePercent)
        if info["has_battery"] is not False:
            info["battery_saver"] = bool(status.SystemStatusFlag & 1)

    scheme_out = _run_text(["powercfg", "/getactivescheme"])
    if scheme_out:
        match = _WIN_SCHEME_RE.search(scheme_out)
        if match:
            info["plan_guid"] = match.group(1).lower()
            info["plan_name"] = match.group(2).strip()
        else:
            info["plan_name"] = scheme_out

    try:
        powrprof = ctypes.windll.powrprof
        for fn_name in ("PowerGetActualOverlayScheme", "PowerGetEffectiveOverlayScheme"):
            fn = getattr(powrprof, fn_name, None)
            if fn is None:
                continue
            guid = _WinGuid()
            rc = fn(ctypes.byref(guid))
            if rc == 0:
                guid_str = guid.to_str()
                info["overlay_guid"] = guid_str
                info["overlay_mode"] = _WIN_OVERLAY_GUIDS.get(guid_str, f"Custom ({guid_str})")
                break
    except OSError:
        pass

    return info


def _capture_linux_power() -> dict[str, Any]:
    info: dict[str, Any] = {
        "has_battery": None,
        "ac_online": None,
        "source": "Unknown",
        "battery_percent": None,
        "battery_saver": None,
        "plan_name": None,
        "plan_guid": None,
        "overlay_mode": None,
        "overlay_guid": None,
        "warnings": [],
    }

    saw_battery = False
    ps_root = "/sys/class/power_supply"
    if os.path.isdir(ps_root):
        try:
            entries = sorted(os.listdir(ps_root))
        except OSError:
            entries = []
        for name in entries:
            base = os.path.join(ps_root, name)
            ps_type = (_read_first_line(os.path.join(base, "type")) or "").lower()
            if ps_type == "mains":
                online = _read_first_line(os.path.join(base, "online"))
                if online == "1":
                    info["ac_online"] = True
                    info["source"] = "AC"
                elif online == "0" and info["ac_online"] is None:
                    info["ac_online"] = False
                    info["source"] = "Battery"
            elif ps_type == "battery":
                saw_battery = True
                if info["battery_percent"] is None:
                    cap = _read_first_line(os.path.join(base, "capacity"))
                    if cap and cap.isdigit():
                        info["battery_percent"] = int(cap)
        if entries:
            info["has_battery"] = saw_battery
            if not saw_battery and info["ac_online"] is None:
                info["ac_online"] = True
                info["source"] = "AC"

    gov = _read_first_line("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if gov:
        info["plan_name"] = gov
    epp = _read_first_line(
        "/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference"
    )
    if epp:
        info["overlay_mode"] = epp
    ppd = _read_first_line("/sys/firmware/acpi/platform_profile")
    if ppd and not info["overlay_mode"]:
        info["overlay_mode"] = ppd

    return info


def _capture_macos_power() -> dict[str, Any]:
    info: dict[str, Any] = {
        "has_battery": None,
        "ac_online": None,
        "source": "Unknown",
        "battery_percent": None,
        "battery_saver": None,
        "plan_name": None,
        "plan_guid": None,
        "overlay_mode": None,
        "overlay_guid": None,
        "warnings": [],
    }

    batt = _run_text(["pmset", "-g", "batt"])
    if batt:
        has_batt = "InternalBattery" in batt
        info["has_battery"] = has_batt
        if "AC Power" in batt or not has_batt:
            info["ac_online"] = True
            info["source"] = "AC"
        elif "Battery Power" in batt:
            info["ac_online"] = False
            info["source"] = "Battery"
        if has_batt:
            pct = re.search(r"(\d+)%", batt)
            if pct:
                info["battery_percent"] = int(pct.group(1))

    pm = _run_text(["pmset", "-g"])
    if pm:
        lp = re.search(r"lowpowermode\s+(\d+)", pm, re.IGNORECASE)
        if lp:
            enabled = lp.group(1) == "1"
            info["battery_saver"] = enabled
            info["plan_name"] = "Low Power Mode" if enabled else "Normal"

    return info


def _append_power_warnings(info: dict[str, Any]) -> None:
    warnings: list[str] = []
    if info.get("ac_online") is False:
        pct = info.get("battery_percent")
        suffix = f" ({pct}% remaining)" if pct is not None else ""
        warnings.append(
            f"Running on BATTERY{suffix} — CPU clocks may throttle and skew timings."
        )
    if info.get("battery_saver"):
        warnings.append("Battery Saver / Low Power Mode is ENABLED.")

    plan = (info.get("plan_name") or "").lower()
    if any(tok in plan for tok in ("power saver", "powersave", "low power")):
        warnings.append(f"Active power plan is '{info['plan_name']}'.")

    overlay = (info.get("overlay_mode") or "").lower()
    if any(tok in overlay for tok in ("efficiency", "battery", "power")):
        if "best performance" not in overlay and "better performance" not in overlay:
            warnings.append(
                f"Active OS power mode is '{info['overlay_mode']}' (not Performance)."
            )

    info["warnings"] = warnings


def capture_power_info() -> dict[str, Any]:
    """Capture AC/battery state, battery level, active power plan, and OS power mode."""
    if sys.platform == "win32":
        info = _capture_windows_power()
    elif sys.platform.startswith("linux"):
        info = _capture_linux_power()
    elif sys.platform == "darwin":
        info = _capture_macos_power()
    else:
        info = {
            "has_battery": None,
            "ac_online": None,
            "source": "Unknown",
            "battery_percent": None,
            "battery_saver": None,
            "plan_name": None,
            "plan_guid": None,
            "overlay_mode": None,
            "overlay_guid": None,
            "warnings": [],
        }
    _append_power_warnings(info)
    return info


def _windows_physical_cores() -> int | None:
    """Count physical processor cores using GetLogicalProcessorInformation."""
    try:
        k32 = ctypes.windll.kernel32
        buf_len = wintypes.DWORD(0)
        k32.GetLogicalProcessorInformation(None, ctypes.byref(buf_len))
        if buf_len.value == 0:
            return None
        buf = (ctypes.c_byte * buf_len.value)()
        if not k32.GetLogicalProcessorInformation(buf, ctypes.byref(buf_len)):
            return None

        # SYSTEM_LOGICAL_PROCESSOR_INFORMATION size: 32 bytes on 64-bit, 24 on 32-bit.
        struct_size = 32 if ctypes.sizeof(ctypes.c_void_p) == 8 else 24
        rel_offset = ctypes.sizeof(ctypes.c_void_p)
        count = buf_len.value // struct_size
        cores = 0
        raw = bytes(buf)
        for i in range(count):
            base = i * struct_size
            relationship = int.from_bytes(
                raw[base + rel_offset : base + rel_offset + 4], "little"
            )
            if relationship == 0:  # RelationProcessorCore
                cores += 1
        return cores or None
    except OSError:
        return None


def capture_cpu_info() -> dict[str, Any]:
    """Capture CPU model, logical/physical core counts, and nominal clock speed."""
    model: str | None = platform.processor() or None
    base_mhz: int | None = None
    physical_cores: int | None = None
    logical_cores = os.cpu_count()

    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(name, str) and name.strip():
                    model = name.strip()
                mhz, _ = winreg.QueryValueEx(key, "~MHz")
                if isinstance(mhz, int):
                    base_mhz = mhz
        except OSError:
            pass
        physical_cores = _windows_physical_cores()
    elif sys.platform.startswith("linux"):
        try:
            cores: set[tuple[str, str]] = set()
            phys_id = "0"
            core_id = "0"
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith("model name") and not model:
                        model = line.split(":", 1)[1].strip()
                    elif line.startswith("cpu MHz") and base_mhz is None:
                        try:
                            base_mhz = int(float(line.split(":", 1)[1].strip()))
                        except ValueError:
                            pass
                    elif line.startswith("physical id"):
                        phys_id = line.split(":", 1)[1].strip()
                    elif line.startswith("core id"):
                        core_id = line.split(":", 1)[1].strip()
                        cores.add((phys_id, core_id))
            if cores:
                physical_cores = len(cores)
        except OSError:
            pass
    elif sys.platform == "darwin":
        brand = _run_text(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            model = brand
        phys = _run_text(["sysctl", "-n", "hw.physicalcpu"])
        if phys and phys.isdigit():
            physical_cores = int(phys)

    return {
        "model": model or "Unknown",
        "logical_cores": logical_cores,
        "physical_cores": physical_cores,
        "base_mhz": base_mhz,
    }


def capture_memory_info() -> dict[str, Any]:
    """Capture total/available RAM and load percentage."""
    if sys.platform == "win32":
        mem = _WinMemoryStatusEx()
        mem.dwLength = ctypes.sizeof(mem)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            gib = 1024**3
            return {
                "total_gb": round(mem.ullTotalPhys / gib, 2),
                "available_gb": round(mem.ullAvailPhys / gib, 2),
                "load_percent": int(mem.dwMemoryLoad),
            }
    elif sys.platform.startswith("linux"):
        try:
            vals: dict[str, int] = {}
            with open("/proc/meminfo", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        vals[parts[0].rstrip(":")] = int(parts[1])
            total_kb = vals.get("MemTotal")
            avail_kb = vals.get("MemAvailable")
            if total_kb:
                gib_kb = 1024**2
                load_pct = (
                    int(round(100.0 * (total_kb - avail_kb) / total_kb))
                    if avail_kb is not None
                    else None
                )
                return {
                    "total_gb": round(total_kb / gib_kb, 2),
                    "available_gb": round(avail_kb / gib_kb, 2) if avail_kb is not None else None,
                    "load_percent": load_pct,
                }
        except OSError:
            pass
    elif sys.platform == "darwin":
        total = _run_text(["sysctl", "-n", "hw.memsize"])
        if total and total.isdigit():
            return {
                "total_gb": round(int(total) / (1024**3), 2),
                "available_gb": None,
                "load_percent": None,
            }

    return {"total_gb": None, "available_gb": None, "load_percent": None}


def sanitize_path_str(raw: str | None) -> str | None:
    """Replace the user's home directory and username with portable placeholders."""
    if not raw:
        return raw
    text = raw
    try:
        home = str(Path.home())
        if home and len(home) > 3:
            text = re.sub(re.escape(home), "~", text, flags=re.IGNORECASE)
            home_posix = home.replace("\\", "/")
            if home_posix != home:
                text = re.sub(re.escape(home_posix), "~", text, flags=re.IGNORECASE)
    except RuntimeError:
        pass
    return text


def redact_env_for_sharing(env: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of an env snapshot safe for pasting into public GitHub issues/PRs."""
    out = dict(env)
    out.pop("hostname", None)
    return out


def capture_env_snapshot() -> dict[str, Any]:
    """Capture a complete snapshot of machine, OS, CPU, RAM, and laptop power state."""
    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "os": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "arch": platform.machine(),
        "orchestrator_python": platform.python_version(),
        "has_uv": shutil.which("uv") is not None,
        "cpu": capture_cpu_info(),
        "memory": capture_memory_info(),
        "power": capture_power_info(),
    }


def format_env_summary(env: dict[str, Any]) -> str:
    """Render a compact multi-line human-readable summary of an environment snapshot."""
    cpu = env.get("cpu", {})
    mem = env.get("memory", {})
    pwr = env.get("power", {})

    cores_str = f"{cpu.get('logical_cores', '?')} logical"
    if cpu.get("physical_cores"):
        cores_str = f"{cpu['physical_cores']} physical / {cores_str}"
    mhz_str = f" (~{cpu['base_mhz']} MHz)" if cpu.get("base_mhz") else ""

    mem_str = "Unknown"
    if mem.get("total_gb") is not None:
        avail = (
            f" ({mem['available_gb']} GB free, {mem['load_percent']}% used)"
            if mem.get("available_gb") is not None
            else ""
        )
        mem_str = f"{mem['total_gb']} GB{avail}"

    if pwr.get("has_battery") is False:
        power_label = f"{pwr.get('source', 'AC')} (no battery)"
    else:
        batt_str = f" ({pwr['battery_percent']}%)" if pwr.get("battery_percent") is not None else ""
        saver_str = " [Battery Saver ON]" if pwr.get("battery_saver") else ""
        power_label = f"{pwr.get('source', 'Unknown')}{batt_str}{saver_str}"
    plan_str = pwr.get("plan_name") or "Unknown"
    if pwr.get("overlay_mode"):
        plan_str = f"{plan_str} / Mode: {pwr['overlay_mode']}"

    lines = [
        f"OS:     {env.get('os')} {env.get('os_release')} ({env.get('arch')})"
        + (f" | Host: {env['hostname']}" if env.get("hostname") else ""),
        f"CPU:    {cpu.get('model')} | {cores_str}{mhz_str}",
        f"RAM:    {mem_str}",
        f"Power:  {power_label} | Plan: {plan_str}",
    ]
    for warn in pwr.get("warnings") or []:
        lines.append(f"  [WARN] {warn}")
    return "\n".join(lines)
