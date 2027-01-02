# `bench/` benchmark scripts

All benchmark runners use the same shared telemetry helper so reported wall time,
memory, and CPU numbers are comparable across suites.

## Shared telemetry (`bench_telemetry.py`, `bench_common.ps1`)

`run_bench.ps1` and `run_excel_bench.ps1` both dot-source `bench_common.ps1`,
which calls `bench_telemetry.py` around each benchmark command. Both are
Python/PowerShell standard library only (no third-party packages).

Each step reports:

- **Wall time** — monotonic wall-clock seconds for the whole step. For a step
  built from multiple commands (e.g. `pytest-xdist` parallel pass + serial
  pass),
  the commands run sequentially and are measured as one combined step.
- **Peak / Avg RAM** — summed memory across the parent process and every live
  descendant trace, sampled every `-SampleInterval` seconds (default `0.05`).
  On Windows this is the summed **Working Set** (the Windows equivalent of
  RSS) from `K32GetProcessMemoryInfo`; on Linux it is summed `VmRSS` from
  `/proc`; on macOS it is summed `RSS` from `ps`.
- **CPU time** — total user + kernel CPU seconds across the whole process tree,
  plus **Avg CPU Util %** (`total CPU / wall * 100`, where 100% = one full
  core, so parallel runs can exceed 100%).
- **Processes** — peak number of concurrent processes observed in the tree.
- **Optional per-worker breakdown** — pass `-PerWorker` to print each process's
  PID, role (root/worker), peak Working Set, and CPU seconds.

### OS-specific notes and limitations

- **Windows (primary)**: each command is launched inside a Win32 **Job Object**
  (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), so all descendants join automatically
  and `QueryInformationJobObject` provides exact tree-wide CPU time,
  total/active process counts, and peak committed memory (`PeakCommitMB`, a
  secondary upper-bound metric — memory *commitment*, not all of it resident).
  Working-set peaks are sampled at `-SampleInterval`; a spike shorter than the
  interval can be missed by the sampled tree sum, while each process's own
  peak working set is still captured by the OS counters. A timeout terminates
  the whole Job Object (`TerminateJobObject`), falling back to `taskkill /T /F`.
- **Linux**: CPU time from `resource.getrusage(RUSAGE_CHILDREN)` deltas; tree
  RSS sampled from `/proc/<pid>`; per-worker CPU from `/proc/<pid>/stat`.
  No peak-commit metric.
- **macOS**: CPU time from `RUSAGE_CHILDREN`; tree RSS and per-worker peak RSS
  sampled from `ps -axo pid=,ppid=,rss=,comm=`. No per-worker CPU or
  peak-commit metric.
- Working Set/RSS is not a hard memory-usage ceiling: shared pages (DLLs, the
  Python interpreter) can be counted once per process in the summed tree value.
  Use the number for relative comparison between runners on the same machine,
  not as an exact physical-memory figure.
- **Output is captured** (not streamed) so the summary stays clean. On a
  non-zero exit or timeout, the last ~4 KB of combined stdout/stderr is
  printed under the step for debugging.

## Running

```powershell
# Synthetic 22-file suite
powershell -ExecutionPolicy Bypass -File .\bench\run_bench.ps1 -Jobs 4

# 1,000-test Excel suite
pwsh -ExecutionPolicy Bypass -File .\bench\run_excel_bench.ps1 -Jobs 4 -HighJobs 8

# Include per-worker breakdown and a 60s per-command timeout
pwsh -ExecutionPolicy Bypass -File .\bench\run_bench.ps1 -Jobs 4 -PerWorker -TimeoutSeconds 60
```

Both scripts print a colored progress line per step, a `Format-Table` summary,
and a README-ready Markdown table. The synthetic script skips `pytest-xdist`
automatically if it is not installed in the active Python.

`bench_telemetry.py` can also be run directly for ad-hoc measurements and
prints one JSON object:

```powershell
python bench\bench_telemetry.py --cwd . -- python -m pytest -q
python bench\bench_telemetry.py --cwd . --interval 0.1 --timeout 60 -- python -m pytest -n 4 -m "not serial" -q --then python -m pytest -m serial -q
```

This is separate from, and does not change, the real-repo orchestrator under
`bench/real_repos/` (which has its own richer Work-Object/rusage telemetry and
parity checks for cloned GitHub repos).

## Multi-suite performance regression harness (`perf_suite.py`)

For quick before/after agent verification across locally populated suites
(`bench/.repos/*`, `bench/.excel-suite`, `bench/.generated-suite`), run
`bench/perf_suite.py`. It captures machine/AC power state and runs up to four
selectable checks (`auto`, `cold`, `k-filter`, `startup`), with optional JSON
snapshots and baseline diffing:

```powershell
# Full regression check across all locally available suites
python bench/perf_suite.py --json bench/.repos/perf_after.json

# Compare against an earlier snapshot, or include pyox cold head-to-head
python bench/perf_suite.py --checks auto,cold --with-pyox --compare bench/.repos/perf_before.json

# Interleaved worker_startup_secs A/B against a baseline binary
python bench/perf_suite.py --checks startup --baseline-bin path/to/baseline/fast-pytest.exe
```
