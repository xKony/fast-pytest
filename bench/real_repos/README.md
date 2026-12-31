# Real-Repo Orchestrator for `fast-pytest`

Standalone, zero-dependency Python orchestrator for cloning real GitHub repositories, discovering tests, running sequential `pytest` vs `fast-pytest` (and optionally `pytest-xdist`), verifying test-count parity, and recording system power-plan / CPU telemetry so runs stay reproducible across `fast-pytest` versions and machines (desktop PCs, laptops, and CI runners).

Everything lives under `bench/real_repos/` (separate from the main test suite and crates). Cloned repos, venvs, logs, and default reports are stored in `bench/.repos/` (already gitignored).

## Quick start (PowerShell)

Check your machine's CPU, RAM, power plan, and AC/battery status (on laptops) first:

```powershell
python bench/real_repos/orchestrator.py env
```

Run against a single GitHub repository (defaults to **3 samples per step**, reporting median, min, max, stdev, and CV%, plus average/peak system CPU %):

```powershell
python bench/real_repos/orchestrator.py run pallets/flask -j 4 --label v0.2.2
```

Pin a specific commit/tag, compare `pytest` + `pytest-xdist` (`load`, `loadfile`, `worksteal`) + `fast-pytest` (`auto`, `dynamic`, `static`), and optionally require AC power on battery-powered machines so throttling doesn't bias timings:

```powershell
python bench/real_repos/orchestrator.py run encode/starlette --ref 0.46.2 `
  -j 4 --high-jobs 8 --repeat 3 --require-ac `
  --with-xdist --xdist-modes load,loadfile,loadscope,worksteal --xdist-jobs 4,8 `
  --scheduler auto,dynamic,static --include-no-split
```

Quick single-sample smoke run:

```powershell
python bench/real_repos/orchestrator.py run pallets/flask -j 4 --repeat 1 --dry-run-only
```

A/B compare two `fast-pytest` binaries on the exact same cloned repo & commit:

```powershell
python bench/real_repos/orchestrator.py run pallets/click `
  --binary v0.2.2=C:\path\to\fast-pytest-0.2.2.exe `
  --binary dev=target\release\fast-pytest.exe `
  --scheduler auto,dynamic,static `
  --verify-junit
```

Run a whole manifest batch:

```powershell
python bench/real_repos/orchestrator.py run --manifest bench/real_repos/repos.example.json --label nightly
```

List and compare saved reports (warns automatically if commit SHA, CPU, AC/battery status, or Windows power plan changed between runs):

```powershell
python bench/real_repos/orchestrator.py list
python bench/real_repos/orchestrator.py compare bench/.repos/_results/<run_a>.json bench/.repos/_results/<run_b>.json
```

## What gets captured

- **Power & performance state**
  - Windows: active power scheme (`powercfg /getactivescheme`), effective OS power mode overlay (`PowerGetActualOverlayScheme` — detects *Best Power Efficiency* vs *Balanced* vs *Better/Best Performance* even when the base scheme says `Balanced`), and AC/battery state via `GetSystemPowerStatus` (reports `AC (no battery)` cleanly on desktop PCs).
  - Linux: `/sys/class/power_supply/*`, CPU `scaling_governor`, `energy_performance_preference`, and ACPI `platform_profile`.
  - macOS: `pmset -g batt` and `lowpowermode`.
  - Flags mid-run power changes (`POWER_CHANGED`) if AC is unplugged or the power plan changes during a step.
- **Hardware & environment**: OS/version/arch, CPU model, physical/logical core count, nominal MHz, total/available RAM, Python/pytest/pytest-xdist versions, installed `pytest` plugins (via `pytest11` entry points), env overrides (`--env` / manifest `env`), target repo SHA, and `fast-pytest` `--version` + SHA-256. Reports redact `hostname` and replace your home directory with `~` by default so Markdown/JSON output is safe to paste directly into GitHub issues, PRs, or the README (pass `--no-redact` to keep raw local values).
- **Per-step telemetry & per-test parity**: wall time (median/min/max with `--repeat`), system-wide average & peak CPU %, **process-tree CPU time** (user + kernel seconds and effective cores utilized) and **process-tree peak RAM** (MiB across `fast-pytest`/pytest and all spawned workers — tracked natively via Windows Job Objects, Linux `/proc` + `rusage`, and macOS `ps` + `rusage`), exit code, timeout flag, test counts (including pytest 9 `subtests passed`), cache before/after state, actual scheduler used, split count, per-shard/worker min/max skew ratio, serial lane duration, and full per-step logs in `bench/.repos/_results/_logs/`.
- **Automatic hang diagnostics on timeout**: injects a temporary `sitecustomize.py` using `faulthandler.dump_traceback_later` (at 75% of the step timeout) and snapshots the live process tree right before killing a timed-out step. Nothing is written on normal runs; on timeout, `process_tree.txt`, `*.meta`, and non-empty `*.trace` files are saved under `bench/.repos/_results/_logs/<run>/_hangs/<step>/`.
- **Exact per-test parity & bug-surface diagnostics (on by default)**: saves per-trial JUnit XML reports under `bench/.repos/_results/_logs/<run>/_junit/` and compares **every trial** (not just the median) against the sequential `pytest` baseline. Reports flag:
  - missing tests, extra tests, duplicate executions, and fewer executions than baseline
  - outcome flips (`passed -> failed`, `passed -> error`, `skipped -> passed`, `xfailed`, etc.) even when aggregate counts happen to match
  - `STDOUT_SUMMARY_MISMATCH`: `fast-pytest`'s stdout summary disagrees with its own JUnit XML core counts (e.g. pytest 9 subtests counted as regular tests)
  - `NOT_WARM`: a step marked `warm` ran with a missing or empty timing cache (e.g. `-m`/`-k` disabled cache recording)
  - `WORKER_CRASH`: worker crash lines extracted directly from step logs
  - non-median trial mismatches (`NON_MEDIAN_MISMATCH`) and baseline flakiness across sequential repeat trials (`FLAKY`)
  - pass `--no-verify-junit` to disable JUnit XML injection and fall back to aggregate stdout count parity.
- **Modern repo setup & manifest options**:
  - Auto-detects both `[project.optional-dependencies]` and PEP 735 `[dependency-groups]` (following `include-group`), and runs `uv` from a neutral cwd so repo-local `uv` version pins don't block setup.
  - Per-repo manifest entries (and matching CLI flags) support `env` (`--env KEY=VAL`), `timeout` (`--timeout`), `pip_packages` (`--pip-package`), `dependency_groups` (`--dependency-groups`), and `skip_seq` (`--skip-seq`).
