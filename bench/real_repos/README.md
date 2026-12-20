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
- **Hardware & environment**: OS/version/arch, CPU model, physical/logical core count, nominal MHz, total/available RAM, Python/pytest/pytest-xdist versions, target repo SHA, and `fast-pytest` `--version` + SHA-256. Reports redact `hostname` and replace your home directory with `~` by default so Markdown/JSON output is safe to paste directly into GitHub issues, PRs, or the README (pass `--no-redact` to keep raw local values).
- **Per-step telemetry**: wall time (median/min/max with `--repeat`), average & peak system CPU %, exit code, timeout flag, test counts (parsed from stdout or `--junitxml` with `--verify-junit`), baseline count parity check, and full per-step logs in `bench/.repos/_results/_logs/`.
