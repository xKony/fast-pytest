#!/usr/bin/env python3
"""Reusable multi-suite performance regression harness for fast-pytest.

Measures:
  1. auto     : cold default vs warm auto-tuned vs warm high-worker static (wall, RAM, CPU)
  2. cold     : multi-trial median cold `-j <N>` across lightweight & skewed suites (+ optional pyox)
  3. k-filter : conservative `-k` pre-filter file reduction & median wall vs sequential pytest
  4. startup  : interleaved `worker_startup_secs` A/B comparison against a baseline binary

Auto-discovers locally populated suites under `bench/.repos/`, `bench/.excel-suite`, and
`bench/.generated-suite`, skipping any that are not present on disk.

Examples:
  python bench/perf_suite.py
  python bench/perf_suite.py --checks auto,cold --suites flask,click,rich --json before.json
  python bench/perf_suite.py --compare before.json --json after.json
  python bench/perf_suite.py --checks cold --with-pyox
  python bench/perf_suite.py --checks startup --baseline-bin bench/.repos/_src-v0.3.0/target/release/fast-pytest.exe
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TELEMETRY_SCRIPT = REPO_ROOT / "bench" / "bench_telemetry.py"

ALL_CHECKS = ("auto", "cold", "k-filter", "startup")
DEFAULT_AUTO_SUITES = ("flask", "click", "rich", "starlette", "excel", "synthetic")
DEFAULT_COLD_SUITES = ("flask", "click", "werkzeug")
DEFAULT_STARTUP_SUITES = ("flask", "rich", "starlette")


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    path: Path
    python: Path


def _venv_python(suite_dir: Path) -> Path:
    if os.name == "nt":
        candidate = suite_dir / ".venv" / "Scripts" / "python.exe"
    else:
        candidate = suite_dir / ".venv" / "bin" / "python"
    return candidate


def _default_binary() -> Path:
    exe = "fast-pytest.exe" if os.name == "nt" else "fast-pytest"
    release = REPO_ROOT / "target" / "release" / exe
    if release.is_file():
        return release
    found = shutil.which("fast-pytest")
    if found:
        return Path(found)
    return release


def _default_baseline_binary() -> Path | None:
    exe = "fast-pytest.exe" if os.name == "nt" else "fast-pytest"
    candidate = (
        REPO_ROOT
        / "bench"
        / ".repos"
        / "_src-v0.3.0"
        / "target"
        / "release"
        / exe
    )
    return candidate if candidate.is_file() else None


def discover_suites() -> dict[str, SuiteSpec]:
    """Return locally available benchmark suites."""
    candidates: list[tuple[str, Path, Path | None]] = [
        ("flask", REPO_ROOT / "bench" / ".repos" / "pallets__flask", None),
        ("click", REPO_ROOT / "bench" / ".repos" / "pallets__click", None),
        ("rich", REPO_ROOT / "bench" / ".repos" / "Textualize__rich", None),
        ("starlette", REPO_ROOT / "bench" / ".repos" / "encode__starlette", None),
        ("werkzeug", REPO_ROOT / "bench" / ".repos" / "pallets__werkzeug", None),
        ("excel", REPO_ROOT / "bench" / ".excel-suite", None),
        ("synthetic", REPO_ROOT / "bench" / ".generated-suite", Path(sys.executable)),
    ]
    found: dict[str, SuiteSpec] = {}
    for name, suite_dir, explicit_py in candidates:
        if not suite_dir.is_dir():
            continue
        py = explicit_py if explicit_py is not None else _venv_python(suite_dir)
        if py.is_file():
            found[name] = SuiteSpec(name=name, path=suite_dir, python=py)
    return found


def capture_power_summary() -> dict[str, Any]:
    """Best-effort machine/power snapshot via bench/real_repos/env_info.py."""
    try:
        sys.path.insert(0, str(REPO_ROOT / "bench"))
        from real_repos import env_info  # type: ignore[import-not-found]

        info = env_info.capture_env_snapshot()
        power = info.get("power", {})
        cpu = info.get("cpu", {})
        return {
            "cpu_model": cpu.get("model", "unknown"),
            "physical_cores": cpu.get("physical_cores"),
            "logical_cores": cpu.get("logical_cores", os.cpu_count()),
            "ac_online": power.get("ac_online"),
            "power_source": power.get("source"),
            "battery_percent": power.get("battery_percent"),
            "plan_name": power.get("plan_name"),
            "overlay_mode": power.get("overlay_mode"),
            "warnings": power.get("warnings") or [],
        }
    except Exception:
        return {"logical_cores": os.cpu_count()}


def run_telemetry(cwd: Path, argv: list[str], timeout: float | None = None) -> dict[str, Any]:
    cmd = [sys.executable, str(TELEMETRY_SCRIPT), "--cwd", str(cwd)]
    if timeout is not None:
        cmd += ["--timeout", str(timeout)]
    cmd += ["--"] + argv
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def fp_cmd(
    binary: Path,
    py: Path,
    cache_file: Path | None,
    args: list[str],
    extra_pytest_args: list[str] | None = None,
) -> list[str]:
    cmd = [str(binary), "--pytest", f"{py} -m pytest"]
    if cache_file is not None:
        cmd += ["--cache-file", str(cache_file)]
    cmd += args
    if extra_pytest_args:
        cmd += ["--"] + extra_pytest_args
    return cmd


def _filter_suite_names(
    available: dict[str, SuiteSpec],
    defaults: tuple[str, ...],
    requested: list[str] | None,
) -> list[SuiteSpec]:
    names = requested if requested is not None else list(defaults)
    specs: list[SuiteSpec] = []
    for name in names:
        if name in available:
            specs.append(available[name])
    return specs


def run_auto_check(
    binary: Path,
    suites: list[SuiteSpec],
    high_jobs: int,
    tmp_dir: Path,
    timeout: float | None,
) -> dict[str, Any]:
    print(f"=== 1. Warm Auto + p={high_jobs} Static RAM/Wall across suites ===", flush=True)
    results: dict[str, Any] = {}
    for spec in suites:
        cf = tmp_dir / f"auto_{spec.name}.json"
        cold = run_telemetry(spec.path, fp_cmd(binary, spec.python, cf, []), timeout)
        dry = subprocess.run(
            fp_cmd(binary, spec.python, cf, ["--dry-run"]),
            cwd=str(spec.path),
            capture_output=True,
            text=True,
        ).stdout
        wline = next((ln.strip() for ln in dry.splitlines() if "workers:" in ln), "")
        auto_runs = [
            run_telemetry(spec.path, fp_cmd(binary, spec.python, cf, []), timeout)
            for _ in range(2)
        ]
        best_auto = min(auto_runs, key=lambda r: r["wall_seconds"])
        high = run_telemetry(
            spec.path,
            fp_cmd(binary, spec.python, cf, ["-j", str(high_jobs), "--static"]),
            timeout,
        )
        print(
            f"  {spec.name:10s}: cold={cold['wall_seconds']:.2f}s (rc={cold['exit_code']}) "
            f"| auto={best_auto['wall_seconds']:.2f}s "
            f"(ram={best_auto['peak_working_set_mb']:.1f}MB, cpu={best_auto['cpu_total_seconds']:.2f}s) "
            f"| p{high_jobs}={high['wall_seconds']:.2f}s "
            f"(ram={high['peak_working_set_mb']:.1f}MB, cpu={high['cpu_total_seconds']:.2f}s)",
            flush=True,
        )
        if wline:
            print(f"              {wline}", flush=True)
        results[spec.name] = {
            "cold_wall_s": round(cold["wall_seconds"], 4),
            "cold_rc": cold["exit_code"],
            "auto_wall_s": round(best_auto["wall_seconds"], 4),
            "auto_ram_mb": round(best_auto["peak_working_set_mb"], 2),
            "auto_cpu_s": round(best_auto["cpu_total_seconds"], 3),
            "auto_rc": best_auto["exit_code"],
            "auto_workers_line": wline,
            "high_jobs": high_jobs,
            "high_wall_s": round(high["wall_seconds"], 4),
            "high_ram_mb": round(high["peak_working_set_mb"], 2),
            "high_cpu_s": round(high["cpu_total_seconds"], 3),
            "high_rc": high["exit_code"],
        }
    return results


def run_cold_check(
    binary: Path,
    suites: list[SuiteSpec],
    cold_jobs: int,
    trials: int,
    with_pyox: bool,
    tmp_dir: Path,
    timeout: float | None,
) -> dict[str, Any]:
    pyox_bin = shutil.which("pyox") if with_pyox else None
    if with_pyox and not pyox_bin:
        print("  note: --with-pyox requested but `pyox` not found on PATH; skipping pyox.", flush=True)

    print(
        f"\n=== 2. Cold -j {cold_jobs} ({trials}-trial median) ===",
        flush=True,
    )
    results: dict[str, Any] = {}
    for spec in suites:
        walls: list[float] = []
        rams: list[float] = []
        cpus: list[float] = []
        rcs: list[int] = []
        for t in range(trials):
            cf = tmp_dir / f"cold_{spec.name}_{t}.json"
            r = run_telemetry(
                spec.path,
                fp_cmd(binary, spec.python, cf, ["-j", str(cold_jobs)]),
                timeout,
            )
            walls.append(r["wall_seconds"])
            rams.append(r["peak_working_set_mb"])
            cpus.append(r["cpu_total_seconds"])
            rcs.append(r["exit_code"])

        med_wall = statistics.median(walls)
        med_ram = statistics.median(rams)
        med_cpu = statistics.median(cpus)
        entry: dict[str, Any] = {
            "jobs": cold_jobs,
            "median_wall_s": round(med_wall, 4),
            "trials_wall_s": [round(w, 3) for w in walls],
            "median_ram_mb": round(med_ram, 2),
            "median_cpu_s": round(med_cpu, 3),
            "exit_codes": rcs,
        }

        pyox_suffix = ""
        if pyox_bin:
            pwalls: list[float] = []
            prams: list[float] = []
            pcpus: list[float] = []
            prcs: list[int] = []
            for _ in range(trials):
                pcache = spec.path / ".pyox_cache"
                if pcache.exists():
                    shutil.rmtree(pcache, ignore_errors=True)
                pr = run_telemetry(
                    spec.path,
                    [pyox_bin, "--python", str(spec.python), "-n", str(cold_jobs)],
                    timeout,
                )
                pwalls.append(pr["wall_seconds"])
                prams.append(pr["peak_working_set_mb"])
                pcpus.append(pr["cpu_total_seconds"])
                prcs.append(pr["exit_code"])
            pmed_wall = statistics.median(pwalls)
            pmed_ram = statistics.median(prams)
            pmed_cpu = statistics.median(pcpus)
            entry["pyox"] = {
                "median_wall_s": round(pmed_wall, 4),
                "trials_wall_s": [round(w, 3) for w in pwalls],
                "median_ram_mb": round(pmed_ram, 2),
                "median_cpu_s": round(pmed_cpu, 3),
                "exit_codes": prcs,
            }
            pyox_suffix = (
                f" | pyox={pmed_wall:.2f}s (ram={pmed_ram:.1f}MB, cpu={pmed_cpu:.2f}s, rc={prcs[-1]})"
            )

        print(
            f"  {spec.name:10s}: median={med_wall:.2f}s (all={[round(w, 2) for w in walls]}) "
            f"ram={med_ram:.1f}MB cpu={med_cpu:.2f}s rc={rcs[-1]}{pyox_suffix}",
            flush=True,
        )
        results[spec.name] = entry
    return results


def run_k_filter_check(
    binary: Path,
    spec: SuiteSpec,
    k_expr: str,
    k_jobs: int,
    trials: int,
    timeout: float | None,
) -> dict[str, Any]:
    print(f"\n=== 3. -k Pre-Filter ({spec.name}: -k {k_expr}) ===", flush=True)
    jobs_args = ["-j", str(k_jobs)] if k_jobs > 0 else []
    dry = subprocess.run(
        fp_cmd(binary, spec.python, None, ["--no-cache", "--dry-run"] + jobs_args, ["-k", k_expr]),
        cwd=str(spec.path),
        capture_output=True,
        text=True,
    ).stdout
    skipped_line = ""
    planned_line = ""
    for ln in dry.splitlines():
        if "-k pre-filter:" in ln:
            skipped_line = ln.strip()
        elif "fast-pytest: planned" in ln:
            planned_line = ln.strip()
        if any(tok in ln for tok in ("planned", "-k pre-filter", "workers:")):
            print(" ", ln, flush=True)

    fp_runs = [
        run_telemetry(
            spec.path,
            fp_cmd(binary, spec.python, None, ["--no-cache"] + jobs_args, ["-k", k_expr]),
            timeout,
        )
        for _ in range(trials)
    ]
    seq_runs = [
        run_telemetry(
            spec.path,
            [str(spec.python), "-m", "pytest", "-k", k_expr],
            timeout,
        )
        for _ in range(trials)
    ]
    fp_med = statistics.median(r["wall_seconds"] for r in fp_runs)
    seq_med = statistics.median(r["wall_seconds"] for r in seq_runs)
    print(
        f"  {spec.name} -k {k_expr}: fast-pytest={fp_med:.3f}s (rc={fp_runs[0]['exit_code']}) "
        f"vs pytest={seq_med:.3f}s (rc={seq_runs[0]['exit_code']})",
        flush=True,
    )
    return {
        "suite": spec.name,
        "expr": k_expr,
        "jobs": k_jobs,
        "planned_line": planned_line,
        "skipped_line": skipped_line,
        "fp_median_wall_s": round(fp_med, 4),
        "fp_rc": fp_runs[0]["exit_code"],
        "pytest_median_wall_s": round(seq_med, 4),
        "pytest_rc": seq_runs[0]["exit_code"],
    }


def run_startup_check(
    binary: Path,
    baseline_bin: Path,
    suites: list[SuiteSpec],
    trials: int,
    tmp_dir: Path,
    timeout: float | None,
) -> dict[str, Any]:
    print(
        f"\n=== 4. Interleaved worker_startup_secs ({baseline_bin.name} vs {binary.name}) ===",
        flush=True,
    )
    results: dict[str, Any] = {}
    for spec in suites:
        samples: dict[str, list[dict[str, Any]]] = {"baseline": [], "candidate": []}
        for trial in range(trials):
            order = (
                [("baseline", baseline_bin), ("candidate", binary)]
                if trial % 2 == 0
                else [("candidate", binary), ("baseline", baseline_bin)]
            )
            for label, b in order:
                cf = tmp_dir / f"startup_{spec.name}_{label}_{trial}.json"
                r = run_telemetry(
                    spec.path,
                    fp_cmd(b, spec.python, cf, ["-j", "4", "--dynamic"]),
                    timeout,
                )
                cd = json.loads(cf.read_text(encoding="utf-8")) if cf.exists() else {}
                samples[label].append(
                    {
                        "worker_startup_secs": cd.get("__meta__/worker_startup_secs"),
                        "wall_seconds": round(r["wall_seconds"], 4),
                        "rc": r["exit_code"],
                    }
                )
        base_vals = [s["worker_startup_secs"] for s in samples["baseline"] if s["worker_startup_secs"] is not None]
        cand_vals = [s["worker_startup_secs"] for s in samples["candidate"] if s["worker_startup_secs"] is not None]
        base_avg = statistics.mean(base_vals) if base_vals else None
        cand_avg = statistics.mean(cand_vals) if cand_vals else None
        delta_ms = (
            round((cand_avg - base_avg) * 1000.0, 1)
            if base_avg is not None and cand_avg is not None
            else None
        )
        delta_str = f" delta={delta_ms:+.1f}ms" if delta_ms is not None else ""
        print(
            f"  {spec.name:10s}: baseline={[(s['worker_startup_secs'], s['wall_seconds']) for s in samples['baseline']]} "
            f"candidate={[(s['worker_startup_secs'], s['wall_seconds']) for s in samples['candidate']]}{delta_str}",
            flush=True,
        )
        results[spec.name] = {
            "baseline": samples["baseline"],
            "candidate": samples["candidate"],
            "baseline_avg_startup_s": round(base_avg, 4) if base_avg is not None else None,
            "candidate_avg_startup_s": round(cand_avg, 4) if cand_avg is not None else None,
            "delta_ms": delta_ms,
        }
    return results


def print_comparison(before: dict[str, Any], after: dict[str, Any]) -> None:
    print("\n=== Comparison vs Baseline JSON ===", flush=True)
    b_env = before.get("environment", {})
    a_env = after.get("environment", {})
    if b_env.get("ac_online") != a_env.get("ac_online") or b_env.get("overlay_mode") != a_env.get("overlay_mode"):
        print(
            f"  WARNING: power state differs! before=(source={b_env.get('power_source')}, mode={b_env.get('overlay_mode')}) "
            f"vs after=(source={a_env.get('power_source')}, mode={a_env.get('overlay_mode')})",
            flush=True,
        )

    b_auto = before.get("auto", {})
    a_auto = after.get("auto", {})
    for name in sorted(set(b_auto) & set(a_auto)):
        ba, aa = b_auto[name], a_auto[name]
        dw = aa["auto_wall_s"] - ba["auto_wall_s"]
        dr = aa["high_ram_mb"] - ba["high_ram_mb"]
        print(
            f"  auto {name:10s}: wall {ba['auto_wall_s']:.2f}s -> {aa['auto_wall_s']:.2f}s ({dw:+.2f}s) "
            f"| high-j RAM {ba['high_ram_mb']:.1f}MB -> {aa['high_ram_mb']:.1f}MB ({dr:+.1f}MB)",
            flush=True,
        )

    b_cold = before.get("cold", {})
    a_cold = after.get("cold", {})
    for name in sorted(set(b_cold) & set(a_cold)):
        bc, ac = b_cold[name], a_cold[name]
        dw = ac["median_wall_s"] - bc["median_wall_s"]
        print(
            f"  cold {name:10s}: wall {bc['median_wall_s']:.2f}s -> {ac['median_wall_s']:.2f}s ({dw:+.2f}s)",
            flush=True,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-suite performance regression harness for fast-pytest.")
    p.add_argument("--binary", type=Path, default=_default_binary(), help="Path to fast-pytest binary.")
    p.add_argument(
        "--baseline-bin",
        type=Path,
        default=_default_baseline_binary(),
        help="Optional baseline binary for interleaved worker_startup_secs A/B check.",
    )
    p.add_argument(
        "--checks",
        default="all",
        help=f"Comma-separated checks to run ({','.join(ALL_CHECKS)}, or 'all').",
    )
    p.add_argument(
        "--suites",
        default=None,
        help="Comma-separated suite filter (e.g. flask,click,rich,starlette,excel,synthetic,werkzeug).",
    )
    p.add_argument("--high-jobs", type=int, default=12, help="High worker count for static comparison in 'auto' check.")
    p.add_argument("--cold-jobs", type=int, default=4, help="Worker count for 'cold' check.")
    p.add_argument("--trials", type=int, default=3, help="Trials per suite for 'cold' and 'k-filter' medians.")
    p.add_argument("--startup-trials", type=int, default=2, help="Interleaved trial pairs for 'startup' check.")
    p.add_argument("--with-pyox", action="store_true", help="Include head-to-head pyox comparison in 'cold' check.")
    p.add_argument("--k-suite", default="flask", help="Suite name for 'k-filter' check.")
    p.add_argument("--k-expr", default="test_static_files", help="Simple -k expression for 'k-filter' check.")
    p.add_argument("--k-jobs", type=int, default=1, help="Worker count for 'k-filter' check (0 = auto).")
    p.add_argument("--timeout", type=float, default=180.0, help="Per-command timeout in seconds.")
    p.add_argument("--json", type=Path, default=None, help="Write JSON results to this file.")
    p.add_argument("--compare", type=Path, default=None, help="Compare results against a saved JSON report.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.binary.is_file():
        print(f"error: fast-pytest binary not found: {args.binary} (run `cargo build --release` first)", file=sys.stderr)
        return 2

    checks = list(ALL_CHECKS) if args.checks == "all" else [c.strip() for c in args.checks.split(",") if c.strip()]
    unknown_checks = [c for c in checks if c not in ALL_CHECKS]
    if unknown_checks:
        print(f"error: unknown check(s): {unknown_checks}; expected subset of {ALL_CHECKS}", file=sys.stderr)
        return 2

    available = discover_suites()
    if not available:
        print(
            "error: no benchmark suites found under bench/.repos/, bench/.excel-suite, or bench/.generated-suite",
            file=sys.stderr,
        )
        return 2

    requested_suites = [s.strip() for s in args.suites.split(",") if s.strip()] if args.suites else None
    env_summary = capture_power_summary()
    batt = (
        f" ({env_summary['battery_percent']}%)"
        if env_summary.get("battery_percent") is not None
        else ""
    )
    mode = env_summary.get("overlay_mode") or env_summary.get("plan_name") or "Unknown"
    print(
        f"Environment: cpu={env_summary.get('cpu_model', 'unknown')} "
        f"cores={env_summary.get('logical_cores')} "
        f"power={env_summary.get('power_source', 'Unknown')}{batt} "
        f"plan={env_summary.get('plan_name', 'Unknown')} / mode={mode}",
        flush=True,
    )
    for warn in env_summary.get("warnings") or []:
        print(f"  [WARN] {warn}", flush=True)
    print(f"Binary: {args.binary}", flush=True)
    print(f"Available suites: {', '.join(sorted(available))}\n", flush=True)

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "binary": str(args.binary),
        "environment": env_summary,
    }

    tmp_dir = Path(tempfile.mkdtemp(prefix="fp_perf_suite_"))
    try:
        if "auto" in checks:
            specs = _filter_suite_names(available, DEFAULT_AUTO_SUITES, requested_suites)
            if specs:
                report["auto"] = run_auto_check(args.binary, specs, args.high_jobs, tmp_dir, args.timeout)
        if "cold" in checks:
            specs = _filter_suite_names(available, DEFAULT_COLD_SUITES, requested_suites)
            if specs:
                report["cold"] = run_cold_check(
                    args.binary, specs, args.cold_jobs, args.trials, args.with_pyox, tmp_dir, args.timeout
                )
        if "k-filter" in checks:
            if args.k_suite in available:
                report["k_filter"] = run_k_filter_check(
                    args.binary, available[args.k_suite], args.k_expr, args.k_jobs, args.trials, args.timeout
                )
            else:
                print(f"\n=== 3. -k Pre-Filter: skipped (suite '{args.k_suite}' not found) ===", flush=True)
        if "startup" in checks:
            if args.baseline_bin and args.baseline_bin.is_file():
                specs = _filter_suite_names(available, DEFAULT_STARTUP_SUITES, requested_suites)
                if specs:
                    report["startup"] = run_startup_check(
                        args.binary, args.baseline_bin, specs, args.startup_trials, tmp_dir, args.timeout
                    )
            else:
                print(
                    "\n=== 4. Interleaved worker_startup_secs: skipped (pass --baseline-bin to compare) ===",
                    flush=True,
                )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.json}", flush=True)

    if args.compare is not None:
        before = json.loads(args.compare.read_text(encoding="utf-8"))
        print_comparison(before, report)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
