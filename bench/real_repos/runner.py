"""Execute sequential pytest, optional xdist, and fast-pytest runs with telemetry."""

from __future__ import annotations

import hashlib
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .env_info import CpuSampler, capture_env_snapshot
from .repo_setup import RepoSpec, clone_or_update_repo, ensure_venv

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_COUNT_RE = re.compile(
    r"(\d+)\s+(passed|failed|errors?|skipped|xfailed|xpassed|deselected|rerun)"
)
_DRY_RUN_HEADER_RE = re.compile(
    r"(\d+)\s+test files?.*?(\d+)\s+parallel.*?(\d+)\s+serial", re.IGNORECASE
)
_FAST_SUMMARY_RE = re.compile(r"^fast-pytest:\s+.*?\(([^)]+)\)\s+in\s+([\d.]+)s", re.MULTILINE)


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
    requirements: list[str] | None = None
    installer: str = "auto"
    serial_patterns: list[str] = field(default_factory=list)
    pytest_args: list[str] = field(default_factory=list)
    changed_file: str | None = None
    verify_junit: bool = False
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


def _parse_counts_from_text(text: str) -> dict[str, int] | None:
    clean = _strip_ansi(text)
    fast_match = _FAST_SUMMARY_RE.findall(clean)
    if fast_match:
        return _extract_count_dict(fast_match[-1][0])

    # Fall back to the last pytest summary line (e.g. "=== 12 passed, 1 skipped in 0.42s ===").
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    for line in reversed(lines[-20:]):
        if " in " in line and _COUNT_RE.search(line):
            counts = _extract_count_dict(line)
            if counts:
                return counts
    return None


def _extract_count_dict(fragment: str) -> dict[str, int] | None:
    counts: dict[str, int] = {}
    for num_str, key in _COUNT_RE.findall(fragment):
        norm = "errors" if key.startswith("error") else key
        counts[norm] = counts.get(norm, 0) + int(num_str)
    return counts or None


def _parse_junit_counts(junit_path: Path) -> dict[str, int] | None:
    if not junit_path.is_file():
        return None
    try:
        tree = ET.parse(junit_path)
    except (OSError, ET.ParseError):
        return None
    root = tree.getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    if not suites:
        return None
    total = failures = errors = skipped = 0
    for suite in suites:
        total += int(suite.attrib.get("tests", 0))
        failures += int(suite.attrib.get("failures", 0))
        errors += int(suite.attrib.get("errors", 0))
        skipped += int(suite.attrib.get("skipped", 0))
    passed = max(0, total - failures - errors - skipped)
    return {
        "total": total,
        "passed": passed,
        "failed": failures,
        "errors": errors,
        "skipped": skipped,
    }


def _counts_signature(counts: dict[str, int] | None) -> tuple[int, int, int, int] | None:
    if not counts:
        return None
    return (
        counts.get("passed", 0),
        counts.get("failed", 0),
        counts.get("errors", 0),
        counts.get("skipped", 0),
    )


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
    return info


def _safe_filename(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_") or "step"


def _execute_step(
    label: str,
    cmd: list[str],
    *,
    cwd: Path,
    timeout_secs: float,
    log_dir: Path,
    junit_path: Path | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    start_wall = time.perf_counter()
    timed_out = False
    stdout = ""
    stderr = ""
    exit_code: int | None = None

    with CpuSampler(interval_secs=0.25) as sampler:
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_secs,
                check=False,
            )
            exit_code = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = -1
            stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""

    elapsed = round(time.perf_counter() - start_wall, 3)
    telemetry = sampler.summary

    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{_safe_filename(label)}.log"
    try:
        log_file.write_text(
            f"$ {' '.join(cmd)}\n\n--- STDOUT ---\n{stdout}\n\n--- STDERR ---\n{stderr}\n",
            encoding="utf-8",
        )
    except OSError:
        pass

    counts = _parse_junit_counts(junit_path) if junit_path else None
    counts_source = "junitxml" if counts is not None else "stdout"
    if counts is None:
        counts = _parse_counts_from_text(stdout + "\n" + stderr)

    result: dict[str, Any] = {
        "label": label,
        "command": cmd,
        "exit_code": exit_code,
        "wall_seconds": elapsed,
        "timed_out": timed_out,
        "counts": counts,
        "counts_source": counts_source if counts else None,
        "log_file": str(log_file),
        **telemetry,
    }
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
    before_each: Any | None = None,
    junit_enabled: bool = False,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if repeat <= 1:
        if before_each:
            before_each()
        with tempfile.TemporaryDirectory(prefix="fp-junit-") as td:
            junit_path = Path(td) / "junit.xml" if junit_enabled else None
            cmd = cmd_factory(junit_path)
            return _execute_step(
                label,
                cmd,
                cwd=cwd,
                timeout_secs=timeout_secs,
                log_dir=log_dir,
                junit_path=junit_path,
                meta=meta,
            )

    trials: list[dict[str, Any]] = []
    for idx in range(1, repeat + 1):
        if before_each:
            before_each()
        trial_label = f"{label} [run {idx}/{repeat}]"
        print(f"    -> {trial_label}", flush=True)
        with tempfile.TemporaryDirectory(prefix="fp-junit-") as td:
            junit_path = Path(td) / "junit.xml" if junit_enabled else None
            cmd = cmd_factory(junit_path)
            res = _execute_step(
                trial_label,
                cmd,
                cwd=cwd,
                timeout_secs=timeout_secs,
                log_dir=log_dir,
                junit_path=junit_path,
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
    rep["power_changed"] = any(t.get("power_changed") for t in trials)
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
    }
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
        requirements=cfg.requirements,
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
    cache_dir = log_dir / "_caches"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Dry-run discovery report for the first binary.
    dry_runs: dict[str, Any] = {}
    for binary in cfg.binaries:
        dry_cmd = [str(binary.path), "-j", str(cfg.jobs), "--dry-run"]
        for pat in cfg.serial_patterns:
            dry_cmd.extend(["--serial-pattern", pat])
        proc = subprocess.run(
            dry_cmd,
            cwd=str(repo_dir),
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
    if not cfg.dry_run_only:
        base_pytest_args = cfg.pytest_args or ["-q"]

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
                junit_enabled=cfg.verify_junit,
                meta={"kind": "baseline"},
            )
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
                            junit_enabled=cfg.verify_junit,
                            meta={
                                "kind": "xdist",
                                "jobs": jobs_val,
                                "dist_mode": dist_mode,
                            },
                        )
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
                    before_each=lambda cf=cache_file: cf.unlink(missing_ok=True),
                    junit_enabled=cfg.verify_junit,
                    meta={**meta_base, "jobs": cfg.jobs, "cache": "cold"},
                )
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
                    junit_enabled=cfg.verify_junit,
                    meta={**meta_base, "jobs": cfg.jobs, "cache": "warm"},
                )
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
                        junit_enabled=cfg.verify_junit,
                        meta={**meta_base, "jobs": cfg.jobs, "cache": "warm", "no_split": True},
                    )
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
                        junit_enabled=cfg.verify_junit,
                        meta={**meta_base, "jobs": cfg.high_jobs, "cache": "warm"},
                    )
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
                )
                if chg_res is not None:
                    steps.append(chg_res)
                    _print_step_line(chg_res)

    # Compute speedups and parity checks vs sequential baseline.
    baseline = next((s for s in steps if s.get("kind") == "baseline"), None)
    base_secs = baseline["wall_seconds"] if baseline else None
    base_sig = _counts_signature(baseline.get("counts")) if baseline else None

    for step in steps:
        secs = step.get("wall_seconds") or 0.0
        if base_secs and base_secs > 0 and secs > 0 and step is not baseline:
            step["speedup_vs_seq"] = round(base_secs / secs, 2)
        else:
            step["speedup_vs_seq"] = 1.0 if step is baseline else None

        if step.get("kind") == "changed" or baseline is None:
            step["count_match"] = None
        else:
            step_sig = _counts_signature(step.get("counts"))
            step["count_match"] = (step_sig == base_sig) if (step_sig and base_sig) else None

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


def _print_step_line(step: dict[str, Any]) -> None:
    status = "OK" if step.get("exit_code") == 0 else ("TIMEOUT" if step.get("timed_out") else f"FAIL({step.get('exit_code')})")
    cpu = (
        f"cpu avg {step['cpu_avg_pct']}% / peak {step['cpu_peak_pct']}%"
        if step.get("cpu_avg_pct") is not None
        else "cpu n/a"
    )
    spread = ""
    if step.get("repeat_stats"):
        rs = step["repeat_stats"]
        spread = f" (med/{rs['count']}, ±{rs['stdev_seconds']:.2f}s, {rs['min_seconds']:.2f}-{rs['max_seconds']:.2f}s)"
    drift = " [POWER CHANGED!]" if step.get("power_changed") else ""
    print(f"    [{status}] {step['wall_seconds']:.2f}s{spread} | {cpu}{drift}", flush=True)


def parse_extra_pytest_args(raw: str | None) -> list[str]:
    if not raw:
        return []
    return shlex.split(raw, posix=(sys.platform != "win32"))
