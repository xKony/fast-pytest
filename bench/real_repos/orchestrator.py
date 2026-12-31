#!/usr/bin/env python3
"""CLI orchestrator for benchmarking and testing fast-pytest on real GitHub repositories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Support direct execution (`python bench/real_repos/orchestrator.py ...`) from any cwd.
if __package__ in (None, ""):
    _pkg_parent = Path(__file__).resolve().parent.parent
    if str(_pkg_parent) not in sys.path:
        sys.path.insert(0, str(_pkg_parent))
    from real_repos.env_info import (
        capture_env_snapshot,
        format_env_summary,
        redact_env_for_sharing,
        sanitize_path_str,
    )
    from real_repos.report import (
        compare_runs,
        list_reports,
        load_report,
        render_markdown_report,
        save_report,
    )
    from real_repos.repo_setup import parse_repo_spec
    from real_repos.runner import (
        BinarySpec,
        RunConfig,
        default_fast_pytest_path,
        parse_extra_pytest_args,
        resolve_binary,
        run_repo_benchmark,
    )
else:
    from .env_info import (
        capture_env_snapshot,
        format_env_summary,
        redact_env_for_sharing,
        sanitize_path_str,
    )
    from .report import (
        compare_runs,
        list_reports,
        load_report,
        render_markdown_report,
        save_report,
    )
    from .repo_setup import parse_repo_spec
    from .runner import (
        BinarySpec,
        RunConfig,
        default_fast_pytest_path,
        parse_extra_pytest_args,
        resolve_binary,
        run_repo_benchmark,
    )

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_WORK_DIR = _REPO_ROOT / "bench" / ".repos"
_DEFAULT_RESULTS_DIR = _DEFAULT_WORK_DIR / "_results"


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    repos = data.get("repos") if isinstance(data, dict) else data
    if not isinstance(repos, list):
        raise ValueError(f"Manifest '{path}' must be a JSON list or an object with a 'repos' list.")
    return repos


def _resolve_binaries(raw_bins: list[str] | None) -> list[BinarySpec]:
    if not raw_bins:
        return [resolve_binary(str(default_fast_pytest_path(_REPO_ROOT)))]
    return [resolve_binary(item) for item in raw_bins]


def _cmd_env(args: argparse.Namespace) -> int:
    env = capture_env_snapshot()
    if not args.no_redact:
        env = redact_env_for_sharing(env)
    if args.json:
        print(json.dumps(env, indent=2))
    else:
        print(format_env_summary(env))
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    entries = list_reports(Path(args.results_dir))
    if not entries:
        print(f"No saved reports found in {args.results_dir}")
        return 0
    for e in entries:
        lbl = f" [{e['label']}]" if e["label"] else ""
        print(f"{e['name']}  |  {e['repo']}{lbl}  |  {e['power']}  |  {e['binaries']}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    run_a = load_report(Path(args.file_a))
    run_b = load_report(Path(args.file_b))
    print(compare_runs(run_a, run_b))
    return 0


_ALLOWED_XDIST_MODES = ("load", "loadscope", "loadfile", "loadgroup", "worksteal", "no")


def _parse_csv_list(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_env_pairs(raw_pairs: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in raw_pairs or []:
        if "=" not in item:
            raise ValueError(f"Invalid --env value '{item}': expected KEY=VAL")
        key, val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid --env value '{item}': key cannot be empty")
        out[key] = val
    return out


def _cmd_run(args: argparse.Namespace) -> int:
    targets: list[dict[str, Any]] = []
    if args.manifest:
        targets.extend(_load_manifest(Path(args.manifest)))
    for raw in args.repos:
        targets.append({"repo": raw})

    if not targets:
        print("error: provide at least one repo (e.g. pallets/flask) or --manifest <file>", file=sys.stderr)
        return 2

    redact = not args.no_redact
    env = capture_env_snapshot()
    print("=== Environment Snapshot ===")
    print(format_env_summary(redact_env_for_sharing(env) if redact else env))
    print("")
    if args.require_ac and env["power"].get("ac_online") is False:
        print("error: --require-ac set and system is running on battery. Aborting.", file=sys.stderr)
        return 3

    binaries = _resolve_binaries(args.binary)
    print("=== Binaries ===")
    for b in binaries:
        sha = (b.sha256 or "")[:12]
        shown_path = sanitize_path_str(str(b.path)) if redact else str(b.path)
        print(f"  {b.label}: {b.version or 'unknown'} ({shown_path}, sha256 {sha})")
    print("")

    schedulers = _parse_csv_list(args.scheduler)
    for s in schedulers:
        if s not in ("auto", "dynamic", "static"):
            print(f"error: invalid scheduler '{s}' (expected auto, dynamic, or static)", file=sys.stderr)
            return 2

    xdist_modes = _parse_csv_list(args.xdist_modes)
    for dm in xdist_modes:
        if dm not in _ALLOWED_XDIST_MODES:
            print(
                f"error: invalid --xdist-modes value '{dm}' (allowed: {', '.join(_ALLOWED_XDIST_MODES)})",
                file=sys.stderr,
            )
            return 2

    xdist_jobs: list[int] | None = None
    if args.xdist_jobs:
        try:
            xdist_jobs = [int(v) for v in _parse_csv_list(args.xdist_jobs)]
        except ValueError:
            print(f"error: --xdist-jobs must be comma-separated integers: {args.xdist_jobs}", file=sys.stderr)
            return 2
        if any(j < 1 for j in xdist_jobs):
            print("error: --xdist-jobs values must be >= 1", file=sys.stderr)
            return 2

    if args.repeat < 1:
        print("error: --repeat must be >= 1", file=sys.stderr)
        return 2

    work_dir = Path(args.work_dir).resolve()
    results_dir = Path(args.results_dir).resolve()
    cli_pytest_args = parse_extra_pytest_args(args.pytest_args)
    try:
        cli_env = _parse_env_pairs(args.env)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    failures = 0
    for entry in targets:
        repo_raw = entry.get("repo") or entry.get("url")
        if not repo_raw:
            print(f"error: manifest entry missing 'repo': {entry}", file=sys.stderr)
            failures += 1
            continue

        ref = args.ref or entry.get("ref")
        spec = parse_repo_spec(repo_raw, ref_override=ref)
        serial_patterns = [*(entry.get("serial_patterns") or []), *(args.serial_pattern or [])]
        extras = args.extras if args.extras is not None else entry.get("extras")
        dependency_groups = (
            args.dependency_groups
            if args.dependency_groups is not None
            else entry.get("dependency_groups")
        )
        requirements = args.requirements if args.requirements is not None else entry.get("requirements")
        pip_packages = [*(entry.get("pip_packages") or []), *(args.pip_package or [])]
        pytest_args = cli_pytest_args or list(entry.get("pytest_args") or [])
        manifest_env = {str(k): str(v) for k, v in (entry.get("env") or {}).items()}
        env_overrides = {**manifest_env, **cli_env}
        changed_file = args.changed_file if args.changed_file is not None else entry.get("changed_file")
        jobs = args.jobs if args.jobs is not None else int(entry.get("jobs", 4))
        high_jobs = args.high_jobs if args.high_jobs is not None else entry.get("high_jobs")
        manifest_timeout = float(entry.get("timeout", 600.0))
        if args.timeout is not None and args.timeout < manifest_timeout:
            print(
                f"warning: --timeout {args.timeout:g}s overrides higher manifest timeout "
                f"{manifest_timeout:g}s for {spec.slug}",
                file=sys.stderr,
            )
        timeout_secs = args.timeout if args.timeout is not None else manifest_timeout
        skip_seq = args.skip_seq or bool(entry.get("skip_seq", False))

        cfg = RunConfig(
            repo=spec,
            work_dir=work_dir,
            results_dir=results_dir,
            binaries=binaries,
            jobs=jobs,
            high_jobs=high_jobs,
            schedulers=schedulers,
            repeat=args.repeat,
            with_xdist=args.with_xdist,
            xdist_modes=xdist_modes,
            xdist_jobs=xdist_jobs,
            include_no_split=args.include_no_split,
            skip_seq=skip_seq,
            skip_setup=args.skip_setup,
            update_repo=args.update,
            python_version=args.python_version,
            extras=extras,
            dependency_groups=dependency_groups,
            requirements=requirements,
            pip_packages=pip_packages,
            installer=args.installer,
            serial_patterns=serial_patterns,
            pytest_args=pytest_args,
            env_overrides=env_overrides,
            changed_file=changed_file,
            verify_junit=not args.no_verify_junit,
            timeout_secs=timeout_secs,
            dry_run_only=args.dry_run_only,
            require_ac=args.require_ac,
            run_label=args.label,
            notes=args.notes,
        )

        print(f"============================================================")
        try:
            record = run_repo_benchmark(cfg)
            json_path, md_path = save_report(record, results_dir, redact=redact)
            print("")
            print(render_markdown_report(record, redact=redact))
            print(f"Saved JSON: {sanitize_path_str(str(json_path)) if redact else json_path}")
            print(f"Saved MD:   {sanitize_path_str(str(md_path)) if redact else md_path}")
            print("")
            if any(
                (r.get("exit_code") not in (0, None))
                or (r.get("count_match") is False)
                or bool(r.get("stdout_summary_mismatch"))
                or bool(r.get("worker_crashed"))
                for r in record.get("results", [])
            ):
                failures += 1
        except Exception as exc:  # noqa: BLE001
            print(f"error running {spec.slug}: {exc}", file=sys.stderr)
            failures += 1

    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="real-repo-bench",
        description="Reusable orchestrator for testing & benchmarking fast-pytest on real GitHub repos.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("env", help="Show CPU, RAM, OS, power plan, and AC/battery status (if present).")
    p_env.add_argument("--json", action="store_true", help="Print environment info as JSON.")
    p_env.add_argument("--no-redact", action="store_true", help="Include local hostname in output.")
    p_env.set_defaults(func=_cmd_env)

    p_list = sub.add_parser("list", help="List saved benchmark reports.")
    p_list.add_argument("--results-dir", default=str(_DEFAULT_RESULTS_DIR))
    p_list.set_defaults(func=_cmd_list)

    p_cmp = sub.add_parser("compare", help="Compare two saved benchmark JSON reports.")
    p_cmp.add_argument("file_a", help="Baseline JSON report.")
    p_cmp.add_argument("file_b", help="Candidate JSON report.")
    p_cmp.set_defaults(func=_cmd_compare)

    p_run = sub.add_parser("run", help="Clone, set up, discover, and benchmark real GitHub repo(s).")
    p_run.add_argument("repos", nargs="*", help="Repo(s): owner/repo, owner/repo@ref, or GitHub URL.")
    p_run.add_argument("--manifest", help="JSON manifest describing multiple repos & per-repo options.")
    p_run.add_argument("--ref", help="Pin git branch, tag, or commit SHA (overrides manifest/URL).")
    p_run.add_argument("--update", action="store_true", help="Fetch/pull existing clone before running.")
    p_run.add_argument("--work-dir", default=str(_DEFAULT_WORK_DIR), help="Where repos are cloned (default: bench/.repos).")
    p_run.add_argument("--results-dir", default=str(_DEFAULT_RESULTS_DIR), help="Where JSON/MD reports are saved.")
    p_run.add_argument(
        "--binary",
        action="append",
        help="fast-pytest binary as 'path' or 'label=path' (repeatable for A/B version runs).",
    )
    p_run.add_argument("-j", "--jobs", type=int, default=None, help="Primary worker count (default: 4).")
    p_run.add_argument("--high-jobs", type=int, default=None, help="Optional extra warm run at higher -j.")
    p_run.add_argument(
        "--scheduler",
        default="auto",
        help="Comma-separated scheduler modes to run: auto, dynamic, static (default: auto).",
    )
    p_run.add_argument("--repeat", type=int, default=3, help="Samples per step; reports median/min/max/stdev/CV (default: 3).")
    p_run.add_argument("--with-xdist", action="store_true", help="Install & benchmark pytest-xdist across --xdist-modes.")
    p_run.add_argument(
        "--xdist-modes",
        default="load,loadfile,worksteal",
        help="Comma-separated pytest-xdist --dist modes (default: load,loadfile,worksteal).",
    )
    p_run.add_argument(
        "--xdist-jobs",
        default=None,
        help="Optional comma-separated -n worker counts for pytest-xdist (default: uses -j and --high-jobs).",
    )
    p_run.add_argument(
        "--include-no-split",
        action="store_true",
        help="Also run a warm fast-pytest pass with --no-split for outlier comparison.",
    )
    p_run.add_argument("--skip-seq", action="store_true", help="Skip sequential pytest baseline.")
    p_run.add_argument("--skip-setup", action="store_true", help="Skip pip/uv install (reuse existing .venv).")
    p_run.add_argument("--python-version", help="Python version to request from uv/venv (e.g. 3.13).")
    p_run.add_argument("--extras", nargs="*", help="Override pyproject extras to install (e.g. test dev).")
    p_run.add_argument(
        "--dependency-groups",
        nargs="*",
        help="Override PEP 735 [dependency-groups] to install (e.g. tests dev).",
    )
    p_run.add_argument("--requirements", nargs="*", help="Override requirements*.txt files to install.")
    p_run.add_argument(
        "--pip-package",
        action="append",
        default=[],
        help="Extra package spec to install in target venv (repeatable).",
    )
    p_run.add_argument("--installer", choices=("auto", "uv", "pip"), default="auto")
    p_run.add_argument("--serial-pattern", action="append", default=[], help="Extra --serial-pattern (repeatable).")
    p_run.add_argument("--pytest-args", help="Quoted extra args forwarded to pytest (default: '-q').")
    p_run.add_argument(
        "--env",
        action="append",
        default=[],
        help="Environment variable override KEY=VAL for test runs (repeatable).",
    )
    p_run.add_argument("--changed-file", help="Relative file path to touch for a --changed smoke test (auto-restored).")
    p_run.add_argument(
        "--verify-junit",
        action="store_true",
        default=True,
        help="Verify per-test parity via saved JUnit XML reports (enabled by default).",
    )
    p_run.add_argument(
        "--no-verify-junit",
        action="store_true",
        help="Disable JUnit XML injection and fall back to aggregate stdout count parity.",
    )
    p_run.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Per-step timeout in seconds (overrides manifest 'timeout'; default: 600).",
    )
    p_run.add_argument("--dry-run-only", action="store_true", help="Clone, setup, and run --dry-run only.")
    p_run.add_argument("--require-ac", action="store_true", help="Abort if running on battery power.")
    p_run.add_argument("--label", help="Optional tag saved in the report filename and header (e.g. v0.2.2).")
    p_run.add_argument("--notes", help="Optional free-text notes saved in the report.")
    p_run.add_argument(
        "--no-redact",
        action="store_true",
        help="Keep local hostname and absolute home paths in saved JSON/Markdown reports (redacted by default).",
    )
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
