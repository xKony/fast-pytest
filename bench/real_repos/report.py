"""Save JSON/Markdown benchmark reports and compare two saved runs across versions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .env_info import format_env_summary, redact_env_for_sharing, sanitize_path_str
from .parity import format_parity_diff_summary, render_parity_diff_markdown


def _redact_text_fields(obj: Any) -> Any:
    if isinstance(obj, str):
        return sanitize_path_str(obj)
    if isinstance(obj, list):
        return [_redact_text_fields(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _redact_text_fields(v) for k, v in obj.items()}
    return obj


def redact_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a benchmark record stripped of hostname and local home paths."""
    redacted = _redact_text_fields(record)
    if isinstance(redacted.get("env"), dict):
        redacted["env"] = redact_env_for_sharing(redacted["env"])
    return redacted


def _fmt_counts(counts: dict[str, int] | None) -> str:
    if not counts:
        return "-"
    parts = []
    for key in (
        "passed",
        "failed",
        "errors",
        "skipped",
        "xfailed",
        "xpassed",
        "subtests_passed",
        "subtests_failed",
    ):
        val = counts.get(key)
        if val:
            label = key.replace("_", " ")
            parts.append(f"{val} {label}")
    return ", ".join(parts) if parts else "-"


def _fmt_cache_state(state: dict[str, Any] | None) -> str:
    if not state:
        return "-"
    if not state.get("exists"):
        return "missing"
    if state.get("parse_error"):
        return "invalid"
    base = f"{state.get('file_entries', 0)}f/{state.get('test_entries', 0)}t"
    param_entries = state.get("param_entries", 0)
    if param_entries:
        return f"{base}/{param_entries}p"
    return base


def render_markdown_report(record: dict[str, Any], *, redact: bool = True) -> str:
    """Render a benchmark run dictionary as a clean Markdown report."""
    data = redact_record(record) if redact else record
    repo = data.get("repo", {})
    env = data.get("env", {})
    venv = data.get("venv", {})
    py_vers = venv.get("versions", {})
    results = data.get("results", [])

    title = f"# fast-pytest real-repo report: `{repo.get('slug', 'unknown')}`"
    if data.get("run_label"):
        title += f" ({data['run_label']})"

    lines = [
        title,
        "",
        f"- **Timestamp (UTC)**: `{env.get('timestamp_utc')}`",
        f"- **Repo**: `{repo.get('slug')}` @ `{repo.get('short_sha')}` ({repo.get('branch')})",
        f"- **Python / pytest**: `{py_vers.get('python')}` / `{py_vers.get('pytest')}` (xdist: `{py_vers.get('pytest_xdist') or 'none'}`)",
    ]
    plugins = py_vers.get("pytest_plugins") or {}
    if isinstance(plugins, dict) and plugins:
        shown = [f"{k} {v}" for k, v in list(plugins.items())[:15]]
        extra = f" (+{len(plugins) - 15} more)" if len(plugins) > 15 else ""
        lines.append(f"- **Pytest plugins**: {', '.join(shown)}{extra}")
    env_overrides = data.get("config", {}).get("env_overrides") or {}
    if isinstance(env_overrides, dict) and env_overrides:
        pairs = [f"`{k}={v}`" for k, v in sorted(env_overrides.items())]
        lines.append(f"- **Env overrides**: {', '.join(pairs)}")
    if data.get("notes"):
        lines.append(f"- **Notes**: {data['notes']}")

    lines.extend(["", "## Environment & Power", "", "```text", format_env_summary(env), "```"])

    bins = data.get("config", {}).get("binaries", [])
    if bins:
        lines.extend(["", "## Binaries", ""])
        for b in bins:
            sha = (b.get("sha256") or "")[:12]
            lines.append(f"- **{b['label']}**: `{b.get('version') or 'unknown'}` (`{b['path']}`, sha256 `{sha}`)")

    dry_runs = data.get("dry_runs", {})
    if dry_runs:
        lines.extend(["", "## Discovery / Dry-run Summary", ""])
        for lbl, dr in dry_runs.items():
            summary_bits = []
            if dr.get("test_files") is not None:
                summary_bits.append(f"{dr['test_files']} files")
            if dr.get("parallel_shards") is not None:
                summary_bits.append(f"{dr['parallel_shards']} parallel shards")
            if dr.get("serial_items") is not None:
                summary_bits.append(f"{dr['serial_items']} serial")
            if dr.get("scheduler"):
                summary_bits.append(f"scheduler: {dr['scheduler']}")
            if dr.get("workers"):
                summary_bits.append(f"workers: {dr['workers']}")
            lines.append(f"- **{lbl}**: " + (" | ".join(summary_bits) if summary_bits else f"exit {dr.get('exit_code')}"))

    if results:
        lines.extend(
            [
                "",
                "## Results",
                "",
                "| Step | Wall (s) | Speedup | Exit | Sys CPU avg/peak | Proc CPU (s / cores) | Peak RAM | Counts | Parity | Flags |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | :---: | --- |",
            ]
        )
        for r in results:
            speedup = f"{r['speedup_vs_seq']:.2f}x" if r.get("speedup_vs_seq") is not None else "-"
            cpu = (
                f"{r['cpu_avg_pct']:.1f}% / {r['cpu_peak_pct']:.1f}%"
                if r.get("cpu_avg_pct") is not None
                else "-"
            )
            if r.get("proc_cpu_seconds") is not None:
                cores = r.get("proc_cpu_avg_cores")
                proc_cpu = (
                    f"{r['proc_cpu_seconds']:.2f}s ({cores:.2f}c)"
                    if cores is not None
                    else f"{r['proc_cpu_seconds']:.2f}s"
                )
            else:
                proc_cpu = "-"
            peak_ram = f"{r['peak_ram_mb']:.1f} MB" if r.get("peak_ram_mb") is not None else "-"
            match_val = r.get("count_match")
            if r.get("baseline_flaky"):
                parity = "FLAKY"
            elif match_val is True:
                parity = "OK"
            elif match_val is False:
                parity = format_parity_diff_summary(r.get("parity_diff")) if r.get("parity_diff") else "MISMATCH"
            else:
                parity = "-"
            flags: list[str] = []
            if r.get("timed_out"):
                flags.append("TIMEOUT")
            if r.get("power_changed"):
                flags.append("POWER_CHANGED")
            if r.get("not_warm"):
                flags.append("NOT_WARM")
            if r.get("worker_crashed"):
                flags.append("WORKER_CRASH")
            if r.get("stdout_summary_mismatch"):
                flags.append("STDOUT_SUMMARY_MISMATCH")
            if r.get("non_median_mismatch"):
                flags.append("NON_MEDIAN_MISMATCH")
            ss = (r.get("scheduler_info") or {}).get("shard_stats") or {}
            if ss.get("imbalance_ratio") is not None:
                flags.append(f"skew {ss['imbalance_ratio']:.2f}x")
            if r.get("repeat_stats"):
                rs = r["repeat_stats"]
                flags.append(
                    f"med of {rs['count']} (min {rs['min_seconds']:.2f}, max {rs['max_seconds']:.2f}, ±{rs['stdev_seconds']:.2f}s, CV {rs['cv_pct']:.1f}%)"
                )
            exit_str = str(r.get("exit_code"))
            lines.append(
                f"| {r['label']} | {r['wall_seconds']:.2f} | {speedup} | {exit_str} | {cpu} | {proc_cpu} | {peak_ram} | {_fmt_counts(r.get('counts'))} | {parity} | {', '.join(flags) or '-'} |"
            )

        sched_rows: list[str] = []
        for r in results:
            si = r.get("scheduler_info")
            if not si and r.get("cache_before") is None and r.get("cache_after") is None:
                continue
            si = si or {}
            sched_used = si.get("scheduler_used") or "-"
            notes_parts: list[str] = []
            if si.get("split_summary"):
                notes_parts.append(si["split_summary"])
            if si.get("serial_file_count"):
                notes_parts.append(f"{si['serial_file_count']} serial files")
            if r.get("not_warm"):
                notes_parts.append("NOT_WARM")
            cache_str = f"{_fmt_cache_state(r.get('cache_before'))} -> {_fmt_cache_state(r.get('cache_after'))}"
            ss = si.get("shard_stats") or {}
            if ss.get("min_seconds") is not None and ss.get("max_seconds") is not None:
                skew = f" ({ss['imbalance_ratio']:.2f}x)" if ss.get("imbalance_ratio") is not None else ""
                bal_str = f"{ss['min_seconds']:.2f}–{ss['max_seconds']:.2f}s{skew}"
            else:
                bal_str = "-"
            serial_str = f"{ss['serial_seconds']:.2f}s" if ss.get("serial_seconds") is not None else "-"
            crash_str = f"{len(r['worker_crashes'])} crash(es)" if r.get("worker_crashes") else "-"
            sched_rows.append(
                f"| {r['label']} | {sched_used} | {', '.join(notes_parts) or '-'} | {cache_str} | {bal_str} | {serial_str} | {crash_str} |"
            )
        if sched_rows:
            lines.extend(
                [
                    "",
                    "## Scheduler & Shard Balance",
                    "",
                    "| Step | Actual Scheduler | Details | Cache (before → after) | Parallel min–max (skew) | Serial | Crashes |",
                    "| --- | --- | --- | --- | ---: | ---: | --- |",
                    *sched_rows,
                ]
            )

        diag_sections: list[str] = []
        for r in results:
            if r.get("baseline_flaky") or r.get("count_match") is False:
                diff = r.get("parity_diff")
                if diff is not None:
                    heading = (
                        f"{r['label']} (baseline flaky across trials)"
                        if r.get("baseline_flaky")
                        else r["label"]
                    )
                    diag_sections.extend(
                        render_parity_diff_markdown(
                            heading,
                            diff,
                            junit_file=r.get("parity_junit_file"),
                            baseline_junit_file=r.get("baseline_junit_file"),
                        )
                    )
                else:
                    diag_sections.extend(
                        [
                            f"### {r['label']}",
                            "",
                            f"- **Summary**: `{'BASELINE FLAKY' if r.get('baseline_flaky') else 'COUNT MISMATCH'}` (no per-test JUnit XML diff available)",
                        ]
                    )
                    if r.get("parity_trials"):
                        diag_sections.append(f"- **Trials**: {', '.join(r['parity_trials'])}")
                    diag_sections.append("")
                if r.get("parity_trials") and diff is not None:
                    # Insert per-trial summary line right after the heading bullet block.
                    diag_sections.insert(len(diag_sections) - 1, f"- **Trials**: {', '.join(r['parity_trials'])}")

            if r.get("stdout_summary_mismatch"):
                sd = r.get("stdout_summary_diff") or {}
                diag_sections.extend(
                    [
                        f"### {r['label']} (stdout summary != JUnit XML)",
                        "",
                        f"- **Trial**: run {sd.get('trial_index', '?')} of {sd.get('trial_count', '?')}",
                        f"- **Stdout line**: `{sd.get('stdout_line') or '-'}`",
                        f"- **Stdout counts**: {_fmt_counts(sd.get('stdout_counts'))}",
                        f"- **JUnit XML counts**: {_fmt_counts(sd.get('junit_counts'))}",
                    ]
                )
                if sd.get("log_file"):
                    diag_sections.append(f"- **Log**: `{sd['log_file']}`")
                if sd.get("junit_file"):
                    diag_sections.append(f"- **JUnit XML**: `{sd['junit_file']}`")
                diag_sections.append("")

            if r.get("not_warm"):
                diag_sections.extend(
                    [
                        f"### {r['label']} (not warm)",
                        "",
                        f"- **Reason**: {r.get('not_warm_reason') or 'cache missing or empty before warm run'}",
                        "",
                    ]
                )

            if r.get("worker_crashes"):
                diag_sections.extend([f"### {r['label']} (worker crash)", ""])
                for line in r["worker_crashes"]:
                    diag_sections.append(f"- `{line}`")
                if r.get("log_file"):
                    diag_sections.append(f"- **Log**: `{r['log_file']}`")
                diag_sections.append("")
        if diag_sections:
            lines.extend(["", "## Parity Diagnostics", "", *diag_sections])
        elif data.get("config", {}).get("verify_junit") is False:
            lines.extend(
                [
                    "",
                    "> Note: `--no-verify-junit` was set; parity was checked by aggregate counts only.",
                ]
            )

    lines.append("")
    return "\n".join(lines)


def save_report(
    record: dict[str, Any],
    results_dir: Path,
    *,
    redact: bool = True,
) -> tuple[Path, Path]:
    """Persist benchmark record as JSON and sibling Markdown file."""
    data = redact_record(record) if redact else record
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = (
        data.get("env", {})
        .get("timestamp_utc", "run")
        .replace(":", "")
        .replace("-", "")
        .replace("+0000", "Z")
    )
    repo = data.get("repo", {})
    owner_repo = repo.get("slug", "repo").replace("/", "__")
    short_sha = repo.get("short_sha", "unknown")
    label_suffix = ""
    if data.get("run_label"):
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in data["run_label"])
        label_suffix = f"_{safe}"

    stem = f"{ts}_{owner_repo}_{short_sha}{label_suffix}"
    json_path = results_dir / f"{stem}.json"
    md_path = results_dir / f"{stem}.md"

    json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(data, redact=False), encoding="utf-8")
    return json_path, md_path


def load_report(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def list_reports(results_dir: Path) -> list[dict[str, Any]]:
    if not results_dir.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for fp in sorted(results_dir.glob("*.json"), reverse=True):
        try:
            data = load_report(fp)
        except (OSError, ValueError):
            continue
        env = data.get("env", {})
        pwr = env.get("power", {})
        repo = data.get("repo", {})
        bins = data.get("config", {}).get("binaries", [])
        entries.append(
            {
                "file": str(fp),
                "name": fp.name,
                "timestamp": env.get("timestamp_utc"),
                "repo": f"{repo.get('slug')}@{repo.get('short_sha')}",
                "power": f"{pwr.get('source')} ({pwr.get('plan_name') or '?'})",
                "binaries": ", ".join(b.get("version") or b.get("label") for b in bins),
                "label": data.get("run_label") or "",
            }
        )
    return entries


def _normalize_step_key(step: dict[str, Any]) -> str:
    kind = step.get("kind")
    if kind == "fast-pytest":
        suffix = ", --no-split" if step.get("no_split") else ""
        return f"fast-pytest -j {step.get('jobs')} ({step.get('scheduler')}, {step.get('cache')}{suffix})"
    if kind == "xdist":
        dm = step.get("dist_mode")
        return f"pytest-xdist -n {step.get('jobs')} --dist {dm}" if dm else f"pytest-xdist -n {step.get('jobs')}"
    if kind == "changed":
        return f"fast-pytest --changed ({step.get('changed_file')})"
    return step.get("label", "unknown")


def compare_runs(run_a: dict[str, Any], run_b: dict[str, Any]) -> str:
    """Compare two saved benchmark JSON records and flag environment or power drift."""
    lines: list[str] = ["=== fast-pytest run comparison ==="]

    repo_a, repo_b = run_a.get("repo", {}), run_b.get("repo", {})
    env_a, env_b = run_a.get("env", {}), run_b.get("env", {})
    pwr_a, pwr_b = env_a.get("power", {}), env_b.get("power", {})
    cpu_a, cpu_b = env_a.get("cpu", {}), env_b.get("cpu", {})

    lines.append(
        f"A: {repo_a.get('slug')}@{repo_a.get('short_sha')} | {env_a.get('timestamp_utc')} | "
        f"{pwr_a.get('source')}/{pwr_a.get('plan_name')}/{pwr_a.get('overlay_mode') or '-'}"
    )
    lines.append(
        f"B: {repo_b.get('slug')}@{repo_b.get('short_sha')} | {env_b.get('timestamp_utc')} | "
        f"{pwr_b.get('source')}/{pwr_b.get('plan_name')}/{pwr_b.get('overlay_mode') or '-'}"
    )

    drift_warnings: list[str] = []
    if repo_a.get("sha") != repo_b.get("sha"):
        drift_warnings.append("Target repo commit SHA differs between A and B.")
    if cpu_a.get("model") != cpu_b.get("model"):
        drift_warnings.append("CPU model differs between A and B.")
    if pwr_a.get("source") != pwr_b.get("source"):
        drift_warnings.append(
            f"Power source differs: A={pwr_a.get('source')} vs B={pwr_b.get('source')}."
        )
    if pwr_a.get("plan_name") != pwr_b.get("plan_name"):
        drift_warnings.append(
            f"Power plan differs: A='{pwr_a.get('plan_name')}' vs B='{pwr_b.get('plan_name')}'."
        )
    if pwr_a.get("overlay_mode") != pwr_b.get("overlay_mode"):
        drift_warnings.append(
            f"Power mode overlay differs: A='{pwr_a.get('overlay_mode')}' vs B='{pwr_b.get('overlay_mode')}'."
        )
    py_a = run_a.get("venv", {}).get("versions", {})
    py_b = run_b.get("venv", {}).get("versions", {})
    if py_a.get("python") != py_b.get("python") or py_a.get("pytest") != py_b.get("pytest"):
        drift_warnings.append(
            f"Python/pytest differs: A=({py_a.get('python')}/{py_a.get('pytest')}) vs B=({py_b.get('python')}/{py_b.get('pytest')})."
        )
    env_ov_a = run_a.get("config", {}).get("env_overrides") or {}
    env_ov_b = run_b.get("config", {}).get("env_overrides") or {}
    if env_ov_a != env_ov_b:
        drift_warnings.append(f"Env overrides differ: A={env_ov_a} vs B={env_ov_b}.")

    if drift_warnings:
        lines.append("")
        lines.append("Environment / power drift warnings:")
        for w in drift_warnings:
            lines.append(f"  [WARN] {w}")

    map_a = {_normalize_step_key(s): s for s in run_a.get("results", [])}
    map_b = {_normalize_step_key(s): s for s in run_b.get("results", [])}
    keys = list(dict.fromkeys([*map_a.keys(), *map_b.keys()]))

    has_ram = any(
        (s.get("peak_ram_mb") is not None)
        for s in [*map_a.values(), *map_b.values()]
    )
    if has_ram:
        lines.extend(
            ["", f"{'Step':<48} {'A (s)':>8} {'B (s)':>8} {'Delta':>10} {'Change':>9} {'Peak RAM (A->B)':>24}  Status"]
        )
        lines.append("-" * 124)
    else:
        lines.extend(["", f"{'Step':<48} {'A (s)':>8} {'B (s)':>8} {'Delta':>10} {'Change':>9}  Status"])
        lines.append("-" * 98)
    for k in keys:
        sa = map_a.get(k)
        sb = map_b.get(k)
        ta = sa["wall_seconds"] if sa else None
        tb = sb["wall_seconds"] if sb else None
        ta_str = f"{ta:.2f}" if ta is not None else "-"
        tb_str = f"{tb:.2f}" if tb is not None else "-"
        if ta is not None and tb is not None and ta > 0:
            delta = tb - ta
            pct = (delta / ta) * 100.0
            delta_str = f"{delta:+.2f}s"
            pct_str = f"{pct:+.1f}%"
        else:
            delta_str = "-"
            pct_str = "-"
        ram_str = ""
        if has_ram:
            ra = sa.get("peak_ram_mb") if sa else None
            rb = sb.get("peak_ram_mb") if sb else None
            if ra is not None and rb is not None and ra > 0:
                ram_pct = ((rb - ra) / ra) * 100.0
                ram_cell = f"{ra:.0f}->{rb:.0f}MB ({ram_pct:+.1f}%)"
            elif ra is not None:
                ram_cell = f"{ra:.0f}->-MB"
            elif rb is not None:
                ram_cell = f"->{rb:.0f}MB"
            else:
                ram_cell = "-"
            ram_str = f" {ram_cell:>24}"
        ea = sa.get("exit_code") if sa else "-"
        eb = sb.get("exit_code") if sb else "-"
        status = f"exit {ea}->{eb}"
        if sb and sb.get("count_match") is False:
            status += " [B parity mismatch]"
        if sb and sb.get("stdout_summary_mismatch"):
            status += " [B stdout!=junit]"
        if (sa and sa.get("not_warm")) or (sb and sb.get("not_warm")):
            status += " [NOT_WARM]"
        if sb and sb.get("worker_crashed"):
            status += " [B crash]"
        if sa and sb and sa.get("counts") != sb.get("counts"):
            status += " [counts differ]"
        lines.append(f"{k:<48} {ta_str:>8} {tb_str:>8} {delta_str:>10} {pct_str:>9}{ram_str}  {status}")

    return "\n".join(lines)
