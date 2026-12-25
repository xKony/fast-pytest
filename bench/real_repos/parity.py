"""Per-test JUnit XML parsing, diffing, and Markdown formatting for parity checks."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

_DEFAULT_MAX_ITEMS = 50
_OUTCOME_ORDER = ("passed", "failed", "errors", "skipped", "xfailed", "xpassed")


def _testcase_id(elem: ET.Element) -> str:
    classname = (elem.attrib.get("classname") or "").strip()
    name = (elem.attrib.get("name") or "").strip() or "<unnamed>"
    if classname:
        return f"{classname}::{name}"
    file_attr = (elem.attrib.get("file") or "").strip()
    if file_attr:
        return f"{file_attr}::{name}"
    return name


def _testcase_outcome(elem: ET.Element) -> tuple[str, str | None]:
    """Classify a single <testcase> element into (outcome, optional_detail)."""
    error_el = elem.find("error")
    if error_el is not None:
        return "error", _short_message(error_el)
    failure_el = elem.find("failure")
    if failure_el is not None:
        return "failed", _short_message(failure_el)
    skipped_el = elem.find("skipped")
    if skipped_el is not None:
        skip_type = (skipped_el.attrib.get("type") or "").strip().lower()
        if skip_type == "pytest.xfail":
            return "xfailed", _short_message(skipped_el)
        return "skipped", _short_message(skipped_el)
    return "passed", None


def _short_message(elem: ET.Element, max_len: int = 160) -> str | None:
    msg = (elem.attrib.get("message") or "").strip()
    if not msg and elem.text:
        for line in elem.text.splitlines():
            stripped = line.strip()
            if stripped:
                msg = stripped
                break
    if not msg:
        return None
    msg = " ".join(msg.split())
    if len(msg) > max_len:
        return msg[: max_len - 3] + "..."
    return msg


def parse_junit_report(junit_path: Path) -> dict[str, Any] | None:
    """Parse per-test outcomes and exact aggregate counts from a JUnit XML file."""
    if not junit_path.is_file():
        return None
    try:
        tree = ET.parse(junit_path)
    except (OSError, ET.ParseError):
        return None

    root = tree.getroot()
    cases: dict[str, list[str]] = {}
    details: dict[str, str] = {}
    counts: dict[str, int] = {
        "total": 0,
        "passed": 0,
        "failed": 0,
        "errors": 0,
        "skipped": 0,
        "xfailed": 0,
    }

    saw_any_suite = root.tag in ("testsuite", "testsuites") or root.find("testsuite") is not None
    if not saw_any_suite:
        return None

    for tc in root.iter("testcase"):
        test_id = _testcase_id(tc)
        outcome, detail = _testcase_outcome(tc)
        cases.setdefault(test_id, []).append(outcome)
        if detail and test_id not in details:
            details[test_id] = detail
        counts["total"] += 1
        if outcome == "error":
            counts["errors"] += 1
        elif outcome in counts:
            counts[outcome] += 1

    duplicates = {tid: len(outs) for tid, outs in cases.items() if len(outs) > 1}
    return {
        "counts": counts,
        "cases": cases,
        "details": details,
        "duplicates": duplicates,
    }


def _sorted_outcomes(outcomes: list[str]) -> list[str]:
    return sorted(outcomes)


def _cap_list(items: list[Any], max_items: int) -> tuple[list[Any], bool]:
    if len(items) > max_items:
        return items[:max_items], True
    return items, False


def diff_junit_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_items: int = _DEFAULT_MAX_ITEMS,
) -> dict[str, Any]:
    """Compare per-test identity, multiplicity, and outcomes between two JUnit reports."""
    base_cases: dict[str, list[str]] = baseline.get("cases") or {}
    cand_cases: dict[str, list[str]] = candidate.get("cases") or {}
    cand_details: dict[str, str] = candidate.get("details") or {}
    base_details: dict[str, str] = baseline.get("details") or {}

    base_ids = set(base_cases.keys())
    cand_ids = set(cand_cases.keys())

    missing_all = sorted(base_ids - cand_ids)
    extra_all = sorted(cand_ids - base_ids)

    duplicates_all: list[dict[str, Any]] = []
    under_reported_all: list[dict[str, Any]] = []
    mismatches_all: list[dict[str, Any]] = []

    for tid in sorted(base_ids & cand_ids):
        b_outs = _sorted_outcomes(base_cases[tid])
        c_outs = _sorted_outcomes(cand_cases[tid])
        if len(c_outs) > len(b_outs):
            duplicates_all.append(
                {"id": tid, "baseline": len(b_outs), "candidate": len(c_outs)}
            )
        elif len(c_outs) < len(b_outs):
            under_reported_all.append(
                {"id": tid, "baseline": len(b_outs), "candidate": len(c_outs)}
            )
        elif b_outs != c_outs:
            entry: dict[str, Any] = {
                "id": tid,
                "baseline": b_outs,
                "candidate": c_outs,
            }
            detail = cand_details.get(tid) or base_details.get(tid)
            if detail:
                entry["detail"] = detail
            mismatches_all.append(entry)

    # Also record extra tests that ran more than once themselves.
    for tid in extra_all:
        c_len = len(cand_cases[tid])
        if c_len > 1:
            duplicates_all.append({"id": tid, "baseline": 0, "candidate": c_len})

    missing, t1 = _cap_list(missing_all, max_items)
    extra, t2 = _cap_list(extra_all, max_items)
    duplicates, t3 = _cap_list(duplicates_all, max_items)
    under_reported, t4 = _cap_list(under_reported_all, max_items)
    mismatches, t5 = _cap_list(mismatches_all, max_items)

    exact_match = not (
        missing_all
        or extra_all
        or duplicates_all
        or under_reported_all
        or mismatches_all
    )

    return {
        "exact_match": exact_match,
        "baseline_total": baseline.get("counts", {}).get("total", sum(len(v) for v in base_cases.values())),
        "candidate_total": candidate.get("counts", {}).get("total", sum(len(v) for v in cand_cases.values())),
        "missing_count": len(missing_all),
        "extra_count": len(extra_all),
        "duplicate_count": len(duplicates_all),
        "under_reported_count": len(under_reported_all),
        "mismatch_count": len(mismatches_all),
        "missing": missing,
        "extra": extra,
        "duplicates": duplicates,
        "under_reported": under_reported,
        "mismatches": mismatches,
        "truncated": t1 or t2 or t3 or t4 or t5,
    }


def format_parity_diff_summary(diff: dict[str, Any] | None) -> str:
    """Format a compact one-line summary of a parity diff."""
    if diff is None:
        return "-"
    if diff.get("exact_match"):
        return "OK"
    parts: list[str] = []
    if diff.get("missing_count"):
        parts.append(f"missing: {diff['missing_count']}")
    if diff.get("extra_count"):
        parts.append(f"extra: {diff['extra_count']}")
    if diff.get("duplicate_count"):
        parts.append(f"dup: {diff['duplicate_count']}")
    if diff.get("under_reported_count"):
        parts.append(f"under: {diff['under_reported_count']}")
    if diff.get("mismatch_count"):
        parts.append(f"flipped: {diff['mismatch_count']}")
    if not parts:
        return "MISMATCH"
    return f"MISMATCH ({', '.join(parts)})"


def _fmt_outcomes(outs: list[str]) -> str:
    return "/".join(outs)


def render_parity_diff_markdown(
    heading: str,
    diff: dict[str, Any],
    *,
    junit_file: str | None = None,
    baseline_junit_file: str | None = None,
    max_show: int = 20,
) -> list[str]:
    """Render detailed per-test parity mismatches as Markdown lines."""
    lines: list[str] = [f"### {heading}", ""]
    lines.append(
        f"- **Summary**: `{format_parity_diff_summary(diff)}` "
        f"(baseline {diff.get('baseline_total', '?')} vs candidate {diff.get('candidate_total', '?')} testcases)"
    )
    if diff.get("trial_index"):
        lines.append(f"- **Source trial**: run {diff['trial_index']} of {diff.get('trial_count', '?')}")
    if baseline_junit_file:
        lines.append(f"- **Baseline JUnit XML**: `{baseline_junit_file}`")
    if junit_file:
        lines.append(f"- **Candidate JUnit XML**: `{junit_file}`")

    missing = diff.get("missing") or []
    if missing:
        lines.append(f"- **Missing in candidate** ({diff.get('missing_count', len(missing))}):")
        for tid in missing[:max_show]:
            lines.append(f"  - `{tid}`")
        rem = diff.get("missing_count", len(missing)) - min(len(missing), max_show)
        if rem > 0:
            lines.append(f"  - ... and {rem} more (inspect JUnit XML)")

    extra = diff.get("extra") or []
    if extra:
        lines.append(f"- **Extra in candidate** ({diff.get('extra_count', len(extra))}):")
        for tid in extra[:max_show]:
            lines.append(f"  - `{tid}`")
        rem = diff.get("extra_count", len(extra)) - min(len(extra), max_show)
        if rem > 0:
            lines.append(f"  - ... and {rem} more (inspect JUnit XML)")

    duplicates = diff.get("duplicates") or []
    if duplicates:
        lines.append(f"- **Duplicate executions** ({diff.get('duplicate_count', len(duplicates))}):")
        for item in duplicates[:max_show]:
            lines.append(
                f"  - `{item['id']}` (baseline {item['baseline']}x vs candidate {item['candidate']}x)"
            )
        rem = diff.get("duplicate_count", len(duplicates)) - min(len(duplicates), max_show)
        if rem > 0:
            lines.append(f"  - ... and {rem} more (inspect JUnit XML)")

    under_reported = diff.get("under_reported") or []
    if under_reported:
        lines.append(f"- **Fewer executions than baseline** ({diff.get('under_reported_count', len(under_reported))}):")
        for item in under_reported[:max_show]:
            lines.append(
                f"  - `{item['id']}` (baseline {item['baseline']}x vs candidate {item['candidate']}x)"
            )
        rem = diff.get("under_reported_count", len(under_reported)) - min(len(under_reported), max_show)
        if rem > 0:
            lines.append(f"  - ... and {rem} more (inspect JUnit XML)")

    mismatches = diff.get("mismatches") or []
    if mismatches:
        lines.append(f"- **Outcome mismatches** ({diff.get('mismatch_count', len(mismatches))}):")
        for item in mismatches[:max_show]:
            detail = f" — {item['detail']}" if item.get("detail") else ""
            lines.append(
                f"  - `{item['id']}`: `{_fmt_outcomes(item['baseline'])}` -> `{_fmt_outcomes(item['candidate'])}`{detail}"
            )
        rem = diff.get("mismatch_count", len(mismatches)) - min(len(mismatches), max_show)
        if rem > 0:
            lines.append(f"  - ... and {rem} more (inspect JUnit XML)")

    lines.append("")
    return lines


def counts_signature(counts: dict[str, int] | None) -> tuple[int, ...] | None:
    """Return a canonical outcome count tuple including xfailed and xpassed."""
    if not counts:
        return None
    return tuple(counts.get(k, 0) for k in _OUTCOME_ORDER)


def normalize_counts_for_junit_comparison(
    counts: dict[str, int] | None,
) -> dict[str, int] | None:
    """Normalize pytest stdout counts to match JUnit XML aggregate semantics.

    Pytest reports xpassed tests as plain ``<testcase>`` elements with no
    ``<skipped>`` child, so ``parse_junit_report`` counts them as passed, while
    the stdout summary lists ``xpassed=N`` separately and excludes them from
    ``passed``. Fold ``xpassed`` into ``passed`` and drop the slot so the two
    representations compare equal.
    """
    if counts is None:
        return None
    normalized = {k: v for k, v in counts.items() if k != "xpassed"}
    xpassed = counts.get("xpassed", 0)
    if xpassed:
        normalized["passed"] = normalized.get("passed", 0) + xpassed
    return normalized


def has_junitxml_flag(pytest_args: list[str]) -> bool:
    """Return True if the user already forwarded --junitxml / --junit-xml."""
    for arg in pytest_args:
        if arg in ("--junitxml", "--junit-xml"):
            return True
        if arg.startswith("--junitxml=") or arg.startswith("--junit-xml="):
            return True
    return False
