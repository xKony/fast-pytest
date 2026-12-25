"""Unit tests for bench/real_repos per-test parity diagnostics."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_PKG_PARENT = Path(__file__).resolve().parent.parent
if str(_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(_PKG_PARENT))

from real_repos.parity import (  # noqa: E402
    counts_signature,
    diff_junit_reports,
    format_parity_diff_summary,
    has_junitxml_flag,
    normalize_counts_for_junit_comparison,
    parse_junit_report,
    render_parity_diff_markdown,
)
from real_repos.report import render_markdown_report  # noqa: E402
from real_repos.runner import _evaluate_step_parity, _strip_internal_fields  # noqa: E402


def _write_xml(directory: Path, name: str, body: str) -> Path:
    path = directory / name
    path.write_text(f'<?xml version="1.0" encoding="utf-8"?>{body}', encoding="utf-8")
    return path


class TestJunitParity(unittest.TestCase):
    def test_exact_match_and_outcome_classification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            xml = """<testsuites><testsuite name="pytest" tests="5" failures="1" errors="1" skipped="2">
                <testcase classname="pkg.test_a" name="test_pass" time="0.01" />
                <testcase classname="pkg.test_a" name="test_fail" time="0.01">
                    <failure message="AssertionError: boom">trace</failure>
                </testcase>
                <testcase classname="pkg.test_a" name="test_err" time="0.01">
                    <error message="RuntimeError: setup">trace</error>
                </testcase>
                <testcase classname="pkg.test_a" name="test_skip" time="0.01">
                    <skipped type="pytest.skip" message="skip reason" />
                </testcase>
                <testcase classname="pkg.test_a" name="test_xfail" time="0.01">
                    <skipped type="pytest.xfail" message="known bug" />
                </testcase>
            </testsuite></testsuites>"""
            p1 = _write_xml(d, "base.xml", xml)
            p2 = _write_xml(d, "cand.xml", xml)
            r1 = parse_junit_report(p1)
            r2 = parse_junit_report(p2)
            assert r1 is not None and r2 is not None
            self.assertEqual(
                r1["counts"],
                {"total": 5, "passed": 1, "failed": 1, "errors": 1, "skipped": 1, "xfailed": 1},
            )
            diff = diff_junit_reports(r1, r2)
            self.assertTrue(diff["exact_match"])
            self.assertEqual(format_parity_diff_summary(diff), "OK")

    def test_swapped_pass_fail_caught_despite_identical_counts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            base_xml = """<testsuite tests="2" failures="1" errors="0" skipped="0">
                <testcase classname="pkg.test_a" name="test_one" time="0.01" />
                <testcase classname="pkg.test_a" name="test_two" time="0.01">
                    <failure message="AssertionError: two failed" />
                </testcase>
            </testsuite>"""
            cand_xml = """<testsuite tests="2" failures="1" errors="0" skipped="0">
                <testcase classname="pkg.test_a" name="test_one" time="0.01">
                    <failure message="AssertionError: one failed" />
                </testcase>
                <testcase classname="pkg.test_a" name="test_two" time="0.01" />
            </testsuite>"""
            base = parse_junit_report(_write_xml(d, "base.xml", base_xml))
            cand = parse_junit_report(_write_xml(d, "cand.xml", cand_xml))
            assert base is not None and cand is not None
            # Aggregate counts are identical!
            self.assertEqual(counts_signature(base["counts"]), counts_signature(cand["counts"]))
            diff = diff_junit_reports(base, cand)
            self.assertFalse(diff["exact_match"])
            self.assertEqual(diff["mismatch_count"], 2)
            flipped_ids = [m["id"] for m in diff["mismatches"]]
            self.assertEqual(flipped_ids, ["pkg.test_a::test_one", "pkg.test_a::test_two"])
            self.assertEqual(diff["mismatches"][0]["baseline"], ["passed"])
            self.assertEqual(diff["mismatches"][0]["candidate"], ["failed"])
            self.assertEqual(format_parity_diff_summary(diff), "MISMATCH (flipped: 2)")

    def test_missing_and_duplicate_caught_despite_identical_total(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            base_xml = """<testsuite tests="2" failures="0" errors="0" skipped="0">
                <testcase classname="pkg.test_a" name="test_one" time="0.01" />
                <testcase classname="pkg.test_a" name="test_two" time="0.01" />
            </testsuite>"""
            cand_xml = """<testsuite tests="2" failures="0" errors="0" skipped="0">
                <testcase classname="pkg.test_a" name="test_one" time="0.01" />
                <testcase classname="pkg.test_a" name="test_one" time="0.01" />
            </testsuite>"""
            base = parse_junit_report(_write_xml(d, "base.xml", base_xml))
            cand = parse_junit_report(_write_xml(d, "cand.xml", cand_xml))
            assert base is not None and cand is not None
            self.assertEqual(counts_signature(base["counts"]), counts_signature(cand["counts"]))
            diff = diff_junit_reports(base, cand)
            self.assertFalse(diff["exact_match"])
            self.assertEqual(diff["missing"], ["pkg.test_a::test_two"])
            self.assertEqual(
                diff["duplicates"],
                [{"id": "pkg.test_a::test_one", "baseline": 1, "candidate": 2}],
            )
            self.assertEqual(format_parity_diff_summary(diff), "MISMATCH (missing: 1, dup: 1)")

    def test_extra_and_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            base = parse_junit_report(
                _write_xml(
                    d,
                    "base.xml",
                    '<testsuite tests="1"><testcase classname="t" name="keep" /></testsuite>',
                )
            )
            extras = "".join(f'<testcase classname="t" name="extra_{i}" />' for i in range(5))
            cand = parse_junit_report(
                _write_xml(
                    d,
                    "cand.xml",
                    f'<testsuite tests="6"><testcase classname="t" name="keep" />{extras}</testsuite>',
                )
            )
            assert base is not None and cand is not None
            diff = diff_junit_reports(base, cand, max_items=2)
            self.assertFalse(diff["exact_match"])
            self.assertTrue(diff["truncated"])
            self.assertEqual(diff["extra_count"], 5)
            self.assertEqual(len(diff["extra"]), 2)
            md = "\n".join(render_parity_diff_markdown("step", diff, max_show=2))
            self.assertIn("and 3 more", md)

    def test_non_median_repeat_trial_mismatch_detected(self) -> None:
        ok_parsed = {
            "counts": {"total": 2, "passed": 2, "failed": 0, "errors": 0, "skipped": 0, "xfailed": 0},
            "cases": {"a::t1": ["passed"], "a::t2": ["passed"]},
            "details": {},
            "duplicates": {},
        }
        bad_parsed = {
            "counts": {"total": 1, "passed": 1, "failed": 0, "errors": 0, "skipped": 0, "xfailed": 0},
            "cases": {"a::t1": ["passed"]},
            "details": {},
            "duplicates": {},
        }
        baseline = {
            "label": "pytest (sequential)",
            "kind": "baseline",
            "exit_code": 0,
            "wall_seconds": 1.0,
            "counts": dict(ok_parsed["counts"]),
            "junit_file": "base.xml",
            "_junit_parsed": ok_parsed,
            "_trials": [
                {
                    "counts": dict(ok_parsed["counts"]),
                    "junit_file": "base.xml",
                    "_junit_parsed": ok_parsed,
                }
            ],
        }
        cand = {
            "label": "fast-pytest[dev] -j 4 (auto, warm)",
            "kind": "fast-pytest",
            "exit_code": 0,
            "wall_seconds": 0.5,
            "counts": dict(ok_parsed["counts"]),
            "junit_file": "cand_2.xml",
            "_junit_parsed": ok_parsed,
            "_trials": [
                {"counts": dict(ok_parsed["counts"]), "junit_file": "cand_1.xml", "_junit_parsed": ok_parsed},
                {"counts": dict(ok_parsed["counts"]), "junit_file": "cand_2.xml", "_junit_parsed": ok_parsed},
                {"counts": dict(bad_parsed["counts"]), "junit_file": "cand_3.xml", "_junit_parsed": bad_parsed},
            ],
        }
        _evaluate_step_parity(baseline, baseline)
        _evaluate_step_parity(cand, baseline)
        _strip_internal_fields(baseline)
        _strip_internal_fields(cand)

        self.assertTrue(baseline["count_match"])
        self.assertFalse(cand["count_match"])
        self.assertTrue(cand["non_median_mismatch"])
        self.assertEqual(cand["parity_diff"]["missing"], ["a::t2"])
        self.assertEqual(cand["parity_diff"]["trial_index"], 3)
        self.assertEqual(cand["parity_trials"], ["OK", "OK", "MISMATCH (missing: 1)"])

        md = render_markdown_report(
            {
                "repo": {"slug": "o/r", "short_sha": "abc", "branch": "main"},
                "env": {"timestamp_utc": "2026-01-01T00:00:00+00:00", "power": {}, "cpu": {}, "memory": {}},
                "venv": {"versions": {"python": "3.13", "pytest": "9.0"}},
                "config": {"verify_junit": True, "binaries": []},
                "results": [baseline, cand],
            },
            redact=False,
        )
        self.assertIn("## Parity Diagnostics", md)
        self.assertIn("a::t2", md)
        self.assertIn("NON_MEDIAN_MISMATCH", md)

    def test_baseline_flakiness_flagged(self) -> None:
        p1 = {
            "counts": {"total": 2, "passed": 2, "failed": 0, "errors": 0, "skipped": 0, "xfailed": 0},
            "cases": {"a::t1": ["passed"], "a::t2": ["passed"]},
            "details": {},
            "duplicates": {},
        }
        p2 = {
            "counts": {"total": 2, "passed": 1, "failed": 1, "errors": 0, "skipped": 0, "xfailed": 0},
            "cases": {"a::t1": ["passed"], "a::t2": ["failed"]},
            "details": {"a::t2": "flaky timeout"},
            "duplicates": {},
        }
        baseline = {
            "label": "pytest (sequential)",
            "kind": "baseline",
            "exit_code": 0,
            "wall_seconds": 1.0,
            "counts": dict(p1["counts"]),
            "junit_file": "b1.xml",
            "_junit_parsed": p1,
            "_trials": [
                {"counts": dict(p1["counts"]), "junit_file": "b1.xml", "_junit_parsed": p1},
                {"counts": dict(p2["counts"]), "junit_file": "b2.xml", "_junit_parsed": p2},
            ],
        }
        _evaluate_step_parity(baseline, baseline)
        _strip_internal_fields(baseline)
        self.assertTrue(baseline["count_match"])
        self.assertTrue(baseline["baseline_flaky"])
        self.assertEqual(baseline["parity_diff"]["mismatches"][0]["id"], "a::t2")

    def test_normalize_counts_folds_xpassed_into_passed(self) -> None:
        self.assertIsNone(normalize_counts_for_junit_comparison(None))
        self.assertEqual(
            normalize_counts_for_junit_comparison({"passed": 1, "xfailed": 1, "xpassed": 1}),
            {"passed": 2, "xfailed": 1},
        )
        self.assertEqual(
            normalize_counts_for_junit_comparison({"total": 3, "passed": 2, "xfailed": 1}),
            {"total": 3, "passed": 2, "xfailed": 1},
        )

    def test_has_junitxml_flag(self) -> None:
        self.assertTrue(has_junitxml_flag(["-q", "--junitxml=out.xml"]))
        self.assertTrue(has_junitxml_flag(["--junit-xml", "out.xml"]))
        self.assertFalse(has_junitxml_flag(["-q", "-k", "junitxml"]))


if __name__ == "__main__":
    unittest.main()
