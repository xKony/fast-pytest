"""Unit tests for bench/real_repos telemetry, cache checks, stdout cross-checks, and PEP 735 setup."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

_PKG_PARENT = Path(__file__).resolve().parent.parent
if str(_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(_PKG_PARENT))

from real_repos.env_info import run_monitored_subprocess  # noqa: E402
from real_repos.orchestrator import _parse_env_pairs  # noqa: E402
from real_repos.parity import normalize_counts_for_junit_comparison, parse_junit_report  # noqa: E402
from real_repos.repo_setup import _detect_dependency_groups, resolve_dependency_groups  # noqa: E402
from real_repos.report import _fmt_cache_state, compare_runs, render_markdown_report  # noqa: E402
from real_repos.runner import (  # noqa: E402
    BinarySpec,
    _build_dry_run_cmd,
    _build_fast_pytest_cmd,
    _evaluate_step_parity,
    _execute_step,
    _inspect_cache,
    _parse_counts_from_text,
    _parse_fast_run_telemetry,
    _run_with_repeats,
    _strip_internal_fields,
)


class TestTelemetryAndSetup(unittest.TestCase):
    def test_parse_counts_handles_pytest9_subtests(self) -> None:
        counts, line = _parse_counts_from_text(
            "collected 779 items\n779 passed, 21217 subtests passed in 33.05s\n"
        )
        self.assertEqual(counts, {"passed": 779, "subtests_passed": 21217})
        self.assertEqual(line, "779 passed, 21217 subtests passed in 33.05s")

        fp_counts, fp_line = _parse_counts_from_text(
            "fast-pytest: PASSED (21996 passed) in 58.07s wall time\n"
        )
        self.assertEqual(fp_counts, {"passed": 21996})
        self.assertEqual(fp_line, "fast-pytest: PASSED (21996 passed) in 58.07s wall time")

    def test_inspect_cache_counts_meta_file_and_test_entries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            missing = _inspect_cache(d / "nope.json")
            self.assertEqual(
                missing,
                {
                    "exists": False,
                    "file_entries": 0,
                    "test_entries": 0,
                    "meta_entries": 0,
                    "param_entries": 0,
                    "param_cnt_entries": 0,
                    "param_fp_entries": 0,
                },
            )

            cache_path = d / "cache.json"
            cache_path.write_text(
                json.dumps(
                    {
                        "__meta__/startup_overhead_secs": 1.2,
                        "__meta__/worker_startup_secs": 0.4,
                        "__param__/tests/test_a.py::test_one[0]": 0.25,
                        "__param__/tests/test_a.py::test_one[1]": 0.25,
                        "__param_cnt__/tests/test_a.py::test_one": 2.0,
                        "__param_fp__/tests/test_a.py": 12345.0,
                        "tests/test_a.py": 2.0,
                        "tests/test_a.py::test_one": 0.5,
                        "tests/test_b.py": 1.0,
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                _inspect_cache(cache_path),
                {
                    "exists": True,
                    "file_entries": 2,
                    "test_entries": 1,
                    "meta_entries": 2,
                    "param_entries": 2,
                    "param_cnt_entries": 1,
                    "param_fp_entries": 1,
                },
            )
            self.assertEqual(_fmt_cache_state(_inspect_cache(cache_path)), "2f/1t/2p")
            self.assertEqual(
                _fmt_cache_state({"exists": True, "file_entries": 2, "test_entries": 1}),
                "2f/1t",
            )

    def test_parse_fast_run_telemetry_static_dynamic_and_crash(self) -> None:
        static_out = "\n".join(
            [
                "fast-pytest: planned 35 test file(s) (1 split into 85 tests) into 4 parallel shard(s) in 162.3 ms",
                "[PASS] shard-3 (15.23s)",
                "[PASS] shard-2 (55.30s)",
                "[PASS] shard-0 (67.37s)",
                "[PASS] shard-1 (67.67s)",
                "fast-pytest: PASSED (64243 passed, 1 skipped, 446 deselected) in 67.68s wall time",
            ]
        )
        si = _parse_fast_run_telemetry(static_out)
        self.assertEqual(si["scheduler_used"], "static")
        self.assertEqual(si["split_summary"], "1 split into 85 tests")
        self.assertEqual(si["shard_stats"]["min_seconds"], 15.23)
        self.assertEqual(si["shard_stats"]["max_seconds"], 67.67)
        self.assertEqual(si["shard_stats"]["imbalance_ratio"], 4.44)
        self.assertIsNone(si["shard_stats"]["serial_seconds"])

        dyn_out = "\n".join(
            [
                "fast-pytest: planned 31 test file(s) across 4 dynamic worker(s) + 10 serial file(s) in 99.9 ms",
                "[PASS] worker-0 (5 units) (9.68s)",
                "[FAIL] worker-2 (5 units, aborted) (14.40s)",
                "[FAIL] serial (10.30s)",
                "fast-pytest: error: worker-0 crashed while running `tests/test_relational.py`",
            ]
        )
        di = _parse_fast_run_telemetry(dyn_out)
        self.assertEqual(di["scheduler_used"], "dynamic")
        self.assertEqual(di["serial_file_count"], 10)
        self.assertEqual(di["shard_stats"]["serial_seconds"], 10.3)
        self.assertEqual(di["shard_stats"]["count"], 2)
        self.assertEqual(len(di["worker_crashes"]), 1)

    def test_stdout_vs_junit_mismatch_detected_for_subtest_bug(self) -> None:
        junit_ok = {
            "counts": {"total": 779, "passed": 779, "failed": 0, "errors": 0, "skipped": 0, "xfailed": 0},
            "cases": {f"m::t{i}": ["passed"] for i in range(5)},
            "details": {},
            "duplicates": {},
        }
        base = {
            "label": "pytest (sequential)",
            "kind": "baseline",
            "exit_code": 0,
            "wall_seconds": 33.0,
            "counts": dict(junit_ok["counts"]),
            "stdout_counts": {"passed": 779, "subtests_passed": 21217},
            "junit_counts": dict(junit_ok["counts"]),
            "_junit_parsed": junit_ok,
            "_trials": [
                {
                    "counts": dict(junit_ok["counts"]),
                    "stdout_counts": {"passed": 779, "subtests_passed": 21217},
                    "junit_counts": dict(junit_ok["counts"]),
                    "_junit_parsed": junit_ok,
                }
            ],
        }
        fp_step = {
            "label": "fast-pytest[dev] -j 4 (auto, warm)",
            "kind": "fast-pytest",
            "exit_code": 0,
            "wall_seconds": 25.0,
            "counts": dict(junit_ok["counts"]),
            "stdout_counts": {"passed": 21996},
            "stdout_summary_line": "fast-pytest: PASSED (21996 passed) in 25.00s wall time",
            "junit_counts": dict(junit_ok["counts"]),
            "not_warm": True,
            "not_warm_reason": "cache file missing before warm run",
            "worker_crashed": True,
            "worker_crashes": ["worker-0 crashed while running `tests/test_a.py`"],
            "scheduler_info": {
                "scheduler_used": "dynamic",
                "shard_stats": {"min_seconds": 5.0, "max_seconds": 12.5, "imbalance_ratio": 2.5, "serial_seconds": 3.0},
            },
            "cache_before": {"exists": False, "file_entries": 0, "test_entries": 0, "meta_entries": 0},
            "cache_after": {"exists": False, "file_entries": 0, "test_entries": 0, "meta_entries": 0},
            "_junit_parsed": junit_ok,
            "_trials": [
                {
                    "counts": dict(junit_ok["counts"]),
                    "stdout_counts": {"passed": 21996},
                    "stdout_summary_line": "fast-pytest: PASSED (21996 passed) in 25.00s wall time",
                    "junit_counts": dict(junit_ok["counts"]),
                    "_junit_parsed": junit_ok,
                }
            ],
        }
        _evaluate_step_parity(base, base)
        _evaluate_step_parity(fp_step, base)
        _strip_internal_fields(base)
        _strip_internal_fields(fp_step)

        self.assertFalse(base.get("stdout_summary_mismatch", False))
        self.assertTrue(fp_step["count_match"])
        self.assertTrue(fp_step["stdout_summary_mismatch"])
        self.assertEqual(fp_step["stdout_summary_diff"]["stdout_counts"], {"passed": 21996})

        record = {
            "repo": {"slug": "more-itertools/more-itertools", "short_sha": "abc", "branch": "main"},
            "env": {"timestamp_utc": "2026-01-01T00:00:00+00:00", "power": {}, "cpu": {}, "memory": {}},
            "venv": {"versions": {"python": "3.13", "pytest": "9.2.0", "pytest_plugins": {"pytest-xdist": "3.9.0"}}},
            "config": {"verify_junit": True, "env_overrides": {"MPLBACKEND": "Agg"}, "binaries": []},
            "results": [base, fp_step],
        }
        md = render_markdown_report(record, redact=False)
        self.assertIn("Pytest plugins", md)
        self.assertIn("`MPLBACKEND=Agg`", md)
        self.assertIn("## Scheduler & Shard Balance", md)
        self.assertIn("NOT_WARM", md)
        self.assertIn("STDOUT_SUMMARY_MISMATCH", md)
        self.assertIn("WORKER_CRASH", md)
        self.assertIn("21996 passed", md)

        cmp_out = compare_runs(
            {**record, "config": {"env_overrides": {}}},
            record,
        )
        self.assertIn("Env overrides differ", cmp_out)
        self.assertIn("[B stdout!=junit]", cmp_out)
        self.assertIn("[NOT_WARM]", cmp_out)
        self.assertIn("[B crash]", cmp_out)

    def test_stdout_vs_junit_xpassed_not_flagged(self) -> None:
        junit_counts = {
            "total": 3,
            "passed": 2,
            "failed": 0,
            "errors": 0,
            "skipped": 0,
            "xfailed": 1,
        }
        stdout_counts = {"passed": 1, "xfailed": 1, "xpassed": 1}
        trial = {
            "counts": dict(junit_counts),
            "stdout_counts": dict(stdout_counts),
            "stdout_summary_line": "1 passed, 1 xfailed, 1 xpassed in 0.05s",
            "junit_counts": dict(junit_counts),
        }
        step = {
            "label": "fast-pytest[dev] -j 4 (auto, warm)",
            "kind": "fast-pytest",
            "exit_code": 0,
            "wall_seconds": 0.05,
            "counts": dict(junit_counts),
            **{k: v for k, v in trial.items() if k != "counts"},
            "_trials": [dict(trial)],
        }
        _evaluate_step_parity(step, None)
        self.assertFalse(step.get("stdout_summary_mismatch", False))
        self.assertNotIn("stdout_summary_diff", step)

        # A genuine count mismatch must still be flagged after folding xpassed into passed.
        bad_trial = {
            "counts": dict(junit_counts),
            "stdout_counts": {"passed": 1, "xpassed": 3},
            "stdout_summary_line": "1 passed, 3 xpassed in 0.05s",
            "junit_counts": dict(junit_counts),
        }
        bad_step = {
            "label": "fast-pytest[dev] -j 4 (auto, warm)",
            "kind": "fast-pytest",
            "exit_code": 0,
            "wall_seconds": 0.05,
            "counts": dict(junit_counts),
            **{k: v for k, v in bad_trial.items() if k != "counts"},
            "_trials": [dict(bad_trial)],
        }
        _evaluate_step_parity(bad_step, None)
        self.assertTrue(bad_step["stdout_summary_mismatch"])
        self.assertEqual(
            bad_step["stdout_summary_diff"]["stdout_counts"],
            {"passed": 1, "xpassed": 3},
        )

    def test_real_pytest_xpassed_stdout_matches_junit(self) -> None:
        if importlib.util.find_spec("pytest") is None:
            self.skipTest("pytest not installed")
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "test_xp.py").write_text(
                "import pytest\n\n"
                "@pytest.mark.xfail\n"
                "def test_xfail():\n"
                "    assert False\n\n"
                "@pytest.mark.xfail\n"
                "def test_xpass():\n"
                "    assert True\n\n"
                "def test_ok():\n"
                "    pass\n",
                encoding="utf-8",
            )
            junit = d / "out.xml"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "--junitxml",
                    str(junit),
                ],
                cwd=str(d),
                capture_output=True,
                text=True,
                timeout=60.0,
                check=False,
            )
            parsed = parse_junit_report(junit) if junit.is_file() else None
            if parsed is None:
                self.fail(f"pytest produced no JUnit XML: {proc.stdout}\n{proc.stderr}")
            stdout_counts, summary_line = _parse_counts_from_text(proc.stdout + "\n" + proc.stderr)
            self.assertEqual(stdout_counts, {"passed": 1, "xfailed": 1, "xpassed": 1})
            self.assertEqual(parsed["counts"]["passed"], 2)
            self.assertEqual(parsed["counts"]["xfailed"], 1)
            step = {
                "label": "pytest smoke",
                "kind": "fast-pytest",
                "exit_code": proc.returncode,
                "counts": dict(parsed["counts"]),
                "stdout_counts": stdout_counts,
                "stdout_summary_line": summary_line,
                "junit_counts": dict(parsed["counts"]),
                "_trials": [
                    {
                        "counts": dict(parsed["counts"]),
                        "stdout_counts": stdout_counts,
                        "stdout_summary_line": summary_line,
                        "junit_counts": dict(parsed["counts"]),
                    }
                ],
            }
            _evaluate_step_parity(step, None)
            self.assertFalse(step.get("stdout_summary_mismatch", False))

    def test_timeout_kills_grandchild_holding_pipes(self) -> None:
        grandchild = "import time; time.sleep(10)"
        parent = (
            "import subprocess, sys, time; "
            "print('parent-start', flush=True); "
            f"subprocess.Popen([sys.executable, '-c', {grandchild!r}]); "
            "time.sleep(10)"
        )
        with tempfile.TemporaryDirectory() as td:
            t0 = time.perf_counter()
            exit_code, stdout, _stderr, timed_out, _metrics = run_monitored_subprocess(
                [sys.executable, "-c", parent],
                cwd=Path(td),
                timeout_secs=0.75,
            )
            elapsed = time.perf_counter() - t0
        self.assertTrue(timed_out)
        self.assertEqual(exit_code, -1)
        self.assertIn("parent-start", stdout)
        self.assertLess(elapsed, 4.0)

    def test_build_dry_run_cmd_matches_measured_config(self) -> None:
        binary = BinarySpec(label="fp dev", path=Path("/opt/bin/fast-pytest"))
        cache_file = Path("/tmp/results/_caches/fp_dev_static.json")
        pytest_args = ["-m", "not slow", "-o", "addopts="]
        serial_patterns = ["tests/conftest.py", "tests/gui"]
        dry_cmd = _build_dry_run_cmd(
            binary,
            jobs=6,
            scheduler="static",
            cache_file=cache_file,
            serial_patterns=serial_patterns,
            pytest_args=pytest_args,
        )
        self.assertEqual(dry_cmd[0], str(binary.path))
        self.assertEqual(dry_cmd[dry_cmd.index("-j") + 1], "6")
        self.assertEqual(dry_cmd[dry_cmd.index("--scheduler") + 1], "static")
        self.assertIn("--cache-file", dry_cmd)
        self.assertEqual(dry_cmd[dry_cmd.index("--cache-file") + 1], str(cache_file))
        self.assertIn("--dry-run", dry_cmd)
        serial_values = [
            dry_cmd[i + 1] for i, tok in enumerate(dry_cmd) if tok == "--serial-pattern"
        ]
        self.assertEqual(serial_values, serial_patterns)
        self.assertIn("--", dry_cmd)
        self.assertEqual(dry_cmd[dry_cmd.index("--") + 1 :], pytest_args)
        self.assertLess(dry_cmd.index("--dry-run"), dry_cmd.index("--"))

        measured_cmd = _build_fast_pytest_cmd(
            binary,
            jobs=6,
            scheduler="static",
            cache_file=cache_file,
            serial_patterns=serial_patterns,
            pytest_args=pytest_args,
        )
        self.assertEqual([tok for tok in dry_cmd if tok != "--dry-run"], measured_cmd)

        dry_no_args = _build_dry_run_cmd(
            binary,
            jobs=6,
            scheduler="static",
            cache_file=cache_file,
            serial_patterns=[],
            pytest_args=[],
        )
        self.assertIn("--dry-run", dry_no_args)
        self.assertNotIn("--", dry_no_args)
        self.assertNotIn("--serial-pattern", dry_no_args)

    def test_execute_step_env_override_and_not_warm_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            cache = d / "missing_cache.json"
            res = _execute_step(
                "env_check",
                [sys.executable, "-c", "import os; print(os.environ['FP_TEST_VAR'])"],
                cwd=d,
                timeout_secs=15.0,
                log_dir=d / "logs",
                cache_file=cache,
                expect_warm=True,
                env_overrides={"FP_TEST_VAR": "hello_bench"},
                meta={"kind": "fast-pytest"},
            )
            self.assertEqual(res["exit_code"], 0)
            self.assertTrue(res["not_warm"])
            self.assertNotIn("hang_dump_dir", res)
            self.assertFalse((d / "logs" / "_hangs").exists())
            self.assertIn("hello_bench", Path(res["log_file"]).read_text(encoding="utf-8"))

    def test_execute_step_saves_hang_diagnostics_on_timeout(self) -> None:
        hang_script = (
            "import time\n"
            "def _stall_here():\n"
            "    time.sleep(10)\n"
            "_stall_here()\n"
        )
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            res = _execute_step(
                "hang_probe",
                [sys.executable, "-c", hang_script],
                cwd=d,
                timeout_secs=2.4,
                log_dir=d / "logs",
            )
            self.assertTrue(res["timed_out"])
            self.assertEqual(res["exit_code"], -1)
            dump_dir_raw = res.get("hang_dump_dir")
            self.assertIsNotNone(dump_dir_raw)
            dump_dir = Path(str(dump_dir_raw))
            self.assertTrue(dump_dir.is_dir())

            meta_files = list(dump_dir.glob("*.meta"))
            trace_files = list(dump_dir.glob("*.trace"))
            self.assertTrue(meta_files, "expected worker .meta file in hang dump")
            self.assertTrue(trace_files, "expected non-empty faulthandler .trace file")
            trace_text = trace_files[0].read_text(encoding="utf-8")
            self.assertIn("_stall_here", trace_text)

            tree_file = dump_dir / "process_tree.txt"
            self.assertTrue(tree_file.is_file())
            tree_text = tree_file.read_text(encoding="utf-8")
            self.assertIn("root_pid=", tree_text)
            if sys.platform == "win32":
                self.assertIn("name=", tree_text)
            else:
                self.assertTrue(
                    "python" in tree_text.lower() or "_stall_here" in tree_text,
                    tree_text,
                )

    def test_run_text_replaces_invalid_utf8_bytes(self) -> None:
        from env_info import _run_text

        out = _run_text(
            [
                sys.executable,
                "-c",
                "import sys; sys.stdout.buffer.write(b'ok-\\xff-tail\\n')",
            ]
        )
        self.assertIsNotNone(out)
        assert out is not None
        self.assertIn("ok-", out)
        self.assertIn("-tail", out)

    def test_execute_step_captures_process_tree_ram_and_cpu(self) -> None:
        # Spawn a parent Python process that spawns a child allocating ~32 MiB
        # and burning a small amount of CPU so Job Object / tree accounting is exercised.
        child_code = (
            "buf = bytearray(32 * 1024 * 1024); "
            "buf[0] = 1; buf[-1] = 2; "
            "s = sum(i * i for i in range(200000)); "
            "import time; time.sleep(0.15); "
            "print(len(buf), s)"
        )
        parent_code = (
            "import subprocess, sys; "
            f"subprocess.run([sys.executable, '-c', {child_code!r}], check=True)"
        )
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            res = _execute_step(
                "ram_cpu_probe",
                [sys.executable, "-c", parent_code],
                cwd=d,
                timeout_secs=30.0,
                log_dir=d / "logs",
            )
            self.assertEqual(res["exit_code"], 0)
            self.assertIsNotNone(res["peak_ram_mb"])
            self.assertGreaterEqual(res["peak_ram_mb"], 25.0)
            self.assertIsNotNone(res["proc_cpu_seconds"])
            self.assertGreater(res["proc_cpu_seconds"], 0.0)
            self.assertIsNotNone(res["proc_user_seconds"])
            self.assertIsNotNone(res["proc_kernel_seconds"])
            self.assertIsNotNone(res["proc_cpu_avg_cores"])
            self.assertIsNotNone(res["proc_metrics_source"])

            rep = _run_with_repeats(
                "ram_cpu_repeat",
                lambda _jp: [sys.executable, "-c", "sum(range(50000))"],
                repeat=2,
                cwd=d,
                timeout_secs=30.0,
                log_dir=d / "logs",
            )
            self.assertEqual(rep["exit_code"], 0)
            self.assertEqual(len(rep["repeat_stats"]["peak_ram_mb_runs"]), 2)
            self.assertEqual(len(rep["repeat_stats"]["proc_cpu_runs"]), 2)
            self.assertIsNotNone(rep["peak_ram_mb"])
            self.assertIsNotNone(rep["proc_cpu_seconds"])

    def test_report_and_compare_render_proc_cpu_and_peak_ram(self) -> None:
        rec_a = {
            "repo": {"slug": "org/repo", "short_sha": "aaa", "branch": "main"},
            "env": {"timestamp_utc": "2026-01-01T00:00:00+00:00", "power": {}, "cpu": {}, "memory": {}},
            "venv": {"versions": {"python": "3.13", "pytest": "9.0.0"}},
            "config": {"verify_junit": True, "binaries": []},
            "results": [
                {
                    "label": "pytest (sequential)",
                    "kind": "baseline",
                    "exit_code": 0,
                    "wall_seconds": 10.0,
                    "speedup_vs_seq": 1.0,
                    "cpu_avg_pct": 25.0,
                    "cpu_peak_pct": 40.0,
                    "proc_cpu_seconds": 9.5,
                    "proc_cpu_avg_cores": 0.95,
                    "peak_ram_mb": 200.0,
                    "counts": {"passed": 10},
                    "count_match": True,
                }
            ],
        }
        rec_b = {
            **rec_a,
            "results": [
                {
                    **rec_a["results"][0],
                    "wall_seconds": 8.0,
                    "peak_ram_mb": 160.0,
                }
            ],
        }
        md = render_markdown_report(rec_a, redact=False)
        self.assertIn("Proc CPU (s / cores)", md)
        self.assertIn("Peak RAM", md)
        self.assertIn("9.50s (0.95c)", md)
        self.assertIn("200.0 MB", md)

        cmp_out = compare_runs(rec_a, rec_b)
        self.assertIn("Peak RAM (A->B)", cmp_out)
        self.assertIn("200->160MB (-20.0%)", cmp_out)

    def test_resolve_dependency_groups_with_include_and_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "pyproject.toml").write_text(
                '[dependency-groups]\n'
                'base = ["pytest>=9", {include-group = "tests"}]\n'
                'tests = [{include-group = "base"}, "hypothesis>=6", "pytest>=9"]\n'
                'dev = ["ruff"]\n',
                encoding="utf-8",
            )
            self.assertEqual(_detect_dependency_groups(repo), ["tests"])
            specs = resolve_dependency_groups(
                {
                    "dependency-groups": {
                        "base": ["pytest>=9", {"include-group": "tests"}],
                        "tests": [{"include-group": "base"}, "hypothesis>=6", "pytest>=9"],
                        "dev": ["ruff"],
                    }
                },
                ["tests"],
            )
            self.assertEqual(specs, ["pytest>=9", "hypothesis>=6"])

    def test_parse_env_pairs(self) -> None:
        self.assertEqual(_parse_env_pairs(["MPLBACKEND=Agg", "FOO=a=b"]), {"MPLBACKEND": "Agg", "FOO": "a=b"})
        with self.assertRaises(ValueError):
            _parse_env_pairs(["NO_EQUALS"])


if __name__ == "__main__":
    unittest.main()