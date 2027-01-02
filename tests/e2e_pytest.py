#!/usr/bin/env python3
"""Cross-platform end-to-end integration tests for fast-pytest.

Runs the compiled `fast-pytest` binary against a temporary real pytest project
to verify parallel execution, aggregated summary counts, JUnit XML merging,
timing cache recording, serial lanes, `[tool.fast-pytest]` config, `--changed`,
exit code 5, cross-shard fail-fast (`-x`), and `pytest-cov` combining.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path


def resolve_binary(argv: list[str]) -> Path:
    if len(argv) > 1:
        candidate = Path(argv[1]).resolve()
        if not candidate.is_file():
            raise SystemExit(f"fast-pytest binary not found: {candidate}")
        return candidate

    repo_root = Path(__file__).resolve().parent.parent
    exe = "fast-pytest.exe" if os.name == "nt" else "fast-pytest"
    for profile in ("release", "debug"):
        candidate = repo_root / "target" / profile / exe
        if candidate.is_file():
            return candidate
    raise SystemExit(
        "fast-pytest binary not found in target/release or target/debug; build it first"
    )


def run_cmd(
    args: list[str],
    cwd: Path,
    check: bool = True,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        args,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"Command failed (exit {proc.returncode}): {args}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def write_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def run_dry_plan(
    binary: Path,
    pytest_override: str,
    repo: Path,
    extra_args: list[str] | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [str(binary), "--dry-run", "-v", "--no-cache", "--pytest", pytest_override]
    if extra_args:
        cmd += ["--", *extra_args]
    return run_cmd(cmd, repo, env=env)


def isolated_git_env() -> dict[str, str]:
    env = os.environ.copy()
    if os.name == "nt":
        env["GIT_CONFIG_GLOBAL"] = "NUL"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


def setup_sample_repo(repo: Path) -> None:
    write_file(
        repo / "pyproject.toml",
        """[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
    "serial: tests that must run sequentially",
]
""",
    )
    write_file(repo / "pkg" / "__init__.py", "")
    write_file(
        repo / "pkg" / "math_ops.py",
        """def add(a: int, b: int) -> int:
    return a + b


def unused_branch(x: int) -> int:
    return x * 2
""",
    )
    write_file(
        repo / "pkg" / "text_ops.py",
        """def shout(s: str) -> str:
    return s.upper()
""",
    )
    write_file(repo / "data" / "sample.json", '{"value": 42}\n')

    write_file(
        repo / "tests" / "test_math.py",
        """from pkg.math_ops import add


def test_add_positive():
    assert add(2, 3) == 5


def test_add_zero():
    assert add(0, 0) == 0
""",
    )
    write_file(
        repo / "tests" / "test_text.py",
        """import json
from pathlib import Path
from pkg.text_ops import shout


def test_shout():
    assert shout("hello") == "HELLO"


def test_reads_sample_json():
    data = json.loads(Path("data/sample.json").read_text(encoding="utf-8"))
    assert data["value"] == 42
""",
    )
    write_file(
        repo / "tests" / "test_outcomes.py",
        """import pytest


def test_ok():
    assert True


@pytest.mark.skip(reason="intentional skip")
def test_skipped():
    assert False


@pytest.mark.xfail(reason="intentional xfail")
def test_xfailed():
    assert False
""",
    )
    write_file(
        repo / "tests" / "test_serial.py",
        """import os
import pytest


@pytest.mark.serial
def test_serial_lane_env():
    assert os.environ.get("PYTEST_SHARD_ID") == "serial"
""",
    )

    run_cmd(["git", "init", "-q"], repo)
    run_cmd(["git", "config", "user.email", "e2e@example.com"], repo)
    run_cmd(["git", "config", "user.name", "E2E"], repo)
    run_cmd(["git", "add", "."], repo)
    run_cmd(["git", "commit", "-q", "-m", "initial"], repo)


def run_discovery_regression_checks(
    binary: Path, pytest_override: str, tmp_dir: Path
) -> None:
    # #115: positional pytest node IDs are accepted and forwarded.
    node_repo = tmp_dir / "discovery-node-id"
    write_file(
        node_repo / "tests" / "test_a.py",
        "def test_ok():\n    assert True\n\ndef test_other():\n    assert False\n",
    )
    res_node = run_cmd(
        [
            str(binary),
            "tests/test_a.py::test_ok",
            "--dry-run",
            "-v",
            "--no-cache",
            "--pytest",
            pytest_override,
        ],
        node_repo,
    )
    assert "tests/test_a.py::test_ok" in res_node.stdout, res_node.stdout
    assert "test_other" not in res_node.stdout, res_node.stdout
    res_node_run = run_cmd(
        [
            str(binary),
            "tests/test_a.py::test_ok",
            "--no-cache",
            "--pytest",
            pytest_override,
        ],
        node_repo,
    )
    assert "PASSED (1 passed)" in res_node_run.stdout, res_node_run.stdout

    # #128: function-local collect_ignore reassignment must not clear module list.
    ignore_repo = tmp_dir / "discovery-collect-ignore-local"
    write_file(
        ignore_repo / "conftest.py",
        "collect_ignore = ['tests/test_a.py']\ndef helper():\n    collect_ignore = ['local']\n",
    )
    write_file(
        ignore_repo / "tests" / "test_a.py",
        "def test_a():\n    assert False, 'ignored by collect_ignore'\n",
    )
    write_file(
        ignore_repo / "tests" / "test_b.py",
        "def test_b():\n    assert True\n",
    )
    res_ignore = run_cmd(
        [str(binary), "--no-cache", "--pytest", pytest_override], ignore_repo
    )
    assert "PASSED (1 passed)" in res_ignore.stdout, res_ignore.stdout

    # #132: GUI imports in ancestor conftest.py route tests to GUI lane.
    conftest_gui_repo = tmp_dir / "discovery-conftest-gui"
    write_file(
        conftest_gui_repo / "tests" / "conftest.py",
        "import pytest\nimport PySide6\n\n@pytest.fixture\ndef qapp():\n    return PySide6\n",
    )
    for name in ("test_a.py", "test_b.py"):
        write_file(
            conftest_gui_repo / "tests" / name,
            "def test_uses_qapp(qapp):\n    assert qapp is not None\n",
        )
    live_env = os.environ.copy()
    live_env["QT_QPA_PLATFORM"] = "xcb"
    res_conftest_gui = run_cmd(
        [str(binary), "-j", "4", "--dry-run", "-v", "--no-cache", "--pytest", pytest_override],
        conftest_gui_repo,
        env=live_env,
    )
    assert "grouped 2 GUI test file(s) (PySide6, pytestqt)" in res_conftest_gui.stdout, (
        res_conftest_gui.stdout
    )

    # #165: forwarded -c custom.ini cache_dir is pre-created without stray .pytest_cache.
    cache_repo = tmp_dir / "discovery-custom-config-cache"
    write_file(
        cache_repo / "custom.ini",
        "[pytest]\ncache_dir = .customcache\n",
    )
    for name in ("test_a.py", "test_b.py"):
        write_file(
            cache_repo / name,
            f"def test_{name[5]}():\n    assert True\n",
        )
    res_cache = run_cmd(
        [
            str(binary),
            "-j",
            "2",
            "--no-cache",
            "--pytest",
            pytest_override,
            "--",
            "-c",
            "custom.ini",
        ],
        cache_repo,
    )
    assert "PASSED (2 passed)" in res_cache.stdout, res_cache.stdout
    assert (cache_repo / ".customcache").is_dir(), "configured cache dir missing"
    assert not (cache_repo / ".pytest_cache").exists(), "stray .pytest_cache created"

    # #79 item 4: positional path outside --root errors clearly.
    outside_parent = tmp_dir / "discovery-outside-root"
    outside_repo = outside_parent / "repo"
    outside_file = outside_parent / "test_outside.py"
    write_file(
        outside_repo / "tests" / "test_in.py",
        "def test_in():\n    assert True\n",
    )
    write_file(outside_file, "def test_outside():\n    assert True\n")
    res_outside = run_cmd(
        [
            str(binary),
            "--root",
            str(outside_repo),
            str(outside_file),
            "--dry-run",
            "--no-cache",
            "--pytest",
            pytest_override,
        ],
        outside_parent,
        check=False,
    )
    assert res_outside.returncode == 2, (res_outside.returncode, res_outside.stderr)
    assert "outside --root" in res_outside.stderr, res_outside.stderr


def main() -> None:
    binary = resolve_binary(sys.argv)
    pytest_override = f'"{sys.executable}" -m pytest'

    tmp_dir = Path(tempfile.mkdtemp(prefix="fast-pytest-e2e-"))
    try:
        # 0. Version flag (-V / --version)
        for flag in ("-V", "--version"):
            res_ver = run_cmd([str(binary), flag], tmp_dir)
            out = res_ver.stdout.strip()
            assert out.startswith("fast-pytest "), f"unexpected {flag} output: {out!r}"

        repo = tmp_dir / "sample-repo"
        repo.mkdir()
        setup_sample_repo(repo)

        # 1. Parallel run + serial lane + aggregated summary + timing cache + merged JUnit XML
        print("[1/11] Parallel run, serial lane, summary counts, cache, merged JUnit XML...")
        res = run_cmd(
            [
                str(binary),
                "-j",
                "2",
                "--pytest",
                pytest_override,
                "--junitxml",
                "reports/junit.xml",
            ],
            repo,
        )
        assert "PASSED (6 passed, 1 skipped, 1 xfailed)" in res.stdout, res.stdout
        assert "[PASS] serial" in res.stdout, res.stdout

        cache_path = repo / ".fast-pytest-cache.json"
        assert cache_path.is_file(), "timing cache was not written"
        timings = json.loads(cache_path.read_text(encoding="utf-8"))
        for key in (
            "tests/test_math.py",
            "tests/test_text.py",
            "tests/test_outcomes.py",
            "tests/test_serial.py",
            "__meta__/worker_startup_secs",
        ):
            assert key in timings, f"missing {key} in cache: {timings}"
        assert timings["__meta__/worker_startup_secs"] > 0
        # Cold auto now uses single-session streaming dynamic workers, so
        # worker_startup_secs is recorded (static shard overhead is covered under --static).

        # Auto-tuned --dry-run on this tiny suite should select 1 worker and explain why,
        # while explicit -j 2 should report explicit override.
        res_auto_dry = run_cmd([str(binary), "--dry-run"], repo)
        assert "workers: 1 (auto: tuned" in res_auto_dry.stdout, res_auto_dry.stdout
        res_explicit_dry = run_cmd([str(binary), "-j", "2", "--dry-run"], repo)
        assert "workers: 2 (explicit via -j/--jobs)" in res_explicit_dry.stdout, (
            res_explicit_dry.stdout
        )

        junit_path = repo / "reports" / "junit.xml"
        assert junit_path.is_file(), "merged JUnit XML was not written"
        tree = ET.parse(junit_path)
        root = tree.getroot()
        assert root.tag == "testsuites"
        assert root.attrib.get("name") == "fast-pytest"
        assert int(root.attrib["tests"]) == 8, root.attrib
        assert int(root.attrib["failures"]) == 0, root.attrib
        assert int(root.attrib["errors"]) == 0, root.attrib
        assert len(root.findall("testsuite")) >= 2

        # 2. Forwarded --junitxml after `--` should also merge cleanly
        print("[2/11] Forwarded --junitxml after `--`...")
        res_fwd = run_cmd(
            [
                str(binary),
                "-j",
                "2",
                "--pytest",
                pytest_override,
                "--",
                "--junitxml=reports/forwarded.xml",
            ],
            repo,
        )
        assert "PASSED (6 passed, 1 skipped, 1 xfailed)" in res_fwd.stdout, res_fwd.stdout
        fwd_tree = ET.parse(repo / "reports" / "forwarded.xml")
        assert int(fwd_tree.getroot().attrib["tests"]) == 8

        # 3. [tool.fast-pytest] project config in pyproject.toml
        print("[3/11] [tool.fast-pytest] config in pyproject.toml...")
        write_file(
            repo / "tests" / "test_pattern_serial.py",
            """import os


def test_pattern_serial():
    assert os.environ.get("PYTEST_SHARD_ID") == "serial"
""",
        )
        write_file(
            repo / "pyproject.toml",
            """[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
    "serial: tests that must run sequentially",
]

[tool.fast-pytest]
jobs = 2
serial_patterns = ["*pattern_serial*"]
cache_file = ".cache/custom-timings.json"
""",
        )
        res_cfg = run_cmd(
            [str(binary), "--pytest", pytest_override],
            repo,
        )
        assert "PASSED (7 passed, 1 skipped, 1 xfailed)" in res_cfg.stdout, res_cfg.stdout
        custom_cache = repo / ".cache" / "custom-timings.json"
        assert custom_cache.is_file(), "custom cache_file from pyproject.toml was not written"
        custom_timings = json.loads(custom_cache.read_text(encoding="utf-8"))
        assert "tests/test_pattern_serial.py" in custom_timings

        write_file(
            repo / "pyproject.toml",
            """[tool.fast-pytest]
job = 2
jobs = 2
""",
        )
        res_warn = run_cmd([str(binary), "--dry-run"], repo)
        assert (
            "fast-pytest: warning: unknown [tool.fast-pytest] key 'job'"
            in res_warn.stderr
        ), res_warn.stderr

        # Restore clean git state after pyproject.toml test
        (repo / "tests" / "test_pattern_serial.py").unlink()
        run_cmd(["git", "checkout", "--", "pyproject.toml"], repo)

        # 4. --changed mode (Python import graph + non-Python data file)
        print("[4/11] --changed mode (Python import + data file)...")
        write_file(
            repo / "pkg" / "math_ops.py",
            """def add(a: int, b: int) -> int:
    return a + b  # touched


def unused_branch(x: int) -> int:
    return x * 2
""",
        )
        res_changed_py = run_cmd(
            [str(binary), "--changed", "--dry-run"],
            repo,
        )
        assert "tests/test_math.py" in res_changed_py.stdout, res_changed_py.stdout
        assert "tests/test_text.py" not in res_changed_py.stdout, res_changed_py.stdout
        run_cmd(["git", "checkout", "--", "pkg/math_ops.py"], repo)

        write_file(repo / "data" / "sample.json", '{"value": 42, "updated": true}\n')
        res_changed_data = run_cmd(
            [str(binary), "--changed", "--dry-run"],
            repo,
        )
        assert "tests/test_text.py" in res_changed_data.stdout, res_changed_data.stdout
        assert "tests/test_math.py" not in res_changed_data.stdout, res_changed_data.stdout

        res_changed_data_verbose = run_cmd(
            [str(binary), "--changed", "--dry-run", "-v"],
            repo,
        )
        assert "data (exact): data/sample.json -> tests/test_text.py" in (
            res_changed_data_verbose.stdout
        ), res_changed_data_verbose.stdout
        assert "changed files (" in res_changed_data_verbose.stdout, (
            res_changed_data_verbose.stdout
        )
        assert "    - data/sample.json" in res_changed_data_verbose.stdout, (
            res_changed_data_verbose.stdout
        )
        assert "tests/test_math.py [" not in res_changed_data_verbose.stdout, (
            res_changed_data_verbose.stdout
        )
        run_cmd(["git", "checkout", "--", "data/sample.json"], repo)

        # 5. Exit code 5 when no tests collected
        print("[5/11] Exit code 5 when -k selects nothing...")
        res_empty = run_cmd(
            [
                str(binary),
                "-j",
                "2",
                "--pytest",
                pytest_override,
                "--",
                "-k",
                "nonexistent_test_xyz",
            ],
            repo,
            check=False,
        )
        assert res_empty.returncode == 5, (
            f"expected exit code 5, got {res_empty.returncode}\n{res_empty.stdout}"
        )
        assert "NO TESTS COLLECTED" in res_empty.stdout, res_empty.stdout

        # 6. Cross-shard fail-fast (-x) cancels slow sibling shard and skips serial lane
        print("[6/11] Cross-shard fail-fast (-x)...")
        ff_repo = tmp_dir / "failfast-repo"
        ff_repo.mkdir()
        write_file(
            ff_repo / "tests" / "test_fast_fail.py",
            """def test_boom():
    assert False, "intentional failure"
""",
        )
        write_file(
            ff_repo / "tests" / "test_slow_sibling.py",
            """import time


def test_slow():
    time.sleep(10)
    assert True
""",
        )
        write_file(
            ff_repo / "tests" / "test_serial_should_skip.py",
            """import pytest


@pytest.mark.serial
def test_serial_skipped():
    assert True
""",
        )
        t0 = time.monotonic()
        res_ff = run_cmd(
            [str(binary), "-j", "2", "--pytest", pytest_override, "--", "-x"],
            ff_repo,
            check=False,
        )
        elapsed = time.monotonic() - t0
        assert res_ff.returncode == 1, f"expected exit code 1, got {res_ff.returncode}"
        assert elapsed < 6.0, f"fail-fast took too long ({elapsed:.2f}s); sibling not cancelled"
        assert "[PASS] serial" not in res_ff.stdout, res_ff.stdout
        assert "FAILED (1 failed)" in res_ff.stdout, res_ff.stdout

        # 7. Coverage isolation & combining (--cov) when pytest-cov is installed
        has_pytest_cov = (
            importlib.util.find_spec("pytest_cov") is not None
            and importlib.util.find_spec("coverage") is not None
        )
        if has_pytest_cov:
            print("[7/11] Coverage isolation & combining (--cov)...")
            res_cov = run_cmd(
                [
                    str(binary),
                    "-j",
                    "2",
                    "--pytest",
                    pytest_override,
                    "--",
                    "--cov=pkg",
                    "--cov-report=term",
                    "--cov-report=xml:reports/coverage.xml",
                ],
                repo,
            )
            assert "PASSED (6 passed, 1 skipped, 1 xfailed)" in res_cov.stdout, res_cov.stdout
            cov_xml = repo / "reports" / "coverage.xml"
            assert cov_xml.is_file(), "combined coverage.xml was not generated"
            cov_text = cov_xml.read_text(encoding="utf-8")
            assert "math_ops.py" in cov_text and "text_ops.py" in cov_text, cov_text

            # Verify --cov-fail-under=100 fails because unused_branch is uncovered
            res_cov_fail = run_cmd(
                [
                    str(binary),
                    "-j",
                    "2",
                    "--pytest",
                    pytest_override,
                    "--",
                    "--cov=pkg",
                    "--cov-fail-under=100",
                ],
                repo,
                check=False,
            )
            assert res_cov_fail.returncode == 1, (
                f"expected exit code 1 for --cov-fail-under=100, got {res_cov_fail.returncode}"
            )
        else:
            print("[7/11] Skipping --cov E2E test (pytest-cov not installed in this Python)")

        # 8. Slow outlier file splitting (per-test cache, parametrized tests,
        #    class methods, module-fixture & serial safety fallbacks, newly added test fallback)
        print("[8/11] Slow outlier file splitting & safety guardrails...")
        split_repo = tmp_dir / "split-repo"
        split_repo.mkdir()
        write_file(
            split_repo / "pyproject.toml",
            """[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
    "serial: tests that must run sequentially",
]
""",
        )
        write_file(
            split_repo / "tests" / "test_outlier.py",
            """import time
import pytest


def test_slow_one():
    time.sleep(0.15)
    assert True


@pytest.mark.parametrize("val", [1, 2, 3])
def test_slow_param(val):
    time.sleep(0.06)
    assert val > 0


class TestSlowGroup:
    def test_method_a(self):
        time.sleep(0.15)
        assert True

    def test_method_b(self):
        time.sleep(0.15)
        assert True
""",
        )
        write_file(
            split_repo / "tests" / "test_fast.py",
            """def test_quick_1():
    assert 1 + 1 == 2


def test_quick_2():
    assert 2 + 2 == 4
""",
        )
        write_file(
            split_repo / "tests" / "test_module_fixture.py",
            """import time
import pytest


@pytest.fixture(scope="module")
def shared_resource():
    return {"ready": True}


def test_uses_fixture_1(shared_resource):
    time.sleep(0.15)
    assert shared_resource["ready"]


def test_uses_fixture_2(shared_resource):
    time.sleep(0.15)
    assert shared_resource["ready"]
""",
        )
        write_file(
            split_repo / "tests" / "test_serial_slow.py",
            """import os
import pytest


@pytest.mark.serial
def test_serial_1():
    assert os.environ.get("PYTEST_SHARD_ID") == "serial"


@pytest.mark.serial
def test_serial_2():
    assert os.environ.get("PYTEST_SHARD_ID") == "serial"
""",
        )

        # 8a. Cold run populates per-test timings (6 + 2 + 2 + 2 = 12 passed)
        res_cold = run_cmd(
            [str(binary), "-j", "3", "--pytest", pytest_override],
            split_repo,
        )
        assert "PASSED (12 passed)" in res_cold.stdout, res_cold.stdout
        split_cache = json.loads(
            (split_repo / ".fast-pytest-cache.json").read_text(encoding="utf-8")
        )
        for expected_node in (
            "tests/test_outlier.py::test_slow_one",
            "tests/test_outlier.py::test_slow_param",
            "tests/test_outlier.py::TestSlowGroup::test_method_a",
            "tests/test_outlier.py::TestSlowGroup::test_method_b",
        ):
            assert expected_node in split_cache, (
                f"missing per-test timing {expected_node}: {split_cache}"
            )

        # 8b. Warm --dry-run splits test_outlier.py into 4 node IDs, keeps fast,
        #     module-fixture, and serial files unsplit
        res_split_dry = run_cmd([str(binary), "-j", "3", "--dry-run"], split_repo)
        assert "1 split into 4 tests" in res_split_dry.stdout, res_split_dry.stdout
        assert "tests/test_outlier.py::test_slow_one" in res_split_dry.stdout, (
            res_split_dry.stdout
        )
        assert "tests/test_outlier.py::test_slow_param" in res_split_dry.stdout, (
            res_split_dry.stdout
        )
        assert (
            "tests/test_outlier.py::TestSlowGroup::test_method_a"
            in res_split_dry.stdout
        ), res_split_dry.stdout
        assert "tests/test_module_fixture.py::" not in res_split_dry.stdout, (
            res_split_dry.stdout
        )
        assert "tests/test_fast.py::" not in res_split_dry.stdout, res_split_dry.stdout
        assert "tests/test_serial_slow.py::" not in res_split_dry.stdout, (
            res_split_dry.stdout
        )

        # 8c. --no-split disables splitting
        res_no_split_dry = run_cmd(
            [str(binary), "-j", "3", "--no-split", "--dry-run"], split_repo
        )
        assert "tests/test_outlier.py::" not in res_no_split_dry.stdout, (
            res_no_split_dry.stdout
        )

        # 8d. Warm run executes split shards with exact parity (12 passed, 0 missed/duplicated)
        res_warm = run_cmd(
            [str(binary), "-j", "3", "--pytest", pytest_override],
            split_repo,
        )
        assert "1 split into 4 tests" in res_warm.stdout, res_warm.stdout
        assert "PASSED (12 passed)" in res_warm.stdout, res_warm.stdout

        # 8e. Adding a new test to the outlier file safely falls back to file-level
        #     so the new test is never skipped, and updates the cache to 13 passed
        with (split_repo / "tests" / "test_outlier.py").open("a", encoding="utf-8") as fh:
            fh.write("\ndef test_brand_new():\n    assert True\n")
        res_added_dry = run_cmd([str(binary), "-j", "3", "--dry-run"], split_repo)
        assert "tests/test_outlier.py::" not in res_added_dry.stdout, (
            res_added_dry.stdout
        )
        res_added = run_cmd(
            [str(binary), "-j", "3", "--pytest", pytest_override],
            split_repo,
        )
        assert "PASSED (13 passed)" in res_added.stdout, res_added.stdout
        refreshed_cache = json.loads(
            (split_repo / ".fast-pytest-cache.json").read_text(encoding="utf-8")
        )
        assert "tests/test_outlier.py::test_brand_new" in refreshed_cache, (
            refreshed_cache
        )

        # 9. Dynamic work-stealing with persistent warm workers, stale-cache speedup,
        #    dynamic fail-fast, and --static fallback
        print("[9/11] Dynamic work-stealing, warm worker reuse, fail-fast, and --static fallback...")
        dyn_repo = tmp_dir / "dynamic-repo"
        dyn_repo.mkdir()
        write_file(
            dyn_repo / "pyproject.toml",
            """[tool.pytest.ini_options]
testpaths = ["tests"]
""",
        )
        write_file(dyn_repo / "shared_mod" / "__init__.py", "")
        write_file(
            dyn_repo / "shared_mod" / "counter.py",
            """import logging

IMPORT_COUNT = 1

# Module-level StreamHandler caches sys.stderr at import time; verify it stays
# open and usable across multiple work units in a persistent warm worker.
logging.raiseExceptions = True
HANDLER = logging.StreamHandler()
LOGGER = logging.getLogger("shared_mod.counter")
LOGGER.setLevel(logging.INFO)
LOGGER.addHandler(HANDLER)


def emit_log(msg: str) -> None:
    assert not HANDLER.stream.closed, "cached StreamHandler stderr was closed"
    HANDLER.stream.write(f"{msg}\\n")
    HANDLER.stream.flush()
    record = LOGGER.makeRecord(
        LOGGER.name, logging.INFO, __file__, 0, msg, (), None
    )
    HANDLER.emit(record)
""",
        )
        # File 0 is unexpectedly slow (0.9s), while files 1..5 take 0.15s each.
        # With a stale cache claiming all files take 0.10s, static sharding puts 3 files
        # on the straggler worker (0.9 + 0.15 + 0.15 = 1.2s + startup), whereas dynamic
        # work-stealing lets the fast worker steal all 5 fast files while worker A runs file 0.
        write_file(
            dyn_repo / "tests" / "test_dyn_0.py",
            """import os
import time
import shared_mod.counter as counter


def test_straggler():
    assert counter.IMPORT_COUNT == 1
    counter.emit_log("from test_dyn_0")
    time.sleep(0.9)
    assert os.getpid() > 0
""",
        )
        for i in range(1, 6):
            write_file(
                dyn_repo / "tests" / f"test_dyn_{i}.py",
                f"""import os
import time
import shared_mod.counter as counter


def test_fast_{i}():
    assert counter.IMPORT_COUNT == 1
    counter.emit_log("from test_dyn_{i}")
    time.sleep(0.15)
    assert os.getpid() > 0
""",
            )

        # Seed a stale single-line JSON cache where all files appear equally fast,
        # using separate copies so the dynamic run does not overwrite the static run's cache.
        stale_cache = {f"tests/test_dyn_{i}.py": 0.10 for i in range(6)}
        stale_cache_json = json.dumps(stale_cache)
        dyn_cache_path = dyn_repo / "stale-dyn-cache.json"
        static_cache_path = dyn_repo / "stale-static-cache.json"
        write_file(dyn_cache_path, stale_cache_json)
        write_file(static_cache_path, stale_cache_json)

        res_dyn_dry = run_cmd(
            [
                str(binary),
                "-j",
                "2",
                "--scheduler=dynamic",
                "--cache-file",
                str(dyn_cache_path),
                "--pytest",
                pytest_override,
                "--dry-run",
            ],
            dyn_repo,
        )
        assert "across 2 dynamic worker(s)" in res_dyn_dry.stdout, res_dyn_dry.stdout
        assert "scheduler: dynamic" in res_dyn_dry.stdout, res_dyn_dry.stdout
        assert "work queue (6 files across 2 dynamic workers" in res_dyn_dry.stdout, (
            res_dyn_dry.stdout
        )
        assert "shard-0" not in res_dyn_dry.stdout, res_dyn_dry.stdout

        res_dyn_wrapper_dry = run_cmd(
            [
                str(binary),
                "-j",
                "2",
                "--scheduler=dynamic",
                "--cache-file",
                str(dyn_cache_path),
                "--pytest",
                "custom-pytest-wrapper",
                "--dry-run",
            ],
            dyn_repo,
        )
        assert (
            "scheduler: static (fallback from dynamic: non-Python pytest command)"
            in res_dyn_wrapper_dry.stdout
        ), res_dyn_wrapper_dry.stdout
        assert "shard-0" in res_dyn_wrapper_dry.stdout, res_dyn_wrapper_dry.stdout

        res_dyn_single_dry = run_cmd(
            [
                str(binary),
                "-j",
                "1",
                "--scheduler=dynamic",
                "--cache-file",
                str(dyn_cache_path),
                "--dry-run",
            ],
            dyn_repo,
        )
        assert (
            "scheduler: static (fallback from dynamic: only 1 parallel worker)"
            in res_dyn_single_dry.stdout
        ), res_dyn_single_dry.stdout

        t_dyn_start = time.monotonic()
        res_dyn = run_cmd(
            [
                str(binary),
                "-j",
                "2",
                "--scheduler=dynamic",
                "--cache-file",
                str(dyn_cache_path),
                "--pytest",
                pytest_override,
                "--junitxml",
                "reports/dyn-junit.xml",
            ],
            dyn_repo,
        )
        dyn_elapsed = time.monotonic() - t_dyn_start
        assert "PASSED (6 passed)" in res_dyn.stdout, res_dyn.stdout
        assert "[PASS] worker-" in res_dyn.stdout, res_dyn.stdout
        dyn_tree = ET.parse(dyn_repo / "reports" / "dyn-junit.xml")
        assert int(dyn_tree.getroot().attrib["tests"]) == 6

        # Classic --static fallback should read the seeded stale cache and use static shards.
        res_static_dry = run_cmd(
            [
                str(binary),
                "-j",
                "2",
                "--static",
                "--cache-file",
                str(static_cache_path),
                "--dry-run",
            ],
            dyn_repo,
        )
        assert "scheduler: static" in res_static_dry.stdout, res_static_dry.stdout
        assert "est 0.30s" in res_static_dry.stdout, res_static_dry.stdout
        t_static_start = time.monotonic()
        res_static = run_cmd(
            [
                str(binary),
                "-j",
                "2",
                "--static",
                "--cache-file",
                str(static_cache_path),
                "--pytest",
                pytest_override,
            ],
            dyn_repo,
        )
        static_elapsed = time.monotonic() - t_static_start
        assert "PASSED (6 passed)" in res_static.stdout, res_static.stdout
        assert "[PASS] shard-" in res_static.stdout, res_static.stdout
        static_timings = json.loads(static_cache_path.read_text(encoding="utf-8"))
        assert static_timings.get("__meta__/startup_overhead_secs", 0) > 0, (
            static_timings
        )
        print(
            f"      stale-cache timing: dynamic={dyn_elapsed:.2f}s vs static={static_elapsed:.2f}s"
        )

        # Dynamic fail-fast (-x) with 4 parallel files cancels slow sibling and queued work.
        dyn_ff_repo = tmp_dir / "dynamic-failfast-repo"
        dyn_ff_repo.mkdir()
        write_file(
            dyn_ff_repo / "tests" / "test_a_fail.py",
            """def test_boom():
    assert False, "dynamic fail-fast"
""",
        )
        write_file(
            dyn_ff_repo / "tests" / "test_b_slow.py",
            """import time


def test_slow_sibling():
    time.sleep(10)
    assert True
""",
        )
        for idx in ("c", "d"):
            write_file(
                dyn_ff_repo / "tests" / f"test_{idx}_queued.py",
                """import time


def test_queued():
    time.sleep(5)
    assert True
""",
            )
        t_ff0 = time.monotonic()
        res_dyn_ff = run_cmd(
            [str(binary), "-j", "2", "--pytest", pytest_override, "--", "-x"],
            dyn_ff_repo,
            check=False,
        )
        dyn_ff_elapsed = time.monotonic() - t_ff0
        assert res_dyn_ff.returncode == 1, res_dyn_ff.stdout
        assert dyn_ff_elapsed < 6.0, (
            f"dynamic fail-fast took too long ({dyn_ff_elapsed:.2f}s)"
        )
        assert "FAILED (1 failed)" in res_dyn_ff.stdout, res_dyn_ff.stdout

        # Live-display GUI guard serializes Qt test files (preventing focus conflicts &
        # outlier splitting) unless QT_QPA_PLATFORM is set to a headless backend.
        print("[10/11] Live-display GUI auto-serialization and offscreen bypass...")
        gui_repo = tmp_dir / "gui-repo"
        gui_repo.mkdir()
        write_file(
            gui_repo / "tests" / "test_unit.py",
            """def test_fast_unit():
    assert 1 + 1 == 2
""",
        )
        for name in ("test_ui_a.py", "test_ui_b.py"):
            write_file(
                gui_repo / "tests" / name,
                """import os
import time

try:
    from PySide6.QtWidgets import QApplication  # noqa: F401
except ImportError:
    pass


def test_popup_one():
    time.sleep(0.15)
    assert os.environ.get("PYTEST_SHARD_ID") is not None


def test_popup_two():
    time.sleep(0.15)
    assert True
""",
            )
        gui_cache = gui_repo / ".fast-pytest-cache.json"
        live_env = os.environ.copy()
        live_env["QT_QPA_PLATFORM"] = "xcb"
        res_gui_live_dry = run_cmd(
            [
                str(binary),
                "-j",
                "4",
                "--dry-run",
                "--cache-file",
                str(gui_cache),
                "--pytest",
                pytest_override,
            ],
            gui_repo,
            env=live_env,
        )
        assert "grouped 2 GUI test file(s) (PySide6)" in res_gui_live_dry.stdout, (
            res_gui_live_dry.stdout
        )
        assert "QT_QPA_PLATFORM=offscreen" in res_gui_live_dry.stdout, (
            res_gui_live_dry.stdout
        )
        assert "gui lane (2 file(s)):" in res_gui_live_dry.stdout, res_gui_live_dry.stdout

        res_gui_live = run_cmd(
            [
                str(binary),
                "-j",
                "4",
                "--cache-file",
                str(gui_cache),
                "--pytest",
                pytest_override,
            ],
            gui_repo,
            env=live_env,
        )
        assert "PASSED (5 passed)" in res_gui_live.stdout, res_gui_live.stdout
        assert "[PASS] gui" in res_gui_live.stdout, res_gui_live.stdout

        # Warm cache still keeps Qt files grouped in one GUI lane (no node splitting),
        # and folds tiny non-GUI tests into that single process to avoid extra spawn cost.
        res_gui_live_warm = run_cmd(
            [
                str(binary),
                "-j",
                "4",
                "--dry-run",
                "--cache-file",
                str(gui_cache),
                "--pytest",
                pytest_override,
            ],
            gui_repo,
            env=live_env,
        )
        assert "split into" not in res_gui_live_warm.stdout, res_gui_live_warm.stdout
        assert "into 1 gui lane (2 gui + 1 non-gui file(s))" in res_gui_live_warm.stdout, (
            res_gui_live_warm.stdout
        )
        assert "gui lane (2 gui + 1 non-gui file(s)):" in res_gui_live_warm.stdout, (
            res_gui_live_warm.stdout
        )
        assert "- tests/test_unit.py (folded non-gui)" in res_gui_live_warm.stdout, (
            res_gui_live_warm.stdout
        )

        # With QT_QPA_PLATFORM=offscreen, Qt files run in parallel and outlier splitting works.
        offscreen_env = os.environ.copy()
        offscreen_env["QT_QPA_PLATFORM"] = "offscreen"
        res_gui_offscreen = run_cmd(
            [
                str(binary),
                "-j",
                "4",
                "--dry-run",
                "--cache-file",
                str(gui_cache),
                "--pytest",
                pytest_override,
            ],
            gui_repo,
            env=offscreen_env,
        )
        assert "grouped" not in res_gui_offscreen.stdout, res_gui_offscreen.stdout
        assert "gui lane (" not in res_gui_offscreen.stdout, res_gui_offscreen.stdout

        # Real Tkinter E2E regression (#178): transitive conftest.py helper importing tkinter
        # (and pytest-qt fixture parameter detection without direct Qt imports).
        tk_repo = tmp_dir / "tk-gui-repo"
        write_file(
            tk_repo / "app_gui" / "__init__.py",
            "",
        )
        write_file(
            tk_repo / "app_gui" / "tk_helper.py",
            """import tkinter as tk

def open_root() -> tk.Tk:
    root = tk.Tk()
    root.withdraw()
    return root

def create_label_text(root: tk.Tk, text: str) -> str:
    lbl = tk.Label(root, text=text)
    root.update_idletasks()
    try:
        return str(lbl.cget("text"))
    finally:
        lbl.destroy()
""",
        )
        write_file(
            tk_repo / "tests" / "gui" / "conftest.py",
            """import pytest
from app_gui.tk_helper import create_label_text, open_root

@pytest.fixture(scope="session")
def tk_root():
    root = open_root()
    try:
        yield root
    finally:
        root.destroy()

@pytest.fixture
def tk_label(tk_root):
    return lambda text: create_label_text(tk_root, text)
""",
        )
        for idx in range(2):
            write_file(
                tk_repo / "tests" / "gui" / f"test_tk_{idx}.py",
                f"""def test_widget_{idx}(tk_label):
    assert tk_label("hello-{idx}") == "hello-{idx}"
""",
            )
        write_file(
            tk_repo / "tests" / "test_qt_fixture_only.py",
            """import pytest

@pytest.fixture
def qtbot():
    return "stub-qtbot"

def test_uses_qtbot_without_qt_import(qtbot):
    assert qtbot == "stub-qtbot"
""",
        )
        write_file(
            tk_repo / "tests" / "test_unit_plain.py",
            "def test_plain():\n    assert 1 + 1 == 2\n",
        )
        tk_live_dry_env = live_env.copy()
        tk_live_dry_env["DISPLAY"] = tk_live_dry_env.get("DISPLAY") or ":0"
        res_tk_dry = run_cmd(
            [str(binary), "-j", "4", "--dry-run", "--pytest", pytest_override],
            tk_repo,
            env=tk_live_dry_env,
        )
        assert "grouped 3 GUI test file(s)" in res_tk_dry.stdout, res_tk_dry.stdout
        assert "tkinter" in res_tk_dry.stdout, res_tk_dry.stdout
        assert "pytestqt" in res_tk_dry.stdout, res_tk_dry.stdout
        assert "gui lane (3 file(s)):" in res_tk_dry.stdout, res_tk_dry.stdout

        # Actually execute real tkinter widgets when Tcl/Tk + display are available.
        tk_available = False
        try:
            import tkinter as _tk_probe

            _probe_root = _tk_probe.Tk()
            _probe_root.withdraw()
            _probe_root.destroy()
            tk_available = True
        except Exception:
            tk_available = False
        if tk_available:
            res_tk_run = run_cmd(
                [str(binary), "-j", "4", "--no-cache", "--pytest", pytest_override],
                tk_repo,
                env=live_env,
            )
            assert "PASSED (4 passed)" in res_tk_run.stdout, res_tk_run.stdout
            assert "[PASS] gui" in res_tk_run.stdout, res_tk_run.stdout

        print("[11/11] [tool.pytest], conftest collect_ignore, pytest 9 subtests, and worker newlines...")
        compat_repo = tmp_dir / "compat-repo"
        write_file(
            compat_repo / "pyproject.toml",
            """[tool.pytest]
testpaths = ["tests"]
""",
        )
        write_file(
            compat_repo / "benchmarks" / "test_bench.py",
            "raise RuntimeError('benchmarks should be excluded by [tool.pytest] testpaths')\n",
        )
        write_file(
            compat_repo / "tests" / "conftest.py",
            """collect_ignore = ["test_ignored.py", "ignored_dir"]
collect_ignore_glob = ["test_glob_*.py"]
""",
        )
        write_file(
            compat_repo / "tests" / "test_ignored.py",
            "raise RuntimeError('test_ignored.py must be ignored by conftest.py')\n",
        )
        write_file(
            compat_repo / "tests" / "test_glob_skip.py",
            "raise RuntimeError('test_glob_skip.py must be ignored by collect_ignore_glob')\n",
        )
        write_file(
            compat_repo / "tests" / "ignored_dir" / "test_nested.py",
            "raise RuntimeError('ignored_dir must be ignored by collect_ignore')\n",
        )
        for idx in range(3):
            write_file(
                compat_repo / "tests" / f"test_ok_{idx}.py",
                f"def test_ok_{idx}():\n    assert True\n",
            )

        res_compat_dry = run_cmd(
            [str(binary), "--dry-run", "--pytest", pytest_override],
            compat_repo,
        )
        assert "test_bench.py" not in res_compat_dry.stdout, res_compat_dry.stdout

        for sched in ("dynamic", "static"):
            res_compat = run_cmd(
                [
                    str(binary),
                    "-j",
                    "2",
                    "--scheduler",
                    sched,
                    "--no-cache",
                    "--pytest",
                    pytest_override,
                ],
                compat_repo,
            )
            assert "PASSED (3 passed)" in res_compat.stdout, (sched, res_compat.stdout)

        # Verify pytest 9 native subtests are counted separately from passed tests.
        import pytest as _pytest_mod

        pytest_major = int(_pytest_mod.__version__.split(".", 1)[0])
        if pytest_major >= 9:
            subtest_repo = tmp_dir / "subtest-repo"
            write_file(
                subtest_repo / "tests" / "test_sub_a.py",
                """def test_sub_a(subtests):
    for i in range(4):
        with subtests.test(i=i):
            assert i >= 0
""",
            )
            write_file(
                subtest_repo / "tests" / "test_sub_b.py",
                """def test_sub_b(subtests):
    for i in range(2):
        with subtests.test(i=i):
            assert i >= 0
""",
            )
            for sched in ("dynamic", "static"):
                res_sub = run_cmd(
                    [
                        str(binary),
                        "-j",
                        "2",
                        "--scheduler",
                        sched,
                        "--no-cache",
                        "--pytest",
                        pytest_override,
                    ],
                    subtest_repo,
                )
                assert "PASSED (2 passed, 6 subtests passed)" in res_sub.stdout, (
                    sched,
                    res_sub.stdout,
                )

        # Verify dynamic worker failure output has single-spaced lines (no double CRLF).
        crlf_repo = tmp_dir / "crlf-repo"
        write_file(
            crlf_repo / "tests" / "test_fail.py",
            "def test_fail():\n    assert False\n",
        )
        for idx in range(2):
            write_file(
                crlf_repo / "tests" / f"test_pass_{idx}.py",
                f"def test_pass_{idx}():\n    assert True\n",
            )
        raw_fail = subprocess.run(
            [
                str(binary),
                "-j",
                "1",
                "--scheduler",
                "dynamic",
                "--no-cache",
                "--pytest",
                pytest_override,
            ],
            cwd=str(crlf_repo),
            capture_output=True,
        )
        assert raw_fail.returncode == 1, raw_fail.returncode
        assert b"\r\r\n" not in raw_fail.stdout, repr(raw_fail.stdout[:400])
        decoded_fail = raw_fail.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")
        assert "=== test session starts ===" in decoded_fail, decoded_fail
        assert "\n\nplatform " not in decoded_fail, repr(decoded_fail[:400])
        assert "\n\nrootdir: " not in decoded_fail, repr(decoded_fail[:400])
        # Piped (non-TTY) runs must keep stderr free of interactive spinner/carriage-return noise.
        assert b"\r" not in raw_fail.stderr, repr(raw_fail.stderr[:400])
        assert b"PROG " not in raw_fail.stdout, repr(raw_fail.stdout[:400])

        # Verify invalid UTF-8 bytes written directly to OS fd 1/2 do not drop batch output
        # in either dynamic workers or the warm serial lane.
        bad_utf8_repo = tmp_dir / "bad-utf8-repo"
        write_file(
            bad_utf8_repo / "pyproject.toml",
            '[tool.pytest.ini_options]\nmarkers = ["serial: serial lane"]\n',
        )
        write_file(
            bad_utf8_repo / "tests" / "test_bad_dyn.py",
            (
                "import os\n"
                "def test_bad_dyn():\n"
                "    os.write(1, b'DYN_OUT_BEFORE\\xff\\xfeDYN_OUT_AFTER\\n')\n"
                "    os.write(2, b'DYN_ERR_BEFORE\\xff\\xfeDYN_ERR_AFTER\\n')\n"
                "    assert False, 'dyn_boom_marker'\n"
            ),
        )
        for idx in range(2):
            write_file(
                bad_utf8_repo / "tests" / f"test_ok_{idx}.py",
                f"def test_ok_{idx}():\n    assert True\n",
            )
        res_bad_dyn = run_cmd(
            [
                str(binary),
                "-j",
                "2",
                "--scheduler=dynamic",
                "--no-cache",
                "--pytest",
                pytest_override,
                "--",
                "-s",
            ],
            bad_utf8_repo,
            check=False,
        )
        assert res_bad_dyn.returncode == 1, res_bad_dyn.stdout
        assert "DYN_OUT_BEFORE" in res_bad_dyn.stdout, res_bad_dyn.stdout
        assert "DYN_OUT_AFTER" in res_bad_dyn.stdout, res_bad_dyn.stdout
        assert "dyn_boom_marker" in res_bad_dyn.stdout, res_bad_dyn.stdout
        assert "DYN_ERR_BEFORE" in res_bad_dyn.stderr, res_bad_dyn.stderr
        assert "DYN_ERR_AFTER" in res_bad_dyn.stderr, res_bad_dyn.stderr

        bad_utf8_serial_repo = tmp_dir / "bad-utf8-serial-repo"
        write_file(
            bad_utf8_serial_repo / "pyproject.toml",
            '[tool.pytest.ini_options]\nmarkers = ["serial: serial lane"]\n',
        )
        write_file(
            bad_utf8_serial_repo / "tests" / "test_bad_serial.py",
            (
                "import os, pytest\n"
                "@pytest.mark.serial\n"
                "def test_bad_serial():\n"
                "    os.write(1, b'SER_OUT_BEFORE\\xff\\xfeSER_OUT_AFTER\\n')\n"
                "    os.write(2, b'SER_ERR_BEFORE\\xff\\xfeSER_ERR_AFTER\\n')\n"
                "    assert False, 'ser_boom_marker'\n"
            ),
        )
        for idx in range(3):
            write_file(
                bad_utf8_serial_repo / "tests" / f"test_ok_{idx}.py",
                f"def test_ok_{idx}():\n    assert True\n",
            )
        res_bad_serial = run_cmd(
            [
                str(binary),
                "-j",
                "2",
                "--scheduler=dynamic",
                "--no-cache",
                "--pytest",
                pytest_override,
                "--",
                "-s",
            ],
            bad_utf8_serial_repo,
            check=False,
        )
        assert res_bad_serial.returncode == 1, res_bad_serial.stdout
        assert "SER_OUT_BEFORE" in res_bad_serial.stdout, res_bad_serial.stdout
        assert "SER_OUT_AFTER" in res_bad_serial.stdout, res_bad_serial.stdout
        assert "ser_boom_marker" in res_bad_serial.stdout, res_bad_serial.stdout
        assert "SER_ERR_BEFORE" in res_bad_serial.stderr, res_bad_serial.stderr
        assert "SER_ERR_AFTER" in res_bad_serial.stderr, res_bad_serial.stderr

        # On Windows, verify global `<pyroot>/Scripts/pytest.exe` resolves parent `<pyroot>/python.exe`.
        if os.name == "nt":
            win_pyroot = tmp_dir / "win-global-py"
            write_file(win_pyroot / "python.exe", "")
            write_file(win_pyroot / "Scripts" / "pytest.exe", "")
            res_win_global = run_cmd(
                [
                    str(binary),
                    "-j",
                    "2",
                    "--scheduler=dynamic",
                    "--dry-run",
                    "--pytest",
                    str(win_pyroot / "Scripts" / "pytest.exe"),
                ],
                bad_utf8_repo,
            )
            assert "scheduler: dynamic" in res_win_global.stdout, res_win_global.stdout
            assert "non-Python pytest command" not in res_win_global.stdout, res_win_global.stdout

        # Verify --setup-only and --setup-plan do not corrupt timing cache (#90).
        setup_flag_repo = tmp_dir / "setup-flag-repo"
        write_file(
            setup_flag_repo / "test_slow_guard.py",
            "import time\n\ndef test_slow():\n    time.sleep(0.2)\n",
        )
        run_cmd(
            [str(binary), "-j", "1", "--pytest", pytest_override],
            setup_flag_repo,
        )
        cache_before = json.loads(
            (setup_flag_repo / ".fast-pytest-cache.json").read_text(encoding="utf-8")
        )
        for flag in ("--setup-only", "--setup-plan"):
            run_cmd(
                [str(binary), "-j", "1", "--pytest", pytest_override, "--", flag],
                setup_flag_repo,
            )
            cache_after = json.loads(
                (setup_flag_repo / ".fast-pytest-cache.json").read_text(encoding="utf-8")
            )
            assert cache_after == cache_before, (
                f"{flag} mutated timing cache: {cache_before} -> {cache_after}"
            )

        # #144/#145: partial-run and inspection flags from all argument sources must
        # not mutate or prune the timing cache.
        partial_cache_repo = tmp_dir / "partial-cache-repo"
        write_file(
            partial_cache_repo / "tests" / "test_partial.py",
            (
                "import time\n\n"
                "def test_one():\n    time.sleep(0.05)\n\n"
                "def test_two():\n    assert True\n"
            ),
        )
        run_cmd(
            [str(binary), "-j", "1", "--pytest", pytest_override],
            partial_cache_repo,
        )
        partial_cache_path = partial_cache_repo / ".fast-pytest-cache.json"
        partial_cache_before = json.loads(
            partial_cache_path.read_text(encoding="utf-8")
        )
        assert "tests/test_partial.py" in partial_cache_before
        assert "tests/test_partial.py::test_two" in partial_cache_before, (
            partial_cache_before
        )

        partial_env = os.environ.copy()
        partial_env["PYTEST_ADDOPTS"] = "-k test_one"
        res_partial_env = run_cmd(
            [str(binary), "-j", "1", "--pytest", pytest_override],
            partial_cache_repo,
            env=partial_env,
        )
        assert "1 passed" in res_partial_env.stdout, res_partial_env.stdout
        assert "1 deselected" in res_partial_env.stdout, res_partial_env.stdout
        assert json.loads(partial_cache_path.read_text(encoding="utf-8")) == (
            partial_cache_before
        ), "PYTEST_ADDOPTS partial run mutated timing cache"

        res_partial_cmd = run_cmd(
            [
                str(binary),
                "-j",
                "1",
                "--pytest",
                f'"{sys.executable}" -m pytest -k test_one',
            ],
            partial_cache_repo,
        )
        assert "1 passed" in res_partial_cmd.stdout, res_partial_cmd.stdout
        assert json.loads(partial_cache_path.read_text(encoding="utf-8")) == (
            partial_cache_before
        ), "--pytest -k partial run mutated timing cache"

        # Explicit `-o addopts="-k test_one"` override must not mutate the timing cache.
        res_partial_override = run_cmd(
            [
                str(binary),
                "-j",
                "1",
                "--pytest",
                pytest_override,
                "--",
                "-o",
                "addopts=-k test_one",
            ],
            partial_cache_repo,
        )
        assert "1 passed" in res_partial_override.stdout, res_partial_override.stdout
        assert json.loads(partial_cache_path.read_text(encoding="utf-8")) == (
            partial_cache_before
        ), "-o addopts partial run mutated timing cache"

        # Project config `addopts = ["-x"]` (fail-fast) must never mutate the timing cache.
        write_file(
            partial_cache_repo / "pyproject.toml",
            '[tool.pytest.ini_options]\naddopts = ["-x"]\n',
        )
        res_cfg_failfast = run_cmd(
            [str(binary), "-j", "1", "--pytest", pytest_override],
            partial_cache_repo,
        )
        assert "2 passed" in res_cfg_failfast.stdout, res_cfg_failfast.stdout
        assert json.loads(partial_cache_path.read_text(encoding="utf-8")) == (
            partial_cache_before
        ), "configured addopts -x run mutated timing cache"

        # Project config default selection `addopts = ["-k", "test_one"]` defines the
        # repo's default suite (like click's `-m 'not stress'`), so it records a
        # fingerprinted timing cache and invalidates stale entries from the previous profile (#181).
        write_file(
            partial_cache_repo / "pyproject.toml",
            '[tool.pytest.ini_options]\naddopts = ["-k", "test_one"]\n',
        )
        res_partial_cfg = run_cmd(
            [str(binary), "-j", "1", "--pytest", pytest_override],
            partial_cache_repo,
        )
        assert "1 passed" in res_partial_cfg.stdout, res_partial_cfg.stdout
        cfg_cache = json.loads(partial_cache_path.read_text(encoding="utf-8"))
        assert "__meta__/config_addopts_fp" in cfg_cache, cfg_cache
        assert "tests/test_partial.py::test_one" in cfg_cache, cfg_cache
        assert "tests/test_partial.py::test_two" not in cfg_cache, cfg_cache
        (partial_cache_repo / "pyproject.toml").unlink()
        partial_cache_before = cfg_cache

        for flag in ("--help", "--fixtures", "--markers", "--cache-show"):
            res_inspect = run_cmd(
                [str(binary), "-j", "1", "--pytest", pytest_override, "--", flag],
                partial_cache_repo,
            )
            assert res_inspect.returncode == 0, (flag, res_inspect.stdout)
            assert json.loads(partial_cache_path.read_text(encoding="utf-8")) == (
                partial_cache_before
            ), f"{flag} mutated timing cache"

        # Verify Unicode test and class names split across shards (#92).
        utf8_split_repo = tmp_dir / "utf8-split-repo"
        write_file(
            utf8_split_repo / "test_utf8_split.py",
            (
                "import time\n\n"
                "def test_café():\n"
                "    time.sleep(0.15)\n\n"
                "class TestCafé:\n"
                "    def test_über(self):\n"
                "        time.sleep(0.15)\n"
            ),
        )
        write_file(
            utf8_split_repo / "test_tiny.py",
            "def test_tiny():\n    assert True\n",
        )
        run_cmd(
            [str(binary), "-j", "2", "--pytest", pytest_override],
            utf8_split_repo,
        )
        res_utf8_dry = run_cmd(
            [str(binary), "-j", "2", "--dry-run", "--pytest", pytest_override],
            utf8_split_repo,
        )
        assert "test_utf8_split.py::test_café" in res_utf8_dry.stdout, res_utf8_dry.stdout
        assert (
            "test_utf8_split.py::TestCafé::test_über" in res_utf8_dry.stdout
        ), res_utf8_dry.stdout

        # Verify conftest.py collect_ignore files do not keep auto stuck in dynamic mode (#93).
        ignore_auto_repo = tmp_dir / "ignore-auto-repo"
        write_file(
            ignore_auto_repo / "tests" / "conftest.py",
            'collect_ignore = ["test_ig_1.py", "test_ig_2.py"]\n',
        )
        for idx in (1, 2):
            write_file(
                ignore_auto_repo / "tests" / f"test_ig_{idx}.py",
                "def test_should_not_run():\n    assert False\n",
            )
        for idx in range(1, 5):
            write_file(
                ignore_auto_repo / "tests" / f"test_real_{idx}.py",
                "def test_ok():\n    assert True\n",
            )
        run_cmd(
            [str(binary), "-j", "2", "--pytest", pytest_override],
            ignore_auto_repo,
        )
        res_ignore_dry = run_cmd(
            [str(binary), "-j", "2", "--dry-run", "--pytest", pytest_override],
            ignore_auto_repo,
        )
        assert "scheduler: static" in res_ignore_dry.stdout, res_ignore_dry.stdout
        assert "test_ig_" not in res_ignore_dry.stdout, res_ignore_dry.stdout

        # Verify cold concurrent runs without .pytest_cache never race on pytest-cache-files-* (#104).
        for attempt in range(5):
            cold_cache_repo = tmp_dir / f"cold-cache-race-{attempt}"
            for idx in range(4):
                write_file(
                    cold_cache_repo / f"test_c_{idx}.py",
                    f"def test_c_{idx}():\n    assert True\n",
                )
            res_cold_race = run_cmd(
                [str(binary), "-j", "4", "--no-cache", "--pytest", pytest_override],
                cold_cache_repo,
                check=False,
            )
            assert res_cold_race.returncode == 0, (
                f"cold concurrent run {attempt} failed:\n{res_cold_race.stdout}\n{res_cold_race.stderr}"
            )
            assert "pytest-cache-files-" not in res_cold_race.stdout, res_cold_race.stdout
            assert (cold_cache_repo / ".pytest_cache").is_dir()

        # Verify default norecursedirs skips hidden worktrees, explicit targeting works,
        # and CLI `-o norecursedirs=...` overrides discovery and pytest together (#105).
        wt_repo = tmp_dir / "worktree-norecurse-repo"
        write_file(
            wt_repo / "tests" / "test_main.py",
            "def test_main_ok():\n    assert True\n",
        )
        write_file(
            wt_repo / ".claude" / "worktrees" / "feat" / "test_stale_hidden.py",
            "def test_stale_hidden():\n    assert False\n",
        )
        res_wt_default = run_cmd(
            [str(binary), "-j", "2", "--no-cache", "--pytest", pytest_override],
            wt_repo,
        )
        assert "1 test file(s)" in res_wt_default.stdout, res_wt_default.stdout
        assert "test_stale_hidden" not in res_wt_default.stdout, res_wt_default.stdout

        res_wt_target = run_cmd(
            [
                str(binary),
                ".claude/worktrees/feat",
                "--dry-run",
                "--no-cache",
                "--pytest",
                pytest_override,
            ],
            wt_repo,
        )
        assert "test_stale_hidden.py" in res_wt_target.stdout, res_wt_target.stdout

        write_file(
            wt_repo / "worktrees" / "feat" / "test_wt_plain.py",
            "def test_wt_plain():\n    assert False\n",
        )
        res_wt_cli = run_cmd(
            [
                str(binary),
                "-j",
                "2",
                "--no-cache",
                "--pytest",
                pytest_override,
                "--",
                "-o",
                "norecursedirs=.* worktrees",
            ],
            wt_repo,
        )
        assert "1 test file(s)" in res_wt_cli.stdout, res_wt_cli.stdout
        assert "test_wt_plain" not in res_wt_cli.stdout, res_wt_cli.stdout

        # 12. Pytest config/discovery parity regressions (#129, #130, #127, #111,
        #     #112, #110, #131).
        print("Pytest config/discovery parity regressions (#129, #130, #127, #111, #112, #110, #131)...")

        # #129: INI parsing edge cases (quoted value, colon delimiter, trailing
        # comment on section header).
        ini_cases = [
            ("ini-quoted-testpaths", 'testpaths = "my tests"\n', "my tests/test_u.py"),
            ("ini-colon-delimiter", "testpaths: unit\n", "unit/test_u.py"),
            (
                "ini-section-header-comment",
                "testpaths = unit\n",
                "unit/test_u.py",
            ),
        ]
        for repo_name, body, expected in ini_cases:
            ini_repo = tmp_dir / repo_name
            header = (
                "[pytest] # comment\n"
                if repo_name == "ini-section-header-comment"
                else "[pytest]\n"
            )
            write_file(ini_repo / "pytest.ini", header + body)
            target_dir = expected.rsplit("/", 1)[0]
            write_file(
                ini_repo / target_dir / "test_u.py",
                "def test_u():\n    assert True\n",
            )
            write_file(
                ini_repo / "other" / "test_decoy.py",
                "def test_decoy():\n    assert True\n",
            )
            res_ini = run_dry_plan(binary, pytest_override, ini_repo)
            assert expected in res_ini.stdout, (repo_name, res_ini.stdout)
            assert "other/test_decoy.py" not in res_ini.stdout, (repo_name, res_ini.stdout)

        # #130: forwarded pytest config overrides after `--`.
        fwd_c_repo = tmp_dir / "fwd-config-custom-ini"
        write_file(fwd_c_repo / "custom.ini", "[pytest]\ntestpaths = unit\n")
        write_file(fwd_c_repo / "unit" / "test_u.py", "def test_u():\n    assert True\n")
        write_file(fwd_c_repo / "other" / "test_o.py", "def test_o():\n    assert False\n")
        res_fwd_c = run_dry_plan(
            binary, pytest_override, fwd_c_repo, ["-c", "custom.ini"]
        )
        assert "unit/test_u.py" in res_fwd_c.stdout, res_fwd_c.stdout
        assert "other/test_o.py" not in res_fwd_c.stdout, res_fwd_c.stdout

        fwd_o_repo = tmp_dir / "fwd-config-o-testpaths"
        write_file(fwd_o_repo / "unit" / "test_u.py", "def test_u():\n    assert True\n")
        write_file(
            fwd_o_repo / "other" / "test_o.py",
            "def test_o():\n    assert False, 'decoy should not run'\n",
        )
        res_fwd_o_dry = run_dry_plan(
            binary, pytest_override, fwd_o_repo, ["-o", "testpaths=unit"]
        )
        assert "unit/test_u.py" in res_fwd_o_dry.stdout, res_fwd_o_dry.stdout
        assert "other/test_o.py" not in res_fwd_o_dry.stdout, res_fwd_o_dry.stdout

        res_fwd_o_run = run_cmd(
            [
                str(binary),
                "-j",
                "2",
                "--no-cache",
                "--pytest",
                pytest_override,
                "--",
                "-o",
                "testpaths=unit",
            ],
            fwd_o_repo,
            check=False,
        )
        assert res_fwd_o_run.returncode == 0, (
            res_fwd_o_run.returncode,
            res_fwd_o_run.stdout,
            res_fwd_o_run.stderr,
        )
        assert "PASSED (1 passed)" in res_fwd_o_run.stdout, res_fwd_o_run.stdout

        # #127: python_files config/override and Windows case-insensitive matching.
        pyfiles_repo = tmp_dir / "python-files-config"
        write_file(pyfiles_repo / "pytest.ini", "[pytest]\npython_files = check_*.py\n")
        write_file(pyfiles_repo / "check_x.py", "def test_check():\n    assert True\n")
        write_file(pyfiles_repo / "test_y.py", "def test_should_not_collect():\n    assert True\n")
        res_pyfiles = run_dry_plan(binary, pytest_override, pyfiles_repo)
        assert "check_x.py" in res_pyfiles.stdout, res_pyfiles.stdout
        assert "test_y.py" not in res_pyfiles.stdout, res_pyfiles.stdout

        pyfiles_override_repo = tmp_dir / "python-files-override"
        write_file(
            pyfiles_override_repo / "spec_a.py",
            "def test_spec():\n    assert True\n",
        )
        write_file(
            pyfiles_override_repo / "test_fail.py",
            "def test_decoy():\n    assert False, 'test_fail.py should be excluded by -o python_files'\n",
        )
        res_pyfiles_override = run_dry_plan(
            binary,
            pytest_override,
            pyfiles_override_repo,
            ["-o", "python_files=spec_*.py"],
        )
        assert "spec_a.py" in res_pyfiles_override.stdout, res_pyfiles_override.stdout
        assert "test_fail.py" not in res_pyfiles_override.stdout, (
            res_pyfiles_override.stdout
        )
        res_pyfiles_override_run = run_cmd(
            [
                str(binary),
                "-j",
                "2",
                "--no-cache",
                "--pytest",
                pytest_override,
                "--",
                "-o",
                "python_files=spec_*.py",
            ],
            pyfiles_override_repo,
            check=False,
        )
        assert res_pyfiles_override_run.returncode == 0, (
            res_pyfiles_override_run.returncode,
            res_pyfiles_override_run.stdout,
            res_pyfiles_override_run.stderr,
        )
        assert "PASSED (1 passed)" in res_pyfiles_override_run.stdout, (
            res_pyfiles_override_run.stdout
        )

        if os.name == "nt":
            case_repo = tmp_dir / "windows-case-insensitive-testname"
            write_file(
                case_repo / "tests" / "Test_Foo.py",
                "def test_upper():\n    assert True\n",
            )
            res_case = run_dry_plan(binary, pytest_override, case_repo)
            assert "Test_Foo.py" in res_case.stdout, res_case.stdout

        # #111: pytest.ini beats pyproject.toml even when fast-pytest parses no
        # keys from pytest.ini.
        precedence_repo = tmp_dir / "config-precedence-pytestini"
        write_file(precedence_repo / "pytest.ini", "[pytest]\naddopts = -q\n")
        write_file(
            precedence_repo / "pyproject.toml",
            '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n',
        )
        write_file(precedence_repo / "tests" / "test_t.py", "def test_t():\n    assert True\n")
        write_file(precedence_repo / "test_root.py", "def test_root():\n    assert True\n")
        res_precedence = run_dry_plan(binary, pytest_override, precedence_repo)
        assert "tests/test_t.py" in res_precedence.stdout, res_precedence.stdout
        assert "test_root.py" in res_precedence.stdout, res_precedence.stdout

        # #112: pytest 9 config filenames (pytest.toml and .pytest.ini).
        toml_repo = tmp_dir / "pytest9-toml-config"
        write_file(toml_repo / "pytest.toml", '[pytest]\ntestpaths = ["tests"]\n')
        write_file(toml_repo / "tests" / "test_t.py", "def test_t():\n    assert True\n")
        write_file(toml_repo / "test_root.py", "def test_root():\n    assert True\n")
        res_toml = run_dry_plan(binary, pytest_override, toml_repo)
        assert "tests/test_t.py" in res_toml.stdout, res_toml.stdout
        assert "test_root.py" not in res_toml.stdout, res_toml.stdout

        dot_ini_repo = tmp_dir / "pytest9-dot-ini-config"
        write_file(dot_ini_repo / ".pytest.ini", "[pytest]\ntestpaths = tests\n")
        write_file(dot_ini_repo / "tests" / "test_t.py", "def test_t():\n    assert True\n")
        write_file(dot_ini_repo / "test_root.py", "def test_root():\n    assert True\n")
        res_dot_ini = run_dry_plan(binary, pytest_override, dot_ini_repo)
        assert "tests/test_t.py" in res_dot_ini.stdout, res_dot_ini.stdout
        assert "test_root.py" not in res_dot_ini.stdout, res_dot_ini.stdout

        changed_toml_repo = tmp_dir / "changed-pytest-toml-trigger"
        write_file(
            changed_toml_repo / "pytest.toml", '[pytest]\ntestpaths = ["tests"]\n'
        )
        write_file(
            changed_toml_repo / "tests" / "test_t.py",
            "def test_t():\n    assert True\n",
        )
        write_file(
            changed_toml_repo / "test_root.py",
            "def test_root():\n    assert True\n",
        )
        git_env = isolated_git_env()
        run_cmd(["git", "init", "-q"], changed_toml_repo, env=git_env)
        run_cmd(
            ["git", "config", "user.email", "e2e@example.com"],
            changed_toml_repo,
            env=git_env,
        )
        run_cmd(
            ["git", "config", "user.name", "E2E"],
            changed_toml_repo,
            env=git_env,
        )
        run_cmd(["git", "add", "."], changed_toml_repo, env=git_env)
        run_cmd(
            ["git", "commit", "-q", "-m", "initial"],
            changed_toml_repo,
            env=git_env,
        )
        write_file(
            changed_toml_repo / "pytest.toml",
            '# changed config marker\n[pytest]\ntestpaths = ["tests"]\n',
        )
        res_changed_toml = run_cmd(
            [
                str(binary),
                "--changed",
                "--dry-run",
                "-v",
                "--no-cache",
                "--pytest",
                pytest_override,
            ],
            changed_toml_repo,
            env=git_env,
        )
        assert "no affected test files" not in res_changed_toml.stdout, (
            res_changed_toml.stdout
        )
        assert "tests/test_t.py" in res_changed_toml.stdout, res_changed_toml.stdout

        # #110: hardcoded IGNORED_DIRS no longer drops target/env; empty
        # -o norecursedirs= discovers venv tests while still skipping any
        # directory containing pyvenv.cfg.
        ignored_dirs_repo = tmp_dir / "ignored-dirs-default"
        write_file(
            ignored_dirs_repo / "test_root.py",
            "def test_root():\n    assert True\n",
        )
        write_file(
            ignored_dirs_repo / "target" / "test_t.py",
            "def test_t():\n    assert True\n",
        )
        write_file(
            ignored_dirs_repo / "env" / "test_e.py",
            "def test_e():\n    assert True\n",
        )
        res_ignored_default = run_dry_plan(binary, pytest_override, ignored_dirs_repo)
        for expected in (
            "test_root.py",
            "target/test_t.py",
            "env/test_e.py",
        ):
            assert expected in res_ignored_default.stdout, (
                expected,
                res_ignored_default.stdout,
            )

        venv_repo = tmp_dir / "ignored-dirs-venv-override"
        write_file(venv_repo / "test_root.py", "def test_root():\n    assert True\n")
        write_file(venv_repo / "venv" / "test_v.py", "def test_v():\n    assert True\n")
        res_venv_default = run_dry_plan(binary, pytest_override, venv_repo)
        assert "venv/test_v.py" not in res_venv_default.stdout, (
            res_venv_default.stdout
        )
        res_venv_override = run_dry_plan(
            binary, pytest_override, venv_repo, ["-o", "norecursedirs="]
        )
        assert "test_root.py" in res_venv_override.stdout, res_venv_override.stdout
        assert "venv/test_v.py" in res_venv_override.stdout, res_venv_override.stdout

        fakevenv_repo = tmp_dir / "ignored-dirs-fake-venv"
        write_file(fakevenv_repo / "test_root.py", "def test_root():\n    assert True\n")
        write_file(fakevenv_repo / "fakevenv" / "pyvenv.cfg", "home = /usr/bin\n")
        write_file(
            fakevenv_repo / "fakevenv" / "test_fake.py",
            "def test_fake():\n    assert True\n",
        )
        res_fakevenv = run_dry_plan(
            binary, pytest_override, fakevenv_repo, ["-o", "norecursedirs="]
        )
        assert "test_root.py" in res_fakevenv.stdout, res_fakevenv.stdout
        assert "fakevenv/test_fake.py" not in res_fakevenv.stdout, (
            res_fakevenv.stdout
        )

        # #131: fnmatch_ex semantics for norecursedirs (char class and path
        # pattern anchored at root).
        fnmatch_repo = tmp_dir / "norecursedirs-fnmatch-class"
        write_file(
            fnmatch_repo / "pytest.ini", "[pytest]\nnorecursedirs = env[12]\n"
        )
        for idx in (1, 2, 3):
            write_file(
                fnmatch_repo / f"env{idx}" / f"test_{idx}.py",
                f"def test_{idx}():\n    assert True\n",
            )
        res_fnmatch = run_dry_plan(binary, pytest_override, fnmatch_repo)
        assert "env3/test_3.py" in res_fnmatch.stdout, res_fnmatch.stdout
        assert "env1/test_1.py" not in res_fnmatch.stdout, res_fnmatch.stdout
        assert "env2/test_2.py" not in res_fnmatch.stdout, res_fnmatch.stdout

        fnmatch_path_repo = tmp_dir / "norecursedirs-fnmatch-path"
        write_file(
            fnmatch_path_repo / "pytest.ini", "[pytest]\nnorecursedirs = tests/skip\n"
        )
        write_file(
            fnmatch_path_repo / "tests" / "test_a.py",
            "def test_a():\n    assert True\n",
        )
        write_file(
            fnmatch_path_repo / "tests" / "skip" / "test_s.py",
            "def test_s():\n    assert True\n",
        )
        res_fnmatch_path = run_dry_plan(binary, pytest_override, fnmatch_path_repo)
        assert "tests/test_a.py" in res_fnmatch_path.stdout, res_fnmatch_path.stdout
        assert "tests/skip/test_s.py" not in res_fnmatch_path.stdout, (
            res_fnmatch_path.stdout
        )

        # #133: explicitly passed files are not filtered by collect_ignore, while
        # explicitly passed directories still apply their own conftest ignores.
        explicit_ig_repo = tmp_dir / "explicit-collect-ignore"
        write_file(
            explicit_ig_repo / "tests" / "conftest.py",
            'collect_ignore = ["test_ig.py"]\n',
        )
        write_file(
            explicit_ig_repo / "tests" / "test_ig.py",
            "def test_ig():\n    assert True\n",
        )
        write_file(
            explicit_ig_repo / "tests" / "test_ok.py",
            "def test_ok():\n    assert True\n",
        )
        # Positional PATHS must come before `--`.
        res_explicit_ig_file = run_cmd(
            [
                str(binary),
                "--dry-run",
                "-v",
                "--no-cache",
                "--pytest",
                pytest_override,
                "tests/test_ig.py",
            ],
            explicit_ig_repo,
        )
        assert "tests/test_ig.py" in res_explicit_ig_file.stdout, (
            res_explicit_ig_file.stdout
        )
        res_explicit_ig_dir = run_cmd(
            [
                str(binary),
                "--dry-run",
                "-v",
                "--no-cache",
                "--pytest",
                pytest_override,
                "tests",
            ],
            explicit_ig_repo,
        )
        assert "tests/test_ok.py" in res_explicit_ig_dir.stdout, (
            res_explicit_ig_dir.stdout
        )
        assert "tests/test_ig.py" not in res_explicit_ig_dir.stdout, (
            res_explicit_ig_dir.stdout
        )

        # #134: collect_ignore entries with `..` must not leak into sibling subtrees.
        dotdot_repo = tmp_dir / "collect-ignore-dotdot"
        write_file(
            dotdot_repo / "tests" / "conftest.py",
            'collect_ignore = ["../other/test_x.py"]\n',
        )
        write_file(
            dotdot_repo / "tests" / "test_a.py",
            "def test_a():\n    assert True\n",
        )
        write_file(
            dotdot_repo / "other" / "test_x.py",
            "def test_x():\n    assert True\n",
        )
        res_dotdot = run_dry_plan(binary, pytest_override, dotdot_repo)
        assert "tests/test_a.py" in res_dotdot.stdout, res_dotdot.stdout
        assert "other/test_x.py" in res_dotdot.stdout, res_dotdot.stdout

        # #123: --changed honors explicitly targeted files/dirs under norecursedirs.
        changed_hidden_repo = tmp_dir / "changed-explicit-hidden"
        write_file(
            changed_hidden_repo / ".hidden" / "test_h.py",
            "def test_h():\n    assert True\n",
        )
        write_file(
            changed_hidden_repo / "test_root.py",
            "def test_root():\n    assert True\n",
        )
        git_env = isolated_git_env()
        run_cmd(["git", "init", "-q"], changed_hidden_repo, env=git_env)
        run_cmd(
            ["git", "config", "user.email", "e2e@example.com"],
            changed_hidden_repo,
            env=git_env,
        )
        run_cmd(
            ["git", "config", "user.name", "E2E"],
            changed_hidden_repo,
            env=git_env,
        )
        run_cmd(["git", "add", "-f", "."], changed_hidden_repo, env=git_env)
        run_cmd(
            ["git", "commit", "-q", "-m", "initial"],
            changed_hidden_repo,
            env=git_env,
        )
        write_file(
            changed_hidden_repo / ".hidden" / "test_h.py",
            "def test_h():\n    assert True\n# changed\n",
        )
        res_changed_hidden = run_cmd(
            [
                str(binary),
                "--changed",
                ".hidden/test_h.py",
                "--dry-run",
                "-v",
                "--no-cache",
                "--pytest",
                pytest_override,
            ],
            changed_hidden_repo,
            env=git_env,
        )
        assert ".hidden/test_h.py" in res_changed_hidden.stdout, (
            res_changed_hidden.stdout
        )
        write_file(
            changed_hidden_repo / ".hidden" / "test_h.py",
            "def test_h():\n    assert True\n# changed again\n",
        )
        res_changed_hidden_dir = run_cmd(
            [
                str(binary),
                "--changed",
                ".hidden",
                "--dry-run",
                "-v",
                "--no-cache",
                "--pytest",
                pytest_override,
            ],
            changed_hidden_repo,
            env=git_env,
        )
        assert ".hidden/test_h.py" in res_changed_hidden_dir.stdout, (
            res_changed_hidden_dir.stdout
        )

        # 13. CLI argument parsing, path resolution, and empty-discovery JUnit
        #     handling (#114, #117, #118, #113, #116).
        print("CLI parsing, path resolution, and empty-discovery JUnit regressions...")
        cli_repo = tmp_dir / "cli-args-repo"
        write_file(
            cli_repo / "tests" / "test_a.py",
            "def test_a():\n    assert True\n",
        )

        # #114: missing option value must not swallow the next option token.
        res_missing_val = run_cmd(
            [
                str(binary),
                "--serial-pattern",
                "--dry-run",
                "--no-cache",
                "--pytest",
                pytest_override,
            ],
            cli_repo,
            check=False,
        )
        assert res_missing_val.returncode == 2, (
            res_missing_val.returncode,
            res_missing_val.stdout,
            res_missing_val.stderr,
        )
        assert "missing value for --serial-pattern" in res_missing_val.stderr, (
            res_missing_val.stderr
        )
        assert "PASSED" not in res_missing_val.stdout, res_missing_val.stdout

        # Inline leading-dash values remain accepted (validated downstream where relevant).
        res_inline_dash = run_cmd(
            [
                str(binary),
                "--serial-pattern=-weird",
                "--dry-run",
                "--no-cache",
                "--pytest",
                pytest_override,
            ],
            cli_repo,
        )
        assert "planned 1 test file(s)" in res_inline_dash.stdout, res_inline_dash.stdout
        assert "tests/test_a.py" in res_inline_dash.stdout, res_inline_dash.stdout

        # #117: empty quoted --pytest program fails during CLI parsing.
        res_empty_prog = run_cmd(
            [
                str(binary),
                "--pytest",
                '""',
                "--dry-run",
                "--no-cache",
            ],
            cli_repo,
            check=False,
        )
        assert res_empty_prog.returncode == 2, (
            res_empty_prog.returncode,
            res_empty_prog.stdout,
            res_empty_prog.stderr,
        )
        assert "--pytest command cannot be empty" in res_empty_prog.stderr, (
            res_empty_prog.stderr
        )

        # #118: forwarded --junitxml with missing/empty/option-like value is rejected
        # before the dry-run early return.
        for bad_junit_args in (
            ["--junitxml"],
            ["--junitxml", ""],
            ["--junitxml", "--changed"],
            ["--junit-xml"],
        ):
            res_bad_junit = run_cmd(
                [str(binary), "--dry-run", "--", *bad_junit_args],
                cli_repo,
                check=False,
            )
            assert res_bad_junit.returncode == 2, (
                bad_junit_args,
                res_bad_junit.returncode,
                res_bad_junit.stdout,
                res_bad_junit.stderr,
            )
            assert "missing value for --junitxml" in res_bad_junit.stderr, (
                bad_junit_args,
                res_bad_junit.stderr,
            )

        # #113: stale JUnit XML is replaced with an empty merged report on empty discovery.
        empty_proj = tmp_dir / "empty-discovery-junit-repo"
        write_file(empty_proj / "README.txt", "no tests here\n")
        stale_xml = empty_proj / "stale.xml"
        write_file(stale_xml, "STALE\n")
        res_empty_junit = run_cmd(
            [
                str(binary),
                "--no-cache",
                "--pytest",
                pytest_override,
                "--junitxml",
                "stale.xml",
            ],
            empty_proj,
            check=False,
        )
        assert res_empty_junit.returncode == 5, (
            res_empty_junit.returncode,
            res_empty_junit.stdout,
            res_empty_junit.stderr,
        )
        assert "no matching test files found" in res_empty_junit.stdout, (
            res_empty_junit.stdout
        )
        assert str(stale_xml.read_text(encoding="utf-8")).startswith("<?xml"), (
            stale_xml.read_text(encoding="utf-8")
        )
        stale_tree = ET.parse(stale_xml)
        assert stale_tree.getroot().tag == "testsuites"
        assert int(stale_tree.getroot().attrib["tests"]) == 0

        # Forwarded -- --junitxml also overwrites stale report on empty discovery.
        write_file(stale_xml, "STALE2\n")
        res_empty_fwd_junit = run_cmd(
            [
                str(binary),
                "--no-cache",
                "--pytest",
                pytest_override,
                "--",
                "--junitxml",
                "stale.xml",
            ],
            empty_proj,
            check=False,
        )
        assert res_empty_fwd_junit.returncode == 5, (
            res_empty_fwd_junit.returncode,
            res_empty_fwd_junit.stdout,
            res_empty_fwd_junit.stderr,
        )
        fwd_stale_tree = ET.parse(stale_xml)
        assert int(fwd_stale_tree.getroot().attrib["tests"]) == 0

        # --dry-run must never write reports, even when discovery is empty.
        write_file(stale_xml, "STALE3\n")
        res_empty_dry_junit = run_cmd(
            [
                str(binary),
                "--dry-run",
                "--no-cache",
                "--pytest",
                pytest_override,
                "--junitxml",
                "stale.xml",
            ],
            empty_proj,
            check=False,
        )
        assert res_empty_dry_junit.returncode == 5, res_empty_dry_junit.returncode
        assert stale_xml.read_text(encoding="utf-8") == "STALE3\n", (
            stale_xml.read_text(encoding="utf-8")
        )

        # #113: --changed with no affected tests exits 0 and overwrites stale report.
        changed_junit_repo = tmp_dir / "changed-empty-junit-repo"
        write_file(
            changed_junit_repo / "tests" / "test_only.py",
            "def test_only():\n    assert True\n",
        )
        changed_stale_xml = changed_junit_repo / "stale.xml"
        write_file(changed_stale_xml, "STALE\n")
        git_env = isolated_git_env()
        run_cmd(["git", "init", "-q"], changed_junit_repo, env=git_env)
        run_cmd(
            ["git", "config", "user.email", "e2e@example.com"],
            changed_junit_repo,
            env=git_env,
        )
        run_cmd(
            ["git", "config", "user.name", "E2E"],
            changed_junit_repo,
            env=git_env,
        )
        run_cmd(["git", "add", "."], changed_junit_repo, env=git_env)
        run_cmd(
            ["git", "commit", "-q", "-m", "initial"],
            changed_junit_repo,
            env=git_env,
        )
        res_changed_junit = run_cmd(
            [
                str(binary),
                "--changed",
                "--no-cache",
                "--pytest",
                pytest_override,
                "--junitxml",
                "stale.xml",
            ],
            changed_junit_repo,
            env=git_env,
            check=False,
        )
        assert res_changed_junit.returncode == 0, (
            res_changed_junit.returncode,
            res_changed_junit.stdout,
            res_changed_junit.stderr,
        )
        assert "no affected test files to run" in res_changed_junit.stdout, (
            res_changed_junit.stdout
        )
        changed_stale_text = changed_stale_xml.read_text(encoding="utf-8")
        assert changed_stale_text.startswith("<?xml"), changed_stale_text
        changed_tree = ET.parse(changed_stale_xml)
        assert int(changed_tree.getroot().attrib["tests"]) == 0

        # #116: relative positional PATHS resolve against invocation cwd, not --root;
        # config paths remain root-relative.
        path_parent = tmp_dir / "path-resolution-parent"
        sub_proj = path_parent / "sub"
        write_file(
            sub_proj / "tests" / "test_a.py",
            "def test_a():\n    assert True\n",
        )
        write_file(
            sub_proj / "tests" / "test_b.py",
            "def test_b():\n    assert False, 'test_b should not run'\n",
        )
        res_path_dry = run_cmd(
            [
                str(binary),
                "--root",
                "sub",
                "sub/tests/test_a.py",
                "--dry-run",
                "-v",
                "--no-cache",
                "--pytest",
                pytest_override,
            ],
            path_parent,
        )
        assert "tests/test_a.py" in res_path_dry.stdout, res_path_dry.stdout
        assert "tests/test_b.py" not in res_path_dry.stdout, res_path_dry.stdout

        res_path_run = run_cmd(
            [
                str(binary),
                "--root",
                "sub",
                "sub/tests/test_a.py",
                "--no-cache",
                "--pytest",
                pytest_override,
            ],
            path_parent,
        )
        assert "PASSED (1 passed)" in res_path_run.stdout, res_path_run.stdout

        # --changed with an absolute in-root positional path works from outside root.
        git_env = isolated_git_env()
        run_cmd(["git", "init", "-q"], sub_proj, env=git_env)
        run_cmd(
            ["git", "config", "user.email", "e2e@example.com"],
            sub_proj,
            env=git_env,
        )
        run_cmd(["git", "config", "user.name", "E2E"], sub_proj, env=git_env)
        run_cmd(["git", "add", "."], sub_proj, env=git_env)
        run_cmd(
            ["git", "commit", "-q", "-m", "initial"], sub_proj, env=git_env
        )
        write_file(
            sub_proj / "tests" / "test_a.py",
            "def test_a():\n    assert True\n# touched\n",
        )
        res_abs_changed = run_cmd(
            [
                str(binary),
                "--root",
                "sub",
                "--changed",
                str(sub_proj / "tests" / "test_a.py"),
                "--dry-run",
                "-v",
                "--no-cache",
                "--pytest",
                pytest_override,
            ],
            path_parent,
            env=git_env,
        )
        assert "tests/test_a.py" in res_abs_changed.stdout, res_abs_changed.stdout

        test_wrapper_fallback_regressions(binary, tmp_dir, pytest_override)
        test_junit_merge_cdata_and_nested_suite_regression(
            binary, tmp_dir, pytest_override
        )
        run_ignore_collect_explicit_target_regression(binary, pytest_override, tmp_dir)
        run_discovery_regression_checks(binary, pytest_override, tmp_dir)
        run_coverage_junit_flag_sources_regression(binary, pytest_override, tmp_dir)
        run_changed_graph_cache_regression(binary, pytest_override, tmp_dir)
        run_coverage_semantics_regressions(binary, pytest_override, tmp_dir)
        run_subdir_rootdir_timing_cache_regression(binary, pytest_override, tmp_dir)
        run_root_config_pin_regression(binary, pytest_override, tmp_dir)
        run_static_shard_order_regression(binary, pytest_override, tmp_dir)
        run_collinear_import_cost_regression(binary, pytest_override, tmp_dir)
        run_fixture_aware_splitting_regression(binary, pytest_override, tmp_dir)
        run_thread_pool_caps_regression(binary, pytest_override, tmp_dir)
        run_param_split_completeness_regression(binary, pytest_override, tmp_dir)
        run_param_cache_bloat_regression()
        run_pool_env_parity_regression(binary, pytest_override, tmp_dir)
        run_collection_error_abort_regression(binary, pytest_override, tmp_dir)
        run_subdir_rootdir_collapse_regression(binary, pytest_override, tmp_dir)
        run_negated_mark_fast_skip_regression(binary, pytest_override, tmp_dir)
        run_windows_std_handle_and_worker_error_regression(
            binary, pytest_override, tmp_dir
        )
        run_param_drift_with_addopts_mark_regression(
            binary, pytest_override, tmp_dir
        )
        run_k_prefilter_regression(binary, pytest_override, tmp_dir)

        print("All E2E tests passed!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def make_pytest_wrapper(directory: Path) -> str:
    """Create a custom pytest wrapper so the timing-plugin path is unavailable."""
    # A Python wrapper avoids shell argument mangling (e.g. `&` in paths on cmd.exe)
    # and is not recognized as `<python> -m pytest`, so fast-pytest falls back to
    # classic static sharding without the timing plugin.
    script = directory / "wrap_pytest.py"
    write_file(
        script,
        "import sys\n"
        "import pytest\n"
        "sys.exit(pytest.main(sys.argv[1:]))\n",
    )
    return f'"{sys.executable}" "{script}"'


def test_wrapper_fallback_regressions(
    binary: Path, tmp_dir: Path, pytest_override: str
) -> None:
    # #157: a test printing a summary-like line must not corrupt fallback counts.
    print("Wrapper fallback summary parsing regression (#157)...")
    summary_repo = tmp_dir / "wrapper-summary-repo"
    write_file(
        summary_repo / "test_a.py",
        "def test_fail():\n    print('1 passed in 0.01s')\n    assert False\n",
    )
    wrapper = make_pytest_wrapper(summary_repo)
    res_summary = run_cmd(
        [
            str(binary),
            "--no-cache",
            "--pytest",
            wrapper,
        ],
        summary_repo,
        check=False,
    )
    assert res_summary.returncode == 1, (res_summary.stdout, res_summary.stderr)
    assert "FAILED (1 failed)" in res_summary.stdout, res_summary.stdout
    assert "1 failed, 1 passed" not in res_summary.stdout, res_summary.stdout

    # Also check quiet mode where pytest's final summary has no `===` banner.
    res_summary_q = run_cmd(
        [
            str(binary),
            "--no-cache",
            "--pytest",
            wrapper,
            "--",
            "-q",
        ],
        summary_repo,
        check=False,
    )
    assert res_summary_q.returncode == 1, (res_summary_q.stdout, res_summary_q.stderr)
    assert "FAILED (1 failed)" in res_summary_q.stdout, res_summary_q.stdout
    assert "1 failed, 1 passed" not in res_summary_q.stdout, res_summary_q.stdout

    # #147: paths with XML entities in JUnit attributes must populate the timing cache.
    print("Wrapper JUnit entity unescape cache regression (#147)...")
    entity_repo = tmp_dir / "wrapper-entity-repo"
    write_file(
        entity_repo / "a&b" / "test_x.py",
        "def test_x():\n    assert True\n",
    )
    entity_wrapper = make_pytest_wrapper(entity_repo)
    res_entity = run_cmd(
        [
            str(binary),
            "--pytest",
            entity_wrapper,
        ],
        entity_repo,
    )
    assert "PASSED (1 passed)" in res_entity.stdout, res_entity.stdout
    entity_cache = entity_repo / ".fast-pytest-cache.json"
    assert entity_cache.is_file(), (
        "timing cache must be written for paths with XML entities\n"
        + res_entity.stdout
    )
    entity_timings = json.loads(entity_cache.read_text(encoding="utf-8"))
    assert "a&b/test_x.py" in entity_timings, entity_timings


def test_junit_merge_cdata_and_nested_suite_regression(
    binary: Path, tmp_dir: Path, pytest_override: str
) -> None:
    # #159: CDATA containing a literal `</testsuite>` and quoted `>` in attributes
    # must not truncate or mis-total merged JUnit XML.
    print("JUnit XML merge/scanner regression (#159)...")
    repo = tmp_dir / "junit-cdata-repo"
    write_file(
        repo / "tests" / "test_a.py",
        "def test_fail():\n"
        "    print('</testsuite><testsuite name=\"fake\" tests=\"99\">')\n"
        "    assert False\n",
    )
    res = run_cmd(
        [
            str(binary),
            "--no-cache",
            "--pytest",
            pytest_override,
            "--junitxml",
            "reports/merged.xml",
        ],
        repo,
        check=False,
    )
    assert res.returncode == 1, (res.stdout, res.stderr)
    xml_path = repo / "reports" / "merged.xml"
    assert xml_path.is_file(), res.stdout
    xml_text = xml_path.read_text(encoding="utf-8")
    tree = ET.parse(xml_path)
    root = tree.getroot()
    assert root.tag == "testsuites"
    assert int(root.attrib["tests"]) == 1, root.attrib
    assert int(root.attrib["failures"]) == 1, root.attrib
    assert len(root.findall("testsuite")) == 1, xml_text
    assert "<testsuite name=\"fake\"" not in xml_text, xml_text
    assert "&lt;/testsuite&gt;" in xml_text, xml_text


def run_ignore_collect_explicit_target_regression(
    binary: Path, pytest_override: str, tmp_dir: Path
) -> None:
    """#152: explicit target files must run even when pytest_ignore_collect ignores them."""
    repo = tmp_dir / "ignore-collect-explicit-repo"
    write_file(
        repo / "conftest.py",
        """def pytest_ignore_collect(collection_path, config):
    return collection_path.name == "test_a.py"
""",
    )
    write_file(repo / "test_a.py", "def test_a():\n    assert True\n")
    write_file(repo / "test_b.py", "def test_b():\n    assert True\n")

    direct = run_cmd([sys.executable, "-m", "pytest", "-q", "test_a.py"], repo)
    assert "1 passed" in direct.stdout, direct.stdout

    for scheduler in ("dynamic", "static"):
        res = run_cmd(
            [
                str(binary),
                "--no-cache",
                "-j",
                "2",
                "--scheduler",
                scheduler,
                "--pytest",
                pytest_override,
                "test_a.py",
            ],
            repo,
        )
        assert "PASSED (1 passed)" in res.stdout, (scheduler, res.stdout, res.stderr)

    # Directory-root discovery still honors pytest_ignore_collect.
    for scheduler in ("dynamic", "static"):
        res = run_cmd(
            [
                str(binary),
                "--no-cache",
                "-j",
                "2",
                "--scheduler",
                scheduler,
                "--pytest",
                pytest_override,
            ],
            repo,
        )
        assert "PASSED (1 passed)" in res.stdout, (scheduler, res.stdout, res.stderr)


def run_coverage_junit_flag_sources_regression(
    binary: Path, pytest_override: str, tmp_dir: Path
) -> None:
    """#153: isolate/merge coverage and JUnit flags from addopts, --pytest, and PYTEST_ADDOPTS."""
    print("Coverage/JUnit flag sources regression (#153)...")
    repo = tmp_dir / "flag-sources-repo"
    write_file(
        repo / "pyproject.toml",
        "[tool.pytest.ini_options]\n",
    )
    write_file(
        repo / "calc.py",
        "def add(a, b):\n    return a + b\n",
    )
    write_file(
        repo / "test_a.py",
        "from calc import add\n\ndef test_a():\n    assert add(1, 2) == 3\n",
    )
    write_file(
        repo / "test_b.py",
        "from calc import add\n\ndef test_b():\n    assert add(2, 2) == 4\n",
    )

    has_pytest_cov = (
        importlib.util.find_spec("pytest_cov") is not None
        and importlib.util.find_spec("coverage") is not None
    )

    # 1. Coverage report in pyproject addopts with parallel shards.
    if has_pytest_cov:
        write_file(
            repo / "pyproject.toml",
            """[tool.pytest.ini_options]
addopts = "--cov=calc --cov-report=xml:cov.xml"
""",
        )
        for scheduler in ("dynamic", "static"):
            res = run_cmd(
                [
                    str(binary),
                    "--no-cache",
                    "-j",
                    "2",
                    "--scheduler",
                    scheduler,
                    "--pytest",
                    pytest_override,
                ],
                repo,
            )
            assert "PASSED (2 passed)" in res.stdout, (scheduler, res.stdout, res.stderr)
            cov_xml = repo / "cov.xml"
            assert cov_xml.is_file(), (scheduler, "cov.xml missing from addopts coverage")
            cov_text = cov_xml.read_text(encoding="utf-8")
            assert "calc.py" in cov_text, (scheduler, cov_text)
            assert int(ET.parse(cov_xml).getroot().attrib["lines-valid"]) > 0

        # --cov-fail-under in addopts must be enforced once after combining.
        write_file(
            repo / "pyproject.toml",
            """[tool.pytest.ini_options]
addopts = "--cov=calc --cov-report=xml:cov-fail.xml --cov-fail-under=100"
""",
        )
        write_file(
            repo / "calc.py",
            "def add(a, b):\n    return a + b\n\ndef unused(x):\n    return x\n",
        )
        res_fail = run_cmd(
            [str(binary), "--no-cache", "-j", "2", "--pytest", pytest_override],
            repo,
            check=False,
        )
        assert res_fail.returncode == 1, (res_fail.stdout, res_fail.stderr)

        # Coverage flags embedded in --pytest command are isolated too.
        write_file(
            repo / "pyproject.toml",
            "[tool.pytest.ini_options]\n",
        )
        embedded_cov_cmd = (
            f'"{sys.executable}" -m pytest '
            "--cov=calc --cov-report=xml:embedded-cov.xml"
        )
        res_embed = run_cmd(
            [
                str(binary),
                "--no-cache",
                "-j",
                "2",
                "--pytest",
                embedded_cov_cmd,
            ],
            repo,
        )
        assert "PASSED (2 passed)" in res_embed.stdout, (res_embed.stdout, res_embed.stderr)
        assert (repo / "embedded-cov.xml").is_file()

        # Coverage flags from PYTEST_ADDOPTS are stripped for shards and finalized once.
        env_cov = os.environ.copy()
        env_cov["PYTEST_ADDOPTS"] = "--cov=calc --cov-report=xml:env-cov.xml"
        for scheduler in ("dynamic", "static"):
            res_env = run_cmd(
                [
                    str(binary),
                    "--no-cache",
                    "-j",
                    "2",
                    "--scheduler",
                    scheduler,
                    "--pytest",
                    pytest_override,
                ],
                repo,
                env=env_cov,
            )
            assert "PASSED (2 passed)" in res_env.stdout, (
                scheduler,
                res_env.stdout,
                res_env.stderr,
            )
            assert (repo / "env-cov.xml").is_file(), (scheduler, res_env.stdout)
        # Coverage in --pytest args must work after addopts were cleared.
        res_plain_cov = run_cmd(
            [
                str(binary),
                "--no-cache",
                "-j",
                "2",
                "--pytest",
                embedded_cov_cmd,
            ],
            repo,
        )
        assert "PASSED (2 passed)" in res_plain_cov.stdout, res_plain_cov.stdout
        assert (repo / "embedded-cov.xml").is_file()

    # 2. JUnit XML embedded in --pytest must be merged across all shards.
    junit_embed_cmd = f'"{sys.executable}" -m pytest --junitxml=reports/user.xml'
    res_junit = run_cmd(
        [
            str(binary),
            "--no-cache",
            "-j",
            "2",
            "--pytest",
            junit_embed_cmd,
        ],
        repo,
    )
    assert "PASSED (2 passed)" in res_junit.stdout, (res_junit.stdout, res_junit.stderr)
    user_xml = repo / "reports" / "user.xml"
    assert user_xml.is_file(), "JUnit XML from --pytest args was not written"
    xml_text = user_xml.read_text(encoding="utf-8")
    assert "test_a" in xml_text and "test_b" in xml_text, xml_text
    root = ET.parse(user_xml).getroot()
    assert root.tag == "testsuites", xml_text
    assert int(root.attrib["tests"]) == 2, root.attrib

    # 3. JUnit XML in pyproject addopts must be merged across all shards.
    write_file(
        repo / "pyproject.toml",
        """[tool.pytest.ini_options]
addopts = "--junitxml=reports/from-addopts.xml"
""",
    )
    res_addopts_junit = run_cmd(
        [str(binary), "--no-cache", "-j", "2", "--pytest", pytest_override],
        repo,
    )
    assert "PASSED (2 passed)" in res_addopts_junit.stdout, (
        res_addopts_junit.stdout,
        res_addopts_junit.stderr,
    )
    addopts_xml = repo / "reports" / "from-addopts.xml"
    assert addopts_xml.is_file(), "JUnit XML from addopts was not written"
    addopts_text = addopts_xml.read_text(encoding="utf-8")
    assert "test_a" in addopts_text and "test_b" in addopts_text, addopts_text
    root = ET.parse(addopts_xml).getroot()
    assert root.tag == "testsuites", addopts_text
    assert int(root.attrib["tests"]) == 2, root.attrib

    # 4. JUnit XML from PYTEST_ADDOPTS must also be merged, not raced.
    write_file(repo / "pyproject.toml", "[tool.pytest.ini_options]\n")
    env_junit = os.environ.copy()
    env_junit["PYTEST_ADDOPTS"] = "--junitxml=reports/from-env.xml"
    res_env_junit = run_cmd(
        [str(binary), "--no-cache", "-j", "2", "--pytest", pytest_override],
        repo,
        env=env_junit,
    )
    assert "PASSED (2 passed)" in res_env_junit.stdout, (
        res_env_junit.stdout,
        res_env_junit.stderr,
    )
    env_xml = repo / "reports" / "from-env.xml"
    assert env_xml.is_file(), "JUnit XML from PYTEST_ADDOPTS was not written"
    env_text = env_xml.read_text(encoding="utf-8")
    assert "test_a" in env_text and "test_b" in env_text, env_text
    root = ET.parse(env_xml).getroot()
    assert int(root.attrib["tests"]) == 2, root.attrib

    # 5. `-o addopts=...` overrides must also be scanned and isolated.
    write_file(
        repo / "pyproject.toml",
        """[tool.pytest.ini_options]
addopts = "-q"
""",
    )
    res_override = run_cmd(
        [
            str(binary),
            "--no-cache",
            "-j",
            "2",
            "--pytest",
            pytest_override,
            "--",
            "-o",
            "addopts=--junitxml=reports/from-override.xml",
        ],
        repo,
    )
    assert "PASSED (2 passed)" in res_override.stdout, (
        res_override.stdout,
        res_override.stderr,
    )
    override_xml = repo / "reports" / "from-override.xml"
    assert override_xml.is_file(), "JUnit XML from -o addopts override was not written"
    override_text = override_xml.read_text(encoding="utf-8")
    assert "test_a" in override_text and "test_b" in override_text, override_text
    root = ET.parse(override_xml).getroot()
    assert int(root.attrib["tests"]) == 2, root.attrib


def run_changed_graph_cache_regression(
    binary: Path, pytest_override: str, tmp_dir: Path
) -> None:
    """#140: --changed persists and reuses a reverse-import-graph sidecar cache."""
    print("--changed persistent import-graph cache regression (#140)...")
    repo = tmp_dir / "changed-graph-cache-repo"
    write_file(repo / "pkg" / "__init__.py", "")
    write_file(repo / "pkg" / "helper.py", "VALUE = 1\n")
    write_file(
        repo / "tests" / "test_helper.py",
        "import pkg.helper\n\ndef test_helper():\n    assert pkg.helper.VALUE == 1\n",
    )
    write_file(
        repo / "tests" / "test_unrelated.py",
        "def test_unrelated():\n    assert True\n",
    )
    env = isolated_git_env()
    run_cmd(["git", "init", "-q"], repo, env=env)
    run_cmd(["git", "config", "user.email", "e2e@example.com"], repo, env=env)
    run_cmd(["git", "config", "user.name", "E2E"], repo, env=env)
    run_cmd(["git", "add", "."], repo, env=env)
    run_cmd(["git", "commit", "-q", "-m", "initial"], repo, env=env)

    write_file(repo / "pkg" / "helper.py", "VALUE = 2\n")
    res = run_cmd(
        [str(binary), "--changed", "--dry-run", "-v"],
        repo,
        env=env,
    )
    assert "tests/test_helper.py" in res.stdout, res.stdout
    assert "tests/test_unrelated.py" not in res.stdout, res.stdout
    graph_cache = repo / ".fast-pytest-cache.json.changed-graph"
    assert graph_cache.is_file(), "changed-graph sidecar cache was not written"

    # Running --changed again reuses the cache without re-parsing unchanged files.
    res_hit = run_cmd(
        [str(binary), "--changed", "--dry-run", "-v"],
        repo,
        env=env,
    )
    assert "tests/test_helper.py" in res_hit.stdout, res_hit.stdout

    # Corrupt sidecar cache must fall back to a full scan and rewrite a valid cache.
    graph_cache.write_text("{corrupt", encoding="utf-8")
    res_corrupt = run_cmd(
        [str(binary), "--changed", "--dry-run", "-v"],
        repo,
        env=env,
    )
    assert "tests/test_helper.py" in res_corrupt.stdout, res_corrupt.stdout
    reparsed = json.loads(graph_cache.read_text(encoding="utf-8"))
    assert isinstance(reparsed.get("version"), int) and reparsed["version"] >= 1, reparsed
    assert "files" in reparsed, reparsed

    # Sidecar must not be reported as a changed file that triggers a full run.
    res_sidecar_only = run_cmd(
        [str(binary), "--changed", "--dry-run", "-v"],
        repo,
        env=env,
    )
    assert "tests/test_helper.py" in res_sidecar_only.stdout, res_sidecar_only.stdout
    assert "tests/test_unrelated.py" not in res_sidecar_only.stdout, res_sidecar_only.stdout


def run_coverage_semantics_regressions(
    binary: Path, pytest_override: str, tmp_dir: Path
) -> None:
    has_pytest_cov = (
        importlib.util.find_spec("pytest_cov") is not None
        and importlib.util.find_spec("coverage") is not None
    )
    if not has_pytest_cov:
        print("Skipping coverage semantics regressions (pytest-cov not installed)")
        return

    repo = tmp_dir / "coverage-semantics-repo"
    write_file(repo / "pkg" / "__init__.py", "")
    write_file(
        repo / "pkg" / "mod.py",
        "def f():\n    return 1\n\n\ndef g():\n    return 2\n",
    )
    write_file(
        repo / "tests" / "test_pass.py",
        "from pkg.mod import f\n\n\ndef test_pass():\n    assert f() == 1\n",
    )
    write_file(
        repo / "tests" / "test_fail.py",
        "from pkg.mod import f\n\n\ndef test_fail():\n    assert f() == 2\n",
    )

    # #125: no coverage data must warn and preserve exit code 5, even with fail-under.
    for extra in (
        ["--cov=math", "-k", "nonexistent_test_xyz"],
        ["--cov=math", "-k", "nonexistent_test_xyz", "--cov-fail-under=100"],
    ):
        res_no_data = run_cmd(
            [str(binary), "--no-cache", "--pytest", pytest_override, "--", *extra],
            repo,
            check=False,
        )
        assert res_no_data.returncode == 5, (extra, res_no_data.stdout, res_no_data.stderr)
        assert "No data to report" in res_no_data.stdout, (extra, res_no_data.stdout)
        assert "coverage finalization failed" not in res_no_data.stderr, res_no_data.stderr

    # #156: fail-under violation fails the run even when all tests were deselected.
    res_no_tests_fail_under = run_cmd(
        [
            str(binary),
            "--no-cache",
            "--pytest",
            pytest_override,
            "--",
            "--cov=pkg",
            "-k",
            "nonexistent_test_xyz",
            "--cov-fail-under=100",
        ],
        repo,
        check=False,
    )
    assert res_no_tests_fail_under.returncode == 1, (
        res_no_tests_fail_under.stdout,
        res_no_tests_fail_under.stderr,
    )
    assert "Coverage failure" in res_no_tests_fail_under.stdout, res_no_tests_fail_under.stdout

    # #154: --cov-precision propagates to report output and threshold messages.
    res_precision = run_cmd(
        [
            str(binary),
            "--no-cache",
            "--pytest",
            pytest_override,
            "tests/test_pass.py",
            "--",
            "--cov=pkg",
            "--cov-precision=2",
            "--cov-report=term",
            "--cov-fail-under=100",
        ],
        repo,
        check=False,
    )
    assert res_precision.returncode == 1, (res_precision.stdout, res_precision.stderr)
    assert "75.00%" in res_precision.stdout, res_precision.stdout
    assert "total of 75.00 is less than fail-under=100.00" in res_precision.stdout, (
        res_precision.stdout
    )

    # #154: markdown and markdown-append coverage report kinds are created.
    cov_md = repo / "cov.md"
    cov_md_append = repo / "cov_append.md"
    res_md = run_cmd(
        [
            str(binary),
            "--no-cache",
            "--pytest",
            pytest_override,
            "tests/test_pass.py",
            "--",
            "--cov=pkg",
            "--cov-report=markdown:cov.md",
            "--cov-report=markdown-append:cov_append.md",
        ],
        repo,
    )
    assert cov_md.is_file(), res_md.stdout
    assert cov_md_append.is_file(), res_md.stdout
    assert "Cover" in cov_md.read_text(encoding="utf-8"), cov_md.read_text(encoding="utf-8")
    res_md2 = run_cmd(
        [
            str(binary),
            "--no-cache",
            "--pytest",
            pytest_override,
            "tests/test_pass.py",
            "--",
            "--cov=pkg",
            "--cov-report=markdown-append:cov_append.md",
        ],
        repo,
    )
    assert cov_md_append.read_text(encoding="utf-8").count("| Name") == 2, res_md2.stdout

    # #154: --no-cov-on-fail skips reports on failing tests but still reports on success.
    cov_fail_xml = repo / "cov_fail.xml"
    res_cov_fail = run_cmd(
        [
            str(binary),
            "--no-cache",
            "--pytest",
            pytest_override,
            "tests/test_fail.py",
            "--",
            "--cov=pkg",
            "--cov-report=xml:cov_fail.xml",
            "--no-cov-on-fail",
        ],
        repo,
        check=False,
    )
    assert res_cov_fail.returncode == 1, (res_cov_fail.stdout, res_cov_fail.stderr)
    assert not cov_fail_xml.exists(), res_cov_fail.stdout

    cov_pass_xml = repo / "cov_pass.xml"
    res_cov_pass = run_cmd(
        [
            str(binary),
            "--no-cache",
            "--pytest",
            pytest_override,
            "tests/test_pass.py",
            "--",
            "--cov=pkg",
            "--cov-report=xml:cov_pass.xml",
            "--no-cov-on-fail",
        ],
        repo,
    )
    assert cov_pass_xml.is_file(), res_cov_pass.stdout

    # #155: configured [run] data_file in .coveragerc is honored, and COVERAGE_FILE wins.
    data_repo = tmp_dir / "coverage-data-file-repo"
    write_file(data_repo / ".coveragerc", "[run]\ndata_file = custom.cov\n")
    write_file(data_repo / "pkg" / "__init__.py", "")
    write_file(data_repo / "pkg" / "mod.py", "def f():\n    return 1\n")
    write_file(
        data_repo / "tests" / "test_a.py",
        "from pkg.mod import f\n\n\ndef test_a():\n    assert f() == 1\n",
    )
    res_data_file = run_cmd(
        [str(binary), "--no-cache", "--pytest", pytest_override, "--", "--cov=pkg"],
        data_repo,
    )
    assert (data_repo / "custom.cov").is_file(), res_data_file.stdout
    assert not (data_repo / ".coverage").exists(), res_data_file.stdout

    (data_repo / "custom.cov").unlink()
    env_cov = data_repo / "env.cov"
    env = os.environ.copy()
    env["COVERAGE_FILE"] = str(env_cov)
    res_env_file = run_cmd(
        [str(binary), "--no-cache", "--pytest", pytest_override, "--", "--cov=pkg"],
        data_repo,
        env=env,
    )
    assert env_cov.is_file(), res_env_file.stdout
    assert not (data_repo / "custom.cov").exists(), res_env_file.stdout

    # #77: dynamic scheduler with --cov across multiple batches on one worker.
    dyn_repo = tmp_dir / "coverage-dynamic-multibatch-repo"
    write_file(dyn_repo / "pkg" / "__init__.py", "")
    write_file(
        dyn_repo / "pkg" / "mod.py",
        "def f():\n    return 1\n\n\ndef g():\n    return 2\n",
    )
    write_file(
        dyn_repo / "conftest.py",
        "import os\n\n\n"
        "def pytest_collection_finish(session):\n"
        "    with open('batch-pids.log', 'a', encoding='utf-8') as fh:\n"
        "        fh.write(f'{os.getpid()} {len(session.items)}\\n')\n",
    )
    timing_cache = {}
    for idx in range(12):
        func = "f" if idx % 2 == 0 else "g"
        expected = 1 if func == "f" else 2
        write_file(
            dyn_repo / "tests" / f"test_{idx}.py",
            f"from pkg.mod import {func}\n\n\ndef test_{idx}():\n"
            f"    assert {func}() == {expected}\n",
        )
        timing_cache[f"tests/test_{idx}.py"] = 1.0
    write_file(dyn_repo / ".fast-pytest-cache.json", json.dumps(timing_cache))
    res_dyn_cov = run_cmd(
        [
            str(binary),
            "--pytest",
            pytest_override,
            "--scheduler",
            "dynamic",
            "-j",
            "2",
            "--",
            "--cov=pkg",
            "--cov-report=term",
            "--cov-report=json:cov.json",
        ],
        dyn_repo,
    )
    assert "across 2 dynamic worker(s)" in res_dyn_cov.stdout, res_dyn_cov.stdout
    assert "PASSED (12 passed)" in res_dyn_cov.stdout, res_dyn_cov.stdout
    batch_log = (dyn_repo / "batch-pids.log").read_text(encoding="utf-8").splitlines()
    pid_counts: dict[str, int] = {}
    for line in batch_log:
        pid = line.split()[0]
        pid_counts[pid] = pid_counts.get(pid, 0) + 1
    assert pid_counts and max(pid_counts.values()) >= 2, batch_log
    cov_json = json.loads((dyn_repo / "cov.json").read_text(encoding="utf-8"))
    assert cov_json["totals"]["percent_covered"] == 100.0, cov_json["totals"]


def run_subdir_rootdir_timing_cache_regression(
    binary: Path, pytest_override: str, tmp_dir: Path
) -> None:
    """An explicit --rootdir override can move pytest's rootdir to a subdirectory, so
    nodeids drop the `tests/` prefix. Timing entries must still be recorded against
    fast-pytest's invocation-root-relative file keys."""
    print("Subdirectory rootdir timing cache regression...")
    repo = tmp_dir / "subdir-rootdir-repo"
    write_file(
        repo / "tests" / "pytest.ini",
        "[pytest]\n",
    )
    write_file(
        repo / "tests" / "test_a.py",
        "def test_a():\n    assert True\n",
    )
    write_file(
        repo / "tests" / "test_b.py",
        "def test_b():\n    assert True\n",
    )
    cache_file = repo / ".timing-cache.json"

    res = run_cmd(
        [
            str(binary),
            "--cache-file",
            str(cache_file),
            "--pytest",
            pytest_override,
            "-j",
            "2",
            "--",
            "--rootdir",
            "tests",
        ],
        repo,
    )
    assert "PASSED (2 passed)" in res.stdout, (res.stdout, res.stderr)
    cache = json.loads(cache_file.read_text(encoding="utf-8"))
    file_keys = [k for k in cache if not k.startswith("__meta__")]
    assert "tests/test_a.py" in file_keys, cache
    assert "tests/test_b.py" in file_keys, cache


def run_root_config_pin_regression(
    binary: Path, pytest_override: str, tmp_dir: Path
) -> None:
    """Workers receive explicit file targets, so pytest must still use fast-pytest's
    root config instead of a nested `tests/pytest.ini` or an ancestor config."""
    print("Root pytest config pinning regression...")
    repo = tmp_dir / "root-config-pin-repo"
    write_file(
        repo / "pyproject.toml",
        '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n',
    )
    write_file(
        repo / "tests" / "pytest.ini",
        "[pytest]\naddopts = -k nonexistent\n",
    )
    write_file(
        repo / "tests" / "test_a.py",
        "def test_a():\n    assert True\n",
    )
    write_file(
        repo / "tests" / "test_b.py",
        "def test_b():\n    assert True\n",
    )
    junit_path = repo / "reports" / "root-config.xml"

    res = run_cmd(
        [
            str(binary),
            "-j",
            "2",
            "--no-cache",
            "--junitxml",
            str(junit_path),
            "--pytest",
            pytest_override,
        ],
        repo,
    )
    assert "PASSED (2 passed)" in res.stdout, (res.stdout, res.stderr)
    tree = ET.parse(junit_path)
    classnames = {
        tc.attrib.get("classname", "")
        for tc in tree.getroot().iter("testcase")
    }
    assert {"tests.test_a", "tests.test_b"} <= classnames, classnames

    # With no root config, explicit targets must not discover a nested config either.
    nested_repo = tmp_dir / "nested-config-no-root-repo"
    write_file(
        nested_repo / "tests" / "pytest.ini",
        "[pytest]\naddopts = -k nonexistent\n",
    )
    write_file(
        nested_repo / "tests" / "test_a.py",
        "def test_a():\n    assert True\n",
    )
    write_file(
        nested_repo / "tests" / "test_b.py",
        "def test_b():\n    assert True\n",
    )
    res = run_cmd(
        [
            str(binary),
            "-j",
            "2",
            "--no-cache",
            "--pytest",
            pytest_override,
        ],
        nested_repo,
    )
    assert "PASSED (2 passed)" in res.stdout, (res.stdout, res.stderr)


def run_static_shard_order_regression(
    binary: Path, pytest_override: str, tmp_dir: Path
) -> None:
    """Issue #171: finalized static shards must sort files in pytest's alphabetical
    order after LPT assignment so suites with latent alphabetical test-order
    dependencies match sequential pytest, while the dynamic work queue stays LPT."""
    print("Static shard alphabetical ordering regression (#171)...")
    repo = tmp_dir / "static-shard-order-repo"
    write_file(
        repo / "shared_box.py",
        'ASCII = {"border": "|-+--+---|"}\n',
    )
    write_file(
        repo / "tests" / "test_box.py",
        'import shared_box\n\n\ndef test_get_row():\n    assert shared_box.ASCII["border"] == "|-+--+---|"\n',
    )
    write_file(
        repo / "tests" / "test_table.py",
        'import shared_box\n\n\n'
        'def test_placement_table_box_elements():\n'
        '    shared_box.ASCII["border"] = "ijkjjkjjjl"\n'
        '    assert shared_box.ASCII["border"] == "ijkjjkjjjl"\n',
    )
    write_file(
        repo / "tests" / "test_other.py",
        "def test_other():\n    assert True\n",
    )
    write_file(
        repo / ".fast-pytest-cache.json",
        json.dumps(
            {
                "tests/test_other.py": 3.0,
                "tests/test_table.py": 2.0,
                "tests/test_box.py": 0.5,
            }
        ),
    )

    res_dry_static = run_cmd(
        [str(binary), "--static", "-j", "2", "--dry-run", "--pytest", pytest_override],
        repo,
    )
    box_idx = res_dry_static.stdout.index("tests/test_box.py")
    table_idx = res_dry_static.stdout.index("tests/test_table.py")
    assert box_idx < table_idx, res_dry_static.stdout

    res_dry_dyn = run_cmd(
        [str(binary), "--dynamic", "-j", "2", "--dry-run", "--pytest", pytest_override],
        repo,
    )
    dyn_table_idx = res_dry_dyn.stdout.index("tests/test_table.py")
    dyn_box_idx = res_dry_dyn.stdout.index("tests/test_box.py")
    assert dyn_table_idx < dyn_box_idx, res_dry_dyn.stdout

    res_run = run_cmd(
        [str(binary), "--static", "-j", "2", "--pytest", pytest_override],
        repo,
    )
    assert "PASSED (3 passed)" in res_run.stdout, (res_run.stdout, res_run.stderr)


def run_collinear_import_cost_regression(
    binary: Path, pytest_override: str, tmp_dir: Path
) -> None:
    """Issue #170: collinear non-ubiquitous imports must share attributed collection
    cost symmetrically instead of piling onto the first library alphabetically, and
    single-run warm collection spikes must be damped."""
    print("Collinear import-cost symmetry and spike dampening regression (#170)...")
    repo = tmp_dir / "collinear-import-cost-repo"
    fake_pkgs = tmp_dir / "collinear-fake-site-packages"
    collinear_pkgs = [
        ("dotenv", 0.01),
        ("lightgbm", 0.12),
        ("openai", 0.30),
        ("pandas", 0.12),
        ("sklearn", 0.15),
        ("xgboost", 0.12),
        ("yfinance", 0.12),
    ]
    for pkg, sleep_s in [*collinear_pkgs, ("plotly", 0.25)]:
        spike_hook = (
            "spike = float(os.environ.get('FAST_PYTEST_E2E_DOTENV_SPIKE', '0'))\n"
            "if spike > 0:\n"
            "    time.sleep(spike)\n"
            if pkg == "dotenv"
            else ""
        )
        write_file(
            fake_pkgs / f"{pkg}.py",
            f"import os, time\ntime.sleep({sleep_s})\n{spike_hook}VALUE = '{pkg}'\n",
        )

    write_file(
        repo / "tests" / "test_ml_a.py",
        "import dotenv, lightgbm, openai, pandas, sklearn, xgboost, yfinance\n\n\n"
        "def test_ml_a():\n"
        "    assert openai.VALUE == 'openai'\n",
    )
    write_file(
        repo / "tests" / "test_ml_b.py",
        "import dotenv, lightgbm, openai, pandas, plotly, sklearn, xgboost, yfinance\n\n\n"
        "def test_ml_b():\n"
        "    assert plotly.VALUE == 'plotly'\n",
    )
    write_file(
        repo / "tests" / "test_pure.py",
        "def test_pure():\n    assert True\n",
    )

    env = os.environ.copy()
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(fake_pkgs) + (os.pathsep + prev_pp if prev_pp else "")

    res = run_cmd(
        [str(binary), "--static", "-j", "3", "--pytest", pytest_override],
        repo,
        env=env,
    )
    assert "PASSED (3 passed)" in res.stdout, (res.stdout, res.stderr)

    cache = json.loads((repo / ".fast-pytest-cache.json").read_text(encoding="utf-8"))
    costs = {
        k.removeprefix("__meta__/import_cost/"): v
        for k, v in cache.items()
        if k.startswith("__meta__/import_cost/")
    }
    collinear_names = [name for name, _ in collinear_pkgs]
    for name in collinear_names:
        assert name in costs, costs
        assert costs[name] > 0.05, f"collinear library {name} collapsed near zero: {costs}"
        assert abs(costs[name] - costs["dotenv"]) < 0.01, (
            f"collinear libraries diverged ({name}={costs[name]} vs dotenv={costs['dotenv']}): {costs}"
        )
    assert costs["plotly"] > 0.15, costs

    # Single-run warm spike on an isolated library must stay strongly damped.
    spike_repo = tmp_dir / "warm-spike-import-cost-repo"
    write_file(
        spike_repo / "tests" / "test_env.py",
        "import dotenv\n\n\ndef test_env():\n    assert dotenv.VALUE == 'dotenv'\n",
    )
    write_file(
        spike_repo / "tests" / "test_pure.py",
        "def test_pure():\n    assert True\n",
    )
    write_file(
        spike_repo / ".fast-pytest-cache.json",
        json.dumps(
            {
                "tests/test_env.py": 0.05,
                "tests/test_pure.py": 0.05,
                "__meta__/base_collection_secs": 0.05,
                "__meta__/import_cost/dotenv": 0.05,
            }
        ),
    )
    spike_env = env.copy()
    spike_env["FAST_PYTEST_E2E_DOTENV_SPIKE"] = "2.5"
    res_spike = run_cmd(
        [str(binary), "--static", "-j", "2", "--pytest", pytest_override],
        spike_repo,
        env=spike_env,
    )
    assert "PASSED (2 passed)" in res_spike.stdout, (res_spike.stdout, res_spike.stderr)
    spike_cache = json.loads(
        (spike_repo / ".fast-pytest-cache.json").read_text(encoding="utf-8")
    )
    assert spike_cache["__meta__/import_cost/dotenv"] < 0.50, spike_cache


def run_fixture_aware_splitting_regression(
    binary: Path, pytest_override: str, tmp_dir: Path
) -> None:
    """Issue #169: split independent tests out of a file with a scope="module" fixture
    while keeping all fixture consumers grouped in a single invocation so setup runs once.
    """
    repo = tmp_dir / "fixture-aware-split-repo"
    counter_path = repo / "fixture_runs.txt"
    write_file(
        repo / "tests" / "test_mixed.py",
        "from pathlib import Path\n"
        "import time\n"
        "import pytest\n\n"
        "@pytest.fixture(scope='module')\n"
        "def shared_state():\n"
        "    p = Path(__file__).resolve().parent.parent / 'fixture_runs.txt'\n"
        "    with p.open('a', encoding='utf-8') as fh:\n"
        "        fh.write('run\\n')\n"
        "    return {'ok': True}\n\n"
        "def test_fix_1(shared_state):\n"
        "    assert shared_state['ok']\n"
        "    time.sleep(0.15)\n\n"
        "def test_fix_2(shared_state):\n"
        "    assert shared_state['ok']\n"
        "    time.sleep(0.15)\n\n"
        "def test_solo():\n"
        "    time.sleep(0.20)\n"
        "    assert True\n\n"
        "def test_solo_2():\n"
        "    time.sleep(0.20)\n"
        "    assert True\n",
    )
    write_file(
        repo / "tests" / "test_autouse_transitive.py",
        "import pytest\n\n"
        "@pytest.fixture(scope='module')\n"
        "def db():\n"
        "    return 1\n\n"
        "@pytest.fixture(autouse=True)\n"
        "def reset(db):\n"
        "    assert db == 1\n\n"
        "def test_a():\n"
        "    assert True\n\n"
        "def test_b():\n"
        "    assert True\n",
    )
    cache_path = repo / ".fast-pytest-cache.json"
    seeded_cache = json.dumps(
        {
            "tests/test_mixed.py": 1.20,
            "tests/test_mixed.py::test_fix_1": 0.25,
            "tests/test_mixed.py::test_fix_2": 0.25,
            "tests/test_mixed.py::test_solo": 0.35,
            "tests/test_mixed.py::test_solo_2": 0.35,
            "tests/test_autouse_transitive.py": 1.20,
            "tests/test_autouse_transitive.py::test_a": 0.60,
            "tests/test_autouse_transitive.py::test_b": 0.60,
        }
    )
    write_file(cache_path, seeded_cache)

    dry_dyn = run_cmd(
        [
            str(binary),
            "--dynamic",
            "-j",
            "3",
            "--dry-run",
            "--pytest",
            pytest_override,
        ],
        repo,
    )
    assert "1 split into 4 tests" in dry_dyn.stdout, dry_dyn.stdout
    assert "(+1 grouped)" in dry_dyn.stdout, dry_dyn.stdout
    assert "tests/test_autouse_transitive.py::" not in dry_dyn.stdout, dry_dyn.stdout

    dry_static = run_cmd(
        [
            str(binary),
            "--static",
            "-j",
            "3",
            "--dry-run",
            "--pytest",
            pytest_override,
        ],
        repo,
    )
    assert "1 split into 4 tests" in dry_static.stdout, dry_static.stdout
    assert "tests/test_autouse_transitive.py::" not in dry_static.stdout, dry_static.stdout

    for mode in ("--static", "--dynamic"):
        write_file(cache_path, seeded_cache)
        if counter_path.exists():
            counter_path.unlink()
        res = run_cmd(
            [
                str(binary),
                mode,
                "-j",
                "3",
                "--cache-file",
                str(cache_path),
                "--pytest",
                pytest_override,
            ],
            repo,
        )
        assert "PASSED (6 passed)" in res.stdout, (mode, res.stdout, res.stderr)
        runs = counter_path.read_text(encoding="utf-8").splitlines()
        assert len(runs) == 1, (mode, f"expected module fixture setup once, got {runs}")


def run_thread_pool_caps_regression(
    binary: Path, pytest_override: str, tmp_dir: Path
) -> None:
    """Issue #76: cap unset native thread-pool env vars to max(1, cores / workers) when
    spawning multiple concurrent workers, preserve user-set vars, and honor
    --threads-per-worker overrides.
    """
    vars_list = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "POLARS_MAX_THREADS",
        "LOKY_MAX_CPU_COUNT",
    )
    repo = tmp_dir / "thread-pool-caps-repo"
    for name in ("test_one.py", "test_two.py"):
        write_file(
            repo / "tests" / name,
            "import json, os\n"
            "from pathlib import Path\n\n"
            "def test_env():\n"
            f"    keys = {list(vars_list)!r}\n"
            "    data = {k: os.environ.get(k) for k in keys}\n"
            "    shard = os.environ.get('PYTEST_SHARD_ID', 'x')\n"
            "    out = Path(__file__).resolve().parent.parent / f'env-{Path(__file__).stem}.json'\n"
            "    out.write_text(json.dumps(data), encoding='utf-8')\n"
            "    assert shard != ''\n",
        )

    base_env = os.environ.copy()
    for k in vars_list:
        base_env.pop(k, None)
    expected_auto = str(max(1, (os.cpu_count() or 1) // 2))

    def read_dumps() -> list[dict]:
        return [
            json.loads((repo / f"env-{stem}.json").read_text(encoding="utf-8"))
            for stem in ("test_one", "test_two")
        ]

    # Auto mode caps all 6 vars when workers > 1 and preserves user-set vars.
    for mode in ("--static", "--dynamic"):
        res = run_cmd(
            [str(binary), mode, "-j", "2", "--no-cache", "--pytest", pytest_override],
            repo,
            env=base_env,
        )
        assert "PASSED (2 passed)" in res.stdout, (mode, res.stdout, res.stderr)
        for snap in read_dumps():
            assert all(snap[k] == expected_auto for k in vars_list), (mode, snap)

    user_env = base_env.copy()
    user_env["OMP_NUM_THREADS"] = "5"
    res_user = run_cmd(
        [str(binary), "--static", "-j", "2", "--no-cache", "--pytest", pytest_override],
        repo,
        env=user_env,
    )
    assert "PASSED (2 passed)" in res_user.stdout, (res_user.stdout, res_user.stderr)
    for snap in read_dumps():
        assert snap["OMP_NUM_THREADS"] == "5", snap
        for k in vars_list[1:]:
            assert snap[k] == expected_auto, (k, snap)

    # Explicit fixed override applies even to single-worker runs.
    res_fixed = run_cmd(
        [
            str(binary),
            "-j",
            "1",
            "--no-cache",
            "--threads-per-worker",
            "2",
            "--pytest",
            pytest_override,
        ],
        repo,
        env=base_env,
    )
    assert "PASSED (2 passed)" in res_fixed.stdout, (res_fixed.stdout, res_fixed.stderr)
    for snap in read_dumps():
        assert all(snap[k] == "2" for k in vars_list), snap

    # Opt-out leaves all 6 vars unset.
    res_off = run_cmd(
        [
            str(binary),
            "--static",
            "-j",
            "2",
            "--no-cache",
            "--threads-per-worker",
            "off",
            "--pytest",
            pytest_override,
        ],
        repo,
        env=base_env,
    )
    assert "PASSED (2 passed)" in res_off.stdout, (res_off.stdout, res_off.stderr)
    for snap in read_dumps():
        assert all(snap[k] is None for k in vars_list), snap

    # Default auto leaves single-worker runs uncapped.
    res_single = run_cmd(
        [str(binary), "-j", "1", "--no-cache", "--pytest", pytest_override],
        repo,
        env=base_env,
    )
    assert "PASSED (2 passed)" in res_single.stdout, (res_single.stdout, res_single.stderr)
    for snap in read_dumps():
        assert all(snap[k] is None for k in vars_list), snap


def run_param_split_completeness_regression(
    binary: Path, pytest_override: str, tmp_dir: Path
) -> None:
    """Issue #193: param-level splitting must never drop parametrized test instances
    across repeated warm runs, when cache is missing a sibling entry, or when an
    external source changes the collected parameter set without editing the file.
    """
    repo = tmp_dir / "param-split-completeness-repo"
    write_file(
        repo / "tests" / "test_serving.py",
        "import os, time\n"
        "import pytest\n\n"
        "ALL_PARAMS = ['http', 'https', 'unix socket', 'reloader', 'extra']\n"
        "COUNT = int(os.environ.get('FAST_PYTEST_TEST_PARAM_COUNT', '4'))\n\n"
        "@pytest.mark.parametrize('mode', ALL_PARAMS[:COUNT])\n"
        "def test_server(mode):\n"
        "    time.sleep(0.18)\n"
        "    assert mode in ALL_PARAMS\n\n"
        "def test_small():\n"
        "    assert True\n",
    )

    base_env = os.environ.copy()
    base_env["FAST_PYTEST_TEST_PARAM_COUNT"] = "4"

    for scheduler in ("--static", "--dynamic"):
        cache_path = repo / f"cache-{scheduler.lstrip('-')}.json"
        if cache_path.exists():
            cache_path.unlink()

        # (a) Cold + 3 warm runs with 4 workers splitting single params into individual shards.
        for run_idx in range(4):
            res = run_cmd(
                [
                    str(binary),
                    scheduler,
                    "-j",
                    "4",
                    "--cache-file",
                    str(cache_path),
                    "--pytest",
                    pytest_override,
                ],
                repo,
                env=base_env,
            )
            assert "PASSED (5 passed)" in res.stdout, (
                scheduler,
                run_idx,
                res.stdout,
                res.stderr,
            )
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            param_keys = sorted(
                k for k in cache if k.startswith("__param__/tests/test_serving.py::test_server[")
            )
            assert len(param_keys) == 4, (scheduler, run_idx, param_keys)
            assert cache.get("__param_cnt__/tests/test_serving.py::test_server") == 4.0, (
                scheduler,
                run_idx,
                cache,
            )

        # (b) Removing 1 sibling __param__/ entry must fall back safely without dropping it.
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        cache.pop("__param__/tests/test_serving.py::test_server[unix socket]", None)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
        res_missing = run_cmd(
            [
                str(binary),
                scheduler,
                "-j",
                "4",
                "--cache-file",
                str(cache_path),
                "--pytest",
                pytest_override,
            ],
            repo,
            env=base_env,
        )
        assert "PASSED (5 passed)" in res_missing.stdout, (
            scheduler,
            res_missing.stdout,
            res_missing.stderr,
        )
        cache_after = json.loads(cache_path.read_text(encoding="utf-8"))
        assert (
            len(
                [
                    k
                    for k in cache_after
                    if k.startswith("__param__/tests/test_serving.py::test_server[")
                ]
            )
            == 4
        ), (scheduler, cache_after)

        # (c) External param-count drift (4 -> 5) without touching test file bytes must run
        # all 5 instances without dropping 'extra' and invalidate the stale param cache.
        env_five = base_env.copy()
        env_five["FAST_PYTEST_TEST_PARAM_COUNT"] = "5"
        res_drift = run_cmd(
            [
                str(binary),
                scheduler,
                "-j",
                "4",
                "--cache-file",
                str(cache_path),
                "--pytest",
                pytest_override,
            ],
            repo,
            env=env_five,
        )
        assert "PASSED (6 passed)" in res_drift.stdout, (
            scheduler,
            res_drift.stdout,
            res_drift.stderr,
        )
        res_after_drift = run_cmd(
            [
                str(binary),
                scheduler,
                "-j",
                "4",
                "--cache-file",
                str(cache_path),
                "--pytest",
                pytest_override,
            ],
            repo,
            env=env_five,
        )
        assert "PASSED (6 passed)" in res_after_drift.stdout, (
            scheduler,
            res_after_drift.stdout,
            res_after_drift.stderr,
        )
        cache_five = json.loads(cache_path.read_text(encoding="utf-8"))
        assert cache_five.get("__param_cnt__/tests/test_serving.py::test_server") == 5.0, (
            scheduler,
            cache_five,
        )


def run_param_cache_bloat_regression() -> None:
    """Issue #195: fast high-cardinality parametrized tests (e.g. click's 384x ~1ms
    test_styling with one spike, or attrs's 256x 3-7ms combo test) must not emit
    hundreds of __param__/ entries, while genuinely slow parametrized tests still do.
    """
    import importlib.util

    worker_path = Path(__file__).resolve().parent.parent / "src" / "worker_script.py"
    spec = importlib.util.spec_from_file_location("fp_worker_script", worker_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # click-like: 384 fast ~1ms instances with one 0.06s spike.
    click_style = {f"tests/test_style.py::test_styling[{i}]": 0.001 for i in range(384)}
    click_style["tests/test_style.py::test_styling[0]"] = 0.06
    assert not mod._is_worth_caching_params(sum(click_style.values()), click_style)

    # attrs-like: 256 instances at 0.0045s (total 1.152s, max < 0.05s).
    attrs_combo = {f"tests/test_func.py::test_combo[{i}]": 0.0045 for i in range(256)}
    assert not mod._is_worth_caching_params(sum(attrs_combo.values()), attrs_combo)

    # Skewed 2-param test: splitting saves only 0.01s.
    skewed = {
        "tests/test_s.py::test_skew[0]": 1.0,
        "tests/test_s.py::test_skew[1]": 0.01,
    }
    assert not mod._is_worth_caching_params(sum(skewed.values()), skewed)

    # Genuine slow parametrized test (werkzeug-like): 4 params ~0.2s-0.7s.
    werkzeug_srv = {
        "tests/test_serving.py::test_server[http]": 0.5,
        "tests/test_serving.py::test_server[https]": 0.6,
        "tests/test_serving.py::test_server[unix socket]": 0.2,
        "tests/test_serving.py::test_server[reloader]": 0.7,
    }
    assert mod._is_worth_caching_params(sum(werkzeug_srv.values()), werkzeug_srv)

    # High-cardinality test with >= 2 genuinely slow instances is still eligible.
    mixed_big = {f"tests/test_m.py::test_mix[{i}]": 0.001 for i in range(100)}
    mixed_big["tests/test_m.py::test_mix[10]"] = 0.4
    mixed_big["tests/test_m.py::test_mix[20]"] = 0.3
    assert mod._is_worth_caching_params(sum(mixed_big.values()), mixed_big)

    # End-to-end check on _TimingPlugin.to_payload() for unsplit vs explicit split.
    plugin = mod._TimingPlugin(record_timings=True)
    plugin._param_by_base["tests/test_func.py::test_combo"] = attrs_combo
    plugin.test_durations["tests/test_func.py::test_combo"] = sum(attrs_combo.values())
    plugin._param_by_base["tests/test_serving.py::test_server"] = werkzeug_srv
    plugin.test_durations["tests/test_serving.py::test_server"] = sum(werkzeug_srv.values())
    payload = plugin.to_payload()
    assert "p" in payload
    assert all(k.startswith("tests/test_serving.py::") for k in payload["p"])
    assert len(payload["p"]) == 4


def run_pool_env_parity_regression(
    binary: Path, pytest_override: str, tmp_dir: Path
) -> None:
    """Issues #184 & #214: --pool standby workers must reflect arbitrary per-run
    caller environment variables (set, overridden, and unset) instead of keeping
    stale daemon-startup values, in both static-fallback (-j 1) and streaming
    dynamic (-j 2, sync_env_once) modes, with verified standby pool acquisition.
    """
    print("Pool standby worker env parity regression (#184, #214)...")
    repo = tmp_dir / "pool-env-repo"
    for suffix in ("a", "b", "c"):
        write_file(
            repo / "tests" / f"test_pool_env_{suffix}.py",
            "import json, os\n"
            "from pathlib import Path\n\n"
            f"def test_env_snapshot_{suffix}():\n"
            "    data = {\n"
            "        'ppid': os.getppid(),\n"
            "        'changed': os.environ.get('FP_POOL_CHANGED'),\n"
            "        'added': os.environ.get('FP_POOL_ADDED'),\n"
            "        'unset_me': os.environ.get('FP_POOL_UNSET_ME'),\n"
            "    }\n"
            f"    out = Path(__file__).resolve().parent.parent / 'pool_env_{suffix}.json'\n"
            "    out.write_text(json.dumps(data), encoding='utf-8')\n"
            "    assert True\n",
        )
    snap_a = repo / "pool_env_a.json"
    snap_b = repo / "pool_env_b.json"
    snap_c = repo / "pool_env_c.json"

    def run_with_pid(cmd: list[str], env: dict[str, str]) -> tuple[int, str, str, int]:
        proc = subprocess.Popen(
            cmd,
            cwd=repo,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        stdout, stderr = proc.communicate(timeout=60)
        return proc.returncode, stdout, stderr, proc.pid

    try:
        # Run 1 starts the background pool daemon (target_workers=2) with initial env values.
        env1 = os.environ.copy()
        env1["FP_POOL_CHANGED"] = "first"
        env1["FP_POOL_UNSET_ME"] = "daemon_only"
        env1.pop("FP_POOL_ADDED", None)
        rc1, out1, err1, _ = run_with_pid(
            [str(binary), "--pool", "--dynamic", "-j", "2", "--no-cache", "--pytest", pytest_override],
            env1,
        )
        assert rc1 == 0 and "PASSED (3 passed)" in out1, (rc1, out1, err1)

        # Run 2 (-j 1, static warm fallback): retry until we actually acquire a standby
        # worker from the daemon (ppid != fast-pytest CLI pid) so the check cannot pass
        # vacuously via direct-spawn fallback.
        env2 = os.environ.copy()
        env2["FP_POOL_CHANGED"] = "second"
        env2["FP_POOL_ADDED"] = "present"
        env2.pop("FP_POOL_UNSET_ME", None)
        deadline = time.monotonic() + 15.0
        hit_static_pool = False
        daemon_pid = None
        while time.monotonic() < deadline:
            time.sleep(0.4)
            rc2, out2, err2, cli_pid2 = run_with_pid(
                [
                    str(binary),
                    "--pool",
                    "--static",
                    "-j",
                    "1",
                    "--no-cache",
                    "--pytest",
                    pytest_override,
                ],
                env2,
            )
            assert rc2 == 0 and "PASSED (3 passed)" in out2, (rc2, out2, err2)
            sa = json.loads(snap_a.read_text(encoding="utf-8"))
            if sa["ppid"] != cli_pid2:
                hit_static_pool = True
                daemon_pid = sa["ppid"]
                assert {k: sa[k] for k in ("changed", "added", "unset_me")} == {
                    "changed": "second",
                    "added": "present",
                    "unset_me": None,
                }, sa
                break
        assert hit_static_pool, "Run 2 never acquired a standby worker from the pool daemon"

        # Run 3 (-j 2 --pool --dynamic with 3 files > 2 workers): exercise streaming
        # `stream_start` `sync_env_once` and verify standby pool hit + exact env parity.
        env3 = os.environ.copy()
        env3["FP_POOL_CHANGED"] = "third-stream"
        env3["FP_POOL_ADDED"] = "stream-present"
        env3.pop("FP_POOL_UNSET_ME", None)
        deadline = time.monotonic() + 15.0
        hit_dynamic_pool = False
        while time.monotonic() < deadline:
            time.sleep(0.4)
            rc3, out3, err3, cli_pid3 = run_with_pid(
                [
                    str(binary),
                    "--pool",
                    "--dynamic",
                    "-j",
                    "2",
                    "--no-cache",
                    "--pytest",
                    pytest_override,
                ],
                env3,
            )
            assert rc3 == 0 and "PASSED (3 passed)" in out3, (rc3, out3, err3)
            assert "across 2 dynamic worker(s)" in out3, (out3, err3)
            snaps = [
                json.loads(p.read_text(encoding="utf-8"))
                for p in (snap_a, snap_b, snap_c)
            ]
            if all(s["ppid"] != cli_pid3 for s in snaps):
                hit_dynamic_pool = True
                assert all(s["ppid"] == daemon_pid for s in snaps), (daemon_pid, snaps)
                for snap in snaps:
                    assert {k: snap[k] for k in ("changed", "added", "unset_me")} == {
                        "changed": "third-stream",
                        "added": "stream-present",
                        "unset_me": None,
                    }, snap
                break
        assert hit_dynamic_pool, (
            "Run 3 (--pool --dynamic -j 2) never acquired standby workers from the pool daemon"
        )
    finally:
        run_cmd(
            [str(binary), "--pool-stop", "--pytest", pytest_override],
            repo,
            check=False,
        )


def run_collection_error_abort_regression(
    binary: Path,
    pytest_override: str,
    tmp_dir: Path,
) -> None:
    """Issue #189: fatal collection error (exit 2) aborts sibling shards early
    unless --continue-on-collection-errors is active."""
    for scheduler in ("--static", "--dynamic"):
        repo = tmp_dir / f"collect-err-{scheduler.lstrip('-')}"
        marker = repo / "slow_ran.txt"
        write_file(
            repo / "tests" / "test_aaa_broken.py",
            "import nonexistent_pkg_for_fp_189\n\ndef test_never():\n    assert True\n",
        )
        write_file(
            repo / "tests" / "test_zzz_slow.py",
            "import time\n"
            "from pathlib import Path\n\n"
            "def test_slow():\n"
            "    time.sleep(2.5)\n"
            f"    Path({str(marker)!r}).write_text('done', encoding='utf-8')\n"
            "    assert True\n",
        )
        t0 = time.monotonic()
        res = run_cmd(
            [
                str(binary),
                scheduler,
                "-j",
                "2",
                "--no-cache",
                "--pytest",
                pytest_override,
            ],
            repo,
            check=False,
        )
        elapsed = time.monotonic() - t0
        assert res.returncode != 0, (scheduler, res.stdout, res.stderr)
        assert "nonexistent_pkg_for_fp_189" in (res.stdout + res.stderr), (
            scheduler,
            res.stdout,
            res.stderr,
        )
        assert not marker.exists(), (
            f"expected sibling slow test to be aborted on exit 2 ({scheduler}), "
            f"elapsed={elapsed:.2f}s"
        )

        # With --continue-on-collection-errors, sibling shard runs to completion.
        res_cont = run_cmd(
            [
                str(binary),
                scheduler,
                "-j",
                "2",
                "--no-cache",
                "--pytest",
                pytest_override,
                "--",
                "--continue-on-collection-errors",
            ],
            repo,
            check=False,
        )
        assert res_cont.returncode != 0, (scheduler, res_cont.stdout, res_cont.stderr)
        assert marker.exists(), (
            f"expected sibling slow test to finish with --continue-on-collection-errors "
            f"({scheduler}):\n{res_cont.stdout}\n{res_cont.stderr}"
        )


def run_subdir_rootdir_collapse_regression(
    binary: Path,
    pytest_override: str,
    tmp_dir: Path,
) -> None:
    """Issue #198: collapsed nodeid filtering must normalize file keys when
    pytest's --rootdir is a subdirectory (e.g. `tests/`)."""
    print("Subdirectory rootdir nodeid collapse regression (#198)...")
    repo = tmp_dir / "subdir-rootdir-collapse-repo"
    write_file(repo / "tests" / "pytest.ini", "[pytest]\n")
    write_file(
        repo / "tests" / "test_a.py",
        "import pytest\n\n"
        "def test_x():\n"
        "    assert True\n\n"
        "def test_y():\n"
        "    assert True\n\n"
        "def test_z():\n"
        "    assert True\n\n"
        "@pytest.mark.parametrize('n', ['p0', 'p1', 'p2'])\n"
        "def test_p(n):\n"
        "    assert n.startswith('p')\n",
    )
    write_file(
        repo / "tests" / "test_b.py",
        "def test_b():\n    assert True\n",
    )
    cache_file = repo / ".timing-cache.json"
    # Seed timings so test_a.py splits across 2 shards (collapsing 2+ nodeids
    # on at least one shard alongside sibling whole-file test_b.py) and param
    # guards are active for test_p (with p2 omitted to also exercise drift).
    cache_file.write_text(
        json.dumps(
            {
                "tests/test_a.py": 4.0,
                "tests/test_a.py::test_x": 0.6,
                "tests/test_a.py::test_y": 0.6,
                "tests/test_a.py::test_z": 0.6,
                "tests/test_a.py::test_p": 2.2,
                "__param__/tests/test_a.py::test_p[p0]": 1.1,
                "__param__/tests/test_a.py::test_p[p1]": 1.1,
                "tests/test_b.py": 0.1,
            }
        ),
        encoding="utf-8",
    )

    res = run_cmd(
        [
            str(binary),
            "--static",
            "-j",
            "2",
            "--cache-file",
            str(cache_file),
            "--pytest",
            pytest_override,
            "--",
            "--rootdir",
            "tests",
        ],
        repo,
    )
    assert "PASSED (7 passed)" in res.stdout, (res.stdout, res.stderr)


def run_negated_mark_fast_skip_regression(
    binary: Path,
    pytest_override: str,
    tmp_dir: Path,
) -> None:
    """Issue #203: -m 'not <marker>' static fast-skip must not inflate deselected
    counts on split/nodeid shards or bypass conftest hooks."""
    print("Negated mark fast-skip regression (#203)...")

    # 1. Split file across 2 shards: deselected count must not be inflated per shard.
    split_repo = tmp_dir / "negmark-split-repo"
    write_file(
        split_repo / "pytest.ini",
        "[pytest]\nmarkers =\n    slow: slow tests\n",
    )
    write_file(
        split_repo / "tests" / "test_mix.py",
        "import pytest\n\n"
        "def test_fast_1():\n    assert True\n\n"
        "def test_fast_2():\n    assert True\n\n"
        "def test_fast_3():\n    assert True\n\n"
        "@pytest.mark.slow\n"
        "@pytest.mark.parametrize('x', range(20))\n"
        "def test_slow_many(x):\n    assert x >= 0\n",
    )
    split_cache = split_repo / ".timing-cache.json"
    split_cache.write_text(
        json.dumps(
            {
                "tests/test_mix.py": 4.0,
                "tests/test_mix.py::test_fast_1": 1.0,
                "tests/test_mix.py::test_fast_2": 1.0,
                "tests/test_mix.py::test_fast_3": 1.0,
                "tests/test_mix.py::test_slow_many": 1.0,
            }
        ),
        encoding="utf-8",
    )
    res_split = run_cmd(
        [
            str(binary),
            "--static",
            "-j",
            "2",
            "--cache-file",
            str(split_cache),
            "--pytest",
            pytest_override,
            "--",
            "-m",
            "not slow",
        ],
        split_repo,
    )
    assert "into 2 parallel shard(s)" in res_split.stdout, (res_split.stdout, res_split.stderr)
    assert "PASSED (3 passed, 20 deselected)" in res_split.stdout, (
        "split shards must report exact deselected count (20), not per-shard inflated count\n"
        + res_split.stdout
    )

    # 2. conftest.py pytest_collection_modifyitems removing the marker must run all 20 tests.
    mod_repo = tmp_dir / "negmark-modifyitems-repo"
    write_file(
        mod_repo / "pytest.ini",
        "[pytest]\nmarkers =\n    slow: slow tests\n",
    )
    write_file(
        mod_repo / "conftest.py",
        "def pytest_collection_modifyitems(items):\n"
        "    for item in items:\n"
        "        item.own_markers[:] = [m for m in item.own_markers if m.name != 'slow']\n",
    )
    write_file(
        mod_repo / "tests" / "test_unmarked.py",
        "import pytest\n\n"
        "@pytest.mark.slow\n"
        "@pytest.mark.parametrize('x', range(20))\n"
        "def test_many(x):\n    assert x >= 0\n",
    )
    res_mod = run_cmd(
        [
            str(binary),
            "--no-cache",
            "-j",
            "1",
            "--pytest",
            pytest_override,
            "--",
            "-m",
            "not slow",
        ],
        mod_repo,
    )
    assert "PASSED (20 passed)" in res_mod.stdout, (res_mod.stdout, res_mod.stderr)

    # 3. conftest.py pytest_generate_tests multiplying params must report exact deselected count.
    gen_repo = tmp_dir / "negmark-gentests-repo"
    write_file(
        gen_repo / "pytest.ini",
        "[pytest]\nmarkers =\n    slow: slow tests\n",
    )
    write_file(
        gen_repo / "conftest.py",
        "def pytest_generate_tests(metafunc):\n"
        "    if 'extra' in metafunc.fixturenames:\n"
        "        metafunc.parametrize('extra', [1, 2])\n",
    )
    write_file(
        gen_repo / "tests" / "test_gen.py",
        "import pytest\n\n"
        "def test_ok():\n    assert True\n\n"
        "@pytest.mark.slow\n"
        "@pytest.mark.parametrize('x', range(16))\n"
        "def test_generated(x, extra):\n    assert x + extra >= 0\n",
    )
    res_gen = run_cmd(
        [
            str(binary),
            "--no-cache",
            "-j",
            "1",
            "--pytest",
            pytest_override,
            "--",
            "-m",
            "not slow",
        ],
        gen_repo,
    )
    assert "PASSED (1 passed, 32 deselected)" in res_gen.stdout, (
        res_gen.stdout,
        res_gen.stderr,
    )


def run_windows_std_handle_and_worker_error_regression(
    binary: Path,
    pytest_override: str,
    tmp_dir: Path,
) -> None:
    """Issue #238: dynamic streaming workers must keep Win32 standard handles in sync
    across multi-batch os.dup2 redirects (preventing STATUS_INVALID_HANDLE / 0xc0000008
    in colorama on Windows Python 3.15 pymanager launchers), and a worker that hits an
    unhandled worker exception must retire instead of claiming and failing further batches.
    """
    print("Windows std-handle sync & worker-error retirement regression (#238)...")

    # 1. Multi-batch dynamic streaming execution with Win32 std handle / colorama checks.
    repo = tmp_dir / "win-std-handle-repo"
    for idx in range(12):
        write_file(
            repo / "tests" / f"test_batch_{idx:02d}.py",
            "import os\n\n"
            f"def test_ok_{idx}():\n"
            "    if os.name == 'nt':\n"
            "        import ctypes\n"
            "        k32 = ctypes.WinDLL('kernel32')\n"
            "        k32.GetStdHandle.argtypes = [ctypes.c_uint32]\n"
            "        k32.GetStdHandle.restype = ctypes.c_void_p\n"
            "        k32.GetHandleInformation.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]\n"
            "        k32.GetHandleInformation.restype = ctypes.c_int\n"
            "        flags = ctypes.c_uint32()\n"
            "        for std_id in (0xFFFFFFF5, 0xFFFFFFF4):\n"
            "            h = k32.GetStdHandle(std_id)\n"
            "            assert h and k32.GetHandleInformation(h, ctypes.byref(flags))\n"
            "        try:\n"
            "            import colorama.win32 as cwin32\n"
            "            cwin32.GetConsoleScreenBufferInfo()\n"
            "        except ImportError:\n"
            "            pass\n"
            "    assert True\n\n"
            f"def test_second_{idx}():\n"
            "    print('batch output', " + str(idx) + ")\n"
            "    assert 1 + 1 == 2\n",
        )
    res_dyn = run_cmd(
        [
            str(binary),
            "--dynamic",
            "-j",
            "2",
            "--no-cache",
            "--pytest",
            pytest_override,
            "--",
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        repo,
    )
    assert "PASSED (24 passed)" in res_dyn.stdout, (res_dyn.stdout, res_dyn.stderr)
    assert "fast-pytest worker exception" not in (res_dyn.stdout + res_dyn.stderr)

    # On Windows, also verify auto-detected `pytest` (which may use PEP 773 pymanager's
    # bin/python.exe launcher where UCRT _dup2 does not call SetStdHandle).
    if os.name == "nt" and shutil.which("pytest"):
        res_auto = run_cmd(
            [
                str(binary),
                "--dynamic",
                "-j",
                "2",
                "--no-cache",
                "--",
                "-q",
                "-p",
                "no:cacheprovider",
            ],
            repo,
        )
        assert "PASSED (24 passed)" in res_auto.stdout, (res_auto.stdout, res_auto.stderr)
        assert "fast-pytest worker exception" not in (res_auto.stdout + res_auto.stderr)

    # 2. A worker that raises an unhandled exception inside pytest_runtest_protocol must
    # retire immediately rather than claiming and failing all remaining queued batches.
    retire_repo = tmp_dir / "worker-error-retire-repo"
    write_file(
        retire_repo / "conftest.py",
        "import os\n"
        "import pytest\n\n"
        "@pytest.hookimpl(tryfirst=True)\n"
        "def pytest_runtest_protocol(item, nextitem):\n"
        "    if os.environ.get('PYTEST_SHARD_ID') == '0':\n"
        "        raise RuntimeError('injected worker-0 fatal exception')\n"
        "    return None\n",
    )
    for idx in range(10):
        write_file(
            retire_repo / "tests" / f"test_work_{idx:02d}.py",
            "import time\n\n"
            f"def test_unit_{idx}():\n"
            "    time.sleep(0.05)\n"
            "    assert True\n",
        )
    res_retire = run_cmd(
        [
            str(binary),
            "--dynamic",
            "-j",
            "2",
            "--no-cache",
            "--pytest",
            pytest_override,
            "--",
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        retire_repo,
        check=False,
    )
    combined = res_retire.stdout + "\n" + res_retire.stderr
    assert res_retire.returncode != 0, combined
    assert combined.count("injected worker-0 fatal exception") == 1, (
        "broken worker-0 must retire after its first unhandled exception instead of "
        "draining and failing further batches:\n" + combined
    )
    # Healthy worker-1 must execute the remaining queued units cleanly.
    assert "[PASS] worker-1" in res_retire.stdout, combined


def run_param_drift_with_addopts_mark_regression(
    binary: Path,
    pytest_override: str,
    tmp_dir: Path,
) -> None:
    """Issue #218: fingerprinted default addopts = '-m \"not slow\"' with per-param
    marks must not cause tryfirst param-drift invalidation on warm split runs."""
    print("Param-drift check with fingerprinted addopts -m regression (#218)...")
    repo = tmp_dir / "param-drift-addopts-mark-repo"
    write_file(
        repo / "pytest.ini",
        '[pytest]\nmarkers =\n    slow: slow tests\naddopts = -m "not slow"\n',
    )
    write_file(
        repo / "tests" / "test_params_marked.py",
        "import time\n"
        "import pytest\n\n"
        "@pytest.mark.parametrize(\n"
        "    'name',\n"
        "    [\n"
        "        'p0',\n"
        "        'p1',\n"
        "        'p2',\n"
        "        pytest.param('p3_slow', marks=pytest.mark.slow),\n"
        "    ],\n"
        ")\n"
        "def test_work(name):\n"
        "    time.sleep(0.20)\n"
        "    assert name != 'p3_slow'\n\n"
        "def test_tiny():\n"
        "    assert True\n",
    )
    cache_path = repo / ".timing-cache.json"

    # Run 1 (cold): records 3 non-slow param durations + __param_cnt__ = 3.
    res1 = run_cmd(
        [
            str(binary),
            "--static",
            "-j",
            "3",
            "--cache-file",
            str(cache_path),
            "--pytest",
            pytest_override,
        ],
        repo,
    )
    assert "PASSED (4 passed, 1 deselected)" in res1.stdout, (res1.stdout, res1.stderr)
    cache1 = json.loads(cache_path.read_text(encoding="utf-8"))
    assert cache1.get("__param_cnt__/tests/test_params_marked.py::test_work") == 3.0, cache1

    # Run 2 (warm split): param-drift check must ignore the deselected 'p3_slow' param
    # and preserve all 3 cached param entries instead of invalidating them.
    res2 = run_cmd(
        [
            str(binary),
            "--static",
            "-j",
            "3",
            "--cache-file",
            str(cache_path),
            "--pytest",
            pytest_override,
        ],
        repo,
    )
    assert "PASSED (4 passed" in res2.stdout, (res2.stdout, res2.stderr)
    cache2 = json.loads(cache_path.read_text(encoding="utf-8"))
    assert cache2.get("__param_cnt__/tests/test_params_marked.py::test_work") == 3.0, cache2
    param_keys = [
        k for k in cache2 if k.startswith("__param__/tests/test_params_marked.py::test_work[")
    ]
    assert len(param_keys) == 3, (param_keys, cache2)

    dry3 = run_cmd(
        [
            str(binary),
            "--static",
            "-j",
            "3",
            "--dry-run",
            "--cache-file",
            str(cache_path),
            "--pytest",
            pytest_override,
        ],
        repo,
    )
    assert "test_work[p0]" in dry3.stdout, dry3.stdout


def run_k_prefilter_regression(
    binary: Path,
    pytest_override: str,
    tmp_dir: Path,
) -> None:
    """Issue #186: conservative -k file pre-filtering skips unrelated files while
    preserving zero false negatives for inherited classes, external parametrize IDs,
    markers, dynamic generation, and `not` expressions."""
    print("Conservative -k file pre-filtering regression (#186)...")
    repo = tmp_dir / "k-prefilter-repo"
    write_file(
        repo / "pytest.ini",
        "[pytest]\nmarkers =\n    needle_mark: marker matching -k\n",
    )
    write_file(
        repo / "helpers.py",
        "import pytest\n"
        "CASES = [pytest.param(1, id='needle_case')]\n"
        "class BaseSuite:\n"
        "    def test_inherited_needle(self):\n"
        "        assert True\n",
    )
    write_file(
        repo / "tests" / "test_direct.py",
        "def test_needle_direct():\n    assert True\n\n"
        "def test_other_in_direct():\n    assert True\n",
    )
    write_file(
        repo / "tests" / "test_unrelated_a.py",
        "def test_alpha():\n    assert True\n",
    )
    write_file(
        repo / "tests" / "test_unrelated_b.py",
        "import pytest\n"
        "@pytest.mark.parametrize('v', [1, 2])\n"
        "def test_beta(v):\n    assert v > 0\n",
    )
    write_file(
        repo / "tests" / "test_inherited.py",
        "from helpers import BaseSuite\n\n"
        "class TestChild(BaseSuite):\n    pass\n",
    )
    write_file(
        repo / "tests" / "test_ext_param.py",
        "import pytest\nfrom helpers import CASES\n\n"
        "@pytest.mark.parametrize('x', CASES)\n"
        "def test_param(x):\n    assert x == 1\n",
    )
    write_file(
        repo / "tests" / "test_marked.py",
        "import pytest\n\n"
        "@pytest.mark.needle_mark\n"
        "def test_marked_fn():\n    assert True\n",
    )
    write_file(
        repo / "tests" / "test_dynamic.py",
        "def pytest_generate_tests(metafunc):\n"
        "    if 'dyn' in metafunc.fixturenames:\n"
        "        metafunc.parametrize('dyn', [1], ids=['needle_dyn'])\n\n"
        "def test_gen(dyn):\n    assert dyn == 1\n",
    )

    dry = run_cmd(
        [
            str(binary),
            "--no-cache",
            "--dry-run",
            "--pytest",
            pytest_override,
            "--",
            "-k",
            "needle",
        ],
        repo,
    )
    assert "-k pre-filter: skipped 2 non-matching file(s)" in dry.stdout, dry.stdout
    assert "test_unrelated_a.py" not in dry.stdout, dry.stdout
    assert "test_unrelated_b.py" not in dry.stdout, dry.stdout

    res = run_cmd(
        [
            str(binary),
            "--no-cache",
            "-j",
            "2",
            "--pytest",
            pytest_override,
            "--",
            "-k",
            "needle",
        ],
        repo,
    )
    # All 5 matching tests (direct, inherited, ext_param, marked, dynamic) must run!
    assert "PASSED (5 passed" in res.stdout, (res.stdout, res.stderr)

    # Negated `-k "not needle"` must fall back to full collection and run all 4 non-needle tests.
    res_not = run_cmd(
        [
            str(binary),
            "--no-cache",
            "-j",
            "2",
            "--pytest",
            pytest_override,
            "--",
            "-k",
            "not needle",
        ],
        repo,
    )
    assert "PASSED (4 passed, 5 deselected)" in res_not.stdout, (
        res_not.stdout,
        res_not.stderr,
    )


if __name__ == "__main__":
    main()
