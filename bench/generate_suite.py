"""Generate a realistic synthetic pytest repository for benchmarking.

Simulates:
- 12 fast pure-unit test files (no heavy imports)
- 8 heavy-import test files (simulated 0.5s module import cost, like FastAPI/SQLAlchemy/pandas)
- 2 serial test files (@pytest.mark.serial) mutating a shared file (proves zero lock collisions)
- A small `app/` package so `--changed` mode can be benchmarked against a real git repo
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path


def _remove_readonly(func, path, _exc) -> None:
    os.chmod(path, stat.S_IWRITE)
    func(path)


def write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.lstrip("\n"), encoding="utf-8")


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / ".generated-suite"
    if target.exists():
        shutil.rmtree(target, onexc=_remove_readonly)
    target.mkdir(parents=True)

    write(
        target / "pytest.ini",
        """
[pytest]
markers =
    serial: tests that mutate shared files/state and must run sequentially
""",
    )

    write(target / "app" / "__init__.py", "")
    write(
        target / "app" / "heavy_stack.py",
        """
import time

# Simulate importing a heavy framework (SQLAlchemy / FastAPI / pandas / openpyxl)
time.sleep(0.50)

HEAVY_READY = True


def compute_heavy(x: int) -> int:
    time.sleep(0.15)
    return x * 2
""",
    )
    write(
        target / "app" / "billing.py",
        """
def calc_total(price: float, qty: int) -> float:
    return round(price * qty, 2)
""",
    )

    # 12 fast pure-unit test files
    for i in range(1, 13):
        extra = ""
        header = "import time\n"
        if i <= 2:
            header += "from app.billing import calc_total\n"
            extra = """
def test_billing_total():
    assert calc_total(12.5, 4) == 50.0
"""
        write(
            target / "tests" / "unit" / f"test_unit_{i:02d}.py",
            f"""
{header}

def test_fast_a_{i}():
    time.sleep(0.08)
    assert {i} + 1 == {i + 1}


def test_fast_b_{i}():
    time.sleep(0.08)
    assert {i} * 2 == {i * 2}
{extra}
""",
        )

    # 8 heavy-import test files (all import app.heavy_stack)
    for i in range(1, 9):
        write(
            target / "tests" / "heavy" / f"test_heavy_{i:02d}.py",
            f"""
from app.heavy_stack import HEAVY_READY, compute_heavy


def test_heavy_ready_{i}():
    assert HEAVY_READY is True


def test_heavy_compute_{i}():
    assert compute_heavy({i}) == {i * 2}
""",
        )

    # 2 serial test files mutating a shared file (like an Excel workbook on disk)
    for i in range(1, 3):
        write(
            target / "tests" / "serial" / f"test_shared_file_{i:02d}.py",
            f"""
import time
from pathlib import Path
import pytest

pytestmark = pytest.mark.serial

SHARED = Path(__file__).resolve().parent.parent.parent / "shared_output.txt"


def test_exclusive_write_{i}():
    SHARED.write_text("owner-{i}", encoding="utf-8")
    time.sleep(0.15)
    assert SHARED.read_text(encoding="utf-8") == "owner-{i}"
""",
        )

    # Initialize git repo so `--changed` mode can be benchmarked cleanly
    subprocess.run(["git", "init", "-q"], cwd=target, check=True)
    subprocess.run(["git", "config", "user.email", "bench@example.com"], cwd=target, check=True)
    subprocess.run(["git", "config", "user.name", "Bench"], cwd=target, check=True)
    subprocess.run(["git", "add", "."], cwd=target, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init bench suite"], cwd=target, check=True)

    print(f"Generated benchmark suite in {target} (22 test files: 12 unit, 8 heavy, 2 serial)")


if __name__ == "__main__":
    main()
