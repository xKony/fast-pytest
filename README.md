# fast-pytest

A small, zero-dependency Rust CLI that runs `pytest` in parallel across separate worker processes.

On Windows, `pytest-xdist` often feels slower than expected because it spawns N workers and has every worker collect the entire test suite, re-importing heavy dependencies N times. `fast-pytest` scans test files in Rust without starting Python, groups files by `conftest.py` and third-party imports, balances shards using cached per-file timings, and invokes plain `pytest` processes that only import what their own shard needs.

## How it works

### `pytest-xdist` vs `fast-pytest`

```mermaid
flowchart TB
    subgraph xdist["pytest-xdist (-n 4)"]
        direction TB
        XC["pytest -n 4 controller"] --> XW0["Worker 0: collects ALL 72 files, imports pandas + polars + openpyxl"]
        XC --> XW1["Worker 1: collects ALL 72 files, imports pandas + polars + openpyxl"]
        XC --> XW2["Worker 2: collects ALL 72 files, imports pandas + polars + openpyxl"]
        XC --> XW3["Worker 3: collects ALL 72 files, imports pandas + polars + openpyxl"]
        XW0 & XW1 & XW2 & XW3 --> XEND["Heavy imports paid N times; shared files/ports can race"]
    end

    subgraph fast["fast-pytest (-j 4)"]
        direction TB
        FC["Rust static scan (~15 ms, zero Python startup)"] --> FP["Import-affinity + conftest.py + LPT timing cache"]
        FP --> FW0["Shard 0: pandas files only"]
        FP --> FW1["Shard 1: polars files only"]
        FP --> FW2["Shard 2: pure unit files (no heavy imports)"]
        FP --> FS["Serial lane: @pytest.mark.serial (runs after shards)"]
        FW0 & FW1 & FW2 --> FS
        FS --> FCACHE["Update .fast-pytest-cache.json from JUnit XML"]
    end
```

### How `--changed` targets only affected tests

```mermaid
flowchart LR
    GIT["git status + git diff"] --> PY[".py edits"]
    GIT --> DATA[".xlsx / .csv / .json fixture edits"]
    GIT --> CFG["pyproject.toml / pytest.ini / root conftest.py"]

    PY --> GRAPH["Reverse import graph (dotted, relative, __init__.py, conftest.py)"]
    DATA --> MATCH["Filename, f-string template, or dir-glob match"] --> GRAPH
    GRAPH --> RUN["Run only affected test files"]
    CFG --> FULL["Conservative full-suite run"]
```

| Capability | `pytest` | `pytest-xdist` | `fast-pytest` |
| --- | --- | --- | --- |
| Test discovery | Python (1×) | Python (N× full collection) | Rust static scan (~15 ms, 0 Python) |
| Heavy imports (`pandas`, `polars`, etc.) | 1× | N× (every worker imports all) | Grouped by import affinity |
| Duration balancing across workers | N/A | Dynamic per-test queue | Cached per-file LPT scheduling |
| Shared-file / fixed-port tests | Safe | Needs manual `-m` split | Built-in `@pytest.mark.serial` lane |
| Run only affected tests (`--changed`) | No | No | Yes (`.py` imports + `.xlsx`/fixture files) |

## What it does

- Discovers test files in Rust while respecting `testpaths` and `norecursedirs` in `pytest.ini`, `pyproject.toml`, `tox.ini`, or `setup.cfg`.
- Groups files by nearest `conftest.py` and third-party imports so heavy-import tests stay together and unit-test workers stay light.
- Saves per-file durations from JUnit XML to `.fast-pytest-cache.json` and packs future runs with Longest Processing Time (LPT) scheduling.
- Runs tests marked `@pytest.mark.serial` or matched by `--serial-pattern` sequentially after the parallel shards finish, avoiding file-lock collisions (`WinError 32`) or fixed-port conflicts.
- Passes `PYTEST_SHARD_ID` and `PYTEST_SHARD_COUNT` to every worker.
- Supports `--changed` and `--base <REF>`, tracing `git status` / `git diff` through a static dotted + relative Python import graph (plus non-Python fixture/reference files like `.xlsx`, `.csv`, `.json` via exact filenames, f-string/template patterns, helper imports, and directory-glob fallback) to run only affected test files.
- Auto-detects the project's `.venv`/`venv` `pytest` binary first (falling back to `uv run --no-sync pytest` when `uv.lock` is present, or `pytest` on `PATH`), so existing `pytest` plugins and config work as-is.
- Handles `pytest` exit code `5` (no tests collected) cleanly when `-k` or `-m` deselects everything in a subset of shards.

## Build and install

Requires Rust (`cargo`):

```powershell
cargo build --release
```

The binary is written to `target/release/fast-pytest.exe` (or `target/release/fast-pytest` on macOS/Linux). To install it onto your `PATH`:

```powershell
cargo install --path .
```

## Usage

```powershell
# Run all tests in parallel (default: min(cores, 4) on Windows, min(cores, 8) on Linux/macOS)
fast-pytest

# Pick the worker count
fast-pytest -j 4

# Print planned shards and import affinities without running pytest
fast-pytest --dry-run

# Run only tests affected by uncommitted Git changes
fast-pytest --changed

# Run tests affected since main
fast-pytest --base main

# Force matching files into the serial lane
fast-pytest --serial-pattern "*excel*" --serial-pattern "tests/db/*"

# Forward extra flags to pytest after `--`
fast-pytest -j 4 -- -q --maxfail=1
```

## Benchmarks

### Real-world open-source repos

Measured on Windows (16-thread CPU, Python 3.13 `.venv`, `-j 4`, wall-clock time):

| Repository | Test Files | `pytest` (sequential) | `fast-pytest -j 4` (cold) | `fast-pytest -j 4` (warm) | Warm Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| [pallets/flask](https://github.com/pallets/flask) | 22 | 6.63s | 2.37s | 1.78s | 3.7x |
| [pallets/click](https://github.com/pallets/click) | 43 | 10.93s | 5.43s | 3.25s | 3.4x |
| [Textualize/rich](https://github.com/Textualize/rich) | 63 | 8.89s | 4.44s | 2.81s | 3.2x |
| [encode/starlette](https://github.com/encode/starlette) | 31 | 20.51s | 8.61s | 6.91s (`5.44s` at `-j 8`) | 3.0x (`3.8x` at `-j 8`) |

All four runs matched sequential `pytest` test counts identically. On `starlette`, editing `starlette/schemas.py` with `--changed` selected 1 of 31 test files; on `rich`, editing `rich/bar.py` selected 1 of 63 (`tests/test_block_bar.py`).

Because sharding is file-level, a single slow file sets a floor on full-suite speedup (for example, `rich/tests/test_live.py` takes ~2.3s by itself). Suites with hardcoded shared ports (such as `encode/httpx`, whose `conftest.py` binds port `8000`) need `--serial-pattern` for the files that use that fixture so parallel workers do not collide on the port.

### Business Excel suite (1,000 tests: Polars, Pandas, openpyxl, golden `.xlsx` references)

To benchmark a realistic enterprise Python test suite (heavy data-stack imports, real multi-sheet `.xlsx` input workbooks, golden reference `.xlsx` comparisons, skewed file durations, and shared-file serial tests), run:

```powershell
pwsh -ExecutionPolicy Bypass -File .\bench\run_excel_bench.ps1 -Jobs 4 -HighJobs 8
```

The generator (`bench/generate_excel_suite.py`) creates 22 real `.xlsx` workbooks (sales, inventory, general ledger inputs + golden references) and 72 test files totaling **1,000 tests**:
- 24 pure business-logic unit files (384 tests, zero heavy imports)
- 18 Polars + `fastexcel` + `xlsxwriter` ETL & reference-check files (252 tests)
- 16 Pandas + `openpyxl` reporting files (224 tests, with 4 heavier multi-workbook files)
- 12 `openpyxl` golden-reference verification files (132 tests)
- 2 `@pytest.mark.serial` shared-workbook export files (8 tests)

Measured on Windows (Python 3.13 `.venv`, all 1,000 tests passing):

| Runner | Wall Time | Speedup vs Sequential |
| --- | ---: | ---: |
| `pytest` (sequential, 1,000 tests) | 19.44s | 1.00x |
| `pytest-xdist -n 4` (`-m "not serial"` + `-m serial`) | 12.31s | 1.58x |
| `pytest-xdist -n 8` (`-m "not serial"` + `-m serial`) | 13.61s | 1.43x |
| `fast-pytest -j 4` (cold, no cache) | 15.46s | 1.26x |
| `fast-pytest -j 4` (warm cache) | 10.29s | 1.89x |
| `fast-pytest -j 8` (warm cache) | 9.32s | 2.09x |
| `fast-pytest --changed` (`bizapp/polars_pipeline.py` edited) | 5.59s | 3.48x |
| `fast-pytest --changed` (`bizapp/rules.py` edited) | 1.63s | 11.93x |

Notice how `pytest-xdist` actually gets *slower* going from `-n 4` (12.31s) to `-n 8` (13.61s) because every worker collects the full suite and imports `pandas`, `polars`, and `openpyxl`, whereas warm-cached `fast-pytest` balances shards to within ~50ms of each other and drops to 9.32s at `-j 8` (and handles `@pytest.mark.serial` automatically without a separate pass).

### Included synthetic suite

The repo also ships a small synthetic benchmark (22 test files: 12 pure-unit, 8 heavy-import, 2 `@pytest.mark.serial` shared-file tests):

```powershell
powershell -ExecutionPolicy Bypass -File .\bench\run_bench.ps1 -Jobs 4
```

Measured on Windows (Python 3.15):

| Runner | Wall Time | Speedup |
| --- | ---: | ---: |
| `pytest` (sequential) | 4.40s | 1.0x |
| `fast-pytest -j 4` (cold) | 2.59s | 1.7x |
| `fast-pytest -j 4` (warm cache) | 2.54s | 1.7x |
| `fast-pytest --changed` (1 module edited) | 1.50s | 2.9x |

## License

MIT — see [LICENSE](LICENSE).
