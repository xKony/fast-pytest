# fast-pytest

[![CI](https://github.com/xKony/fast-pytest/actions/workflows/ci.yml/badge.svg)](https://github.com/xKony/fast-pytest/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fast-pytest)](https://pypi.org/project/fast-pytest/)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/xKony/fast-pytest/badge)](https://scorecard.dev/viewer/?uri=github.com/xKony/fast-pytest)
[![Rust deps: 0](https://img.shields.io/badge/rust%20dependencies-0-brightgreen)](Cargo.lock)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A small, zero-dependency Rust CLI that runs `pytest` in parallel across separate worker processes.

On Windows, `pytest-xdist` often feels slower than expected because it spawns N workers and has every worker collect the entire test suite, re-importing heavy dependencies N times. `fast-pytest` scans test files in Rust without starting Python, groups files by `conftest.py` and third-party imports, balances shards using cached per-file timings, and invokes plain `pytest` processes that only import what their own shard needs.

## How it works

![pytest vs pytest-xdist vs fast-pytest](assets/how-it-works.gif)

| Capability | `pytest` | `pytest-xdist` | `fast-pytest` |
| --- | --- | --- | --- |
| Test discovery | Python (1×) | Python (N× full collection) | Rust static scan (~15 ms, 0 Python) |
| Heavy imports (`pandas`, `polars`, etc.) | 1× | N× (every worker imports all) | Grouped by import affinity |
| Duration balancing across workers | N/A | Dynamic per-test queue | Auto: micro-batched dynamic (cold/skewed) or LPT static (warm) |
| Shared-file / fixed-port tests | Safe | Needs manual `-m` split | Built-in `@pytest.mark.serial` lane |
| Run only affected tests (`--changed`) | No | No | Yes (`.py` imports + `.xlsx`/fixture files) |

## What it does

- Discovers test files in Rust while respecting `testpaths`, `norecursedirs`, and `python_files` in pytest's config files (`pytest.toml`, `.pytest.toml`, `pytest.ini`, `.pytest.ini`, `pyproject.toml`, `tox.ini`, `setup.cfg`) plus forwarded `-c` / `-o` overrides.
- Groups files by nearest `conftest.py` and third-party imports so heavy-import tests stay together and unit-test workers stay light.
- Saves per-file durations and smoothed per-worker startup overhead from JUnit XML to `.fast-pytest-cache.json`, packing future runs with Longest Processing Time (LPT) scheduling and auto-tuning the default worker count when `-j` is not specified.
- Automatically selects the scheduler (`--scheduler auto`, default): uses persistent warm Python workers with guided, affinity-matched micro-batching (`dynamic`, LPT order) when the timing cache is cold, partial (`<80%`), or skewed (`>1.25x` LPT imbalance or `>1.50x` heavy-import spread), and switches to zero-overhead static pre-assigned shards (`static`, executing targets in pytest's lexicographical directory/node order within each shard) when warm cache coverage is high and shards are balanced (or single-unit-per-shard). Override anytime with `--scheduler dynamic|static`, `--dynamic`, or `--static` (useful as a workaround for order-dependent suites that mutate global state across files).
- Runs tests marked `@pytest.mark.serial` or matched by `--serial-pattern` sequentially after the parallel shards finish, avoiding file-lock collisions (`WinError 32`) or fixed-port conflicts.
- Passes `PYTEST_SHARD_ID` and `PYTEST_SHARD_COUNT` to every worker.
- Supports `--changed` and `--base <REF>`, tracing `git status` / `git diff` through a static dotted + relative Python import graph (plus non-Python fixture/reference files like `.xlsx`, `.csv`, `.json` via exact filenames, f-string/template patterns, helper imports, and directory-glob fallback) to run only affected test files.
- Auto-detects the project's `.venv`/`venv` `pytest` binary first (falling back to `uv run --no-sync pytest` when `uv.lock` is present, or `pytest` on `PATH`), so existing `pytest` plugins and config work as-is.
- Handles `pytest` exit code `5` (no tests collected) cleanly when `-k` or `-m` deselects everything in a subset of shards.
- Aggregates total `passed / failed / skipped / xfailed / errors` counts across all shards in the final summary.
- Merges per-shard JUnit XML reports when `--junitxml <PATH>` is passed (either directly or after `--`), and automatically isolates `COVERAGE_FILE` per shard and combines coverage reports when `--cov` (`pytest-cov`) is passed.
- Cancels sibling parallel shards (and skips the serial lane) on the first failure when `-x`, `--exitfirst`, or `--maxfail=1` is passed.
- Supports project defaults under `[tool.fast-pytest]` in `pyproject.toml` (`jobs`, `serial_patterns`, `cache_file`, `no_cache`, `junitxml`, `pytest`, `split_outliers`, `split_threshold`, `scheduler`, `threads_per_worker`).

## Install

### With `pip` or `uv` (recommended, no Rust required)

```bash
pip install fast-pytest
```

Or run directly without installing into your project environment:

```bash
uvx fast-pytest
```

### Prebuilt binaries

Download a standalone archive for Windows (`x86_64`), macOS (`arm64` / `x86_64`), or Linux (`x86_64` / `aarch64`) from [GitHub Releases](https://github.com/xKony/fast-pytest/releases) and place `fast-pytest` on your `PATH`.

### Build from source

Requires Rust (`cargo`):

```powershell
cargo install --path .
```

Or build without installing (writes `target/release/fast-pytest.exe` on Windows or `target/release/fast-pytest` on macOS/Linux):

```powershell
cargo build --release
```

## Usage

```powershell
# Run all tests in parallel (default: auto-tuned from timing cache; cold fallback: min(cores, clamp(cores // 2, 4, 8)) on Windows, min(cores, 8) on Linux/macOS)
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

# Override scheduler mode (default: auto)
fast-pytest --scheduler dynamic
fast-pytest --static

# Forward extra flags to pytest after `--`
fast-pytest -j 4 -- -q --maxfail=1
```

See [docs/](docs/README.md) for the full [CLI & configuration reference](docs/cli.md), [building & testing guide](docs/building.md), [architecture overview](docs/architecture.md), and [dependency policy](docs/dependencies.md).

## Benchmarks

All timings, memory, and CPU metrics below were measured on Windows 11 (AMD Ryzen 7 5700X, 8 physical / 16 logical threads, AC power / Balanced plan) with `fast-pytest` v0.3.0 and `pytest-xdist` 3.9.0. **Peak/Avg RAM** is summed Working Set across the root process and all live descendants; **CPU Time** is total user + kernel CPU time across the process tree (Win32 Job Object; **Avg CPU Util** = CPU time / wall time, where 100% = one full core). See [bench/README.md](bench/README.md) for telemetry methodology and OS notes.

### Real-world open-source repos

Measured with `python bench/real_repos/orchestrator.py` (3-run median, Python 3.13.5 `.venv`, `-j 4` / `-n 4`, JUnit per-test parity verified):

| Repository | Files | `pytest` (seq) | `pytest-xdist -n 4` | `fast-pytest -j 4` (cold) | `fast-pytest -j 4` (warm) | Peak RAM (`xdist` → `fast-pytest`) | Proc CPU (`xdist` → `fast-pytest`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [pallets/flask](https://github.com/pallets/flask) (`49943b5`) | 22 | 3.66s | 3.66s (1.00x) | 2.79s (1.31x) | **2.33s (1.57x)** | 209.7 MB → **167.3 MB** (-20%) | 9.31s → **7.72s** |
| [pallets/click](https://github.com/pallets/click) (`656c391`) | 43 | 7.16s | 7.35s (0.97x) | **4.87s (1.47x)** | 4.87s\* (1.47x) | 590.5 MB → **252.9 MB** (-57%) | 25.70s → **14.48s** |
| [Textualize/rich](https://github.com/Textualize/rich) (`7d14833`) | 63 | 6.50s | 5.33s (1.22x) | 3.23s (2.01x) | **2.90s (2.24x)** | 257.7 MB → **190.9 MB** (-26%) | 11.58s → **6.66s** |
| [encode/starlette](https://github.com/encode/starlette) (`2cbdcfb`)† | 31 | 14.90s | 7.48s (`8.32s` at `-n 8`) | 10.32s (1.44x) | 7.84s (**`5.43s` / 2.74x** at `-j 8`) | 415.0 MB → **347.4 MB** (`767.9` → **518.6 MB** at 8w) | 21.89s → 24.81s (`43.83s` → **33.47s** at 8w) |

- All four repositories matched sequential `pytest` test counts identically across runners (`flask`: 494 passed; `click`: 2,597 passed / 109 skipped / 1 xfailed; `rich`: 984 passed / 23 skipped; `starlette`: 1,407 passed / 2 skipped / 2 xfailed).
- \*`pallets/click` sets `addopts = "-m 'not stress'"` in `pyproject.toml`, which `fast-pytest` treats as a filtered run and skips writing the timing cache so `auto` stays in dynamic mode — still 1.47x faster than sequential and using 57% less peak RAM than `pytest-xdist`.
- †On Windows without symlink privileges, 14 upstream `starlette` tests (`tests/test_staticfiles.py`, `tests/test_config.py`) fail identically across all three runners.
- With `--changed`: editing `rich/bar.py` selected 1 of 63 files (`tests/test_block_bar.py`) in **0.77s** (8.0x faster, 31.9 MB peak RAM); editing `starlette/schemas.py` selected 1 of 31 files in **1.31s** (11.4x faster, 51.9 MB peak RAM).

Because sharding is file-level (with optional outlier splitting), a single slow file sets a floor on full-suite speedup. Suites with hardcoded shared ports (such as `encode/httpx`, whose `conftest.py` binds port `8000`) need `--serial-pattern` for the files that use that fixture so parallel workers do not collide on the port.

### Business Excel suite (1,000 tests: Polars, Pandas, openpyxl, golden `.xlsx` references)

To benchmark a realistic enterprise Python test suite (heavy data-stack imports, real multi-sheet `.xlsx` input workbooks, golden reference `.xlsx` comparisons, skewed file durations, and shared-file serial tests), run:

```powershell
powershell -ExecutionPolicy Bypass -File .\bench\run_excel_bench.ps1 -Jobs 4 -HighJobs 8
```

The generator (`bench/generate_excel_suite.py`) creates 22 real `.xlsx` workbooks (sales, inventory, general ledger inputs + golden references) and 72 test files totaling **1,000 tests**:
- 24 pure business-logic unit files (384 tests, zero heavy imports)
- 18 Polars + `fastexcel` + `xlsxwriter` ETL & reference-check files (252 tests)
- 16 Pandas + `openpyxl` reporting files (224 tests, with 4 heavier multi-workbook files)
- 12 `openpyxl` golden-reference verification files (132 tests)
- 2 `@pytest.mark.serial` shared-workbook export files (8 tests)

Measured on Windows 11 (Python 3.13.5 `.venv`, `pytest` 9.2.0, `pytest-xdist` 3.9.0, `fast-pytest` v0.3.0, all 1,000 tests passing, `--scheduler auto`):

| Runner | Wall Time | Speedup | Peak RAM | Avg RAM | CPU Time | Avg CPU Util |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pytest` (sequential, 1,000 tests) | 15.02s | 1.00x | 130.0 MB | 113.2 MB | 15.94s | 106.1% |
| `pytest-xdist -n 4` (`-m "not serial"` + `-m serial`) | 9.78s | 1.54x | 552.7 MB | 322.1 MB | 30.78s | 314.9% |
| `fast-pytest -j 4` (cold, auto → dynamic) | 7.39s | 2.03x | 404.1 MB | 296.1 MB | 27.13s | 366.9% |
| `fast-pytest -j 4` (warm cache, auto → static) | **6.84s** | **2.19x** | **388.5 MB** | 294.1 MB | **25.41s** | 371.3% |
| `pytest-xdist -n 8` (`-m "not serial"` + `-m serial`) | 8.07s | 1.86x | 1,044.9 MB | 516.4 MB | 38.75s | 480.3% |
| `fast-pytest -j 8` (warm cache, auto → static) | **4.36s** | **3.45x** | **742.5 MB** | 493.8 MB | **28.45s** | 653.0% |
| `fast-pytest --changed` (`bizapp/polars_pipeline.py` edited) | 2.83s | 5.31x | 300.0 MB | 186.5 MB | 10.23s | 361.9% |
| `fast-pytest --changed` (`bizapp/rules.py` edited) | **0.88s** | **17.01x** | **168.8 MB** | 97.8 MB | **2.53s** | 286.6% |

Because `fast-pytest` groups heavy imports instead of loading every library in every worker, `fast-pytest -j 4` (warm) finishes **30% faster** than `pytest-xdist -n 4` (6.84s vs 9.78s) while using **30% less peak RAM** (388.5 MB vs 552.7 MB) and **17% less total CPU** (25.41s vs 30.78s). Even on a **cold** cache, `fast-pytest -j 4` (7.39s, 404.1 MB) beats `pytest-xdist -n 8` (8.07s, 1,044.9 MB) with **61% less peak RAM**. At 8 workers, `fast-pytest -j 8` reaches **4.36s (3.45x)** vs `pytest-xdist -n 8`'s 8.07s (1.86x) while handling `@pytest.mark.serial` automatically without a separate pass.

### Included synthetic suite

The repo also ships a small synthetic benchmark (22 test files: 12 pure-unit, 8 heavy-import, 2 `@pytest.mark.serial` shared-file tests):

```powershell
powershell -ExecutionPolicy Bypass -File .\bench\run_bench.ps1 -Jobs 4
```

Measured on Windows 11 (Python 3.15.1, `pytest` 9.2.0, `pytest-xdist` 3.9.0, `fast-pytest` v0.3.0):

| Runner | Wall Time | Speedup | Peak RAM | Avg RAM | CPU Time | Avg CPU Util |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pytest` (sequential) | 4.64s | 1.00x | 42.7 MB | 40.6 MB | 0.67s | 14.5% |
| `pytest-xdist -n 4` | 3.23s | 1.44x | 236.5 MB | 169.9 MB | 3.44s | 106.5% |
| `fast-pytest -j 4` (cold) | 2.71s | 1.71x | 184.7 MB | 140.2 MB | 3.53s | 130.2% |
| `fast-pytest -j 4` (warm cache) | **2.56s** | **1.81x** | **182.2 MB** | 139.0 MB | **3.12s** | 122.1% |
| `fast-pytest --changed` (1 module edited) | **1.34s** | **3.48x** | **93.9 MB** | 58.6 MB | **1.42s** | 106.5% |

## Security & Supply Chain

`fast-pytest` is built for minimal supply-chain risk:

- **Zero third-party Rust dependencies** (`Cargo.lock` contains only `fast-pytest`).
- **PyPI Trusted Publishing** (OIDC, no stored API tokens) with **PEP 740 / Sigstore provenance attestations**.
- **Release verification**: SHA-256 checksums (`SHA256SUMS.txt`) and SLSA build provenance attestations (`gh attestation verify fast-pytest-<target>.tar.gz --repo xKony/fast-pytest --signer-workflow xKony/fast-pytest/.github/workflows/release.yml`) for GitHub Release archives.
- **Hardened CI/CD**: full commit SHA-pinned GitHub Actions, least-privilege token permissions, Dependabot, GitHub Code Scanning, and OpenSSF Scorecard.

See [SECURITY.md](SECURITY.md) for supported versions, verification commands, security assessment, and private vulnerability reporting.

## Contributing & Support

- Report bugs or request features on [GitHub Issues](https://github.com/xKony/fast-pytest/issues).
- Read [CONTRIBUTING.md](CONTRIBUTING.md) for governance, test policy, and PR guidelines.
- See [CHANGELOG.md](CHANGELOG.md) for release notes.

## License

MIT — see [LICENSE](LICENSE).
