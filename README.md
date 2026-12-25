# fast-pytest

[![CI](https://github.com/xKony/fast-pytest/actions/workflows/ci.yml/badge.svg)](https://github.com/xKony/fast-pytest/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fast-pytest)](https://pypi.org/project/fast-pytest/)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/xKony/fast-pytest/badge)](https://scorecard.dev/viewer/?uri=github.com/xKony/fast-pytest)
[![Rust deps: 0](https://img.shields.io/badge/rust%20dependencies-0-brightgreen)](Cargo.lock)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A small, zero-dependency Rust CLI that runs `pytest` in parallel across separate worker processes.

On Windows, `pytest-xdist` often feels slower than expected because it spawns N workers and has every worker collect the entire test suite, re-importing heavy dependencies N times. `fast-pytest` scans test files in Rust without starting Python, groups files by `conftest.py` and third-party imports, balances shards using cached per-file timings, and invokes plain `pytest` processes that only import what their own shard needs.

## How it works

![pytest-xdist vs fast-pytest](assets/how-it-works.gif)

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
- Automatically selects the scheduler (`--scheduler auto`, default): uses persistent warm Python workers with guided, affinity-matched micro-batching (`dynamic`) when the timing cache is cold, partial (`<80%`), or skewed (`>1.25x`), and switches to zero-overhead static pre-assigned shards (`static`) when warm cache coverage is high and shards are balanced. Override anytime with `--scheduler dynamic|static`, `--dynamic`, or `--static`.
- Runs tests marked `@pytest.mark.serial` or matched by `--serial-pattern` sequentially after the parallel shards finish, avoiding file-lock collisions (`WinError 32`) or fixed-port conflicts.
- Passes `PYTEST_SHARD_ID` and `PYTEST_SHARD_COUNT` to every worker.
- Supports `--changed` and `--base <REF>`, tracing `git status` / `git diff` through a static dotted + relative Python import graph (plus non-Python fixture/reference files like `.xlsx`, `.csv`, `.json` via exact filenames, f-string/template patterns, helper imports, and directory-glob fallback) to run only affected test files.
- Auto-detects the project's `.venv`/`venv` `pytest` binary first (falling back to `uv run --no-sync pytest` when `uv.lock` is present, or `pytest` on `PATH`), so existing `pytest` plugins and config work as-is.
- Handles `pytest` exit code `5` (no tests collected) cleanly when `-k` or `-m` deselects everything in a subset of shards.
- Aggregates total `passed / failed / skipped / xfailed / errors` counts across all shards in the final summary.
- Merges per-shard JUnit XML reports when `--junitxml <PATH>` is passed (either directly or after `--`), and automatically isolates `COVERAGE_FILE` per shard and combines coverage reports when `--cov` (`pytest-cov`) is passed.
- Cancels sibling parallel shards (and skips the serial lane) on the first failure when `-x`, `--exitfirst`, or `--maxfail=1` is passed.
- Supports project defaults under `[tool.fast-pytest]` in `pyproject.toml` (`jobs`, `serial_patterns`, `cache_file`, `no_cache`, `junitxml`, `pytest`, `split_outliers`, `split_threshold`, `scheduler`).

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
# Run all tests in parallel (default: auto-tuned from timing cache; cold fallback: min(cores, 4) on Windows, min(cores, 8) on Linux/macOS)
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

Measured on Windows (Python 3.13 `.venv`, `fast-pytest` v0.2.0, all 1,000 tests passing, `--scheduler auto`):

| Runner | Wall Time | Speedup vs Sequential |
| --- | ---: | ---: |
| `pytest` (sequential, 1,000 tests) | 42.77s | 1.00x |
| `pytest-xdist -n 4` (`-m "not serial"` + `-m serial`) | 27.03s | 1.58x |
| `pytest-xdist -n 8` (`-m "not serial"` + `-m serial`) | 23.69s | 1.81x |
| `fast-pytest -j 4` (cold, auto → dynamic micro-batched) | 22.21s | 1.93x |
| `fast-pytest -j 4` (warm cache, auto → static) | 19.73s | 2.17x |
| `fast-pytest -j 8` (warm cache, auto → static) | 16.21s | 2.64x |
| `fast-pytest --changed` (`bizapp/polars_pipeline.py` edited) | 11.15s | 3.84x |
| `fast-pytest --changed` (`bizapp/rules.py` edited) | 3.19s | 13.41x |

Notice how `fast-pytest -j 4` beats both `pytest-xdist -n 4` (22.21s vs 27.03s) and even `pytest-xdist -n 8` (23.69s) on a **cold** cache via affinity-matched micro-batched dynamic workers. On a warm cache it switches automatically to balanced static LPT shards — cutting `-j 4` to 19.73s (2.17x) and `-j 8` down to 16.21s (2.64x, vs 23.69s for `pytest-xdist -n 8`) while handling `@pytest.mark.serial` automatically without a separate pass.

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
