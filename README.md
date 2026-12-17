# fast-pytest

A zero-dependency Rust CLI that runs `pytest` in parallel using **import-affinity bucketing**, **duration-balanced bin packing**, a **serial lane** for shared-state tests, and **Git-aware `--changed` test selection**.

Built to solve why `pytest-xdist` often feels slow on Windows:
- `pytest-xdist` spawns N workers and makes **every worker collect the entire test suite** (re-importing heavy dependencies N times).
- `fast-pytest` discovers test files in Rust (~2 ms, zero Python imports), clusters files by `conftest.py` and third-party imports, balances shards by cached per-file durations, and spawns plain `pytest` processes that only import the modules needed by their own bucket.
- Tests that mutate shared files (like Excel workbooks, SQLite databases, or fixed ports) can opt into a dedicated **serial lane** via `@pytest.mark.serial` or `--serial-pattern`, preventing Windows file-lock collisions (`WinError 32`).

---

## Features

- **Zero external Rust dependencies** - compiles fast, tiny single binary.
- **Import-affinity + `conftest.py` clustering** - keeps heavy-import tests grouped so light unit-test workers stay fast and low-memory.
- **LPT duration bin packing** - records per-file timings from JUnit XML into `.fast-pytest-cache.json` and balances future runs so no straggler shard holds up the suite.
- **Serial lane for shared-state tests** - `@pytest.mark.serial` or `--serial-pattern "*excel*"` runs sequentially after parallel shards finish.
- **Per-shard isolation env vars** - every worker receives `PYTEST_SHARD_ID` and `PYTEST_SHARD_COUNT`.
- **Static import-graph `--changed` mode** - uses `git status` / `git diff` + static Python import scanning to run only affected tests during agent or human debug loops.
- **100% `pytest` plugin compatible** - delegates execution to plain `uv run pytest` / `pytest`.

---

## Build & Install

Requires Rust (`cargo`):

```powershell
cargo build --release
```

Binary output: `target/release/fast-pytest.exe` (or `target/release/fast-pytest` on macOS/Linux).

To install onto your `PATH`:

```powershell
cargo install --path .
```

---

## Usage

```powershell
# Run all tests in parallel (default: min(cores, 4) on Windows, min(cores, 8) on Linux/macOS)
fast-pytest

# Choose worker count explicitly
fast-pytest -j 4

# Preview planned shards and import affinities without running pytest
fast-pytest --dry-run

# Run only tests affected by uncommitted Git changes (fast debug loop)
fast-pytest --changed

# Run tests affected since main
fast-pytest --base main

# Force tests matching a glob into the serial lane
fast-pytest --serial-pattern "*excel*" --serial-pattern "tests/db/*"

# Pass extra flags directly to pytest after `--`
fast-pytest -j 4 -- -q --maxfail=1
```

---

## Benchmarks

Run the included synthetic benchmark suite (22 test files: 12 pure-unit, 8 heavy-import, 2 `@pytest.mark.serial` shared-file tests):

```powershell
powershell -ExecutionPolicy Bypass -File .\bench\run_bench.ps1 -Jobs 4
```

Measured on Windows (Python 3.15, 22 test files: 12 unit, 8 heavy-import, 2 `@pytest.mark.serial` shared-file tests):

| Runner | Wall Time | Speedup vs Sequential |
| --- | ---: | ---: |
| `pytest` (sequential) | 4.40s | 1.0x |
| `fast-pytest -j 4` (cold) | 2.59s | 1.7x |
| `fast-pytest -j 4` (warm cache) | 2.54s | 1.7x |
| `fast-pytest --changed` (1 module edited) | 1.50s | 2.9x |

*(Speedup scales much higher on larger real-world suites where sequential runs take 30-120s+.)*

---

## License

MIT - see [LICENSE](LICENSE).
