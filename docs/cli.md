# CLI & Configuration Reference

## Usage

```text
fast-pytest [OPTIONS] [PATHS...] [-- <PYTEST_ARGS>...]
```

Options accept both `--flag value` and `--flag=value` forms. `-j` also accepts `-jN` and `-j=N`. When an option requires a value and the next token starts with `-` (for example `--serial-pattern --dry-run`), `fast-pytest` reports `missing value for <flag>` instead of consuming the next option; pass values that legitimately begin with `-` using the `--flag=value` form. Arguments after `--` are forwarded verbatim to every `pytest` worker invocation (except `--junitxml` and `--cov*` flags handled by `fast-pytest` for merging/isolation).

### Path Resolution

- Positional `PATHS`, `--root`, `--cache-file`, and `--junitxml`/`--junit-xml` passed on the command line resolve relative to the invocation current working directory (matching `pytest`).
- Paths in configuration (`[tool.fast-pytest]` `cache_file` / `junitxml` and pytest's `testpaths`) resolve relative to `--root`.
- A forwarded `--junitxml` passed after `--` must have a non-empty value and resolve relative to `--root`; a missing, empty, or option-like value fails CLI parsing with `missing value for --junitxml`.

## Options

| Flag | Default | Description |
| --- | --- | --- |
| `-j, --jobs <N>` | Auto-tuned from cache (cold fallback: `min(cores, clamp(cores // 2, 4, 8))` on Windows, `min(cores, 8)` on Unix) | Number of parallel `pytest` workers (must be `>= 1`). |
| `--root <DIR>` | Current directory | Project root directory used for discovery, config loading, and Git commands. |
| `--changed` | `false` | Only run test files affected by uncommitted Git changes (Python imports + non-Python fixtures). |
| `--base <REF>` | None | Implies `--changed`; also include changes since `<REF>...HEAD`. Leading `-` and control characters are rejected. |
| `--serial-pattern <PAT>` | None | Glob pattern for tests that must run sequentially in the serial lane (repeatable). |
| `--pytest <CMD>` | Auto-detected | Override the `pytest` command (e.g. `"python -m pytest"` or `"uv run pytest"`). |
| `--cache-file <PATH>` | `<root>/.fast-pytest-cache.json` | Path to the timing cache JSON file. |
| `--no-cache` | `false` | Disable reading and writing the timing cache. |
| `--no-split` | `false` | Disable splitting slow outlier files into individual pytest node IDs. |
| `--split-threshold <F>` | `1.25` | Outlier multiplier over target shard time to trigger file splitting (must be finite and `>= 1.0`). |
| `--scheduler <MODE>` | `auto` | Parallel scheduling mode: `auto` (defaults to streaming `dynamic` when cold, partial (`<80%`), skewed (`>1.25x` LPT imbalance or `>1.50x` heavy-import spread), or single-unit-per-shard heuristics prefer it; `static` when warm and balanced), `dynamic`, or `static`. |
| `--static` | — | Alias for `--scheduler static` (pre-assigned LPT shards; executes targets in pytest's lexicographical directory/node order within each shard on both cold and warm runs). |
| `--dynamic` | — | Alias for `--scheduler dynamic` (persistent warm workers with guided micro-batching). |
| `--threads-per-worker <VAL>` | `auto` | Cap unset native thread-pool env vars (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `POLARS_MAX_THREADS`, `LOKY_MAX_CPU_COUNT`) per worker: `auto` (`max(1, cores // workers)` when running `> 1` concurrent workers), a fixed integer `>= 1`, or `off` to disable. |
| `--pool` | `false` | Acquire pristine pre-warmed standby Python workers (parked right after `import pytest` with zero user code imported) from a background daemon. Each worker executes one run and exits while replacements warm in the background. On acquisition, the caller's environment snapshot (set, overridden, and unset vars) is synced into the worker; interpreter-startup vars (`VIRTUAL_ENV`, `PYTHONPATH`, `PYTHONHASHSEED`, `PYTHONOPTIMIZE`, `PYTHONNOUSERSITE`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD`) key separate pools. Falls back to direct spawning when explicit file targets are passed. |
| `--pool-stop` | `false` | Stop the background standby pool for this project and exit. |
| `--junitxml <PATH>`, `--junit-xml <PATH>` | None | Write a merged JUnit XML report across all shards. Also detected when passed after `--`. |
| `--dry-run` | `false` | Print planned shards/work queue and exit without running `pytest`. Use with `--static` to inspect static alphabetical shard ordering when diagnosing order-dependent suites. |
| `-v, --verbose` | `false` | Show full worker stdout/stderr even for passing shards, plus plan details. With `--changed` (including `--dry-run`), also print the detected changed files and, for each selected test, its selection reason and shortest dependency chain (e.g. `import: pkg/window.py -> tests/test_export.py`). |
| `-V, --version` | — | Print version information and exit. |
| `-h, --help` | — | Print help message and exit. |

### `pytest` Command Auto-Detection

When `--pytest` (or `pytest` in `[tool.fast-pytest]`) is not set, `fast-pytest` checks in order:

1. `<root>/.venv` or `<root>/venv` (`Scripts/pytest.exe` on Windows, `bin/pytest` on Unix)
2. Active `VIRTUAL_ENV` environment variable
3. `uv run --no-sync pytest` if `<root>/uv.lock` exists and `uv` is on `PATH`
4. `pytest` on `PATH`

### Order-Dependent Suites & Dynamic LPT Scheduling

In `auto` mode, cold, partial, and skewed runs use streaming `dynamic` scheduling with Longest Processing Time (LPT) ordering. Suites with latent cross-file global-state mutation (for example, a test that mutates module-level state without restoring it, as seen in `Textualize/rich` where `tests/test_table.py` mutates `rich.box.ASCII.__dict__`) can pass under sequential `pytest` or alphabetical cold `--static` shards and still fail when dynamic LPT dispatches the mutating file before the reader on the same worker.

If a suite fails intermittently or differently under `dynamic` / cold `auto` than under sequential `pytest`, pass `--static` (or set `scheduler = "static"` in `[tool.fast-pytest]`) to keep pre-assigned shards. `--static` always executes targets in pytest's lexicographical directory/node order within each shard on both cold and warm runs, while LPT/affinity determines *shard assignment* on warm runs (so cross-file ordering bugs can still surface if shard assignment changes). Fix the shared-state mutation or isolate affected tests with `@pytest.mark.serial` / `--serial-pattern` for long-term determinism.

### Forwarded Flags with Special Handling

- `--junitxml <PATH>`: per-shard XML files are written in the private temp directory and merged into `<PATH>`. When discovery finds no test files (including `--changed` with no affected tests), an empty merged JUnit XML report (`tests="0"`) is still written to the configured output path so stale reports are replaced; `--dry-run` never writes reports. A missing, empty, or option-like forwarded value is rejected with `missing value for --junitxml`.
- `--cov`: `COVERAGE_FILE` is isolated per shard/worker and combined into a single coverage report at the end (honoring `fail_under`).
- `-x`, `--exitfirst`, `--maxfail=1`: cancels sibling parallel workers and skips the serial lane on the first failure.
- Partial-run filters (`-k`, `-m`, `--deselect`, `--ignore`, `--ignore-glob`, `--stepwise`): disable timing cache updates so filtered runs do not skew cached durations.

## Configuration (`pyproject.toml`)

Project defaults can be set under `[tool.fast-pytest]` in `<root>/pyproject.toml`. CLI flags always take precedence over config file values (except `serial_patterns`, which are appended). Hyphenated aliases (e.g. `no-cache`) are accepted where listed.

| Key | Alias | Type | Default | Description |
| --- | --- | --- | --- | --- |
| `jobs` | — | integer (`>= 1`) | auto-tuned | Default `-j` worker count. |
| `serial_patterns` | `serial-patterns` | string or array of strings | `[]` | Glob patterns forced into the serial lane. |
| `cache_file` | `cache-file` | string | `.fast-pytest-cache.json` | Timing cache path (relative to `--root`). |
| `no_cache` | `no-cache` | boolean | `false` | Disable reading/writing the timing cache. |
| `junitxml` | `junit-xml` | string | none | Output path for merged JUnit XML (relative to `--root`). |
| `pytest` | — | string | auto-detected | Override `pytest` command. |
| `split_outliers` | `split-outliers` | boolean | `true` | Enable/disable splitting slow outlier files. |
| `split_threshold` | `split-threshold` | float (`>= 1.0`) | `1.25` | Outlier multiplier over target shard time. |
| `scheduler` | — | string (`"auto"`, `"dynamic"`, `"static"`) | `"auto"` | Default parallel scheduling mode. |
| `threads_per_worker` | `threads-per-worker` | string or integer (`>= 1`) | `"auto"` | Cap unset native thread-pool env vars per worker (`"auto"`, integer `>= 1`, or `"off"`). |

Unknown keys emit a non-fatal warning to stderr so configs stay forward-compatible across versions.

Example:

```toml
[tool.fast-pytest]
jobs = 4
scheduler = "auto"
serial_patterns = ["tests/db/*", "*excel*"]
split_threshold = 1.5
```

`fast-pytest` also reads `testpaths`, `norecursedirs`, and `python_files` from pytest's standard config files in pytest precedence order: `pytest.toml`, `.pytest.toml`, `pytest.ini`, `.pytest.ini`, `pyproject.toml` (`[tool.pytest]` and `[tool.pytest.ini_options]`), `tox.ini`, and `setup.cfg` (`[tool:pytest]`). The first existing config file pytest would load wins, even if it only contains options `fast-pytest` does not parse. Forwarded `-c`/`--config-file` selects an explicit config file, and `-o`/`--override-ini` overrides (including `testpaths`, `norecursedirs`, `python_files`, and `cache_dir`) apply on top. When `norecursedirs` is unset, `fast-pytest` applies pytest's defaults (`*.egg`, `.*`, `_darcs`, `build`, `CVS`, `dist`, `node_modules`, `venv`, `{arch}`), skipping hidden directories such as `.claude/worktrees/` and `.worktrees/` unless explicitly targeted. Pattern matching follows pytest's `fnmatch_ex` semantics (character classes and path patterns relative to the root; case-insensitive on Windows). Override `norecursedirs` per run using pytest's standard `-o norecursedirs=...` or `--override-ini=norecursedirs=...` flag after `--` (e.g. `fast-pytest -- -o "norecursedirs=.* worktrees build dist"`).

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | All collected tests passed, `--dry-run` / `--help` / `--version` succeeded, or `--changed` found no affected test files. |
| `1` | One or more test failures or `pytest`/worker errors occurred. |
| `2` | CLI/configuration/runtime error reported by `fast-pytest` before completing a test run. |
| `5` | No tests were collected (matches `pytest`'s exit code `5`), including when every shard deselected all tests via `-k`/`-m`. |
| `130` | Interrupted by `SIGINT`/`SIGTERM`/`Ctrl+C`. |

## Environment Variables

### Set by `fast-pytest` on every worker

| Variable | Value |
| --- | --- |
| `PYTEST_SHARD_ID` | Zero-based shard/worker index (or `serial` / `gui` lane identifier as assigned by the runner). |
| `PYTEST_SHARD_COUNT` | Total number of parallel workers configured for the run. |
| `COVERAGE_FILE` | Unique per-worker coverage data path inside the temp directory (set only when `--cov` is passed). |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `POLARS_MAX_THREADS`, `LOKY_MAX_CPU_COUNT` | Set only when unset/empty in the inherited environment, according to `--threads-per-worker` (default `auto`: `max(1, cores // workers)` when running `> 1` concurrent workers). |

### Read by `fast-pytest`

- `VIRTUAL_ENV`: checked for an activated virtual environment's `pytest` binary.
- `PATH`: used when resolving `uv` and `pytest`.
- `WT_SESSION`, `TERM`, `LC_ALL`, `LC_CTYPE`, `LANG`: used by the TTY progress indicator to detect ANSI/Unicode support.
- `DISPLAY`, `WAYLAND_DISPLAY`, `QT_QPA_PLATFORM`: inspected by the GUI guard to detect headless/offscreen execution before isolating live-display GUI tests.
