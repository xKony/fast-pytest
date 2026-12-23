# Architecture Overview

`fast-pytest` splits test discovery, import-affinity grouping, scheduling, and report aggregation into a fast Rust orchestrator so Python worker processes only start and import what their own shard needs.

## Execution Flow

```mermaid
flowchart LR
    CLI["CLI & Config (main.rs, cli.rs, pytest_config.rs)"] --> DISC["Discovery & Import Graph (discovery.rs, imports.rs, changed.rs)"]
    DISC --> GUI["GUI Guard (gui.rs)"]
    GUI --> PLAN["Planner & Cache (planner.rs, cache.rs)"]
    PLAN --> SCHED["Scheduler (scheduler.rs)"]
    SCHED --> RUN["Runner & Process Guard (runner.rs, process.rs)"]
    RUN --> WORK["Python Workers (_TimingPlugin in worker.rs)"]
    WORK --> REP["Reports & Progress (reports.rs, progress.rs)"]
    REP --> CACHE["Atomic Cache Save (cache.rs)"]
```

1. **CLI & configuration** (`src/main.rs`, `src/cli.rs`, `src/pytest_config.rs`): parses flags, loads `[tool.fast-pytest]` from `pyproject.toml`, reads `pytest` `testpaths`/`norecursedirs`, formats plan/shard summaries, and locates the `pytest` executable (`.venv` / `venv` / `VIRTUAL_ENV` / `uv run --no-sync pytest` / `PATH`).
2. **Discovery & change selection** (`src/discovery.rs`, `src/imports.rs`, `src/changed.rs`): scans test files in parallel in Rust without spawning Python, reads `conftest.py` / `collect_ignore`, lexes Python imports and propagates transitive third-party imports, and identifies `@pytest.mark.serial` and outlier-split eligibility. In `--changed` / `--base` mode, runs Git queries and traverses both the Python import graph and non-Python fixture references.
3. **GUI lane guard** (`src/gui.rs`): detects tests using live-display GUI toolkits when not running headless/offscreen and routes them to a dedicated `gui` lane.
4. **Planning & timing cache** (`src/planner.rs`, `src/cache.rs`): loads `.fast-pytest-cache.json` (file durations, test node timings, smoothed worker startup and per-library import costs), auto-tunes worker count when `-j` is omitted, optionally splits slow outlier files into node IDs, and builds overlap/IDF-weighted LPT buckets.
5. **Scheduling** (`src/scheduler.rs`): selects `dynamic` or `static` mode (in `auto` mode, uses dynamic guided micro-batching when cache coverage is cold/partial or skewed, and static pre-assigned shards when warm and balanced).
6. **Worker execution & process isolation** (`src/runner.rs`, `src/worker.rs`, `src/process.rs`): creates a unique private temporary directory (mode `0o700` on Unix) for embedded worker scripts, output capture, and per-shard reports. Spawns each worker inside a Windows Job Object or Unix process group so cancellation (`SIGINT`/`SIGTERM`/`Ctrl+C`) or fail-fast (`-x`) terminates the full process tree cleanly. Static and dynamic workers run an in-process `_TimingPlugin` to emit counts and durations without needing JUnit XML.
7. **Reports, progress & cache persistence** (`src/reports.rs`, `src/progress.rs`, `src/cache.rs`): displays live status on interactive TTYs, aggregates test counts, merges JUnit XML when `--junitxml` is requested, isolates and combines `COVERAGE_FILE` when `--cov` is passed, and atomically writes updated timings back to `.fast-pytest-cache.json` (unless `--no-cache` or partial-run flags are active).

## Source Module Map

Large modules use Rust 2021 submodule layout (`src/<module>.rs` + `src/<module>/*.rs`).

| Module | Responsibility |
| --- | --- |
| `src/main.rs` | Entry point, orchestration of discovery/planning/execution/reporting, config pinning, `pytest` detection, exit codes. |
| `src/cli.rs` | CLI argument parsing, validation, help/version output, path normalization, plan & shard formatting. |
| `src/json.rs` | Minimal zero-dependency flat JSON parser (`FlatJsonParser`) and string escaping (`push_json_string`). |
| `src/pytest_config.rs` | Parses `[tool.fast-pytest]`, pytest config (`pytest.ini`, `pyproject.toml`, `tox.ini`, `setup.cfg`), and pytest short flags (`cli`, `parsers`, `fast_pytest`). |
| `src/discovery.rs` | Parallel file walking, `conftest.py` / `collect_ignore`, marker detection, outlier-split safety (`paths`, `resolver`, `analysis`, `collect_ignore`, `conftest`). |
| `src/imports.rs` | Fast Python lexer for imports, stdlib filtering, transitive third-party import propagation (`lexer`, `stdlib`). |
| `src/changed.rs` | `--changed` / `--base` validation, concurrent Git inspection, import & data-file dependency graph (`git`, `graph_cache`, `data_matcher`). |
| `src/gui.rs` | Detects live-display GUI tests and routes them to the `gui` lane. |
| `src/cache.rs` | Timing cache loader/atomic writer, EMA startup & import-cost estimators, JUnit duration fallback, partial-run detection (`import_costs`, `junit`). |
| `src/planner.rs` | Worker auto-tuning, outlier splitting, IDF-weighted affinity clustering, LPT packing (`intern`, `packing`, `tuning`). |
| `src/scheduler.rs` | `auto`/`dynamic`/`static` selection and affinity-matched micro-batched `WorkQueue` (`queue`, `dispatch`, `scoring`). |
| `src/worker.rs` | Embedded `worker_script.py` (`_TimingPlugin`), Python launcher resolution, persistent warm worker protocol & dynamic pool (`command`, `protocol`, `warm`, `pool`). |
| `src/runner.rs` | Static, dynamic, GUI, and serial lane execution, fail-fast abort, pytest flag inspection, chunked execution (`orchestrate`, `pytest_args`, `shard`). |
| `src/reports.rs` | Test count parsing, JUnit XML merging, and embedded `coverage_finalize.py` / CLI `COVERAGE_FILE` combine with `fail_under` support (`counts`, `junit`, `coverage_config`, `coverage_finalize`, `coverage_cli`). |
| `src/process.rs` | Signal handler, OS process-tree guard, private RAII `TempDir`, adaptive `try_wait` backoff. |
| `src/progress.rs` | Flicker-free TTY progress indicator with ANSI/Unicode detection (`text`, `platform`). |
