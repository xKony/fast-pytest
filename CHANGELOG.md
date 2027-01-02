# Changelog

All notable changes to `fast-pytest` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.1] - 2027-01-02

### Added
- Pre-warmed Python standby worker pool (`--pool` / `--pool-stop`) over authenticated loopback TCP that pre-imports `pytest` internals and core stdlib modules and syncs the caller environment per run (#184).
- Automatic native thread-pool capping (`--threads-per-worker` / `[tool.fast-pytest].threads_per_worker`: `auto`, `N`, or `off`) for `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `POLARS_MAX_THREADS`, and `LOKY_MAX_CPU_COUNT`, alongside fixture-aware splitting that keeps `module`/`class`-scoped fixture consumers grouped atomically (#76, #169).
- Selection provenance output for `-v --changed` (including `--dry-run`) showing changed files, full-run triggers, and the shortest dependency chain for each selected test (#177).
- Early cancellation of sibling shards on fatal pytest collection errors (`exit code 2`) (#189).
- Reusable multi-suite performance regression harness (`bench/perf_suite.py`), expanded real-repo profiles, and timeout diagnostics with faulthandler tracebacks and process-tree dumps (#183).

### Performance
- Streamed dynamic batches inside a single `pytest` session per worker, collapsed duplicate nodeid arguments into file-level collection with O(1) filtering, passed static shard targets via `--args-file`, and cached the embedded worker script as `.pyc` (#196).
- Added per-file collect-cost packing, recalibrated worker auto-tuning, cold duration cues (`test`/`parametrize` counts, skipping `TYPE_CHECKING` imports), `-k` pre-filtering, fast skipping of statically guaranteed `-m "not <marker>"` parametrized deselections, and high-cardinality split fan-out capping (#180, #186, #187, #190, #192, #194, #235, #236, #237).
- Added slow parametrized node splitting and fingerprinting while skipping cache writes for fast high-cardinality parametrized tests (#195).
- Eliminated redundant split clones/reads, reduced glob matching to O(n*m), and preserved the changed-graph cache across discovery runs (#222, #223, #226, #228, #229).

### Changed
- Updated CI/release automation so pushes to `main` with a new untagged version automatically create the `vX.Y.Z` tag, publish the GitHub Release, and publish to PyPI; refreshed v0.3.0 benchmark numbers and README GIF (#63, #65, #168).
- Documented dynamic LPT order-dependence caveats, `--static`, and `--pool` in `docs/cli.md` (#184, #185).

### Fixed
- Hardened standby pool daemon lifecycle and `worker_script.py` collection/streaming, synced Win32 standard handles after `dup2`, and retired errored dynamic workers instead of reusing broken sessions (#198, #199, #200, #201, #202, #203, #204, #205, #214, #238).
- Preserved complete parametrized test sets across split shards and drift, retained timings from exit-1 shards without fail-fast, recorded fingerprinted timings for config `addopts` filters, attributed collinear import costs symmetrically, and excluded local test packages from import-cost attribution (#170, #179, #181, #190, #193).
- Hardened CLI flag parsing, coverage/stream cleanup, static shard collection ordering, transitive GUI/Tkinter/`pytest-qt` detection, `--changed` directory-ignore/`conftest.py` guards, and planner/cache/discovery/lexer edge cases (#171, #176, #178, #206, #207, #208, #209, #210, #211, #212, #216, #217, #218, #219, #220, #221, #224, #227).
- Fixed real-repo benchmark dependency setup, non-UTF-8 output and POSIX process-tree handling, cache key counting, and missing `pytest-cov` guards in E2E tests (#191, #197, #213, #215).

### Security
- No security vulnerabilities fixed in this release.

## [0.3.0] - 2026-12-23

### Added
- Process-tree peak/average memory and CPU usage metrics in benchmark scripts (`bench/run_bench.ps1`, `bench/run_excel_bench.ps1`, shared `bench/bench_telemetry.py`) (#64).

### Changed
- Extracted the embedded worker and coverage finalizer Python scripts into standalone `src/worker_script.py` and `src/coverage_finalize.py` files included via `include_str!`, added Python compile checks to CI, and deduplicated the flat JSON map parser (#80).

### Fixed
- Pinned pytest's root config selection on worker invocations (`-c <root config>`), and isolated explicit worker targets from nested or ancestor configs when no root config exists, preventing rootdir/classname drift such as nested `tests/pytest.ini` overriding the root config.
- Isolated coverage and JUnit flags across config `addopts`, `PYTEST_ADDOPTS`, embedded `--pytest` arguments, and forwarded arguments; honored pytest-cov `--no-cov-on-fail`, `--cov-precision`, markdown reports, and configured data files; fixed coverage no-tests exit behavior, deselect-all `--cov-fail-under`, and dynamic `--cov-append` data handling (#77, #125, #153, #154, #155, #156).
- Made JUnit XML scanning/merging XML-aware (CDATA, comments, quoted `>`), XML-unescaped durations and attributes, prevented test-printed summary lines from being parsed as pytest summaries, and retained aborted shard counts, JUnit suites, and coverage files (#147, #157, #158, #159).
- Fixed conftest `collect_ignore` mutations/shadowing, conditional/glob ignores, ancestor conftest GUI imports, fixture scope detection, GUI toolkit detection (`gi`), aliased serial markers, split analyzer default test names, relative import resolution, and positional pytest node IDs (#79, #115, #122, #126, #128, #132, #136, #137, #139, #143).
- Honored forwarded `-c` custom configs when pre-creating pytest cache directories and avoided stray `.pytest_cache` creation (#165).
- Honored forwarded `--rootdir` overrides when pre-creating pytest cache directories so concurrent workers do not race on `pytest-cache-files-*` under a relocated rootdir.
- Pinned macOS CI and release jobs to the `macos-15` runner label so jobs schedule reliably instead of staying queued/cancelled on `macos-latest`.
- Skipped ignore filtering for explicit pytest targets, removed redundant `-u` worker flags, memoized `_split_nodeid`, clamped progress units, used display-width/ANSI-sanitized progress rendering, streamed dynamic worker results, bounded leaked-pipe drains, and hardened Windows Job Object attachment against races (#74, #152, #160, #161, #162, #163, #164).
- Added deterministic changed module precedence, parallelized local-module resolution, cached the changed import graph, optimized data-file matching and planner/scheduler hot paths, and fixed single-unit planner auto-tuning (#108, #140, #141, #142, #148, #149, #150, #151).
- Labeled non-GUI files folded into the GUI lane separately from detected GUI files in the plan summary (`1 gui lane (K gui + M non-gui file(s))`) and details (`gui lane (K gui + M non-gui file(s)):` with `(folded non-gui)` markers), instead of reporting all folded files as `gui` (#107).
- Restricted GUI-lane folding to fully cached non-GUI test sets so uncached files keep parallel execution and outlier-splitting eligibility instead of being serialized behind the GUI lane on optimistic cold estimates (#146).
- Collected partial-run, inspection, and fail-fast flags from `--pytest` arguments, configured `addopts` (including `-o addopts=...` overrides), and `PYTEST_ADDOPTS` before deciding timing-cache updates and fail-fast behavior, so partial runs no longer overwrite or prune cached timings (#144).
- Treated pytest inspection/reporting flags (`--help`/`-h`, `--version`/`-V`, `--fixtures`/`--funcargs`, `--fixtures-per-test`, `--markers`, `--cache-show`) as non-executing runs so they do not mutate timing cache entries (#145).
- Rejected missing option values when the next token looks like another option (e.g. `--serial-pattern --dry-run`), instead of swallowing it; inline `--flag=value` forms still accept leading-dash values (#114).
- Rejected empty or whitespace-only `--pytest` program tokens during CLI parsing while preserving empty later arguments such as `python -c ""` (#117).
- Reported `missing value for --junitxml` for forwarded `--junitxml`/`--junit-xml` arguments with missing, empty, or option-like values during CLI parsing instead of silently dropping them (#118).
- Returned a clean CLI error instead of panicking on non-Unicode command-line arguments by parsing `env::args_os()` (#119).
- Wrote an empty merged JUnit XML report (`tests="0"`) when discovery finds no tests (including clean `--changed` runs) so stale reports are overwritten, while skipping report writes on `--dry-run` (#113).
- Resolved positional `PATHS` and CLI path options relative to the invocation working directory (matching `pytest`), keeping configuration paths root-relative (#116).
- Terminated the full process tree on benchmark timeouts so sleeping grandchildren cannot hang a step past `--timeout` (#120).
- Normalized xpassed counts before comparing stdout summaries against JUnit XML in benchmark parity checks, eliminating false `STDOUT_SUMMARY_MISMATCH` reports (#121).
- Included `--cache-file`, scheduler, serial patterns, and forwarded pytest arguments in benchmark dry-run commands so dry-run reports match measured runs (#124).

### Security
- No security vulnerabilities fixed in this release.

## [0.2.6] - 2026-12-22

### Fixed
- Matched pytest's default `norecursedirs` (`*.egg`, `.*`, `_darcs`, `build`, `CVS`, `dist`, `node_modules`, `venv`, `{arch}`) during discovery and `--changed`, skipping leftover hidden directories such as `.worktrees/` and `.claude/worktrees/` unless explicitly targeted (#105).
- Honored CLI `-o norecursedirs=...` / `--override-ini=norecursedirs=...` overrides (including empty clearing overrides) and allowed configured `norecursedirs` to replace defaults, matching pytest (#105).

### Security
- No security vulnerabilities fixed in this release.

## [0.2.5] - 2026-12-21

### Performance
- Eliminated `O(K^2)` batch candidate rescans and linear seed scans in `WorkQueue` by grouping identical affinity metadata, indexing duration-ordered group heads with exact upper-bound cutoffs, and maintaining a reusable per-batch max-heap (8x–385x faster queue draining on 2k–10k unit suites in release benchmarks) (#97).
- Indexed changed data-file matching and fused Phase 1 metadata in `--changed` mode to avoid `O(py_files * changed_data_files)` scanning and redundant Phase 2 re-reads (#98).

### Fixed
- Preserved non-UTF-8 stdout/stderr output from dynamic workers and warm serial lanes instead of silently dropping it (#89).
- Guarded the timing cache against `--setup-only`, `--setup-plan`, `--sw-reset`, and `--stepwise-reset` flags (#90).
- Fixed cold-duration calibration so ubiquitous-import batches are not misclassified as import-bearing (#91).
- Supported non-ASCII Unicode Python test and class identifiers during splitting and JUnit fallback (#92).
- Filtered `conftest.py` `collect_ignore` entries so the auto scheduler does not stay stuck in dynamic mode (#93).
- Resolved parent `python.exe` for Windows `Scripts/pytest.exe` layouts in `resolve_python_worker_cmd` (#94).
- Isolated Git config in `collect_git_changed_files_should_diff_against_valid_base_ref` test (#95).
- Pre-created `.pytest_cache` before spawning concurrent workers to avoid `pytest-cache-files-*` races (#104).

### Security
- No security vulnerabilities fixed in this release.

## [0.2.4] - 2026-12-20

### Added
- Live terminal progress indicator (`src/progress.rs`) shown on interactive TTYs during parallel runs (#88).
- Process-tree CPU time and peak RAM tracking in the benchmark runner.
- Documentation set in `docs/` covering CLI & config reference, building & testing, architecture, and dependency policy (#100).
- Top-level `CHANGELOG.md` and synced GitHub Release notes for `v0.1.0`–`v0.2.4` (#99).

### Changed
- Updated `CONTRIBUTING.md` with maintainer roles, GitHub Issues reporting link, and test policy covering unit and E2E suites (#101).
- Linked `docs/`, `CONTRIBUTING.md`, `CHANGELOG.md`, and GitHub Issues from `README.md` (#100, #101).

### Fixed
- Eliminated terminal cursor flicker and frame tearing in the progress indicator.

### Performance
- Cached directory listings and miss probes in `LocalModuleResolver` during discovery.
- Interned packing metadata, hoisted IDF weights, and shared `affinity_imports` in the planner (#96, #75).

### Security
- Pinned `--repo` and `--signer-workflow` in `gh attestation verify` commands in `SECURITY.md` and `README.md` (#102).
- Added a trust-boundary and security assessment table to `SECURITY.md` (#102).
- Added `.env`, `.env.*`, `*.pem`, and `*.key` to `.gitignore` as defense in depth (#102).
- No security vulnerabilities fixed in this release.

## [0.2.3] - 2026-12-20

### Added
- Reusable real-repo benchmark orchestrator (`bench/real_repos`) with per-test parity, cache, and telemetry checks.

### Fixed
- Added support for `[tool.pytest]` configuration tables in `pyproject.toml`, `collect_ignore` in `conftest.py`, pytest 9 subtests, and binary worker file descriptors (#83, #84, #85, #86).

### Security
- No security vulnerabilities fixed in this release.

## [0.2.2] - 2026-12-20

### Fixed
- Fixed import-cost regression and isolated heavy import families across planner and scheduler (#68, #69).
- Propagated file read errors in `--changed` mode instead of silently dropping files (#78).
- Honored configured `fail_under` in coverage reports and aborted the dynamic pool on GUI lane errors (#72, #73).
- Decoded UTF-16 surrogates in cache/worker JSON and handled bundled short flags (#58, #59).
- Isolated live-display GUI tests in a dedicated concurrent `gui` lane.
- Extended Windows job-object grandchild PID wait timeout in tests (#66).

### Performance
- Indexed `WorkQueue`, credited warm imports, and calibrated cold duration estimates (#71).
- Reused a warm shard worker for the serial lane in static mode (#67).
- Prevented tail batch shredding and reduced redundant I/O and walks in `--changed` and resolver (#49, #50, #53, #70).
- Reduced hot-path allocations, optimized queue/cache scaling, and tightened Clippy lints with coverage cancellation (#42, #44, #56, #57, #60, #61).

### Security
- No security vulnerabilities fixed in this release.

## [0.2.1] - 2026-12-19

### Performance
- Modeled per-library import and collection costs across planner, scheduler, and timing cache.
- Reused the in-process `_TimingPlugin` in static shards to collect counts and timings without JUnit XML overhead (#31).
- Propagated transitive third-party imports for import-affinity grouping (#41).
- Parallelized file reads and unified Python lexing across discovery and `--changed` (#32).

### Fixed
- Terminated child process trees (Job Object on Windows, process group on Unix) on cancel or abort (#43).
- Fixed split IDF weights, cutoff, and gain gate in planner and scheduler.

### Security
- Hardened GitHub Actions workflows with full commit SHA pinning and least-privilege `permissions: {}` defaults.
- Added OpenSSF Scorecard workflow, Dependabot configuration, and `SECURITY.md` / `CONTRIBUTING.md` policies.
- No CVEs were reported for prior releases; process-tree termination on abort (#43) prevents orphaned subprocesses.

## [0.2.0] - 2026-12-18

### Added
- Dynamic work-stealing scheduler with persistent warm Python workers (#15) and guided micro-batching with `--scheduler auto` (default), `--scheduler dynamic|static`, `--dynamic`, and `--static` (#27).
- Outlier file splitting into individual pytest node IDs with `--no-split` and `--split-threshold` (#13).
- Auto-tuning for default worker count from cached timings and startup overhead.
- Expanded `--dry-run` output for dynamic scheduling and static fallback reasons (#23).

### Changed
- Upgraded GitHub Actions to Node 24-compatible versions.
- Extracted `process` module, `RunContext`, and `RunAccumulator` helpers (#22).

### Performance
- Weighted import affinity with IDF (#29).
- Interned `WorkQueue` affinity metadata with `swap_remove`, optimized batch compatibility checks, and prevented tail starvation (#24, #36).
- Combined and rendered coverage reports in a single Python process (#35).
- Ran `git rev-parse`, `git status`, and `git diff` concurrently in `--changed` mode (#34).
- Used adaptive backoff for child `try_wait` polling (#33).

### Fixed
- Separated worker startup from static shard overhead (#30).
- Guarded outlier splitting against scoped ancestor `conftest.py` files (#40).
- Prevented dropped workers and shard over-packing (#28).
- Aborted sibling workers on first worker error (#37) and preserved completed units from aborted dynamic workers (#19).
- Detected `--deselect`, `--ignore`, `--ignore-glob`, and `--stepwise` flags to skip partial cache updates (#39).
- Preserved Python interpreter for `uv run python -m pytest` (#38).
- Chunked coverage combine and reused per-worker `COVERAGE_FILE` (#18).
- Kept `sys.stdout`/`sys.stderr` open across persistent worker units (#17).
- Avoided UTF-8 char-boundary panics on non-ASCII inputs (#16) and supported single-line JSON in the timing cache parser (#20).
- Warned on unknown `[tool.fast-pytest]` keys and decoded TOML string escapes (#25).

### Security
- Validated `--base` refs in `--changed` mode to prevent Git flag injection and reject control characters (#21).
- Restricted temporary run directories to mode `0o700` on Unix (#26).
- No CVEs were reported for prior releases.

## [0.1.0] - 2026-12-17

### Added
- Initial release of `fast-pytest`, a zero-dependency Rust CLI for parallel `pytest` execution.
- Rust static test discovery honoring `testpaths` and `norecursedirs` across `pytest.ini`, `pyproject.toml`, `tox.ini`, and `setup.cfg`.
- Overlap-aware Longest Processing Time (LPT) sharding grouped by nearest `conftest.py` and third-party imports.
- Atomic `.fast-pytest-cache.json` timing cache with filtering/failure guards.
- `@pytest.mark.serial` and `--serial-pattern` dedicated serial lane.
- `--changed` and `--base <REF>` selection tracing Python imports and non-Python fixture/reference files (`.xlsx`, `.csv`, `.json`, etc.).
- Merged `--junitxml` reports, `COVERAGE_FILE` isolation/combining, `-x` / `--exitfirst` / `--maxfail=1` cross-shard cancellation, and clean handling of exit code `5`.
- PyPI packaging via `maturin`, GitHub Releases workflow, and `--version` / `--flag=value` CLI support.
- Real-world repo, synthetic, and 1,000-test Excel benchmark suites.

### Security
- Initial release; no security vulnerabilities fixed in this release.

[Unreleased]: https://github.com/xKony/fast-pytest/compare/v0.3.1...HEAD
[0.3.1]: https://github.com/xKony/fast-pytest/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/xKony/fast-pytest/compare/v0.2.6...v0.3.0
[0.2.6]: https://github.com/xKony/fast-pytest/compare/v0.2.5...v0.2.6
[0.2.5]: https://github.com/xKony/fast-pytest/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/xKony/fast-pytest/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/xKony/fast-pytest/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/xKony/fast-pytest/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/xKony/fast-pytest/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/xKony/fast-pytest/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/xKony/fast-pytest/releases/tag/v0.1.0
