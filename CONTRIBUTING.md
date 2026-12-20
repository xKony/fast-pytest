# Contributing

Thanks for your interest in `fast-pytest`!

## Project Governance

`fast-pytest` is currently maintained by a single maintainer (`@xKony`). Because there is no multi-person review team yet, changes go through pull requests gated by automated CI checks across Windows, Ubuntu, and macOS (plus GitHub Code Scanning and OpenSSF Scorecard).

Maintainer responsibilities:

- **PR review and merging**: review incoming changes, ensure tests and CI pass, and merge to `dev` / `main`.
- **Releases**: bump versions, maintain [CHANGELOG.md](CHANGELOG.md), tag releases, and verify GitHub Release attestations and PyPI Trusted Publishing.
- **Security triage**: monitor [Private Vulnerability Reporting](https://github.com/xKony/fast-pytest/security/advisories), acknowledge reports within 7 days, and coordinate fixes/advisories.
- **Dependency and CI maintenance**: review Dependabot PRs, OpenSSF Scorecard alerts, and workflow pinning.

## Reporting Bugs and Requesting Features

- For **non-security bugs, regressions, and feature requests**, open an issue on [GitHub Issues](https://github.com/xKony/fast-pytest/issues).
- For **security vulnerabilities**, do **not** open a public issue — follow [SECURITY.md](SECURITY.md) to submit a private report.

## AI-Assisted / Agent Contributions

AI-assisted and coding-agent contributions are welcome. Whether a change was written by hand or with an agent, the same standards apply: keep changes focused, make sure you understand what you submit, and verify everything passes locally before opening a PR.

## Making a Change

1. Fork or branch off `dev` (or `main` for small fixes/docs).
2. Keep changes minimal and scoped to one issue or improvement.
3. Avoid adding third-party Rust dependencies — `fast-pytest` intentionally ships with zero external crates in `Cargo.lock`.
4. Do not open public issues for security vulnerabilities; see [SECURITY.md](SECURITY.md) instead.

## Test Policy

New features and bug fixes should include tests covering the changed behavior:

- **Rust unit tests (`cargo test`)**: live alongside the implementation in `src/*.rs` and cover CLI parsing, config parsing, test discovery, import lexing, `--changed` graph traversal, cache serialization, planner/scheduler logic, JUnit/coverage helpers, and process-tree guards.
- **End-to-end integration tests (`python tests/e2e_pytest.py`)**: exercise the compiled release binary against real temporary repositories and `pytest` (parallel runs, serial lane, merged JUnit XML, `[tool.fast-pytest]`, `--changed`, exit code `5`, `-x` fail-fast, `--cov` isolation/combine, outlier splitting, dynamic warm workers, GUI lane isolation, and `[tool.pytest]`/`collect_ignore`/subtests).

CI (`.github/workflows/ci.yml`) runs formatting, Clippy, `cargo test`, `cargo build --release`, and `python tests/e2e_pytest.py` on Windows, Ubuntu, and macOS for every pull request and push to `main`.

## Verification Checklist

Run these checks before opening a pull request:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release
python tests/e2e_pytest.py
```

If you touch GitHub Actions workflows, also lint them with `zizmor`, keep actions pinned to full commit SHAs, and declare least-privilege `permissions`.

## Pull Requests

- Target `main` (or `dev` when coordinating larger changes).
- All required CI checks (`check (windows-latest)`, `check (ubuntu-latest)`, `check (macos-latest)`) must pass and the branch must be up to date before merging.
- Update [CHANGELOG.md](CHANGELOG.md) when adding user-visible features, fixes, or security changes.
- Use clear commit titles (Conventional Commits style, e.g. `fix(...)`, `perf(...)`, `docs(...)`, `ci(...)`).
