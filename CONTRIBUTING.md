# Contributing

Thanks for your interest in `fast-pytest`!

## Project Governance

`fast-pytest` is currently maintained by a single maintainer (`@xKony`). Because there is no multi-person review team yet, changes go through pull requests to `main` gated by automated CI checks across Windows, Ubuntu, and macOS (plus GitHub Code Scanning and OpenSSF Scorecard).

## AI-Assisted / Agent Contributions

AI-assisted and coding-agent contributions are welcome. Whether a change was written by hand or with an agent, the same standards apply: keep changes focused, make sure you understand what you submit, and verify everything passes locally before opening a PR.

## Making a Change

1. Fork or branch off `dev` (or `main` for small fixes/docs).
2. Keep changes minimal and scoped to one issue or improvement.
3. Avoid adding third-party Rust dependencies — `fast-pytest` intentionally ships with zero external crates in `Cargo.lock`.
4. Do not open public issues for security vulnerabilities; see [SECURITY.md](SECURITY.md) instead.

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
- Use clear commit titles (Conventional Commits style, e.g. `fix(...)`, `perf(...)`, `docs(...)`, `ci(...)`).
