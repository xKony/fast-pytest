# Documentation

This directory contains reference documentation for `fast-pytest`.

## Contents

- [CLI & Configuration Reference](cli.md) — all flags, `[tool.fast-pytest]` keys, exit codes, and environment variables.
- [Building & Testing](building.md) — required Rust/Python toolchains, wheel builds, and local verification.
- [Architecture Overview](architecture.md) — end-to-end execution flow and source module map.
- [Dependency Policy](dependencies.md) — zero-dependency Rust policy, build/test packages, SHA-pinned CI actions, and Dependabot.

## Other Project Documents

- [README](../README.md) — installation, quick start, and benchmarks.
- [CHANGELOG](../CHANGELOG.md) — release notes following Keep a Changelog.
- [CONTRIBUTING](../CONTRIBUTING.md) — governance, test policy, defect reporting, and PR checklist.
- [SECURITY](../SECURITY.md) — supported versions, private vulnerability reporting, release verification, and security assessment.

## Security Usage Note

`fast-pytest` is a local CLI wrapper around `pytest`. Running `fast-pytest` against a repository executes that repository's `conftest.py`, pytest plugins, and test files with your current user permissions, just like running `pytest` directly. Only run it on repositories you trust, or execute it inside an isolated container/VM.

Verify downloaded release binaries and provenance attestations before running them — see [SECURITY.md](../SECURITY.md#verifying-github-release-binaries).
