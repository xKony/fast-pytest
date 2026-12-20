# Security Policy

## Supported Versions

Only the latest minor release receives security fixes.

| Version | Supported |
| --- | --- |
| `0.2.x` | Yes |
| `< 0.2.0` | No |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, use GitHub's **Private Vulnerability Reporting**:

- Go to the [Security Advisories](https://github.com/xKony/fast-pytest/security/advisories/new) page for this repository and submit a private report.

Include as much detail as possible (version, OS, Python/pytest version, reproduction steps, and potential impact). You can expect an initial acknowledgment within 7 days.

## Supply-Chain Security & Verifying Releases

`fast-pytest` is designed to keep its attack surface minimal:

- **Zero third-party Rust dependencies**: `Cargo.lock` contains only `fast-pytest` itself.
- **No stored PyPI tokens**: releases are published via [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/) (OIDC) with Sigstore / PEP 740 digital attestations.
- **Hardened CI/CD**: all GitHub Actions are pinned to full commit SHAs, workflows declare least-privilege `permissions` (`{}` by default), and updates are managed through Dependabot.
- **Automated scanning**: continuous checks run via OpenSSF Scorecard and GitHub Code Scanning.

### Verifying GitHub Release Binaries

Each release includes `SHA256SUMS.txt` and (starting with `v0.2.1`) GitHub Artifact Attestations (SLSA build provenance):

```bash
# Verify SHA-256 checksum
sha256sum -c SHA256SUMS.txt --ignore-missing

# Verify SLSA build provenance with GitHub CLI (pinning repo and release workflow)
gh attestation verify fast-pytest-<target>.tar.gz \
  --repo xKony/fast-pytest \
  --signer-workflow xKony/fast-pytest/.github/workflows/release.yml
```

### Verifying PyPI Distributions

PyPI wheels and source distributions published from GitHub Actions include PEP 740 provenance attestations viewable on [PyPI](https://pypi.org/project/fast-pytest/) and verifiable via the PyPI integrity API.

## Security Assessment & Trust Boundaries

`fast-pytest` is a local CLI orchestrator that invokes `pytest` as subprocesses on a repository chosen by the user. It does not run a network service, listen on sockets, or manage user credentials.

| Area | Risk / Trust Boundary | Mitigations |
| --- | --- | --- |
| **Test & plugin execution** | Running `fast-pytest` executes the target repository's `conftest.py`, plugins, and tests with the caller's privileges. | Same trust model as `pytest` itself; documented in [docs/README.md](docs/README.md#security-usage-note). Users should only run it on trusted repositories or inside a sandbox/container. |
| **Command invocation (`--pytest`, `git`)** | Arbitrary command execution via config/CLI flags, or Git flag injection via `--base`. | `pytest` and `git` are invoked directly via `std::process::Command` without a shell. `--base` rejects empty values, leading `-`, and control characters (`validate_base_ref` in `src/changed.rs`). Note that `[tool.fast-pytest] pytest` in a repo's `pyproject.toml` can specify which command to run — another reason to only run on trusted repos. |
| **Config & cache parsing** | Malformed or adversarial `pyproject.toml` / `.fast-pytest-cache.json` inputs causing panics, corruption, or unexpected behavior. | Pure-Rust bounded parsers with no `eval`/deserialization gadgets; unknown `[tool.fast-pytest]` keys emit warnings; UTF-8/surrogate and non-ASCII edge cases are unit-tested; timing cache writes use atomic temp-file-and-rename (`save_cache` in `src/cache.rs`). |
| **Temp dir, JUnit XML & coverage artifacts** | Local information disclosure or stale/colliding artifacts across parallel runs. | Each run allocates a unique RAII `TempDir` under the OS temp dir, created with mode `0o700` on Unix (`src/process.rs`), and removed on drop. Per-worker `COVERAGE_FILE` and JUnit XML shard files live inside this private temp dir; `merge_junit_xml` (`src/reports.rs`) wraps shard `<testsuite>` elements verbatim and aggregates numeric totals. |
| **`unsafe` OS FFI blocks** | Memory safety or undefined behavior in platform calls. | The Rust codebase has zero external crates and limits `unsafe` to small, self-contained OS FFI wrappers: signal handlers (`SetConsoleCtrlHandler` / `signal`+`raise`) and process-tree guards (Windows Job Object / Unix `kill(-pgid, SIGKILL)`) in `src/process.rs`, and console UTF-8/ANSI/width queries (`GetConsoleOutputCP`, `GetConsoleMode`/`SetConsoleMode`, `GetConsoleScreenBufferInfo`, `ioctl(TIOCGWINSZ)`) in `src/progress.rs`. |
| **Supply chain & CI/CD** | Compromised transitive dependencies or CI tokens. | Zero third-party Rust dependencies, SHA-pinned GitHub Actions, `permissions: {}` defaults, Dependabot, OpenSSF Scorecard, PyPI Trusted Publishing (OIDC), and SLSA build provenance attestations. |
