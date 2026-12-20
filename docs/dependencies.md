# Dependency Policy

`fast-pytest` minimizes supply-chain and maintenance risk by avoiding runtime dependencies wherever practical and pinning everything used to build, test, and release the project.

## Rust Runtime Dependencies

- **Policy: zero third-party Rust crates.** `Cargo.toml` defines no `[dependencies]` or `[dev-dependencies]`; `Cargo.lock` contains only the `fast-pytest` package itself.
- Before adding any external crate, weigh whether the functionality can be implemented cleanly using Rust's standard library (or minimal audited OS FFI). Any proposal to add a crate requires explicit maintainer approval and security/license review.
- Release builds use `cargo build --release --locked` to guarantee lockfile integrity.

## Python Packaging & Test Dependencies

| Dependency | Purpose | Source / Constraint |
| --- | --- | --- |
| `maturin` | Builds Python wheels and source distributions (`bindings = "bin"`). | `pyproject.toml` (`maturin>=1.7,<2.0`) |
| `pytest` | Executed at runtime as an external subprocess and used by `tests/e2e_pytest.py`. | User environment / CI (`pip install --upgrade pytest`) |
| `pytest-cov` | Optional at runtime (`--cov` support); used by the coverage E2E test. | User environment / CI (`pip install --upgrade pytest-cov`) |

The published `fast-pytest` package has **no** runtime Python package dependencies in `pyproject.toml` beyond invoking the `pytest` already installed in the user's environment.

## CI/CD Actions

- Every third-party GitHub Action in `.github/workflows/` is pinned to a **full commit SHA** (with the release tag noted in an inline comment).
- Workflows default to `permissions: {}` and grant only the minimum per-job permissions needed (`contents: read` for checks/builds; `contents: write`, `id-token: write`, and `attestations: write` only on release publication).
- Actions workflows are checked with `zizmor` when modified.
- `actions/checkout` disables credential persistence (`persist-credentials: false`).

## Tracking & Updates

- **Dependabot** (`.github/dependabot.yml`) checks `github-actions` and `cargo` weekly for updates and security advisories.
- **OpenSSF Scorecard** (`.github/workflows/scorecard.yml`) runs weekly and on pushes to `main`, publishing results to GitHub Code Scanning.
- **PyPI Trusted Publishing** (OIDC) and **SLSA build provenance attestations** eliminate long-lived publishing credentials.
