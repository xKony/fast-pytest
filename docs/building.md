# Building & Testing

## Prerequisites

### Rust Binary

- **Rust toolchain** (stable; edition `2021`) with `cargo`, `rustfmt`, and `clippy` (via [rustup](https://rustup.rs/)).
- No third-party crates are required — `Cargo.lock` contains only `fast-pytest`.

### Python Wheels / Sdist (optional)

- **Python** `>= 3.8` (CI tests against Python `3.12`).
- **maturin** `>= 1.7, < 2.0` (`pyproject.toml` build backend, `bindings = "bin"`).

### Test Dependencies

- `pytest` (required for `tests/e2e_pytest.py`)
- `pytest-cov` (required for the coverage isolation & combine E2E check)

## Building the Rust Binary

Debug build:

```bash
cargo build
```

Release build (matches `Cargo.toml` release profile: LTO, single codegen unit, stripped binary):

```bash
cargo build --release --locked
```

Install locally via Cargo:

```bash
cargo install --path . --locked
```

The release binary is written to `target/release/fast-pytest` (or `target/release/fast-pytest.exe` on Windows).

## Building Python Wheels / Source Distribution

```bash
# Install build backend
python -m pip install "maturin>=1.7,<2.0"

# Build wheel for the current platform
maturin build --release --out dist

# Build source distribution
maturin sdist --out dist
```

## Running Verification Checks Locally

These match `.github/workflows/ci.yml`:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release
python -m pip install --upgrade pytest pytest-cov
python tests/e2e_pytest.py
```

If a Git-related test fails locally because global `commit.gpgsign = true` is configured on your machine, run with:

```powershell
# PowerShell
$env:GIT_CONFIG_GLOBAL = "NUL"
$env:GIT_CONFIG_NOSYSTEM = "1"
cargo test
```

```bash
# Bash
GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 cargo test
```

## Running Benchmarks (Optional)

- Synthetic 22-file suite: `bench/run_bench.ps1`
- 1,000-test Excel suite (Polars, Pandas, openpyxl): `bench/run_excel_bench.ps1`
- Real-world open-source repo suite: see [`bench/real_repos/README.md`](../bench/real_repos/README.md)

Both PowerShell runners call the shared `bench/bench_telemetry.py` helper (via
`bench/bench_common.ps1`) to report wall time, process-tree peak/average RAM,
total CPU time, average CPU utilization %, and an optional `-PerWorker`
breakdown. See [`bench/README.md`](../bench/README.md) for OS-specific notes
and limitations.
