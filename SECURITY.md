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

# Verify SLSA build provenance with GitHub CLI
gh attestation verify fast-pytest-<target>.tar.gz --owner xKony
```

### Verifying PyPI Distributions

PyPI wheels and source distributions published from GitHub Actions include PEP 740 provenance attestations viewable on [PyPI](https://pypi.org/project/fast-pytest/) and verifiable via the PyPI integrity API.
