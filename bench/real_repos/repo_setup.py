"""Clone GitHub repositories, create isolated venvs, and install test dependencies."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

_GITHUB_URL_RE = re.compile(
    r"^(?:https?://github\.com/|git@github\.com:)([^/]+)/([^/@]+?)(?:\.git)?/?$"
)
_OWNER_REPO_RE = re.compile(r"^([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:@(.+))?$")
_COMMON_TEST_EXTRAS = ("test", "tests", "testing", "dev")
_COMMON_DEP_GROUPS = ("tests", "test", "testing", "core-tests", "dev")


@dataclass(frozen=True)
class RepoSpec:
    owner: str
    name: str
    clone_url: str
    ref: str | None = None

    @property
    def slug(self) -> str:
        return f"{self.owner}/{self.name}"

    @property
    def dir_name(self) -> str:
        safe_owner = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.owner)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.name)
        return f"{safe_owner}__{safe_name}"


def parse_repo_spec(raw: str, ref_override: str | None = None) -> RepoSpec:
    """Parse 'owner/repo', 'owner/repo@ref', or a GitHub URL into a RepoSpec."""
    text = raw.strip()
    if not text:
        raise ValueError("Repository specifier cannot be empty.")

    url_match = _GITHUB_URL_RE.match(text)
    if url_match:
        owner, name = url_match.group(1), url_match.group(2)
        return RepoSpec(
            owner=owner,
            name=name,
            clone_url=f"https://github.com/{owner}/{name}.git",
            ref=ref_override,
        )

    shorthand = _OWNER_REPO_RE.match(text)
    if shorthand:
        owner, name, embedded_ref = shorthand.groups()
        name = name.removesuffix(".git")
        return RepoSpec(
            owner=owner,
            name=name,
            clone_url=f"https://github.com/{owner}/{name}.git",
            ref=ref_override or embedded_ref,
        )

    raise ValueError(
        f"Unsupported repo format '{raw}'. Expected 'owner/repo', 'owner/repo@ref', or a GitHub URL."
    )


def _run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    timeout: float = 300.0,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n{detail}"
        )
    return proc


def clone_or_update_repo(
    spec: RepoSpec,
    work_dir: Path,
    *,
    update: bool = False,
) -> dict[str, Any]:
    """Clone `spec` into `work_dir/<owner>__<repo>` (or reuse an existing clone) and check out `spec.ref`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = work_dir / spec.dir_name
    if not (repo_dir / ".git").exists():
        legacy_dir = work_dir / spec.name
        if (legacy_dir / ".git").exists():
            origin = _run_cmd(
                ["git", "remote", "get-url", "origin"], cwd=legacy_dir, check=False
            ).stdout.strip()
            try:
                origin_spec = parse_repo_spec(origin)
            except ValueError:
                origin_spec = None
            if (
                origin_spec is not None
                and origin_spec.owner.lower() == spec.owner.lower()
                and origin_spec.name.lower() == spec.name.lower()
            ):
                repo_dir = legacy_dir
    cloned_fresh = False

    if not (repo_dir / ".git").exists():
        cloned_fresh = True
        clone_cmd = ["git", "clone", "--depth", "1"]
        if spec.ref and not _looks_like_sha(spec.ref):
            clone_cmd.extend(["--branch", spec.ref])
        clone_cmd.extend([spec.clone_url, str(repo_dir)])

        proc = _run_cmd(clone_cmd, check=False, timeout=300.0)
        if proc.returncode != 0:
            # Fallback to unshallow clone (needed when pinning a specific commit SHA).
            if repo_dir.exists():
                shutil.rmtree(repo_dir, ignore_errors=True)
            _run_cmd(["git", "clone", spec.clone_url, str(repo_dir)], timeout=600.0)
    elif update:
        _run_cmd(["git", "fetch", "--all", "--tags", "--prune"], cwd=repo_dir, timeout=300.0)

    if spec.ref:
        co = _run_cmd(["git", "checkout", spec.ref], cwd=repo_dir, check=False)
        if co.returncode != 0:
            _run_cmd(
                ["git", "fetch", "origin", spec.ref],
                cwd=repo_dir,
                check=False,
                timeout=300.0,
            )
            if _run_cmd(["git", "rev-parse", "--is-shallow-repository"], cwd=repo_dir, check=False).stdout.strip() == "true":
                _run_cmd(["git", "fetch", "--unshallow"], cwd=repo_dir, check=False, timeout=600.0)
            _run_cmd(["git", "checkout", spec.ref], cwd=repo_dir)
    elif update and not cloned_fresh:
        _run_cmd(["git", "pull", "--ff-only"], cwd=repo_dir, check=False, timeout=300.0)

    sha = _run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_dir).stdout.strip()
    short_sha = sha[:12]
    branch = _run_cmd(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_dir, check=False
    ).stdout.strip()
    status_out = _run_cmd(
        ["git", "status", "--porcelain"], cwd=repo_dir, check=False
    ).stdout.strip()

    return {
        "slug": spec.slug,
        "url": spec.clone_url,
        "requested_ref": spec.ref,
        "dir": str(repo_dir),
        "sha": sha,
        "short_sha": short_sha,
        "branch": branch,
        "dirty": bool(status_out),
        "cloned_fresh": cloned_fresh,
    }


def _looks_like_sha(ref: str) -> bool:
    return len(ref) >= 7 and len(ref) <= 40 and all(c in "0123456789abcdefABCDEF" for c in ref)


def venv_python_path(venv_dir: Path) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _load_pyproject(repo_dir: Path) -> dict[str, Any] | None:
    pyproject = repo_dir / "pyproject.toml"
    if not pyproject.is_file() or tomllib is None:
        return None
    try:
        return tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _detect_pyproject_extras(repo_dir: Path) -> list[str]:
    data = _load_pyproject(repo_dir)
    if not data:
        return []

    opt_deps = data.get("project", {}).get("optional-dependencies", {})
    if not isinstance(opt_deps, dict):
        return []

    found = [name for name in _COMMON_TEST_EXTRAS if name in opt_deps]
    # Prefer the most specific test extra over broad 'dev' if both exist.
    if found:
        return [found[0]]
    return []


def _detect_dependency_groups(repo_dir: Path) -> list[str]:
    data = _load_pyproject(repo_dir)
    if not data:
        return []

    dep_groups = data.get("dependency-groups", {})
    if not isinstance(dep_groups, dict):
        return []

    found = [name for name in _COMMON_DEP_GROUPS if name in dep_groups]
    # Prefer the most specific non-empty test group over broad 'dev'.
    for name in found:
        raw = dep_groups.get(name)
        if isinstance(raw, list) and raw:
            return [name]
    return []


def resolve_dependency_groups(
    pyproject_data: dict[str, Any],
    group_names: list[str],
) -> list[str]:
    """Resolve PEP 735 [dependency-groups] string specs, following include-group safely."""
    dep_groups = pyproject_data.get("dependency-groups", {})
    if not isinstance(dep_groups, dict):
        return []

    specs: list[str] = []
    seen_specs: set[str] = set()
    visited_groups: set[str] = set()

    def _visit(name: str) -> None:
        norm = name.strip().lower()
        if norm in visited_groups:
            return
        visited_groups.add(norm)
        # Match case-insensitively / hyphen-insensitively per PEP 735.
        actual_key = next(
            (k for k in dep_groups if k.strip().lower().replace("_", "-") == norm.replace("_", "-")),
            None,
        )
        if actual_key is None:
            return
        items = dep_groups.get(actual_key)
        if not isinstance(items, list):
            return
        for item in items:
            if isinstance(item, str):
                cleaned = item.strip()
                if cleaned and cleaned not in seen_specs:
                    seen_specs.add(cleaned)
                    specs.append(cleaned)
            elif isinstance(item, dict) and isinstance(item.get("include-group"), str):
                _visit(item["include-group"])

    for g in group_names:
        _visit(g)
    return specs


def _detect_requirement_files(repo_dir: Path) -> list[Path]:
    candidates: list[Path] = []
    for root in (repo_dir, repo_dir / "requirements"):
        if not root.is_dir():
            continue
        for entry in sorted(root.iterdir()):
            if not entry.is_file() or entry.suffix != ".txt":
                continue
            low = entry.name.lower()
            if any(tok in low for tok in ("test", "tests", "dev")):
                candidates.append(entry)
    return candidates


def _detect_python_tool_versions(venv_py: Path) -> dict[str, Any]:
    snippet = (
        "import importlib.metadata as m, json, platform\n"
        "def ver(name):\n"
        "    try: return m.version(name)\n"
        "    except m.PackageNotFoundError: return None\n"
        "plugins = {}\n"
        "try:\n"
        "    eps = m.entry_points(group='pytest11')\n"
        "    for ep in eps:\n"
        "        dist = getattr(ep, 'dist', None)\n"
        "        if dist is not None:\n"
        "            dname = dist.metadata.get('Name') or dist.name\n"
        "            if dname and dname not in plugins:\n"
        "                plugins[dname] = dist.version\n"
        "except Exception:\n"
        "    pass\n"
        "print(json.dumps({\n"
        "    'python': platform.python_version(),\n"
        "    'pytest': ver('pytest'),\n"
        "    'pytest_xdist': ver('pytest-xdist'),\n"
        "    'pytest_cov': ver('pytest-cov'),\n"
        "    'pytest_plugins': dict(sorted(plugins.items(), key=lambda kv: kv[0].lower())),\n"
        "}))\n"
    )
    proc = _run_cmd([str(venv_py), "-c", snippet], check=False, timeout=30.0)
    if proc.returncode != 0:
        return {
            "python": None,
            "pytest": None,
            "pytest_xdist": None,
            "pytest_cov": None,
            "pytest_plugins": {},
        }
    import json

    try:
        return json.loads(proc.stdout.strip())
    except ValueError:
        return {
            "python": None,
            "pytest": None,
            "pytest_xdist": None,
            "pytest_cov": None,
            "pytest_plugins": {},
        }


def ensure_venv(
    repo_dir: Path,
    *,
    python_version: str | None = None,
    extras: list[str] | None = None,
    dependency_groups: list[str] | None = None,
    requirements: list[str] | None = None,
    pip_packages: list[str] | None = None,
    with_xdist: bool = False,
    skip_install: bool = False,
    installer: str = "auto",
) -> dict[str, Any]:
    """Ensure `<repo>/.venv` exists and has project + pytest dependencies installed."""
    venv_dir = repo_dir / ".venv"
    venv_py = venv_python_path(venv_dir)

    use_uv = False
    if installer == "uv":
        use_uv = True
    elif installer == "auto":
        use_uv = shutil.which("uv") is not None

    # Run uv from a neutral cwd so repo-level `required-version` pins in
    # pyproject.toml don't block venv creation or dependency installation.
    uv_cwd = Path(tempfile.gettempdir())
    install_cwd = uv_cwd if use_uv else repo_dir

    if not venv_py.exists():
        if use_uv:
            cmd = ["uv", "venv"]
            if python_version:
                cmd.extend(["--python", python_version])
            cmd.append(str(venv_dir))
            _run_cmd(cmd, cwd=uv_cwd, timeout=180.0)
        else:
            py_exe = shutil.which(f"python{python_version}") if python_version else None
            _run_cmd(
                [py_exe or sys.executable, "-m", "venv", str(venv_dir)],
                cwd=repo_dir,
                timeout=180.0,
            )

    chosen_extras: list[str] = []
    chosen_dep_groups: list[str] = []
    install_steps: list[str] = []
    if not skip_install:
        def pip_install(args: list[str]) -> None:
            if use_uv:
                cmd = ["uv", "pip", "install", "--python", str(venv_py), *args]
            else:
                cmd = [str(venv_py), "-m", "pip", "install", *args]
            _run_cmd(cmd, cwd=install_cwd, timeout=600.0)
            install_steps.append(" ".join(args))

        pyproject_data = _load_pyproject(repo_dir)
        has_pkg_meta = (repo_dir / "pyproject.toml").is_file() or (repo_dir / "setup.py").is_file()
        req_paths: list[Path] = []
        if requirements:
            req_paths = [Path(r) if os.path.isabs(r) else repo_dir / r for r in requirements]
        else:
            req_paths = _detect_requirement_files(repo_dir)
            plain_req = repo_dir / "requirements.txt"
            if plain_req.is_file() and plain_req not in req_paths and not pip_packages:
                print(
                    f"warning: skipping root requirements.txt in {repo_dir.name}; "
                    "pass --requirements requirements.txt or --pip-package if tests require it",
                    file=sys.stderr,
                )

        chosen_extras = extras if extras is not None else _detect_pyproject_extras(repo_dir)
        chosen_dep_groups = (
            dependency_groups
            if dependency_groups is not None
            else _detect_dependency_groups(repo_dir)
        )
        if has_pkg_meta:
            pkg_root = str(repo_dir) if use_uv else "."
            target = f"{pkg_root}[{','.join(chosen_extras)}]" if chosen_extras else pkg_root
            pip_install(["-e", target])
        if chosen_dep_groups and pyproject_data is not None:
            group_specs = resolve_dependency_groups(pyproject_data, chosen_dep_groups)
            if group_specs:
                pip_install(group_specs)
        for req in req_paths:
            if req.is_file():
                pip_install(["-r", str(req)])
        if pip_packages:
            pip_install(list(pip_packages))

        # Always guarantee pytest (and optional xdist) are present.
        versions_now = _detect_python_tool_versions(venv_py)
        extra_pkgs: list[str] = []
        if not versions_now.get("pytest"):
            extra_pkgs.append("pytest")
        if with_xdist and not versions_now.get("pytest_xdist"):
            extra_pkgs.append("pytest-xdist")
        if extra_pkgs:
            pip_install(extra_pkgs)

    versions = _detect_python_tool_versions(venv_py)
    return {
        "venv_dir": str(venv_dir),
        "python_exe": str(venv_py),
        "installer": "uv" if use_uv else "pip",
        "detected_extras": chosen_extras,
        "detected_dep_groups": chosen_dep_groups,
        "install_steps": install_steps,
        "versions": versions,
    }
