from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import __version__

GIT_REVISION_ENV_VAR = "LLM_BENCHMARK_GIT_REVISION"
_REVISION_PATTERN = re.compile(r"^[0-9a-f]{7,40}$")
_PACKAGE_DIRECTORY = Path(__file__).resolve().parent


def canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        process = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
            cwd=cwd,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return process.stdout.strip() if process.returncode == 0 else None


def code_origin(
    *,
    repository_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Best-effort code provenance; never raises and never invents a value.

    Precedence is git -> environment variable -> null. A live repository wins
    over the variable so a stale SHA left in a shell cannot be recorded as the
    real origin. ``git_dirty`` considers tracked files only.
    """
    root = _PACKAGE_DIRECTORY if repository_root is None else repository_root
    values = os.environ if environ is None else environ

    commit = _git(["rev-parse", "HEAD"], root)
    if commit is not None:
        status = _git(["status", "--porcelain", "--untracked-files=no"], root)
        return {
            "git_commit": commit,
            "git_dirty": bool(status) if status is not None else None,
            "git_commit_source": "git",
        }

    supplied = values.get(GIT_REVISION_ENV_VAR, "").strip().lower()
    if _REVISION_PATTERN.fullmatch(supplied):
        return {
            "git_commit": supplied,
            "git_dirty": None,
            "git_commit_source": "env",
        }

    return {"git_commit": None, "git_dirty": None, "git_commit_source": None}


def environment_snapshot(
    *,
    repository_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "python_version": sys.version,
        "python_implementation": platform.python_implementation(),
        "operating_system": platform.platform(),
        "project_version": __version__,
        **code_origin(repository_root=repository_root, environ=environ),
        "runtime_packages": _runtime_packages(),
        "pyproject_sha256": _file_hash(Path("pyproject.toml")),
    }


def _runtime_packages() -> list[str]:
    try:
        from importlib.metadata import distributions

        return sorted(
            f"{d.metadata['Name']}=={d.version}"
            for d in distributions()
            if d.metadata.get("Name")
        )
    except Exception:
        return []


def _file_hash(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    except OSError:
        return None
