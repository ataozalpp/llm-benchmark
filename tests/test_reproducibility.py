"""Best-effort code provenance recorded in environment.json."""

import shutil
import subprocess
from pathlib import Path

import pytest

from llm_benchmark import reproducibility
from llm_benchmark.reproducibility import (
    GIT_REVISION_ENV_VAR,
    code_origin,
    environment_snapshot,
)

requires_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")

# Identity and signing settings are passed explicitly so the fixture repository
# works in CI and on machines that sign commits by default.
GIT_TEST_OPTIONS = (
    "-c",
    "user.name=test",
    "-c",
    "user.email=test@example.com",
    "-c",
    "commit.gpgsign=false",
)
NULL_ORIGIN = {"git_commit": None, "git_dirty": None, "git_commit_source": None}
ENV_SHA = "a" * 40


def git(repository: Path, *args: str) -> str:
    process = subprocess.run(
        ["git", *GIT_TEST_OPTIONS, *args],
        cwd=repository,
        capture_output=True,
        text=True,
        check=True,
    )
    return process.stdout.strip()


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "--quiet")
    (root / "tracked.txt").write_text("one\n", encoding="utf-8")
    git(root, "add", "tracked.txt")
    git(root, "commit", "--quiet", "-m", "initial")
    return root


@pytest.fixture
def not_a_repository(tmp_path: Path) -> Path:
    root = tmp_path / "plain"
    root.mkdir()
    # Guard against tmp_path itself living inside some enclosing repository.
    if shutil.which("git") is not None:
        probe = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, check=False
        )
        if probe.returncode == 0:
            pytest.skip("temporary directory is inside a Git repository")
    return root


@requires_git
def test_clean_repository_records_head(repository):
    origin = code_origin(repository_root=repository, environ={})
    assert origin == {
        "git_commit": git(repository, "rev-parse", "HEAD"),
        "git_dirty": False,
        "git_commit_source": "git",
    }
    assert len(origin["git_commit"]) == 40


@requires_git
def test_modified_tracked_file_is_dirty(repository):
    (repository / "tracked.txt").write_text("two\n", encoding="utf-8")
    assert code_origin(repository_root=repository, environ={})["git_dirty"] is True


@requires_git
def test_untracked_file_is_not_dirty(repository):
    (repository / "untracked_module.py").write_text("x = 1\n", encoding="utf-8")
    assert code_origin(repository_root=repository, environ={})["git_dirty"] is False


@requires_git
def test_repository_wins_over_environment_variable(repository):
    origin = code_origin(
        repository_root=repository, environ={GIT_REVISION_ENV_VAR: ENV_SHA}
    )
    assert origin["git_commit"] == git(repository, "rev-parse", "HEAD")
    assert origin["git_commit_source"] == "git"


def test_not_a_repository_without_variable_is_null(not_a_repository):
    assert code_origin(repository_root=not_a_repository, environ={}) == NULL_ORIGIN


def test_missing_git_executable_is_null(monkeypatch, tmp_path):
    def missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(reproducibility.subprocess, "run", missing)
    assert code_origin(repository_root=tmp_path, environ={}) == NULL_ORIGIN


def test_git_timeout_is_null(monkeypatch, tmp_path):
    def slow(*args, **kwargs):
        raise subprocess.TimeoutExpired("git", 3)

    monkeypatch.setattr(reproducibility.subprocess, "run", slow)
    assert code_origin(repository_root=tmp_path, environ={}) == NULL_ORIGIN


def test_nonexistent_repository_root_is_null(tmp_path):
    missing = tmp_path / "does-not-exist"
    assert code_origin(repository_root=missing, environ={}) == NULL_ORIGIN


def test_variable_used_when_not_a_repository(not_a_repository):
    origin = code_origin(
        repository_root=not_a_repository,
        environ={GIT_REVISION_ENV_VAR: f"  {ENV_SHA.upper()}\n"},
    )
    assert origin == {
        "git_commit": ENV_SHA,
        "git_dirty": None,
        "git_commit_source": "env",
    }


def test_variable_used_when_git_is_missing(monkeypatch, tmp_path):
    def missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(reproducibility.subprocess, "run", missing)
    origin = code_origin(repository_root=tmp_path, environ={GIT_REVISION_ENV_VAR: "abc1234"})
    assert origin == {
        "git_commit": "abc1234",
        "git_dirty": None,
        "git_commit_source": "env",
    }


@pytest.mark.parametrize(
    "value",
    ["", "   ", "not-a-sha", "abc123", "g" * 40, "a" * 41, "abc1234; rm -rf /"],
)
def test_invalid_variable_is_null(not_a_repository, value):
    assert (
        code_origin(repository_root=not_a_repository, environ={GIT_REVISION_ENV_VAR: value})
        == NULL_ORIGIN
    )


def test_snapshot_keeps_existing_fields_and_adds_origin(not_a_repository):
    snapshot = environment_snapshot(
        repository_root=not_a_repository, environ={GIT_REVISION_ENV_VAR: ENV_SHA}
    )
    assert snapshot["git_commit"] == ENV_SHA
    assert snapshot["git_dirty"] is None
    assert snapshot["git_commit_source"] == "env"
    for key in (
        "python_version",
        "python_implementation",
        "operating_system",
        "project_version",
        "runtime_packages",
        "pyproject_sha256",
    ):
        assert key in snapshot


def test_unreadable_pyproject_does_not_raise(monkeypatch, tmp_path):
    def unreadable(self):
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "read_bytes", unreadable)
    snapshot = environment_snapshot(repository_root=tmp_path, environ={})
    assert snapshot["pyproject_sha256"] is None
