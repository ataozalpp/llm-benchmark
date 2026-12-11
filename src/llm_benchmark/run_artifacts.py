"""Read-only access to a run's artifact files under one output root.

The API reads only fixed file names from a run's artifact directory. The
directory recorded in the database is trusted only after containment checks:
it must resolve strictly inside the output root (never the root itself), and
each file must resolve, after following links, to a regular file directly in
that directory. Errors never carry paths, so callers can report them safely.

This module is framework-free: the API maps its errors to HTTP responses.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llm_benchmark.trace import TRACE_SCHEMA_VERSION

ENVIRONMENT_FILE = "environment.json"
MANIFEST_FILE = "manifest.json"
TRACE_FILE = "trace.jsonl"
ALLOWED_FILES = frozenset({ENVIRONMENT_FILE, MANIFEST_FILE, TRACE_FILE})

MAX_JSON_BYTES = 1024 * 1024
MAX_TRACE_BYTES = 16 * 1024 * 1024


class RunArtifactError(Exception):
    """Base class; messages never contain paths."""


class ArtifactPathRejectedError(RunArtifactError):
    """The recorded directory or a file in it escapes the output root."""


class ArtifactMissingError(RunArtifactError):
    """No run directory is recorded yet, or the file does not exist."""


class ArtifactTooLargeError(RunArtifactError):
    """The file exceeds the read limit for its kind."""


class ArtifactUnreadableError(RunArtifactError):
    """The file is not valid UTF-8 JSON of the expected shape."""


class TraceNotFoundError(RunArtifactError):
    """The run has no trace artifact."""


class TraceTooLargeError(RunArtifactError):
    """The trace exceeds MAX_TRACE_BYTES."""


class TraceUnreadableError(RunArtifactError):
    """A trace line is not a valid version-2 event of the run's family."""


class UnsupportedTraceSchemaError(RunArtifactError):
    """A trace line carries no schema_version or one other than version 2."""

    def __init__(self, found_version: int | None) -> None:
        super().__init__("trace schema version is unsupported")
        self.found_version = found_version


class RunArtifactReader:
    """Reads fixed artifact files of runs stored under ``root``."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    def run_directory(self, artifact_directory: str) -> Path | None:
        """Return the resolved run directory, or None when there is none yet.

        A queued run records the output root itself; a deleted directory is
        also reported as None. Raises ArtifactPathRejectedError when the
        recorded directory resolves outside the root.
        """
        root = self._root.resolve()
        directory = Path(artifact_directory).resolve()
        if directory == root:
            return None
        if not directory.is_relative_to(root):
            raise ArtifactPathRejectedError("artifact directory is outside the root")
        if not directory.is_dir():
            return None
        return directory

    def file(self, artifact_directory: str, name: str) -> Path:
        """Return the resolved path of one allowed file of a run."""
        if name not in ALLOWED_FILES:
            raise ValueError("artifact file name is not allowed")
        directory = self.run_directory(artifact_directory)
        if directory is None:
            raise ArtifactMissingError("run has no artifact directory")
        candidate = directory / name
        try:
            resolved = candidate.resolve(strict=True)
        except (FileNotFoundError, NotADirectoryError):
            raise ArtifactMissingError("artifact file does not exist") from None
        except (OSError, RuntimeError):
            raise ArtifactPathRejectedError("artifact file cannot be resolved") from None
        if resolved.parent != directory or not resolved.is_file():
            raise ArtifactPathRejectedError("artifact file escapes its directory")
        return resolved

    def read_json(self, artifact_directory: str, name: str) -> dict[str, Any]:
        """Read one JSON-object artifact (environment.json, manifest.json)."""
        if name == TRACE_FILE:
            raise ValueError("use read_trace_records for the trace")
        content = _read_bounded(self.file(artifact_directory, name), MAX_JSON_BYTES)
        try:
            value = json.loads(content.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise ArtifactUnreadableError("artifact file is not valid JSON") from None
        if not isinstance(value, dict):
            raise ArtifactUnreadableError("artifact file is not a JSON object")
        return value

    def read_trace_records(self, artifact_directory: str) -> list[dict[str, Any]]:
        """Return every trace line as a dict after the schema-version check.

        The whole file is checked: any line without ``schema_version`` 2 makes
        the trace unsupported, so a mixed or legacy trace is never served in
        part. Validation of the event payloads is left to the caller.
        """
        try:
            path = self.file(artifact_directory, TRACE_FILE)
        except ArtifactMissingError:
            raise TraceNotFoundError("run has no trace") from None
        try:
            content = _read_bounded(path, MAX_TRACE_BYTES)
        except ArtifactTooLargeError:
            raise TraceTooLargeError("trace exceeds the read limit") from None
        except ArtifactUnreadableError:
            raise TraceUnreadableError("trace cannot be read") from None
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            raise TraceUnreadableError("trace is not valid UTF-8") from None

        records: list[dict[str, Any]] = []
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                raise TraceUnreadableError("trace line is not valid JSON") from None
            if not isinstance(record, dict):
                raise TraceUnreadableError("trace line is not a JSON object")
            version = record.get("schema_version")
            if type(version) is not int or version != TRACE_SCHEMA_VERSION:
                raise UnsupportedTraceSchemaError(
                    version if type(version) is int else None
                )
            records.append(record)
        return records


def _read_bounded(path: Path, limit: int) -> bytes:
    try:
        if path.stat().st_size > limit:
            raise ArtifactTooLargeError("artifact file exceeds the read limit")
        with path.open("rb") as handle:
            content = handle.read(limit + 1)
    except OSError:
        raise ArtifactUnreadableError("artifact file cannot be read") from None
    if len(content) > limit:
        raise ArtifactTooLargeError("artifact file exceeds the read limit")
    return content
