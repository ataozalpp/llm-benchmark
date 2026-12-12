"""Bounded pre-submission checks for API tool-use runs.

A rejected preflight creates no run row, result row or artifact directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..dataset_storage import DatasetStorageError, LocalDatasetStorage
from ..db.records import DatasetRecord
from ..run_preflight import DatasetPreflightError, RunGuardrailViolationError
from .run_config import ToolRunConfig
from .suite_file import LoadedToolSuite, load_tool_suite_file


@dataclass(frozen=True)
class ToolRunGuardrailPolicy:
    max_cases: int = 100
    max_wall_time_seconds: float = 120
    max_provider_turns: int = 8
    max_tool_calls: int = 8

    def __post_init__(self) -> None:
        for name in (
            "max_cases",
            "max_wall_time_seconds",
            "max_provider_turns",
            "max_tool_calls",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class ToolPreflightResult:
    suite_path: Path
    case_count: int


class ToolRunPreflightService:
    def __init__(
        self, *, policy: ToolRunGuardrailPolicy, storage: LocalDatasetStorage
    ) -> None:
        self._policy = policy
        self._storage = storage

    def preflight(
        self, config: ToolRunConfig, dataset: DatasetRecord
    ) -> ToolPreflightResult:
        policy = self._policy
        if config.max_wall_time_seconds > policy.max_wall_time_seconds:
            raise RunGuardrailViolationError("Tool run exceeds API limits")

        suite_path, suite = self.load_suite(dataset)
        if len(suite.scenarios) > policy.max_cases:
            raise RunGuardrailViolationError("Tool suite exceeds API limits")
        for case in suite.scenarios:
            if (
                case.policy.max_provider_turns > policy.max_provider_turns
                or case.policy.max_tool_calls > policy.max_tool_calls
            ):
                raise RunGuardrailViolationError("Tool case policy exceeds API limits")
        return ToolPreflightResult(
            suite_path=suite_path, case_count=len(suite.scenarios)
        )

    def load_suite(self, dataset: DatasetRecord) -> tuple[Path, LoadedToolSuite]:
        try:
            path = self._storage.verify(dataset.source_uri, dataset.checksum)
            return path, load_tool_suite_file(path)
        except (DatasetStorageError, ValueError) as error:
            raise DatasetPreflightError("Tool suite is unavailable") from error
