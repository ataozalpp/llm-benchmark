"""Registered tool-use run lifecycle for the API and worker.

Mirrors RagApplicationService: short transactions for queueing, the claim,
each result row and the final status, with no database transaction open
while the provider and tools run. Unlike RAG and multiple-choice runs, case
rows are persisted one at a time as the suite runs, so a run that fails
part-way keeps the rows recorded before the failure (with no summary).

Only the built-in local toolset runs here; this module never imports MCP.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

from ..application import (
    ClaimedRunStateError,
    PersistedRunConfigError,
    RegistrationMismatchError,
)
from ..dataset_storage import LocalDatasetStorage
from ..db.models import RunStatus, TaskType
from ..db.records import (
    BenchmarkRunRecord,
    DatasetRecord,
    ModelRecord,
    ProviderEndpointRecord,
    ToolCaseResultCreate,
    ToolCaseResultRecord,
)
from ..reproducibility import canonical_hash
from .run_config import ToolRunConfig
from .run_resolution import ResolvedToolRun, validate_registrations
from .run_service import (
    ToolCaseRecordedCallback,
    ToolPipelineExecution,
    execute_tool_benchmark,
)
from .suite_file import LoadedToolSuite, load_tool_suite_file


class EndpointReader(Protocol):
    def get_by_id(self, endpoint_id: int) -> ProviderEndpointRecord: ...


class ModelReader(Protocol):
    def get_by_id(self, model_id: int) -> ModelRecord: ...


class DatasetReader(Protocol):
    def get_by_id(self, dataset_id: int) -> DatasetRecord: ...


class ToolCaseWriter(Protocol):
    def add(self, run_id: int, case: ToolCaseResultCreate) -> ToolCaseResultRecord: ...


class ToolExecutor(Protocol):
    def __call__(
        self,
        config: ToolRunConfig,
        *,
        suite: LoadedToolSuite | None = None,
        on_case_recorded: ToolCaseRecordedCallback | None = None,
        on_run_started: Callable[[Path], None] | None = None,
    ) -> ToolPipelineExecution: ...


class ToolServiceResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    run: BenchmarkRunRecord
    cases: tuple[ToolCaseResultRecord, ...] = ()
    summary: dict[str, object] | None = None


class ToolApplicationService:
    def __init__(
        self,
        *,
        endpoints: EndpointReader,
        models: ModelReader,
        datasets: DatasetReader,
        runs,
        tool_cases: ToolCaseWriter,
        storage: LocalDatasetStorage,
        executor: ToolExecutor = execute_tool_benchmark,
    ) -> None:
        self._endpoints = endpoints
        self._models = models
        self._datasets = datasets
        self._runs = runs
        self._tool_cases = tool_cases
        self._storage = storage
        self._executor = executor

    def enqueue(self, resolved: ResolvedToolRun, case_count: int) -> ToolServiceResult:
        if case_count <= 0:
            raise ValueError("case_count must be positive")
        resolved_config = resolved.config.model_dump(mode="json")
        run = self._runs.create_queued(
            experiment_name=resolved.experiment_name,
            model_id=resolved.model.id,
            dataset_id=resolved.dataset.id,
            resolved_config=resolved_config,
            config_hash=canonical_hash(resolved_config),
            seed=None,
            sample_count=case_count,
            artifact_directory=str(resolved.config.output_dir),
            task_type=TaskType.TOOL_USE,
        )
        return ToolServiceResult(run=run)

    def execute_claimed(self, run: BenchmarkRunRecord) -> ToolServiceResult:
        if run.status is not RunStatus.RUNNING:
            raise ClaimedRunStateError(
                "Claimed execution requires a running benchmark run"
            )
        if run.task_type is not TaskType.TOOL_USE:
            raise ClaimedRunStateError("Tool execution requires a tool-use run")

        run_dir: Path | None = None
        persisted: list[ToolCaseResultRecord] = []

        def run_started(directory: Path) -> None:
            nonlocal run_dir
            run_dir = directory

        def case_recorded(row: dict[str, object]) -> None:
            # One short transaction per case, after the row reached results.jsonl.
            persisted.append(self._tool_cases.add(run.id, _to_case(row)))

        try:
            try:
                config = ToolRunConfig.model_validate(run.resolved_config_json)
            except (TypeError, ValueError, ValidationError) as error:
                raise PersistedRunConfigError(
                    "Persisted run configuration is invalid"
                ) from error
            if canonical_hash(config.model_dump(mode="json")) != run.config_hash:
                raise PersistedRunConfigError(
                    "Persisted run configuration hash does not match"
                )
            if config.runtime != "local" or config.suite_path is None:
                raise PersistedRunConfigError(
                    "API tool runs use the local runtime and an uploaded suite"
                )

            model = self._models.get_by_id(run.model_id)
            endpoint = self._endpoints.get_by_id(model.endpoint_id)
            dataset = self._datasets.get_by_id(run.dataset_id)
            validate_registrations(endpoint, model, dataset)
            _validate_identity(config, endpoint, model, dataset)

            suite_path = self._storage.verify(dataset.source_uri, dataset.checksum)
            suite = load_tool_suite_file(suite_path)
            execution = self._executor(
                config,
                suite=suite,
                on_case_recorded=case_recorded,
                on_run_started=run_started,
            )
            run = self._runs.transition_status(
                run.id,
                "completed",
                summary=execution.summary,
                artifact_directory=str(execution.run_dir),
                sample_count=len(persisted),
            )
            return ToolServiceResult(
                run=run, cases=tuple(persisted), summary=execution.summary
            )
        except Exception as error:
            run = self._runs.transition_status(
                run.id,
                "failed",
                artifact_directory=(
                    str(run_dir) if run_dir is not None else run.artifact_directory
                ),
                error_type=type(error).__name__,
                error_message=str(error),
            )
            # Rows recorded before the failure stay; the run has no summary.
            return ToolServiceResult(run=run, cases=tuple(persisted))


def _validate_identity(
    config: ToolRunConfig,
    endpoint: ProviderEndpointRecord,
    model: ModelRecord,
    dataset: DatasetRecord,
) -> None:
    mismatches = []
    if config.suite_path != dataset.source_uri:
        mismatches.append("suite_path")
    if endpoint.provider_type.value == "mock":
        if config.provider != "synthetic":
            mismatches.append("provider")
    else:
        configured = config.model
        if config.provider != "openai_compatible" or configured is None:
            mismatches.append("provider")
        else:
            if configured.endpoint_alias != endpoint.name:
                mismatches.append("model.endpoint_alias")
            if configured.model_id != model.model_identifier:
                mismatches.append("model.model_id")
            if (configured.base_url or "").rstrip("/") != endpoint.base_url.rstrip("/"):
                mismatches.append("model.base_url")
    if mismatches:
        raise RegistrationMismatchError(
            "Configuration conflicts with selected registrations: "
            + ", ".join(mismatches)
        )


def _to_case(row: dict[str, object]) -> ToolCaseResultCreate:
    # The JSON round trip turns enums into their stored string values, so the
    # database row matches the results.jsonl row field for field.
    plain: dict[str, Any] = json.loads(json.dumps(row, allow_nan=False))
    return ToolCaseResultCreate(
        case_id=plain["case_id"],
        tool_necessity=plain["tool_necessity"],
        stop_reason=plain["stop_reason"],
        completed=plain["completed"],
        tool_sequence_match=plain["tool_sequence_match"],
        arguments_match=plain["arguments_match"],
        final_answer_match=plain["final_answer_match"],
        matched_trajectory_index=plain["matched_trajectory_index"],
        accepted_trajectory_count=plain["accepted_trajectory_count"],
        trajectory_error=plain["trajectory_error"],
        requested_tool_call_count=plain["requested_tool_call_count"],
        executed_tool_call_count=plain["executed_tool_call_count"],
        successful_tool_call_count=plain["successful_tool_call_count"],
        provider_turn_count=plain["provider_turn_count"],
        provider_outcomes=plain["provider_outcomes"],
        tool_outcomes=plain["tool_outcomes"],
        provider_telemetry=plain["provider_telemetry"],
    )
