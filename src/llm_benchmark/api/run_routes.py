"""Thin benchmark-run API routes."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import TypeAdapter, ValidationError

from llm_benchmark.application import BenchmarkApplicationService
from llm_benchmark.db.registry import RegistryRepositories
from llm_benchmark.run_artifacts import RunArtifactReader, TraceUnreadableError
from llm_benchmark.run_preflight import RunPreflightService
from llm_benchmark.run_resolution import RegisteredRunConfigResolver, RunConfigRequest

from .app_dependencies import (
    get_artifact_reader,
    get_benchmark_service,
    get_registry,
    get_run_config_resolver,
    get_run_preflight_service,
)
from .comparison_common import ComparisonErrorBody
from .run_comparison import RunComparison, build_run_comparison
from .run_views import RunDetail, build_run_detail
from .schemas import (
    RUN_LIST_DEFAULT_LIMIT,
    RUN_LIST_MAX_LIMIT,
    RunCreate,
    RunListItem,
    RunListPage,
    RunStatusName,
    RunTaskType,
    SampleResultResponse,
    results_route,
)
from .trace_schemas import (
    McqRunTrace,
    McqTraceEvent,
    RagRunTrace,
    RagTraceEvent,
    RunTrace,
    ToolRunTrace,
    ToolTraceEvent,
    TraceConflictBody,
)

TRACE_MAX_LIMIT = 1000
TRACE_DEFAULT_LIMIT = 500
_MCQ_EVENTS = TypeAdapter(list[McqTraceEvent])
_RAG_EVENTS = TypeAdapter(list[RagTraceEvent])
_TOOL_EVENTS = TypeAdapter(list[ToolTraceEvent])
_TRACES: dict[str, tuple[TypeAdapter, type]] = {
    "multiple_choice": (_MCQ_EVENTS, McqRunTrace),
    "rag": (_RAG_EVENTS, RagRunTrace),
    "tool_use": (_TOOL_EVENTS, ToolRunTrace),
}

router = APIRouter(prefix="/runs", tags=["runs"])


@router.post("", response_model=RunListItem, status_code=status.HTTP_201_CREATED)
def create_run(
    payload: RunCreate,
    registry: RegistryRepositories = Depends(get_registry),
    resolver: RegisteredRunConfigResolver = Depends(get_run_config_resolver),
    preflight: RunPreflightService = Depends(get_run_preflight_service),
    service: BenchmarkApplicationService = Depends(get_benchmark_service),
) -> RunListItem:
    resolved = resolver.resolve(
        RunConfigRequest(
            experiment_name=payload.experiment_name,
            model_id=payload.model_id,
            dataset_id=payload.dataset_id,
            seed=payload.seed,
            profile=payload.profile,
            sample_size=payload.sample_size,
            sample_ids=tuple(payload.sample_ids),
            category_filter=tuple(payload.category_filter),
        )
    )
    preflight_result = preflight.preflight(resolved.config)

    result = service.enqueue(
        endpoint_id=resolved.endpoint_id,
        model_id=resolved.model_id,
        dataset_id=resolved.dataset_id,
        config=resolved.config,
        selected_sample_count=preflight_result.selected_sample_count,
    )
    return RunListItem.from_record(registry.runs.get_detail(result.run.id))


@router.get("", response_model=RunListPage)
def list_runs(
    registry: RegistryRepositories = Depends(get_registry),
    limit: Annotated[
        int, Query(ge=1, le=RUN_LIST_MAX_LIMIT)
    ] = RUN_LIST_DEFAULT_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
    task_type: RunTaskType | None = None,
    status: RunStatusName | None = None,
    model_id: Annotated[int | None, Query(gt=0)] = None,
) -> RunListPage:
    """List runs newest first (created_at, then id, descending)."""
    page = registry.runs.list_page(
        limit=limit,
        offset=offset,
        task_type=task_type,
        status=status,
        model_id=model_id,
    )
    return RunListPage(
        items=[RunListItem.from_record(record) for record in page.items],
        total=page.total,
        limit=limit,
        offset=offset,
    )


# Declared before /{run_id} so "compare" is never read as a run id.
@router.get(
    "/compare",
    response_model=RunComparison,
    responses={
        404: {"description": "Unknown run (record_id)"},
        409: {"model": ComparisonErrorBody},
    },
)
def compare_runs(
    baseline: Annotated[int, Query(gt=0)],
    candidate: Annotated[int, Query(gt=0)],
    registry: RegistryRepositories = Depends(get_registry),
    reader: RunArtifactReader = Depends(get_artifact_reader),
) -> RunComparison:
    """Two completed runs of one task type side by side: comparability with
    reasons, varied settings, metrics with their own denominators (no
    combined score), a breakdown (RAG scenario type, MCQ category) and
    paired case outcomes, for MCQ, RAG and tool-use runs. A different task
    type or a run that is not completed answers 409; the same run twice
    answers 422 (code ``same_run``)."""
    return build_run_comparison(
        registry, reader, baseline_id=baseline, candidate_id=candidate
    )


@router.get("/{run_id}", response_model=RunDetail)
def get_run(
    run_id: int,
    registry: RegistryRepositories = Depends(get_registry),
    reader: RunArtifactReader = Depends(get_artifact_reader),
) -> RunDetail:
    """One run with its typed summary, a config view without URLs, paths or
    credential names, and environment and identity read from its artifacts."""
    return build_run_detail(registry.runs.get_detail(run_id), reader)


@router.get(
    "/{run_id}/trace",
    response_model=RunTrace,
    responses={
        404: {"description": "Unknown run (record_id) or no trace (trace_not_found)"},
        409: {"model": TraceConflictBody},
    },
)
def get_run_trace(
    run_id: int,
    registry: RegistryRepositories = Depends(get_registry),
    reader: RunArtifactReader = Depends(get_artifact_reader),
    limit: Annotated[int, Query(ge=1, le=TRACE_MAX_LIMIT)] = TRACE_DEFAULT_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
    sample_id: Annotated[str | None, Query(min_length=1, max_length=256)] = None,
) -> RunTrace:
    """Trace events (schema version 2) in recorded order. ``total`` counts the
    events left after the ``sample_id`` filter; paging applies after it."""
    record = registry.runs.get_detail(run_id)
    records = reader.read_trace_records(record.artifact_directory)
    task_type = record.task_type.value
    adapter, trace_cls = _TRACES[task_type]
    try:
        events = adapter.validate_python(records)
    except ValidationError:
        raise TraceUnreadableError("trace does not match its family") from None
    if sample_id is not None:
        events = [event for event in events if event.sample_id == sample_id]
    return trace_cls(
        task_type=task_type,
        schema_version=2,
        total=len(events),
        limit=limit,
        offset=offset,
        events=events[offset : offset + limit],
    )


@router.get("/{run_id}/results", response_model=list[SampleResultResponse])
def list_run_results(
    run_id: int,
    registry: RegistryRepositories = Depends(get_registry),
) -> list[SampleResultResponse]:
    task_type = registry.runs.get_by_id(run_id).task_type.value
    if task_type != "multiple_choice":
        family = "a RAG" if task_type == "rag" else "a tool-use"
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run is {family} run; use {results_route(task_type)}",
        )
    return [
        SampleResultResponse.from_record(record)
        for record in registry.samples.list_by_run_id(run_id)
    ]
