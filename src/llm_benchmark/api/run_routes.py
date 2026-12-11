"""Thin benchmark-run API routes."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from llm_benchmark.application import BenchmarkApplicationService
from llm_benchmark.db.registry import RegistryRepositories
from llm_benchmark.run_preflight import RunPreflightService
from llm_benchmark.run_resolution import RegisteredRunConfigResolver, RunConfigRequest

from .app_dependencies import (
    get_benchmark_service,
    get_registry,
    get_run_config_resolver,
    get_run_preflight_service,
)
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
)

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


@router.get("/{run_id}", response_model=RunDetail)
def get_run(
    run_id: int, registry: RegistryRepositories = Depends(get_registry)
) -> RunDetail:
    """One run with its typed summary and a config view without URLs, paths or
    credential names."""
    return build_run_detail(registry.runs.get_detail(run_id))


@router.get("/{run_id}/results", response_model=list[SampleResultResponse])
def list_run_results(
    run_id: int,
    registry: RegistryRepositories = Depends(get_registry),
) -> list[SampleResultResponse]:
    if registry.runs.get_by_id(run_id).task_type.value != "multiple_choice":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Run is a RAG run; use /api/v1/rag-runs/{run_id}/results",
        )
    return [
        SampleResultResponse.from_record(record)
        for record in registry.samples.list_by_run_id(run_id)
    ]
