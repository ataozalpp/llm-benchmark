"""Thin tool-use run API routes.

Runs are listed and polled through the shared ``/runs`` routes; tool case
results have their own shape and route. Only the built-in local toolset runs
over the API.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from llm_benchmark.db.registry import RegistryRepositories
from llm_benchmark.tool_use.application import ToolApplicationService
from llm_benchmark.tool_use.run_preflight import ToolRunPreflightService
from llm_benchmark.tool_use.run_resolution import (
    RegisteredToolRunConfigResolver,
    ToolRunRequest,
)

from .app_dependencies import (
    get_registry,
    get_tool_preflight_service,
    get_tool_run_resolver,
    get_tool_service,
)
from .schemas import RunListItem, ToolCaseResultResponse, ToolRunCreate, results_route

router = APIRouter(prefix="/tool-runs", tags=["tool-runs"])


@router.post(
    "",
    response_model=RunListItem,
    status_code=status.HTTP_201_CREATED,
    responses={
        422: {
            "description": (
                "Invalid settings (invalid_tool_run_request), the MCP runtime "
                "(mcp_runtime_unsupported) or limits (run_guardrail_violation)"
            )
        }
    },
)
def create_tool_run(
    payload: ToolRunCreate,
    registry: RegistryRepositories = Depends(get_registry),
    resolver: RegisteredToolRunConfigResolver = Depends(get_tool_run_resolver),
    preflight: ToolRunPreflightService = Depends(get_tool_preflight_service),
    service: ToolApplicationService = Depends(get_tool_service),
) -> RunListItem:
    resolved = resolver.resolve(
        ToolRunRequest(
            experiment_name=payload.experiment_name,
            model_id=payload.model_id,
            dataset_id=payload.dataset_id,
            max_wall_time_seconds=payload.max_wall_time_seconds,
            runtime=payload.runtime,
        )
    )
    result = preflight.preflight(resolved.config, resolved.dataset)
    run = service.enqueue(resolved, result.case_count).run
    return RunListItem.from_record(registry.runs.get_detail(run.id))


@router.get("/{run_id}/results", response_model=list[ToolCaseResultResponse])
def list_tool_run_results(
    run_id: int, registry: RegistryRepositories = Depends(get_registry)
) -> list[ToolCaseResultResponse]:
    """Case rows in execution order (insertion id ascending). A failed run
    returns the rows recorded before the failure."""
    task_type = registry.runs.get_by_id(run_id).task_type.value
    if task_type != "tool_use":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run is not a tool-use run; use {results_route(task_type)}",
        )
    return [
        ToolCaseResultResponse.from_record(record)
        for record in registry.tool_cases.list_by_run_id(run_id)
    ]
