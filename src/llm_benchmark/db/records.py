"""ORM-independent records returned by registry repositories."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

from .models import ProviderType, ReasoningPolicy, RunStatus, TaskType


class RepositoryRecord(BaseModel):
    model_config = ConfigDict(from_attributes=True, frozen=True)


class ProviderEndpointRecord(RepositoryRecord):
    id: int
    name: str
    provider_type: ProviderType
    base_url: str
    credential_env_var: str | None
    is_active: bool
    created_at: datetime
    updated_at: datetime


class ModelRecord(RepositoryRecord):
    id: int
    name: str
    model_identifier: str
    endpoint_id: int
    reasoning_policy: ReasoningPolicy
    capabilities_json: dict[str, Any]
    default_generation_config_json: dict[str, Any]
    metadata_json: dict[str, Any]
    is_active: bool
    created_at: datetime
    updated_at: datetime


class DatasetRecord(RepositoryRecord):
    id: int
    name: str
    source_type: str
    source_uri: str
    revision: str | None
    split: str
    task_type: str
    adapter_type: str
    license: str | None
    checksum: str | None
    metadata_json: dict[str, Any]
    is_active: bool
    created_at: datetime
    updated_at: datetime


class BenchmarkRunRecord(RepositoryRecord):
    id: int
    experiment_name: str
    task_type: TaskType = TaskType.MULTIPLE_CHOICE
    model_id: int
    dataset_id: int
    status: RunStatus
    resolved_config_json: dict[str, Any]
    config_hash: str
    seed: int | None
    sample_count: int
    summary_json: dict[str, Any] | None
    artifact_directory: str
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    error_type: str | None
    error_message: str | None


class RunListRecord(RepositoryRecord):
    """Compact run row for listings: no summary, error message or artifact path.

    ``resolved_config_json`` is kept so readers can extract display fields
    such as the prompt version; it is never returned to clients as is.
    """

    id: int
    experiment_name: str
    task_type: TaskType
    status: RunStatus
    model_id: int
    model_name: str
    model_identifier: str
    dataset_id: int
    dataset_name: str
    resolved_config_json: dict[str, Any]
    sample_count: int
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    error_type: str | None


class RunDetailRecord(RunListRecord):
    """One run with model and dataset names plus the heavier stored fields."""

    config_hash: str
    seed: int | None
    summary_json: dict[str, Any] | None
    artifact_directory: str


class RunListPageRecord(RepositoryRecord):
    items: tuple[RunListRecord, ...]
    total: int


class SampleResultCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str
    category: str | None = None
    correct_answer: str | None = None
    parsed_answer: str | None = None
    raw_response: str | None = None
    request_status: str
    parse_status: str
    evaluation_status: str
    is_correct: bool
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: float | None = None
    ttft_ms: float | None = None
    throughput_tokens_per_second: float | None = None
    error_type: str | None = None
    provider_error_message: str | None = None


class SampleResultRecord(SampleResultCreate):
    model_config = ConfigDict(from_attributes=True, frozen=True)

    id: int
    run_id: int


class RagCaseResultCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    query_id: str
    answerable: bool
    scenario_type: str | None = None
    status: str
    failure_code: str | None = None
    retrieved_chunk_ids: list[str]
    context_chunk_ids: list[str]
    raw_response: str | None = None
    finish_reason: str | None = None
    parsed_answer: dict[str, Any] | None = None
    evaluation: dict[str, Any] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    retrieval_latency_ms: float | None = None
    generation_latency_ms: float | None = None


class RagCaseResultRecord(RagCaseResultCreate):
    model_config = ConfigDict(from_attributes=True, frozen=True)

    id: int
    run_id: int


class ToolCaseResultCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    tool_necessity: str
    stop_reason: str
    completed: bool
    tool_sequence_match: bool
    arguments_match: bool | None
    final_answer_match: bool | None
    matched_trajectory_index: int | None
    accepted_trajectory_count: int
    trajectory_error: str | None
    requested_tool_call_count: int
    executed_tool_call_count: int
    successful_tool_call_count: int
    provider_turn_count: int
    provider_outcomes: list[dict[str, Any]]
    tool_outcomes: list[dict[str, Any]]
    provider_telemetry: list[dict[str, Any] | None]


class ToolCaseResultRecord(ToolCaseResultCreate):
    model_config = ConfigDict(from_attributes=True, frozen=True)

    id: int
    run_id: int
