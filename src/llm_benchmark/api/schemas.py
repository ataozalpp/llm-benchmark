"""Strict request and response contracts for registry routes."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from llm_benchmark.db.records import (
    DatasetRecord,
    ModelRecord,
    ProviderEndpointRecord,
    RagCaseResultRecord,
    RunListRecord,
    SampleResultRecord,
    ToolCaseResultRecord,
)
from llm_benchmark.db.schemas import ModelCapabilities
from llm_benchmark.rag.prompts import PROMPTS

_ENV_VAR_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]*$"
_SENSITIVE_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "bearer_token",
    "bearertoken",
    "credential",
    "credentials",
    "password",
    "secret",
    "secret_value",
    "token",
}


class StrictSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TimestampedResponse(StrictSchema):
    created_at: datetime
    updated_at: datetime

    @field_validator("created_at", "updated_at", mode="after")
    @classmethod
    def normalize_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class EndpointCreate(StrictSchema):
    name: str = Field(min_length=1, max_length=255)
    provider_type: Literal["mock", "openai_compatible", "lm_studio_native"]
    base_url: str = Field(min_length=1, max_length=2048)
    credential_env_var: str | None = Field(
        default=None, pattern=_ENV_VAR_PATTERN, max_length=255
    )

    @model_validator(mode="after")
    def validate_url(self) -> "EndpointCreate":
        if self.provider_type != "mock" and not self.base_url.startswith(
            ("http://", "https://")
        ):
            raise ValueError("non-mock endpoint base_url must use http or https")
        return self


class EndpointPatch(StrictSchema):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    provider_type: Literal["mock", "openai_compatible", "lm_studio_native"] | None = (
        None
    )
    base_url: str | None = Field(default=None, min_length=1, max_length=2048)
    credential_env_var: str | None = Field(
        default=None, pattern=_ENV_VAR_PATTERN, max_length=255
    )

    @model_validator(mode="after")
    def validate_patch(self) -> "EndpointPatch":
        _require_nonempty_patch(self)
        _reject_explicit_nulls(self, {"name", "provider_type", "base_url"})
        return self


class EndpointResponse(TimestampedResponse):
    id: int
    name: str
    provider_type: Literal["mock", "openai_compatible", "lm_studio_native"]
    base_url: str
    credential_env_var: str | None
    is_active: bool

    @classmethod
    def from_record(cls, record: ProviderEndpointRecord) -> "EndpointResponse":
        return cls.model_validate(record.model_dump(mode="python"))


class ModelCreate(StrictSchema):
    name: str = Field(min_length=1, max_length=255)
    model_identifier: str = Field(min_length=1, max_length=512)
    endpoint_id: int = Field(gt=0)
    reasoning_policy: Literal["unsupported", "toggle", "always_on", "provider_managed"]
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)
    default_generation_config: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def reject_secrets(self) -> "ModelCreate":
        _reject_sensitive_mapping(self.default_generation_config)
        _reject_sensitive_mapping(self.metadata)
        return self


class ModelPatch(StrictSchema):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    reasoning_policy: (
        Literal["unsupported", "toggle", "always_on", "provider_managed"] | None
    ) = None
    capabilities: ModelCapabilities | None = None
    default_generation_config: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_patch(self) -> "ModelPatch":
        _require_nonempty_patch(self)
        _reject_explicit_nulls(
            self,
            {
                "name",
                "reasoning_policy",
                "capabilities",
                "default_generation_config",
                "metadata",
            },
        )
        if self.default_generation_config is not None:
            _reject_sensitive_mapping(self.default_generation_config)
        if self.metadata is not None:
            _reject_sensitive_mapping(self.metadata)
        return self


class ModelResponse(TimestampedResponse):
    id: int
    name: str
    model_identifier: str
    endpoint_id: int
    reasoning_policy: Literal["unsupported", "toggle", "always_on", "provider_managed"]
    capabilities: ModelCapabilities
    default_generation_config: dict[str, Any]
    metadata: dict[str, Any]
    is_active: bool

    @field_serializer("capabilities")
    def serialize_capabilities(self, value: ModelCapabilities) -> dict[str, Any]:
        return value.model_dump(exclude_none=True)

    @classmethod
    def from_record(cls, record: ModelRecord) -> "ModelResponse":
        return cls(
            id=record.id,
            name=record.name,
            model_identifier=record.model_identifier,
            endpoint_id=record.endpoint_id,
            reasoning_policy=record.reasoning_policy.value,
            capabilities=ModelCapabilities.model_validate(record.capabilities_json),
            default_generation_config=record.default_generation_config_json,
            metadata=record.metadata_json,
            is_active=record.is_active,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )


class DatasetUploadForm(StrictSchema):
    name: str = Field(min_length=1, max_length=255)
    file_format: Literal["csv", "jsonl", "rag_json", "tool_json"]
    split: str = Field(
        default="test",
        min_length=1,
        max_length=128,
    )
    revision: str | None = Field(
        default=None,
        max_length=255,
    )
    license: str | None = Field(
        default=None,
        max_length=255,
    )

    @field_validator("name", "split")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("value must not be blank")
        return normalized


class DatasetCreate(StrictSchema):
    name: str = Field(min_length=1, max_length=255)
    source_type: str = Field(min_length=1, max_length=64)
    source_uri: str = Field(min_length=1, max_length=2048)
    revision: str | None = Field(default=None, max_length=255)
    split: str = Field(min_length=1, max_length=128)
    task_type: str = Field(min_length=1, max_length=128)
    adapter_type: str = Field(min_length=1, max_length=255)
    license: str | None = Field(default=None, max_length=255)
    checksum: str | None = Field(default=None, max_length=255)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def reject_secrets(self) -> "DatasetCreate":
        _reject_sensitive_mapping(self.metadata)
        return self


class DatasetPatch(StrictSchema):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    license: str | None = Field(default=None, max_length=255)
    checksum: str | None = Field(default=None, max_length=255)
    metadata: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_patch(self) -> "DatasetPatch":
        _require_nonempty_patch(self)
        _reject_explicit_nulls(self, {"name", "metadata"})
        if self.metadata is not None:
            _reject_sensitive_mapping(self.metadata)
        return self


class DatasetResponse(TimestampedResponse):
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
    metadata: dict[str, Any]
    is_active: bool

    @classmethod
    def from_record(cls, record: DatasetRecord) -> "DatasetResponse":
        return cls(
            id=record.id,
            name=record.name,
            source_type=record.source_type,
            source_uri=record.source_uri,
            revision=record.revision,
            split=record.split,
            task_type=record.task_type,
            adapter_type=record.adapter_type,
            license=record.license,
            checksum=record.checksum,
            metadata=record.metadata_json,
            is_active=record.is_active,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )


class RunCreate(StrictSchema):
    experiment_name: str = Field(min_length=1, max_length=255)
    model_id: int = Field(gt=0)
    dataset_id: int = Field(gt=0)
    seed: int = 42
    profile: Literal["smoke", "poc", "full"] = "smoke"
    sample_size: int | None = Field(default=None, gt=0)
    sample_ids: list[str] = Field(default_factory=list)
    category_filter: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_sampling(self) -> "RunCreate":
        if len(self.sample_ids) != len(set(self.sample_ids)):
            raise ValueError("sample_ids must be unique")
        if (
            self.sample_ids
            and self.sample_size is not None
            and len(self.sample_ids) != self.sample_size
        ):
            raise ValueError("sample_size must equal the number of sample_ids")
        return self


RunTaskType = Literal["multiple_choice", "rag", "tool_use"]
RunStatusName = Literal["queued", "running", "completed", "failed", "cancelled"]
RetrieverName = Literal["keyword", "bm25", "dense", "hybrid"]

_RESULTS_ROUTES: dict[str, str] = {
    "multiple_choice": "/api/v1/runs/{run_id}/results",
    "rag": "/api/v1/rag-runs/{run_id}/results",
    "tool_use": "/api/v1/tool-runs/{run_id}/results",
}


def results_route(task_type: str) -> str:
    """The results route that serves runs of ``task_type``."""
    return _RESULTS_ROUTES[task_type]


RUN_LIST_MAX_LIMIT = 100
RUN_LIST_DEFAULT_LIMIT = 50


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class RunModelRef(StrictSchema):
    id: int
    name: str
    model_identifier: str


class RunDatasetRef(StrictSchema):
    id: int
    name: str


class RunListItem(StrictSchema):
    """Compact run row: no summary, config, error message or artifact path."""

    id: int
    experiment_name: str
    task_type: RunTaskType
    status: RunStatusName
    model: RunModelRef
    dataset: RunDatasetRef
    prompt_version: str | None
    retriever: RetrieverName | None = Field(
        description="RAG retriever; null for multiple-choice and tool-use runs."
    )
    k: int | None = Field(
        description="RAG retrieval depth; null for multiple-choice and tool-use runs."
    )
    case_count: int = Field(
        description=(
            "Selected case count while queued or running; persisted result count "
            "once completed."
        )
    )
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None = Field(
        description="Time the run reached completed, failed or cancelled."
    )
    error_type: str | None

    @field_validator("created_at", "started_at", "finished_at", mode="after")
    @classmethod
    def normalize_optional_utc(cls, value: datetime | None) -> datetime | None:
        return _utc(value)

    @classmethod
    def from_record(cls, record: RunListRecord) -> "RunListItem":
        task_type = record.task_type.value
        display = _run_display_fields(task_type, record.resolved_config_json)
        return cls(
            id=record.id,
            experiment_name=record.experiment_name,
            task_type=task_type,
            status=record.status.value,
            model=RunModelRef(
                id=record.model_id,
                name=record.model_name,
                model_identifier=record.model_identifier,
            ),
            dataset=RunDatasetRef(id=record.dataset_id, name=record.dataset_name),
            case_count=record.sample_count,
            created_at=record.created_at,
            started_at=record.started_at,
            finished_at=record.completed_at,
            error_type=record.error_type,
            **display,
        )


class RunListPage(StrictSchema):
    items: list[RunListItem]
    total: int = Field(description="Runs matching the filters, independent of paging.")
    limit: int
    offset: int


def _run_display_fields(
    task_type: str, config: dict[str, Any]
) -> dict[str, Any]:
    """Pick display fields from a stored config; anything unexpected is null."""

    def text(value: Any) -> str | None:
        return value if isinstance(value, str) else None

    if task_type == "rag":
        retriever = config.get("retriever")
        k = config.get("k")
        return {
            "prompt_version": text(config.get("prompt_version")),
            "retriever": retriever
            if retriever in {"keyword", "bm25", "dense", "hybrid"}
            else None,
            "k": k if type(k) is int else None,
        }
    if task_type == "tool_use":
        # Tool runs have no versioned prompt, retriever or retrieval depth.
        return {"prompt_version": None, "retriever": None, "k": None}
    evaluation = config.get("evaluation")
    return {
        "prompt_version": text(evaluation.get("prompt_version"))
        if isinstance(evaluation, dict)
        else None,
        "retriever": None,
        "k": None,
    }


class SampleResultResponse(StrictSchema):
    id: int
    run_id: int
    sample_id: str
    category: str | None
    correct_answer: str | None
    parsed_answer: str | None
    raw_response: str | None
    request_status: str
    parse_status: str
    evaluation_status: str
    is_correct: bool
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None
    latency_ms: float | None
    ttft_ms: float | None
    throughput_tokens_per_second: float | None
    error_type: str | None
    provider_error_message: str | None

    @classmethod
    def from_record(cls, record: SampleResultRecord) -> "SampleResultResponse":
        return cls.model_validate(record.model_dump(mode="python"))


class HybridSettings(StrictSchema):
    candidate_k: int = Field(gt=0)
    rank_constant: int = Field(default=60, gt=0)


class RagRunCreate(StrictSchema):
    experiment_name: str = Field(min_length=1, max_length=255)
    model_id: int = Field(gt=0)
    dataset_id: int = Field(gt=0)
    retriever: Literal["keyword", "bm25", "dense", "hybrid"] = "bm25"
    k: int = Field(gt=0)
    max_context_chars: int = Field(ge=2)
    embedding_profile: str | None = Field(default=None, min_length=1, max_length=64)
    hybrid: HybridSettings | None = None
    prompt_version: str | None = None
    structured_output: Literal["none", "json_schema"] = "none"

    @field_validator("prompt_version")
    @classmethod
    def validate_prompt_version(cls, value: str | None) -> str | None:
        if value is not None and value not in PROMPTS:
            raise ValueError("unknown prompt version")
        return value

    @model_validator(mode="after")
    def validate_retriever_options(self) -> "RagRunCreate":
        dense = self.retriever in {"dense", "hybrid"}
        if dense != (self.embedding_profile is not None):
            raise ValueError(
                "embedding_profile is required for dense and hybrid retrievers only"
            )
        if (self.retriever == "hybrid") != (self.hybrid is not None):
            raise ValueError("hybrid settings are required for the hybrid retriever only")
        return self


class RagCaseResultResponse(StrictSchema):
    id: int
    run_id: int
    query_id: str
    answerable: bool
    scenario_type: str | None
    status: str
    failure_code: str | None
    retrieved_chunk_ids: list[str]
    context_chunk_ids: list[str]
    raw_response: str | None
    finish_reason: str | None
    parsed_answer: dict[str, Any] | None
    evaluation: dict[str, Any] | None
    input_tokens: int | None
    output_tokens: int | None
    retrieval_latency_ms: float | None
    generation_latency_ms: float | None

    @classmethod
    def from_record(cls, record: RagCaseResultRecord) -> "RagCaseResultResponse":
        return cls.model_validate(record.model_dump(mode="python"))


class ToolRunCreate(StrictSchema):
    experiment_name: str = Field(min_length=1, max_length=255)
    model_id: int = Field(gt=0)
    dataset_id: int = Field(gt=0)
    max_wall_time_seconds: float = Field(
        default=60,
        gt=0,
        le=3600,
        allow_inf_nan=False,
        description="Per-case wall-time budget; the server policy may set a lower cap.",
    )
    runtime: Literal["local", "mcp_stdio"] = Field(
        default="local",
        description=(
            "Only local is accepted over the API; mcp_stdio is rejected with "
            "code mcp_runtime_unsupported (the MCP runtime is CLI-only)."
        ),
    )


class ToolProviderOutcomeResponse(StrictSchema):
    status: str
    error_code: str | None
    normalization_error_code: str | None
    loop_latency_ms: float | None


class ToolOutcomeResponse(StrictSchema):
    call_id: str
    tool_name: str
    status: str
    error_code: str | None
    loop_latency_ms: float | None


class ToolProviderTelemetryResponse(StrictSchema):
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None
    ttft_ms: float | None
    throughput_tokens_per_second: float | None


class ToolCaseResultResponse(StrictSchema):
    id: int
    run_id: int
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
    provider_outcomes: list[ToolProviderOutcomeResponse]
    tool_outcomes: list[ToolOutcomeResponse]
    provider_telemetry: list[ToolProviderTelemetryResponse | None] = Field(
        description="One entry per provider turn; null where nothing was measured."
    )

    @classmethod
    def from_record(cls, record: ToolCaseResultRecord) -> "ToolCaseResultResponse":
        return cls.model_validate(record.model_dump(mode="python"))


def _require_nonempty_patch(value: BaseModel) -> None:
    if not value.model_fields_set:
        raise ValueError("PATCH request must contain at least one field")


def _reject_explicit_nulls(value: BaseModel, fields: set[str]) -> None:
    invalid = sorted(
        field
        for field in fields
        if field in value.model_fields_set and getattr(value, field) is None
    )
    if invalid:
        raise ValueError("Fields cannot be null: " + ", ".join(invalid))


def _reject_sensitive_mapping(value: dict[str, Any]) -> None:
    def walk(item: Any) -> None:
        if isinstance(item, dict):
            for key, nested in item.items():
                normalized = str(key).lower().replace("-", "_").replace(" ", "_")
                if normalized in _SENSITIVE_KEYS:
                    raise ValueError("Secret or credential values are not accepted")
                walk(nested)
        elif isinstance(item, list):
            for nested in item:
                walk(nested)

    walk(value)
