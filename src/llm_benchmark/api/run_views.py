"""Typed read views of a stored run: summary, safe config and run detail.

Stored JSON (``summary_json``, ``resolved_config_json``) is read into strict
response models. Stored data may carry keys the API does not expose; those
are dropped only while reading stored data (``STORED_CONTEXT``), so response
models stay ``additionalProperties: false`` in OpenAPI. Nothing is computed
that the run did not record: missing telemetry stays null, and a stored rate
is reported as stored.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from llm_benchmark.config import RunConfig
from llm_benchmark.db.records import RunDetailRecord
from llm_benchmark.rag.run_config import RagRunConfig
from llm_benchmark.run_artifacts import (
    ENVIRONMENT_FILE,
    MANIFEST_FILE,
    ArtifactMissingError,
    ArtifactPathRejectedError,
    ArtifactTooLargeError,
    ArtifactUnreadableError,
    RunArtifactReader,
)
from llm_benchmark.tool_use.run_config import ToolRunConfig

from .schemas import RunListItem, _utc

logger = logging.getLogger(__name__)

STORED_CONTEXT = {"stored": True}

SummaryStatus = Literal["available", "absent", "unreadable"]
ArtifactsStatus = Literal["available", "absent", "rejected"]

MCQ_REDACTED_FIELDS = (
    "output_dir",
    "dataset.path",
    "dataset.storage_key",
    "models[].base_url",
    "models[].credential_env_var",
)
RAG_REDACTED_FIELDS = (
    "suite_path",
    "output_dir",
    "model.base_url",
    "model.credential_env_var",
)
TOOL_REDACTED_FIELDS = (
    "suite_path",
    "output_dir",
    "model.base_url",
    "model.credential_env_var",
)


class ReadModel(BaseModel):
    """Strict response model that can also be read from stored JSON."""

    # No field has a default: input and output schemas stay identical, and
    # stored keys a version lacks are filled with null in _prepare_stored.
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _read_stored(cls, data: Any, info: ValidationInfo) -> Any:
        if isinstance(data, dict) and info.context and info.context.get("stored"):
            data = cls._prepare_stored(data)
            return {key: value for key, value in data.items() if key in cls.model_fields}
        return data

    @classmethod
    def _prepare_stored(cls, data: dict[str, Any]) -> dict[str, Any]:
        return data


class Rate(ReadModel):
    numerator: int = Field(ge=0)
    denominator: int = Field(ge=0)
    rate: float | None = Field(description="Null when the denominator is zero.")


class Mean(ReadModel):
    mean: float | None = Field(description="Null when no case was measured.")
    measured_case_count: int = Field(ge=0)
    eligible_case_count: int = Field(ge=0)


# --- RAG summary -----------------------------------------------------------


class RagStatusCounts(ReadModel):
    completed: int = Field(ge=0)
    invalid_response: int = Field(ge=0)
    incomplete_response: int = Field(ge=0)
    provider_failed: int = Field(ge=0)


class ObservedTokenTotal(ReadModel):
    observed_sum: int = Field(ge=0)
    measured_case_count: int = Field(ge=0)
    total_case_count: int = Field(ge=0)


class RagTokenUsage(ReadModel):
    input_tokens: ObservedTokenTotal
    output_tokens: ObservedTokenTotal


class RagMetrics(ReadModel):
    """One RAG metric block, each metric with its own denominator."""

    case_count: int = Field(ge=0)
    answerable_case_count: int = Field(ge=0)
    unanswerable_case_count: int = Field(ge=0)
    status_counts: RagStatusCounts
    invalid_response_reasons: dict[str, int]
    completion: Rate
    answer_exact_match: Rate
    answer_exact_match_given_full_context: Rate
    unanswerable_abstention: Rate
    context_evidence_recall: Mean
    citation_validity: Mean
    no_citation_case_count: int = Field(ge=0)
    token_usage: RagTokenUsage
    answer_contains_reference: Rate | None = Field(
        description="Recorded from summary schema version 3; else null."
    )
    abstention_attempted: Rate | None = Field(
        description="Recorded from summary schema version 3; else null."
    )

    @classmethod
    def _prepare_stored(cls, data: dict[str, Any]) -> dict[str, Any]:
        data = dict(data)
        data.setdefault("answer_contains_reference", None)
        data.setdefault("abstention_attempted", None)
        return data

    def _has_v3_fields(self) -> bool:
        return (
            self.answer_contains_reference is not None
            and self.abstention_attempted is not None
        )

    def _has_no_v3_fields(self) -> bool:
        return self.answer_contains_reference is None and self.abstention_attempted is None


class RagRunSummary(RagMetrics):
    """Stored RAG summary, schema versions 1-3; fields a version lacks are null."""

    summary_schema_version: Literal[1, 2, 3] = Field(
        description="1 when the stored summary has no version field."
    )
    by_scenario_type: dict[str, RagMetrics] | None = Field(
        description="Recorded from summary schema version 2; else null."
    )
    artifact_run_id: str = Field(description="Run id of the artifact directory.")
    model_load_ms: float | None
    index_build_ms: float | None
    retrieval_total_ms: float | None
    generation_total_ms: float | None
    wall_time_ms: float | None

    @classmethod
    def _prepare_stored(cls, data: dict[str, Any]) -> dict[str, Any]:
        data = super()._prepare_stored(data)
        data.setdefault("summary_schema_version", 1)
        data.setdefault("by_scenario_type", None)
        if "run_id" in data:
            data["artifact_run_id"] = data.pop("run_id")
        return data

    @model_validator(mode="after")
    def _check_version_fields(self) -> "RagRunSummary":
        version = self.summary_schema_version
        groups = list((self.by_scenario_type or {}).values())
        if version == 1:
            if self.by_scenario_type is not None or not self._has_no_v3_fields():
                raise ValueError("version 1 summaries have no v2 or v3 fields")
            return self
        if self.by_scenario_type is None:
            raise ValueError("by_scenario_type is required from version 2")
        blocks = [self, *groups]
        if version == 2 and not all(block._has_no_v3_fields() for block in blocks):
            raise ValueError("version 2 summaries have no v3 fields")
        if version == 3 and not all(block._has_v3_fields() for block in blocks):
            raise ValueError("version 3 fields are required in every block")
        return self


# --- Tool-use summary ---------------------------------------------------------


class ToolStopReasonCount(ReadModel):
    reason: str
    count: int = Field(ge=0)


class ToolTrajectoryErrorCount(ReadModel):
    count: int = Field(ge=0)
    denominator: int = Field(ge=0, description="All cases of the run.")
    rate: float | None


class ToolTokenTotal(ReadModel):
    observed_sum: int | None = Field(
        description="Null when no provider turn reported this count."
    )
    measured_turn_count: int = Field(ge=0)
    total_turn_count: int = Field(ge=0)


class ToolTokenUsage(ReadModel):
    input_tokens: ToolTokenTotal
    output_tokens: ToolTokenTotal
    total_tokens: ToolTokenTotal


class ToolRunSummary(ReadModel):
    """Stored tool-use summary (artifact schema 3). Each rate keeps its own
    denominator; there is no combined score."""

    case_count: int = Field(ge=0)
    completion: Rate
    tool_sequence_match: Rate
    argument_match: Rate = Field(
        description="Among cases whose tool sequence matched."
    )
    final_answer_match: Rate = Field(description="Among completed cases.")
    trajectory_match: Rate
    tool_use_when_required: Rate = Field(description="Among required-tool cases.")
    tool_abstention_when_not_needed: Rate = Field(
        description="Among cases that need no tool."
    )
    argument_unavailable_count: int = Field(ge=0)
    final_unavailable_count: int = Field(ge=0)
    requested_call_count: int = Field(ge=0)
    executed_call_count: int = Field(ge=0)
    successful_call_count: int = Field(ge=0)
    stop_reason_counts: list[ToolStopReasonCount]
    trajectory_error_counts: dict[str, ToolTrajectoryErrorCount]
    all_case_final_answer_accuracy: Rate = Field(
        description="Final-answer matches over all cases."
    )
    token_usage: ToolTokenUsage
    synthetic: bool = Field(
        description="True for the scripted demo provider: pipeline validation only."
    )
    wall_time_ms: float
    artifact_run_id: str = Field(description="Run id of the artifact directory.")

    @classmethod
    def _prepare_stored(cls, data: dict[str, Any]) -> dict[str, Any]:
        data = dict(data)
        if "run_id" in data:
            data["artifact_run_id"] = data.pop("run_id")
        return data


# --- MCQ summary -----------------------------------------------------------


class _StoredMcqMetrics(BaseModel):
    """Flat MCQ metric block as ``metrics.summarize`` stores it."""

    model_config = ConfigDict(extra="ignore")

    total_samples: int
    correct_count: int
    incorrect_count: int
    unparseable_count: int
    failed_request_count: int
    accuracy_numerator: int
    accuracy_denominator: int
    accuracy: float | None
    answered_accuracy_numerator: int
    answered_accuracy_denominator: int
    answered_accuracy: float | None
    request_success_rate: float | None
    parse_success_rate: float | None
    format_failure_rate: float | None
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    average_tokens_per_sample: float | None
    average_tokens_per_successful_request: float | None
    tokens_per_correct_answer: float | None
    token_usage_missing_count: int
    total_input_tokens: int
    total_output_tokens: int
    total_reasoning_output_tokens: int
    reasoning_token_usage_missing_count: int
    total_final_output_tokens: int
    final_output_token_usage_missing_count: int
    reasoning_observed_count: int
    tokens_per_second_mean: float | None
    time_to_first_token_mean_ms: float | None
    time_to_first_token_p50_ms: float | None
    latency_population: str
    latency_count: int
    latency_mean_ms: float | None
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    latency_min_ms: float | None
    latency_max_ms: float | None
    failure_latency_count: int
    failure_latency_mean_ms: float | None
    logical_duration_sum_ms: float
    run_wall_time_ms: float
    error_type_distribution: dict[str, int]


class McqTokenUsage(ReadModel):
    """Token telemetry under the names the run stored; missing usage is counted."""

    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    average_tokens_per_sample: float | None
    average_tokens_per_successful_request: float | None
    tokens_per_correct_answer: float | None
    token_usage_missing_count: int
    total_input_tokens: int
    total_output_tokens: int
    total_reasoning_output_tokens: int
    reasoning_token_usage_missing_count: int
    total_final_output_tokens: int
    final_output_token_usage_missing_count: int
    reasoning_observed_count: int


class McqLatency(ReadModel):
    """Latency and throughput telemetry under the names the run stored."""

    latency_population: str
    latency_count: int
    latency_mean_ms: float | None
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    latency_min_ms: float | None
    latency_max_ms: float | None
    failure_latency_count: int
    failure_latency_mean_ms: float | None
    logical_duration_sum_ms: float
    run_wall_time_ms: float
    tokens_per_second_mean: float | None
    time_to_first_token_mean_ms: float | None = Field(
        description="Provider-reported; null when no provider reported it."
    )
    time_to_first_token_p50_ms: float | None


class McqMetrics(ReadModel):
    """One MCQ metric block. Each rate is the stored value; see docs for denominators."""

    total_samples: int
    correct_count: int
    incorrect_count: int
    unparseable_count: int
    failed_request_count: int
    accuracy: Rate = Field(description="correct / total_samples.")
    answered_accuracy: Rate = Field(description="correct / (correct + incorrect).")
    request_success: Rate = Field(
        description="(total_samples - failed_request_count) / total_samples."
    )
    parse_success: Rate = Field(
        description=(
            "(correct + incorrect) / (total_samples - failed_request_count)."
        )
    )
    format_failure: Rate = Field(
        description="unparseable / (total_samples - failed_request_count)."
    )
    tokens: McqTokenUsage
    latency: McqLatency
    error_type_distribution: dict[str, int]

    @classmethod
    def from_stored(cls, stored: _StoredMcqMetrics) -> "McqMetrics":
        answered = stored.correct_count + stored.incorrect_count
        succeeded = stored.total_samples - stored.failed_request_count
        values = stored.model_dump()
        return cls(
            total_samples=stored.total_samples,
            correct_count=stored.correct_count,
            incorrect_count=stored.incorrect_count,
            unparseable_count=stored.unparseable_count,
            failed_request_count=stored.failed_request_count,
            accuracy=Rate(
                numerator=stored.accuracy_numerator,
                denominator=stored.accuracy_denominator,
                rate=stored.accuracy,
            ),
            answered_accuracy=Rate(
                numerator=stored.answered_accuracy_numerator,
                denominator=stored.answered_accuracy_denominator,
                rate=stored.answered_accuracy,
            ),
            request_success=Rate(
                numerator=succeeded,
                denominator=stored.total_samples,
                rate=stored.request_success_rate,
            ),
            parse_success=Rate(
                numerator=answered, denominator=succeeded, rate=stored.parse_success_rate
            ),
            format_failure=Rate(
                numerator=stored.unparseable_count,
                denominator=succeeded,
                rate=stored.format_failure_rate,
            ),
            tokens=McqTokenUsage.model_validate(values, context=STORED_CONTEXT),
            latency=McqLatency.model_validate(values, context=STORED_CONTEXT),
            error_type_distribution=stored.error_type_distribution,
        )


class _StoredMcqSummary(BaseModel):
    model_config = ConfigDict(extra="ignore")

    run_id: str
    started_at: datetime
    completed_at: datetime
    overall: _StoredMcqMetrics
    by_model: dict[str, _StoredMcqMetrics]
    by_model_category: dict[str, _StoredMcqMetrics]


class McqRunSummary(ReadModel):
    """Stored MCQ summary. The stored dataset manifest is not exposed."""

    artifact_run_id: str = Field(description="Run id of the artifact directory.")
    started_at: datetime
    completed_at: datetime
    overall: McqMetrics
    by_model: dict[str, McqMetrics]
    by_model_category: dict[str, McqMetrics] = Field(
        description="Keyed by '<model_id>:<category>'."
    )

    @field_validator("started_at", "completed_at", mode="after")
    @classmethod
    def _normalize_utc(cls, value: datetime) -> datetime:
        return _utc(value)

    @classmethod
    def from_stored(cls, data: dict[str, Any]) -> "McqRunSummary":
        stored = _StoredMcqSummary.model_validate(data)
        return cls(
            artifact_run_id=stored.run_id,
            started_at=stored.started_at,
            completed_at=stored.completed_at,
            overall=McqMetrics.from_stored(stored.overall),
            by_model={
                name: McqMetrics.from_stored(item)
                for name, item in stored.by_model.items()
            },
            by_model_category={
                name: McqMetrics.from_stored(item)
                for name, item in stored.by_model_category.items()
            },
        )


# --- Safe config (allowlist) ------------------------------------------------


class SafeModelConfig(ReadModel):
    """Generation settings of a model; no provider URL or credential name."""

    provider: str
    endpoint_alias: str
    model_id: str
    reasoning: Literal["off", "on", "auto"] | None
    temperature: float
    top_p: float | None
    top_k: int | None
    min_p: float | None
    repeat_penalty: float | None
    max_output_tokens: int | None
    timeout_seconds: float
    scenario_cycle: list[str]
    scenario_overrides: dict[str, str]
    mock_latency_ms: float


class SafeDatasetConfig(ReadModel):
    """Dataset selection; no file path or storage key."""

    source: Literal["local", "huggingface", "uploaded"]
    name: str
    adapter_type: str | None
    checksum: str | None
    license: str | None
    revision: str | None
    split: str
    profile: Literal["smoke", "poc", "full"]
    sample_size: int | None
    samples_per_category: int
    category_filter: list[str]
    sample_ids: list[str]


class SafeEvaluationConfig(ReadModel):
    prompt_version: str
    parser_version: str
    evaluator_version: str
    scoring_mode: str


class McqSafeConfig(ReadModel):
    schema_version: int
    experiment_name: str
    seed: int
    dataset: SafeDatasetConfig
    models: list[SafeModelConfig]
    evaluation: SafeEvaluationConfig
    redacted_fields: list[str] = Field(
        description="Stored config fields left out of this view."
    )

    @classmethod
    def from_stored(cls, data: dict[str, Any]) -> "McqSafeConfig":
        config = RunConfig.model_validate(data)
        values = config.model_dump(mode="json")
        values["dataset"] = {
            **values["dataset"],
            "sample_ids": list(config.dataset.sample_ids),
            "adapter_type": config.dataset.adapter_type,
            "checksum": config.dataset.checksum,
            "license": config.dataset.license,
        }
        values["models"] = [
            {
                **model.model_dump(mode="json"),
                "top_p": model.top_p,
                "top_k": model.top_k,
                "min_p": model.min_p,
                "repeat_penalty": model.repeat_penalty,
            }
            for model in config.models
        ]
        values["redacted_fields"] = list(MCQ_REDACTED_FIELDS)
        return cls.model_validate(values, context=STORED_CONTEXT)


class SafeEmbeddingConfig(ReadModel):
    model_id: str
    model_revision: str
    embedding_dimension: int
    max_sequence_length: int
    batch_size: int
    local_files_only: bool
    truncation_policy: Literal["reject", "truncate"]


class SafeHybridConfig(ReadModel):
    candidate_k: int
    rank_constant: int


class RagSafeConfig(ReadModel):
    schema_version: int
    retriever: Literal["keyword", "bm25", "dense", "hybrid"]
    embedding: SafeEmbeddingConfig | None
    hybrid: SafeHybridConfig | None
    k: int
    max_context_chars: int
    provider: Literal["synthetic", "openai_compatible"]
    model: SafeModelConfig | None
    prompt_version: str
    structured_output: Literal["none", "json_schema"]
    redacted_fields: list[str] = Field(
        description="Stored config fields left out of this view."
    )

    @classmethod
    def from_stored(cls, data: dict[str, Any]) -> "RagSafeConfig":
        config = RagRunConfig.model_validate(data)
        values = config.model_dump(mode="json")
        if config.model is not None:
            model = config.model
            values["model"] = {
                **model.model_dump(mode="json"),
                "top_p": model.top_p,
                "top_k": model.top_k,
                "min_p": model.min_p,
                "repeat_penalty": model.repeat_penalty,
            }
        values["redacted_fields"] = list(RAG_REDACTED_FIELDS)
        return cls.model_validate(values, context=STORED_CONTEXT)


class ToolSafeConfig(ReadModel):
    schema_version: int
    suite: str | None = Field(description="Built-in suite name; null for an uploaded suite.")
    provider: Literal["synthetic", "openai_compatible"]
    model: SafeModelConfig | None
    max_wall_time_seconds: float = Field(description="Per-case wall-time budget.")
    runtime: Literal["local", "mcp_stdio"]
    redacted_fields: list[str] = Field(
        description="Stored config fields left out of this view."
    )

    @classmethod
    def from_stored(cls, data: dict[str, Any]) -> "ToolSafeConfig":
        config = ToolRunConfig.model_validate(data)
        values = config.model_dump(mode="json")
        if config.model is not None:
            model = config.model
            values["model"] = {
                **model.model_dump(mode="json"),
                "top_p": model.top_p,
                "top_k": model.top_k,
                "min_p": model.min_p,
                "repeat_penalty": model.repeat_penalty,
            }
        values["redacted_fields"] = list(TOOL_REDACTED_FIELDS)
        return cls.model_validate(values, context=STORED_CONTEXT)


# --- Environment and identity ----------------------------------------------


class NullableReadModel(ReadModel):
    """Read model whose stored keys may all be missing (filled with null)."""

    @classmethod
    def _prepare_stored(cls, data: dict[str, Any]) -> dict[str, Any]:
        return {name: None for name in cls.model_fields} | data


class RunEnvironment(NullableReadModel):
    """environment.json of the run; provenance only, never part of identity."""

    python_version: str | None
    python_implementation: str | None
    operating_system: str | None
    project_version: str | None
    git_commit: str | None
    git_dirty: bool | None = Field(description="Tracked files only.")
    git_commit_source: Literal["git", "env"] | None = Field(
        description="Null in runs recorded before the source was stored."
    )
    pyproject_sha256: str | None
    runtime_packages: list[str] | None


class McqRunIdentity(NullableReadModel):
    """Identity hashes of an MCQ run, from its stored summary."""

    run_fingerprint: str | None
    fingerprint_version: int | None = Field(
        description="Null in runs recorded before fingerprints were versioned."
    )
    resolved_config_hash: str | None
    dataset_manifest_hash: str | None
    prompt_template_hash: str | None
    prompt_version: str | None
    parser_version: str | None
    evaluator_version: str | None


class RagRunIdentity(NullableReadModel):
    """Identity and status of a RAG run, from its manifest.json."""

    run_fingerprint: str | None
    corpus_hash: str | None
    suite_hash: str | None
    retriever_profile_hash: str | None
    context_policy_version: str | None
    prompt_version: str | None
    generation_config_hash: str | None
    evaluation_config_hash: str | None
    evaluator_version: str | None
    artifact_schema_version: int | None
    suite_id: str | None
    manifest_status: Literal["running", "completed", "failed"] | None
    trace_status: Literal["complete", "incomplete"] | None
    artifact_run_id: str | None

    @classmethod
    def _prepare_stored(cls, data: dict[str, Any]) -> dict[str, Any]:
        renamed = {
            **data,
            "manifest_status": data.get("status"),
            "artifact_run_id": data.get("run_id"),
        }
        return super()._prepare_stored(renamed)


class ToolRunIdentity(NullableReadModel):
    """Identity and status of a tool-use run, from its manifest.json."""

    run_fingerprint: str | None
    suite_hash: str | None
    tool_catalog_hash: str | None
    config_hash: str | None = Field(
        description="Hash of the run's identity config fields (manifest), not "
        "the stored request config hash."
    )
    evaluator_version: str | None
    runtime_version: str | None
    artifact_schema_version: int | None
    runtime_metadata_hash: str | None = Field(description="MCP runs only; else null.")
    suite: str | None = Field(description="Built-in suite name or the suite file's suite_id.")
    runtime_type: str | None
    synthetic: bool | None
    manifest_status: Literal["running", "completed", "failed"] | None
    trace_status: Literal["complete", "incomplete"] | None
    artifact_run_id: str | None

    @classmethod
    def _prepare_stored(cls, data: dict[str, Any]) -> dict[str, Any]:
        renamed = {
            **data,
            "manifest_status": data.get("status"),
            "artifact_run_id": data.get("run_id"),
        }
        return super()._prepare_stored(renamed)


class _ArtifactViews(BaseModel):
    status: ArtifactsStatus
    environment: RunEnvironment | None = None
    manifest: dict[str, Any] | None = None


def _read_artifacts(
    record: RunDetailRecord, reader: RunArtifactReader, *, with_manifest: bool
) -> _ArtifactViews:
    try:
        if reader.run_directory(record.artifact_directory) is None:
            return _ArtifactViews(status="absent")
        environment = _read_optional_json(record, reader, ENVIRONMENT_FILE)
        manifest = (
            _read_optional_json(record, reader, MANIFEST_FILE) if with_manifest else None
        )
    except ArtifactPathRejectedError:
        logger.warning("Run %s artifact path was rejected", record.id)
        return _ArtifactViews(status="rejected")
    return _ArtifactViews(
        status="available",
        environment=_validate_or_none(RunEnvironment, environment, record.id),
        manifest=manifest,
    )


def _read_optional_json(
    record: RunDetailRecord, reader: RunArtifactReader, name: str
) -> dict[str, Any] | None:
    try:
        return reader.read_json(record.artifact_directory, name)
    except ArtifactMissingError:
        return None
    except (ArtifactTooLargeError, ArtifactUnreadableError):
        logger.warning("Run %s %s is unreadable", record.id, name)
        return None


def _validate_or_none(
    model: type[ReadModel], data: dict[str, Any] | None, run_id: int
) -> Any:
    if data is None:
        return None
    try:
        return model.model_validate(data, context=STORED_CONTEXT)
    except ValidationError as error:
        logger.warning(
            "Run %s %s is unreadable (%d validation errors)",
            run_id,
            model.__name__,
            error.error_count(),
        )
        return None


# --- Run detail -------------------------------------------------------------


class _RunDetailBase(RunListItem):
    config_hash: str
    seed: int | None
    summary_status: SummaryStatus = Field(
        description=(
            "absent: no summary stored (not completed); unreadable: the stored "
            "summary does not match a supported schema version."
        )
    )
    artifacts_status: ArtifactsStatus = Field(
        description=(
            "available: the run directory exists inside the output root (each "
            "file field is still null when its file is missing or unreadable); "
            "absent: no run directory yet or it was removed; rejected: the "
            "recorded directory or a file in it escapes the output root."
        )
    )
    environment: RunEnvironment | None


class McqRunDetail(_RunDetailBase):
    task_type: Literal["multiple_choice"]
    summary: McqRunSummary | None
    config: McqSafeConfig | None = Field(
        description="Null when the stored config no longer validates."
    )
    identity: McqRunIdentity | None = Field(
        description="From the stored summary; null when there is none."
    )


class RagRunDetail(_RunDetailBase):
    task_type: Literal["rag"]
    summary: RagRunSummary | None
    config: RagSafeConfig | None = Field(
        description="Null when the stored config no longer validates."
    )
    identity: RagRunIdentity | None = Field(
        description="From manifest.json; null when it is missing or unreadable."
    )


class ToolRunDetail(_RunDetailBase):
    task_type: Literal["tool_use"]
    summary: ToolRunSummary | None = Field(
        description="Null until the run completes; a failed run keeps its case "
        "rows (see /tool-runs/{run_id}/results) but has no summary."
    )
    config: ToolSafeConfig | None = Field(
        description="Null when the stored config no longer validates."
    )
    identity: ToolRunIdentity | None = Field(
        description="From manifest.json; null when it is missing or unreadable."
    )


RunDetail = Annotated[
    McqRunDetail | RagRunDetail | ToolRunDetail, Field(discriminator="task_type")
]

type _AnyDetail = McqRunDetail | RagRunDetail | ToolRunDetail


def build_run_detail(record: RunDetailRecord, reader: RunArtifactReader) -> _AnyDetail:
    base = RunListItem.from_record(record).model_dump()
    base.update(config_hash=record.config_hash, seed=record.seed)
    task_type = record.task_type.value
    # MCQ identity lives in the stored summary; RAG and tool runs read it from
    # their manifest.json.
    artifacts = _read_artifacts(
        record, reader, with_manifest=task_type in {"rag", "tool_use"}
    )
    identity: Any
    summary_reader: Any
    config_reader: Any
    detail_cls: type[_RunDetailBase]
    if task_type == "rag":
        identity = _validate_or_none(RagRunIdentity, artifacts.manifest, record.id)
        summary_reader = _stored_reader(RagRunSummary)
        config_reader = RagSafeConfig.from_stored
        detail_cls = RagRunDetail
    elif task_type == "tool_use":
        identity = _validate_or_none(ToolRunIdentity, artifacts.manifest, record.id)
        summary_reader = _stored_reader(ToolRunSummary)
        config_reader = ToolSafeConfig.from_stored
        detail_cls = ToolRunDetail
    else:
        identity = _mcq_identity(record, base["prompt_version"])
        summary_reader = McqRunSummary.from_stored
        config_reader = McqSafeConfig.from_stored
        detail_cls = McqRunDetail

    summary: Any = None
    summary_status: SummaryStatus = "absent"
    if record.summary_json is not None:
        try:
            summary = summary_reader(record.summary_json)
            summary_status = "available"
        except ValidationError as error:
            summary_status = "unreadable"
            logger.warning(
                "Run %s summary is unreadable (%d validation errors)",
                record.id,
                error.error_count(),
            )
    try:
        config = config_reader(record.resolved_config_json)
    except ValidationError as error:
        config = None
        logger.warning(
            "Run %s config is not readable (%d validation errors)",
            record.id,
            error.error_count(),
        )
    return detail_cls(
        **base,
        summary_status=summary_status,
        summary=summary,
        config=config,
        artifacts_status=artifacts.status,
        environment=artifacts.environment,
        identity=identity,
    )


def _stored_reader(model: type[ReadModel]) -> Any:
    def read(data: dict[str, Any]) -> Any:
        return model.model_validate(data, context=STORED_CONTEXT)

    return read


def _mcq_identity(
    record: RunDetailRecord, prompt_version: str | None
) -> McqRunIdentity | None:
    # MCQ runs write no manifest.json; their identity hashes live in the
    # summary, which is stored in the database, so no artifact is read.
    if record.summary_json is None:
        return None
    return _validate_or_none(
        McqRunIdentity,
        {**record.summary_json, "prompt_version": prompt_version},
        record.id,
    )

