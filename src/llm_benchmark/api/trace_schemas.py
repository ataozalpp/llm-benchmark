"""Response models for execution traces (trace schema version 2).

Each model mirrors one payload dataclass of ``llm_benchmark.trace`` field for
field; a test compares them with ``trace.payload_fields`` so the two cannot
drift. Within one family the event type alone selects the payload, so every
family is an ``event_type``-discriminated union. Tool traces carry no prompt,
argument, tool result or final-answer text: the recorder never writes them.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

Count = Annotated[int, Field(ge=0)]


class TraceModel(BaseModel):
    # Strict and without defaults: the serializer always writes every field.
    model_config = ConfigDict(extra="forbid", strict=True)


# --- Payloads ---------------------------------------------------------------


class ScenarioStartedData(TraceModel):
    provider: str | None
    task_type: str | None


class RetrievalQueryData(TraceModel):
    requested_k: Count | None


class RetrievalResultData(TraceModel):
    retrieved_chunk_count: Count | None
    latency_ms: float | None


class McqModelRequestData(TraceModel):
    provider: str | None
    reasoning_mode: str | None
    output_budget_provenance: str | None


class RagModelRequestData(TraceModel):
    provider: str | None
    context_chunk_count: Count | None
    context_char_count: Count | None


class ToolModelRequestData(TraceModel):
    turn: Count | None


class McqModelResponseData(TraceModel):
    request_status: str | None
    input_tokens: int | None
    total_output_tokens: int | None
    reasoning_output_tokens: int | None
    final_output_tokens: int | None
    total_tokens: int | None
    latency_ms: float | None
    time_to_first_token_ms: float | None = Field(
        description="Server-reported where the provider gives it; never measured."
    )
    tokens_per_second: float | None


class RagModelResponseData(TraceModel):
    request_status: str | None
    finish_reason: str | None
    input_tokens: Count | None
    output_tokens: Count | None
    latency_ms: float | None


class ToolModelResponseData(TraceModel):
    request_status: str | None
    error_type: str | None
    normalization_error_type: str | None
    loop_latency_ms: float | None = Field(
        description="Measured by the tool loop around the provider call."
    )


class ToolCallData(TraceModel):
    call_id: str | None
    tool_name: str | None


class ToolResultData(TraceModel):
    call_id: str | None
    tool_name: str | None
    tool_status: str | None
    error_type: str | None
    loop_latency_ms: float | None


def _drop_empty_properties(schema: dict[str, Any]) -> None:
    # A closed object with no fields; an empty "properties" map would read as
    # an open schema to generators.
    if schema.get("properties") == {}:
        del schema["properties"]


class ToolFinalAnswerData(TraceModel):
    """Marks that the loop produced a final response; the text is not traced."""

    model_config = ConfigDict(
        extra="forbid", strict=True, json_schema_extra=_drop_empty_properties
    )


class RagFinalAnswerData(TraceModel):
    parse_status: str | None
    citation_count: Count | None
    abstained: bool | None


class McqEvaluationData(TraceModel):
    evaluation_status: str | None
    is_correct: bool | None


class RagEvaluationData(TraceModel):
    evaluation_status: str | None
    answer_exact_match: bool | None


class ToolEvaluationData(TraceModel):
    tool_necessity: str | None
    trajectory_error: str | None
    matched_trajectory_index: Count | None
    tool_sequence_match: bool | None
    arguments_match: bool | None
    final_answer_match: bool | None


class McqScenarioCompletedData(TraceModel):
    request_status: str | None
    parse_status: str | None
    evaluation_status: str | None


class ScenarioCompletedData(TraceModel):
    stop_reason: str | None


class TraceErrorData(TraceModel):
    stage: str | None
    error_type: str | None


# --- Events -----------------------------------------------------------------


class TraceEventBase(TraceModel):
    schema_version: Literal[2]
    sequence: int = Field(ge=1)
    timestamp: str
    elapsed_ms: float | None = Field(
        ge=0,
        description="Since the scenario_started event of the same sample and model.",
    )
    run_id: str = Field(description="Run id of the artifact directory.")
    sample_id: str | None
    model: str | None


class ScenarioStartedEvent(TraceEventBase):
    event_type: Literal["scenario_started"]
    data: ScenarioStartedData


class TraceErrorEvent(TraceEventBase):
    event_type: Literal["error"]
    data: TraceErrorData


class McqModelRequestEvent(TraceEventBase):
    event_type: Literal["model_request"]
    data: McqModelRequestData


class McqModelResponseEvent(TraceEventBase):
    event_type: Literal["model_response"]
    data: McqModelResponseData


class McqEvaluationEvent(TraceEventBase):
    event_type: Literal["task_evaluation"]
    data: McqEvaluationData


class McqScenarioCompletedEvent(TraceEventBase):
    event_type: Literal["scenario_completed"]
    data: McqScenarioCompletedData


class RetrievalQueryEvent(TraceEventBase):
    event_type: Literal["retrieval_query"]
    data: RetrievalQueryData


class RetrievalResultEvent(TraceEventBase):
    event_type: Literal["retrieval_result"]
    data: RetrievalResultData


class RagModelRequestEvent(TraceEventBase):
    event_type: Literal["model_request"]
    data: RagModelRequestData


class RagModelResponseEvent(TraceEventBase):
    event_type: Literal["model_response"]
    data: RagModelResponseData


class RagFinalAnswerEvent(TraceEventBase):
    event_type: Literal["final_answer"]
    data: RagFinalAnswerData


class RagEvaluationEvent(TraceEventBase):
    event_type: Literal["task_evaluation"]
    data: RagEvaluationData


class RagScenarioCompletedEvent(TraceEventBase):
    event_type: Literal["scenario_completed"]
    data: ScenarioCompletedData


class ToolModelRequestEvent(TraceEventBase):
    event_type: Literal["model_request"]
    data: ToolModelRequestData


class ToolModelResponseEvent(TraceEventBase):
    event_type: Literal["model_response"]
    data: ToolModelResponseData


class ToolCallEvent(TraceEventBase):
    event_type: Literal["tool_call"]
    data: ToolCallData


class ToolResultEvent(TraceEventBase):
    event_type: Literal["tool_result"]
    data: ToolResultData


class ToolFinalAnswerEvent(TraceEventBase):
    event_type: Literal["final_answer"]
    data: ToolFinalAnswerData


class ToolEvaluationEvent(TraceEventBase):
    event_type: Literal["task_evaluation"]
    data: ToolEvaluationData


class ToolScenarioCompletedEvent(TraceEventBase):
    event_type: Literal["scenario_completed"]
    data: ScenarioCompletedData


McqTraceEvent = Annotated[
    Union[
        ScenarioStartedEvent,
        McqModelRequestEvent,
        McqModelResponseEvent,
        McqEvaluationEvent,
        McqScenarioCompletedEvent,
        TraceErrorEvent,
    ],
    Field(discriminator="event_type"),
]

RagTraceEvent = Annotated[
    Union[
        ScenarioStartedEvent,
        RetrievalQueryEvent,
        RetrievalResultEvent,
        RagModelRequestEvent,
        RagModelResponseEvent,
        RagFinalAnswerEvent,
        RagEvaluationEvent,
        RagScenarioCompletedEvent,
        TraceErrorEvent,
    ],
    Field(discriminator="event_type"),
]

ToolTraceEvent = Annotated[
    Union[
        ScenarioStartedEvent,
        ToolModelRequestEvent,
        ToolModelResponseEvent,
        ToolCallEvent,
        ToolResultEvent,
        ToolFinalAnswerEvent,
        ToolEvaluationEvent,
        ToolScenarioCompletedEvent,
        TraceErrorEvent,
    ],
    Field(discriminator="event_type"),
]


# --- Responses --------------------------------------------------------------


class _RunTraceBase(TraceModel):
    schema_version: Literal[2]
    total: int = Field(
        ge=0, description="Events after the sample_id filter, before paging."
    )
    limit: int
    offset: int


class McqRunTrace(_RunTraceBase):
    task_type: Literal["multiple_choice"]
    events: list[McqTraceEvent]


class RagRunTrace(_RunTraceBase):
    task_type: Literal["rag"]
    events: list[RagTraceEvent]


class ToolRunTrace(_RunTraceBase):
    task_type: Literal["tool_use"]
    events: list[ToolTraceEvent]


RunTrace = Annotated[
    McqRunTrace | RagRunTrace | ToolRunTrace, Field(discriminator="task_type")
]


class TraceConflictBody(BaseModel):
    """Body of a 409 from the trace endpoint; never contains a path."""

    model_config = ConfigDict(extra="forbid")

    detail: str
    code: Literal[
        "unsupported_trace_schema_version",
        "trace_unreadable",
        "trace_too_large",
        "artifact_path_rejected",
    ]
    found_schema_version: int | None = Field(
        description="Set for unsupported_trace_schema_version when the line had an "
        "integer version; otherwise null."
    )

