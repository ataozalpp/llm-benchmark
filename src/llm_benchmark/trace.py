"""Typed, sanitized execution-trace events shared by MCQ, RAG and tool runs.

Trace schema version 2 uses one envelope and an event-specific payload. Each
event type accepts only the payload classes registered for it, and the
serializer emits exactly the fields declared by that payload. The trace is
versioned independently: its ``schema_version`` does not enter artifact schema
versions, manifest hashes or run fingerprints.

This module must stay dependency-free: callers convert their enums to plain
string values before building a payload.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from enum import StrEnum
from functools import cache
from pathlib import PurePosixPath, PureWindowsPath
from typing import ClassVar, Protocol, Union, get_args, get_origin, get_type_hints

TRACE_SCHEMA_VERSION = 2
MAX_TRACE_STRING_LENGTH = 256
TRACE_EVENT_FIELDS = frozenset(
    {
        "schema_version",
        "sequence",
        "event_type",
        "timestamp",
        "elapsed_ms",
        "run_id",
        "sample_id",
        "model",
        "data",
    }
)

_AUTHORIZATION_PATTERN = re.compile(
    r"(?i)\bauthorization\b(?:\s*[:=]\s*|\s+)(?:bearer\s+)?[^\s,;]+"
)
_BEARER_PATTERN = re.compile(r"(?i)\bbearer\s+[^\s,;]+")
_SECRET_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)\b(?:api[-_ ]?key|token|password|secret)\b\s*[:=]\s*[^\s,;]+"
)
_WINDOWS_PATH_PATTERN = re.compile(r"(?i)(?:^|[\s\"'])(?:[a-z]:[\\/]|\\\\)")
_POSIX_PATH_PATTERN = re.compile(r"(?:^|[\s\"'])/(?!/)")

# Field metadata marking integer counts that must not be negative.
_COUNT = {"nonnegative": True}


def _count() -> int | None:
    return field(default=None, metadata=_COUNT)


class TraceEventType(StrEnum):
    SCENARIO_STARTED = "scenario_started"
    RETRIEVAL_QUERY = "retrieval_query"
    RETRIEVAL_RESULT = "retrieval_result"
    MODEL_REQUEST = "model_request"
    MODEL_RESPONSE = "model_response"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    TASK_EVALUATION = "task_evaluation"
    FINAL_ANSWER = "final_answer"
    SCENARIO_COMPLETED = "scenario_completed"
    ERROR = "error"


class TraceFamily(StrEnum):
    """Evaluation family that owns a recorder and the payloads it may record."""

    MCQ = "mcq"
    RAG = "rag"
    TOOL = "tool"


_ALL_FAMILIES = frozenset(TraceFamily)
_MCQ = frozenset({TraceFamily.MCQ})
_RAG = frozenset({TraceFamily.RAG})
_TOOL = frozenset({TraceFamily.TOOL})


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- Payloads -------------------------------------------------------------
# Every field is optional: missing telemetry is null, never invented.


@dataclass(frozen=True)
class ScenarioStarted:
    families: ClassVar[frozenset[TraceFamily]] = _ALL_FAMILIES
    provider: str | None = None
    task_type: str | None = None


@dataclass(frozen=True)
class RetrievalQuery:
    families: ClassVar[frozenset[TraceFamily]] = _RAG
    requested_k: int | None = _count()


@dataclass(frozen=True)
class RetrievalResult:
    families: ClassVar[frozenset[TraceFamily]] = _RAG
    retrieved_chunk_count: int | None = _count()
    latency_ms: float | None = None


@dataclass(frozen=True)
class McqModelRequest:
    families: ClassVar[frozenset[TraceFamily]] = _MCQ
    provider: str | None = None
    reasoning_mode: str | None = None
    output_budget_provenance: str | None = None


@dataclass(frozen=True)
class RagModelRequest:
    families: ClassVar[frozenset[TraceFamily]] = _RAG
    provider: str | None = None
    context_chunk_count: int | None = _count()
    context_char_count: int | None = _count()


@dataclass(frozen=True)
class ToolModelRequest:
    families: ClassVar[frozenset[TraceFamily]] = _TOOL
    turn: int | None = _count()


@dataclass(frozen=True)
class McqModelResponse:
    families: ClassVar[frozenset[TraceFamily]] = _MCQ
    request_status: str | None = None
    input_tokens: int | None = None
    total_output_tokens: int | None = None
    reasoning_output_tokens: int | None = None
    final_output_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: float | None = None
    time_to_first_token_ms: float | None = None
    tokens_per_second: float | None = None


@dataclass(frozen=True)
class RagModelResponse:
    families: ClassVar[frozenset[TraceFamily]] = _RAG
    request_status: str | None = None
    finish_reason: str | None = None
    input_tokens: int | None = _count()
    output_tokens: int | None = _count()
    latency_ms: float | None = None


@dataclass(frozen=True)
class ToolModelResponse:
    families: ClassVar[frozenset[TraceFamily]] = _TOOL
    request_status: str | None = None
    error_type: str | None = None
    normalization_error_type: str | None = None
    loop_latency_ms: float | None = None


@dataclass(frozen=True)
class ToolCall:
    families: ClassVar[frozenset[TraceFamily]] = _TOOL
    call_id: str | None = None
    tool_name: str | None = None


@dataclass(frozen=True)
class ToolResult:
    families: ClassVar[frozenset[TraceFamily]] = _TOOL
    call_id: str | None = None
    tool_name: str | None = None
    tool_status: str | None = None
    error_type: str | None = None
    loop_latency_ms: float | None = None


@dataclass(frozen=True)
class RagFinalAnswer:
    families: ClassVar[frozenset[TraceFamily]] = _RAG
    parse_status: str | None = None
    citation_count: int | None = _count()
    abstained: bool | None = None


@dataclass(frozen=True)
class ToolFinalAnswer:
    """Marks that the loop produced a final response; the text is never traced."""

    families: ClassVar[frozenset[TraceFamily]] = _TOOL


@dataclass(frozen=True)
class McqEvaluation:
    families: ClassVar[frozenset[TraceFamily]] = _MCQ
    evaluation_status: str | None = None
    is_correct: bool | None = None


@dataclass(frozen=True)
class RagEvaluation:
    families: ClassVar[frozenset[TraceFamily]] = _RAG
    evaluation_status: str | None = None
    answer_exact_match: bool | None = None


@dataclass(frozen=True)
class ToolEvaluation:
    families: ClassVar[frozenset[TraceFamily]] = _TOOL
    tool_necessity: str | None = None
    trajectory_error: str | None = None
    matched_trajectory_index: int | None = _count()
    tool_sequence_match: bool | None = None
    arguments_match: bool | None = None
    final_answer_match: bool | None = None


@dataclass(frozen=True)
class McqScenarioCompleted:
    families: ClassVar[frozenset[TraceFamily]] = _MCQ
    request_status: str | None = None
    parse_status: str | None = None
    evaluation_status: str | None = None


@dataclass(frozen=True)
class ScenarioCompleted:
    families: ClassVar[frozenset[TraceFamily]] = frozenset({TraceFamily.RAG, TraceFamily.TOOL})
    stop_reason: str | None = None


@dataclass(frozen=True)
class TraceError:
    families: ClassVar[frozenset[TraceFamily]] = _ALL_FAMILIES
    stage: str | None = None
    error_type: str | None = None


TracePayload = Union[
    ScenarioStarted,
    RetrievalQuery,
    RetrievalResult,
    McqModelRequest,
    RagModelRequest,
    ToolModelRequest,
    McqModelResponse,
    RagModelResponse,
    ToolModelResponse,
    ToolCall,
    ToolResult,
    RagFinalAnswer,
    ToolFinalAnswer,
    McqEvaluation,
    RagEvaluation,
    ToolEvaluation,
    McqScenarioCompleted,
    ScenarioCompleted,
    TraceError,
]

_PAYLOADS_BY_EVENT: dict[TraceEventType, tuple[type, ...]] = {
    TraceEventType.SCENARIO_STARTED: (ScenarioStarted,),
    TraceEventType.RETRIEVAL_QUERY: (RetrievalQuery,),
    TraceEventType.RETRIEVAL_RESULT: (RetrievalResult,),
    TraceEventType.MODEL_REQUEST: (McqModelRequest, RagModelRequest, ToolModelRequest),
    TraceEventType.MODEL_RESPONSE: (
        McqModelResponse,
        RagModelResponse,
        ToolModelResponse,
    ),
    TraceEventType.TOOL_CALL: (ToolCall,),
    TraceEventType.TOOL_RESULT: (ToolResult,),
    TraceEventType.FINAL_ANSWER: (RagFinalAnswer, ToolFinalAnswer),
    TraceEventType.TASK_EVALUATION: (McqEvaluation, RagEvaluation, ToolEvaluation),
    TraceEventType.SCENARIO_COMPLETED: (McqScenarioCompleted, ScenarioCompleted),
    TraceEventType.ERROR: (TraceError,),
}


def allowed_payloads(event_type: TraceEventType) -> tuple[type, ...]:
    """Return the payload classes accepted for one event type."""
    return _PAYLOADS_BY_EVENT[event_type]


def all_payload_types() -> tuple[type, ...]:
    """Return every registered payload class once, in registration order."""
    seen: dict[type, None] = {}
    for payloads in _PAYLOADS_BY_EVENT.values():
        for payload in payloads:
            seen.setdefault(payload, None)
    return tuple(seen)


# --- Envelope and recorders -------------------------------------------------


@dataclass(frozen=True)
class TraceEvent:
    sequence: int
    event_type: TraceEventType
    timestamp: str
    elapsed_ms: float | None
    run_id: str
    sample_id: str | None
    model: str | None
    data: TracePayload

    def to_dict(self) -> dict[str, object]:
        return serialize_trace_event(self)


class TraceRecorder(Protocol):
    family: TraceFamily

    def record(
        self,
        event_type: TraceEventType,
        *,
        run_id: str,
        data: TracePayload,
        sample_id: str | None = None,
        model: str | None = None,
    ) -> TraceEvent:
        """Record and return one ordered trace event."""
        ...

    def events(self) -> tuple[TraceEvent, ...]:
        """Return recorded events in deterministic sequence order."""
        ...


TraceRecorderFactory = Callable[[], TraceRecorder]


class TraceEventBuilder:
    """Assign sequence numbers, timestamps and per-scenario elapsed time.

    ``elapsed_ms`` is measured with the injected monotonic clock from the most
    recent ``scenario_started`` event of the same ``(sample_id, model)``; it is
    null for events outside a started scenario. A builder belongs to one
    family and rejects payloads of other families as programming errors.
    """

    def __init__(
        self,
        *,
        family: TraceFamily,
        clock: Callable[[], str] = utc_now,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(family, TraceFamily):
            raise TypeError("trace recorder family must be a TraceFamily")
        self.family = family
        self._clock = clock
        self._monotonic = monotonic
        self._sequence = 0
        self._scenario_starts: dict[tuple[str | None, str | None], float] = {}

    def build(
        self,
        event_type: TraceEventType,
        *,
        run_id: str,
        data: TracePayload,
        sample_id: str | None,
        model: str | None,
    ) -> TraceEvent:
        if not isinstance(event_type, TraceEventType):
            raise TypeError("trace event type is invalid")
        if type(data) not in _PAYLOADS_BY_EVENT[event_type]:
            raise TypeError(
                f"payload {type(data).__name__} is not allowed for {event_type.value}"
            )
        if self.family not in type(data).families:
            raise TypeError(
                f"payload {type(data).__name__} does not belong to the "
                f"{self.family.value} trace family"
            )

        now = self._monotonic()
        key = (sample_id, model)
        starts_scenario = (
            event_type is TraceEventType.SCENARIO_STARTED and sample_id is not None
        )
        if starts_scenario:
            started: float | None = now
        else:
            started = self._scenario_starts.get(key) if sample_id is not None else None
        elapsed_ms = None if started is None else max(0.0, (now - started) * 1000)

        event = TraceEvent(
            sequence=self._sequence + 1,
            event_type=event_type,
            timestamp=self._clock(),
            elapsed_ms=elapsed_ms,
            run_id=run_id,
            sample_id=_sanitize_identifier(sample_id),
            model=_sanitize_identifier(model),
            data=data,
        )
        # Validate before changing state so an invalid event consumes no
        # sequence number and does not restart a scenario.
        serialize_trace_event(event)
        self._sequence = event.sequence
        if starts_scenario:
            self._scenario_starts[key] = now
        return event


class InMemoryTraceRecorder:
    def __init__(
        self,
        *,
        family: TraceFamily,
        clock: Callable[[], str] = utc_now,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._builder = TraceEventBuilder(
            family=family, clock=clock, monotonic=monotonic
        )
        self.family = family
        self._events: list[TraceEvent] = []

    def record(
        self,
        event_type: TraceEventType,
        *,
        run_id: str,
        data: TracePayload,
        sample_id: str | None = None,
        model: str | None = None,
    ) -> TraceEvent:
        event = self._builder.build(
            event_type,
            run_id=run_id,
            data=data,
            sample_id=sample_id,
            model=model,
        )
        self._events.append(event)
        return event

    def events(self) -> tuple[TraceEvent, ...]:
        return tuple(self._events)


def _sanitize_identifier(value: str | None) -> str | None:
    if value is None:
        return None
    if PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute():
        return "[REDACTED_PATH]"
    return value


# --- Serialization ----------------------------------------------------------


@cache
def _payload_field_kinds(payload_type: type) -> tuple[tuple[str, type, bool], ...]:
    """Return (name, scalar type, nonnegative) for every payload field."""
    hints = get_type_hints(payload_type)
    kinds: list[tuple[str, type, bool]] = []
    for item in fields(payload_type):
        hint = hints[item.name]
        scalars = [arg for arg in get_args(hint) if arg is not type(None)]
        if get_origin(hint) is None or len(scalars) != 1:
            raise AssertionError(f"trace field {item.name} must be Optional[scalar]")
        scalar = scalars[0]
        if scalar not in (str, int, float, bool):
            raise AssertionError(f"trace field {item.name} has unsupported type")
        kinds.append((item.name, scalar, bool(item.metadata.get("nonnegative"))))
    return tuple(kinds)


def payload_fields(payload_type: type) -> tuple[str, ...]:
    """Return the exact serialized field names of one payload class."""
    return tuple(name for name, _, _ in _payload_field_kinds(payload_type))


def serialize_trace_event(event: TraceEvent) -> dict[str, object]:
    """Return the fixed, sanitized trace artifact representation."""

    if type(event) is not TraceEvent:
        raise TypeError("trace artifact values must use TraceEvent")
    if not isinstance(event.event_type, TraceEventType):
        raise TypeError("trace event type is invalid")
    if type(event.data) not in _PAYLOADS_BY_EVENT[event.event_type]:
        raise TypeError(
            f"payload {type(event.data).__name__} is not allowed for "
            f"{event.event_type.value}"
        )
    if type(event.sequence) is not int or event.sequence < 1:
        raise TypeError("trace event sequence must be a positive integer")

    serialized_data: dict[str, object] = {}
    for name, scalar, nonnegative in _payload_field_kinds(type(event.data)):
        serialized_data[name] = _serialize_value(
            getattr(event.data, name), scalar, nonnegative
        )

    serialized: dict[str, object] = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "sequence": event.sequence,
        "event_type": _sanitize_string(event.event_type.value),
        "timestamp": _sanitize_string(_require_string(event.timestamp)),
        "elapsed_ms": _serialize_value(event.elapsed_ms, float, True),
        "run_id": _sanitize_string(_require_string(event.run_id)),
        "sample_id": _serialize_value(event.sample_id, str, False),
        "model": _serialize_value(event.model, str, False),
        "data": serialized_data,
    }
    if set(serialized) != TRACE_EVENT_FIELDS:
        raise AssertionError("trace event allowlist is inconsistent")
    return serialized


def _require_string(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("trace string fields must contain strings")
    return value


def _serialize_value(value: object, scalar: type, nonnegative: bool) -> object:
    if value is None:
        return None
    if scalar is str:
        return _sanitize_string(_require_string(value))
    if scalar is bool:
        if type(value) is not bool:
            raise TypeError("trace boolean fields must contain booleans")
        return value
    if scalar is int:
        if type(value) is not int:
            raise TypeError("trace integer fields must contain integers")
        if nonnegative and value < 0:
            raise ValueError("trace count fields must be nonnegative.")
        return value
    # float fields accept int or float, never bool, and must be finite.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("trace numeric fields must contain numbers")
    if not math.isfinite(value):
        raise ValueError("trace numeric fields must be finite.")
    if nonnegative and value < 0:
        raise ValueError("trace elapsed time must be nonnegative.")
    return value


def _sanitize_string(value: str) -> str:
    sanitized = _AUTHORIZATION_PATTERN.sub("[REDACTED]", value)
    sanitized = _SECRET_ASSIGNMENT_PATTERN.sub("[REDACTED]", sanitized)
    sanitized = _BEARER_PATTERN.sub("[REDACTED]", sanitized)
    if (
        PureWindowsPath(sanitized).is_absolute()
        or PurePosixPath(sanitized).is_absolute()
        or _WINDOWS_PATH_PATTERN.search(sanitized)
        or _POSIX_PATH_PATTERN.search(sanitized)
    ):
        return "[REDACTED_PATH]"
    if len(sanitized) > MAX_TRACE_STRING_LENGTH:
        return sanitized[: MAX_TRACE_STRING_LENGTH - 3] + "..."
    return sanitized
