import json
from dataclasses import FrozenInstanceError, fields
from itertools import count

import pytest

from llm_benchmark.storage import write_jsonl
from llm_benchmark.trace import (
    MAX_TRACE_STRING_LENGTH,
    TRACE_EVENT_FIELDS,
    TRACE_SCHEMA_VERSION,
    InMemoryTraceRecorder,
    McqEvaluation,
    McqModelRequest,
    McqModelResponse,
    McqScenarioCompleted,
    RetrievalQuery,
    RetrievalResult,
    ScenarioStarted,
    ToolFinalAnswer,
    ToolModelRequest,
    TraceError,
    TraceEvent,
    TraceEventType,
    TraceFamily,
    all_payload_types,
    allowed_payloads,
    payload_fields,
    serialize_trace_event,
)
from llm_benchmark.trace import _payload_field_kinds as payload_field_kinds

TIMESTAMP = "2026-09-01T10:00:00+00:00"


def _event_type_for(payload_type: type) -> TraceEventType:
    return next(
        event_type
        for event_type in TraceEventType
        if payload_type in allowed_payloads(event_type)
    )


def _direct_event(payload: object, **envelope: object) -> TraceEvent:
    values: dict[str, object] = {
        "sequence": 1,
        "event_type": _event_type_for(type(payload)),
        "timestamp": TIMESTAMP,
        "elapsed_ms": None,
        "run_id": "run-1",
        "sample_id": "sample-1",
        "model": "model-1",
        "data": payload,
    }
    values.update(envelope)
    return TraceEvent(**values)  # type: ignore[arg-type]


def _fields_of_kind(scalar: type) -> list[tuple[type, str]]:
    return [
        (payload_type, name)
        for payload_type in all_payload_types()
        for name, kind, _ in payload_field_kinds(payload_type)
        if kind is scalar
    ]


STRING_FIELDS = _fields_of_kind(str)
INT_FIELDS = _fields_of_kind(int)
FLOAT_FIELDS = _fields_of_kind(float)
BOOL_FIELDS = _fields_of_kind(bool)
COUNT_FIELDS = [
    (payload_type, name)
    for payload_type in all_payload_types()
    for name, kind, nonnegative in payload_field_kinds(payload_type)
    if kind is int and nonnegative
]


def _field_id(value: object) -> str:
    if isinstance(value, tuple):
        payload_type, name = value
        return f"{payload_type.__name__}.{name}"
    return repr(value)


# --- Recorder ----------------------------------------------------------------


def test_in_memory_trace_recorder_preserves_event_order() -> None:
    recorder = InMemoryTraceRecorder(family=TraceFamily.MCQ, clock=lambda: TIMESTAMP)

    first = recorder.record(
        TraceEventType.SCENARIO_STARTED,
        run_id="run-1",
        sample_id="sample-1",
        model="model-1",
        data=ScenarioStarted(),
    )
    second = recorder.record(
        TraceEventType.MODEL_REQUEST,
        run_id="run-1",
        sample_id="sample-1",
        model="model-1",
        data=McqModelRequest(),
    )

    assert first.sequence == 1
    assert second.sequence == 2
    assert recorder.events() == (first, second)


def test_trace_recorder_uses_injected_clock() -> None:
    recorder = InMemoryTraceRecorder(family=TraceFamily.MCQ, clock=lambda: TIMESTAMP)

    event = recorder.record(
        TraceEventType.SCENARIO_STARTED, run_id="run-1", data=ScenarioStarted()
    )

    assert event.timestamp == TIMESTAMP


def test_trace_event_and_typed_payload_are_frozen() -> None:
    data = McqModelResponse(request_status="succeeded")
    event = InMemoryTraceRecorder(family=TraceFamily.MCQ).record(
        TraceEventType.MODEL_RESPONSE, run_id="run-1", data=data
    )

    with pytest.raises(FrozenInstanceError):
        event.sequence = 99  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        data.request_status = "failed"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("identifier", "field"),
    [
        (r"C:\Users\person\sample.jsonl", "sample_id"),
        ("/home/person/model.gguf", "model"),
    ],
)
def test_trace_redacts_absolute_path_identifiers(identifier: str, field: str) -> None:
    event = InMemoryTraceRecorder(family=TraceFamily.MCQ).record(
        TraceEventType.SCENARIO_STARTED,
        run_id="run-1",
        sample_id=identifier if field == "sample_id" else "sample-1",
        model=identifier if field == "model" else "model-1",
        data=ScenarioStarted(),
    )

    assert getattr(event, field) == "[REDACTED_PATH]"
    assert identifier not in json.dumps(event.to_dict())


def test_elapsed_ms_is_relative_to_scenario_start_on_monotonic_clock() -> None:
    ticks = iter([100.0, 100.25, 100.75, 200.0, 200.5, 300.0])
    recorder = InMemoryTraceRecorder(family=TraceFamily.MCQ, clock=lambda: TIMESTAMP, monotonic=lambda: next(ticks))

    def record(event_type: TraceEventType, data: object, sample: str | None) -> TraceEvent:
        return recorder.record(
            event_type, run_id="run-1", sample_id=sample, model="m", data=data
        )

    started = record(TraceEventType.SCENARIO_STARTED, ScenarioStarted(), "s1")
    request = record(TraceEventType.MODEL_REQUEST, McqModelRequest(), "s1")
    completed = record(TraceEventType.SCENARIO_COMPLETED, McqScenarioCompleted(), "s1")
    restarted = record(TraceEventType.SCENARIO_STARTED, ScenarioStarted(), "s2")
    second = record(TraceEventType.MODEL_REQUEST, McqModelRequest(), "s2")
    unscoped = record(TraceEventType.ERROR, TraceError(), None)

    assert started.elapsed_ms == 0.0
    assert request.elapsed_ms == 250.0
    assert completed.elapsed_ms == 750.0
    assert restarted.elapsed_ms == 0.0
    assert second.elapsed_ms == 500.0
    assert unscoped.elapsed_ms is None


def test_elapsed_ms_is_null_before_any_scenario_start() -> None:
    event = InMemoryTraceRecorder(family=TraceFamily.MCQ).record(
        TraceEventType.MODEL_REQUEST,
        run_id="run-1",
        sample_id="never-started",
        data=McqModelRequest(),
    )

    assert event.elapsed_ms is None


def test_elapsed_ms_is_tracked_per_sample_and_model() -> None:
    ticks = count(start=0.0, step=1.0)
    recorder = InMemoryTraceRecorder(family=TraceFamily.MCQ, monotonic=lambda: next(ticks))

    recorder.record(
        TraceEventType.SCENARIO_STARTED,
        run_id="r",
        sample_id="s",
        model="a",
        data=ScenarioStarted(),
    )
    recorder.record(
        TraceEventType.SCENARIO_STARTED,
        run_id="r",
        sample_id="s",
        model="b",
        data=ScenarioStarted(),
    )
    event = recorder.record(
        TraceEventType.MODEL_REQUEST,
        run_id="r",
        sample_id="s",
        model="a",
        data=McqModelRequest(),
    )

    assert event.elapsed_ms == 2000.0


# --- Payload registry ------------------------------------------------------


@pytest.mark.parametrize("event_type", list(TraceEventType))
def test_every_event_type_has_an_allowed_payload(event_type: TraceEventType) -> None:
    assert allowed_payloads(event_type)


def test_every_payload_is_a_frozen_dataclass_of_optional_scalars() -> None:
    for payload_type in all_payload_types():
        instance = payload_type()
        assert all(getattr(instance, item.name) is None for item in fields(instance))
        payload_field_kinds(payload_type)  # raises for unsupported declarations


MISMATCHED = [
    (event_type, payload_type)
    for event_type in TraceEventType
    for payload_type in all_payload_types()
    if payload_type not in allowed_payloads(event_type)
]


@pytest.mark.parametrize(
    ("event_type", "payload_type"),
    MISMATCHED,
    ids=[f"{e.value}-{p.__name__}" for e, p in MISMATCHED],
)
def test_wrong_payload_is_rejected(event_type: TraceEventType, payload_type: type) -> None:
    with pytest.raises(TypeError, match="not allowed"):
        InMemoryTraceRecorder(family=TraceFamily.MCQ).record(event_type, run_id="r", data=payload_type())

    event = _direct_event(payload_type(), event_type=event_type)
    with pytest.raises(TypeError, match="not allowed"):
        serialize_trace_event(event)


@pytest.mark.parametrize("payload", [object(), None, {"stage": "x"}])
def test_non_payload_values_are_rejected(payload: object) -> None:
    with pytest.raises(TypeError, match="not allowed"):
        InMemoryTraceRecorder(family=TraceFamily.MCQ).record(TraceEventType.ERROR, run_id="r", data=payload)  # type: ignore[arg-type]


# --- Families ----------------------------------------------------------------

FAMILY_EVENTS = {
    TraceFamily.MCQ: {
        TraceEventType.SCENARIO_STARTED,
        TraceEventType.MODEL_REQUEST,
        TraceEventType.MODEL_RESPONSE,
        TraceEventType.TASK_EVALUATION,
        TraceEventType.SCENARIO_COMPLETED,
        TraceEventType.ERROR,
    },
    TraceFamily.RAG: {
        TraceEventType.SCENARIO_STARTED,
        TraceEventType.RETRIEVAL_QUERY,
        TraceEventType.RETRIEVAL_RESULT,
        TraceEventType.MODEL_REQUEST,
        TraceEventType.MODEL_RESPONSE,
        TraceEventType.FINAL_ANSWER,
        TraceEventType.TASK_EVALUATION,
        TraceEventType.SCENARIO_COMPLETED,
        TraceEventType.ERROR,
    },
    TraceFamily.TOOL: {
        TraceEventType.SCENARIO_STARTED,
        TraceEventType.MODEL_REQUEST,
        TraceEventType.MODEL_RESPONSE,
        TraceEventType.TOOL_CALL,
        TraceEventType.TOOL_RESULT,
        TraceEventType.FINAL_ANSWER,
        TraceEventType.TASK_EVALUATION,
        TraceEventType.SCENARIO_COMPLETED,
        TraceEventType.ERROR,
    },
}


@pytest.mark.parametrize("payload_type", all_payload_types(), ids=lambda t: t.__name__)
def test_every_payload_declares_its_families(payload_type: type) -> None:
    assert isinstance(payload_type.families, frozenset)
    assert payload_type.families
    assert payload_type.families <= set(TraceFamily)
    assert "families" not in payload_fields(payload_type)


@pytest.mark.parametrize("family", list(TraceFamily))
def test_every_family_has_a_payload_for_each_of_its_events(family: TraceFamily) -> None:
    covered = {
        event_type
        for event_type in TraceEventType
        if any(family in p.families for p in allowed_payloads(event_type))
    }

    assert covered == FAMILY_EVENTS[family]


FOREIGN = [
    (family, event_type, payload_type)
    for family in TraceFamily
    for event_type in TraceEventType
    for payload_type in allowed_payloads(event_type)
    if family not in payload_type.families
]


@pytest.mark.parametrize(
    ("family", "event_type", "payload_type"),
    FOREIGN,
    ids=[f"{f.value}-{e.value}-{p.__name__}" for f, e, p in FOREIGN],
)
def test_recorder_rejects_payloads_of_other_families(
    family: TraceFamily, event_type: TraceEventType, payload_type: type
) -> None:
    recorder = InMemoryTraceRecorder(family=family)

    with pytest.raises(TypeError, match="does not belong"):
        recorder.record(event_type, run_id="r", data=payload_type())
    assert recorder.events() == ()


def test_rag_recorder_rejects_tool_model_request() -> None:
    recorder = InMemoryTraceRecorder(family=TraceFamily.RAG)

    with pytest.raises(TypeError, match="ToolModelRequest does not belong to the rag"):
        recorder.record(
            TraceEventType.MODEL_REQUEST, run_id="r", data=ToolModelRequest(turn=1)
        )


def test_shared_payloads_are_accepted_by_every_family() -> None:
    for family in TraceFamily:
        recorder = InMemoryTraceRecorder(family=family)
        recorder.record(TraceEventType.SCENARIO_STARTED, run_id="r", data=ScenarioStarted())
        recorder.record(TraceEventType.ERROR, run_id="r", data=TraceError())

        assert len(recorder.events()) == 2


@pytest.mark.parametrize("family", ["rag", None, 1])
def test_recorder_requires_a_trace_family(family: object) -> None:
    with pytest.raises(TypeError, match="TraceFamily"):
        InMemoryTraceRecorder(family=family)  # type: ignore[arg-type]


# --- Serializer --------------------------------------------------------------


@pytest.mark.parametrize("payload_type", all_payload_types(), ids=lambda t: t.__name__)
def test_serializer_emits_exact_payload_allowlist(payload_type: type) -> None:
    serialized = serialize_trace_event(_direct_event(payload_type()))

    assert set(serialized) == TRACE_EVENT_FIELDS
    assert serialized["schema_version"] == TRACE_SCHEMA_VERSION == 2
    assert tuple(serialized["data"]) == payload_fields(payload_type)
    assert all(value is None for value in serialized["data"].values())


def test_serializer_preserves_normal_values() -> None:
    event = _direct_event(
        McqEvaluation(evaluation_status="correct", is_correct=True),
        elapsed_ms=12.5,
    )

    serialized = serialize_trace_event(event)

    assert serialized == {
        "schema_version": 2,
        "sequence": 1,
        "event_type": "task_evaluation",
        "timestamp": TIMESTAMP,
        "elapsed_ms": 12.5,
        "run_id": "run-1",
        "sample_id": "sample-1",
        "model": "model-1",
        "data": {"evaluation_status": "correct", "is_correct": True},
    }


def test_empty_payload_serializes_to_empty_data() -> None:
    serialized = serialize_trace_event(_direct_event(ToolFinalAnswer()))

    assert serialized["event_type"] == "final_answer"
    assert serialized["data"] == {}


def test_serializer_rejects_non_trace_values() -> None:
    with pytest.raises(TypeError, match="TraceEvent"):
        serialize_trace_event(object())  # type: ignore[arg-type]


@pytest.mark.parametrize("sequence", [0, -1, True, 1.0])
def test_serializer_rejects_invalid_sequence(sequence: object) -> None:
    with pytest.raises(TypeError, match="sequence"):
        serialize_trace_event(_direct_event(TraceError(), sequence=sequence))


@pytest.mark.parametrize("field_ref", INT_FIELDS, ids=_field_id)
@pytest.mark.parametrize("value", [True, False, 1.5, "3"])
def test_integer_fields_reject_non_integers(field_ref: tuple[type, str], value: object) -> None:
    payload_type, name = field_ref
    event = _direct_event(payload_type(**{name: value}))

    with pytest.raises(TypeError, match="integers"):
        serialize_trace_event(event)


@pytest.mark.parametrize("field_ref", BOOL_FIELDS, ids=_field_id)
@pytest.mark.parametrize("value", [0, 1, "true", 1.0])
def test_boolean_fields_reject_non_booleans(field_ref: tuple[type, str], value: object) -> None:
    payload_type, name = field_ref
    event = _direct_event(payload_type(**{name: value}))

    with pytest.raises(TypeError, match="booleans"):
        serialize_trace_event(event)


@pytest.mark.parametrize("field_ref", BOOL_FIELDS, ids=_field_id)
@pytest.mark.parametrize("value", [True, False])
def test_boolean_fields_preserve_booleans(field_ref: tuple[type, str], value: bool) -> None:
    payload_type, name = field_ref
    serialized = serialize_trace_event(_direct_event(payload_type(**{name: value})))

    assert serialized["data"][name] is value


@pytest.mark.parametrize("field_ref", FLOAT_FIELDS, ids=_field_id)
@pytest.mark.parametrize("value", [True, False, "1.5"])
def test_float_fields_reject_booleans_and_strings(
    field_ref: tuple[type, str], value: object
) -> None:
    payload_type, name = field_ref
    event = _direct_event(payload_type(**{name: value}))

    with pytest.raises(TypeError, match="numbers"):
        serialize_trace_event(event)


@pytest.mark.parametrize("field_ref", FLOAT_FIELDS, ids=_field_id)
@pytest.mark.parametrize("value", [0, 7, 12.5])
def test_float_fields_accept_finite_numbers(
    field_ref: tuple[type, str], value: float
) -> None:
    payload_type, name = field_ref
    serialized = serialize_trace_event(_direct_event(payload_type(**{name: value})))

    assert serialized["data"][name] == value


@pytest.mark.parametrize("field_ref", FLOAT_FIELDS, ids=_field_id)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_float_fields_reject_non_finite_values(
    field_ref: tuple[type, str], value: float
) -> None:
    payload_type, name = field_ref
    event = _direct_event(payload_type(**{name: value}))

    with pytest.raises(ValueError, match="finite"):
        serialize_trace_event(event)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0, True, "1"])
def test_elapsed_ms_rejects_invalid_values(value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        serialize_trace_event(_direct_event(TraceError(), elapsed_ms=value))


@pytest.mark.parametrize("field_ref", COUNT_FIELDS, ids=_field_id)
@pytest.mark.parametrize("value", [None, 0, 3])
def test_count_fields_preserve_valid_values(
    field_ref: tuple[type, str], value: int | None
) -> None:
    payload_type, name = field_ref
    serialized = serialize_trace_event(_direct_event(payload_type(**{name: value})))

    assert serialized["data"][name] == value


@pytest.mark.parametrize("field_ref", COUNT_FIELDS, ids=_field_id)
def test_count_fields_reject_negative_values(field_ref: tuple[type, str]) -> None:
    payload_type, name = field_ref
    event = _direct_event(payload_type(**{name: -1}))

    with pytest.raises(ValueError, match="nonnegative"):
        serialize_trace_event(event)


def test_count_metadata_covers_retrieval_and_rag_counts() -> None:
    names = {name for _, name in COUNT_FIELDS}

    assert {
        "requested_k",
        "retrieved_chunk_count",
        "context_chunk_count",
        "context_char_count",
        "citation_count",
        "matched_trajectory_index",
        "turn",
    } <= names


# --- Field-driven redaction -----------------------------------------------
# Every string field of every registered payload is covered automatically, so a
# newly added field cannot bypass the sanitizer tests.

UNSAFE_PATHS = [
    r"C:\Users\person\private\model.gguf",
    "/home/person/private/model.gguf",
    "failed at C:\\Users\\person\\private\\data.jsonl",
    "failed at /home/person/private/data.jsonl",
    r"\\server\share\private.txt",
]
UNSAFE_CREDENTIALS = [
    "api_key=credential-value",
    "authorization: credential-value",
    "Authorization: Bearer credential-value",
    "Bearer credential-value",
    "token = credential-value",
    "password: credential-value",
    "secret=credential-value",
]
ENVELOPE_STRING_FIELDS = ["timestamp", "run_id", "sample_id", "model"]


def test_string_field_collection_is_not_empty() -> None:
    names = {name for _, name in STRING_FIELDS}

    assert {"call_id", "tool_name", "trajectory_error", "stop_reason"} <= names
    assert {"request_status", "parse_status", "evaluation_status", "stage"} <= names


@pytest.mark.parametrize("field_ref", STRING_FIELDS, ids=_field_id)
@pytest.mark.parametrize("unsafe_value", UNSAFE_PATHS)
def test_every_payload_string_field_redacts_paths(
    field_ref: tuple[type, str], unsafe_value: str
) -> None:
    payload_type, name = field_ref
    serialized = serialize_trace_event(_direct_event(payload_type(**{name: unsafe_value})))

    assert serialized["data"][name] == "[REDACTED_PATH]"
    assert unsafe_value not in json.dumps(serialized)


@pytest.mark.parametrize("field_ref", STRING_FIELDS, ids=_field_id)
@pytest.mark.parametrize("unsafe_value", UNSAFE_CREDENTIALS)
def test_every_payload_string_field_redacts_credentials(
    field_ref: tuple[type, str], unsafe_value: str
) -> None:
    payload_type, name = field_ref
    serialized = serialize_trace_event(_direct_event(payload_type(**{name: unsafe_value})))

    assert "credential-value" not in json.dumps(serialized).lower()
    assert "[REDACTED]" in serialized["data"][name]


@pytest.mark.parametrize("field_ref", STRING_FIELDS, ids=_field_id)
def test_every_payload_string_field_is_bounded(field_ref: tuple[type, str]) -> None:
    payload_type, name = field_ref
    oversized = "x" * (MAX_TRACE_STRING_LENGTH + 100)
    serialized = serialize_trace_event(_direct_event(payload_type(**{name: oversized})))

    assert len(serialized["data"][name]) == MAX_TRACE_STRING_LENGTH
    assert serialized["data"][name].endswith("...")


@pytest.mark.parametrize("field_ref", STRING_FIELDS, ids=_field_id)
@pytest.mark.parametrize("value", [3, True, b"bytes"])
def test_every_payload_string_field_rejects_non_strings(
    field_ref: tuple[type, str], value: object
) -> None:
    payload_type, name = field_ref
    event = _direct_event(payload_type(**{name: value}))

    with pytest.raises(TypeError, match="strings"):
        serialize_trace_event(event)


@pytest.mark.parametrize("name", ENVELOPE_STRING_FIELDS)
@pytest.mark.parametrize("unsafe_value", UNSAFE_PATHS)
def test_envelope_string_fields_redact_paths(name: str, unsafe_value: str) -> None:
    serialized = serialize_trace_event(_direct_event(TraceError(), **{name: unsafe_value}))

    assert serialized[name] == "[REDACTED_PATH]"


@pytest.mark.parametrize("name", ENVELOPE_STRING_FIELDS)
@pytest.mark.parametrize("unsafe_value", UNSAFE_CREDENTIALS)
def test_envelope_string_fields_redact_credentials(name: str, unsafe_value: str) -> None:
    serialized = serialize_trace_event(_direct_event(TraceError(), **{name: unsafe_value}))

    assert "credential-value" not in json.dumps(serialized).lower()


@pytest.mark.parametrize("name", ENVELOPE_STRING_FIELDS)
def test_envelope_string_fields_are_bounded(name: str) -> None:
    oversized = "x" * (MAX_TRACE_STRING_LENGTH + 100)
    serialized = serialize_trace_event(_direct_event(TraceError(), **{name: oversized}))

    assert len(serialized[name]) == MAX_TRACE_STRING_LENGTH


def test_retrieval_payloads_keep_counts_and_latency() -> None:
    query = serialize_trace_event(_direct_event(RetrievalQuery(requested_k=5)))
    result = serialize_trace_event(
        _direct_event(RetrievalResult(retrieved_chunk_count=3, latency_ms=1.5))
    )

    assert query["data"] == {"requested_k": 5}
    assert result["data"] == {"retrieved_chunk_count": 3, "latency_ms": 1.5}


def test_write_jsonl_preserves_utf8_and_cleans_temporary_file(tmp_path) -> None:
    path = tmp_path / "trace.jsonl"

    write_jsonl(path, [{"message": "Türkçe doğrulama"}])

    assert path.read_text(encoding="utf-8") == ('{"message": "Türkçe doğrulama"}\n')
    assert not path.with_suffix(".jsonl.tmp").exists()
