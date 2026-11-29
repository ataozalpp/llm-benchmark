"""Tool-run trace.jsonl on the shared schema: order, latency reuse, safety."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from llm_benchmark.tool_use.artifacts import ToolArtifactWriter
from llm_benchmark.tool_use.builtin_tools import create_example_tool_registry
from llm_benchmark.tool_use.conversation import ToolConversation, UserMessage
from llm_benchmark.tool_use.demo_provider import DemoToolProvider
from llm_benchmark.tool_use.evaluation import ToolNecessity, TrajectoryErrorCategory
from llm_benchmark.tool_use.loop import (
    ToolLoopResult,
    ToolLoopStopReason,
    run_tool_loop,
)
from llm_benchmark.tool_use.run_config import ToolRunConfig
from llm_benchmark.tool_use.run_service import run_tool_benchmark
from llm_benchmark.tool_use.runtime import ToolCall as RuntimeToolCall
from llm_benchmark.tool_use.runtime import ToolRuntime
from llm_benchmark.tool_use.scenario_requests import build_tool_scenario_request
from llm_benchmark.tool_use.scenarios import create_example_tool_scenarios
from llm_benchmark.tool_use.suite import _evaluation_payload, _loop_event
from llm_benchmark.trace import (
    MAX_TRACE_STRING_LENGTH,
    InMemoryTraceRecorder,
    ToolCall,
    ToolResult,
    TraceEventType,
    TraceFamily,
)
from llm_benchmark.trace_storage import JsonlTraceWriter

TOOL_CASE_ORDER = [
    "scenario_started",
    "model_request",
    "model_response",
    "tool_call",
    "tool_result",
    "model_request",
    "model_response",
    "final_answer",
    "task_evaluation",
    "scenario_completed",
]
DIRECT_CASE_ORDER = [
    "scenario_started",
    "model_request",
    "model_response",
    "final_answer",
    "task_evaluation",
    "scenario_completed",
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def grouped(rows):
    result: dict[str, list[dict]] = {}
    for row in rows:
        result.setdefault(row["sample_id"], []).append(row)
    return result


# --- Shared schema, order and payloads ---------------------------------------


def test_tool_trace_uses_shared_schema_and_suite_owned_boundaries(tmp_path):
    directory, _ = run_tool_benchmark(ToolRunConfig(output_dir=tmp_path))
    rows = read_lines(directory / "trace.jsonl")
    by_case = grouped(rows)

    assert all(row["schema_version"] == 2 for row in rows)
    assert all("case_id" not in row for row in rows)
    assert all(row["model"] is None for row in rows)
    assert [e["event_type"] for e in by_case["calculator-multiply"]] == TOOL_CASE_ORDER
    assert [e["event_type"] for e in by_case["direct-answer"]] == DIRECT_CASE_ORDER
    for events in by_case.values():
        assert events[0]["elapsed_ms"] == 0.0
        assert events[0]["data"] == {"provider": None, "task_type": "tool"}


def test_tool_payloads_keep_existing_information(tmp_path):
    directory, _ = run_tool_benchmark(ToolRunConfig(output_dir=tmp_path))
    events = grouped(read_lines(directory / "trace.jsonl"))["calculator-multiply"]
    by_type: dict[str, list[dict]] = {}
    for event in events:
        by_type.setdefault(event["event_type"], []).append(event["data"])

    assert [d["turn"] for d in by_type["model_request"]] == [1, 2]
    assert set(by_type["model_response"][0]) == {
        "request_status",
        "error_type",
        "normalization_error_type",
        "loop_latency_ms",
    }
    assert by_type["model_response"][0]["request_status"] == "succeeded"
    (call,) = by_type["tool_call"]
    (result,) = by_type["tool_result"]
    assert call["tool_name"] == result["tool_name"] == "calculator"
    assert call["call_id"] == result["call_id"]
    assert result["tool_status"] == "succeeded"
    assert result["error_type"] is None
    assert by_type["final_answer"] == [{}]
    assert by_type["scenario_completed"] == [{"stop_reason": "final_response"}]
    assert by_type["task_evaluation"] == [
        {
            "tool_necessity": "required",
            "trajectory_error": None,
            "matched_trajectory_index": 0,
            "tool_sequence_match": True,
            "arguments_match": True,
            "final_answer_match": True,
        }
    ]
    assert "is_correct" not in by_type["task_evaluation"][0]


def test_tool_trace_never_contains_arguments_outputs_or_text(tmp_path):
    directory, _ = run_tool_benchmark(ToolRunConfig(output_dir=tmp_path))
    text = (directory / "trace.jsonl").read_text(encoding="utf-8")

    for forbidden in ('"arguments"', '"output"', '"content"', '"final_text"', "Return exactly"):
        assert forbidden not in text


def test_no_final_answer_event_without_a_final_response(tmp_path, monkeypatch):
    from llm_benchmark.tool_use.provider_models import (
        ToolProviderErrorCode,
        ToolProviderResult,
        ToolProviderStatus,
    )

    def fail(self, request):
        return ToolProviderResult(
            status=ToolProviderStatus.REQUEST_FAILED,
            error_code=ToolProviderErrorCode.TIMEOUT,
        )

    monkeypatch.setattr(DemoToolProvider, "generate_tool_conversation", fail)
    directory, _ = run_tool_benchmark(ToolRunConfig(output_dir=tmp_path))
    events = grouped(read_lines(directory / "trace.jsonl"))["direct-answer"]

    assert [e["event_type"] for e in events] == [
        "scenario_started",
        "model_request",
        "model_response",
        "task_evaluation",
        "scenario_completed",
    ]
    assert events[2]["data"]["request_status"] == "request_failed"
    assert events[2]["data"]["error_type"] == "timeout"
    assert events[-1]["data"] == {"stop_reason": "provider_failed"}


# --- trajectory_error round-trip --------------------------------------------


def _evaluation(trajectory_error):
    return SimpleNamespace(
        tool_necessity=ToolNecessity.REQUIRED,
        trajectory_error=trajectory_error,
        matched_trajectory_index=None,
        tool_sequence_match=False,
        arguments_match=None,
        final_answer_match=None,
    )


@pytest.mark.parametrize(
    "category", [*TrajectoryErrorCategory, None], ids=lambda c: str(c)
)
def test_trajectory_error_round_trips_through_the_trace(category):
    recorder = InMemoryTraceRecorder(family=TraceFamily.TOOL)
    event = recorder.record(
        TraceEventType.TASK_EVALUATION,
        run_id="run-1",
        sample_id="case",
        data=_evaluation_payload(_evaluation(category)),
    )
    serialized = json.loads(json.dumps(event.to_dict()))

    expected = None if category is None else category.value
    assert serialized["data"]["trajectory_error"] == expected
    if category is not None:
        assert TrajectoryErrorCategory(serialized["data"]["trajectory_error"]) is category


def test_unknown_loop_event_kind_is_rejected():
    with pytest.raises(ValueError, match="Unknown tool loop event"):
        _loop_event("scenario_completed", {"stop_reason": "x"})
    with pytest.raises(TypeError):
        _loop_event("tool_call", {"call_id": "a", "tool_name": "b", "arguments": {}})


# --- loop_latency_ms: single measurement point ------------------------------


def test_trace_loop_latency_equals_results_loop_latency(tmp_path):
    directory, _ = run_tool_benchmark(ToolRunConfig(output_dir=tmp_path))
    by_case = grouped(read_lines(directory / "trace.jsonl"))

    for row in read_lines(directory / "results.jsonl"):
        events = by_case[row["case_id"]]
        responses = [e["data"] for e in events if e["event_type"] == "model_response"]
        tools = [e["data"] for e in events if e["event_type"] == "tool_result"]
        assert [d["loop_latency_ms"] for d in responses] == [
            o["loop_latency_ms"] for o in row["provider_outcomes"]
        ]
        assert [d["loop_latency_ms"] for d in tools] == [
            o["loop_latency_ms"] for o in row["tool_outcomes"]
        ]
        assert all(o["loop_latency_ms"] >= 0 for o in row["provider_outcomes"])
        assert row["schema_version"] == 3
        # Transport telemetry stays separate and unchanged.
        assert row["provider_telemetry"] == [None] * len(row["provider_outcomes"])


def test_loop_measures_provider_and_tool_spans_once():
    now = [0.0]
    registry = create_example_tool_registry()
    case = create_example_tool_scenarios()[0]
    runtime = ToolRuntime(registry)
    observed: list[tuple[str, dict]] = []

    class TimedProvider(DemoToolProvider):
        def generate_tool_conversation(self, request):
            now[0] += 2.0
            return super().generate_tool_conversation(request)

    class TimedExecutor:
        def execute(self, call):
            now[0] += 3.0
            return runtime.execute(call)

    result = run_tool_loop(
        provider=TimedProvider(),
        request=build_tool_scenario_request(scenario=case, registry=registry),
        policy=case.policy,
        executor=TimedExecutor(),
        latency_clock=lambda: now[0],
        observer=lambda kind, data: observed.append((kind, data)),
    )

    assert result.stop_reason is ToolLoopStopReason.FINAL_RESPONSE
    assert result.provider_loop_latencies_ms == (2000.0, 2000.0)
    assert result.tool_loop_latencies_ms == (3000.0,)
    assert [d["loop_latency_ms"] for k, d in observed if k == "model_response"] == [
        2000.0,
        2000.0,
    ]
    assert [d["loop_latency_ms"] for k, d in observed if k == "tool_result"] == [3000.0]


def test_wall_budget_clock_and_latency_clock_are_independent():
    wall = [0.0]
    latency = [0.0]
    registry = create_example_tool_registry()
    case = create_example_tool_scenarios()[0]

    class Provider(DemoToolProvider):
        def generate_tool_conversation(self, request):
            wall[0] += 0.5  # stays within the 1 s budget on the wall clock
            latency[0] += 0.004
            return super().generate_tool_conversation(request)

    result = run_tool_loop(
        provider=Provider(),
        request=build_tool_scenario_request(scenario=case, registry=registry),
        policy=replace(case.policy, max_wall_time_seconds=1.0),
        clock=lambda: wall[0],
        latency_clock=lambda: latency[0],
    )

    # Budget follows the wall clock (2 x 0.5 s reaches 1 s before turn 3 is needed),
    # latencies follow only the latency clock.
    assert result.provider_loop_latencies_ms == pytest.approx((4.0, 4.0))
    assert result.tool_loop_latencies_ms == (0.0,)


def test_default_clocks_are_monotonic_for_budget_and_perf_counter_for_latency(
    monkeypatch,
):
    import llm_benchmark.tool_use.loop as loop_module

    calls = {"monotonic": 0, "perf_counter": 0}

    def counted(name):
        def clock():
            calls[name] += 1
            return float(calls[name])

        return clock

    monkeypatch.setattr(
        loop_module,
        "time",
        SimpleNamespace(
            monotonic=counted("monotonic"), perf_counter=counted("perf_counter")
        ),
    )
    registry = create_example_tool_registry()
    case = create_example_tool_scenarios()[0]

    result = run_tool_loop(
        provider=DemoToolProvider(),
        request=build_tool_scenario_request(scenario=case, registry=registry),
        policy=case.policy,
    )

    # Two provider turns and one tool call, each read at start and end.
    assert calls["perf_counter"] == 6
    assert calls["monotonic"] >= 1
    assert result.provider_loop_latencies_ms == (1000.0, 1000.0)
    assert result.tool_loop_latencies_ms == (1000.0,)


@pytest.mark.parametrize(
    ("provider", "tool"),
    [((1.0,), None), (None, (1.0,)), ((-1.0,), ()), ((float("nan"),), ()), ((True,), ())],
)
def test_loop_result_rejects_misaligned_or_invalid_latencies(provider, tool):
    conversation = ToolConversation((UserMessage("Synthetic"),))
    with pytest.raises(ValueError, match="latencies"):
        ToolLoopResult(
            ToolLoopStopReason.PROVIDER_TURN_LIMIT,
            conversation,
            (),
            (),
            provider_loop_latencies_ms=provider,
            tool_loop_latencies_ms=tool,
        )


def test_loop_result_equality_ignores_measured_latencies():
    conversation = ToolConversation((UserMessage("Synthetic"),))
    first = ToolLoopResult(
        ToolLoopStopReason.PROVIDER_TURN_LIMIT, conversation, (), (),
        provider_loop_latencies_ms=(), tool_loop_latencies_ms=(),
    )
    second = ToolLoopResult(ToolLoopStopReason.PROVIDER_TURN_LIMIT, conversation, (), ())

    assert first == second


def test_loop_result_without_measurements_writes_null_latencies():
    from llm_benchmark.tool_use.run_service import _aligned

    assert _aligned(None, 2) == (None, None)
    assert _aligned((1.0, 2.0), 2) == (1.0, 2.0)


# --- call_id safety ----------------------------------------------------------


@pytest.mark.parametrize(
    "unsafe_call_id",
    [
        "Authorization: Bearer secret-value",
        r"C:\private\file",
        "/home/person/file",
        "x" * 129,
    ],
)
def test_runtime_rejects_unsafe_call_ids_before_they_reach_the_trace(unsafe_call_id):
    with pytest.raises(ValueError, match="tool call ID"):
        RuntimeToolCall(call_id=unsafe_call_id, tool_name="calculator", arguments={})


@pytest.mark.parametrize(
    "unsafe_call_id",
    ["Authorization: Bearer secret-value", r"C:\private\file", "/home/person/file"],
)
def test_tool_trace_redacts_call_ids_defensively(unsafe_call_id):
    recorder = InMemoryTraceRecorder(family=TraceFamily.TOOL)
    for event_type, payload in (
        (TraceEventType.TOOL_CALL, ToolCall(call_id=unsafe_call_id, tool_name="t")),
        (TraceEventType.TOOL_RESULT, ToolResult(call_id=unsafe_call_id, tool_name="t")),
    ):
        text = json.dumps(
            recorder.record(event_type, run_id="r", data=payload).to_dict()
        )
        assert "secret-value" not in text
        assert "private" not in text and "/home/person" not in text


def test_tool_trace_bounds_call_id_length():
    recorder = InMemoryTraceRecorder(family=TraceFamily.TOOL)
    event = recorder.record(
        TraceEventType.TOOL_CALL,
        run_id="r",
        data=ToolCall(call_id="c" * 1000, tool_name="t"),
    )

    assert len(event.to_dict()["data"]["call_id"]) == MAX_TRACE_STRING_LENGTH


# --- trace_status and best-effort persistence -------------------------------


def _capture_manifests(monkeypatch):
    original = ToolArtifactWriter.write_json
    manifests: list[dict] = []

    def capture(self, name, value):
        if name == "manifest.json":
            manifests.append(json.loads(json.dumps(value)))
        original(self, name, value)

    monkeypatch.setattr(ToolArtifactWriter, "write_json", capture)
    return manifests


def test_trace_status_is_null_until_the_terminal_manifest(tmp_path, monkeypatch):
    manifests = _capture_manifests(monkeypatch)

    run_tool_benchmark(ToolRunConfig(output_dir=tmp_path))

    assert manifests[0]["status"] == "running"
    assert all(m["trace_status"] is None for m in manifests[:-1])
    assert manifests[-1]["status"] == "completed"
    assert manifests[-1]["trace_status"] == "complete"


def test_trace_write_failure_marks_trace_incomplete_without_failing(
    tmp_path, monkeypatch
):
    original = JsonlTraceWriter.append
    calls = []

    def fail_fourth(self, event):
        calls.append(event.sequence)
        if len(calls) == 4:
            raise OSError("trace disk full")
        original(self, event)

    monkeypatch.setattr(JsonlTraceWriter, "append", fail_fourth)
    directory, summary = run_tool_benchmark(ToolRunConfig(output_dir=tmp_path))
    manifest = read_json(directory / "manifest.json")

    assert manifest["status"] == "completed"
    assert manifest["trace_status"] == "incomplete"
    assert summary["case_count"] == 2
    assert len(read_lines(directory / "results.jsonl")) == 2
    assert len(read_lines(directory / "trace.jsonl")) == 3


def test_failed_run_has_terminal_trace_status_and_no_scenario_completion(
    tmp_path, monkeypatch
):
    def fail(self, name, value):
        raise OSError("disk full")

    monkeypatch.setattr(ToolArtifactWriter, "append", fail)
    with pytest.raises(RuntimeError, match="Tool run failed"):
        run_tool_benchmark(ToolRunConfig(output_dir=tmp_path))

    directory = next(tmp_path.iterdir())
    manifest = read_json(directory / "manifest.json")
    rows = read_lines(directory / "trace.jsonl")
    assert manifest["status"] == "failed"
    assert manifest["trace_status"] == "complete"
    assert rows[-1]["event_type"] == "task_evaluation"
    assert "scenario_completed" not in {row["event_type"] for row in rows}
