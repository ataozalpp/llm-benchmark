"""Sequential execution of synthetic tool-evaluation scenarios."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from llm_benchmark import trace
from llm_benchmark.tool_use.descriptors import ToolDescriptor
from llm_benchmark.tool_use.evaluation import (
    ToolEvaluationResult,
    evaluate_tool_loop,
)
from llm_benchmark.tool_use.execution import ToolExecutor
from llm_benchmark.tool_use.loop import (
    ConversationProvider,
    ToolLoopResult,
    ToolLoopStopReason,
    run_tool_loop,
)
from llm_benchmark.tool_use.reporting import (
    ToolEvaluationSummary,
    aggregate_tool_evaluations,
)
from llm_benchmark.tool_use.requests import ToolConversationRequest
from llm_benchmark.tool_use.runtime import ToolRegistry
from llm_benchmark.tool_use.scenario_requests import (
    build_descriptor_scenario_request,
    build_tool_scenario_request,
)
from llm_benchmark.tool_use.scenarios import ToolScenario

type ToolTraceObserver = Callable[[str, trace.TraceEventType, trace.TracePayload], None]


@dataclass(frozen=True)
class ToolSuiteResult:
    evaluations: tuple[ToolEvaluationResult, ...] = field(repr=False)

    def __post_init__(self) -> None:
        aggregate_tool_evaluations(self.evaluations)

    @property
    def summary(self) -> ToolEvaluationSummary:
        return aggregate_tool_evaluations(self.evaluations)


def run_tool_suite(
    *,
    scenarios: tuple[ToolScenario, ...],
    registry: ToolRegistry | None = None,
    provider_factory: Callable[[], ConversationProvider],
    descriptors: tuple[ToolDescriptor, ...] = (),
    executor_factory: (Callable[[ToolConversationRequest], ToolExecutor] | None) = None,
    on_case_completed: Callable[
        [ToolScenario, ToolLoopResult, ToolEvaluationResult], None
    ]
    | None = None,
    observer: ToolTraceObserver | None = None,
) -> ToolSuiteResult:
    """Prepare all requests, then execute sequentially.

    Normalized loop outcomes are evaluated; unexpected exceptions propagate
    without returning a partial suite. Factories own provider/executor isolation
    and resource lifetimes; this function does not close acquired resources.
    All requests are prepared before either factory is called.

    The observer receives the case ID and typed trace payloads. The suite owns
    ``scenario_started``, ``final_answer``, ``task_evaluation`` and
    ``scenario_completed``; ``scenario_completed`` follows evaluation and the
    ``on_case_completed`` callback, so it marks a persisted case.
    """

    if type(scenarios) is not tuple:
        raise TypeError("Scenarios must be a tuple.")

    if not scenarios:
        raise ValueError("At least one scenario is required.")

    if any(type(scenario) is not ToolScenario for scenario in scenarios):
        raise TypeError("Invalid scenario.")

    if type(descriptors) is not tuple:
        raise TypeError("Tool descriptors must be a tuple.")

    if registry is not None:
        if type(registry) is not ToolRegistry:
            raise TypeError("Expected a ToolRegistry.")

        if descriptors:
            raise ValueError("Select exactly one suite tool source.")

        if executor_factory is not None:
            raise ValueError("Local suite execution uses the default runtime.")
    else:
        if not descriptors:
            raise ValueError("A suite tool source is required.")

        if not callable(executor_factory):
            raise TypeError("Descriptor suites require an executor factory.")

    if not callable(provider_factory):
        raise TypeError("Provider factory must be callable.")
    for callback in (on_case_completed, observer):
        if callback is not None and not callable(callback):
            raise TypeError("Suite callbacks must be callable.")

    case_ids = tuple(scenario.case_id for scenario in scenarios)

    if len(set(case_ids)) != len(case_ids):
        raise ValueError("Scenario case IDs must be unique within a suite.")

    if registry is not None:
        requests = tuple(
            build_tool_scenario_request(
                scenario=scenario,
                registry=registry,
            )
            for scenario in scenarios
        )
    else:
        requests = tuple(
            build_descriptor_scenario_request(
                scenario=scenario,
                descriptors=descriptors,
            )
            for scenario in scenarios
        )

    evaluations: list[ToolEvaluationResult] = []

    for scenario, request in zip(
        scenarios,
        requests,
        strict=True,
    ):
        executor: ToolExecutor | None = None

        if registry is None:
            if executor_factory is None:
                raise AssertionError(
                    "Validated descriptor suite requires an executor factory."
                )

            executor = executor_factory(request)

            if not callable(getattr(executor, "execute", None)):
                raise TypeError("Executor must support tool execution.")

        provider = provider_factory()

        if not callable(getattr(provider, "generate_tool_conversation", None)):
            raise TypeError("Provider must support tool conversations.")

        case_id = scenario.case_id

        def emit(
            event_type: trace.TraceEventType, payload: trace.TracePayload
        ) -> None:
            if observer is not None:
                observer(case_id, event_type, payload)

        emit(trace.TraceEventType.SCENARIO_STARTED, trace.ScenarioStarted(task_type="tool"))
        loop_result = run_tool_loop(
            provider=provider,
            request=request,
            policy=scenario.policy,
            executor=executor,
            observer=(
                (lambda kind, data: emit(*_loop_event(kind, data)))
                if observer is not None
                else None
            ),
        )

        evaluation = evaluate_tool_loop(
            case=scenario.evaluation,
            result=loop_result,
        )

        if loop_result.stop_reason is ToolLoopStopReason.FINAL_RESPONSE:
            # Marks the final response; its text is never traced.
            emit(trace.TraceEventType.FINAL_ANSWER, trace.ToolFinalAnswer())
        emit(trace.TraceEventType.TASK_EVALUATION, _evaluation_payload(evaluation))

        evaluations.append(evaluation)
        if on_case_completed is not None:
            on_case_completed(scenario, loop_result, evaluation)
        emit(
            trace.TraceEventType.SCENARIO_COMPLETED,
            trace.ScenarioCompleted(stop_reason=loop_result.stop_reason.value),
        )

    return ToolSuiteResult(
        evaluations=tuple(evaluations),
    )


_LOOP_PAYLOADS: dict[str, type] = {
    "model_request": trace.ToolModelRequest,
    "model_response": trace.ToolModelResponse,
    "tool_call": trace.ToolCall,
    "tool_result": trace.ToolResult,
}


def _loop_event(
    kind: str, data: dict[str, object]
) -> tuple[trace.TraceEventType, trace.TracePayload]:
    """Convert loop metadata into a typed payload; unknown keys are errors."""
    payload_type = _LOOP_PAYLOADS.get(kind)
    if payload_type is None:
        raise ValueError(f"Unknown tool loop event: {kind}")
    return trace.TraceEventType(kind), payload_type(**data)


def _evaluation_payload(evaluation: ToolEvaluationResult) -> trace.ToolEvaluation:
    """Separate trajectory signals; no composite correctness flag."""
    return trace.ToolEvaluation(
        tool_necessity=evaluation.tool_necessity.value,
        trajectory_error=(
            evaluation.trajectory_error.value
            if evaluation.trajectory_error is not None
            else None
        ),
        matched_trajectory_index=evaluation.matched_trajectory_index,
        tool_sequence_match=evaluation.tool_sequence_match,
        arguments_match=evaluation.arguments_match,
        final_answer_match=evaluation.final_answer_match,
    )
