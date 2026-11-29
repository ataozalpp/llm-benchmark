"""Contracts for bounded, synchronous tool-loop execution."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from llm_benchmark.tool_use.conversation import (
    AssistantMessage,
    ToolConversation,
    ToolResultMessage,
)
from llm_benchmark.tool_use.execution import ToolExecutionTimeout, ToolExecutor
from llm_benchmark.tool_use.provider_models import (
    ToolProviderResult,
    ToolProviderStatus,
)
from llm_benchmark.tool_use.requests import ToolConversationRequest
from llm_benchmark.tool_use.runtime import (
    ToolRegistry,
    ToolResult,
    ToolRuntime,
)


@dataclass(frozen=True)
class ToolLoopPolicy:
    max_provider_turns: int
    max_tool_calls: int
    max_wall_time_seconds: float | None = None

    def __post_init__(self) -> None:
        for value in (
            self.max_provider_turns,
            self.max_tool_calls,
        ):
            if type(value) is not int or value <= 0:
                raise ValueError("Loop budget must be positive integers.")
        value = self.max_wall_time_seconds
        if value is not None and (
            type(value) not in (int, float) or not math.isfinite(value) or value <= 0
        ):
            raise ValueError("Wall-time budget must be finite and positive.")


class ToolLoopStopReason(StrEnum):
    FINAL_RESPONSE = "final_response"
    PROVIDER_FAILED = "provider_failed"
    INVALID_RESPONSE = "invalid_response"
    PROVIDER_TURN_LIMIT = "provider_turn_limit"
    TOOL_CALL_LIMIT = "tool_call_limit"
    TOOL_NOT_ALLOWED = "tool_not_allowed"
    INVALID_CONVERSATION = "invalid_conversation"
    COMPLETION_UNCONFIRMED = "completion_unconfirmed"
    WALL_TIME_LIMIT = "wall_time_limit"


class ConversationProvider(Protocol):
    def generate_tool_conversation(
        self,
        request: ToolConversationRequest,
    ) -> ToolProviderResult: ...


# (event kind, metadata) pairs. The loop stays independent of the trace module;
# the suite converts these into typed trace payloads.
type ToolLoopObserver = Callable[[str, dict[str, object]], None]


def _validate_latencies(
    values: tuple[float, ...] | None, expected_count: int, label: str
) -> None:
    if values is None:
        return
    if type(values) is not tuple or len(values) != expected_count:
        raise ValueError(f"{label} latencies must align with their results.")
    for value in values:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{label} latencies must be finite and nonnegative.")


@dataclass(frozen=True)
class ToolLoopResult:
    stop_reason: ToolLoopStopReason
    conversation: ToolConversation = field(repr=False)
    provider_results: tuple[ToolProviderResult, ...] = field(repr=False)
    tool_results: tuple[ToolResult, ...] = field(repr=False)
    final_text: str | None = field(default=None, repr=False)
    # Loop-measured durations aligned with provider_results / tool_results;
    # None means not measured. The loop is the single measurement point.
    # Timing is excluded from equality: two runs with the same outcome are equal.
    provider_loop_latencies_ms: tuple[float, ...] | None = field(
        default=None, repr=False, compare=False
    )
    tool_loop_latencies_ms: tuple[float, ...] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if type(self.stop_reason) is not ToolLoopStopReason:
            raise TypeError("Invalid loop stop reason.")

        if type(self.conversation) is not ToolConversation:
            raise TypeError("Expected a ToolConversation.")

        if type(self.provider_results) is not tuple:
            raise TypeError("Provider results must be a tuple.")

        if any(
            type(result) is not ToolProviderResult for result in self.provider_results
        ):
            raise TypeError("Invalid provider result.")

        if type(self.tool_results) is not tuple:
            raise TypeError("Tool results must be a tuple.")

        if any(type(result) is not ToolResult for result in self.tool_results):
            raise TypeError("Invalid tool result.")

        _validate_latencies(
            self.provider_loop_latencies_ms, len(self.provider_results), "Provider"
        )
        _validate_latencies(self.tool_loop_latencies_ms, len(self.tool_results), "Tool")

        if self.stop_reason is ToolLoopStopReason.FINAL_RESPONSE:
            self._validate_final_response()
        elif self.final_text is not None:
            raise ValueError("Only a final-response result may contain final_text.")

    def _validate_final_response(self) -> None:
        if type(self.final_text) is not str or not self.final_text.strip():
            raise ValueError("A final-response result requires non-blank text.")

        last_message = self.conversation.messages[-1]

        if type(last_message) is not AssistantMessage:
            raise ValueError("Final text requires a terminal assistant message.")

        turn = last_message.turn

        if (
            turn.tool_calls
            or turn.content != self.final_text
            or turn.finish_reason != "stop"
        ):
            raise ValueError("Final text must match a completed assistant turn.")

    @property
    def provider_turn_count(self) -> int:
        return len(self.provider_results)

    @property
    def tool_call_count(self) -> int:
        return len(self.tool_results)


def run_tool_loop(
    *,
    provider: ConversationProvider,
    request: ToolConversationRequest,
    policy: ToolLoopPolicy,
    executor: ToolExecutor | None = None,
    observer: ToolLoopObserver | None = None,
    clock: Callable[[], float] | None = None,
    latency_clock: Callable[[], float] | None = None,
) -> ToolLoopResult:
    """Execute a bounded conversation using a trusted tool executor.

    When no executor is supplied, use the existing local ToolRuntime.
    Selected-tool authorization and call budgets remain loop-owned.
    Wall time is checked between blocking calls, not hard cancellation. Observers
    are trusted, receive metadata only, and their exceptions propagate. Scenario
    start/completion events belong to the suite.

    Two clocks are injectable and resolved at call time. ``clock`` (default
    ``time.monotonic``) enforces ``max_wall_time_seconds``. ``latency_clock``
    (default ``time.perf_counter``) is the single measurement point for
    ``loop_latency_ms``; on Windows ``time.monotonic`` ticks at ~15.6 ms, which
    would quantize short local tool latencies. A model turn spans the provider
    call, including provider-side response normalization; a tool call spans the
    executor call, including its argument validation. Both end before the loop
    checks the returned result.
    """
    if clock is None:
        clock = time.monotonic
    if latency_clock is None:
        latency_clock = time.perf_counter
    if type(request) is not ToolConversationRequest:
        raise TypeError("Expected a ToolConversationRequest.")

    if type(policy) is not ToolLoopPolicy:
        raise TypeError("Expected a ToolLoopPolicy.")
    if observer is not None and not callable(observer):
        raise TypeError("Loop observer must be callable.")

    request.conversation.validate_ready_for_provider()

    if request.descriptors and executor is None:
        raise ValueError("Descriptor-only execution requires an executor.")

    active_executor: ToolExecutor

    if executor is None:
        registry = ToolRegistry()

        for registration in request.registrations:
            registry.register(registration)

        active_executor = ToolRuntime(registry)
    else:
        if not callable(getattr(executor, "execute", None)):
            raise TypeError("Executor must support tool execution.")

        active_executor = executor

    selected_tools = request.registrations or request.descriptors
    allowed_names = {tool.definition.name for tool in selected_tools}

    conversation = request.conversation
    provider_results: list[ToolProviderResult] = []
    tool_results: list[ToolResult] = []
    provider_latencies: list[float] = []
    tool_latencies: list[float] = []
    started = clock()

    def emit(kind: str, **data: object) -> None:
        if observer is not None:
            observer(kind, data)

    def expired() -> bool:
        return (
            policy.max_wall_time_seconds is not None
            and clock() - started >= policy.max_wall_time_seconds
        )

    def finish(
        reason: ToolLoopStopReason,
        *,
        final_text: str | None = None,
    ) -> ToolLoopResult:
        return ToolLoopResult(
            stop_reason=reason,
            conversation=conversation,
            provider_results=tuple(provider_results),
            tool_results=tuple(tool_results),
            final_text=final_text,
            provider_loop_latencies_ms=tuple(provider_latencies),
            tool_loop_latencies_ms=tuple(tool_latencies),
        )

    while len(provider_results) < policy.max_provider_turns:
        if expired():
            return finish(ToolLoopStopReason.WALL_TIME_LIMIT)
        current_request = ToolConversationRequest(
            conversation=conversation,
            registrations=request.registrations,
            descriptors=request.descriptors,
        )

        emit("model_request", turn=len(provider_results) + 1)
        provider_started = latency_clock()
        timed_generate = getattr(
            provider, "generate_tool_conversation_with_timeout", None
        )
        if policy.max_wall_time_seconds is not None and callable(timed_generate):
            remaining = policy.max_wall_time_seconds - (clock() - started)
            if remaining <= 0:
                return finish(ToolLoopStopReason.WALL_TIME_LIMIT)
            provider_result = timed_generate(current_request, timeout_seconds=remaining)
        else:
            provider_result = provider.generate_tool_conversation(current_request)
        provider_latency_ms = max(0.0, (latency_clock() - provider_started) * 1000)

        if type(provider_result) is not ToolProviderResult:
            raise TypeError("Provider returned an invalid result.")

        provider_results.append(provider_result)
        provider_latencies.append(provider_latency_ms)
        emit(
            "model_response",
            request_status=provider_result.status.value,
            error_type=(
                provider_result.error_code.value if provider_result.error_code else None
            ),
            normalization_error_type=(
                provider_result.normalization_error_code.value
                if provider_result.normalization_error_code
                else None
            ),
            loop_latency_ms=provider_latency_ms,
        )
        if expired():
            return finish(ToolLoopStopReason.WALL_TIME_LIMIT)

        if provider_result.status is ToolProviderStatus.REQUEST_FAILED:
            return finish(ToolLoopStopReason.PROVIDER_FAILED)

        if provider_result.status is ToolProviderStatus.RESPONSE_INVALID:
            return finish(ToolLoopStopReason.INVALID_RESPONSE)

        turn = provider_result.turn
        if turn is None:
            raise AssertionError("Successful provider result requires a turn.")

        try:
            next_conversation = conversation.append(AssistantMessage(turn))
        except ValueError:
            return finish(ToolLoopStopReason.INVALID_CONVERSATION)

        conversation = next_conversation

        if not turn.tool_calls:
            if (
                turn.finish_reason == "stop"
                and turn.content is not None
                and turn.content.strip()
            ):
                return finish(
                    ToolLoopStopReason.FINAL_RESPONSE,
                    final_text=turn.content,
                )

            return finish(ToolLoopStopReason.COMPLETION_UNCONFIRMED)

        if any(call.tool_name not in allowed_names for call in turn.tool_calls):
            return finish(ToolLoopStopReason.TOOL_NOT_ALLOWED)

        remaining_calls = policy.max_tool_calls - len(tool_results)

        if len(turn.tool_calls) > remaining_calls:
            return finish(ToolLoopStopReason.TOOL_CALL_LIMIT)

        if len(provider_results) >= policy.max_provider_turns:
            return finish(ToolLoopStopReason.PROVIDER_TURN_LIMIT)

        for call in turn.tool_calls:
            if expired():
                return finish(ToolLoopStopReason.WALL_TIME_LIMIT)
            emit("tool_call", call_id=call.call_id, tool_name=call.tool_name)
            tool_started = latency_clock()
            timed_execute = getattr(active_executor, "execute_with_timeout", None)

            try:
                if policy.max_wall_time_seconds is not None and callable(timed_execute):
                    remaining = policy.max_wall_time_seconds - (clock() - started)

                    if remaining <= 0:
                        return finish(ToolLoopStopReason.WALL_TIME_LIMIT)

                    tool_result = timed_execute(call, timeout_seconds=remaining)
                else:
                    tool_result = active_executor.execute(call)
                tool_latency_ms = max(0.0, (latency_clock() - tool_started) * 1000)

            except ToolExecutionTimeout:
                if expired():
                    return finish(ToolLoopStopReason.WALL_TIME_LIMIT)
                raise

            if type(tool_result) is not ToolResult:
                raise TypeError("Executor returned an invalid result.")

            if (
                tool_result.call_id != call.call_id
                or tool_result.tool_name != call.tool_name
            ):
                raise ValueError("Executor result does not match the requested call.")

            tool_results.append(tool_result)
            tool_latencies.append(tool_latency_ms)

            conversation = conversation.append(ToolResultMessage(tool_result))
            emit(
                "tool_result",
                call_id=call.call_id,
                tool_name=call.tool_name,
                tool_status=tool_result.status.value,
                error_type=tool_result.error_code.value
                if tool_result.error_code
                else None,
                loop_latency_ms=tool_latency_ms,
            )
            if expired():
                return finish(ToolLoopStopReason.WALL_TIME_LIMIT)
    return finish(ToolLoopStopReason.PROVIDER_TURN_LIMIT)
