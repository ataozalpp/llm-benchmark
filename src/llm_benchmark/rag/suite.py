"""Connect retrieval, context construction and RAG case execution."""

import time
from collections.abc import Callable
from dataclasses import dataclass

from ..retrieval.models import Chunk, RankedRetrieval
from ..retrieval.retriever import Retriever
from ..trace import (
    RagEvaluation,
    RagFinalAnswer,
    RagModelRequest,
    RagModelResponse,
    RetrievalQuery,
    RetrievalResult,
    ScenarioCompleted,
    ScenarioStarted,
    TraceError,
    TraceEventType,
    TracePayload,
)
from .case import RagCaseResult, run_rag_case
from .context import build_context
from .models import RagContext, RagGenerationRequest, RagScenario
from .providers import RagGenerationResponse, RagProvider

RagTraceCallback = Callable[[TraceEventType, str, TracePayload], None]


@dataclass(frozen=True)
class RagSuiteCase:
    ranking: RankedRetrieval
    context: RagContext
    result: RagCaseResult
    # Measured once here and reused by results.jsonl and trace.jsonl.
    retrieval_latency_ms: float | None = None
    generation_latency_ms: float | None = None


@dataclass(frozen=True)
class RagSuiteResult:
    cases: tuple[RagSuiteCase, ...]


class _TimedProvider:
    """Time exactly one ``provider.generate`` call, including failures."""

    def __init__(self, provider: RagProvider, clock: Callable[[], float]) -> None:
        self._provider = provider
        self._clock = clock
        self.latency_ms: float | None = None

    def generate(self, request: RagGenerationRequest) -> RagGenerationResponse:
        before = self._clock()
        try:
            return self._provider.generate(request)
        finally:
            self.latency_ms = (self._clock() - before) * 1000


def run_rag_suite(
    *,
    chunks: tuple[Chunk, ...],
    scenarios: tuple[RagScenario, ...],
    retriever: Retriever,
    provider: RagProvider,
    k: int,
    max_context_chars: int,
    on_case_completed: Callable[[RagSuiteCase], None] | None = None,
    on_trace_event: RagTraceCallback | None = None,
    provider_label: str | None = None,
    clock: Callable[[], float] | None = None,
) -> RagSuiteResult:
    """Run every scenario; optionally report metadata-only trace events.

    Trace payloads are built from the ranking, the context sizes and the case
    result only. Gold answers, gold evidence IDs, answerability, scenario type,
    query text, context text and answer text are never passed to
    ``on_trace_event``.
    ``clock`` defaults to ``time.perf_counter`` and times only
    ``retriever.retrieve`` and ``provider.generate``.
    """
    if clock is None:
        clock = time.perf_counter
    for name, callback in (
        ("on_case_completed", on_case_completed),
        ("on_trace_event", on_trace_event),
    ):
        if callback is not None and not callable(callback):
            raise TypeError(f"{name} must be callable or None.")

    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer.")

    if type(max_context_chars) is not int or max_context_chars < 2:
        raise ValueError("max_context_chars must be at least two.")

    if not isinstance(chunks, tuple):
        raise TypeError("Chunks must be a tuple.")

    if any(not isinstance(chunk, Chunk) for chunk in chunks):
        raise TypeError("Expected Chunk instances.")

    if not isinstance(scenarios, tuple):
        raise TypeError("Scenarios must be a tuple.")

    if not scenarios:
        raise ValueError("At least one scenario is required.")

    if any(not isinstance(item, RagScenario) for item in scenarios):
        raise TypeError("Expected RagScenario instances.")

    corpus_ids = frozenset(chunk.chunk_id for chunk in chunks)

    if len(corpus_ids) != len(chunks):
        raise ValueError("Corpus chunk IDs must be unique.")

    query_ids = tuple(item.query.query_id for item in scenarios)

    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Scenario query IDs must be unique.")

    for scenario in scenarios:
        if not scenario.relevant_chunk_ids <= corpus_ids:
            raise ValueError("Gold chunk IDs must exist in the corpus.")

    cases: list[RagSuiteCase] = []

    for scenario in scenarios:
        query_id = scenario.query.query_id

        def emit(event_type: TraceEventType, payload: TracePayload) -> None:
            if on_trace_event is not None:
                on_trace_event(event_type, query_id, payload)

        emit(
            TraceEventType.SCENARIO_STARTED,
            ScenarioStarted(provider=provider_label, task_type="rag"),
        )
        emit(TraceEventType.RETRIEVAL_QUERY, RetrievalQuery(requested_k=k))

        before = clock()
        ranking = retriever.retrieve(scenario.query, top_k=k)
        retrieval_latency_ms = (clock() - before) * 1000

        if not isinstance(ranking, RankedRetrieval):
            raise TypeError("Retriever must return RankedRetrieval.")

        if ranking.query_id != query_id:
            raise ValueError("Retriever returned the wrong query ID.")

        if len(ranking.chunk_ids) > k:
            raise ValueError("Retriever returned more than k results.")

        emit(
            TraceEventType.RETRIEVAL_RESULT,
            RetrievalResult(
                retrieved_chunk_count=len(ranking.chunk_ids),
                latency_ms=retrieval_latency_ms,
            ),
        )

        context = build_context(
            chunks=chunks,
            ranking=ranking,
            max_chars=max_context_chars,
        )
        emit(
            TraceEventType.MODEL_REQUEST,
            RagModelRequest(
                provider=provider_label,
                context_chunk_count=len(context.chunks),
                context_char_count=len(context.render()),
            ),
        )

        timed_provider = _TimedProvider(provider, clock)
        result = run_rag_case(
            scenario=scenario,
            context=context,
            provider=timed_provider,
        )
        generation_latency_ms = timed_provider.latency_ms

        for event_type, payload in _result_events(result, generation_latency_ms):
            emit(event_type, payload)

        case = RagSuiteCase(
            ranking=ranking,
            context=context,
            result=result,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=generation_latency_ms,
        )
        if on_case_completed is not None:
            on_case_completed(case)
        # Completed only after the authoritative result row was persisted.
        emit(TraceEventType.SCENARIO_COMPLETED, ScenarioCompleted(stop_reason=result.status))
        cases.append(case)

    return RagSuiteResult(cases=tuple(cases))


def _result_events(
    result: RagCaseResult, generation_latency_ms: float | None
) -> list[tuple[TraceEventType, TracePayload]]:
    """Return model_response, error, final_answer and task_evaluation events."""
    events: list[tuple[TraceEventType, TracePayload]] = []
    response = result.response

    if result.status == "provider_failed":
        events.append(
            (
                TraceEventType.MODEL_RESPONSE,
                RagModelResponse(request_status="failed", latency_ms=generation_latency_ms),
            )
        )
        events.append(
            (
                TraceEventType.ERROR,
                TraceError(stage="generation", error_type="provider_failed"),
            )
        )
    elif response is not None:
        events.append(
            (
                TraceEventType.MODEL_RESPONSE,
                RagModelResponse(
                    request_status="succeeded",
                    finish_reason=response.finish_reason,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    latency_ms=generation_latency_ms,
                ),
            )
        )

    # A final answer exists when a complete response reached the parser.
    if result.status == "completed" and result.answer is not None:
        events.append(
            (
                TraceEventType.FINAL_ANSWER,
                RagFinalAnswer(
                    parse_status="parsed",
                    citation_count=len(result.answer.citations),
                    abstained=result.answer.abstained,
                ),
            )
        )
    elif result.status == "invalid_response":
        events.append(
            (TraceEventType.FINAL_ANSWER, RagFinalAnswer(parse_status=result.failure_code))
        )

    evaluation = result.evaluation
    events.append(
        (
            TraceEventType.TASK_EVALUATION,
            RagEvaluation(
                evaluation_status="evaluated" if evaluation is not None else "not_evaluated",
                answer_exact_match=(
                    evaluation.answer_exact_match if evaluation is not None else None
                ),
            ),
        )
    )
    return events
