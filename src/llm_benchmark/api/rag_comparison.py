"""Comparison view of two completed RAG runs.

Comparable means the runs evaluated the same corpus and suite with the same
evaluator and context policy (``corpus_hash``, ``suite_hash``,
``evaluator_version``, ``context_policy_version`` from manifest.json) over the
same stored cases. Retriever, ``k``, ``max_context_chars``, prompt and
generation settings are what a comparison varies; they are reported, never
required to match. Case outcomes come from ``rag_case_results``, which records
answerability per case, so no suite file is read.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from llm_benchmark.db.records import RagCaseResultRecord
from llm_benchmark.rag.comparison import compare_rag_outcomes_by_answerability
from llm_benchmark.rag.reporting import ATTEMPTED_ABSTENTION_FAILURE_CODE

from .comparison_common import (
    COMPARISON_SCHEMA_VERSION,
    IDENTICAL_NOTE,
    ComparabilityReason,
    ComparisonHeader,
    ComparisonModel,
    CountPair,
    FloatPair,
    MeanPair,
    NamedCountPair,
    PairedOutcome,
    RatePair,
    StatusTransition,
    TokenTotalPair,
    compare_environments,
    mean_pair,
    named_counts,
    paired_outcome,
    rate_pair,
    status_transitions,
    token_pair,
    unavailable_outcome,
    varied_factors,
    varied_fields,
)
from .run_views import RagMetrics, RagRunDetail, RagRunSummary
from .schemas import RunListItem

# Identity fields both runs must share to be comparable.
RAG_MATCHING_FIELDS = (
    "corpus_hash",
    "suite_hash",
    "evaluator_version",
    "context_policy_version",
)
# Identity fields a comparison may vary; reported when they differ.
RAG_IDENTITY_FIELDS = (
    "retriever_profile_hash",
    "prompt_version",
    "generation_config_hash",
    "evaluation_config_hash",
)

_MODEL_FIELDS = frozenset(
    {"provider", "model.provider", "model.endpoint_alias", "model.model_id"}
)


def rag_factor(field: str) -> str:
    if field == "retriever" or field.startswith(("embedding.", "hybrid.")):
        return "retriever"
    if field in _MODEL_FIELDS or field.startswith("registered_model."):
        return "model"
    if field.startswith("model."):
        return "generation"
    return field.split(".", 1)[0]


# --- Response models ---------------------------------------------------------


class RagQualityComparison(ComparisonModel):
    answer_exact_match: RatePair
    answer_exact_match_given_full_context: RatePair
    answer_contains_reference: RatePair = Field(
        description="value_missing unless both summaries are schema version 3."
    )
    unanswerable_abstention: RatePair
    abstention_attempted: RatePair = Field(
        description="value_missing unless both summaries are schema version 3."
    )


class RagFormatReliabilityComparison(ComparisonModel):
    completion: RatePair
    status_counts: list[NamedCountPair]
    invalid_response_reasons: list[NamedCountPair]


class RagRetrievalComparison(ComparisonModel):
    context_evidence_recall: MeanPair
    citation_validity: MeanPair
    no_citation_case_count: CountPair


class RagTimingComparison(ComparisonModel):
    informational_only: Literal[True] = Field(
        description="Latency has no delta: it depends on the machine and load."
    )
    model_load_ms: FloatPair
    index_build_ms: FloatPair
    retrieval_total_ms: FloatPair
    generation_total_ms: FloatPair
    wall_time_ms: FloatPair


class RagCostSpeedComparison(ComparisonModel):
    input_tokens: TokenTotalPair
    output_tokens: TokenTotalPair
    timing: RagTimingComparison | None = Field(
        description="Run-level only; null in scenario-type blocks."
    )


class RagMetricsComparison(ComparisonModel):
    case_count: CountPair
    answerable_case_count: CountPair
    unanswerable_case_count: CountPair
    quality: RagQualityComparison
    format_and_reliability: RagFormatReliabilityComparison
    retrieval: RagRetrievalComparison
    cost_and_speed: RagCostSpeedComparison


class RagScenarioTypeComparison(ComparisonModel):
    scenario_type: str
    metrics: RagMetricsComparison


class RagBreakdownComparison(ComparisonModel):
    status: Literal["available", "summary_version_lacks_breakdown", "not_comparable"]
    by_scenario_type: list[RagScenarioTypeComparison] | None = Field(
        description="Union of both runs' scenario types; a side without the "
        "type is null. Null unless status is available."
    )


class RagCaseOutcome(ComparisonModel):
    status: str
    failure_code: str | None
    answer_exact_match: bool | None
    answer_contains_reference: bool | None = Field(
        description="Null for cases recorded before evaluator rag-match-v2."
    )
    abstention_correct: bool | None
    abstained: bool | None = Field(description="Null when no answer was parsed.")
    context_evidence_recall: float | None
    citation_validity: float | None


RagCaseChange = Literal[
    "status",
    "failure_code",
    "exact_match",
    "contains",
    "abstention",
    "context_evidence_recall",
    "citation_validity",
    "context",
    "answer",
]

# Measured outcomes; a change in any of them makes a case divergent. The
# answer text and the context chunk list are reported but are not outcomes.
DIVERGENT_CHANGES = frozenset(
    {
        "status",
        "failure_code",
        "exact_match",
        "contains",
        "abstention",
        "context_evidence_recall",
        "citation_validity",
    }
)


class RagCasePair(ComparisonModel):
    query_id: str
    scenario_type: str | None
    answerable: bool
    baseline: RagCaseOutcome
    candidate: RagCaseOutcome
    divergent: bool = Field(
        description="A measured outcome changed (status, failure code, exact "
        "match, contains, abstention, context recall, citation validity). "
        "A different answer text alone does not count."
    )
    answer_changed: bool = Field(description="Parsed answer (text, citations) differs.")
    context_changed: bool = Field(description="Context chunk IDs differ.")
    changes: list[RagCaseChange]


class RagCaseComparison(ComparisonModel):
    status: Literal["available", "not_comparable"] = Field(
        description="Pairs and transitions are given only for comparable runs."
    )
    case_count: int | None
    divergent_case_count: int | None
    pairs: list[RagCasePair] | None = Field(
        description="Every shared case in query_id order. Not paged: API runs "
        "have at most 100 cases."
    )
    answer_exact_match: PairedOutcome = Field(description="Answerable cases.")
    answer_contains_reference: PairedOutcome = Field(
        description="Answerable cases; value_missing unless both summaries "
        "are schema version 3."
    )
    unanswerable_abstention: PairedOutcome = Field(description="Unanswerable cases.")
    abstention_attempted: PairedOutcome = Field(
        description="Unanswerable cases; value_missing unless both summaries "
        "are schema version 3."
    )
    status_transitions: list[StatusTransition]
    baseline_only_case_ids: list[str] = Field(description="Cases only the baseline has.")
    candidate_only_case_ids: list[str] = Field(description="Cases only the candidate has.")


class RagRunComparison(ComparisonHeader):
    task_type: Literal["rag"]
    metrics: RagMetricsComparison
    breakdown: RagBreakdownComparison
    cases: RagCaseComparison


# --- Building ----------------------------------------------------------------


def build_rag_comparison(
    baseline: RagRunDetail,
    candidate: RagRunDetail,
    baseline_cases: list[RagCaseResultRecord],
    candidate_cases: list[RagCaseResultRecord],
) -> RagRunComparison:
    reasons = _identity_reasons(baseline, candidate)
    for label, detail in (("baseline", baseline), ("candidate", candidate)):
        if detail.summary is None:
            reasons.append(
                ComparabilityReason(
                    code="summary_unavailable",
                    field=None,
                    baseline=detail.summary_status if label == "baseline" else None,
                    candidate=detail.summary_status if label == "candidate" else None,
                )
            )
    left_cases = {case.query_id: case for case in baseline_cases}
    right_cases = {case.query_id: case for case in candidate_cases}
    shared = sorted(set(left_cases) & set(right_cases))
    baseline_only = sorted(set(left_cases) - set(right_cases))
    candidate_only = sorted(set(right_cases) - set(left_cases))
    if baseline_only or candidate_only or not shared:
        reasons.append(
            ComparabilityReason(
                code="case_population_mismatch",
                field=None,
                baseline=len(left_cases),
                candidate=len(right_cases),
            )
        )
    reasons.extend(_reference_reasons(shared, left_cases, right_cases))

    comparable = not reasons
    outcomes = None
    if comparable:
        try:
            outcomes = compare_rag_outcomes_by_answerability(
                [_row(left_cases[key]) for key in shared],
                [_row(right_cases[key]) for key in shared],
                {key: left_cases[key].answerable for key in shared},
            )
        except ValueError:
            comparable = False
            reasons.append(
                ComparabilityReason(
                    code="case_results_invalid", field=None, baseline=None, candidate=None
                )
            )

    fields = varied_fields(
        _settings(baseline), _settings(candidate), rag_factor
    )
    factors = varied_factors(fields)
    identity_differences = _identity_differences(baseline, candidate)
    both_v3 = all(
        detail.summary is not None and detail.summary.summary_schema_version == 3
        for detail in (baseline, candidate)
    )
    return RagRunComparison(
        comparison_schema_version=COMPARISON_SCHEMA_VERSION,
        task_type="rag",
        baseline=_list_item(baseline),
        candidate=_list_item(candidate),
        comparable=comparable,
        incomparable_reasons=reasons,
        varied_fields=fields,
        varied_factors=factors,
        multiple_factors_varied=len(factors) > 1,
        identity_differences=identity_differences,
        note=None if fields or identity_differences else IDENTICAL_NOTE,
        environment=compare_environments(baseline.environment, candidate.environment),
        metrics=_metrics(baseline.summary, candidate.summary, comparable, run_level=True),
        breakdown=_breakdown(baseline.summary, candidate.summary, comparable),
        cases=_cases(
            outcomes,
            shared,
            left_cases,
            right_cases,
            baseline_only,
            candidate_only,
            both_v3,
        ),
    )


def _list_item(detail: RagRunDetail) -> RunListItem:
    return RunListItem.model_validate(
        {name: getattr(detail, name) for name in RunListItem.model_fields}
    )


def _identity_reasons(
    baseline: RagRunDetail, candidate: RagRunDetail
) -> list[ComparabilityReason]:
    left, right = baseline.identity, candidate.identity
    if left is None or right is None:
        return [
            ComparabilityReason(
                code="identity_unavailable",
                field=None,
                baseline=baseline.artifacts_status if left is None else None,
                candidate=candidate.artifacts_status if right is None else None,
            )
        ]
    reasons = []
    for name in RAG_MATCHING_FIELDS:
        left_value, right_value = getattr(left, name), getattr(right, name)
        if left_value is None or right_value is None:
            code = "identity_unavailable"
        elif left_value != right_value:
            code = "identity_mismatch"
        else:
            continue
        reasons.append(
            ComparabilityReason(
                code=code, field=name, baseline=left_value, candidate=right_value
            )
        )
    return reasons


def _reference_reasons(
    shared: list[str],
    left: dict[str, RagCaseResultRecord],
    right: dict[str, RagCaseResultRecord],
) -> list[ComparabilityReason]:
    reasons = []
    for key in shared:
        a, b = left[key], right[key]
        types_differ = (
            a.scenario_type is not None
            and b.scenario_type is not None
            and a.scenario_type != b.scenario_type
        )
        if a.answerable != b.answerable or types_differ:
            reasons.append(
                ComparabilityReason(
                    code="reference_mismatch", field=key, baseline=None, candidate=None
                )
            )
    return reasons


def _settings(detail: RagRunDetail) -> dict[str, Any]:
    values: dict[str, Any] = {"registered_model": {"id": detail.model.id}}
    if detail.config is not None:
        config = detail.config.model_dump(mode="json")
        config.pop("redacted_fields")
        config.pop("schema_version")
        values.update(config)
    return values


def _identity_differences(baseline: RagRunDetail, candidate: RagRunDetail) -> list[str]:
    if baseline.identity is None or candidate.identity is None:
        return []
    return [
        name
        for name in RAG_IDENTITY_FIELDS
        if getattr(baseline.identity, name) != getattr(candidate.identity, name)
    ]


def _metrics(
    left: RagMetrics | None,
    right: RagMetrics | None,
    comparable: bool,
    *,
    run_level: bool,
) -> RagMetricsComparison:
    def get(block: RagMetrics | None, name: str) -> Any:
        return None if block is None else getattr(block, name)

    def rates(name: str) -> RatePair:
        return rate_pair(get(left, name), get(right, name), comparable)

    def counts(name: str) -> CountPair:
        return CountPair(baseline=get(left, name), candidate=get(right, name))

    def tokens(name: str) -> TokenTotalPair:
        return token_pair(
            None if left is None else getattr(left.token_usage, name),
            None if right is None else getattr(right.token_usage, name),
            comparable,
        )

    def status_counts(block: RagMetrics | None) -> dict[str, int] | None:
        return None if block is None else block.status_counts.model_dump()

    timing = None
    if run_level:

        def timed(name: str) -> FloatPair:
            return FloatPair(baseline=get(left, name), candidate=get(right, name))

        timing = RagTimingComparison(
            informational_only=True,
            model_load_ms=timed("model_load_ms"),
            index_build_ms=timed("index_build_ms"),
            retrieval_total_ms=timed("retrieval_total_ms"),
            generation_total_ms=timed("generation_total_ms"),
            wall_time_ms=timed("wall_time_ms"),
        )
    return RagMetricsComparison(
        case_count=counts("case_count"),
        answerable_case_count=counts("answerable_case_count"),
        unanswerable_case_count=counts("unanswerable_case_count"),
        quality=RagQualityComparison(
            answer_exact_match=rates("answer_exact_match"),
            answer_exact_match_given_full_context=rates(
                "answer_exact_match_given_full_context"
            ),
            answer_contains_reference=rates("answer_contains_reference"),
            unanswerable_abstention=rates("unanswerable_abstention"),
            abstention_attempted=rates("abstention_attempted"),
        ),
        format_and_reliability=RagFormatReliabilityComparison(
            completion=rates("completion"),
            status_counts=named_counts(status_counts(left), status_counts(right)),
            invalid_response_reasons=named_counts(
                get(left, "invalid_response_reasons"),
                get(right, "invalid_response_reasons"),
            ),
        ),
        retrieval=RagRetrievalComparison(
            context_evidence_recall=mean_pair(
                get(left, "context_evidence_recall"),
                get(right, "context_evidence_recall"),
                comparable,
            ),
            citation_validity=mean_pair(
                get(left, "citation_validity"),
                get(right, "citation_validity"),
                comparable,
            ),
            no_citation_case_count=counts("no_citation_case_count"),
        ),
        cost_and_speed=RagCostSpeedComparison(
            input_tokens=tokens("input_tokens"),
            output_tokens=tokens("output_tokens"),
            timing=timing,
        ),
    )


def _breakdown(
    left: RagRunSummary | None, right: RagRunSummary | None, comparable: bool
) -> RagBreakdownComparison:
    if not comparable or left is None or right is None:
        return RagBreakdownComparison(status="not_comparable", by_scenario_type=None)
    if left.by_scenario_type is None or right.by_scenario_type is None:
        return RagBreakdownComparison(
            status="summary_version_lacks_breakdown", by_scenario_type=None
        )
    names = sorted(set(left.by_scenario_type) | set(right.by_scenario_type))
    return RagBreakdownComparison(
        status="available",
        by_scenario_type=[
            RagScenarioTypeComparison(
                scenario_type=name,
                metrics=_metrics(
                    left.by_scenario_type.get(name),
                    right.by_scenario_type.get(name),
                    comparable,
                    run_level=False,
                ),
            )
            for name in names
        ],
    )


def _row(case: RagCaseResultRecord) -> dict[str, Any]:
    return {
        "query_id": case.query_id,
        "status": case.status,
        "failure_code": case.failure_code,
        "context_chunk_ids": list(case.context_chunk_ids),
        "answer": case.parsed_answer,
        "evaluation": case.evaluation,
    }


def _evaluation(case: RagCaseResultRecord, name: str) -> Any:
    return None if case.evaluation is None else case.evaluation.get(name)


def _abstained(case: RagCaseResultRecord) -> bool | None:
    if case.parsed_answer is None:
        return None
    value = case.parsed_answer.get("abstained")
    return value if isinstance(value, bool) else None


def _attempted_abstention(case: RagCaseResultRecord) -> bool:
    # Same rule as summarize_rag: a parsed abstention, or an invalid response
    # rejected only after the parser read abstained: true.
    if case.parsed_answer is not None:
        return _abstained(case) is True
    return case.failure_code == ATTEMPTED_ABSTENTION_FAILURE_CODE


def _outcome(case: RagCaseResultRecord) -> RagCaseOutcome:
    return RagCaseOutcome(
        status=case.status,
        failure_code=case.failure_code,
        answer_exact_match=_evaluation(case, "answer_exact_match"),
        answer_contains_reference=_evaluation(case, "answer_contains_reference"),
        abstention_correct=_evaluation(case, "abstention_correct"),
        abstained=_abstained(case),
        context_evidence_recall=_evaluation(case, "context_evidence_recall"),
        citation_validity=_evaluation(case, "citation_validity"),
    )


_OUTCOME_CHANGES: tuple[tuple[RagCaseChange, str], ...] = (
    ("status", "status"),
    ("failure_code", "failure_code"),
    ("exact_match", "answer_exact_match"),
    ("contains", "answer_contains_reference"),
    ("abstention", "abstention_correct"),
    ("context_evidence_recall", "context_evidence_recall"),
    ("citation_validity", "citation_validity"),
)


def _pair(
    left: RagCaseResultRecord,
    right: RagCaseResultRecord,
    context_changed: bool,
    answer_changed: bool,
) -> RagCasePair:
    baseline, candidate = _outcome(left), _outcome(right)
    changes: list[RagCaseChange] = [
        change
        for change, name in _OUTCOME_CHANGES
        if getattr(baseline, name) != getattr(candidate, name)
    ]
    if context_changed:
        changes.append("context")
    if answer_changed:
        changes.append("answer")
    return RagCasePair(
        query_id=left.query_id,
        scenario_type=left.scenario_type,
        answerable=left.answerable,
        baseline=baseline,
        candidate=candidate,
        divergent=any(change in DIVERGENT_CHANGES for change in changes),
        answer_changed=answer_changed,
        context_changed=context_changed,
        changes=changes,
    )


def _cases(
    outcomes: dict[str, Any] | None,
    shared: list[str],
    left: dict[str, RagCaseResultRecord],
    right: dict[str, RagCaseResultRecord],
    baseline_only: list[str],
    candidate_only: list[str],
    both_v3: bool,
) -> RagCaseComparison:
    if outcomes is None:
        missing = unavailable_outcome("not_comparable")
        return RagCaseComparison(
            status="not_comparable",
            case_count=None,
            divergent_case_count=None,
            pairs=None,
            answer_exact_match=missing,
            answer_contains_reference=missing,
            unanswerable_abstention=missing,
            abstention_attempted=missing,
            status_transitions=[],
            baseline_only_case_ids=baseline_only,
            candidate_only_case_ids=candidate_only,
        )
    context_changed = set(outcomes["context_changed"])
    answer_changed = {item["query_id"] for item in outcomes["answer_changed"]}
    pairs = [
        _pair(left[key], right[key], key in context_changed, key in answer_changed)
        for key in shared
    ]
    answerable = [key for key in shared if left[key].answerable]
    unanswerable = [key for key in shared if not left[key].answerable]

    def exact(case: RagCaseResultRecord) -> bool:
        return _evaluation(case, "answer_exact_match") is True

    def contains(case: RagCaseResultRecord) -> bool:
        return _evaluation(case, "answer_contains_reference") is True

    def abstention(case: RagCaseResultRecord) -> bool:
        return _evaluation(case, "abstention_correct") is True

    v3_missing = unavailable_outcome("value_missing")
    return RagCaseComparison(
        status="available",
        case_count=len(pairs),
        divergent_case_count=sum(pair.divergent for pair in pairs),
        pairs=pairs,
        answer_exact_match=paired_outcome(answerable, exact, left, right),
        answer_contains_reference=(
            paired_outcome(answerable, contains, left, right) if both_v3 else v3_missing
        ),
        unanswerable_abstention=paired_outcome(unanswerable, abstention, left, right),
        abstention_attempted=(
            paired_outcome(unanswerable, _attempted_abstention, left, right)
            if both_v3
            else v3_missing
        ),
        status_transitions=status_transitions(
            shared,
            {key: left[key].status for key in shared},
            {key: right[key].status for key in shared},
        ),
        baseline_only_case_ids=baseline_only,
        candidate_only_case_ids=candidate_only,
    )
