"""Comparison view of two completed tool-use runs.

Comparable means the runs evaluated the same suite against the same tool
catalog with the same evaluator, runtime and artifact schema
(``suite_hash``, ``tool_catalog_hash``, ``evaluator_version``,
``runtime_version``, ``artifact_schema_version`` from manifest.json) over the
same stored cases. Model, generation and wall-time settings are what a
comparison varies. Metrics are the stored summary's (``ToolRunSummary``);
cases come from ``tool_case_results``.

``suite_hash`` also covers the run's wall-time budget, which is written into
every case policy before hashing. A different ``suite_hash`` is therefore
accepted only when both runs used the same registered suite dataset and their
``max_wall_time_seconds`` differs; it is then listed in
``identity_differences`` instead of blocking the comparison.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from llm_benchmark.db.records import ToolCaseResultRecord

from .comparison_common import (
    COMPARISON_SCHEMA_VERSION,
    IDENTICAL_NOTE,
    ComparabilityReason,
    ComparisonHeader,
    ComparisonModel,
    CountPair,
    FloatPair,
    IntTotalPair,
    NamedCountPair,
    PairedOutcome,
    RatePair,
    StatusTransition,
    compare_environments,
    int_total_pair,
    list_item,
    named_counts,
    paired_outcome,
    rate_pair,
    safe_settings,
    status_transitions,
    unavailable_outcome,
    varied_factors,
    varied_fields,
)
from .run_views import ToolRunDetail, ToolRunSummary, ToolTokenTotal

# Identity fields both runs must share to be comparable.
TOOL_MATCHING_FIELDS = (
    "suite_hash",
    "tool_catalog_hash",
    "evaluator_version",
    "runtime_version",
    "artifact_schema_version",
)
# Identity values a comparison may vary; reported when they differ. suite_hash
# is listed here only when the wall-time budget alone explains it (see above).
TOOL_IDENTITY_FIELDS = (
    "suite_hash",
    "config_hash",
    "runtime_type",
    "runtime_metadata_hash",
    "synthetic",
)

_MODEL_FIELDS = frozenset(
    {"provider", "model.provider", "model.endpoint_alias", "model.model_id"}
)


def tool_factor(field: str) -> str:
    if field in _MODEL_FIELDS or field.startswith("registered_model."):
        return "model"
    if field.startswith("model."):
        return "generation"
    return field.split(".", 1)[0]


# --- Response models ---------------------------------------------------------


class ToolQualityComparison(ComparisonModel):
    tool_sequence_match: RatePair
    argument_match: RatePair = Field(description="Among cases whose tool sequence matched.")
    final_answer_match: RatePair = Field(description="Among completed cases.")
    trajectory_match: RatePair
    tool_use_when_required: RatePair
    tool_abstention_when_not_needed: RatePair
    all_case_final_answer_accuracy: RatePair


class ToolReliabilityComparison(ComparisonModel):
    completion: RatePair
    argument_unavailable_count: CountPair
    final_unavailable_count: CountPair
    requested_call_count: CountPair
    executed_call_count: CountPair
    successful_call_count: CountPair
    stop_reason_counts: list[NamedCountPair]
    trajectory_error_counts: list[NamedCountPair]


class ToolTokenComparison(ComparisonModel):
    input_tokens: IntTotalPair = Field(
        description="Missing counts are provider turns that reported no usage."
    )
    output_tokens: IntTotalPair
    total_tokens: IntTotalPair


class ToolTimingComparison(ComparisonModel):
    informational_only: Literal[True] = Field(
        description="Latency has no delta: it depends on the machine and load."
    )
    wall_time_ms: FloatPair


class ToolCostSpeedComparison(ComparisonModel):
    tokens: ToolTokenComparison
    timing: ToolTimingComparison


class ToolMetricsComparison(ComparisonModel):
    case_count: CountPair
    quality: ToolQualityComparison
    reliability: ToolReliabilityComparison
    cost_and_speed: ToolCostSpeedComparison


class ToolCaseOutcome(ComparisonModel):
    completed: bool
    stop_reason: str
    tool_sequence_match: bool
    arguments_match: bool | None = Field(description="Null unless the sequence matched.")
    final_answer_match: bool | None = Field(description="Null unless completed.")
    trajectory_error: str | None
    requested_tool_call_count: int
    executed_tool_call_count: int
    successful_tool_call_count: int


ToolCaseChange = Literal[
    "stop_reason",
    "tool_sequence",
    "arguments",
    "final_answer",
    "trajectory_error",
    "tool_use",
    "tool_calls",
    "call_counts",
]

# Measured outcomes; a change in any of them makes a case divergent. Which
# tools were called and how often is reported but is not an outcome.
DIVERGENT_CHANGES = frozenset(
    {"stop_reason", "tool_sequence", "arguments", "final_answer", "trajectory_error", "tool_use"}
)


class ToolCasePair(ComparisonModel):
    case_id: str
    tool_necessity: str
    baseline: ToolCaseOutcome
    candidate: ToolCaseOutcome
    divergent: bool = Field(
        description="A measured outcome changed (stop reason, tool sequence, "
        "argument or final-answer match, trajectory error, whether any tool "
        "was requested). Different tool calls alone do not count."
    )
    tool_calls_changed: bool = Field(
        description="The executed tool names, in order, differ."
    )
    changes: list[ToolCaseChange]


class ToolCaseComparison(ComparisonModel):
    status: Literal["available", "not_comparable"] = Field(
        description="Pairs and transitions are given only for comparable runs."
    )
    case_count: int | None
    divergent_case_count: int | None
    pairs: list[ToolCasePair] | None = Field(
        description="Every shared case in case_id order. Not paged: API runs "
        "have at most 100 cases."
    )
    final_answer_match: PairedOutcome = Field(
        description="All cases; an incomplete case counts as not matched."
    )
    trajectory_match: PairedOutcome = Field(description="All cases.")
    status_transitions: list[StatusTransition] = Field(
        description="stop_reason changes."
    )
    baseline_only_case_ids: list[str] = Field(description="Cases only the baseline has.")
    candidate_only_case_ids: list[str] = Field(description="Cases only the candidate has.")


class ToolRunComparison(ComparisonHeader):
    task_type: Literal["tool_use"]
    metrics: ToolMetricsComparison
    cases: ToolCaseComparison


# --- Building ----------------------------------------------------------------


def build_tool_comparison(
    baseline: ToolRunDetail,
    candidate: ToolRunDetail,
    baseline_cases: list[ToolCaseResultRecord],
    candidate_cases: list[ToolCaseResultRecord],
) -> ToolRunComparison:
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
    left_cases = {case.case_id: case for case in baseline_cases}
    right_cases = {case.case_id: case for case in candidate_cases}
    shared = sorted(set(left_cases) & set(right_cases))
    baseline_only = sorted(set(left_cases) - set(right_cases))
    candidate_only = sorted(set(right_cases) - set(left_cases))
    if len(left_cases) != len(baseline_cases) or len(right_cases) != len(candidate_cases):
        reasons.append(
            ComparabilityReason(
                code="case_results_invalid", field=None, baseline=None, candidate=None
            )
        )
    if baseline_only or candidate_only or not shared:
        reasons.append(
            ComparabilityReason(
                code="case_population_mismatch",
                field=None,
                baseline=len(left_cases),
                candidate=len(right_cases),
            )
        )
    reasons.extend(
        ComparabilityReason(
            code="reference_mismatch", field=key, baseline=None, candidate=None
        )
        for key in shared
        if left_cases[key].tool_necessity != right_cases[key].tool_necessity
    )
    comparable = not reasons

    fields = varied_fields(safe_settings(baseline), safe_settings(candidate), tool_factor)
    factors = varied_factors(fields)
    identity_differences = _identity_differences(baseline, candidate)
    return ToolRunComparison(
        comparison_schema_version=COMPARISON_SCHEMA_VERSION,
        task_type="tool_use",
        baseline=list_item(baseline),
        candidate=list_item(candidate),
        comparable=comparable,
        incomparable_reasons=reasons,
        varied_fields=fields,
        varied_factors=factors,
        multiple_factors_varied=len(factors) > 1,
        identity_differences=identity_differences,
        note=None if fields or identity_differences else IDENTICAL_NOTE,
        environment=compare_environments(baseline.environment, candidate.environment),
        metrics=_metrics(baseline.summary, candidate.summary, comparable),
        cases=_cases(
            comparable, shared, left_cases, right_cases, baseline_only, candidate_only
        ),
    )


def _identity_reasons(
    baseline: ToolRunDetail, candidate: ToolRunDetail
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
    for name in TOOL_MATCHING_FIELDS:
        left_value, right_value = getattr(left, name), getattr(right, name)
        if left_value is None or right_value is None:
            code = "identity_unavailable"
        elif left_value != right_value:
            if name == "suite_hash" and _only_wall_time_differs(baseline, candidate):
                continue
            code = "identity_mismatch"
        else:
            continue
        reasons.append(
            ComparabilityReason(
                code=code, field=name, baseline=left_value, candidate=right_value
            )
        )
    return reasons


def _only_wall_time_differs(baseline: ToolRunDetail, candidate: ToolRunDetail) -> bool:
    """Same registered suite dataset; only the run's wall-time budget, which
    enters every case policy and so ``suite_hash``, differs."""
    if baseline.config is None or candidate.config is None:
        return False
    return (
        baseline.dataset.id == candidate.dataset.id
        and baseline.config.max_wall_time_seconds
        != candidate.config.max_wall_time_seconds
    )


def _identity_differences(baseline: ToolRunDetail, candidate: ToolRunDetail) -> list[str]:
    if baseline.identity is None or candidate.identity is None:
        return []
    return [
        name
        for name in TOOL_IDENTITY_FIELDS
        if getattr(baseline.identity, name) != getattr(candidate.identity, name)
    ]


def _tokens(total: ToolTokenTotal) -> tuple[int | None, int, int]:
    return (
        total.observed_sum,
        total.total_turn_count - total.measured_turn_count,
        total.total_turn_count,
    )


def _metrics(
    left: ToolRunSummary | None, right: ToolRunSummary | None, comparable: bool
) -> ToolMetricsComparison:
    def get(summary: ToolRunSummary | None, name: str) -> Any:
        return None if summary is None else getattr(summary, name)

    def rates(name: str) -> RatePair:
        return rate_pair(get(left, name), get(right, name), comparable)

    def counts(name: str) -> CountPair:
        return CountPair(baseline=get(left, name), candidate=get(right, name))

    def tokens(name: str) -> IntTotalPair:
        def side(summary: ToolRunSummary | None) -> tuple[int | None, int, int] | None:
            return None if summary is None else _tokens(getattr(summary.token_usage, name))

        return int_total_pair(side(left), side(right), comparable)

    def stop_reasons(summary: ToolRunSummary | None) -> dict[str, int] | None:
        if summary is None:
            return None
        return {item.reason: item.count for item in summary.stop_reason_counts}

    def trajectory_errors(summary: ToolRunSummary | None) -> dict[str, int] | None:
        if summary is None:
            return None
        return {name: item.count for name, item in summary.trajectory_error_counts.items()}

    return ToolMetricsComparison(
        case_count=counts("case_count"),
        quality=ToolQualityComparison(
            tool_sequence_match=rates("tool_sequence_match"),
            argument_match=rates("argument_match"),
            final_answer_match=rates("final_answer_match"),
            trajectory_match=rates("trajectory_match"),
            tool_use_when_required=rates("tool_use_when_required"),
            tool_abstention_when_not_needed=rates("tool_abstention_when_not_needed"),
            all_case_final_answer_accuracy=rates("all_case_final_answer_accuracy"),
        ),
        reliability=ToolReliabilityComparison(
            completion=rates("completion"),
            argument_unavailable_count=counts("argument_unavailable_count"),
            final_unavailable_count=counts("final_unavailable_count"),
            requested_call_count=counts("requested_call_count"),
            executed_call_count=counts("executed_call_count"),
            successful_call_count=counts("successful_call_count"),
            stop_reason_counts=named_counts(stop_reasons(left), stop_reasons(right)),
            trajectory_error_counts=named_counts(
                trajectory_errors(left), trajectory_errors(right)
            ),
        ),
        cost_and_speed=ToolCostSpeedComparison(
            tokens=ToolTokenComparison(
                input_tokens=tokens("input_tokens"),
                output_tokens=tokens("output_tokens"),
                total_tokens=tokens("total_tokens"),
            ),
            timing=ToolTimingComparison(
                informational_only=True,
                wall_time_ms=FloatPair(
                    baseline=get(left, "wall_time_ms"),
                    candidate=get(right, "wall_time_ms"),
                ),
            ),
        ),
    )


def _outcome(case: ToolCaseResultRecord) -> ToolCaseOutcome:
    return ToolCaseOutcome(
        completed=case.completed,
        stop_reason=case.stop_reason,
        tool_sequence_match=case.tool_sequence_match,
        arguments_match=case.arguments_match,
        final_answer_match=case.final_answer_match,
        trajectory_error=case.trajectory_error,
        requested_tool_call_count=case.requested_tool_call_count,
        executed_tool_call_count=case.executed_tool_call_count,
        successful_tool_call_count=case.successful_tool_call_count,
    )


def _tool_names(case: ToolCaseResultRecord) -> list[Any]:
    return [outcome.get("tool_name") for outcome in case.tool_outcomes]


_OUTCOME_CHANGES: tuple[tuple[ToolCaseChange, str], ...] = (
    ("stop_reason", "stop_reason"),
    ("tool_sequence", "tool_sequence_match"),
    ("arguments", "arguments_match"),
    ("final_answer", "final_answer_match"),
    ("trajectory_error", "trajectory_error"),
)
_CALL_COUNTS = (
    "requested_tool_call_count",
    "executed_tool_call_count",
    "successful_tool_call_count",
)


def _pair(left: ToolCaseResultRecord, right: ToolCaseResultRecord) -> ToolCasePair:
    baseline, candidate = _outcome(left), _outcome(right)
    changes: list[ToolCaseChange] = [
        change
        for change, name in _OUTCOME_CHANGES
        if getattr(baseline, name) != getattr(candidate, name)
    ]
    if (left.requested_tool_call_count > 0) != (right.requested_tool_call_count > 0):
        changes.append("tool_use")
    tool_calls_changed = _tool_names(left) != _tool_names(right)
    if tool_calls_changed:
        changes.append("tool_calls")
    if any(getattr(left, name) != getattr(right, name) for name in _CALL_COUNTS):
        changes.append("call_counts")
    return ToolCasePair(
        case_id=left.case_id,
        tool_necessity=left.tool_necessity,
        baseline=baseline,
        candidate=candidate,
        divergent=any(change in DIVERGENT_CHANGES for change in changes),
        tool_calls_changed=tool_calls_changed,
        changes=changes,
    )


def _final_answer(case: ToolCaseResultRecord) -> bool:
    return case.final_answer_match is True


def _trajectory(case: ToolCaseResultRecord) -> bool:
    return case.trajectory_error is None


def _cases(
    comparable: bool,
    shared: list[str],
    left: dict[str, ToolCaseResultRecord],
    right: dict[str, ToolCaseResultRecord],
    baseline_only: list[str],
    candidate_only: list[str],
) -> ToolCaseComparison:
    if not comparable:
        missing = unavailable_outcome("not_comparable")
        return ToolCaseComparison(
            status="not_comparable",
            case_count=None,
            divergent_case_count=None,
            pairs=None,
            final_answer_match=missing,
            trajectory_match=missing,
            status_transitions=[],
            baseline_only_case_ids=baseline_only,
            candidate_only_case_ids=candidate_only,
        )
    pairs = [_pair(left[key], right[key]) for key in shared]
    return ToolCaseComparison(
        status="available",
        case_count=len(pairs),
        divergent_case_count=sum(pair.divergent for pair in pairs),
        pairs=pairs,
        final_answer_match=paired_outcome(shared, _final_answer, left, right),
        trajectory_match=paired_outcome(shared, _trajectory, left, right),
        status_transitions=status_transitions(
            shared,
            {key: left[key].stop_reason for key in shared},
            {key: right[key].stop_reason for key in shared},
        ),
        baseline_only_case_ids=baseline_only,
        candidate_only_case_ids=candidate_only,
    )
