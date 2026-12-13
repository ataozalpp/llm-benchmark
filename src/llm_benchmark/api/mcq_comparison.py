"""Comparison view of two completed multiple-choice runs.

Comparability comes from ``BenchmarkComparisonService.assess``: the same
registered dataset (name, source, revision, split, adapter), prompt template,
parser, evaluator and scoring mode, and the same sample population with the
same reference answers. Model and generation settings are what a comparison
varies. Metrics are the stored summary's (``McqMetrics``); cases come from
``sample_results``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from llm_benchmark.comparison import BenchmarkComparisonService
from llm_benchmark.db.records import SampleResultRecord
from llm_benchmark.db.registry import RegistryRepositories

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
from .run_views import McqMetrics, McqRunDetail, McqRunSummary

# Identity values recorded in the summary; reported when they differ.
MCQ_IDENTITY_FIELDS = (
    "dataset_manifest_hash",
    "prompt_template_hash",
    "prompt_version",
    "parser_version",
    "evaluator_version",
)
# Registration differences the safe config does not show.
MCQ_REGISTRATION_DIFFERENCES = ("reasoning_policy", "endpoint_identity", "provider_identity")

_POPULATION_BLOCKS = frozenset({"sample_results_missing", "sample_population"})
_PROVENANCE_BLOCKS = frozenset(
    {"evaluation_provenance_missing", "generation_provenance_missing"}
)
_SELECTION_FIELDS = frozenset(
    {"profile", "sample_size", "samples_per_category", "category_filter", "sample_ids"}
)
_MODEL_FIELDS = frozenset({"provider", "endpoint_alias", "model_id"})


def mcq_factor(field: str) -> str:
    if field.startswith("registered_model."):
        return "model"
    if field.startswith("models["):
        name = field.split(".", 1)[1] if "." in field else field
        return "model" if name in _MODEL_FIELDS else "generation"
    if field.startswith("dataset."):
        name = field.split(".", 1)[1]
        return "dataset_selection" if name in _SELECTION_FIELDS else "dataset"
    if field == "evaluation.prompt_version":
        return "prompt_version"
    return field.split(".", 1)[0]


# --- Response models ---------------------------------------------------------


class McqQualityComparison(ComparisonModel):
    accuracy: RatePair = Field(description="correct / total_samples.")
    answered_accuracy: RatePair = Field(description="correct / (correct + incorrect).")


class McqFormatComparison(ComparisonModel):
    parse_success: RatePair
    format_failure: RatePair
    unparseable_count: CountPair


class McqReliabilityComparison(ComparisonModel):
    request_success: RatePair
    failed_request_count: CountPair
    error_type_distribution: list[NamedCountPair]


class McqTokenComparison(ComparisonModel):
    total_prompt_tokens: IntTotalPair
    total_completion_tokens: IntTotalPair
    total_tokens: IntTotalPair
    total_reasoning_output_tokens: IntTotalPair


class McqTimingComparison(ComparisonModel):
    informational_only: Literal[True] = Field(
        description="Latency has no delta: it depends on the machine and load."
    )
    latency_mean_ms: FloatPair
    latency_p50_ms: FloatPair
    latency_p95_ms: FloatPair
    time_to_first_token_mean_ms: FloatPair
    tokens_per_second_mean: FloatPair
    run_wall_time_ms: FloatPair


class McqCostSpeedComparison(ComparisonModel):
    tokens: McqTokenComparison
    timing: McqTimingComparison


class McqMetricsComparison(ComparisonModel):
    total_samples: CountPair
    correct_count: CountPair
    quality: McqQualityComparison
    format: McqFormatComparison
    reliability: McqReliabilityComparison
    cost_and_speed: McqCostSpeedComparison


class McqCategoryComparison(ComparisonModel):
    category: str
    metrics: McqMetricsComparison


class McqBreakdownComparison(ComparisonModel):
    status: Literal["available", "not_comparable", "multiple_models"] = Field(
        description="multiple_models: a run's summary covers more than one model, "
        "so its categories cannot be read for one model."
    )
    by_category: list[McqCategoryComparison] | None


class McqCaseOutcome(ComparisonModel):
    evaluation_status: str
    request_status: str
    parse_status: str
    parsed_answer: str | None
    is_correct: bool
    error_type: str | None


McqCaseChange = Literal[
    "evaluation_status", "request_status", "parse_status", "error_type", "answer"
]
DIVERGENT_CHANGES = frozenset(
    {"evaluation_status", "request_status", "parse_status", "error_type"}
)


class McqCasePair(ComparisonModel):
    sample_id: str
    category: str | None
    correct_answer: str | None
    baseline: McqCaseOutcome
    candidate: McqCaseOutcome
    divergent: bool = Field(
        description="Evaluation, request or parse status or error type changed; "
        "a different wrong answer alone does not count."
    )
    answer_changed: bool = Field(description="Parsed answer letter differs.")
    changes: list[McqCaseChange]


class McqCaseComparison(ComparisonModel):
    status: Literal["available", "not_comparable"]
    case_count: int | None
    divergent_case_count: int | None
    pairs: list[McqCasePair] | None = Field(
        description="Every shared sample in sample_id order. Not paged: API "
        "runs have at most 100 samples."
    )
    correct: PairedOutcome = Field(description="All samples; correct vs not.")
    status_transitions: list[StatusTransition] = Field(
        description="evaluation_status changes."
    )
    baseline_only_case_ids: list[str]
    candidate_only_case_ids: list[str]


class McqRunComparison(ComparisonHeader):
    task_type: Literal["multiple_choice"]
    consistency_warnings: list[str] = Field(
        description="Stored summary counts that disagree with the sample rows; "
        "sample rows remain authoritative for cases."
    )
    metrics: McqMetricsComparison
    breakdown: McqBreakdownComparison
    cases: McqCaseComparison


# --- Building ----------------------------------------------------------------


def build_mcq_comparison(
    registry: RegistryRepositories, baseline: McqRunDetail, candidate: McqRunDetail
) -> McqRunComparison:
    service = BenchmarkComparisonService(
        runs=registry.runs,
        samples=registry.samples,
        models=registry.models,
        datasets=registry.datasets,
        endpoints=registry.endpoints,
    )
    assessment = service.assess(
        baseline_run_id=baseline.id, candidate_run_id=candidate.id
    )
    reasons = [
        _reason(name, baseline, candidate)
        for name in assessment.blocking_differences
    ]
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
    comparable = not reasons

    left = {row.sample_id: row for row in registry.samples.list_by_run_id(baseline.id)}
    right = {row.sample_id: row for row in registry.samples.list_by_run_id(candidate.id)}

    fields = varied_fields(
        safe_settings(baseline, drop=("experiment_name",)),
        safe_settings(candidate, drop=("experiment_name",)),
        mcq_factor,
    )
    factors = varied_factors(fields)
    differences = _identity_differences(baseline, candidate) + [
        name
        for name in MCQ_REGISTRATION_DIFFERENCES
        if name in assessment.conditional_differences
        or name in assessment.contextual_differences
    ]
    return McqRunComparison(
        comparison_schema_version=COMPARISON_SCHEMA_VERSION,
        task_type="multiple_choice",
        baseline=list_item(baseline),
        candidate=list_item(candidate),
        comparable=comparable,
        incomparable_reasons=reasons,
        varied_fields=fields,
        varied_factors=factors,
        multiple_factors_varied=len(factors) > 1,
        identity_differences=differences,
        note=None if fields or differences else IDENTICAL_NOTE,
        environment=compare_environments(baseline.environment, candidate.environment),
        consistency_warnings=list(assessment.warnings),
        metrics=_metrics(
            _overall(baseline.summary), _overall(candidate.summary), comparable
        ),
        breakdown=_breakdown(baseline.summary, candidate.summary, comparable),
        cases=_cases(left, right, comparable),
    )


def _reason(
    name: str, baseline: McqRunDetail, candidate: McqRunDetail
) -> ComparabilityReason:
    if name in _POPULATION_BLOCKS:
        return ComparabilityReason(
            code="case_population_mismatch",
            field=None,
            baseline=baseline.case_count,
            candidate=candidate.case_count,
        )
    if name == "reference_data":
        return ComparabilityReason(
            code="reference_mismatch", field=None, baseline=None, candidate=None
        )
    if name == "duplicate_sample_ids":
        return ComparabilityReason(
            code="case_results_invalid", field=None, baseline=None, candidate=None
        )
    if name in _PROVENANCE_BLOCKS:
        return ComparabilityReason(
            code="identity_unavailable", field=name, baseline=None, candidate=None
        )
    return ComparabilityReason(
        code="identity_mismatch",
        field=name,
        baseline=_identity_value(baseline, name),
        candidate=_identity_value(candidate, name),
    )


def _identity_value(detail: McqRunDetail, name: str) -> str | None:
    if detail.identity is None or name not in type(detail.identity).model_fields:
        return None
    value = getattr(detail.identity, name)
    return None if value is None else str(value)


def _identity_differences(baseline: McqRunDetail, candidate: McqRunDetail) -> list[str]:
    if baseline.identity is None or candidate.identity is None:
        return []
    return [
        name
        for name in MCQ_IDENTITY_FIELDS
        if getattr(baseline.identity, name) != getattr(candidate.identity, name)
    ]


def _overall(summary: McqRunSummary | None) -> McqMetrics | None:
    return None if summary is None else summary.overall


def _metrics(
    left: McqMetrics | None, right: McqMetrics | None, comparable: bool
) -> McqMetricsComparison:
    def get(block: McqMetrics | None, name: str) -> Any:
        return None if block is None else getattr(block, name)

    def rates(name: str) -> RatePair:
        return rate_pair(get(left, name), get(right, name), comparable)

    def counts(name: str) -> CountPair:
        return CountPair(baseline=get(left, name), candidate=get(right, name))

    def tokens(name: str, missing: str) -> IntTotalPair:
        def side(block: McqMetrics | None) -> tuple[int | None, int, int] | None:
            if block is None:
                return None
            return (
                getattr(block.tokens, name),
                getattr(block.tokens, missing),
                block.total_samples,
            )

        return int_total_pair(side(left), side(right), comparable)

    def timed(name: str) -> FloatPair:
        return FloatPair(
            baseline=None if left is None else getattr(left.latency, name),
            candidate=None if right is None else getattr(right.latency, name),
        )

    return McqMetricsComparison(
        total_samples=counts("total_samples"),
        correct_count=counts("correct_count"),
        quality=McqQualityComparison(
            accuracy=rates("accuracy"), answered_accuracy=rates("answered_accuracy")
        ),
        format=McqFormatComparison(
            parse_success=rates("parse_success"),
            format_failure=rates("format_failure"),
            unparseable_count=counts("unparseable_count"),
        ),
        reliability=McqReliabilityComparison(
            request_success=rates("request_success"),
            failed_request_count=counts("failed_request_count"),
            error_type_distribution=named_counts(
                get(left, "error_type_distribution"),
                get(right, "error_type_distribution"),
            ),
        ),
        cost_and_speed=McqCostSpeedComparison(
            tokens=McqTokenComparison(
                total_prompt_tokens=tokens(
                    "total_prompt_tokens", "token_usage_missing_count"
                ),
                total_completion_tokens=tokens(
                    "total_completion_tokens", "token_usage_missing_count"
                ),
                total_tokens=tokens("total_tokens", "token_usage_missing_count"),
                total_reasoning_output_tokens=tokens(
                    "total_reasoning_output_tokens",
                    "reasoning_token_usage_missing_count",
                ),
            ),
            timing=McqTimingComparison(
                informational_only=True,
                latency_mean_ms=timed("latency_mean_ms"),
                latency_p50_ms=timed("latency_p50_ms"),
                latency_p95_ms=timed("latency_p95_ms"),
                time_to_first_token_mean_ms=timed("time_to_first_token_mean_ms"),
                tokens_per_second_mean=timed("tokens_per_second_mean"),
                run_wall_time_ms=timed("run_wall_time_ms"),
            ),
        ),
    )


def _categories(summary: McqRunSummary) -> dict[str, McqMetrics] | None:
    """Categories of the run's single model; None when it has several."""
    if len(summary.by_model) != 1:
        return None
    prefix = f"{next(iter(summary.by_model))}:"
    return {
        key.removeprefix(prefix): value
        for key, value in summary.by_model_category.items()
        if key.startswith(prefix)
    }


def _breakdown(
    left: McqRunSummary | None, right: McqRunSummary | None, comparable: bool
) -> McqBreakdownComparison:
    if not comparable or left is None or right is None:
        return McqBreakdownComparison(status="not_comparable", by_category=None)
    left_categories, right_categories = _categories(left), _categories(right)
    if left_categories is None or right_categories is None:
        return McqBreakdownComparison(status="multiple_models", by_category=None)
    return McqBreakdownComparison(
        status="available",
        by_category=[
            McqCategoryComparison(
                category=name,
                metrics=_metrics(
                    left_categories.get(name), right_categories.get(name), comparable
                ),
            )
            for name in sorted(set(left_categories) | set(right_categories))
        ],
    )


def _outcome(row: SampleResultRecord) -> McqCaseOutcome:
    return McqCaseOutcome(
        evaluation_status=row.evaluation_status,
        request_status=row.request_status,
        parse_status=row.parse_status,
        parsed_answer=row.parsed_answer,
        is_correct=row.is_correct,
        error_type=row.error_type,
    )


def _pair(left: SampleResultRecord, right: SampleResultRecord) -> McqCasePair:
    baseline, candidate = _outcome(left), _outcome(right)
    changes: list[McqCaseChange] = [
        name
        for name in ("evaluation_status", "request_status", "parse_status", "error_type")
        if getattr(baseline, name) != getattr(candidate, name)
    ]
    answer_changed = baseline.parsed_answer != candidate.parsed_answer
    if answer_changed:
        changes.append("answer")
    return McqCasePair(
        sample_id=left.sample_id,
        category=left.category,
        correct_answer=left.correct_answer,
        baseline=baseline,
        candidate=candidate,
        divergent=any(change in DIVERGENT_CHANGES for change in changes),
        answer_changed=answer_changed,
        changes=changes,
    )


def _cases(
    left: dict[str, SampleResultRecord],
    right: dict[str, SampleResultRecord],
    comparable: bool,
) -> McqCaseComparison:
    baseline_only = sorted(set(left) - set(right))
    candidate_only = sorted(set(right) - set(left))
    if not comparable:
        return McqCaseComparison(
            status="not_comparable",
            case_count=None,
            divergent_case_count=None,
            pairs=None,
            correct=unavailable_outcome("not_comparable"),
            status_transitions=[],
            baseline_only_case_ids=baseline_only,
            candidate_only_case_ids=candidate_only,
        )
    shared = sorted(set(left) & set(right))
    pairs = [_pair(left[key], right[key]) for key in shared]
    return McqCaseComparison(
        status="available",
        case_count=len(pairs),
        divergent_case_count=sum(pair.divergent for pair in pairs),
        pairs=pairs,
        correct=paired_outcome(shared, lambda row: row.is_correct, left, right),
        status_transitions=status_transitions(
            shared,
            {key: left[key].evaluation_status for key in shared},
            {key: right[key].evaluation_status for key in shared},
        ),
        baseline_only_case_ids=baseline_only,
        candidate_only_case_ids=candidate_only,
    )
