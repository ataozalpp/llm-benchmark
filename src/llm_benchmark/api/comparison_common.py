"""Building blocks shared by the run comparison views of every family.

A comparison never invents a value: each side keeps the numerator,
denominator or mean its run recorded, and a delta is reported only when both
sides measured the same population of a comparable pair. Latency is shown
side by side without a delta. There is no combined score.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .run_views import Mean, ObservedTokenTotal, Rate, RunEnvironment
from .schemas import RunListItem

COMPARISON_SCHEMA_VERSION = 1


class ComparisonModel(BaseModel):
    # No defaults: input and output schemas stay identical in OpenAPI.
    model_config = ConfigDict(extra="forbid")


# --- Errors -------------------------------------------------------------------

ComparisonErrorCode = Literal[
    "same_run",
    "task_type_mismatch",
    "run_not_completed",
    "comparison_unsupported",
]


class ComparisonRequestError(Exception):
    """A pair of runs that cannot produce a comparison of one family."""

    def __init__(self, code: ComparisonErrorCode, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail

    @property
    def status_code(self) -> int:
        return 422 if self.code == "same_run" else 409


class ComparisonErrorBody(ComparisonModel):
    """Body of a 409 (or 422 for ``same_run``) from the comparison route."""

    detail: str
    code: ComparisonErrorCode


# --- Comparability and settings ----------------------------------------------

ComparabilityReasonCode = Literal[
    "identity_mismatch",
    "identity_unavailable",
    "summary_unavailable",
    "case_population_mismatch",
    "reference_mismatch",
    "case_results_invalid",
]

ReasonValue = str | int | None


class ComparabilityReason(ComparisonModel):
    code: ComparabilityReasonCode
    field: str | None = Field(description="Identity field that differs or is missing.")
    baseline: ReasonValue
    candidate: ReasonValue


VariedValue = str | int | float | bool | list[str] | None


class VariedField(ComparisonModel):
    field: str = Field(description="Dotted path in the safe config view.")
    factor: str = Field(description="Group of related settings this field belongs to.")
    baseline: VariedValue
    candidate: VariedValue


class EnvironmentComparison(ComparisonModel):
    status: Literal["available", "unavailable"] = Field(
        description="unavailable when either run has no readable environment.json."
    )
    differences: list[str] = Field(
        description="environment.json fields that differ (git commit, Python, "
        "OS, packages). Latency of runs from different environments is not "
        "like for like."
    )


def flatten(value: Any, prefix: str = "") -> dict[str, VariedValue]:
    """Dotted paths to scalar values; lists of objects are indexed."""
    if isinstance(value, dict):
        items: dict[str, VariedValue] = {}
        for key, item in value.items():
            items.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return items
    if isinstance(value, list) and any(isinstance(item, dict) for item in value):
        items = {}
        for index, item in enumerate(value):
            items.update(flatten(item, f"{prefix}[{index}]"))
        return items
    if isinstance(value, list):
        return {prefix: [str(item) for item in value]}
    return {prefix: value}


def varied_fields(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    factor_of: Any,
) -> list[VariedField]:
    """Fields whose flattened values differ; a field one side lacks is null."""
    left, right = flatten(baseline), flatten(candidate)
    fields = []
    for name in sorted(set(left) | set(right)):
        if left.get(name) != right.get(name):
            fields.append(
                VariedField(
                    field=name,
                    factor=factor_of(name),
                    baseline=left.get(name),
                    candidate=right.get(name),
                )
            )
    return fields


def varied_factors(fields: list[VariedField]) -> list[str]:
    return list(dict.fromkeys(field.factor for field in fields))


ENVIRONMENT_FIELDS = (
    "git_commit",
    "git_dirty",
    "python_version",
    "python_implementation",
    "operating_system",
    "project_version",
    "pyproject_sha256",
    "runtime_packages",
)


def compare_environments(
    baseline: RunEnvironment | None, candidate: RunEnvironment | None
) -> EnvironmentComparison:
    if baseline is None or candidate is None:
        return EnvironmentComparison(status="unavailable", differences=[])
    return EnvironmentComparison(
        status="available",
        differences=[
            name
            for name in ENVIRONMENT_FIELDS
            if getattr(baseline, name) != getattr(candidate, name)
        ],
    )


IDENTICAL_NOTE = (
    "Identical configuration; differences reflect generation nondeterminism "
    "or endpoint changes."
)


# --- Metric pairs ---------------------------------------------------------------

DeltaStatus = Literal[
    "available",
    "not_comparable",
    "value_missing",
    "denominators_differ",
    "partially_measured",
]


class RatePair(ComparisonModel):
    baseline: Rate | None
    candidate: Rate | None
    delta: float | None = Field(
        description="candidate.rate - baseline.rate; only when delta_status is "
        "available (comparable runs, equal denominators)."
    )
    delta_status: DeltaStatus


class MeanPair(ComparisonModel):
    baseline: Mean | None
    candidate: Mean | None
    delta: float | None = Field(
        description="candidate.mean - baseline.mean; only when both measured "
        "the same number of cases out of the same eligible cases."
    )
    delta_status: DeltaStatus


class CountPair(ComparisonModel):
    baseline: int | None
    candidate: int | None


class NamedCountPair(ComparisonModel):
    name: str
    baseline: int | None = Field(description="Null when that run has no summary.")
    candidate: int | None


class TokenTotalPair(ComparisonModel):
    baseline: ObservedTokenTotal | None
    candidate: ObservedTokenTotal | None
    delta: int | None = Field(
        description="Difference of observed sums; only when every case of both "
        "runs reported the count."
    )
    delta_status: DeltaStatus


class IntTotalPair(ComparisonModel):
    """A summed count with the number of cases (or turns) that did not report it."""

    baseline: int | None
    candidate: int | None
    baseline_missing_count: int | None
    candidate_missing_count: int | None
    delta: int | None = Field(
        description="candidate - baseline; only when no case of either run "
        "is missing the count and both runs have the same population."
    )
    delta_status: DeltaStatus


def int_total_pair(
    baseline: tuple[int | None, int, int] | None,
    candidate: tuple[int | None, int, int] | None,
    comparable: bool,
) -> IntTotalPair:
    """Each side is (sum, missing count, population) or None without a summary."""
    status: DeltaStatus
    delta = None
    if not comparable:
        status = "not_comparable"
    elif baseline is None or candidate is None or None in (baseline[0], candidate[0]):
        status = "value_missing"
    elif baseline[1] or candidate[1]:
        status = "partially_measured"
    elif baseline[2] != candidate[2]:
        status = "denominators_differ"
    else:
        status = "available"
        delta = candidate[0] - baseline[0]  # type: ignore[operator]
    return IntTotalPair(
        baseline=None if baseline is None else baseline[0],
        candidate=None if candidate is None else candidate[0],
        baseline_missing_count=None if baseline is None else baseline[1],
        candidate_missing_count=None if candidate is None else candidate[1],
        delta=delta,
        delta_status=status,
    )


class FloatPair(ComparisonModel):
    """Side-by-side values without a delta (latency is information only)."""

    baseline: float | None
    candidate: float | None


def rate_pair(baseline: Rate | None, candidate: Rate | None, comparable: bool) -> RatePair:
    status: DeltaStatus
    delta = None
    if not comparable:
        status = "not_comparable"
    elif baseline is None or candidate is None or None in (baseline.rate, candidate.rate):
        status = "value_missing"
    elif baseline.denominator != candidate.denominator:
        status = "denominators_differ"
    else:
        status = "available"
        delta = candidate.rate - baseline.rate  # type: ignore[operator]
    return RatePair(baseline=baseline, candidate=candidate, delta=delta, delta_status=status)


def mean_pair(baseline: Mean | None, candidate: Mean | None, comparable: bool) -> MeanPair:
    status: DeltaStatus
    delta = None
    if not comparable:
        status = "not_comparable"
    elif baseline is None or candidate is None or None in (baseline.mean, candidate.mean):
        status = "value_missing"
    elif (baseline.measured_case_count, baseline.eligible_case_count) != (
        candidate.measured_case_count,
        candidate.eligible_case_count,
    ):
        status = "denominators_differ"
    else:
        status = "available"
        delta = candidate.mean - baseline.mean  # type: ignore[operator]
    return MeanPair(baseline=baseline, candidate=candidate, delta=delta, delta_status=status)


def token_pair(
    baseline: ObservedTokenTotal | None,
    candidate: ObservedTokenTotal | None,
    comparable: bool,
) -> TokenTotalPair:
    status: DeltaStatus
    delta = None
    if not comparable:
        status = "not_comparable"
    elif baseline is None or candidate is None:
        status = "value_missing"
    elif any(
        side.measured_case_count != side.total_case_count
        for side in (baseline, candidate)
    ):
        status = "partially_measured"
    elif baseline.total_case_count != candidate.total_case_count:
        status = "denominators_differ"
    else:
        status = "available"
        delta = candidate.observed_sum - baseline.observed_sum
    return TokenTotalPair(
        baseline=baseline, candidate=candidate, delta=delta, delta_status=status
    )


def named_counts(
    baseline: dict[str, int] | None, candidate: dict[str, int] | None
) -> list[NamedCountPair]:
    names = sorted(set(baseline or {}) | set(candidate or {}))
    return [
        NamedCountPair(
            name=name,
            baseline=None if baseline is None else baseline.get(name, 0),
            candidate=None if candidate is None else candidate.get(name, 0),
        )
        for name in names
    ]


# --- Paired case outcomes -------------------------------------------------------


class OutcomeGroup(ComparisonModel):
    count: int = Field(ge=0)
    case_ids: list[str]


class PairedOutcome(ComparisonModel):
    """How one pass/fail outcome moved between the runs, case by case."""

    status: Literal["available", "not_comparable", "value_missing"]
    denominator: int | None = Field(description="Cases the outcome applies to.")
    both_correct: OutcomeGroup | None
    baseline_only_correct: OutcomeGroup | None = Field(
        description="Passed in the baseline, failed in the candidate."
    )
    candidate_only_correct: OutcomeGroup | None = Field(
        description="Failed in the baseline, passed in the candidate."
    )
    both_incorrect: OutcomeGroup | None
    baseline_rate: float | None
    candidate_rate: float | None
    delta: float | None


def unavailable_outcome(
    status: Literal["not_comparable", "value_missing"],
) -> PairedOutcome:
    return PairedOutcome(
        status=status,
        denominator=None,
        both_correct=None,
        baseline_only_correct=None,
        candidate_only_correct=None,
        both_incorrect=None,
        baseline_rate=None,
        candidate_rate=None,
        delta=None,
    )


def paired_outcome(case_ids: list[str], outcome: Any, baseline: Any, candidate: Any) -> PairedOutcome:
    """Group ``case_ids`` by ``outcome(row)`` in each run (rows keyed by id)."""
    groups: dict[str, list[str]] = {
        "both_correct": [],
        "baseline_only_correct": [],
        "candidate_only_correct": [],
        "both_incorrect": [],
    }
    for case_id in sorted(case_ids):
        left, right = outcome(baseline[case_id]), outcome(candidate[case_id])
        if left and right:
            groups["both_correct"].append(case_id)
        elif left:
            groups["baseline_only_correct"].append(case_id)
        elif right:
            groups["candidate_only_correct"].append(case_id)
        else:
            groups["both_incorrect"].append(case_id)
    total = len(case_ids)
    left_count = len(groups["both_correct"]) + len(groups["baseline_only_correct"])
    right_count = len(groups["both_correct"]) + len(groups["candidate_only_correct"])

    def rate(count: int) -> float | None:
        return count / total if total else None

    return PairedOutcome(
        status="available",
        denominator=total,
        **{
            name: OutcomeGroup(count=len(ids), case_ids=ids)
            for name, ids in groups.items()
        },
        baseline_rate=rate(left_count),
        candidate_rate=rate(right_count),
        delta=rate(right_count - left_count),
    )


class StatusTransition(ComparisonModel):
    from_status: str
    to_status: str
    case_ids: list[str]


def status_transitions(
    case_ids: list[str], baseline: dict[str, str], candidate: dict[str, str]
) -> list[StatusTransition]:
    grouped: dict[tuple[str, str], list[str]] = {}
    for case_id in sorted(case_ids):
        left, right = baseline[case_id], candidate[case_id]
        if left != right:
            grouped.setdefault((left, right), []).append(case_id)
    return [
        StatusTransition(from_status=left, to_status=right, case_ids=ids)
        for (left, right), ids in sorted(grouped.items())
    ]


# --- Shared header --------------------------------------------------------------


class ComparisonHeader(ComparisonModel):
    comparison_schema_version: Literal[1]
    baseline: RunListItem
    candidate: RunListItem
    comparable: bool = Field(
        description="False when the runs did not evaluate the same cases the "
        "same way; metrics are then shown side by side without deltas."
    )
    incomparable_reasons: list[ComparabilityReason]
    varied_fields: list[VariedField] = Field(
        description="Safe config fields that differ; redacted fields (URLs, "
        "paths, credential names) are never compared."
    )
    varied_factors: list[str]
    multiple_factors_varied: bool = Field(
        description="More than one factor differs: a metric change cannot be "
        "attributed to a single setting."
    )
    identity_differences: list[str] = Field(
        description="Recorded identity hashes that differ (run fingerprints "
        "excluded); shows differences the safe config does not."
    )
    note: str | None
    environment: EnvironmentComparison


def list_item(detail: RunListItem) -> RunListItem:
    """The compact run row of a run detail (a RunListItem subclass)."""
    return RunListItem.model_validate(
        {name: getattr(detail, name) for name in RunListItem.model_fields}
    )


def safe_settings(detail: Any, *, drop: tuple[str, ...] = ()) -> dict[str, Any]:
    """Safe config of a run detail plus its registered model, for varied_fields."""
    values: dict[str, Any] = {"registered_model": {"id": detail.model.id}}
    if detail.config is not None:
        config = detail.config.model_dump(mode="json")
        for name in ("redacted_fields", "schema_version", *drop):
            config.pop(name, None)
        values.update(config)
    return values
