"""Compare two completed runs of the same family for the results UI.

Preconditions are request errors: the same run twice (422), runs of different
task types (409 ``task_type_mismatch``; the response is a union over one
family) or a run that is not completed (409 ``run_not_completed``). Two
completed runs of one family always produce a comparison; when they did not
evaluate the same cases the same way it has ``comparable: false`` with the
reasons, and metrics are shown without deltas.
"""

from __future__ import annotations

from llm_benchmark.db.registry import RegistryRepositories
from llm_benchmark.run_artifacts import RunArtifactReader

from .comparison_common import ComparisonRequestError
from .rag_comparison import RagRunComparison, build_rag_comparison
from .run_views import RagRunDetail, build_run_detail

# Becomes a union discriminated on task_type once MCQ and tool-use join.
RunComparison = RagRunComparison


def build_run_comparison(
    registry: RegistryRepositories,
    reader: RunArtifactReader,
    *,
    baseline_id: int,
    candidate_id: int,
) -> RagRunComparison:
    if baseline_id == candidate_id:
        raise ComparisonRequestError(
            "same_run", "Baseline and candidate must be two different runs"
        )
    baseline_record = registry.runs.get_detail(baseline_id)
    candidate_record = registry.runs.get_detail(candidate_id)
    baseline_type = baseline_record.task_type.value
    candidate_type = candidate_record.task_type.value
    if baseline_type != candidate_type:
        raise ComparisonRequestError(
            "task_type_mismatch",
            f"Runs have different task types: baseline is {baseline_type}, "
            f"candidate is {candidate_type}",
        )
    for label, record in (("baseline", baseline_record), ("candidate", candidate_record)):
        if record.status.value != "completed":
            raise ComparisonRequestError(
                "run_not_completed",
                f"Only completed runs can be compared: {label} run is "
                f"{record.status.value}",
            )
    if baseline_type != "rag":
        raise ComparisonRequestError(
            "comparison_unsupported",
            f"Comparison of {baseline_type} runs is not available yet",
        )
    baseline = build_run_detail(baseline_record, reader)
    candidate = build_run_detail(candidate_record, reader)
    assert isinstance(baseline, RagRunDetail) and isinstance(candidate, RagRunDetail)
    return build_rag_comparison(
        baseline,
        candidate,
        registry.rag_cases.list_by_run_id(baseline_id),
        registry.rag_cases.list_by_run_id(candidate_id),
    )
