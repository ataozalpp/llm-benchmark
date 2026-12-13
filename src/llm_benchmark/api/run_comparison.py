"""Compare two completed runs of the same family for the results UI.

Preconditions are request errors: the same run twice (422), runs of different
task types (409 ``task_type_mismatch``; the response is a union over one
family) or a run that is not completed (409 ``run_not_completed``). Two
completed runs of one family always produce a comparison; when they did not
evaluate the same cases the same way it has ``comparable: false`` with the
reasons, and metrics are shown without deltas.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from llm_benchmark.db.registry import RegistryRepositories
from llm_benchmark.run_artifacts import RunArtifactReader

from .comparison_common import ComparisonRequestError
from .mcq_comparison import McqRunComparison, build_mcq_comparison
from .rag_comparison import RagRunComparison, build_rag_comparison
from .run_views import McqRunDetail, RagRunDetail, ToolRunDetail, build_run_detail
from .tool_comparison import ToolRunComparison, build_tool_comparison

RunComparison = Annotated[
    McqRunComparison | RagRunComparison | ToolRunComparison,
    Field(discriminator="task_type"),
]


def build_run_comparison(
    registry: RegistryRepositories,
    reader: RunArtifactReader,
    *,
    baseline_id: int,
    candidate_id: int,
) -> McqRunComparison | RagRunComparison | ToolRunComparison:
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
    baseline = build_run_detail(baseline_record, reader)
    candidate = build_run_detail(candidate_record, reader)
    if isinstance(baseline, McqRunDetail) and isinstance(candidate, McqRunDetail):
        return build_mcq_comparison(registry, baseline, candidate)
    if isinstance(baseline, ToolRunDetail) and isinstance(candidate, ToolRunDetail):
        return build_tool_comparison(
            baseline,
            candidate,
            registry.tool_cases.list_by_run_id(baseline_id),
            registry.tool_cases.list_by_run_id(candidate_id),
        )
    assert isinstance(baseline, RagRunDetail) and isinstance(candidate, RagRunDetail)
    return build_rag_comparison(
        baseline,
        candidate,
        registry.rag_cases.list_by_run_id(baseline_id),
        registry.rag_cases.list_by_run_id(candidate_id),
    )
