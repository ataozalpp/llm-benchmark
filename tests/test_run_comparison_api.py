"""GET /api/v1/runs/compare: comparability, varied settings, metrics, cases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from llm_benchmark.api import create_app
from llm_benchmark.application import _to_sample_input
from llm_benchmark.config import load_config
from llm_benchmark.dataset_ingestion import TOOL_SUITE_ADAPTER_TYPE
from llm_benchmark.db.records import RagCaseResultCreate, ToolCaseResultCreate
from llm_benchmark.db.registry import create_registry_repositories
from llm_benchmark.runner import execute_benchmark

SECRET_DIR = "C:/secret/run-output"
SECRET_URL = "http://10.9.8.7:1234/v1"
SUITE_KEY = "upload://sha256/" + "b" * 64


@pytest.fixture
def api(tmp_path: Path) -> dict[str, Any]:
    database_url = f"sqlite:///{(tmp_path / 'compare.sqlite').as_posix()}"
    alembic_config = Config("alembic.ini")
    alembic_config.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(alembic_config, "head")
    registry = create_registry_repositories(database_url)
    output_root = tmp_path / "artifacts"
    endpoint = registry.endpoints.create(
        name="endpoint",
        provider_type="openai_compatible",
        base_url=SECRET_URL,
        credential_env_var=None,
    )
    model = registry.models.create(
        name="Model",
        model_identifier="model-id",
        endpoint_id=endpoint.id,
        reasoning_policy="unsupported",
    )
    datasets = {
        task_type: registry.datasets.create(
            name=f"{task_type}-dataset",
            source_type="uploaded",
            source_uri=f"upload://sha256/{'a' * 63}{index}",
            revision=None,
            split="test",
            task_type=task_type,
            adapter_type=adapter_type,
        ).id
        for index, (task_type, adapter_type) in enumerate(
            (
                ("rag", "rag_json_v1"),
                ("multiple_choice", "local_jsonl"),
                ("tool_use", TOOL_SUITE_ADAPTER_TYPE),
            )
        )
    }
    app = create_app(registry, run_output_root=output_root)
    with TestClient(app) as client:
        yield {
            "client": client,
            "registry": registry,
            "output_root": output_root,
            "tmp_path": tmp_path,
            "model": model.id,
            "datasets": datasets,
            "count": 0,
        }


# --- Stored data builders -----------------------------------------------------


def rag_config(**overrides: Any) -> dict[str, Any]:
    config = {
        "schema_version": 1,
        "suite_path": SUITE_KEY,
        "retriever": "bm25",
        "embedding": None,
        "hybrid": None,
        "k": 4,
        "max_context_chars": 1200,
        "provider": "openai_compatible",
        "model": {
            "provider": "openai_compatible",
            "endpoint_alias": "local-rag",
            "model_id": "qwen-small",
            "base_url": SECRET_URL,
            "temperature": 0.0,
            "max_output_tokens": 256,
            "timeout_seconds": 60.0,
        },
        "prompt_version": "rag-grounded-json-v3",
        "structured_output": "none",
        "output_dir": SECRET_DIR,
    }
    model_overrides = overrides.pop("model", {})
    config.update(overrides)
    config["model"].update(model_overrides)
    return config


def rate(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
    }


def metric_block(*, v3: bool = True, exact: int = 1, cases: int = 4) -> dict[str, Any]:
    answerable = cases - 1
    block: dict[str, Any] = {
        "case_count": cases,
        "answerable_case_count": answerable,
        "unanswerable_case_count": 1,
        "status_counts": {
            "completed": cases - 1,
            "invalid_response": 1,
            "incomplete_response": 0,
            "provider_failed": 0,
        },
        "invalid_response_reasons": {"missing_citations": 1},
        "completion": rate(cases - 1, cases),
        "answer_exact_match": rate(exact, answerable),
        "answer_exact_match_given_full_context": rate(exact, answerable),
        "unanswerable_abstention": rate(1, 1),
        "context_evidence_recall": {
            "mean": 0.5,
            "measured_case_count": answerable,
            "eligible_case_count": answerable,
        },
        "citation_validity": {
            "mean": 1.0,
            "measured_case_count": cases - 1,
            "eligible_case_count": cases - 1,
        },
        "no_citation_case_count": 1,
        "token_usage": {
            "input_tokens": {
                "observed_sum": 400,
                "measured_case_count": cases,
                "total_case_count": cases,
            },
            "output_tokens": {
                "observed_sum": 40,
                "measured_case_count": cases - 1,
                "total_case_count": cases,
            },
        },
    }
    if v3:
        block["answer_contains_reference"] = rate(exact + 1, answerable)
        block["abstention_attempted"] = rate(1, 1)
    return block


def rag_summary(
    version: int = 3, *, exact: int = 1, types: tuple[str, ...] = ("single_hop",)
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        **metric_block(v3=version >= 3, exact=exact),
        "run_id": "artifact-run",
        "model_load_ms": None,
        "index_build_ms": 1.5,
        "retrieval_total_ms": 2.0,
        "generation_total_ms": 30.0 + exact,
        "wall_time_ms": 40.0 + exact,
    }
    if version >= 2:
        summary["summary_schema_version"] = version
        summary["by_scenario_type"] = {
            name: metric_block(v3=version >= 3, exact=exact) for name in types
        }
    return summary


MANIFEST = {
    "corpus_hash": "1" * 64,
    "suite_hash": "2" * 64,
    "retriever_profile_hash": "3" * 64,
    "context_policy_version": "whole-chunk-json-chars-v1",
    "prompt_version": "rag-grounded-json-v3",
    "generation_config_hash": "4" * 64,
    "evaluation_config_hash": "5" * 64,
    "evaluator_version": "rag-match-v2",
    "run_fingerprint": "6" * 64,
    "artifact_schema_version": 2,
    "run_id": "f" * 32,
    "status": "completed",
    "trace_status": "complete",
}
ENVIRONMENT = {
    "python_version": "3.12.7",
    "python_implementation": "CPython",
    "operating_system": "Windows-11",
    "project_version": "0.1.0",
    "git_commit": "0" * 40,
    "git_dirty": False,
    "git_commit_source": "git",
    "runtime_packages": ["fastapi==0.119.1"],
    "pyproject_sha256": "e" * 64,
}


def case(
    query_id: str,
    *,
    answerable: bool = True,
    status: str = "completed",
    exact: bool = True,
    contains: bool = True,
    abstained: bool = False,
    answer: str = "answer",
    scenario_type: str | None = "single_hop",
    context: tuple[str, ...] = ("c1",),
    recall: float = 1.0,
    failure_code: str | None = None,
    v3: bool = True,
) -> RagCaseResultCreate:
    completed = status == "completed"
    evaluation = None
    if completed:
        evaluation = {
            "query_id": query_id,
            "answer_exact_match": exact if answerable else None,
            "abstention_correct": abstained == (not answerable),
            "context_evidence_recall": recall if answerable else None,
            "citation_validity": 1.0,
            "citation_evidence_recall": 1.0 if answerable else None,
            "citation_count": 1,
        }
        if v3:
            evaluation["answer_contains_reference"] = contains if answerable else None
    return RagCaseResultCreate(
        query_id=query_id,
        answerable=answerable,
        scenario_type=scenario_type,
        status=status,
        failure_code=failure_code if not completed else None,
        retrieved_chunk_ids=list(context),
        context_chunk_ids=list(context),
        raw_response="{}",
        parsed_answer=(
            {"answer": answer, "citations": ["c1"], "abstained": abstained}
            if completed
            else None
        ),
        evaluation=evaluation,
        input_tokens=100,
        output_tokens=10,
    )


def default_cases() -> list[RagCaseResultCreate]:
    return [
        case("q-a"),
        case("q-b", exact=False),
        case("q-c", exact=False, contains=False),
        case("q-u", answerable=False, abstained=True, scenario_type="unanswerable"),
    ]


def rag_run(
    context: dict[str, Any],
    *,
    config: dict[str, Any] | None = None,
    summary: dict[str, Any] | None | str = "default",
    manifest: dict[str, Any] | None = None,
    environment: dict[str, Any] | None = None,
    cases: list[RagCaseResultCreate] | None = None,
    files: bool = True,
    status: str = "completed",
) -> int:
    context["count"] += 1
    directory = context["output_root"] / f"run-{context['count']}"
    if files:
        directory.mkdir(parents=True)
        write(directory / "manifest.json", {**MANIFEST, **(manifest or {})})
        write(directory / "environment.json", {**ENVIRONMENT, **(environment or {})})
    registry = context["registry"]
    run = registry.runs.create_queued(
        experiment_name=f"rag-{context['count']}",
        model_id=context["model"],
        dataset_id=context["datasets"]["rag"],
        resolved_config=config or rag_config(),
        config_hash="c" * 64,
        seed=None,
        sample_count=4,
        artifact_directory=str(directory),
        task_type="rag",
    )
    registry.rag_cases.add_many(run.id, cases if cases is not None else default_cases())
    if status == "queued":
        return run.id
    registry.runs.transition_status(run.id, "running")
    if status == "running":
        return run.id
    if status == "failed":
        registry.runs.transition_status(
            run.id, "failed", error_type="ProviderError", error_message="boom"
        )
        return run.id
    stored = rag_summary() if summary == "default" else summary
    registry.runs.transition_status(run.id, "completed", summary=stored)
    return run.id


def mcq_run(context: dict[str, Any]) -> int:
    registry = context["registry"]
    run = registry.runs.create_queued(
        experiment_name="mcq",
        model_id=context["model"],
        dataset_id=context["datasets"]["multiple_choice"],
        resolved_config={
            "schema_version": 1,
            "experiment_name": "mcq",
            "output_dir": SECRET_DIR,
        },
        config_hash="c" * 64,
        seed=42,
        sample_count=3,
        artifact_directory=str(context["output_root"]),
        task_type="multiple_choice",
    )
    registry.runs.transition_status(run.id, "running")
    registry.runs.transition_status(run.id, "completed", summary={})
    return run.id


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def compare(context: dict[str, Any], baseline: int, candidate: int, status: int = 200):
    response = context["client"].get(
        "/api/v1/runs/compare",
        params={"baseline": baseline, "candidate": candidate},
    )
    assert response.status_code == status, response.text
    return response.json()


def delta_statuses(metrics: dict[str, Any]) -> set[str]:
    quality = metrics["quality"]
    return {quality[name]["delta_status"] for name in quality}


# --- Comparability and varied settings ------------------------------------------


def test_comparable_pair_varies_only_prompt_version(api) -> None:
    baseline = rag_run(
        api,
        config=rag_config(prompt_version="rag-grounded-json-v1"),
        manifest={"prompt_version": "rag-grounded-json-v1"},
        summary=rag_summary(exact=2),
    )
    candidate = rag_run(api)

    body = compare(api, baseline, candidate)

    assert body["task_type"] == "rag"
    assert body["comparison_schema_version"] == 1
    assert body["baseline"]["id"] == baseline
    assert body["candidate"]["id"] == candidate
    assert body["comparable"] is True
    assert body["incomparable_reasons"] == []
    assert body["varied_fields"] == [
        {
            "field": "prompt_version",
            "factor": "prompt_version",
            "baseline": "rag-grounded-json-v1",
            "candidate": "rag-grounded-json-v3",
        }
    ]
    assert body["varied_factors"] == ["prompt_version"]
    assert body["multiple_factors_varied"] is False
    assert body["identity_differences"] == ["prompt_version"]
    assert body["note"] is None
    exact = body["metrics"]["quality"]["answer_exact_match"]
    assert exact["baseline"] == rate(2, 3) | {"rate": pytest.approx(2 / 3)}
    assert exact["delta_status"] == "available"
    assert exact["delta"] == pytest.approx(1 / 3 - 2 / 3)
    assert body["breakdown"]["status"] == "available"
    assert body["cases"]["status"] == "available"
    assert body["cases"]["case_count"] == 4


def test_identical_configuration_carries_a_note(api) -> None:
    body = compare(api, rag_run(api), rag_run(api))

    assert body["comparable"] is True
    assert body["varied_fields"] == []
    assert body["varied_factors"] == []
    assert body["identity_differences"] == []
    assert body["note"].startswith("Identical configuration")


def test_several_factors_are_flagged_and_k_is_a_varied_field(api) -> None:
    baseline = rag_run(api)
    candidate = rag_run(
        api,
        config=rag_config(
            retriever="keyword",
            k=2,
            max_context_chars=800,
            model={"max_output_tokens": 128},
        ),
        manifest={
            "retriever_profile_hash": "7" * 64,
            "evaluation_config_hash": "8" * 64,
            "generation_config_hash": "9" * 64,
        },
    )

    body = compare(api, baseline, candidate)

    assert body["comparable"] is True
    fields = {item["field"]: item for item in body["varied_fields"]}
    assert set(fields) == {
        "retriever",
        "k",
        "max_context_chars",
        "model.max_output_tokens",
    }
    assert fields["k"] == {"field": "k", "factor": "k", "baseline": 4, "candidate": 2}
    assert fields["model.max_output_tokens"]["factor"] == "generation"
    assert set(body["varied_factors"]) == {
        "retriever",
        "k",
        "max_context_chars",
        "generation",
    }
    assert body["multiple_factors_varied"] is True
    assert body["identity_differences"] == [
        "retriever_profile_hash",
        "generation_config_hash",
        "evaluation_config_hash",
    ]


@pytest.mark.parametrize(
    "field",
    ["suite_hash", "corpus_hash", "evaluator_version", "context_policy_version"],
)
def test_identity_mismatch_answers_200_without_deltas(api, field) -> None:
    baseline = rag_run(api)
    candidate = rag_run(api, manifest={field: "other"})

    body = compare(api, baseline, candidate)

    assert body["comparable"] is False
    assert body["incomparable_reasons"] == [
        {
            "code": "identity_mismatch",
            "field": field,
            "baseline": MANIFEST[field],
            "candidate": "other",
        }
    ]
    metrics = body["metrics"]
    assert delta_statuses(metrics) == {"not_comparable"}
    assert metrics["quality"]["answer_exact_match"]["baseline"]["numerator"] == 1
    assert metrics["quality"]["answer_exact_match"]["delta"] is None
    assert body["breakdown"] == {"status": "not_comparable", "by_scenario_type": None}
    cases = body["cases"]
    assert cases["status"] == "not_comparable"
    assert cases["pairs"] is None
    assert cases["answer_exact_match"]["status"] == "not_comparable"


def test_missing_artifacts_make_identity_unavailable(api) -> None:
    baseline = rag_run(api)
    candidate = rag_run(api, files=False)

    body = compare(api, baseline, candidate)

    assert body["comparable"] is False
    assert body["incomparable_reasons"] == [
        {
            "code": "identity_unavailable",
            "field": None,
            "baseline": None,
            "candidate": "absent",
        }
    ]
    assert body["environment"] == {"status": "unavailable", "differences": []}
    assert body["identity_differences"] == []


def test_manifest_without_a_matching_field_is_identity_unavailable(api) -> None:
    baseline = rag_run(api)
    candidate = rag_run(api, manifest={"corpus_hash": None})

    reasons = compare(api, baseline, candidate)["incomparable_reasons"]

    assert reasons == [
        {
            "code": "identity_unavailable",
            "field": "corpus_hash",
            "baseline": "1" * 64,
            "candidate": None,
        }
    ]


def test_unreadable_summary_is_a_reason(api) -> None:
    broken = rag_summary()
    del broken["completion"]
    baseline = rag_run(api)
    candidate = rag_run(api, summary=broken)

    body = compare(api, baseline, candidate)

    assert body["comparable"] is False
    assert body["incomparable_reasons"] == [
        {
            "code": "summary_unavailable",
            "field": None,
            "baseline": None,
            "candidate": "unreadable",
        }
    ]
    assert body["metrics"]["quality"]["answer_exact_match"]["candidate"] is None
    assert body["metrics"]["case_count"] == {"baseline": 4, "candidate": None}


# --- Request errors ----------------------------------------------------------


def test_different_task_types_answer_409(api) -> None:
    body = compare(api, rag_run(api), mcq_run(api), status=409)

    assert body["code"] == "task_type_mismatch"
    assert "rag" in body["detail"] and "multiple_choice" in body["detail"]


@pytest.mark.parametrize("status", ["queued", "running", "failed"])
def test_run_that_is_not_completed_answers_409(api, status) -> None:
    baseline = rag_run(api)
    candidate = rag_run(api, status=status)

    body = compare(api, baseline, candidate, status=409)

    assert body == {
        "code": "run_not_completed",
        "detail": f"Only completed runs can be compared: candidate run is {status}",
    }


def test_same_run_answers_422(api) -> None:
    run_id = rag_run(api)

    body = compare(api, run_id, run_id, status=422)

    assert body["code"] == "same_run"


def test_unknown_run_answers_404(api) -> None:
    body = compare(api, rag_run(api), 999, status=404)

    assert body["record_id"] == 999


def test_compare_is_not_read_as_a_run_id(api) -> None:
    response = api["client"].get("/api/v1/runs/compare")

    assert response.status_code == 422
    locations = [item["loc"] for item in response.json()["detail"]]
    assert ["query", "baseline"] in locations
    assert all("run_id" not in location for location in locations)


# --- Summary versions and breakdown ----------------------------------------------


def test_summary_v1_against_v2_leaves_v3_metrics_and_breakdown_missing(api) -> None:
    v1_cases = [
        case("q-a", v3=False),
        case("q-b", exact=False, v3=False),
        case("q-c", exact=False, v3=False),
        case("q-u", answerable=False, abstained=True, v3=False, scenario_type=None),
    ]
    baseline = rag_run(api, summary=rag_summary(1), cases=v1_cases)
    candidate = rag_run(api, summary=rag_summary(2), cases=v1_cases)

    body = compare(api, baseline, candidate)

    assert body["comparable"] is True
    quality = body["metrics"]["quality"]
    assert quality["answer_contains_reference"]["delta_status"] == "value_missing"
    assert quality["abstention_attempted"]["delta_status"] == "value_missing"
    assert quality["answer_exact_match"]["delta_status"] == "available"
    assert body["breakdown"] == {
        "status": "summary_version_lacks_breakdown",
        "by_scenario_type": None,
    }
    cases = body["cases"]
    assert cases["answer_contains_reference"]["status"] == "value_missing"
    assert cases["abstention_attempted"]["status"] == "value_missing"
    assert cases["answer_exact_match"]["status"] == "available"


def test_breakdown_covers_scenario_types_of_both_runs(api) -> None:
    baseline = rag_run(api, summary=rag_summary(2, types=("single_hop",)))
    candidate = rag_run(api, summary=rag_summary(2, types=("single_hop", "numeric")))

    breakdown = compare(api, baseline, candidate)["breakdown"]

    assert breakdown["status"] == "available"
    by_type = {item["scenario_type"]: item["metrics"] for item in breakdown["by_scenario_type"]}
    assert list(by_type) == ["numeric", "single_hop"]
    numeric = by_type["numeric"]["quality"]["answer_exact_match"]
    assert numeric["baseline"] is None
    assert numeric["delta_status"] == "value_missing"
    assert by_type["single_hop"]["quality"]["answer_exact_match"]["delta_status"] == (
        "available"
    )
    assert by_type["single_hop"]["cost_and_speed"]["timing"] is None


# --- Metric pairing rules ------------------------------------------------------


def test_deltas_need_equal_denominators_and_full_token_measurement(api) -> None:
    candidate_summary = rag_summary()
    candidate_summary["answer_exact_match"] = rate(1, 2)
    candidate_summary["citation_validity"]["measured_case_count"] = 2
    baseline = rag_run(api)
    candidate = rag_run(api, summary=candidate_summary)

    metrics = compare(api, baseline, candidate)["metrics"]

    exact = metrics["quality"]["answer_exact_match"]
    assert exact["delta_status"] == "denominators_differ"
    assert exact["delta"] is None
    validity = metrics["retrieval"]["citation_validity"]
    assert validity["delta_status"] == "denominators_differ"
    assert metrics["retrieval"]["context_evidence_recall"]["delta"] == 0
    tokens = metrics["cost_and_speed"]
    assert tokens["input_tokens"]["delta_status"] == "available"
    assert tokens["input_tokens"]["delta"] == 0
    assert tokens["output_tokens"]["delta_status"] == "partially_measured"
    assert tokens["output_tokens"]["delta"] is None


def test_latency_has_no_delta_and_environment_changes_are_flagged(api) -> None:
    baseline = rag_run(api)
    candidate = rag_run(
        api,
        summary=rag_summary(exact=2),
        environment={"git_commit": "1" * 40, "operating_system": "Linux"},
    )

    body = compare(api, baseline, candidate)

    timing = body["metrics"]["cost_and_speed"]["timing"]
    assert timing["informational_only"] is True
    assert timing["wall_time_ms"] == {"baseline": 41.0, "candidate": 42.0}
    assert set(timing["wall_time_ms"]) == {"baseline", "candidate"}
    assert body["environment"] == {
        "status": "available",
        "differences": ["git_commit", "operating_system"],
    }
    statuses = body["metrics"]["format_and_reliability"]["status_counts"]
    assert {"name": "completed", "baseline": 3, "candidate": 3} in statuses


# --- Case pairing -------------------------------------------------------------


def test_case_transitions_and_divergence(api) -> None:
    baseline = rag_run(
        api,
        cases=[
            case("q-pass-fail"),
            case("q-fail-pass", exact=False, contains=False),
            case("q-to-invalid"),
            case("q-text-only", answer="Paris"),
            case("q-unanswerable", answerable=False, abstained=True),
        ],
    )
    candidate = rag_run(
        api,
        cases=[
            case("q-pass-fail", exact=False),
            case("q-fail-pass"),
            case("q-to-invalid", status="invalid_response", failure_code="missing_citations"),
            case("q-text-only", answer="The answer is Paris."),
            case("q-unanswerable", answerable=False, abstained=False),
        ],
    )

    cases = compare(api, baseline, candidate)["cases"]

    pairs = {pair["query_id"]: pair for pair in cases["pairs"]}
    assert list(pairs) == sorted(pairs)
    text_only = pairs["q-text-only"]
    assert text_only["divergent"] is False
    assert text_only["answer_changed"] is True
    assert text_only["changes"] == ["answer"]
    assert pairs["q-pass-fail"]["divergent"] is True
    assert pairs["q-pass-fail"]["changes"] == ["exact_match"]
    assert pairs["q-to-invalid"]["candidate"]["status"] == "invalid_response"
    assert pairs["q-to-invalid"]["candidate"]["answer_exact_match"] is None
    assert {"status", "failure_code", "exact_match"} <= set(
        pairs["q-to-invalid"]["changes"]
    )
    assert cases["divergent_case_count"] == 4

    exact = cases["answer_exact_match"]
    assert exact["denominator"] == 4
    assert exact["both_correct"] == {"count": 1, "case_ids": ["q-text-only"]}
    assert exact["baseline_only_correct"] == {
        "count": 2,
        "case_ids": ["q-pass-fail", "q-to-invalid"],
    }
    assert exact["candidate_only_correct"] == {"count": 1, "case_ids": ["q-fail-pass"]}
    assert exact["both_incorrect"]["count"] == 0
    assert exact["delta"] == pytest.approx(-0.25)

    contains = cases["answer_contains_reference"]
    assert contains["candidate_only_correct"]["case_ids"] == ["q-fail-pass"]
    assert contains["baseline_only_correct"]["case_ids"] == ["q-to-invalid"]
    attempted = cases["abstention_attempted"]
    assert attempted["baseline_only_correct"]["case_ids"] == ["q-unanswerable"]
    assert cases["unanswerable_abstention"]["baseline_only_correct"]["count"] == 1
    assert cases["status_transitions"] == [
        {
            "from_status": "completed",
            "to_status": "invalid_response",
            "case_ids": ["q-to-invalid"],
        }
    ]
    assert cases["baseline_only_case_ids"] == []
    assert cases["candidate_only_case_ids"] == []


def test_attempted_abstention_counts_abstention_with_content(api) -> None:
    unanswerable = {"answerable": False, "scenario_type": "unanswerable"}
    baseline = rag_run(api, cases=[case("q-a"), case("q-u", abstained=False, **unanswerable)])
    candidate = rag_run(
        api,
        cases=[
            case("q-a"),
            case(
                "q-u",
                status="invalid_response",
                failure_code="abstention_with_content",
                **unanswerable,
            ),
        ],
    )

    attempted = compare(api, baseline, candidate)["cases"]["abstention_attempted"]

    assert attempted["candidate_only_correct"]["case_ids"] == ["q-u"]


def test_different_case_populations_are_not_paired(api) -> None:
    baseline = rag_run(api, cases=[*default_cases(), case("q-extra")])
    candidate = rag_run(api, cases=[*default_cases(), case("q-new")])

    body = compare(api, baseline, candidate)

    assert body["comparable"] is False
    assert body["incomparable_reasons"] == [
        {
            "code": "case_population_mismatch",
            "field": None,
            "baseline": 5,
            "candidate": 5,
        }
    ]
    assert body["cases"]["pairs"] is None
    assert body["cases"]["baseline_only_case_ids"] == ["q-extra"]
    assert body["cases"]["candidate_only_case_ids"] == ["q-new"]


def test_answerability_mismatch_is_a_reference_mismatch(api) -> None:
    baseline = rag_run(api)
    flipped = default_cases()
    flipped[0] = case("q-a", answerable=False, abstained=True)
    candidate = rag_run(api, cases=flipped)

    body = compare(api, baseline, candidate)

    assert body["comparable"] is False
    assert body["incomparable_reasons"] == [
        {"code": "reference_mismatch", "field": "q-a", "baseline": None, "candidate": None}
    ]


# --- Safety and schema ----------------------------------------------------------


def test_comparison_never_returns_urls_paths_or_suite_keys(api) -> None:
    baseline = rag_run(api)
    candidate = rag_run(
        api, config=rag_config(model={"base_url": "http://10.0.0.1/v1"})
    )

    response = api["client"].get(
        "/api/v1/runs/compare", params={"baseline": baseline, "candidate": candidate}
    )

    text = response.text
    for secret in (SECRET_URL, "10.0.0.1", SECRET_DIR, SUITE_KEY, "base_url"):
        assert secret not in text
    for location in (api["tmp_path"], api["output_root"]):
        assert str(location) not in text and location.as_posix() not in text
    assert response.json()["varied_fields"] == []


def test_comparison_schema_is_closed_in_openapi() -> None:
    document = create_app(embedding_profiles={}).openapi()
    operation = document["paths"]["/api/v1/runs/compare"]["get"]
    schema = operation["responses"]["200"]["content"]["application/json"]["schema"]
    assert schema["discriminator"] == {
        "propertyName": "task_type",
        "mapping": {
            "multiple_choice": "#/components/schemas/McqRunComparison",
            "rag": "#/components/schemas/RagRunComparison",
            "tool_use": "#/components/schemas/ToolRunComparison",
        },
    }
    conflict = operation["responses"]["409"]["content"]["application/json"]["schema"]
    assert conflict == {"$ref": "#/components/schemas/ComparisonErrorBody"}
    components = document["components"]["schemas"]
    assert set(components["ComparisonErrorBody"]["properties"]["code"]["enum"]) == {
        "same_run",
        "task_type_mismatch",
        "run_not_completed",
    }
    for name in ("McqRunComparison", "RagRunComparison", "ToolRunComparison"):
        comparison = components[name]
        assert comparison["additionalProperties"] is False
        assert set(comparison["required"]) == set(comparison["properties"])
    pair = components["RatePair"]
    assert set(pair["properties"]["delta_status"]["enum"]) == {
        "available",
        "not_comparable",
        "value_missing",
        "denominators_differ",
        "partially_measured",
    }


# --- Multiple choice ----------------------------------------------------------


def mcq_completed_run(
    context: dict[str, Any],
    *,
    cycle: list[str],
    max_output_tokens: int | None = None,
    dataset_id: int | None = None,
    drop_sample: bool = False,
) -> int:
    """An MCQ run executed offline with the mock provider and stored like the worker."""
    context["count"] += 1
    config = load_config(Path("configs/mock_smoke.yaml"))
    model = config.models[0].model_copy(
        update={"scenario_cycle": cycle, "max_output_tokens": max_output_tokens}
    )
    config = config.model_copy(
        update={
            "output_dir": context["output_root"] / "mcq" / str(context["count"]),
            "models": [model],
        }
    )
    execution = execute_benchmark(config)
    summary = json.loads(json.dumps(execution.summary, default=str))
    samples = [_to_sample_input(result) for result in execution.results]
    if drop_sample:
        samples = samples[1:]
    registry = context["registry"]
    run = registry.runs.create_queued(
        experiment_name=f"mcq-{context['count']}",
        model_id=context["model"],
        dataset_id=dataset_id or context["datasets"]["multiple_choice"],
        resolved_config=config.model_dump(mode="json"),
        config_hash="c" * 64,
        seed=config.seed,
        sample_count=len(samples),
        artifact_directory=str(execution.run_dir),
        task_type="multiple_choice",
    )
    registry.samples.add_many(run.id, samples)
    registry.runs.transition_status(run.id, "running")
    registry.runs.transition_status(run.id, "completed", summary=summary)
    return run.id


def test_mcq_pairs_are_compared_instead_of_unsupported(api) -> None:
    baseline = mcq_completed_run(api, cycle=["correct", "incorrect"])
    candidate = mcq_completed_run(api, cycle=["incorrect", "correct"])

    response = api["client"].get(
        "/api/v1/runs/compare", params={"baseline": baseline, "candidate": candidate}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert "code" not in body
    assert body["task_type"] == "multiple_choice"
    assert body["comparable"] is True
    assert body["incomparable_reasons"] == []
    fields = {item["field"]: item for item in body["varied_fields"]}
    assert set(fields) == {"models[0].scenario_cycle"}
    assert fields["models[0].scenario_cycle"]["factor"] == "generation"
    assert body["identity_differences"] == []
    assert body["environment"]["status"] == "available"
    tmp = api["tmp_path"]
    for secret in ("mcq_fixture.jsonl", "output_dir", tmp.as_posix(), json.dumps(str(tmp))[1:-1]):
        assert secret not in response.text


def test_mcq_metrics_breakdown_and_case_transitions(api) -> None:
    baseline = mcq_completed_run(api, cycle=["correct", "incorrect"])
    candidate = mcq_completed_run(
        api, cycle=["incorrect", "unparseable"], max_output_tokens=64
    )

    body = compare(api, baseline, candidate)

    assert body["varied_factors"] == ["generation"]
    accuracy = body["metrics"]["quality"]["accuracy"]
    total = body["metrics"]["total_samples"]["baseline"]
    assert accuracy["baseline"]["denominator"] == total
    assert accuracy["candidate"]["numerator"] == 0
    assert accuracy["delta_status"] == "available"
    assert accuracy["delta"] == pytest.approx(-accuracy["baseline"]["rate"])
    assert body["metrics"]["format"]["parse_success"]["delta_status"] == "available"
    timing = body["metrics"]["cost_and_speed"]["timing"]
    assert timing["informational_only"] is True
    assert "delta" not in timing["latency_mean_ms"]
    tokens = body["metrics"]["cost_and_speed"]["tokens"]["total_tokens"]
    assert tokens["delta_status"] == "available"

    breakdown = body["breakdown"]
    assert breakdown["status"] == "available"
    categories = [item["category"] for item in breakdown["by_category"]]
    assert categories == sorted(categories) and categories

    cases = body["cases"]
    assert cases["status"] == "available"
    assert cases["case_count"] == total
    correct = cases["correct"]
    assert correct["candidate_only_correct"]["count"] == 0
    assert correct["both_correct"]["count"] == 0
    assert correct["baseline_only_correct"]["count"] == (
        accuracy["baseline"]["numerator"]
    )
    transitions = {
        (item["from_status"], item["to_status"]): item["case_ids"]
        for item in cases["status_transitions"]
    }
    assert set(transitions) <= {
        ("correct", "incorrect"),
        ("incorrect", "unparseable"),
        ("correct", "unparseable"),
        ("incorrect", "incorrect"),
    }
    assert transitions[("correct", "incorrect")] == (
        correct["baseline_only_correct"]["case_ids"]
    )
    pairs = {pair["sample_id"]: pair for pair in cases["pairs"]}
    flipped = transitions[("correct", "incorrect")][0]
    assert pairs[flipped]["divergent"] is True
    assert pairs[flipped]["changes"][0] == "evaluation_status"
    assert pairs[flipped]["correct_answer"] is not None


def test_mcq_wrong_answer_change_alone_is_not_divergent(api) -> None:
    baseline = mcq_completed_run(api, cycle=["incorrect"])
    candidate = mcq_completed_run(api, cycle=["incorrect"])

    body = compare(api, baseline, candidate)

    assert body["note"].startswith("Identical configuration")
    assert body["cases"]["divergent_case_count"] == 0
    assert body["cases"]["status_transitions"] == []


def test_mcq_dataset_difference_is_not_comparable(api) -> None:
    other = api["registry"].datasets.create(
        name="other-mcq-dataset",
        source_type="uploaded",
        source_uri="upload://sha256/" + "d" * 64,
        revision="v2",
        split="test",
        task_type="multiple_choice",
        adapter_type="local_jsonl",
    ).id
    baseline = mcq_completed_run(api, cycle=["correct"])
    candidate = mcq_completed_run(api, cycle=["correct"], dataset_id=other)

    body = compare(api, baseline, candidate)

    assert body["comparable"] is False
    reasons = {item["field"]: item for item in body["incomparable_reasons"]}
    assert {"dataset_identity", "dataset_source_identity", "dataset_revision"} <= set(
        reasons
    )
    assert {item["code"] for item in reasons.values()} == {"identity_mismatch"}
    assert body["metrics"]["quality"]["accuracy"]["delta_status"] == "not_comparable"
    assert body["breakdown"] == {"status": "not_comparable", "by_category": None}
    assert body["cases"]["pairs"] is None


def test_mcq_sample_population_difference_lists_only_cases(api) -> None:
    baseline = mcq_completed_run(api, cycle=["correct"])
    candidate = mcq_completed_run(api, cycle=["correct"], drop_sample=True)

    body = compare(api, baseline, candidate)

    assert body["comparable"] is False
    assert [item["code"] for item in body["incomparable_reasons"]] == [
        "case_population_mismatch"
    ]
    cases = body["cases"]
    assert len(cases["baseline_only_case_ids"]) == 1
    assert cases["candidate_only_case_ids"] == []
    assert cases["correct"]["status"] == "not_comparable"


# --- Tool use -----------------------------------------------------------------

TOOL_MANIFEST = {
    "run_fingerprint": "7" * 64,
    "suite_hash": "8" * 64,
    "tool_catalog_hash": "9" * 64,
    "config_hash": "a" * 64,
    "evaluator_version": "tool-trajectory-v1",
    "runtime_version": "local-tool-v1",
    "artifact_schema_version": 3,
    "runtime_metadata_hash": None,
    "suite": "example-tools-v2",
    "runtime_type": "local",
    "synthetic": False,
    "run_id": "e" * 32,
    "status": "completed",
    "trace_status": "complete",
}
TRAJECTORY_ERRORS = (
    "missing_tool_call",
    "unnecessary_tool_call",
    "wrong_tool",
    "wrong_arguments",
    "wrong_order",
    "extra_tool_call",
    "incomplete_trajectory",
)


def tool_config(**overrides: Any) -> dict[str, Any]:
    config = {
        "schema_version": 1,
        "suite": None,
        "suite_path": SUITE_KEY,
        "provider": "openai_compatible",
        "model": {
            "provider": "openai_compatible",
            "endpoint_alias": "local-tools",
            "model_id": "qwen-small",
            "base_url": SECRET_URL,
            "temperature": 0.0,
            "max_output_tokens": 256,
            "timeout_seconds": 60.0,
        },
        "max_wall_time_seconds": 60.0,
        "output_dir": SECRET_DIR,
        "runtime": "local",
        "mcp_profile": None,
    }
    model_overrides = overrides.pop("model", {})
    config.update(overrides)
    config["model"].update(model_overrides)
    return config


def tool_case(
    case_id: str,
    *,
    necessity: str = "required",
    tools: tuple[str, ...] = ("calculator",),
    sequence: bool = True,
    arguments: bool | None = True,
    final: bool | None = True,
    error: str | None = None,
    stop_reason: str = "final_response",
) -> ToolCaseResultCreate:
    completed = stop_reason == "final_response"
    return ToolCaseResultCreate(
        case_id=case_id,
        tool_necessity=necessity,
        stop_reason=stop_reason,
        completed=completed,
        tool_sequence_match=sequence,
        arguments_match=arguments if sequence else None,
        final_answer_match=final if completed else None,
        matched_trajectory_index=0 if sequence else None,
        accepted_trajectory_count=1,
        trajectory_error=error,
        requested_tool_call_count=len(tools),
        executed_tool_call_count=len(tools),
        successful_tool_call_count=len(tools),
        provider_turn_count=len(tools) + 1,
        provider_outcomes=[],
        tool_outcomes=[
            {"call_id": f"c{index}", "tool_name": name, "status": "success", "error_code": None}
            for index, name in enumerate(tools)
        ],
        provider_telemetry=[],
    )


def default_tool_cases() -> list[ToolCaseResultCreate]:
    return [
        tool_case("t-add"),
        tool_case("t-mul", final=False),
        tool_case("t-none", necessity="not_needed", tools=()),
    ]


def tool_summary(cases: list[ToolCaseResultCreate]) -> dict[str, Any]:
    """The stored summary these case rows produce."""
    total = len(cases)
    completed = [item for item in cases if item.completed]
    sequenced = [item for item in cases if item.tool_sequence_match]
    required = [item for item in cases if item.tool_necessity == "required"]
    not_needed = [item for item in cases if item.tool_necessity == "not_needed"]
    turns = sum(item.provider_turn_count for item in cases)
    finals = sum(item.final_answer_match is True for item in cases)
    reasons: dict[str, int] = {}
    for item in cases:
        reasons[item.stop_reason] = reasons.get(item.stop_reason, 0) + 1

    def token(per_turn: int) -> dict[str, Any]:
        return {
            "observed_sum": per_turn * turns,
            "measured_turn_count": turns,
            "total_turn_count": turns,
        }

    return {
        "case_count": total,
        "completion": rate(len(completed), total),
        "tool_sequence_match": rate(len(sequenced), total),
        "argument_match": rate(
            sum(item.arguments_match is True for item in sequenced), len(sequenced)
        ),
        "final_answer_match": rate(finals, len(completed)),
        "trajectory_match": rate(
            sum(item.trajectory_error is None for item in cases), total
        ),
        "tool_use_when_required": rate(
            sum(item.requested_tool_call_count > 0 for item in required), len(required)
        ),
        "tool_abstention_when_not_needed": rate(
            sum(item.requested_tool_call_count == 0 for item in not_needed),
            len(not_needed),
        ),
        "argument_unavailable_count": total - len(sequenced),
        "final_unavailable_count": total - len(completed),
        "requested_call_count": sum(item.requested_tool_call_count for item in cases),
        "executed_call_count": sum(item.executed_tool_call_count for item in cases),
        "successful_call_count": sum(item.successful_tool_call_count for item in cases),
        "stop_reason_counts": [
            {"reason": name, "count": count} for name, count in sorted(reasons.items())
        ],
        "trajectory_error_counts": {
            name: {
                "count": sum(item.trajectory_error == name for item in cases),
                "denominator": total,
                "rate": sum(item.trajectory_error == name for item in cases) / total,
            }
            for name in TRAJECTORY_ERRORS
        },
        "all_case_final_answer_accuracy": rate(finals, total),
        "token_usage": {
            "input_tokens": token(100),
            "output_tokens": token(10),
            "total_tokens": token(110),
        },
        "synthetic": False,
        "wall_time_ms": 1234.5,
        "run_id": "e" * 32,
    }


def tool_run(
    context: dict[str, Any],
    *,
    config: dict[str, Any] | None = None,
    manifest: dict[str, Any] | None = None,
    cases: list[ToolCaseResultCreate] | None = None,
    dataset_id: int | None = None,
) -> int:
    context["count"] += 1
    directory = context["output_root"] / f"run-{context['count']}"
    directory.mkdir(parents=True)
    write(directory / "manifest.json", {**TOOL_MANIFEST, **(manifest or {})})
    write(directory / "environment.json", ENVIRONMENT)
    cases = cases if cases is not None else default_tool_cases()
    registry = context["registry"]
    run = registry.runs.create_queued(
        experiment_name=f"tool-{context['count']}",
        model_id=context["model"],
        dataset_id=dataset_id or context["datasets"]["tool_use"],
        resolved_config=config or tool_config(),
        config_hash="c" * 64,
        seed=None,
        sample_count=len(cases),
        artifact_directory=str(directory),
        task_type="tool_use",
    )
    for item in cases:
        registry.tool_cases.add(run.id, item)
    registry.runs.transition_status(run.id, "running")
    registry.runs.transition_status(run.id, "completed", summary=tool_summary(cases))
    return run.id


def test_tool_pairs_are_compared_instead_of_unsupported(api) -> None:
    baseline = tool_run(api)
    candidate = tool_run(
        api, config=tool_config(model={"temperature": 0.7}, max_wall_time_seconds=90.0)
    )

    response = api["client"].get(
        "/api/v1/runs/compare", params={"baseline": baseline, "candidate": candidate}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert "code" not in body
    assert body["task_type"] == "tool_use"
    assert body["comparable"] is True
    assert body["incomparable_reasons"] == []
    fields = {item["field"]: item["factor"] for item in body["varied_fields"]}
    assert fields == {
        "model.temperature": "generation",
        "max_wall_time_seconds": "max_wall_time_seconds",
    }
    assert body["varied_factors"] == ["max_wall_time_seconds", "generation"]
    assert body["multiple_factors_varied"] is True
    assert body["environment"] == {"status": "available", "differences": []}
    for secret in (SECRET_URL, SECRET_DIR, SUITE_KEY, "suite_path", "output_dir"):
        assert secret not in response.text


def test_tool_metrics_have_their_own_denominators_and_no_score(api) -> None:
    baseline = tool_run(api)
    candidate = tool_run(api, config=tool_config(model={"temperature": 0.7}))

    body = compare(api, baseline, candidate)

    metrics = body["metrics"]
    assert metrics["case_count"] == {"baseline": 3, "candidate": 3}
    quality = metrics["quality"]
    assert quality["final_answer_match"]["baseline"]["denominator"] == 3
    assert quality["tool_use_when_required"]["baseline"]["denominator"] == 2
    assert quality["tool_abstention_when_not_needed"]["candidate"]["denominator"] == 1
    assert {pair["delta_status"] for pair in quality.values()} == {"available"}
    assert quality["final_answer_match"]["delta"] == 0
    reliability = metrics["reliability"]
    assert reliability["stop_reason_counts"] == [
        {"name": "final_response", "baseline": 3, "candidate": 3}
    ]
    assert {item["name"] for item in reliability["trajectory_error_counts"]} == set(
        TRAJECTORY_ERRORS
    )
    tokens = metrics["cost_and_speed"]["tokens"]
    assert tokens["input_tokens"]["delta_status"] == "available"
    assert tokens["input_tokens"]["delta"] == 0
    timing = metrics["cost_and_speed"]["timing"]
    assert timing == {
        "informational_only": True,
        "wall_time_ms": {"baseline": 1234.5, "candidate": 1234.5},
    }
    assert "score" not in json.dumps(body)


def test_tool_case_transitions_and_divergence(api) -> None:
    baseline = tool_run(api)
    candidate = tool_run(
        api,
        cases=[
            # Same outcome, other tools: reported, not divergent.
            tool_case("t-add", tools=("adder",)),
            # Final answer now matches: divergent.
            tool_case("t-mul"),
            # Called a tool it did not need, and the trajectory says so.
            tool_case(
                "t-none",
                necessity="not_needed",
                sequence=False,
                error="unnecessary_tool_call",
            ),
        ],
    )

    cases = compare(api, baseline, candidate)["cases"]

    assert cases["status"] == "available"
    assert cases["case_count"] == 3
    pairs = {pair["case_id"]: pair for pair in cases["pairs"]}
    assert pairs["t-add"]["divergent"] is False
    assert pairs["t-add"]["tool_calls_changed"] is True
    assert pairs["t-add"]["changes"] == ["tool_calls"]
    assert pairs["t-mul"]["divergent"] is True
    assert pairs["t-mul"]["changes"] == ["final_answer"]
    assert pairs["t-none"]["divergent"] is True
    assert pairs["t-none"]["changes"] == [
        "tool_sequence",
        "arguments",
        "trajectory_error",
        "tool_use",
        "tool_calls",
        "call_counts",
    ]
    assert cases["divergent_case_count"] == 2
    final = cases["final_answer_match"]
    assert final["denominator"] == 3
    assert final["both_correct"]["case_ids"] == ["t-add", "t-none"]
    assert final["candidate_only_correct"]["case_ids"] == ["t-mul"]
    assert final["baseline_only_correct"]["count"] == 0
    trajectory = cases["trajectory_match"]
    assert trajectory["baseline_only_correct"]["case_ids"] == ["t-none"]
    assert trajectory["both_correct"]["count"] == 2
    assert cases["status_transitions"] == []


def test_tool_stop_reason_changes_are_status_transitions(api) -> None:
    baseline = tool_run(api)
    candidate = tool_run(
        api,
        cases=[
            tool_case("t-add", stop_reason="max_provider_turns", error="incomplete_trajectory"),
            tool_case("t-mul", final=False),
            tool_case("t-none", necessity="not_needed", tools=()),
        ],
    )

    cases = compare(api, baseline, candidate)["cases"]

    assert cases["status_transitions"] == [
        {
            "from_status": "final_response",
            "to_status": "max_provider_turns",
            "case_ids": ["t-add"],
        }
    ]
    pair = next(pair for pair in cases["pairs"] if pair["case_id"] == "t-add")
    assert pair["candidate"]["completed"] is False
    assert pair["candidate"]["final_answer_match"] is None
    assert cases["final_answer_match"]["baseline_only_correct"]["case_ids"] == ["t-add"]


@pytest.mark.parametrize("field", ["suite_hash", "tool_catalog_hash", "runtime_version"])
def test_tool_identity_mismatch_is_not_comparable(api, field) -> None:
    baseline = tool_run(api)
    candidate = tool_run(api, manifest={field: "other"})

    body = compare(api, baseline, candidate)

    assert body["comparable"] is False
    assert body["incomparable_reasons"] == [
        {
            "code": "identity_mismatch",
            "field": field,
            "baseline": TOOL_MANIFEST[field],
            "candidate": "other",
        }
    ]
    assert body["metrics"]["quality"]["trajectory_match"]["delta_status"] == "not_comparable"
    assert body["cases"]["pairs"] is None
    assert body["cases"]["final_answer_match"]["status"] == "not_comparable"


def test_tool_population_and_necessity_differences_are_reasons(api) -> None:
    baseline = tool_run(api)
    candidate = tool_run(
        api,
        cases=[
            tool_case("t-add", necessity="not_needed"),
            tool_case("t-other"),
        ],
    )

    body = compare(api, baseline, candidate)

    assert body["comparable"] is False
    assert [(item["code"], item["field"]) for item in body["incomparable_reasons"]] == [
        ("case_population_mismatch", None),
        ("reference_mismatch", "t-add"),
    ]
    assert body["cases"]["baseline_only_case_ids"] == ["t-mul", "t-none"]
    assert body["cases"]["candidate_only_case_ids"] == ["t-other"]


def test_tool_against_rag_is_a_task_type_mismatch(api) -> None:
    body = compare(api, tool_run(api), rag_run(api), status=409)

    assert body["code"] == "task_type_mismatch"


def test_wall_time_alone_explains_a_suite_hash_difference(api) -> None:
    baseline = tool_run(api)
    candidate = tool_run(
        api,
        config=tool_config(max_wall_time_seconds=90.0),
        manifest={"suite_hash": "other"},
    )

    body = compare(api, baseline, candidate)

    assert body["comparable"] is True
    assert body["identity_differences"] == ["suite_hash"]
    assert [item["field"] for item in body["varied_fields"]] == ["max_wall_time_seconds"]


def test_suite_hash_difference_with_another_suite_dataset_blocks(api) -> None:
    other = api["registry"].datasets.create(
        name="other-tools",
        source_type="uploaded",
        source_uri="upload://sha256/" + "d" * 64,
        revision=None,
        split="test",
        task_type="tool_use",
        adapter_type=TOOL_SUITE_ADAPTER_TYPE,
    ).id
    baseline = tool_run(api)
    candidate = tool_run(
        api,
        config=tool_config(max_wall_time_seconds=90.0),
        manifest={"suite_hash": "other"},
        dataset_id=other,
    )

    body = compare(api, baseline, candidate)

    assert body["comparable"] is False
    assert [(item["code"], item["field"]) for item in body["incomparable_reasons"]] == [
        ("identity_mismatch", "suite_hash")
    ]
