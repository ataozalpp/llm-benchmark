"""Read API for the results UI: run list, detail, trace, CORS and health."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, get_args

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from llm_benchmark import run_artifacts, trace
from llm_benchmark.api import cors, create_app, trace_schemas
from llm_benchmark.config import load_config
from llm_benchmark.db.registry import create_registry_repositories
from llm_benchmark.runner import run_benchmark

SECRET_DIR = "C:/secret/run-output"


@pytest.fixture
def read_api(tmp_path: Path) -> dict[str, Any]:
    database_path = tmp_path / "read-api.sqlite"
    database_url = f"sqlite:///{database_path.as_posix()}"
    alembic_config = Config("alembic.ini")
    alembic_config.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(alembic_config, "head")
    registry = create_registry_repositories(database_url)
    output_root = tmp_path / "artifacts"
    app = create_app(registry, run_output_root=output_root)
    with TestClient(app) as client:
        yield {
            "client": client,
            "registry": registry,
            "output_root": output_root,
            "tmp_path": tmp_path,
        }


def register(context: dict[str, Any], suffix: str = "") -> dict[str, int]:
    registry = context["registry"]
    endpoint = registry.endpoints.create(
        name=f"endpoint{suffix}",
        provider_type="openai_compatible",
        base_url="http://127.0.0.1:1234/v1",
        credential_env_var="SECRET_KEY_NAME",
    )
    model = registry.models.create(
        name=f"Model{suffix}",
        model_identifier=f"model-id{suffix}",
        endpoint_id=endpoint.id,
        reasoning_policy="unsupported",
    )
    mcq = registry.datasets.create(
        name=f"mcq-dataset{suffix}",
        source_type="local",
        source_uri=f"data/mcq{suffix}.jsonl",
        revision=None,
        split="test",
        task_type="multiple_choice",
        adapter_type="local_jsonl",
    )
    rag = registry.datasets.create(
        name=f"rag-suite{suffix}",
        source_type="uploaded",
        source_uri=f"upload://sha256/{'a' * 63}{len(suffix)}",
        revision=None,
        split="test",
        task_type="rag",
        adapter_type="rag_json_v1",
    )
    return {"model": model.id, "mcq": mcq.id, "rag": rag.id}


def mcq_config(prompt_version: str = "mmlu_pro_cot_v1") -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment_name": "mcq",
        "output_dir": SECRET_DIR,
        "evaluation": {"prompt_version": prompt_version},
    }


def rag_config(retriever: str = "bm25", k: int = 4) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "suite_path": "upload://sha256/" + "b" * 64,
        "retriever": retriever,
        "k": k,
        "max_context_chars": 4000,
        "prompt_version": "rag-grounded-json-v2",
        "output_dir": SECRET_DIR,
    }


def queue_run(
    context: dict[str, Any],
    ids: dict[str, int],
    *,
    task_type: str = "multiple_choice",
    name: str = "run",
    config: dict[str, Any] | None = None,
    sample_count: int = 3,
    artifact_directory: str | Path | None = None,
):
    rag = task_type == "rag"
    # A queued run records the output root itself until its directory exists.
    if artifact_directory is None:
        artifact_directory = context["output_root"]
    return context["registry"].runs.create_queued(
        experiment_name=name,
        model_id=ids["model"],
        dataset_id=ids["rag" if rag else "mcq"],
        resolved_config=config or (rag_config() if rag else mcq_config()),
        config_hash="c" * 64,
        seed=None if rag else 42,
        sample_count=sample_count,
        artifact_directory=str(artifact_directory),
        task_type=task_type,
    )


def complete(context: dict[str, Any], run_id: int, **kwargs: Any):
    runs = context["registry"].runs
    runs.transition_status(run_id, "running")
    return runs.transition_status(run_id, "completed", **kwargs)


# --- GET /api/v1/runs -------------------------------------------------------


def test_run_list_returns_compact_items_newest_first(read_api) -> None:
    ids = register(read_api)
    mcq = queue_run(read_api, ids, name="first")
    rag = queue_run(read_api, ids, task_type="rag", name="second", sample_count=5)
    complete(
        read_api,
        rag.id,
        summary={"case_count": 5, "secret": "summary-must-not-be-listed"},
        sample_count=5,
    )

    response = read_api["client"].get("/api/v1/runs")

    assert response.status_code == 200
    page = response.json()
    assert page["total"] == 2
    assert page["limit"] == 50
    assert page["offset"] == 0
    assert [item["id"] for item in page["items"]] == [rag.id, mcq.id]

    rag_item, mcq_item = page["items"]
    assert rag_item == {
        "id": rag.id,
        "experiment_name": "second",
        "task_type": "rag",
        "status": "completed",
        "model": {"id": ids["model"], "name": "Model", "model_identifier": "model-id"},
        "dataset": {"id": ids["rag"], "name": "rag-suite"},
        "prompt_version": "rag-grounded-json-v2",
        "retriever": "bm25",
        "k": 4,
        "case_count": 5,
        "created_at": rag_item["created_at"],
        "started_at": rag_item["started_at"],
        "finished_at": rag_item["finished_at"],
        "error_type": None,
    }
    assert rag_item["started_at"] is not None
    assert rag_item["finished_at"] is not None
    assert rag_item["created_at"].endswith("Z") or rag_item["created_at"].endswith(
        "+00:00"
    )

    assert mcq_item["task_type"] == "multiple_choice"
    assert mcq_item["status"] == "queued"
    assert mcq_item["prompt_version"] == "mmlu_pro_cot_v1"
    assert mcq_item["retriever"] is None
    assert mcq_item["k"] is None
    assert mcq_item["case_count"] == 3
    assert mcq_item["started_at"] is None
    assert mcq_item["finished_at"] is None

    text = response.text
    for hidden in (
        "summary",
        "resolved_config",
        "config_hash",
        "artifact_directory",
        "error_message",
        "output_dir",
        "suite_path",
        "secret",
        "base_url",
        "SECRET_KEY_NAME",
    ):
        assert hidden not in text


def test_run_list_paginates_with_stable_total(read_api) -> None:
    ids = register(read_api)
    created = [queue_run(read_api, ids, name=f"run-{i}").id for i in range(5)]
    newest_first = list(reversed(created))
    client = read_api["client"]

    first = client.get("/api/v1/runs", params={"limit": 2}).json()
    second = client.get("/api/v1/runs", params={"limit": 2, "offset": 2}).json()
    last = client.get("/api/v1/runs", params={"limit": 2, "offset": 4}).json()
    beyond = client.get("/api/v1/runs", params={"limit": 2, "offset": 10}).json()

    assert [item["id"] for item in first["items"]] == newest_first[:2]
    assert [item["id"] for item in second["items"]] == newest_first[2:4]
    assert [item["id"] for item in last["items"]] == newest_first[4:]
    assert beyond["items"] == []
    assert {page["total"] for page in (first, second, last, beyond)} == {5}
    assert (second["limit"], second["offset"]) == (2, 2)


def test_run_list_filters_by_task_type_status_and_model(read_api) -> None:
    ids = register(read_api)
    other = register(read_api, "-other")
    mcq = queue_run(read_api, ids)
    rag = queue_run(read_api, ids, task_type="rag")
    other_run = queue_run(read_api, other)
    complete(read_api, rag.id)
    client = read_api["client"]

    def listed(**params: Any) -> tuple[list[int], int]:
        page = client.get("/api/v1/runs", params=params).json()
        return [item["id"] for item in page["items"]], page["total"]

    assert listed(task_type="rag") == ([rag.id], 1)
    assert listed(task_type="multiple_choice") == ([other_run.id, mcq.id], 2)
    assert listed(status="completed") == ([rag.id], 1)
    assert listed(status="queued") == ([other_run.id, mcq.id], 2)
    assert listed(status="failed") == ([], 0)
    assert listed(model_id=other["model"]) == ([other_run.id], 1)
    assert listed(model_id=ids["model"], task_type="multiple_choice") == ([mcq.id], 1)
    assert listed(model_id=999999) == ([], 0)


def test_run_list_keeps_soft_deleted_model_and_dataset_names(read_api) -> None:
    ids = register(read_api)
    run = queue_run(read_api, ids)
    registry = read_api["registry"]
    registry.models.soft_delete(ids["model"])
    registry.datasets.soft_delete(ids["mcq"])

    item = read_api["client"].get("/api/v1/runs").json()["items"][0]

    assert item["id"] == run.id
    assert item["model"]["name"] == "Model"
    assert item["dataset"]["name"] == "mcq-dataset"


def test_run_list_tolerates_unexpected_stored_config_values(read_api) -> None:
    ids = register(read_api)
    queue_run(
        read_api,
        ids,
        task_type="rag",
        config={"retriever": "unknown", "k": "4", "prompt_version": 3},
    )
    queue_run(read_api, ids, config={"evaluation": "not-a-mapping"})

    rag_item, mcq_item = read_api["client"].get("/api/v1/runs").json()["items"][::-1]

    assert (rag_item["retriever"], rag_item["k"], rag_item["prompt_version"]) == (
        None,
        None,
        None,
    )
    assert mcq_item["prompt_version"] is None


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 101},
        {"offset": -1},
        {"task_type": "bogus"},
        {"status": "done"},
        {"model_id": 0},
    ],
)
def test_run_list_rejects_invalid_query_parameters(read_api, params) -> None:
    response = read_api["client"].get("/api/v1/runs", params=params)
    assert response.status_code == 422


def test_run_list_page_repository_rejects_invalid_window(read_api) -> None:
    runs = read_api["registry"].runs
    with pytest.raises(ValueError):
        runs.list_page(limit=0)
    with pytest.raises(ValueError):
        runs.list_page(limit=1, offset=-1)


def test_run_list_schema_is_strict_in_openapi() -> None:
    schemas = create_app().openapi()["components"]["schemas"]
    for name in ("RunListPage", "RunListItem", "RunModelRef", "RunDatasetRef"):
        assert schemas[name]["additionalProperties"] is False
    item = schemas["RunListItem"]["properties"]
    assert set(item["task_type"]["enum"]) == {"multiple_choice", "rag", "tool_use"}
    assert "summary" not in item


# --- GET /api/v1/runs/{id} --------------------------------------------------


def rate(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
    }


def rag_block(*, v3: bool, cases: int = 4) -> dict[str, Any]:
    block: dict[str, Any] = {
        "case_count": cases,
        "answerable_case_count": cases - 1,
        "unanswerable_case_count": 1,
        "status_counts": {
            "completed": cases - 1,
            "invalid_response": 1,
            "incomplete_response": 0,
            "provider_failed": 0,
        },
        "invalid_response_reasons": {"missing_citations": 1},
        "completion": rate(cases - 1, cases),
        "answer_exact_match": rate(1, cases - 1),
        "answer_exact_match_given_full_context": rate(1, 2),
        "unanswerable_abstention": rate(0, 1),
        "context_evidence_recall": {
            "mean": 0.5,
            "measured_case_count": cases - 1,
            "eligible_case_count": cases - 1,
        },
        "citation_validity": {
            "mean": None,
            "measured_case_count": 0,
            "eligible_case_count": cases - 1,
        },
        "no_citation_case_count": 2,
        "token_usage": {
            "input_tokens": {
                "observed_sum": 0,
                "measured_case_count": 0,
                "total_case_count": cases,
            },
            "output_tokens": {
                "observed_sum": 12,
                "measured_case_count": 3,
                "total_case_count": cases,
            },
        },
    }
    if v3:
        block["answer_contains_reference"] = rate(2, cases - 1)
        block["abstention_attempted"] = rate(1, 1)
    return block


def rag_summary(version: int) -> dict[str, Any]:
    """A stored RAG summary as each summary schema version wrote it."""
    summary: dict[str, Any] = {
        **rag_block(v3=version >= 3),
        "run_id": "20261211T000000Z-abc",
        "model_load_ms": None,
        "index_build_ms": 1.5,
        "retrieval_total_ms": 2.0,
        "generation_total_ms": 30.0,
        "wall_time_ms": 40.0,
    }
    if version >= 2:
        summary["summary_schema_version"] = version
        summary["by_scenario_type"] = {
            "factoid": rag_block(v3=version >= 3, cases=2),
            "untyped": rag_block(v3=version >= 3, cases=2),
        }
    return summary


def completed_detail(
    context: dict[str, Any],
    *,
    task_type: str,
    summary: dict[str, Any] | None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ids = register(context)
    run = queue_run(context, ids, task_type=task_type, config=config)
    complete(context, run.id, summary=summary)
    response = context["client"].get(f"/api/v1/runs/{run.id}")
    assert response.status_code == 200
    return response.json()


def test_rag_detail_reads_summary_schema_v1_with_null_newer_fields(read_api) -> None:
    detail = completed_detail(read_api, task_type="rag", summary=rag_summary(1))

    assert detail["task_type"] == "rag"
    assert detail["summary_status"] == "available"
    summary = detail["summary"]
    assert summary["summary_schema_version"] == 1
    assert summary["by_scenario_type"] is None
    assert summary["answer_contains_reference"] is None
    assert summary["abstention_attempted"] is None
    assert summary["completion"] == {"numerator": 3, "denominator": 4, "rate": 0.75}
    assert summary["citation_validity"]["mean"] is None
    assert summary["model_load_ms"] is None
    assert summary["artifact_run_id"] == "20261211T000000Z-abc"
    assert "run_id" not in summary


def test_rag_detail_reads_summary_schema_v2_with_null_v3_fields(read_api) -> None:
    summary = completed_detail(read_api, task_type="rag", summary=rag_summary(2))[
        "summary"
    ]

    assert summary["summary_schema_version"] == 2
    assert list(summary["by_scenario_type"]) == ["factoid", "untyped"]
    for block in (summary, *summary["by_scenario_type"].values()):
        assert block["answer_contains_reference"] is None
        assert block["abstention_attempted"] is None
    factoid = summary["by_scenario_type"]["factoid"]
    assert factoid["case_count"] == 2
    assert factoid["completion"]["denominator"] == 2


def test_rag_detail_reads_summary_schema_v3_with_every_field(read_api) -> None:
    summary = completed_detail(read_api, task_type="rag", summary=rag_summary(3))[
        "summary"
    ]

    assert summary["summary_schema_version"] == 3
    for block in (summary, *summary["by_scenario_type"].values()):
        assert block["answer_contains_reference"]["denominator"] == (
            block["answerable_case_count"]
        )
        assert block["abstention_attempted"] == rate(1, 1)
    assert summary["answer_contains_reference"] == {
        "numerator": 2,
        "denominator": 3,
        "rate": pytest.approx(2 / 3),
    }


def _drop(path: tuple[str, ...]):
    def change(summary: dict[str, Any]) -> None:
        target = summary
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]

    return change


def _set(key: str, value: Any):
    def change(summary: dict[str, Any]) -> None:
        summary[key] = value

    return change


@pytest.mark.parametrize(
    ("version", "change"),
    [
        (1, _set("by_scenario_type", {})),
        (1, _set("abstention_attempted", rate(0, 1))),
        (2, _drop(("by_scenario_type",))),
        (2, _set("answer_contains_reference", rate(1, 3))),
        (3, _drop(("by_scenario_type", "factoid", "abstention_attempted"))),
        (3, _drop(("answer_contains_reference",))),
        (3, _drop(("citation_validity",))),
        (3, _drop(("run_id",))),
        (3, _set("summary_schema_version", 4)),
        (3, _set("completion", {"numerator": 1})),
    ],
    ids=[
        "v1-with-by-scenario-type",
        "v1-with-v3-field",
        "v2-without-by-scenario-type",
        "v2-with-v3-field",
        "v3-group-missing-v3-field",
        "v3-missing-v3-field",
        "missing-required-metric",
        "missing-run-id",
        "unknown-version",
        "malformed-rate",
    ],
)
def test_rag_detail_marks_inconsistent_summary_unreadable(
    read_api, version, change
) -> None:
    summary = rag_summary(version)
    change(summary)

    detail = completed_detail(read_api, task_type="rag", summary=summary)

    assert detail["summary_status"] == "unreadable"
    assert detail["summary"] is None
    assert detail["status"] == "completed"
    assert detail["config"] is not None


def test_mcq_detail_marks_malformed_summary_unreadable(read_api) -> None:
    detail = completed_detail(
        read_api,
        task_type="multiple_choice",
        summary={"run_id": "x", "overall": {"total_samples": 1}},
    )

    assert detail["summary_status"] == "unreadable"
    assert detail["summary"] is None


@pytest.mark.parametrize("task_type", ["multiple_choice", "rag"])
def test_detail_of_queued_run_has_absent_summary(read_api, task_type) -> None:
    ids = register(read_api)
    run = queue_run(read_api, ids, task_type=task_type)

    detail = read_api["client"].get(f"/api/v1/runs/{run.id}").json()

    assert detail["task_type"] == task_type
    assert detail["status"] == "queued"
    assert detail["summary_status"] == "absent"
    assert detail["summary"] is None
    assert detail["finished_at"] is None
    assert detail["config_hash"] == "c" * 64
    assert detail["seed"] == (None if task_type == "rag" else 42)
    # Queued runs record the output root itself: no run directory yet.
    assert detail["artifacts_status"] == "absent"
    assert detail["environment"] is None
    assert detail["identity"] is None


def test_detail_of_unknown_run_returns_404(read_api) -> None:
    response = read_api["client"].get("/api/v1/runs/999999")

    assert response.status_code == 404
    assert response.json()["record_id"] == 999999


def test_detail_hides_error_message_and_artifact_directory(read_api) -> None:
    ids = register(read_api)
    directory = read_api["output_root"] / "failed-run"
    directory.mkdir(parents=True)
    write_json(directory / "environment.json", ENVIRONMENT)
    run = queue_run(read_api, ids, artifact_directory=directory)
    runs = read_api["registry"].runs
    runs.transition_status(run.id, "running")
    runs.transition_status(
        run.id, "failed", error_type="ProviderError", error_message="secret detail"
    )

    response = read_api["client"].get(f"/api/v1/runs/{run.id}")

    detail = response.json()
    assert detail["status"] == "failed"
    assert detail["error_type"] == "ProviderError"
    assert detail["summary_status"] == "absent"
    assert detail["artifacts_status"] == "available"
    assert detail["environment"]["git_commit"] == ENVIRONMENT["git_commit"]
    for hidden in ("secret detail", "error_message", "artifact_directory", "failed-run"):
        assert hidden not in response.text
    assert_no_path(response.text, read_api)


# --- MCQ summary and rates --------------------------------------------------

MCQ_RATE_SOURCES = {
    "accuracy": "accuracy",
    "answered_accuracy": "answered_accuracy",
    "request_success": "request_success_rate",
    "parse_success": "parse_success_rate",
    "format_failure": "format_failure_rate",
}


def mock_mcq_run(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the offline mock benchmark; return its stored config and summary."""
    config = load_config(Path("configs/mock_smoke.yaml")).model_copy(
        update={"output_dir": tmp_path / "cli-output"}
    )
    _, summary = run_benchmark(config)
    return config.model_dump(mode="json"), json.loads(json.dumps(summary, default=str))


def test_mcq_detail_reports_stored_rates_with_explicit_denominators(read_api) -> None:
    config, stored = mock_mcq_run(read_api["tmp_path"])

    response = read_api["client"].get(
        f"/api/v1/runs/{_completed_run(read_api, config, stored)}"
    )

    detail = response.json()
    assert detail["task_type"] == "multiple_choice"
    assert detail["summary_status"] == "available"
    summary = detail["summary"]
    assert summary["artifact_run_id"] == stored["run_id"]
    assert set(summary["by_model"]) == {"mock-model-a", "mock-model-b"}
    assert set(summary["by_model_category"]) == set(stored["by_model_category"])
    assert "dataset" not in summary
    assert str(read_api["tmp_path"]) not in response.text
    assert "mcq_fixture.jsonl" not in response.text

    blocks = [
        (summary["overall"], stored["overall"]),
        *((summary["by_model"][k], v) for k, v in stored["by_model"].items()),
        *(
            (summary["by_model_category"][k], v)
            for k, v in stored["by_model_category"].items()
        ),
    ]
    for block, source in blocks:
        for field, stored_key in MCQ_RATE_SOURCES.items():
            value = block[field]
            assert value["rate"] == source[stored_key]
            if value["denominator"] == 0:
                assert value["rate"] is None
            else:
                assert value["rate"] == pytest.approx(
                    value["numerator"] / value["denominator"]
                )
        assert block["accuracy"]["numerator"] == source["accuracy_numerator"]
        assert block["accuracy"]["denominator"] == source["accuracy_denominator"]
        assert block["answered_accuracy"]["denominator"] == (
            source["answered_accuracy_denominator"]
        )
        succeeded = source["total_samples"] - source["failed_request_count"]
        assert block["request_success"]["denominator"] == source["total_samples"]
        assert block["parse_success"]["denominator"] == succeeded
        assert block["format_failure"]["numerator"] == source["unparseable_count"]
        assert block["tokens"]["total_tokens"] == source["total_tokens"]
        assert block["latency"]["latency_p95_ms"] == source["latency_p95_ms"]
        assert block["error_type_distribution"] == source["error_type_distribution"]

    overall = summary["overall"]
    assert overall["failed_request_count"] > 0
    assert overall["unparseable_count"] > 0
    assert overall["parse_success"]["denominator"] < overall["total_samples"]
    # Mock providers report no TTFT: the stored null is returned, not invented.
    assert overall["latency"]["time_to_first_token_mean_ms"] is None


def _completed_run(
    context: dict[str, Any],
    config: dict[str, Any],
    summary: dict[str, Any],
    suffix: str = "",
) -> int:
    ids = register(context, suffix)
    run = queue_run(context, ids, config=config)
    complete(context, run.id, summary=summary)
    return run.id


# --- Safe config -------------------------------------------------------------

DIGEST = "d" * 64
MCQ_HIDDEN = (
    "base_url",
    "credential_env_var",
    "output_dir",
    "storage_key",
    '"path"',
    "127.0.0.1:1234",
    "SECRET_KEY_NAME",
    "C:/secret",
    "upload://",
)


def safe_mcq_config(tmp_path: Path, source: str) -> dict[str, Any]:
    if source == "local":
        dataset = {
            "source": "local",
            "name": "local-mcq",
            "path": "C:/secret/data/mcq.jsonl",
            "sample_size": 1,
            "sample_ids": ["q01"],
        }
    else:
        dataset = {
            "source": "uploaded",
            "name": "uploaded-mcq",
            "storage_key": f"upload://sha256/{DIGEST}.csv",
            "adapter_type": "tabular_mcq_csv_v1",
            "checksum": f"sha256:{DIGEST}",
            "license": "CC-BY-4.0",
        }
    return {
        "schema_version": 1,
        "experiment_name": "safe-config",
        "seed": 7,
        "output_dir": str(tmp_path / "secret-output"),
        "dataset": dataset,
        "models": [
            {
                "provider": "openai_compatible",
                "endpoint_alias": "endpoint",
                "model_id": "model-id",
                "base_url": "http://127.0.0.1:1234/v1",
                "credential_env_var": "SECRET_KEY_NAME",
                "top_p": 0.9,
                "max_output_tokens": 64,
            }
        ],
        "evaluation": {},
    }


def without_redacted_list(detail: dict[str, Any]) -> tuple[str, list[str]]:
    redacted = detail["config"].pop("redacted_fields")
    return json.dumps(detail), redacted


@pytest.mark.parametrize("source", ["local", "uploaded"])
def test_mcq_detail_config_hides_urls_paths_and_credential_names(
    read_api, source
) -> None:
    tmp_path = read_api["tmp_path"]
    detail = completed_detail(
        read_api,
        task_type="multiple_choice",
        summary=None,
        config=safe_mcq_config(tmp_path, source),
    )

    text, redacted = without_redacted_list(detail)

    assert redacted == [
        "output_dir",
        "dataset.path",
        "dataset.storage_key",
        "models[].base_url",
        "models[].credential_env_var",
    ]
    for hidden in (*MCQ_HIDDEN, str(tmp_path), tmp_path.as_posix()):
        assert hidden not in text
    config = detail["config"]
    assert config["seed"] == 7
    assert config["evaluation"]["prompt_version"] == "mmlu_pro_cot_v1"
    assert config["models"] == [
        {
            "provider": "openai_compatible",
            "endpoint_alias": "endpoint",
            "model_id": "model-id",
            "reasoning": None,
            "temperature": 0.0,
            "top_p": 0.9,
            "top_k": None,
            "min_p": None,
            "repeat_penalty": None,
            "max_output_tokens": 64,
            "timeout_seconds": 120.0,
            "scenario_cycle": ["correct"],
            "scenario_overrides": {},
            "mock_latency_ms": 12.5,
        }
    ]
    dataset = config["dataset"]
    assert dataset["source"] == source
    if source == "uploaded":
        assert dataset["checksum"] == f"sha256:{DIGEST}"
        assert dataset["adapter_type"] == "tabular_mcq_csv_v1"
        assert dataset["license"] == "CC-BY-4.0"
    else:
        assert dataset["sample_ids"] == ["q01"]
        assert dataset["checksum"] is None


def test_rag_detail_config_hides_urls_and_paths(read_api) -> None:
    tmp_path = read_api["tmp_path"]
    config = {
        "schema_version": 1,
        "suite_path": f"upload://sha256/{DIGEST}.json",
        "retriever": "hybrid",
        "embedding": {
            "model_id": "sentence-transformers/all-MiniLM-L6-v2",
            "model_revision": "e" * 40,
            "embedding_dimension": 384,
            "max_sequence_length": 256,
        },
        "hybrid": {"candidate_k": 20},
        "k": 4,
        "max_context_chars": 4000,
        "provider": "openai_compatible",
        "model": {
            "provider": "openai_compatible",
            "endpoint_alias": "endpoint",
            "model_id": "model-id",
            "base_url": "http://127.0.0.1:1234/v1",
            "max_output_tokens": 256,
        },
        "prompt_version": "rag-grounded-json-v2",
        "structured_output": "json_schema",
        "output_dir": str(tmp_path / "secret-output"),
    }

    detail = completed_detail(read_api, task_type="rag", summary=None, config=config)
    text, redacted = without_redacted_list(detail)

    assert redacted == [
        "suite_path",
        "output_dir",
        "model.base_url",
        "model.credential_env_var",
    ]
    for hidden in (
        "base_url",
        "credential_env_var",
        "output_dir",
        "suite_path",
        "127.0.0.1:1234",
        "upload://",
        str(tmp_path),
        tmp_path.as_posix(),
    ):
        assert hidden not in text
    safe = detail["config"]
    assert (safe["retriever"], safe["k"], safe["max_context_chars"]) == (
        "hybrid",
        4,
        4000,
    )
    assert safe["embedding"]["model_revision"] == "e" * 40
    assert safe["embedding"]["batch_size"] == 8
    assert safe["hybrid"] == {"candidate_k": 20, "rank_constant": 60}
    assert safe["model"]["model_id"] == "model-id"
    assert safe["model"]["max_output_tokens"] == 256
    assert safe["structured_output"] == "json_schema"


def test_detail_config_is_null_when_stored_config_does_not_validate(read_api) -> None:
    detail = completed_detail(
        read_api, task_type="rag", summary=rag_summary(3), config={"retriever": "bm25"}
    )

    assert detail["config"] is None
    assert detail["summary_status"] == "available"
    assert detail["retriever"] == "bm25"


def test_post_routes_return_compact_run_items_in_openapi() -> None:
    document = create_app().openapi()
    for path in ("/api/v1/runs", "/api/v1/rag-runs"):
        schema = document["paths"][path]["post"]["responses"]["201"]["content"][
            "application/json"
        ]["schema"]
        assert schema == {"$ref": "#/components/schemas/RunListItem"}


def test_run_detail_schema_is_a_strict_discriminated_union() -> None:
    document = create_app().openapi()
    schema = document["paths"]["/api/v1/runs/{run_id}"]["get"]["responses"]["200"][
        "content"
    ]["application/json"]["schema"]
    assert schema["discriminator"] == {
        "propertyName": "task_type",
        "mapping": {
            "multiple_choice": "#/components/schemas/McqRunDetail",
            "rag": "#/components/schemas/RagRunDetail",
            "tool_use": "#/components/schemas/ToolRunDetail",
        },
    }
    schemas = document["components"]["schemas"]
    assert not [name for name in schemas if name.endswith(("-Input", "-Output"))]
    for name in (
        "McqRunDetail",
        "RagRunDetail",
        "McqRunSummary",
        "McqMetrics",
        "RagRunSummary",
        "RagMetrics",
        "Rate",
        "Mean",
        "McqSafeConfig",
        "RagSafeConfig",
        "SafeModelConfig",
        "SafeDatasetConfig",
        "ToolRunDetail",
        "ToolRunSummary",
        "ToolSafeConfig",
        "ToolRunIdentity",
        "ToolTokenUsage",
        "ToolTokenTotal",
        "ToolStopReasonCount",
        "ToolTrajectoryErrorCount",
    ):
        assert schemas[name]["additionalProperties"] is False, name
    rag_summary_schema = schemas["RagRunSummary"]
    assert set(rag_summary_schema["required"]) == set(
        rag_summary_schema["properties"]
    )


# --- Environment and identity from artifacts --------------------------------

GOLDEN_TRACES = Path("tests/fixtures/traces")
ENVIRONMENT = {
    "python_version": "3.12.7 (main) [MSC v.1941 64 bit (AMD64)]",
    "python_implementation": "CPython",
    "operating_system": "Windows-11-10.0.22621-SP0",
    "project_version": "0.1.0",
    "git_commit": "0123456789abcdef0123456789abcdef01234567",
    "git_dirty": False,
    "git_commit_source": "git",
    "runtime_packages": ["fastapi==0.119.1", "pydantic==2.13.4"],
    "pyproject_sha256": "e" * 64,
}
RAG_MANIFEST = {
    "corpus_hash": "1" * 64,
    "suite_hash": "2" * 64,
    "retriever_profile_hash": "3" * 64,
    "context_policy_version": "rag-context-v1",
    "prompt_version": "rag-grounded-json-v2",
    "generation_config_hash": "4" * 64,
    "evaluation_config_hash": "5" * 64,
    "evaluator_version": "rag-evaluator-v3",
    "run_fingerprint": "6" * 64,
    "artifact_schema_version": 2,
    "run_id": "f" * 32,
    "suite_id": "synthetic-suite",
    "retriever_profile": {"retriever": "bm25", "secret_profile_detail": True},
    "embedding_runtime": {"model_path": "C:/secret/models"},
    "scenario_ids": ["q-hidden-scenario-id"],
    "status": "completed",
    "trace_status": "complete",
}


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def assert_no_path(text: str, context: dict[str, Any]) -> None:
    """No form of the test's filesystem locations appears in a response."""
    for location in (context["tmp_path"], context["output_root"]):
        for form in (str(location), location.as_posix(), json.dumps(str(location))[1:-1]):
            assert form not in text
    assert "C:/secret" not in text


def artifact_run(
    context: dict[str, Any],
    *,
    task_type: str = "rag",
    files: dict[str, Any] | None = None,
    directory: Path | None = None,
    summary: dict[str, Any] | None = None,
) -> int:
    """A completed run whose artifact directory holds ``files``."""
    if directory is None:
        directory = context["output_root"] / f"run-{task_type}"
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in (files or {}).items():
        target = directory / name
        if isinstance(content, Path):
            shutil.copyfile(content, target)
        elif isinstance(content, str):
            target.write_text(content, encoding="utf-8")
        else:
            write_json(target, content)
    run = queue_run(
        context, register(context), task_type=task_type, artifact_directory=directory
    )
    complete(context, run.id, summary=summary)
    return run.id


def get_detail(context: dict[str, Any], run_id: int):
    response = context["client"].get(f"/api/v1/runs/{run_id}")
    assert response.status_code == 200
    return response


def test_rag_detail_reads_environment_and_manifest_identity(read_api) -> None:
    run_id = artifact_run(
        read_api,
        files={"environment.json": ENVIRONMENT, "manifest.json": RAG_MANIFEST},
    )

    response = get_detail(read_api, run_id)

    detail = response.json()
    assert detail["artifacts_status"] == "available"
    assert detail["environment"] == ENVIRONMENT
    assert detail["identity"] == {
        "run_fingerprint": "6" * 64,
        "corpus_hash": "1" * 64,
        "suite_hash": "2" * 64,
        "retriever_profile_hash": "3" * 64,
        "context_policy_version": "rag-context-v1",
        "prompt_version": "rag-grounded-json-v2",
        "generation_config_hash": "4" * 64,
        "evaluation_config_hash": "5" * 64,
        "evaluator_version": "rag-evaluator-v3",
        "artifact_schema_version": 2,
        "suite_id": "synthetic-suite",
        "manifest_status": "completed",
        "trace_status": "complete",
        "artifact_run_id": "f" * 32,
    }
    for hidden in ("secret_profile_detail", "q-hidden-scenario-id", "model_path"):
        assert hidden not in response.text
    assert_no_path(response.text, read_api)


def test_detail_of_old_environment_without_commit_source_is_null(read_api) -> None:
    old = {
        key: value
        for key, value in ENVIRONMENT.items()
        if key not in {"git_commit_source", "git_dirty", "git_commit"}
    }
    run_id = artifact_run(read_api, files={"environment.json": old})

    environment = get_detail(read_api, run_id).json()["environment"]

    assert environment["git_commit_source"] is None
    assert environment["git_commit"] is None
    assert environment["git_dirty"] is None
    assert environment["python_version"] == ENVIRONMENT["python_version"]


def test_detail_with_missing_artifact_files_reports_null_fields(read_api) -> None:
    run_id = artifact_run(read_api, files={})

    detail = get_detail(read_api, run_id).json()

    assert detail["artifacts_status"] == "available"
    assert detail["environment"] is None
    assert detail["identity"] is None


@pytest.mark.parametrize(
    "files",
    [
        {"environment.json": "{not json", "manifest.json": "[1, 2]"},
        {
            "environment.json": {**ENVIRONMENT, "git_dirty": "maybe"},
            "manifest.json": {**RAG_MANIFEST, "status": "exploded"},
        },
    ],
    ids=["malformed-json", "wrong-types"],
)
def test_detail_with_unreadable_artifact_files_reports_null_fields(
    read_api, files
) -> None:
    run_id = artifact_run(read_api, files=files)

    detail = get_detail(read_api, run_id).json()

    assert detail["artifacts_status"] == "available"
    assert detail["environment"] is None
    assert detail["identity"] is None


def test_detail_with_oversized_artifact_file_reports_null_field(
    read_api, monkeypatch
) -> None:
    monkeypatch.setattr(run_artifacts, "MAX_JSON_BYTES", 16)
    run_id = artifact_run(read_api, files={"environment.json": ENVIRONMENT})

    detail = get_detail(read_api, run_id).json()

    assert detail["artifacts_status"] == "available"
    assert detail["environment"] is None


def test_detail_of_removed_run_directory_is_absent(read_api) -> None:
    run = queue_run(
        read_api,
        register(read_api),
        artifact_directory=read_api["output_root"] / "removed-run",
    )

    detail = get_detail(read_api, run.id).json()

    assert detail["artifacts_status"] == "absent"
    assert detail["environment"] is None


def test_mcq_identity_comes_from_stored_summary(read_api) -> None:
    config, stored = mock_mcq_run(read_api["tmp_path"])
    run_id = _completed_run(read_api, config, stored)

    detail = get_detail(read_api, run_id).json()

    assert detail["identity"] == {
        "run_fingerprint": stored["run_fingerprint"],
        "fingerprint_version": stored["fingerprint_version"],
        "resolved_config_hash": stored["resolved_config_hash"],
        "dataset_manifest_hash": stored["dataset_manifest_hash"],
        "prompt_template_hash": stored["prompt_template_hash"],
        "prompt_version": config["evaluation"]["prompt_version"],
        "parser_version": stored["parser_version"],
        "evaluator_version": stored["evaluator_version"],
    }
    assert detail["identity"]["fingerprint_version"] == 2

    # Runs recorded before fingerprints were versioned have no version.
    legacy = {k: v for k, v in stored.items() if k != "fingerprint_version"}
    legacy_detail = get_detail(read_api, _completed_run(read_api, config, legacy, "-legacy"))
    assert legacy_detail.json()["identity"]["fingerprint_version"] is None
    assert legacy_detail.json()["identity"]["run_fingerprint"] == (
        stored["run_fingerprint"]
    )


# --- Path containment --------------------------------------------------------


def escaping_directory(context: dict[str, Any], kind: str) -> tuple[Path, str]:
    """An artifact directory outside the root holding valid artifacts.

    Returns the directory the run records and the location it resolves to.
    """
    outside = context["tmp_path"] / "outside-root"
    outside.mkdir(exist_ok=True)
    write_json(outside / "environment.json", ENVIRONMENT)
    write_json(outside / "manifest.json", RAG_MANIFEST)
    shutil.copyfile(GOLDEN_TRACES / "rag_golden.jsonl", outside / "trace.jsonl")
    if kind == "dotdot":
        return context["output_root"] / ".." / "outside-root", "outside-root"
    return outside, "outside-root"


@pytest.mark.parametrize("kind", ["dotdot", "absolute"])
def test_artifact_directory_outside_root_is_rejected(read_api, kind) -> None:
    read_api["output_root"].mkdir(parents=True)
    directory, marker = escaping_directory(read_api, kind)
    run = queue_run(
        read_api, register(read_api), task_type="rag", artifact_directory=directory
    )
    complete(read_api, run.id, summary=None)
    client = read_api["client"]

    detail_response = get_detail(read_api, run.id)
    trace_response = client.get(f"/api/v1/runs/{run.id}/trace")

    detail = detail_response.json()
    assert detail["artifacts_status"] == "rejected"
    assert detail["environment"] is None
    assert detail["identity"] is None
    assert trace_response.status_code == 409
    assert trace_response.json() == {
        "detail": "Run artifact location was rejected",
        "code": "artifact_path_rejected",
        "found_schema_version": None,
    }
    for response in (detail_response, trace_response):
        assert marker not in response.text
        assert_no_path(response.text, read_api)


def symlink_or_skip(link: Path, target: Path, *, directory: bool = False) -> None:
    try:
        os.symlink(target, link, target_is_directory=directory)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"symlinks are unavailable here: {type(error).__name__}")


@pytest.mark.parametrize("kind", ["file", "directory"])
def test_symlink_escaping_the_root_is_rejected(read_api, kind) -> None:
    root = read_api["output_root"]
    root.mkdir(parents=True)
    outside, _ = escaping_directory(read_api, "absolute")
    if kind == "file":
        directory = root / "linked-files"
        directory.mkdir()
        for name in ("environment.json", "manifest.json", "trace.jsonl"):
            symlink_or_skip(directory / name, outside / name)
    else:
        directory = root / "linked-directory"
        symlink_or_skip(directory, outside, directory=True)
    run = queue_run(
        read_api, register(read_api), task_type="rag", artifact_directory=directory
    )

    detail_response = get_detail(read_api, run.id)
    trace_response = read_api["client"].get(f"/api/v1/runs/{run.id}/trace")

    detail = detail_response.json()
    assert detail["artifacts_status"] == "rejected"
    assert detail["environment"] is None
    assert detail["identity"] is None
    assert trace_response.status_code == 409
    assert trace_response.json()["code"] == "artifact_path_rejected"
    for response in (detail_response, trace_response):
        assert "outside-root" not in response.text
        assert_no_path(response.text, read_api)


def test_artifact_reader_only_opens_fixed_file_names(tmp_path) -> None:
    reader = run_artifacts.RunArtifactReader(tmp_path)
    (tmp_path / "run").mkdir()

    with pytest.raises(ValueError):
        reader.file(str(tmp_path / "run"), "summary.json")
    with pytest.raises(ValueError):
        reader.file(str(tmp_path / "run"), "../environment.json")


# --- GET /api/v1/runs/{id}/trace ---------------------------------------------


def golden_events(name: str) -> list[dict[str, Any]]:
    lines = (GOLDEN_TRACES / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def trace_run(
    context: dict[str, Any], task_type: str, content: Path | str
) -> int:
    return artifact_run(context, task_type=task_type, files={"trace.jsonl": content})


@pytest.mark.parametrize(
    ("task_type", "fixture"),
    [("multiple_choice", "mcq_golden.jsonl"), ("rag", "rag_golden.jsonl")],
)
def test_trace_returns_golden_events_in_order(read_api, task_type, fixture) -> None:
    run_id = trace_run(read_api, task_type, GOLDEN_TRACES / fixture)
    expected = golden_events(fixture)

    response = read_api["client"].get(f"/api/v1/runs/{run_id}/trace")

    assert response.status_code == 200
    body = response.json()
    assert body["task_type"] == task_type
    assert body["schema_version"] == 2
    assert body["total"] == len(expected)
    assert body["limit"] == 500
    assert body["offset"] == 0
    assert body["events"] == expected


def test_trace_pages_with_limit_and_offset(read_api) -> None:
    run_id = trace_run(read_api, "multiple_choice", GOLDEN_TRACES / "mcq_golden.jsonl")
    expected = golden_events("mcq_golden.jsonl")

    body = (
        read_api["client"]
        .get(f"/api/v1/runs/{run_id}/trace", params={"limit": 7, "offset": 5})
        .json()
    )

    assert body["total"] == len(expected)
    assert (body["limit"], body["offset"]) == (7, 5)
    assert body["events"] == expected[5:12]


def test_trace_sample_id_filter_counts_only_that_case(read_api) -> None:
    run_id = trace_run(read_api, "rag", GOLDEN_TRACES / "rag_golden.jsonl")
    events = golden_events("rag_golden.jsonl")
    sample_id = events[0]["sample_id"]
    filtered = [event for event in events if event["sample_id"] == sample_id]
    assert 2 < len(filtered) < len(events)
    client = read_api["client"]

    body = client.get(
        f"/api/v1/runs/{run_id}/trace",
        params={"sample_id": sample_id, "limit": 2, "offset": 1},
    ).json()

    assert body["total"] == len(filtered)
    assert body["events"] == filtered[1:3]
    assert {event["sample_id"] for event in body["events"]} == {sample_id}

    unknown = client.get(
        f"/api/v1/runs/{run_id}/trace", params={"sample_id": "no-such-case"}
    ).json()
    assert unknown["total"] == 0
    assert unknown["events"] == []


@pytest.mark.parametrize(
    "params", [{"limit": 0}, {"limit": 1001}, {"offset": -1}, {"sample_id": ""}]
)
def test_trace_rejects_invalid_query_parameters(read_api, params) -> None:
    run_id = trace_run(read_api, "rag", GOLDEN_TRACES / "rag_golden.jsonl")

    response = read_api["client"].get(f"/api/v1/runs/{run_id}/trace", params=params)

    assert response.status_code == 422


def test_trace_of_unknown_run_returns_404(read_api) -> None:
    response = read_api["client"].get("/api/v1/runs/999999/trace")

    assert response.status_code == 404
    assert response.json()["record_id"] == 999999


TRACE_NOT_FOUND = {"detail": "Run has no trace", "code": "trace_not_found"}


def test_trace_of_queued_run_returns_trace_not_found(read_api) -> None:
    run = queue_run(read_api, register(read_api), task_type="rag")

    response = read_api["client"].get(f"/api/v1/runs/{run.id}/trace")

    assert response.status_code == 404
    assert response.json() == TRACE_NOT_FOUND
    assert_no_path(response.text, read_api)


def test_trace_missing_from_run_directory_returns_trace_not_found(read_api) -> None:
    run_id = artifact_run(read_api, files={"environment.json": ENVIRONMENT})

    response = read_api["client"].get(f"/api/v1/runs/{run_id}/trace")

    assert response.status_code == 404
    assert response.json() == TRACE_NOT_FOUND
    assert_no_path(response.text, read_api)


def jsonl(events: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(event) + "\n" for event in events)


def _legacy_without_version(event: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in event.items() if key != "schema_version"}


@pytest.mark.parametrize(
    ("legacy", "found"),
    [
        (_legacy_without_version, None),
        (lambda event: {**event, "schema_version": 1}, 1),
        (lambda event: {**event, "schema_version": "2"}, None),
    ],
    ids=["no-schema-version", "schema-version-1", "string-version"],
)
def test_legacy_trace_is_rejected_with_409(read_api, legacy, found) -> None:
    events = golden_events("rag_golden.jsonl")
    # Valid version-2 lines first: the whole file is checked, never served in part.
    events[3] = legacy(events[3])
    run_id = trace_run(read_api, "rag", jsonl(events))

    response = read_api["client"].get(
        f"/api/v1/runs/{run_id}/trace", params={"limit": 2}
    )

    assert response.status_code == 409
    assert response.json() == {
        "detail": "Run trace uses an unsupported schema version; only version 2 is served",
        "code": "unsupported_trace_schema_version",
        "found_schema_version": found,
    }
    assert_no_path(response.text, read_api)


def _with_data(**changes: Any):
    def change(event: dict[str, Any]) -> dict[str, Any]:
        return {**event, "data": {**event["data"], **changes}}

    return change


def _without_data_field(event: dict[str, Any]) -> dict[str, Any]:
    data = dict(event["data"])
    data.pop(next(iter(data)))
    return {**event, "data": data}


@pytest.mark.parametrize(
    ("task_type", "content"),
    [
        ("rag", "{not json\n"),
        ("rag", "[1, 2]\n"),
        ("rag", b"\xff\xfe"),
        ("multiple_choice", GOLDEN_TRACES / "rag_golden.jsonl"),
        ("rag", GOLDEN_TRACES / "mcq_golden.jsonl"),
        ("rag", GOLDEN_TRACES / "tool_golden.jsonl"),
        ("rag", _with_data(secret_field="x")),
        ("rag", _without_data_field),
        ("rag", lambda event: {**event, "unexpected": 1}),
        ("rag", lambda event: {**event, "sequence": 0}),
        ("rag", _with_data(provider=7)),
    ],
    ids=[
        "malformed-json",
        "not-an-object",
        "not-utf8",
        "rag-events-in-mcq-run",
        "mcq-events-in-rag-run",
        "tool-events-in-rag-run",
        "extra-payload-field",
        "missing-payload-field",
        "extra-envelope-field",
        "invalid-sequence",
        "wrong-payload-type",
    ],
)
def test_unreadable_trace_is_rejected_with_409(read_api, task_type, content) -> None:
    if callable(content):
        events = golden_events("rag_golden.jsonl")
        events[0] = content(events[0])
        content = jsonl(events)
    run_id = artifact_run(read_api, task_type=task_type, files={})
    directory = read_api["output_root"] / f"run-{task_type}"
    target = directory / "trace.jsonl"
    if isinstance(content, bytes):
        target.write_bytes(content)
    elif isinstance(content, Path):
        shutil.copyfile(content, target)
    else:
        target.write_text(content, encoding="utf-8")

    response = read_api["client"].get(f"/api/v1/runs/{run_id}/trace")

    assert response.status_code == 409
    assert response.json() == {
        "detail": "Run trace is unreadable",
        "code": "trace_unreadable",
        "found_schema_version": None,
    }
    assert_no_path(response.text, read_api)


def test_oversized_trace_is_rejected_with_409(read_api, monkeypatch) -> None:
    monkeypatch.setattr(run_artifacts, "MAX_TRACE_BYTES", 1024)
    run_id = trace_run(read_api, "rag", GOLDEN_TRACES / "rag_golden.jsonl")

    response = read_api["client"].get(f"/api/v1/runs/{run_id}/trace")

    assert response.status_code == 409
    assert response.json() == {
        "detail": "Run trace exceeds the read limit",
        "code": "trace_too_large",
        "found_schema_version": None,
    }
    assert_no_path(response.text, read_api)


# --- Trace models stay in step with llm_benchmark.trace ---------------------

API_TRACE_PAYLOADS = {
    trace_schemas.ScenarioStartedData: trace.ScenarioStarted,
    trace_schemas.RetrievalQueryData: trace.RetrievalQuery,
    trace_schemas.RetrievalResultData: trace.RetrievalResult,
    trace_schemas.McqModelRequestData: trace.McqModelRequest,
    trace_schemas.RagModelRequestData: trace.RagModelRequest,
    trace_schemas.McqModelResponseData: trace.McqModelResponse,
    trace_schemas.RagModelResponseData: trace.RagModelResponse,
    trace_schemas.RagFinalAnswerData: trace.RagFinalAnswer,
    trace_schemas.McqEvaluationData: trace.McqEvaluation,
    trace_schemas.RagEvaluationData: trace.RagEvaluation,
    trace_schemas.McqScenarioCompletedData: trace.McqScenarioCompleted,
    trace_schemas.ScenarioCompletedData: trace.ScenarioCompleted,
    trace_schemas.TraceErrorData: trace.TraceError,
    trace_schemas.ToolModelRequestData: trace.ToolModelRequest,
    trace_schemas.ToolModelResponseData: trace.ToolModelResponse,
    trace_schemas.ToolCallData: trace.ToolCall,
    trace_schemas.ToolResultData: trace.ToolResult,
    trace_schemas.ToolFinalAnswerData: trace.ToolFinalAnswer,
    trace_schemas.ToolEvaluationData: trace.ToolEvaluation,
}
JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


@pytest.mark.parametrize(
    "api_model", list(API_TRACE_PAYLOADS), ids=lambda model: model.__name__
)
def test_trace_payload_models_match_trace_payload_fields(api_model) -> None:
    payload = API_TRACE_PAYLOADS[api_model]
    hints = trace._payload_field_kinds(payload)
    # A payload without fields (ToolFinalAnswer) has no properties or required.
    properties = api_model.model_json_schema().get("properties", {})
    required = api_model.model_json_schema().get("required", [])

    assert tuple(api_model.model_fields) == trace.payload_fields(payload)
    assert set(required) == set(api_model.model_fields)
    for name, scalar, nonnegative in hints:
        branches = properties[name]["anyOf"]
        assert {"type": "null"} in branches
        (value,) = [branch for branch in branches if branch != {"type": "null"}]
        assert value["type"] == JSON_TYPES[scalar]
        assert value.get("minimum") == (0 if nonnegative else None)


@pytest.mark.parametrize(
    ("family", "union"),
    [
        (trace.TraceFamily.MCQ, trace_schemas.McqTraceEvent),
        (trace.TraceFamily.RAG, trace_schemas.RagTraceEvent),
        (trace.TraceFamily.TOOL, trace_schemas.ToolTraceEvent),
    ],
)
def test_trace_event_unions_cover_exactly_the_family_payloads(family, union) -> None:
    expected = {
        (event_type.value, payload)
        for event_type in trace.TraceEventType
        for payload in trace.allowed_payloads(event_type)
        if family in payload.families
    }
    members = get_args(get_args(union)[0])
    actual = {
        (
            get_args(member.model_fields["event_type"].annotation)[0],
            API_TRACE_PAYLOADS[member.model_fields["data"].annotation],
        )
        for member in members
    }

    assert actual == expected
    assert len(members) == len(expected)
    envelope = set(trace_schemas.TraceEventBase.model_fields) | {"event_type", "data"}
    assert envelope == set(trace.TRACE_EVENT_FIELDS)


def test_every_payload_class_is_mirrored() -> None:
    assert set(API_TRACE_PAYLOADS.values()) == set(trace.all_payload_types())
    assert len(API_TRACE_PAYLOADS) == len(trace.all_payload_types())


def test_trace_schema_is_a_strict_discriminated_union_in_openapi() -> None:
    schema = create_app(embedding_profiles={}).openapi()
    route = schema["paths"]["/api/v1/runs/{run_id}/trace"]["get"]
    ok = route["responses"]["200"]["content"]["application/json"]["schema"]
    conflict = route["responses"]["409"]["content"]["application/json"]["schema"]
    components = schema["components"]["schemas"]

    assert ok["discriminator"]["propertyName"] == "task_type"
    assert set(ok["discriminator"]["mapping"]) == {"multiple_choice", "rag", "tool_use"}
    assert conflict == {"$ref": "#/components/schemas/TraceConflictBody"}
    for name in ("McqRunTrace", "RagRunTrace", "ToolRunTrace"):
        events = components[name]["properties"]["events"]["items"]
        assert events["discriminator"]["propertyName"] == "event_type"
    trace_names = {
        name
        for name in components
        if name.endswith(("Event", "Data", "RunTrace")) or name == "TraceConflictBody"
    }
    # 19 payloads + 20 events (scenario_started and error are shared) + 3 run
    # traces + the conflict body.
    assert len(trace_names) == 19 + 20 + 3 + 1
    for name in trace_names:
        assert components[name]["additionalProperties"] is False
    for name in ("McqRunDetail", "RagRunDetail", "RunEnvironment", "McqRunIdentity",
                 "RagRunIdentity"):
        assert components[name]["additionalProperties"] is False
    assert not [name for name in components if "-" in name]


# --- CORS -------------------------------------------------------------------


def cors_client(origins: tuple[str, ...] | None = None) -> TestClient:
    return TestClient(create_app(embedding_profiles={}, cors_origins=origins))


def preflight(client: TestClient, origin: str, method: str):
    return client.options(
        "/api/v1/runs",
        headers={"Origin": origin, "Access-Control-Request-Method": method},
    )


def test_cors_allows_the_default_ui_origin() -> None:
    client = cors_client()
    response = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "access-control-allow-credentials" not in response.headers


def test_cors_does_not_echo_an_unlisted_origin() -> None:
    client = cors_client()
    response = client.get("/health", headers={"Origin": "http://evil.example"})
    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers
    rejected = preflight(client, "http://evil.example", "GET")
    assert rejected.status_code == 400
    assert "access-control-allow-origin" not in rejected.headers


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_cors_preflight_allows_get_and_post(method: str) -> None:
    response = preflight(cors_client(), "http://localhost:5173", method)
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert response.headers["access-control-allow-methods"] == "GET, POST"


@pytest.mark.parametrize("method", ["PATCH", "DELETE", "PUT"])
def test_cors_preflight_rejects_other_methods(method: str) -> None:
    response = preflight(cors_client(), "http://localhost:5173", method)
    # Starlette answers a disallowed method with 400; the advertised methods
    # never include it, so the browser blocks the actual request.
    assert response.status_code == 400
    assert response.text == "Disallowed CORS method"
    assert method not in response.headers["access-control-allow-methods"]


def test_cors_origins_come_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        cors.CORS_ORIGINS_ENV, "https://ui.example:8443, http://127.0.0.1:5173"
    )
    client = cors_client()
    for origin in ("https://ui.example:8443", "http://127.0.0.1:5173"):
        response = client.get("/health", headers={"Origin": origin})
        assert response.headers["access-control-allow-origin"] == origin
    default = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert "access-control-allow-origin" not in default.headers


def test_blank_cors_environment_uses_the_default() -> None:
    assert cors.cors_origins_from_env({cors.CORS_ORIGINS_ENV: " "}) == (
        "http://localhost:5173",
    )
    assert cors.cors_origins_from_env({}) == ("http://localhost:5173",)


@pytest.mark.parametrize(
    "value",
    [
        "*",
        "http://*.example",
        "http://localhost:5173,*",
        "localhost:5173",
        "ftp://localhost",
        "http://localhost:5173/",
        "http://localhost:5173/ui",
        "http://localhost:5173?x=1",
        "http://user:pass@localhost:5173",
        "http://localhost:99999",
        "http://localhost:5173,",
        "http://",
    ],
)
def test_invalid_cors_origins_fail_at_startup(
    value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(cors.CORS_ORIGINS_ENV, value)
    with pytest.raises(ValueError):
        create_app(embedding_profiles={})


@pytest.mark.parametrize("origins", [("*",), ("http://localhost:5173/",), ()])
def test_invalid_explicit_cors_origins_fail_at_startup(
    origins: tuple[str, ...],
) -> None:
    with pytest.raises(ValueError):
        create_app(embedding_profiles={}, cors_origins=origins)


# --- Health -----------------------------------------------------------------


def test_health_is_a_liveness_check_without_the_database() -> None:
    def no_registry():
        raise AssertionError("health must not open the registry")

    client = TestClient(
        create_app(registry_factory=no_registry, embedding_profiles={})
    )
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert client.get("/api/v1/health").status_code == 404


# --- OpenAPI ----------------------------------------------------------------


READ_OPERATIONS = [
    ("/health", "get"),
    ("/api/v1/runs", "get"),
    ("/api/v1/runs/{run_id}", "get"),
    ("/api/v1/runs/{run_id}/trace", "get"),
    ("/api/v1/runs/compare", "get"),
    ("/api/v1/runs", "post"),
    ("/api/v1/rag-runs", "post"),
    ("/api/v1/tool-runs", "post"),
    ("/api/v1/tool-runs/{run_id}/results", "get"),
]


def _reachable_schemas(document: dict[str, Any], roots: list[Any]) -> set[str]:
    components = document["components"]["schemas"]
    seen: set[str] = set()
    stack = list(roots)
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str):
                name = ref.rsplit("/", 1)[-1]
                if name not in seen:
                    seen.add(name)
                    stack.append(components[name])
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return seen


def _assert_no_open_schema(node: Any, where: str) -> None:
    if isinstance(node, dict):
        assert node != {}, f"bare {{}} schema in {where}"
        assert node.get("additionalProperties", False) is not True, where
        assert node.get("additionalProperties") != {}, where
        if node.get("type") == "object" and "properties" in node:
            assert node.get("additionalProperties") is False, where
        for key, value in node.items():
            if key in {"example", "examples", "default", "const", "enum"}:
                continue
            _assert_no_open_schema(value, where)
    elif isinstance(node, list):
        for item in node:
            _assert_no_open_schema(item, where)


def test_read_api_response_schemas_are_closed_for_openapi_typescript() -> None:
    document = create_app(embedding_profiles={}).openapi()
    roots = []
    for path, method in READ_OPERATIONS:
        operation = document["paths"][path][method]
        for code, response in operation["responses"].items():
            if code == "422":
                continue
            schema = response.get("content", {}).get("application/json", {})
            assert code != "200" or schema, f"{method} {path} has no 200 schema"
            roots.append(schema.get("schema", {}))
    names = _reachable_schemas(document, roots)
    assert "HealthResponse" in names and "RunListPage" in names
    # The comparison union, its three families and its 409 body are walked
    # here too, so the closed-schema rule covers every nested pair model.
    assert {
        "McqRunComparison",
        "RagRunComparison",
        "ToolRunComparison",
        "ComparisonErrorBody",
        "ToolCasePair",
        "RagCasePair",
        "RatePair",
    } <= names
    for name in sorted(names):
        assert "-" not in name, name
        _assert_no_open_schema(document["components"]["schemas"][name], name)
