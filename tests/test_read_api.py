"""Read API for the results UI: run list, detail, trace, CORS and health."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from llm_benchmark.api import create_app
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
):
    rag = task_type == "rag"
    return context["registry"].runs.create_queued(
        experiment_name=name,
        model_id=ids["model"],
        dataset_id=ids["rag" if rag else "mcq"],
        resolved_config=config or (rag_config() if rag else mcq_config()),
        config_hash="c" * 64,
        seed=None if rag else 42,
        sample_count=sample_count,
        artifact_directory=SECRET_DIR,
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
        {"task_type": "tool_use"},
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
    assert set(item["task_type"]["enum"]) == {"multiple_choice", "rag"}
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


def test_detail_of_unknown_run_returns_404(read_api) -> None:
    response = read_api["client"].get("/api/v1/runs/999999")

    assert response.status_code == 404
    assert response.json()["record_id"] == 999999


def test_detail_hides_error_message_and_artifact_directory(read_api) -> None:
    ids = register(read_api)
    run = queue_run(read_api, ids)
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
    for hidden in ("secret detail", "error_message", "artifact_directory", SECRET_DIR):
        assert hidden not in response.text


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
    context: dict[str, Any], config: dict[str, Any], summary: dict[str, Any]
) -> int:
    ids = register(context)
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
    ):
        assert schemas[name]["additionalProperties"] is False, name
    rag_summary_schema = schemas["RagRunSummary"]
    assert set(rag_summary_schema["required"]) == set(
        rag_summary_schema["properties"]
    )
