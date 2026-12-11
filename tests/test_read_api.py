"""Read API for the results UI: run list, detail, trace, CORS and health."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from llm_benchmark.api import create_app
from llm_benchmark.db.registry import create_registry_repositories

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
        "prompt_version": "rag-v2",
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
        "prompt_version": "rag-v2",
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
