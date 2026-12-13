"""Registered tool-use runs through the API and the worker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from llm_benchmark.api import create_app
from llm_benchmark.db.models import TaskType
from llm_benchmark.db.records import ToolCaseResultCreate
from llm_benchmark.db.registry import create_registry_repositories
from llm_benchmark.reproducibility import canonical_hash
from llm_benchmark.tool_use import run_service
from llm_benchmark.tool_use.run_config import ToolRunConfig, load_tool_run_config
from llm_benchmark.tool_use.run_preflight import ToolRunGuardrailPolicy
from llm_benchmark.tool_use.run_service import (
    execute_tool_benchmark,
    run_tool_benchmark,
)
from llm_benchmark.worker import create_worker

ROOT = Path(__file__).parents[1]
FIXTURE = ROOT / "data/fixtures/tool/example_tools_v2.json"
FIXTURE_ORDER = [
    "calculator-multiply",
    "direct-answer",
    "calculator-add-commutative",
    "no-tool-arithmetic",
    "two-step",
]
ROW_FIELDS = tuple(ToolCaseResultCreate.model_fields)


@pytest.fixture
def tool_api(tmp_path: Path) -> Iterator[dict[str, Any]]:
    database_url = f"sqlite:///{(tmp_path / 'tool-api.sqlite').as_posix()}"
    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(config, "head")
    registry = create_registry_repositories(database_url)
    storage_root = tmp_path / "datasets"
    output_root = tmp_path / "artifacts"
    app = create_app(
        registry,
        run_output_root=output_root,
        dataset_storage_root=storage_root,
        tool_guardrail_policy=ToolRunGuardrailPolicy(max_cases=10),
    )
    with TestClient(app) as client:
        yield {
            "client": client,
            "registry": registry,
            "storage_root": storage_root,
            "output_root": output_root,
        }


def suite_payload(**changes: Any) -> dict[str, Any]:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    payload.update(changes)
    return payload


def upload(context, *, name="tools", content: bytes | None = None):
    return context["client"].post(
        "/api/v1/datasets/upload",
        data={"name": name, "file_format": "tool_json"},
        files={
            "file": (
                "suite.json",
                FIXTURE.read_bytes() if content is None else content,
                "application/json",
            )
        },
    )


def register(
    context,
    *,
    provider_type="mock",
    credential=None,
    defaults=None,
    content: bytes | None = None,
):
    client = context["client"]
    endpoint_payload = {
        "name": f"{provider_type}-endpoint",
        "provider_type": provider_type,
        "base_url": "http://127.0.0.1:1234/v1",
    }
    if credential is not None:
        endpoint_payload["credential_env_var"] = credential
    endpoint = client.post("/api/v1/endpoints", json=endpoint_payload).json()
    model = client.post(
        "/api/v1/models",
        json={
            "name": f"{provider_type}-model",
            "model_identifier": "test-model",
            "endpoint_id": endpoint["id"],
            "reasoning_policy": "unsupported",
            "default_generation_config": defaults or {},
        },
    ).json()
    dataset = upload(context, name=f"tools-{provider_type}", content=content).json()
    return model["id"], dataset["id"]


def submit(context, model_id, dataset_id, **overrides):
    payload = {
        "experiment_name": "tool-api",
        "model_id": model_id,
        "dataset_id": dataset_id,
    }
    payload.update(overrides)
    return context["client"].post("/api/v1/tool-runs", json=payload)


def work(context, **kwargs):
    worker = create_worker(
        registry_factory=lambda: context["registry"],
        dataset_storage_root=context["storage_root"],
        **kwargs,
    )
    return worker.run_once()


def run_count(context) -> int:
    return context["client"].get("/api/v1/runs").json()["total"]


def artifact_rows(run_dir: Path) -> list[dict[str, Any]]:
    lines = (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def db_rows(context, run_id: int) -> list[dict[str, Any]]:
    return [
        record.model_dump(include=set(ROW_FIELDS))
        for record in context["registry"].tool_cases.list_by_run_id(run_id)
    ]


def without_latency(row: dict[str, Any]) -> dict[str, Any]:
    row = {key: row[key] for key in ROW_FIELDS}
    for key in ("provider_outcomes", "tool_outcomes"):
        row[key] = [
            {name: value for name, value in item.items() if name != "loop_latency_ms"}
            for item in row[key]
        ]
    return row


# --- uploads ----------------------------------------------------------------


def test_tool_suite_upload_registers_metadata(tool_api):
    response = upload(tool_api)

    assert response.status_code == 201
    dataset = response.json()
    assert dataset["task_type"] == "tool_use"
    assert dataset["adapter_type"] == "tool_suite_json_v1"
    assert dataset["source_type"] == "uploaded"
    assert dataset["source_uri"].startswith("upload://sha256/")
    assert dataset["metadata"] == {
        "schema_version": "tool_suite_upload_v1",
        "format": "tool_json",
        "size_bytes": FIXTURE.stat().st_size,
        "suite_id": "example-tools-v2",
        "case_count": 5,
        "tool_names": ["calculator"],
        "required_case_count": 3,
        "not_needed_case_count": 2,
    }


@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        json.dumps(suite_payload(schema_version=2)).encode(),
        json.dumps(suite_payload(unexpected=True)).encode(),
        json.dumps(
            suite_payload(
                cases=[
                    {
                        **suite_payload()["cases"][0],
                        "available_tools": ["filesystem_read"],
                    }
                ]
            )
        ).encode(),
    ],
)
def test_invalid_tool_suite_upload_is_rejected_and_not_stored(tool_api, content):
    response = upload(tool_api, content=content)

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_uploaded_dataset"
    assert tool_api["client"].get("/api/v1/datasets").json() == []
    stored = tool_api["storage_root"]
    assert not stored.exists() or not any(
        path.is_file() for path in stored.rglob("*")
    )


# --- end to end ---------------------------------------------------------------


def test_synthetic_tool_run_end_to_end(tool_api):
    model_id, dataset_id = register(tool_api)
    response = submit(tool_api, model_id, dataset_id)

    assert response.status_code == 201
    queued = response.json()
    assert queued["status"] == "queued"
    assert queued["task_type"] == "tool_use"
    assert queued["case_count"] == 5
    assert (queued["prompt_version"], queued["retriever"], queued["k"]) == (
        None,
        None,
        None,
    )
    stored = tool_api["registry"].runs.get_by_id(queued["id"])
    assert stored.task_type is TaskType.TOOL_USE
    assert stored.resolved_config_json["suite_path"].startswith("upload://sha256/")
    assert stored.resolved_config_json["runtime"] == "local"
    assert stored.config_hash == canonical_hash(stored.resolved_config_json)

    assert work(tool_api) is True
    run = tool_api["registry"].runs.get_by_id(queued["id"])
    assert run.status.value == "completed"
    assert run.sample_count == 5
    assert run.summary_json["case_count"] == 5
    assert run.summary_json["synthetic"] is True
    run_dir = Path(run.artifact_directory)
    assert run_dir.parent == tool_api["output_root"] / "tool"
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["suite"] == "example-tools-v2"

    results = tool_api["client"].get(f"/api/v1/tool-runs/{queued['id']}/results")
    assert results.status_code == 200
    body = results.json()
    # Execution order (insertion id ascending), not case_id order.
    assert [row["case_id"] for row in body] == FIXTURE_ORDER
    assert [row["id"] for row in body] == sorted(row["id"] for row in body)
    assert {row["run_id"] for row in body} == {queued["id"]}

    # Database rows equal the results.jsonl rows field for field.
    expected = [
        {key: row[key] for key in ROW_FIELDS} for row in artifact_rows(run_dir)
    ]
    assert db_rows(tool_api, queued["id"]) == expected
    assert [{key: row[key] for key in ROW_FIELDS} for row in body] == expected

    listed = tool_api["client"].get("/api/v1/runs", params={"task_type": "tool_use"})
    assert listed.json()["total"] == 1
    assert listed.json()["items"][0]["case_count"] == 5


def test_null_telemetry_and_latency_are_kept_as_null(tool_api):
    model_id, dataset_id = register(tool_api)
    run_id = submit(tool_api, model_id, dataset_id).json()["id"]
    work(tool_api)

    body = tool_api["client"].get(f"/api/v1/tool-runs/{run_id}/results").json()
    # The demo provider reports no usage: telemetry stays null, never zero.
    assert all(item is None for row in body for item in row["provider_telemetry"])
    assert all(
        len(row["provider_telemetry"]) == row["provider_turn_count"] for row in body
    )


def test_openai_compatible_run_uses_registered_model(tool_api, monkeypatch):
    calls = []

    class FakeTransport:
        def post_json(self, url, payload, timeout_seconds, headers=None):
            calls.append((url, payload, timeout_seconds, headers))
            return {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "no tools"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 3},
            }

    real_provider = run_service.OpenAICompatibleProvider
    monkeypatch.setattr(
        run_service,
        "OpenAICompatibleProvider",
        lambda model: real_provider(model, transport=FakeTransport()),
    )
    model_id, dataset_id = register(
        tool_api,
        provider_type="openai_compatible",
        defaults={"max_output_tokens": 64, "timeout_seconds": 20},
    )
    response = submit(tool_api, model_id, dataset_id, max_wall_time_seconds=30)
    assert response.status_code == 201
    work(tool_api)

    run = tool_api["registry"].runs.get_by_id(response.json()["id"])
    assert run.status.value == "completed"
    assert run.summary_json["synthetic"] is False
    url, payload, timeout, headers = calls[0]
    assert url == "http://127.0.0.1:1234/v1/chat/completions"
    assert payload["model"] == "test-model"
    assert payload["temperature"] == 0
    assert payload["max_tokens"] == 64
    assert 0 < timeout <= 20
    assert not headers
    # Gold trajectories and expected answers never reach the provider.
    sent = json.dumps([call[1] for call in calls])
    for case in suite_payload()["cases"]:
        assert case["expected_final_text"] not in {"", None}
        assert f'"{case["expected_final_text"]}"' not in sent
        assert "accepted_trajectories" not in sent

    rows = tool_api["client"].get(f"/api/v1/tool-runs/{run.id}/results").json()
    assert len(rows) == 5
    telemetry = rows[0]["provider_telemetry"][0]
    assert telemetry["input_tokens"] == 11
    assert telemetry["output_tokens"] == 3
    assert telemetry["reasoning_tokens"] is None


def test_provider_failures_are_result_rows(tool_api, monkeypatch):
    class FailingTransport:
        def post_json(self, url, payload, timeout_seconds, headers=None):
            raise OSError("connection refused at http://secret-host sk-test-123")

    real_provider = run_service.OpenAICompatibleProvider
    monkeypatch.setattr(
        run_service,
        "OpenAICompatibleProvider",
        lambda model: real_provider(model, transport=FailingTransport()),
    )
    model_id, dataset_id = register(tool_api, provider_type="openai_compatible")
    run_id = submit(tool_api, model_id, dataset_id).json()["id"]
    work(tool_api)

    run = tool_api["registry"].runs.get_by_id(run_id)
    assert run.status.value == "completed"
    response = tool_api["client"].get(f"/api/v1/tool-runs/{run_id}/results")
    rows = response.json()
    assert len(rows) == 5
    assert {row["completed"] for row in rows} == {False}
    assert all(row["provider_outcomes"][0]["status"] != "succeeded" for row in rows)
    assert "secret-host" not in response.text
    assert "sk-test-123" not in response.text


def test_failed_run_keeps_partial_rows_without_summary(tool_api):
    def failing_executor(config, *, suite=None, on_case_recorded=None, on_run_started=None):
        recorded = 0

        def record(row):
            nonlocal recorded
            on_case_recorded(row)
            recorded += 1
            if recorded == 2:
                raise RuntimeError("storage failed sk-secret-value")

        return execute_tool_benchmark(
            config, suite=suite, on_case_recorded=record, on_run_started=on_run_started
        )

    model_id, dataset_id = register(tool_api)
    run_id = submit(tool_api, model_id, dataset_id).json()["id"]
    work(tool_api, tool_executor=failing_executor)

    run = tool_api["registry"].runs.get_by_id(run_id)
    assert run.status.value == "failed"
    assert run.summary_json is None
    assert "sk-secret-value" not in (run.error_message or "")
    run_dir = Path(run.artifact_directory)
    assert run_dir.parent == tool_api["output_root"] / "tool"
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert not (run_dir / "summary.json").exists()

    response = tool_api["client"].get(f"/api/v1/tool-runs/{run_id}/results")
    assert response.status_code == 200
    rows = response.json()
    assert [row["case_id"] for row in rows] == FIXTURE_ORDER[:2]
    expected = [
        {key: row[key] for key in ROW_FIELDS} for row in artifact_rows(run_dir)
    ]
    assert db_rows(tool_api, run_id) == expected


def test_tampered_suite_fails_the_run_without_results(tool_api):
    model_id, dataset_id = register(tool_api)
    run_id = submit(tool_api, model_id, dataset_id).json()["id"]
    for path in tool_api["storage_root"].rglob("*.json"):
        path.write_bytes(path.read_bytes() + b" ")

    work(tool_api)

    run = tool_api["registry"].runs.get_by_id(run_id)
    assert run.status.value == "failed"
    assert tool_api["client"].get(f"/api/v1/tool-runs/{run_id}/results").json() == []
    assert not (tool_api["output_root"] / "tool").exists()


def test_cli_and_api_runs_of_the_same_suite_agree(tool_api, tmp_path):
    config_path = tmp_path / "tool.yaml"
    config_path.write_text(
        f"schema_version: 1\nsuite_path: {FIXTURE.as_posix()}\n"
        f"max_wall_time_seconds: 60\noutput_dir: {(tmp_path / 'cli').as_posix()}\n",
        encoding="utf-8",
    )
    cli_dir, cli_summary = run_tool_benchmark(load_tool_run_config(config_path))
    model_id, dataset_id = register(tool_api)
    run_id = submit(tool_api, model_id, dataset_id).json()["id"]
    work(tool_api)
    api_dir = Path(tool_api["registry"].runs.get_by_id(run_id).artifact_directory)

    def manifest(directory: Path) -> dict[str, Any]:
        return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))

    cli_manifest, api_manifest = manifest(cli_dir), manifest(api_dir)
    for key in (
        "suite",
        "suite_hash",
        "tool_catalog_hash",
        "config_hash",
        "evaluator_version",
        "runtime_type",
        "runtime_version",
        "run_fingerprint",
        "scenario_ids",
    ):
        assert api_manifest[key] == cli_manifest[key], key
    assert [without_latency(row) for row in artifact_rows(api_dir)] == [
        without_latency(row) for row in artifact_rows(cli_dir)
    ]
    api_summary = json.loads((api_dir / "summary.json").read_text(encoding="utf-8"))
    volatile = {"run_id", "wall_time_ms"}
    cli_plain = json.loads(json.dumps(cli_summary))
    assert {k: v for k, v in api_summary.items() if k not in volatile} == {
        k: v for k, v in cli_plain.items() if k not in volatile
    }


# --- rejected requests ----------------------------------------------------------


def test_mcp_runtime_is_rejected_with_an_explicit_code(tool_api):
    model_id, dataset_id = register(tool_api)
    for ids in ((model_id, dataset_id), (999, 999)):
        response = submit(tool_api, *ids, runtime="mcp_stdio")
        assert response.status_code == 422
        assert response.json() == {
            "detail": "The MCP runtime is available from the CLI only",
            "code": "mcp_runtime_unsupported",
        }
    assert run_count(tool_api) == 0


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"max_wall_time_seconds": 0}, None),
        ({"max_wall_time_seconds": 3601}, None),
        ({"max_wall_time_seconds": 121}, "run_guardrail_violation"),
        ({"runtime": "remote"}, None),
        ({"suite_path": "C:/elsewhere.json"}, None),
        ({"provider": "openai_compatible"}, None),
        ({"output_dir": "C:/elsewhere"}, None),
        ({"mcp_profile": "calculator"}, None),
        ({"model": {"model_id": "other"}}, None),
    ],
)
def test_invalid_requests_create_no_run(tool_api, overrides, code):
    model_id, dataset_id = register(tool_api)
    response = submit(tool_api, model_id, dataset_id, **overrides)

    assert response.status_code == 422
    if code is not None:
        assert response.json()["code"] == code
    assert run_count(tool_api) == 0
    assert not tool_api["output_root"].exists()


def test_registered_timeout_above_the_wall_time_is_rejected(tool_api):
    model_id, dataset_id = register(
        tool_api, provider_type="openai_compatible", defaults={"timeout_seconds": 90}
    )
    response = submit(tool_api, model_id, dataset_id, max_wall_time_seconds=60)

    assert response.status_code == 422
    assert response.json() == {
        "detail": "Tool run settings are invalid",
        "code": "invalid_tool_run_request",
    }
    assert run_count(tool_api) == 0


@pytest.mark.parametrize(
    "registration",
    [
        {"provider_type": "openai_compatible", "credential": "TOOL_API_KEY"},
        {"provider_type": "openai_compatible", "defaults": {"temperature": 0.7}},
        {"provider_type": "lm_studio_native"},
    ],
)
def test_unsupported_registrations_are_rejected(tool_api, registration):
    model_id, dataset_id = register(tool_api, **registration)
    response = submit(tool_api, model_id, dataset_id)

    assert response.status_code == 409
    assert response.json() == {"detail": "Registered run configuration is invalid"}
    assert run_count(tool_api) == 0


def test_rag_dataset_cannot_start_a_tool_run(tool_api):
    model_id, _ = register(tool_api)
    rag = tool_api["client"].post(
        "/api/v1/datasets/upload",
        data={"name": "rag", "file_format": "rag_json"},
        files={
            "file": (
                "suite.json",
                (ROOT / "examples/rag/policy_qa_smoke.json").read_bytes(),
                "application/json",
            )
        },
    ).json()

    response = submit(tool_api, model_id, rag["id"])

    assert response.status_code == 409
    assert run_count(tool_api) == 0


def test_tool_dataset_cannot_start_a_rag_run(tool_api):
    model_id, dataset_id = register(tool_api)
    response = tool_api["client"].post(
        "/api/v1/rag-runs",
        json={
            "experiment_name": "x",
            "model_id": model_id,
            "dataset_id": dataset_id,
            "retriever": "bm25",
            "k": 2,
            "max_context_chars": 2000,
        },
    )
    assert response.status_code == 409
    assert run_count(tool_api) == 0


def test_suite_over_the_case_limit_is_rejected(tool_api):
    base = suite_payload()["cases"][1]
    cases = [{**base, "case_id": f"case-{index}"} for index in range(11)]
    model_id, dataset_id = register(
        tool_api, content=json.dumps(suite_payload(cases=cases)).encode()
    )

    response = submit(tool_api, model_id, dataset_id)

    assert response.status_code == 422
    assert response.json()["code"] == "run_guardrail_violation"
    assert run_count(tool_api) == 0


@pytest.mark.parametrize("field", ["max_provider_turns", "max_tool_calls"])
def test_case_policy_over_the_api_limit_is_rejected(tool_api, field):
    case = suite_payload()["cases"][4]
    case["policy"][field] = 9
    model_id, dataset_id = register(
        tool_api, content=json.dumps(suite_payload(cases=[case])).encode()
    )

    response = submit(tool_api, model_id, dataset_id)

    assert response.status_code == 422
    assert response.json()["code"] == "run_guardrail_violation"
    assert run_count(tool_api) == 0


def test_missing_stored_suite_fails_preflight(tool_api):
    model_id, dataset_id = register(tool_api)
    for path in tool_api["storage_root"].rglob("*.json"):
        path.unlink()

    response = submit(tool_api, model_id, dataset_id)

    assert response.status_code == 409
    assert response.json()["code"] == "dataset_preflight_failed"
    assert run_count(tool_api) == 0


# --- results routes across families -----------------------------------------------


def test_results_routes_point_to_the_right_family(tool_api):
    model_id, dataset_id = register(tool_api)
    tool_run = submit(tool_api, model_id, dataset_id).json()["id"]
    registry = tool_api["registry"]
    mcq_dataset = registry.datasets.create(
        name="mcq",
        source_type="local",
        source_uri="x",
        revision=None,
        split="test",
        task_type="multiple_choice",
        adapter_type="a",
    )
    mcq_run = registry.runs.create_queued(
        experiment_name="mcq",
        model_id=model_id,
        dataset_id=mcq_dataset.id,
        resolved_config={},
        config_hash="h",
        seed=1,
        sample_count=1,
        artifact_directory="o",
    ).id
    client = tool_api["client"]

    response = client.get(f"/api/v1/runs/{tool_run}/results")
    assert response.status_code == 409
    assert response.json()["detail"] == (
        "Run is a tool-use run; use /api/v1/tool-runs/{run_id}/results"
    )
    response = client.get(f"/api/v1/rag-runs/{tool_run}/results")
    assert response.status_code == 409
    assert response.json()["detail"] == (
        "Run is not a RAG run; use /api/v1/tool-runs/{run_id}/results"
    )
    response = client.get(f"/api/v1/tool-runs/{mcq_run}/results")
    assert response.status_code == 409
    assert response.json()["detail"] == (
        "Run is not a tool-use run; use /api/v1/runs/{run_id}/results"
    )
    assert client.get("/api/v1/tool-runs/999/results").status_code == 404


def test_queued_tool_run_has_no_results_yet(tool_api):
    model_id, dataset_id = register(tool_api)
    run_id = submit(tool_api, model_id, dataset_id).json()["id"]

    response = tool_api["client"].get(f"/api/v1/tool-runs/{run_id}/results")

    assert response.status_code == 200
    assert response.json() == []


# --- worker ----------------------------------------------------------------------


def test_worker_drains_a_queued_tool_run(tool_api):
    model_id, dataset_id = register(tool_api)
    run_id = submit(tool_api, model_id, dataset_id).json()["id"]

    assert work(tool_api) is True
    assert work(tool_api) is False
    assert tool_api["registry"].runs.get_by_id(run_id).status.value == "completed"


def test_persisted_config_tampering_fails_without_executing(tool_api):
    calls = []

    def executor(config, **kwargs):
        calls.append(config)
        raise AssertionError("must not run")

    model_id, dataset_id = register(tool_api)
    run_id = submit(tool_api, model_id, dataset_id).json()["id"]
    registry = tool_api["registry"]
    stored = registry.runs.get_by_id(run_id)
    # A consistent hash over an MCP config: the worker must still refuse it.
    mcp_config = ToolRunConfig(
        suite="example-tools-v2", runtime="mcp_stdio", mcp_profile="calculator"
    ).model_dump(mode="json")
    tampered = registry.runs.create_queued(
        experiment_name="tampered",
        model_id=model_id,
        dataset_id=dataset_id,
        resolved_config=mcp_config,
        config_hash=canonical_hash(mcp_config),
        seed=None,
        sample_count=5,
        artifact_directory=stored.artifact_directory,
        task_type=TaskType.TOOL_USE,
    )
    bad_hash = registry.runs.create_queued(
        experiment_name="bad-hash",
        model_id=model_id,
        dataset_id=dataset_id,
        resolved_config=stored.resolved_config_json,
        config_hash="0" * 64,
        seed=None,
        sample_count=5,
        artifact_directory=stored.artifact_directory,
        task_type=TaskType.TOOL_USE,
    )
    # Drain the original run normally, then the two tampered ones.
    assert work(tool_api) is True
    for _ in range(2):
        assert work(tool_api, tool_executor=executor) is True

    assert calls == []
    for run in (tampered, bad_hash):
        failed = registry.runs.get_by_id(run.id)
        assert failed.status.value == "failed"
        assert failed.error_type == "PersistedRunConfigError"


def test_registration_change_after_queueing_fails_the_run(tool_api):
    model_id, dataset_id = register(tool_api, provider_type="openai_compatible")
    run_id = submit(tool_api, model_id, dataset_id).json()["id"]
    endpoint_id = tool_api["client"].get(f"/api/v1/models/{model_id}").json()[
        "endpoint_id"
    ]
    tool_api["client"].patch(
        f"/api/v1/endpoints/{endpoint_id}", json={"base_url": "http://127.0.0.1:9/v1"}
    )

    work(tool_api)

    run = tool_api["registry"].runs.get_by_id(run_id)
    assert run.status.value == "failed"
    assert run.error_type == "RegistrationMismatchError"
    assert tool_api["registry"].tool_cases.list_by_run_id(run_id) == []


# --- isolation -------------------------------------------------------------------


def test_api_and_worker_never_import_mcp():
    code = (
        "import sys\n"
        "import llm_benchmark.worker, llm_benchmark.api.app\n"
        "import llm_benchmark.tool_use.application\n"
        "import llm_benchmark.tool_use.run_resolution\n"
        "import llm_benchmark.tool_use.run_preflight\n"
        "import llm_benchmark.api.tool_run_routes\n"
        "loaded = [name for name in sys.modules if name == 'mcp'"
        " or name.startswith(('mcp.', 'llm_benchmark.mcp_integration'))]\n"
        "assert loaded == [], loaded\n"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


# --- read API: detail and trace ------------------------------------------------


def assert_no_location(text: str, context) -> None:
    assert "upload://" not in text
    assert "127.0.0.1:1234" not in text
    for root in (context["output_root"], context["storage_root"]):
        assert str(root) not in text
        assert root.as_posix() not in text
        assert json.dumps(str(root))[1:-1] not in text


def test_completed_tool_run_detail(tool_api):
    model_id, dataset_id = register(tool_api)
    run_id = submit(tool_api, model_id, dataset_id).json()["id"]
    work(tool_api)
    run_dir = Path(tool_api["registry"].runs.get_by_id(run_id).artifact_directory)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    response = tool_api["client"].get(f"/api/v1/runs/{run_id}")

    assert response.status_code == 200
    detail = response.json()
    assert detail["task_type"] == "tool_use"
    assert detail["status"] == "completed"
    assert detail["seed"] is None
    assert detail["summary_status"] == "available"
    assert detail["artifacts_status"] == "available"
    assert detail["environment"]["python_version"]
    summary = detail["summary"]
    assert summary["case_count"] == 5
    assert summary["synthetic"] is True
    assert summary["artifact_run_id"] == run_dir.name
    assert summary["tool_use_when_required"]["denominator"] == 3
    assert summary["tool_abstention_when_not_needed"]["denominator"] == 2
    assert {item["reason"] for item in summary["stop_reason_counts"]} >= {
        "final_response"
    }
    for item in summary["trajectory_error_counts"].values():
        assert item["denominator"] == 5
    # The demo provider reports no usage: sums stay null, never zero.
    assert summary["token_usage"]["input_tokens"] == {
        "observed_sum": None,
        "measured_turn_count": 0,
        "total_turn_count": manifest_turns(tool_api, run_id),
    }
    assert "score" not in json.dumps(summary)
    assert detail["config"] == {
        "schema_version": 1,
        "suite": None,
        "provider": "synthetic",
        "model": None,
        "max_wall_time_seconds": 60.0,
        "runtime": "local",
        "redacted_fields": [
            "suite_path",
            "output_dir",
            "model.base_url",
            "model.credential_env_var",
        ],
    }
    assert detail["identity"] == {
        "run_fingerprint": manifest["run_fingerprint"],
        "suite_hash": manifest["suite_hash"],
        "tool_catalog_hash": manifest["tool_catalog_hash"],
        "config_hash": manifest["config_hash"],
        "evaluator_version": "tool-trajectory-v1",
        "runtime_version": "local-tool-v1",
        "artifact_schema_version": 3,
        "runtime_metadata_hash": None,
        "suite": "example-tools-v2",
        "runtime_type": "local",
        "synthetic": True,
        "manifest_status": "completed",
        "trace_status": "complete",
        "artifact_run_id": run_dir.name,
    }
    assert_no_location(response.text, tool_api)


def manifest_turns(context, run_id: int) -> int:
    return sum(row.provider_turn_count for row in context["registry"].tool_cases.list_by_run_id(run_id))


def test_openai_compatible_detail_hides_the_endpoint_url(tool_api, monkeypatch):
    class Transport:
        def post_json(self, url, payload, timeout_seconds, headers=None):
            return {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "done"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 2},
            }

    real_provider = run_service.OpenAICompatibleProvider
    monkeypatch.setattr(
        run_service,
        "OpenAICompatibleProvider",
        lambda model: real_provider(model, transport=Transport()),
    )
    model_id, dataset_id = register(tool_api, provider_type="openai_compatible")
    run_id = submit(tool_api, model_id, dataset_id).json()["id"]
    work(tool_api)

    response = tool_api["client"].get(f"/api/v1/runs/{run_id}")

    detail = response.json()
    assert detail["summary"]["synthetic"] is False
    assert detail["summary"]["token_usage"]["input_tokens"]["observed_sum"] == 35
    model = detail["config"]["model"]
    assert model["endpoint_alias"] == "openai_compatible-endpoint"
    assert model["model_id"] == "test-model"
    assert model["temperature"] == 0
    assert model["max_output_tokens"] == 512
    assert model["timeout_seconds"] == 30
    assert "base_url" not in model
    assert "credential_env_var" not in model
    assert_no_location(response.text, tool_api)


def test_failed_tool_run_detail_has_no_summary_but_keeps_rows(tool_api):
    def failing_executor(config, *, suite=None, on_case_recorded=None, on_run_started=None):
        def record(row):
            on_case_recorded(row)
            if row["case_id"] == FIXTURE_ORDER[2]:
                raise RuntimeError("stop")

        return execute_tool_benchmark(
            config, suite=suite, on_case_recorded=record, on_run_started=on_run_started
        )

    model_id, dataset_id = register(tool_api)
    run_id = submit(tool_api, model_id, dataset_id).json()["id"]
    work(tool_api, tool_executor=failing_executor)
    client = tool_api["client"]

    detail = client.get(f"/api/v1/runs/{run_id}").json()
    assert detail["status"] == "failed"
    assert detail["summary_status"] == "absent"
    assert detail["summary"] is None
    assert detail["error_type"] == "RuntimeError"
    assert detail["artifacts_status"] == "available"
    assert detail["identity"]["manifest_status"] == "failed"
    assert detail["config"]["runtime"] == "local"
    rows = client.get(f"/api/v1/tool-runs/{run_id}/results").json()
    assert [row["case_id"] for row in rows] == FIXTURE_ORDER[:3]
    trace = client.get(f"/api/v1/runs/{run_id}/trace").json()
    assert trace["task_type"] == "tool_use"
    assert {event["sample_id"] for event in trace["events"]} <= set(FIXTURE_ORDER[:4])


def test_tool_run_trace_is_served_without_text(tool_api):
    model_id, dataset_id = register(tool_api)
    run_id = submit(tool_api, model_id, dataset_id).json()["id"]
    work(tool_api)
    client = tool_api["client"]

    response = client.get(f"/api/v1/runs/{run_id}/trace")

    assert response.status_code == 200
    body = response.json()
    assert body["task_type"] == "tool_use"
    assert body["schema_version"] == 2
    events = body["events"]
    assert body["total"] == len(events) > 0
    assert [event["sequence"] for event in events] == sorted(
        event["sequence"] for event in events
    )
    kinds = {event["event_type"] for event in events}
    assert kinds == {
        "scenario_started",
        "model_request",
        "model_response",
        "tool_call",
        "tool_result",
        "final_answer",
        "task_evaluation",
        "scenario_completed",
    }
    assert all(
        event["data"] == {} for event in events if event["event_type"] == "final_answer"
    )
    for case in suite_payload()["cases"]:
        assert case["user_text"] not in response.text
    assert "arguments\"" not in response.text
    assert_no_location(response.text, tool_api)

    filtered = client.get(
        f"/api/v1/runs/{run_id}/trace",
        params={"sample_id": "two-step", "limit": 2, "offset": 1},
    ).json()
    assert {event["sample_id"] for event in filtered["events"]} == {"two-step"}
    assert len(filtered["events"]) == 2
    assert filtered["total"] > 2


def test_queued_tool_run_detail_has_no_artifacts(tool_api):
    model_id, dataset_id = register(tool_api)
    run_id = submit(tool_api, model_id, dataset_id).json()["id"]

    detail = tool_api["client"].get(f"/api/v1/runs/{run_id}").json()

    assert detail["status"] == "queued"
    assert detail["summary_status"] == "absent"
    assert detail["artifacts_status"] == "absent"
    assert detail["identity"] is None
    assert detail["config"]["suite"] is None
    assert tool_api["client"].get(f"/api/v1/runs/{run_id}/trace").status_code == 404


def test_two_synthetic_tool_runs_are_compared(tool_api):
    model_id, dataset_id = register(tool_api)
    baseline = submit(tool_api, model_id, dataset_id).json()["id"]
    candidate = submit(
        tool_api, model_id, dataset_id, max_wall_time_seconds=30
    ).json()["id"]
    work(tool_api)
    work(tool_api)

    response = tool_api["client"].get(
        "/api/v1/runs/compare", params={"baseline": baseline, "candidate": candidate}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["task_type"] == "tool_use"
    assert body["incomparable_reasons"] == []
    assert body["comparable"] is True
    assert [item["field"] for item in body["varied_fields"]] == ["max_wall_time_seconds"]
    # suite_hash covers the wall-time budget written into each case policy;
    # with the same suite dataset that difference alone does not block.
    assert body["identity_differences"] == ["suite_hash", "config_hash"]
    cases = body["cases"]
    assert [pair["case_id"] for pair in cases["pairs"]] == sorted(FIXTURE_ORDER)
    # The scripted demo provider answers the same way every run.
    assert cases["divergent_case_count"] == 0
    assert cases["final_answer_match"]["delta"] == 0
    tokens = body["metrics"]["cost_and_speed"]["tokens"]["input_tokens"]
    assert tokens["delta_status"] == "value_missing"
    assert_no_location(response.text, tool_api)
