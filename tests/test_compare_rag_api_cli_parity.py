"""Parity checks between a CLI RAG run and an API run of the same settings."""

import json
from pathlib import Path

import pytest
import yaml

from llm_benchmark.rag.dataset import load_rag_dataset
from llm_benchmark.rag.run_config import load_rag_run_config
from llm_benchmark.rag.run_service import run_rag_benchmark
from scripts import compare_rag_api_cli_parity as parity_module
from scripts.compare_rag_api_cli_parity import compare_seeded_runs, main

ROOT = Path(__file__).parents[1]
SMOKE = ROOT / "examples/rag/policy_qa_smoke.json"


def _make_run(tmp_path: Path, output: str) -> Path:
    suite = tmp_path / "suite.json"
    if not suite.exists():
        suite.write_bytes(SMOKE.read_bytes())
    payload = {
        "schema_version": 1,
        "suite_path": "suite.json",
        "retriever": "bm25",
        "k": 2,
        "max_context_chars": 2000,
        "provider": "synthetic",
        "output_dir": output,
    }
    config = tmp_path / f"{output}.yaml"
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    run_dir, _ = run_rag_benchmark(load_rag_run_config(config))
    return run_dir


def _db_rows(run_dir: Path, suite: Path) -> list[dict]:
    answerable = {
        s.query.query_id: s.answerable for s in load_rag_dataset(suite).scenarios
    }
    rows = []
    for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        response = row.get("response") or {}
        rows.append(
            {
                "query_id": row["query_id"],
                "answerable": answerable[row["query_id"]],
                "scenario_type": row.get("scenario_type"),
                "status": row["status"],
                "failure_code": row.get("failure_code"),
                "retrieved_chunk_ids": row["retrieved_chunk_ids"],
                "context_chunk_ids": row["context_chunk_ids"],
                "raw_response": response.get("text"),
                "finish_reason": response.get("finish_reason"),
                "parsed_answer": row.get("answer"),
                "evaluation": row.get("evaluation"),
                "input_tokens": response.get("input_tokens"),
                "output_tokens": response.get("output_tokens"),
            }
        )
    return rows


@pytest.fixture
def pair(tmp_path):
    cli_dir = _make_run(tmp_path, "cli")
    api_dir = _make_run(tmp_path, "api")
    suite = tmp_path / "suite.json"
    manifest = json.loads((api_dir / "manifest.json").read_text(encoding="utf-8"))
    responses = {
        "/api/v1/runs/7": {
            "id": 7,
            "status": "completed",
            "identity": {
                "artifact_run_id": api_dir.name,
                "run_fingerprint": manifest["run_fingerprint"],
            },
        },
        "/api/v1/rag-runs/7/results": _db_rows(api_dir, suite),
    }
    seed_map = {
        "runs": [
            {
                "label": "bm25",
                "api_run_id": 7,
                "artifact_run_id": api_dir.name,
                "cli_run_id": cli_dir.name,
            }
        ]
    }

    def compare():
        return compare_seeded_runs(
            seed_map=seed_map,
            suite_path=suite,
            cli_root=cli_dir.parent,
            api_root=api_dir.parent,
            fetch_json=responses.__getitem__,
        )

    return {"cli": cli_dir, "api": api_dir, "responses": responses, "compare": compare}


def _rewrite_jsonl(path: Path, change) -> None:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    change(rows)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_identical_runs_have_parity(pair):
    report = pair["compare"]()
    result = report["pairs"][0]

    assert report["parity"] is True
    assert result["identity_mismatches"] == []
    assert result["case_differences"] == []
    assert result["summary_differences"] == []
    assert result["db_artifact_mismatches"] == []
    assert result["run_fingerprint"]["cli"] == result["run_fingerprint"]["api"]
    assert result["expected_differences"]["run_id"]["cli"] != (
        result["expected_differences"]["run_id"]["api"]
    )


def test_changed_response_and_generation_hash_are_reported(pair):
    def change_text(rows):
        rows[0]["response"]["text"] = "different text"
        rows[0]["response"]["output_tokens"] = 999

    _rewrite_jsonl(pair["api"] / "results.jsonl", change_text)
    manifest_path = pair["api"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["generation_config_hash"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = pair["compare"]()["pairs"][0]

    assert result["parity"] is False
    assert {item["field"] for item in result["identity_mismatches"]} == {
        "generation_config_hash"
    }
    assert {item["field"] for item in result["case_differences"]} == {
        "response.text",
        "response.output_tokens",
    }
    # The DB rows still hold what was persisted, so they now differ from the file.
    assert {item["field"] for item in result["db_artifact_mismatches"]} == {
        "raw_response",
        "output_tokens",
    }


def test_db_rows_that_differ_from_artifacts_are_reported(pair):
    rows = pair["responses"]["/api/v1/rag-runs/7/results"]
    rows[0]["evaluation"] = {"tampered": True}
    pair["responses"]["/api/v1/runs/7"]["status"] = "failed"

    result = pair["compare"]()["pairs"][0]

    assert result["parity"] is False
    assert result["case_differences"] == []
    fields = {item["field"] for item in result["db_artifact_mismatches"]}
    assert fields == {"evaluation", "run.status"}


def test_summary_timings_are_ignored_but_metrics_are_not(pair):
    summary_path = pair["api"] / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["wall_time_ms"] = summary.get("wall_time_ms", 0) + 1000
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    assert pair["compare"]()["parity"] is True

    summary["answer_exact_match"]["numerator"] += 1
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    differences = pair["compare"]()["pairs"][0]["summary_differences"]
    assert [item["field"] for item in differences] == ["answer_exact_match.numerator"]


def test_main_refuses_existing_output(tmp_path, capsys, monkeypatch):
    output = tmp_path / "report.json"
    output.write_text("{}", encoding="utf-8")
    seed_map = tmp_path / "map.json"
    seed_map.write_text(json.dumps({"runs": []}), encoding="utf-8")
    monkeypatch.setattr(
        parity_module,
        "compare_seeded_runs",
        lambda **_: {"parity": True, "pairs": []},
    )

    code = main(["--map", str(seed_map), "--suite", str(SMOKE), "--output", str(output)])

    assert code == 2
    assert output.read_text(encoding="utf-8") == "{}"
    assert "Parity check failed" in capsys.readouterr().err
