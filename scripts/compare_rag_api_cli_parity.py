"""Check that API/worker RAG runs reproduce their CLI counterparts.

Pairs come from the seed script's output (``scripts.seed_kelpline_api_runs``):
each API run is compared with the CLI run recorded for the same settings.
For every pair the report lists

- identity mismatches: manifest fields that must be equal because they
  define what was evaluated (``run_fingerprint`` and its inputs);
- case differences: per-query status, retrieval, raw response, parsed
  answer, evaluation and token counts;
- summary differences: every recorded metric, timings excluded;
- database mismatches: API result rows (``/rag-runs/{id}/results``) against
  the API run's own ``results.jsonl``.

Fields that are expected to differ (run IDs, timestamps, code provenance)
are reported separately and never count as a difference. Latency is
informational only. Nothing is retrieved or generated.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llm_benchmark.rag.comparison import compare_rag_outcomes
from llm_benchmark.rag.dataset import load_rag_dataset
from llm_benchmark.rag.identity import corpus_fingerprint, suite_fingerprint
from scripts.compare_rag_runs import load_run
from scripts.review_retrieval_run import read_json, write_review

# Inputs of run_fingerprint, the fingerprint itself, and fields that must agree
# for two runs of the same configuration on the same suite.
IDENTITY_FIELDS = (
    "run_fingerprint",
    "corpus_hash",
    "suite_hash",
    "retriever_profile_hash",
    "retriever_profile",
    "context_policy_version",
    "prompt_version",
    "generation_config_hash",
    "generation",
    "evaluation_config_hash",
    "evaluator_version",
    "suite_id",
    "scenario_ids",
    "k",
    "max_context_chars",
    "artifact_schema_version",
    "completed_case_count",
    "trace_status",
    "embedding_input_statistics",
    "embedding_load_policy",
)

# Expected to differ between any two runs; reported, never a difference.
EXPECTED_MANIFEST_DIFFERENCES = ("run_id", "started_at", "completed_at")
EXPECTED_ENVIRONMENT_DIFFERENCES = ("git_commit", "git_commit_source", "git_dirty")

CASE_FIELDS = (
    "status",
    "failure_code",
    "scenario_type",
    "retrieved_chunk_ids",
    "context_chunk_ids",
    "response.text",
    "response.finish_reason",
    "response.input_tokens",
    "response.output_tokens",
    "answer",
    "evaluation",
)

# API result row field -> results.jsonl field.
DB_FIELDS = {
    "status": "status",
    "failure_code": "failure_code",
    "scenario_type": "scenario_type",
    "retrieved_chunk_ids": "retrieved_chunk_ids",
    "context_chunk_ids": "context_chunk_ids",
    "raw_response": "response.text",
    "finish_reason": "response.finish_reason",
    "input_tokens": "response.input_tokens",
    "output_tokens": "response.output_tokens",
    "parsed_answer": "answer",
    "evaluation": "evaluation",
}

SUMMARY_IGNORED_KEYS = frozenset({"run_id"})


def _get(row: Mapping[str, Any], dotted: str) -> Any:
    value: Any = row
    for part in dotted.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    return value


def _without_timings(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _without_timings(item)
            for key, item in value.items()
            if key not in SUMMARY_IGNORED_KEYS and not str(key).endswith("_ms")
        }
    if isinstance(value, list):
        return [_without_timings(item) for item in value]
    return value


def _diff_mappings(left: Any, right: Any, prefix: str = "") -> list[dict[str, Any]]:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        differences = []
        for key in sorted(set(left) | set(right), key=str):
            differences.extend(
                _diff_mappings(left.get(key), right.get(key), f"{prefix}{key}.")
            )
        return differences
    if left != right:
        return [{"field": prefix.rstrip("."), "cli": left, "api": right}]
    return []


def _latency(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        field: sum(row.get(field) or 0.0 for row in rows)
        for field in ("retrieval_latency_ms", "generation_latency_ms")
    }


def compare_pair(
    *,
    dataset,
    cli_dir: Path,
    api_dir: Path,
    api_detail: Mapping[str, Any],
    api_result_rows: list[Mapping[str, Any]],
) -> dict[str, Any]:
    cli_manifest, cli_rows, cli_summary = load_run(cli_dir)
    api_manifest, api_rows, api_summary = load_run(api_dir)

    problems: list[str] = []
    for label, manifest in (("cli", cli_manifest), ("api", api_manifest)):
        if manifest.get("suite_hash") != suite_fingerprint(dataset.scenarios):
            problems.append(f"{label} suite_hash does not match the suite file")
        if manifest.get("corpus_hash") != corpus_fingerprint(dataset.chunks):
            problems.append(f"{label} corpus_hash does not match the suite file")

    identity_mismatches = [
        {"field": field, "cli": cli_manifest.get(field), "api": api_manifest.get(field)}
        for field in IDENTITY_FIELDS
        if cli_manifest.get(field) != api_manifest.get(field)
    ]

    cli_env = _read_environment(cli_dir)
    api_env = _read_environment(api_dir)
    expected_differences = {
        **{
            field: {"cli": cli_manifest.get(field), "api": api_manifest.get(field)}
            for field in EXPECTED_MANIFEST_DIFFERENCES
        },
        **{
            f"environment.{field}": {"cli": cli_env.get(field), "api": api_env.get(field)}
            for field in EXPECTED_ENVIRONMENT_DIFFERENCES
        },
    }
    warnings = []
    if cli_manifest.get("embedding_runtime") != api_manifest.get("embedding_runtime"):
        warnings.append(
            {
                "field": "embedding_runtime",
                "cli": cli_manifest.get("embedding_runtime"),
                "api": api_manifest.get("embedding_runtime"),
            }
        )

    # load_run guarantees both row lists follow their manifests' scenario_ids;
    # a differing order is already an identity mismatch.
    api_by_id = {row["query_id"]: row for row in api_rows}
    case_differences = []
    for cli_row in cli_rows:
        query_id = cli_row["query_id"]
        api_row = api_by_id.get(query_id)
        if api_row is None:
            case_differences.append({"query_id": query_id, "field": "missing_in_api"})
            continue
        for field in CASE_FIELDS:
            left, right = _get(cli_row, field), _get(api_row, field)
            if left != right:
                case_differences.append(
                    {"query_id": query_id, "field": field, "cli": left, "api": right}
                )

    summary_differences = _diff_mappings(
        _without_timings(cli_summary), _without_timings(api_summary)
    )

    db_mismatches = _compare_db_rows(api_result_rows, api_rows, dataset)
    detail_identity = api_detail.get("identity") or {}
    if api_detail.get("status") != "completed":
        db_mismatches.append({"field": "run.status", "api": api_detail.get("status")})
    for field, expected in (
        ("artifact_run_id", api_manifest.get("run_id")),
        ("run_fingerprint", api_manifest.get("run_fingerprint")),
    ):
        if detail_identity.get(field) != expected:
            db_mismatches.append(
                {"field": f"identity.{field}", "api": detail_identity.get(field), "artifact": expected}
            )

    outcomes = compare_rag_outcomes(cli_rows, api_rows, dataset.scenarios)
    parity = not (
        problems
        or identity_mismatches
        or case_differences
        or summary_differences
        or db_mismatches
    )
    return {
        "parity": parity,
        "cli_run_id": cli_manifest["run_id"],
        "api_artifact_run_id": api_manifest["run_id"],
        "api_run_id": api_detail.get("id"),
        "run_fingerprint": {
            "cli": cli_manifest.get("run_fingerprint"),
            "api": api_manifest.get("run_fingerprint"),
        },
        "suite_problems": problems,
        "identity_mismatches": identity_mismatches,
        "case_differences": case_differences,
        "summary_differences": summary_differences,
        "db_artifact_mismatches": db_mismatches,
        "expected_differences": expected_differences,
        "warnings": warnings,
        "latency_ms_informational": {"cli": _latency(cli_rows), "api": _latency(api_rows)},
        "outcomes": {
            key: outcomes[key]
            for key in (
                "answer_exact_match",
                "unanswerable_abstention",
                "status_transitions",
                "answer_changed",
                "context_changed",
            )
        },
    }


def _read_environment(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "environment.json"
    return read_json(path) if path.is_file() else {}


def _compare_db_rows(
    db_rows: list[Mapping[str, Any]], artifact_rows: list[dict[str, Any]], dataset
) -> list[dict[str, Any]]:
    mismatches: list[dict[str, Any]] = []
    db_ids = [row.get("query_id") for row in db_rows]
    artifact_ids = [row["query_id"] for row in artifact_rows]
    if sorted(db_ids) != sorted(artifact_ids) or len(db_ids) != len(set(db_ids)):
        return [{"field": "query_ids", "api": db_ids, "artifact": artifact_ids}]
    answerable = {s.query.query_id: s.answerable for s in dataset.scenarios}
    by_id = {row["query_id"]: row for row in artifact_rows}
    for db_row in db_rows:
        query_id = db_row["query_id"]
        artifact_row = by_id[query_id]
        for db_field, artifact_field in DB_FIELDS.items():
            if db_row.get(db_field) != _get(artifact_row, artifact_field):
                mismatches.append(
                    {
                        "query_id": query_id,
                        "field": db_field,
                        "api": db_row.get(db_field),
                        "artifact": _get(artifact_row, artifact_field),
                    }
                )
        if db_row.get("answerable") != answerable[query_id]:
            mismatches.append(
                {"query_id": query_id, "field": "answerable", "api": db_row.get("answerable")}
            )
    return mismatches


def compare_seeded_runs(
    *,
    seed_map: Mapping[str, Any],
    suite_path: Path,
    cli_root: Path,
    api_root: Path,
    fetch_json: Callable[[str], Any],
) -> dict[str, Any]:
    dataset = load_rag_dataset(suite_path)
    runs = seed_map.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("Seed map has no runs.")
    pairs = []
    for entry in runs:
        api_run_id = entry.get("api_run_id")
        artifact_run_id = entry.get("artifact_run_id")
        cli_run_id = entry.get("cli_run_id")
        if not all(isinstance(v, str) and v for v in (artifact_run_id, cli_run_id)) or not (
            isinstance(api_run_id, int)
        ):
            raise ValueError(f"Seed map entry {entry.get('label')!r} is incomplete.")
        detail = fetch_json(f"/api/v1/runs/{api_run_id}")
        rows = fetch_json(f"/api/v1/rag-runs/{api_run_id}/results")
        pair = compare_pair(
            dataset=dataset,
            cli_dir=cli_root / cli_run_id,
            api_dir=api_root / artifact_run_id,
            api_detail=detail,
            api_result_rows=rows,
        )
        pairs.append({"label": entry.get("label"), **pair})
    return {
        "schema_version": 1,
        "suite_id": dataset.suite_id,
        "lm_studio": seed_map.get("lm_studio"),
        "parity": all(pair["parity"] for pair in pairs),
        "pairs": pairs,
        "validation": "recorded_artifacts_and_api",
        "note": (
            "Identity mismatches mean different settings; with equal identity, "
            "case differences reflect generation nondeterminism or endpoint changes."
        ),
    }


def default_output_path() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(f"outputs/api/kelpline_parity_{stamp}.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--map", type=Path, default=Path("outputs/api/kelpline_seed_runs.json"))
    parser.add_argument(
        "--suite", type=Path, default=Path("examples/rag/kelpline_docs_scenarios.json")
    )
    parser.add_argument("--cli-root", type=Path, default=Path("outputs/rag"))
    parser.add_argument("--api-root", type=Path, default=Path("outputs/api/rag"))
    parser.add_argument("--api-base", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output or default_output_path()

    import httpx

    try:
        seed_map = read_json(args.map)
        with httpx.Client(base_url=args.api_base, timeout=30.0) as client:

            def fetch_json(path: str) -> Any:
                response = client.get(path)
                response.raise_for_status()
                return response.json()

            report = compare_seeded_runs(
                seed_map=seed_map,
                suite_path=args.suite,
                cli_root=args.cli_root,
                api_root=args.api_root,
                fetch_json=fetch_json,
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        write_review(output, report)
    except (OSError, ValueError, httpx.HTTPError) as error:
        print(f"Parity check failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 2

    print(
        json.dumps(
            {
                "output_path": str(output.resolve()),
                "parity": report["parity"],
                "pairs": [
                    {
                        "label": pair["label"],
                        "parity": pair["parity"],
                        "identity_mismatches": len(pair["identity_mismatches"]),
                        "case_differences": len(pair["case_differences"]),
                        "summary_differences": len(pair["summary_differences"]),
                        "db_artifact_mismatches": len(pair["db_artifact_mismatches"]),
                    }
                    for pair in report["pairs"]
                ],
            },
            indent=2,
        )
    )
    return 0 if report["parity"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
