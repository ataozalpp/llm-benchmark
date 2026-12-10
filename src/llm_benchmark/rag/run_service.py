"""Run RAG benchmarks with content identity, timings and local artifacts."""

import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ..providers import JsonTransport
from ..reproducibility import environment_snapshot
from ..retrieval.embedding_runtime import collect_embedding_runtime
from ..retrieval.factory import build_retriever
from ..retrieval.run_config import build_retrieval_profile
from ..trace import TraceEventType, TraceFamily, TracePayload
from ..trace_storage import JsonlTraceRecorder
from .answer_schema import ANSWER_SCHEMA_VERSION
from .artifacts import RagArtifactWriter, serialize_rag_case
from .dataset import load_rag_dataset
from .demo_provider import SyntheticRagProvider
from .identity import build_rag_run_identity
from .openai_compatible import OpenAICompatibleRagProvider
from .reporting import summarize_rag
from .run_config import LoadedRagRunConfig
from .suite import run_rag_suite

# Version 2: results rows carry scenario_type and the summary adds
# by_scenario_type. Neither is part of the run identity.
ARTIFACT_SCHEMA_VERSION = 2


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _build_provider(loaded: LoadedRagRunConfig, transport: JsonTransport | None):
    config = loaded.config
    if config.provider == "synthetic":
        return SyntheticRagProvider(), {"provider": "synthetic"}

    model = config.model
    if model is None:
        raise ValueError("Model settings are missing.")

    provider = OpenAICompatibleRagProvider(
        base_url=model.base_url,
        model_id=model.model_id,
        timeout_seconds=model.timeout_seconds,
        max_tokens=model.max_output_tokens,
        transport=transport,
        prompt_version=config.prompt_version,
        structured_output=config.structured_output,
    )
    generation = {
        "provider": "openai_compatible",
        "endpoint_alias": model.endpoint_alias,
        "model_id": model.model_id,
        "temperature": 0.0,
        "max_tokens": model.max_output_tokens,
    }
    # Added only when enabled so unconstrained runs keep their earlier
    # generation_config_hash.
    if config.structured_output != "none":
        generation["structured_output"] = config.structured_output
        generation["answer_schema_version"] = ANSWER_SCHEMA_VERSION
    return provider, generation


@dataclass(frozen=True)
class RagPipelineExecution:
    """A completed run: artifact directory, final manifest, summary and rows."""

    run_dir: Path
    manifest: dict[str, object]
    summary: dict[str, object]
    rows: tuple[dict[str, object], ...]


def run_rag_benchmark(
    loaded: LoadedRagRunConfig,
    *,
    transport: JsonTransport | None = None,
) -> tuple[Path, dict[str, object]]:
    """Preserve the CLI-facing contract."""
    execution = execute_rag_benchmark(loaded, transport=transport)
    return execution.run_dir, execution.summary


def execute_rag_benchmark(
    loaded: LoadedRagRunConfig,
    *,
    transport: JsonTransport | None = None,
) -> RagPipelineExecution:
    started = time.perf_counter()
    config = loaded.config
    dataset = load_rag_dataset(loaded.suite_path)

    profile = build_retrieval_profile(
        retriever=config.retriever,
        embedding=config.embedding,
        hybrid=config.hybrid,
    )
    local_files_only = (
        config.embedding.local_files_only if config.embedding is not None else True
    )
    provider, generation = _build_provider(loaded, transport)

    identity = build_rag_run_identity(
        chunks=dataset.chunks,
        scenarios=dataset.scenarios,
        retriever_profile=asdict(profile),
        k=config.k,
        max_context_chars=config.max_context_chars,
        generation=generation,
        prompt_version=config.prompt_version,
    )

    run_id = uuid4().hex
    manifest = {
        **identity,
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "run_id": run_id,
        "suite_id": dataset.suite_id,
        "retriever_profile": asdict(profile),
        "generation": generation,
        "python_version": platform.python_version(),
        "k": config.k,
        "max_context_chars": config.max_context_chars,
        "scenario_ids": [item.query.query_id for item in dataset.scenarios],
        "started_at": _now(),
        "status": "running",
        "completed_case_count": 0,
        # Set only on the terminal manifest (completed/failed): a crashed run
        # must not look like it has a complete trace.
        "trace_status": None,
    }
    writer = None
    trace: JsonlTraceRecorder | None = None
    embedder = None
    rows: list[dict[str, object]] = []
    # Labels are attached to result rows here only; generation requests and
    # trace payloads are built without them.
    scenario_types = {
        item.query.query_id: item.scenario_type for item in dataset.scenarios
    }
    trace_model = config.model.model_id if config.model is not None else None

    def update_embedding_statistics():
        if embedder is not None:
            manifest["embedding_input_statistics"] = embedder.input_statistics()

    def record_embedder(loaded_embedder):
        nonlocal embedder
        embedder = loaded_embedder
        manifest["embedding_runtime"] = collect_embedding_runtime(embedder.model)
        manifest["embedding_load_policy"] = {"local_files_only": local_files_only}
        update_embedding_statistics()
        writer.write_json("manifest.json", manifest)

    def save_case(case):
        row = serialize_rag_case(
            case,
            run_id=run_id,
            scenario_type=scenario_types[case.result.query_id],
            retrieval_latency_ms=case.retrieval_latency_ms,
            generation_latency_ms=case.generation_latency_ms,
        )
        writer.append_result(row)
        rows.append(row)
        manifest["completed_case_count"] += 1
        completed = manifest["completed_case_count"]
        total = len(dataset.scenarios)

        if completed % 10 == 0 or completed == total:
            print(
                f"[rag] Completed {completed}/{total} queries",
                file=sys.stderr,
                flush=True,
            )

    def record_trace(
        event_type: TraceEventType, query_id: str, payload: TracePayload
    ) -> None:
        trace.record(
            event_type,
            run_id=run_id,
            sample_id=query_id,
            model=trace_model,
            data=payload,
        )

    def finalize_trace_status() -> None:
        # Persistence of the recorded events, not completion of the run; called
        # only when the manifest reaches a terminal status.
        complete = trace is not None and trace.complete
        manifest["trace_status"] = "complete" if complete else "incomplete"

    def mark_failed(error_code: str) -> None:
        if writer is None:
            return
        manifest.update(status="failed", completed_at=_now(), error_code=error_code)
        finalize_trace_status()
        try:
            update_embedding_statistics()
            writer.write_json("manifest.json", manifest)
        except OSError:
            pass  # Best effort only when storage itself has failed.

    try:
        writer = RagArtifactWriter(loaded.output_dir / run_id)
        # Provenance only; never part of the run identity.
        writer.write_json("environment.json", environment_snapshot())
        trace = JsonlTraceRecorder(
            writer.directory / "trace.jsonl", family=TraceFamily.RAG
        )
        writer.write_json("manifest.json", manifest)

        built = build_retriever(
            profile,
            dataset.chunks,
            local_files_only=local_files_only,
            on_embedder_loaded=record_embedder,
        )
        update_embedding_statistics()
        writer.write_json("manifest.json", manifest)

        # Retrieval and generation latency are measured once, inside the suite.
        result = run_rag_suite(
            chunks=dataset.chunks,
            scenarios=dataset.scenarios,
            retriever=built.retriever,
            provider=provider,
            k=config.k,
            max_context_chars=config.max_context_chars,
            on_case_completed=save_case,
            on_trace_event=record_trace,
            provider_label=config.provider,
        )
        summary = {
            **summarize_rag(scenarios=dataset.scenarios, cases=result.cases),
            "run_id": run_id,
            "model_load_ms": built.model_load_ms,
            "index_build_ms": built.index_build_ms,
            "retrieval_total_ms": sum(
                case.retrieval_latency_ms or 0.0 for case in result.cases
            ),
            "generation_total_ms": sum(
                case.generation_latency_ms or 0.0 for case in result.cases
            ),
            "wall_time_ms": (time.perf_counter() - started) * 1000,
        }
        writer.write_json("summary.json", summary)
        update_embedding_statistics()
        manifest.update(status="completed", completed_at=_now())
        finalize_trace_status()
        writer.write_json("manifest.json", manifest)
        return RagPipelineExecution(
            run_dir=writer.directory,
            manifest=dict(manifest),
            summary=summary,
            rows=tuple(rows),
        )
    except KeyboardInterrupt:
        mark_failed("rag_run_interrupted")
        raise
    except Exception:
        mark_failed("rag_run_failed")
        raise RuntimeError(f"RAG run failed; run ID: {run_id}.") from None
