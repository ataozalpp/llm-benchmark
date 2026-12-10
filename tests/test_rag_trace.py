"""RAG trace.jsonl: event order, gold safety, latency reuse and best-effort writes."""

import json
from pathlib import Path

import pytest
import yaml

from llm_benchmark.rag import case as rag_case
from llm_benchmark.rag import run_service
from llm_benchmark.rag import suite as rag_suite
from llm_benchmark.rag.artifacts import RagArtifactWriter
from llm_benchmark.rag.models import RagScenario
from llm_benchmark.rag.providers import RagGenerationResponse, RagProviderError
from llm_benchmark.rag.run_config import load_rag_run_config
from llm_benchmark.rag.suite import run_rag_suite
from llm_benchmark.retrieval.models import Chunk, RankedRetrieval, RetrievalQuery
from llm_benchmark.trace_storage import JsonlTraceWriter

EXAMPLE = Path(__file__).parents[1] / "examples/rag/policy_qa_smoke.json"
SCENARIO_IDS = ["q-refund", "q-shipping", "q-warranty", "q-password", "q-gift-card"]
MODEL = {
    "provider": "openai_compatible",
    "endpoint_alias": "local",
    "model_id": "test-model",
    "base_url": "http://127.0.0.1:1234/v1",
    "temperature": 0,
    "max_output_tokens": 128,
    "timeout_seconds": 5,
}
COMPLETED_ORDER = [
    "scenario_started",
    "retrieval_query",
    "retrieval_result",
    "model_request",
    "model_response",
    "final_answer",
    "task_evaluation",
    "scenario_completed",
]


def write_config(tmp_path: Path, *, suite_bytes: bytes | None = None, **overrides):
    tmp_path.mkdir(parents=True, exist_ok=True)
    suite = suite_bytes if suite_bytes is not None else EXAMPLE.read_bytes()
    (tmp_path / "suite.json").write_bytes(suite)
    payload = {
        "schema_version": 1,
        "suite_path": "suite.json",
        "retriever": "bm25",
        "k": 2,
        "max_context_chars": 2000,
        "provider": "synthetic",
        "output_dir": "runs",
    }
    payload.update(overrides)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def run(tmp_path: Path, transport=None, **overrides):
    loaded = load_rag_run_config(write_config(tmp_path, **overrides))
    return run_service.run_rag_benchmark(loaded, transport=transport)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def events_by_query(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["sample_id"], []).append(row)
    return grouped


def chat_response(content, *, finish_reason="stop"):
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


ABSTAIN = json.dumps({"answer": "", "citations": [], "abstained": True})


class FakeTransport:
    def __init__(self, outputs=None):
        self.outputs = outputs or {}

    def post_json(self, url, payload, timeout_seconds, headers=None):
        question = json.loads(payload["messages"][-1]["content"])["question"]
        output = self.outputs.get(question, chat_response(ABSTAIN))
        if isinstance(output, Exception):
            raise output
        return output


# --- Event order and envelope ----------------------------------------------


def test_synthetic_run_writes_ordered_v2_trace(tmp_path):
    run_dir, _ = run(tmp_path)
    rows = read_jsonl(run_dir / "trace.jsonl")
    manifest = read_json(run_dir / "manifest.json")

    assert manifest["trace_status"] == "complete"
    assert [row["sequence"] for row in rows] == list(range(1, len(rows) + 1))
    assert all(row["schema_version"] == 2 for row in rows)
    assert all(row["run_id"] == run_dir.name for row in rows)
    assert all(row["model"] is None for row in rows)
    grouped = events_by_query(rows)
    assert list(grouped) == SCENARIO_IDS
    for events in grouped.values():
        assert [e["event_type"] for e in events] == COMPLETED_ORDER
        assert events[0]["elapsed_ms"] == 0.0
        assert all(e["elapsed_ms"] >= 0 for e in events)


def test_trace_payloads_carry_counts_not_content(tmp_path):
    run_dir, _ = run(tmp_path)
    refund = events_by_query(read_jsonl(run_dir / "trace.jsonl"))["q-refund"]
    by_type = {e["event_type"]: e["data"] for e in refund}
    row = read_jsonl(run_dir / "results.jsonl")[0]

    assert by_type["scenario_started"] == {"provider": "synthetic", "task_type": "rag"}
    assert by_type["retrieval_query"] == {"requested_k": 2}
    assert by_type["retrieval_result"]["retrieved_chunk_count"] == len(
        row["retrieved_chunk_ids"]
    )
    assert by_type["model_request"]["context_chunk_count"] == len(
        row["context_chunk_ids"]
    )
    assert by_type["model_request"]["context_char_count"] > 0
    assert by_type["model_response"]["request_status"] == "succeeded"
    assert by_type["model_response"]["finish_reason"] == "stop"
    assert by_type["final_answer"] == {
        "parse_status": "parsed",
        "citation_count": len(row["answer"]["citations"]),
        "abstained": row["answer"]["abstained"],
    }
    assert by_type["task_evaluation"] == {
        "evaluation_status": "evaluated",
        "answer_exact_match": row["evaluation"]["answer_exact_match"],
    }
    assert "is_correct" not in by_type["task_evaluation"]
    assert by_type["scenario_completed"] == {"stop_reason": "completed"}


def test_openai_compatible_trace_records_model_id(tmp_path):
    run_dir, _ = run(tmp_path, FakeTransport(), provider="openai_compatible", model=MODEL)
    rows = read_jsonl(run_dir / "trace.jsonl")

    assert {row["model"] for row in rows} == {"test-model"}
    assert {
        row["data"]["provider"]
        for row in rows
        if row["event_type"] in {"scenario_started", "model_request"}
    } == {"openai_compatible"}


def test_case_failures_produce_distinct_event_sequences(tmp_path):
    transport = FakeTransport(
        {
            "How long is the refund period?": OSError("connection refused"),
            "How long does standard shipping take?": chat_response("not json"),
            "How long is the electronics warranty?": chat_response(
                "", finish_reason="length"
            ),
        }
    )
    run_dir, _ = run(tmp_path, transport, provider="openai_compatible", model=MODEL)
    grouped = events_by_query(read_jsonl(run_dir / "trace.jsonl"))
    results = {r["query_id"]: r for r in read_jsonl(run_dir / "results.jsonl")}

    refund = grouped["q-refund"]
    assert [e["event_type"] for e in refund] == [
        "scenario_started",
        "retrieval_query",
        "retrieval_result",
        "model_request",
        "model_response",
        "error",
        "task_evaluation",
        "scenario_completed",
    ]
    assert refund[4]["data"]["request_status"] == "failed"
    assert refund[4]["data"]["latency_ms"] == results["q-refund"]["generation_latency_ms"]
    assert refund[5]["data"] == {"stage": "generation", "error_type": "provider_failed"}
    assert refund[6]["data"] == {
        "evaluation_status": "not_evaluated",
        "answer_exact_match": None,
    }
    assert refund[7]["data"] == {"stop_reason": "provider_failed"}

    shipping = grouped["q-shipping"]
    assert [e["event_type"] for e in shipping] == COMPLETED_ORDER
    final = next(e for e in shipping if e["event_type"] == "final_answer")
    assert final["data"] == {
        "parse_status": results["q-shipping"]["failure_code"],
        "citation_count": None,
        "abstained": None,
    }
    assert shipping[-1]["data"] == {"stop_reason": "invalid_response"}

    warranty = grouped["q-warranty"]
    assert "final_answer" not in [e["event_type"] for e in warranty]
    response = next(e for e in warranty if e["event_type"] == "model_response")
    assert response["data"]["finish_reason"] == "length"
    assert warranty[-1]["data"] == {"stop_reason": "incomplete_response"}

    trace_text = (run_dir / "trace.jsonl").read_text(encoding="utf-8")
    assert "connection refused" not in trace_text
    assert "not json" not in trace_text


# --- Gold safety -------------------------------------------------------------

GOLD_ANSWER = "goldanswersentinel"
GOLD_EVIDENCE = "gold-evidence-sentinel"
QUERY_TEXT = "querytextsentinel"
CONTEXT_TEXT = "contexttextsentinel"
UNANSWERABLE_QUERY = "unanswerablequerysentinel"


def sentinel_suite() -> bytes:
    suite = {
        "schema_version": 1,
        "suite_id": "gold-sentinel-suite",
        "chunks": [
            {
                "chunk_id": GOLD_EVIDENCE,
                "document_id": "policy",
                "text": f"The refund period is {GOLD_ANSWER} days {CONTEXT_TEXT}.",
            },
            # Distractors keep BM25 IDF positive for the gold chunk's terms.
            {
                "chunk_id": "shipping",
                "document_id": "policy",
                "text": "Standard shipping takes 5 business days.",
            },
            {
                "chunk_id": "warranty",
                "document_id": "guide",
                "text": "Electronics carry a 2 year warranty.",
            },
            {
                "chunk_id": "password",
                "document_id": "guide",
                "text": "Passwords can be reset from the account settings page.",
            },
            {
                "chunk_id": "history",
                "document_id": "policy",
                "text": "The store policy was last revised in 2024.",
            },
        ],
        "scenarios": [
            {
                "query_id": "q-refund",
                "text": f"{QUERY_TEXT} How long is the refund period?",
                "reference_answers": [f"{GOLD_ANSWER} days"],
                "relevant_chunk_ids": [GOLD_EVIDENCE],
                "scenario_type": "single_hop",
            },
            {
                "query_id": "q-gift",
                "text": f"{UNANSWERABLE_QUERY} Can gift cards be exchanged?",
                "answerable": False,
                "scenario_type": "unanswerable_out_of_scope",
            },
        ],
    }
    return json.dumps(suite).encode("utf-8")


def test_gold_and_text_never_reach_the_trace(tmp_path):
    run_dir, _ = run(tmp_path, suite_bytes=sentinel_suite())
    trace_text = (run_dir / "trace.jsonl").read_text(encoding="utf-8")
    results_text = (run_dir / "results.jsonl").read_text(encoding="utf-8")

    # The sentinels do flow through the pipeline: the synthetic answer quotes
    # the gold chunk and cites the gold evidence ID in results.jsonl.
    assert GOLD_ANSWER in results_text
    assert GOLD_EVIDENCE in results_text
    # Scenario types are written to results rows only.
    assert '"scenario_type": "single_hop"' in results_text
    assert '"scenario_type": "unanswerable_out_of_scope"' in results_text
    for sentinel in (GOLD_ANSWER, GOLD_EVIDENCE, QUERY_TEXT, CONTEXT_TEXT, UNANSWERABLE_QUERY):
        assert sentinel not in trace_text
    for forbidden in (
        "reference_answers",
        "relevant_chunk_ids",
        "answerable",
        "citations",
        "scenario_type",
        "single_hop",
        "unanswerable_out_of_scope",
    ):
        assert forbidden not in trace_text


# --- Latency: measured once, reused ----------------------------------------


@pytest.mark.parametrize("provider", ["synthetic", "openai_compatible"])
def test_trace_latency_equals_results_latency(tmp_path, provider):
    overrides = {"provider": provider}
    transport = None
    if provider == "openai_compatible":
        overrides["model"] = MODEL
        transport = FakeTransport()
    run_dir, _ = run(tmp_path, transport, **overrides)
    grouped = events_by_query(read_jsonl(run_dir / "trace.jsonl"))

    for row in read_jsonl(run_dir / "results.jsonl"):
        events = {e["event_type"]: e["data"] for e in grouped[row["query_id"]]}
        assert events["retrieval_result"]["latency_ms"] == row["retrieval_latency_ms"]
        assert events["model_response"]["latency_ms"] == row["generation_latency_ms"]


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _interval_inputs():
    chunk = Chunk(chunk_id="c1", document_id="d", text="Refunds take 30 days.")
    scenario = RagScenario(
        query=RetrievalQuery(query_id="q1", text="refund period"),
        reference_answers=("30 days",),
        relevant_chunk_ids=frozenset({"c1"}),
    )
    return chunk, scenario


def _advance_around(monkeypatch, clock: _Clock, module, name: str, seconds: float):
    original = getattr(module, name)

    def wrapped(*args, **kwargs):
        clock.now += seconds
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, wrapped)


def test_latency_wraps_only_retrieve_and_generate(monkeypatch):
    clock = _Clock()
    chunk, scenario = _interval_inputs()
    # Time spent outside the two measured calls must not be counted.
    _advance_around(monkeypatch, clock, rag_suite, "build_context", 100.0)
    _advance_around(monkeypatch, clock, rag_case, "parse_rag_answer", 100.0)
    _advance_around(monkeypatch, clock, rag_case, "evaluate_rag_answer", 100.0)

    class Retriever:
        def retrieve(self, query, *, top_k):
            clock.now += 3.0
            return RankedRetrieval(query_id=query.query_id, chunk_ids=("c1",))

    class Provider:
        def generate(self, request):
            clock.now += 5.0
            return RagGenerationResponse(
                text=json.dumps(
                    {"answer": "30 days", "citations": ["c1"], "abstained": False}
                ),
                finish_reason="stop",
            )

    events = []
    result = run_rag_suite(
        chunks=(chunk,),
        scenarios=(scenario,),
        retriever=Retriever(),
        provider=Provider(),
        k=1,
        max_context_chars=2000,
        on_trace_event=lambda event_type, query_id, payload: events.append(
            (event_type.value, payload)
        ),
        clock=clock,
    )

    (case,) = result.cases
    assert case.result.status == "completed"
    assert case.retrieval_latency_ms == 3000.0
    assert case.generation_latency_ms == 5000.0
    payloads = dict(events)
    assert payloads["retrieval_result"].latency_ms == 3000.0
    assert payloads["model_response"].latency_ms == 5000.0


def test_generation_latency_is_kept_for_provider_failures():
    clock = _Clock()
    chunk, scenario = _interval_inputs()

    class Retriever:
        def retrieve(self, query, *, top_k):
            return RankedRetrieval(query_id=query.query_id, chunk_ids=("c1",))

    class Provider:
        def generate(self, request):
            clock.now += 2.0
            raise RagProviderError("unavailable")

    result = run_rag_suite(
        chunks=(chunk,),
        scenarios=(scenario,),
        retriever=Retriever(),
        provider=Provider(),
        k=1,
        max_context_chars=2000,
        clock=clock,
    )

    (case,) = result.cases
    assert case.result.status == "provider_failed"
    assert case.generation_latency_ms == 2000.0


def test_suite_rejects_non_callable_trace_callback():
    chunk, scenario = _interval_inputs()

    with pytest.raises(TypeError, match="on_trace_event"):
        run_rag_suite(
            chunks=(chunk,),
            scenarios=(scenario,),
            retriever=object(),
            provider=object(),
            k=1,
            max_context_chars=2000,
            on_trace_event="not callable",
        )


# --- Best-effort persistence -------------------------------------------------


def _capture_manifests(monkeypatch) -> list[dict]:
    original = RagArtifactWriter.write_json
    manifests: list[dict] = []

    def capture(self, name, value):
        if name == "manifest.json":
            manifests.append(json.loads(json.dumps(value)))
        original(self, name, value)

    monkeypatch.setattr(RagArtifactWriter, "write_json", capture)
    return manifests


def test_trace_status_is_null_until_the_terminal_manifest(tmp_path, monkeypatch):
    manifests = _capture_manifests(monkeypatch)

    run(tmp_path)

    assert len(manifests) >= 2
    assert all(m["status"] == "running" for m in manifests[:-1])
    assert all(m["trace_status"] is None for m in manifests[:-1])
    assert manifests[-1]["status"] == "completed"
    assert manifests[-1]["trace_status"] == "complete"


def test_failed_terminal_manifest_records_incomplete_trace(tmp_path, monkeypatch):
    manifests = _capture_manifests(monkeypatch)

    def fail_trace(self, event):
        raise OSError("trace disk full")

    def fail_result(self, value):
        raise OSError("disk full")

    monkeypatch.setattr(JsonlTraceWriter, "append", fail_trace)
    monkeypatch.setattr(RagArtifactWriter, "append_result", fail_result)
    with pytest.raises(RuntimeError):
        run(tmp_path)

    assert manifests[0]["trace_status"] is None
    assert manifests[-1]["status"] == "failed"
    assert manifests[-1]["trace_status"] == "incomplete"


def test_trace_write_failure_does_not_break_the_run(tmp_path, monkeypatch):
    original = JsonlTraceWriter.append
    calls = []

    def fail_third(self, event):
        calls.append(event.sequence)
        if len(calls) == 3:
            raise OSError("trace disk full")
        original(self, event)

    monkeypatch.setattr(JsonlTraceWriter, "append", fail_third)
    run_dir, summary = run(tmp_path)

    manifest = read_json(run_dir / "manifest.json")
    assert manifest["status"] == "completed"
    assert manifest["trace_status"] == "incomplete"
    assert len(read_jsonl(run_dir / "results.jsonl")) == 5
    assert summary["case_count"] == 5
    assert len(read_jsonl(run_dir / "trace.jsonl")) == 2


def test_failed_run_records_trace_status_and_stops_before_completion(
    tmp_path, monkeypatch
):
    def fail(self, value):
        raise OSError("disk full")

    monkeypatch.setattr(RagArtifactWriter, "append_result", fail)
    with pytest.raises(RuntimeError):
        run(tmp_path)

    (run_dir,) = (tmp_path / "runs").iterdir()
    manifest = read_json(run_dir / "manifest.json")
    rows = read_jsonl(run_dir / "trace.jsonl")
    assert manifest["status"] == "failed"
    assert manifest["trace_status"] == "complete"
    # scenario_completed is emitted only after the result row is persisted.
    assert [row["event_type"] for row in rows][-1] == "task_evaluation"
    assert "scenario_completed" not in {row["event_type"] for row in rows}
