import json
from dataclasses import replace
from pathlib import Path

import pytest

from llm_benchmark.trace import (
    InMemoryTraceRecorder,
    RetrievalQuery,
    RetrievalResult,
    ScenarioStarted,
    TraceError,
    TraceEventType,
    TraceFamily,
)
from llm_benchmark.trace_storage import JsonlTraceRecorder, JsonlTraceWriter


def test_writer_creates_empty_trace(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"

    JsonlTraceWriter(path)

    assert path.read_text(encoding="utf-8") == ""


def test_writer_refuses_to_overwrite_existing_trace(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    path.write_text("existing content\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        JsonlTraceWriter(path)

    assert path.read_text(encoding="utf-8") == "existing content\n"


def test_writer_requires_existing_parent_directory(tmp_path: Path) -> None:
    path = tmp_path / "missing" / "trace.jsonl"

    with pytest.raises(FileNotFoundError):
        JsonlTraceWriter(path)

    assert not path.parent.exists()


def test_writer_appends_events_in_call_order(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    writer = JsonlTraceWriter(path)
    recorder = InMemoryTraceRecorder(family=TraceFamily.RAG, clock=lambda: "2026-11-24T10:00:00+00:00")

    first = recorder.record(
        TraceEventType.RETRIEVAL_QUERY,
        run_id="run-1",
        sample_id="query-1",
        data=RetrievalQuery(requested_k=5),
    )
    second = recorder.record(
        TraceEventType.RETRIEVAL_RESULT,
        run_id="run-1",
        sample_id="query-1",
        data=RetrievalResult(retrieved_chunk_count=3),
    )

    writer.append(first)
    writer.append(second)

    content = path.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in content.splitlines()]

    assert content.endswith("\n")
    assert len(rows) == 2
    assert [row["sequence"] for row in rows] == [1, 2]
    assert [row["event_type"] for row in rows] == [
        "retrieval_query",
        "retrieval_result",
    ]
    assert rows[0]["data"]["requested_k"] == 5
    assert rows[1]["data"]["retrieved_chunk_count"] == 3


def test_writer_persists_only_sanitized_event_data(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    writer = JsonlTraceWriter(path)
    event = InMemoryTraceRecorder(family=TraceFamily.RAG).record(
        TraceEventType.ERROR,
        run_id="run-1",
        sample_id="soru-ç",
        model=r"C:\private\model.gguf",
        data=TraceError(
            stage="api_key=private-credential",
        ),
    )

    writer.append(event)

    content = path.read_text(encoding="utf-8")
    row = json.loads(content)

    assert "private-credential" not in content
    assert row["model"] == "[REDACTED_PATH]"
    assert row["sample_id"] == "soru-ç"
    assert "soru-ç" in content


@pytest.mark.parametrize(
    "data",
    [
        RetrievalResult(retrieved_chunk_count=-1),
        RetrievalResult(latency_ms=float("nan")),
        RetrievalResult(latency_ms=float("inf")),
    ],
)
def test_invalid_event_does_not_change_existing_trace(
    tmp_path: Path,
    data: RetrievalResult,
) -> None:
    path = tmp_path / "trace.jsonl"
    writer = JsonlTraceWriter(path)
    recorder = InMemoryTraceRecorder(family=TraceFamily.RAG)

    valid = recorder.record(
        TraceEventType.SCENARIO_STARTED,
        run_id="run-1",
        data=ScenarioStarted(),
    )
    writer.append(valid)
    before = path.read_bytes()

    # Recorders validate eagerly, so build the invalid event directly to prove
    # the writer itself never leaves partial JSON behind.
    invalid = replace(
        valid, sequence=2, event_type=TraceEventType.RETRIEVAL_RESULT, data=data
    )

    with pytest.raises(ValueError):
        writer.append(invalid)
    with pytest.raises(ValueError):
        recorder.record(TraceEventType.RETRIEVAL_RESULT, run_id="run-1", data=data)

    assert path.read_bytes() == before


def test_io_failure_is_reported_and_disables_further_appends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "trace.jsonl"
    writer = JsonlTraceWriter(path)
    event = InMemoryTraceRecorder(family=TraceFamily.RAG).record(
        TraceEventType.SCENARIO_STARTED,
        run_id="run-1",
        data=ScenarioStarted(),
    )
    original_open = Path.open

    def failing_open(self, mode="r", *args, **kwargs):
        if self == path and mode == "a":
            raise OSError("Simulated storage failure.")
        return original_open(self, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", failing_open)

        with pytest.raises(OSError, match="Simulated storage failure"):
            writer.append(event)

    with pytest.raises(RuntimeError, match="I/O failure"):
        writer.append(event)

    assert path.read_text(encoding="utf-8") == ""


# --- JsonlTraceRecorder ------------------------------------------------------


def _read_rows(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_recorder_appends_each_event_immediately(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    ticks = iter([1.0, 1.5])
    recorder = JsonlTraceRecorder(
        path,
        family=TraceFamily.RAG,
        clock=lambda: "2026-11-26T10:00:00+00:00",
        monotonic=lambda: next(ticks),
    )

    recorder.record(
        TraceEventType.SCENARIO_STARTED,
        run_id="run-1",
        sample_id="q1",
        data=ScenarioStarted(provider="synthetic"),
    )
    assert len(_read_rows(path)) == 1

    recorder.record(
        TraceEventType.RETRIEVAL_QUERY,
        run_id="run-1",
        sample_id="q1",
        data=RetrievalQuery(requested_k=3),
    )

    rows = _read_rows(path)
    assert recorder.complete is True
    assert [row["sequence"] for row in rows] == [1, 2]
    assert [row["elapsed_ms"] for row in rows] == [0.0, 500.0]
    assert all(row["schema_version"] == 2 for row in rows)
    assert [event.sequence for event in recorder.events()] == [1, 2]


def test_recorder_does_not_overwrite_existing_trace(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    path.write_text("existing\n", encoding="utf-8")

    recorder = JsonlTraceRecorder(path, family=TraceFamily.RAG)
    recorder.record(TraceEventType.ERROR, run_id="run-1", data=TraceError())

    assert recorder.complete is False
    assert path.read_text(encoding="utf-8") == "existing\n"
    assert len(recorder.events()) == 1


def test_recorder_io_failure_marks_trace_incomplete_without_raising(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "trace.jsonl"
    recorder = JsonlTraceRecorder(path, family=TraceFamily.RAG)
    recorder.record(TraceEventType.ERROR, run_id="run-1", data=TraceError(stage="a"))
    original_open = Path.open

    def failing_open(self, mode="r", *args, **kwargs):
        if self == path and mode == "a":
            raise OSError("Simulated storage failure.")
        return original_open(self, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", failing_open)
        recorder.record(TraceEventType.ERROR, run_id="run-1", data=TraceError(stage="b"))

    recorder.record(TraceEventType.ERROR, run_id="run-1", data=TraceError(stage="c"))

    assert recorder.complete is False
    assert [row["data"]["stage"] for row in _read_rows(path)] == ["a"]
    assert [event.data.stage for event in recorder.events()] == ["a", "b", "c"]


def test_recorder_invalid_payload_is_a_programming_error(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    recorder = JsonlTraceRecorder(path, family=TraceFamily.RAG)

    with pytest.raises(TypeError, match="not allowed"):
        recorder.record(
            TraceEventType.RETRIEVAL_QUERY, run_id="run-1", data=TraceError()
        )
    with pytest.raises(ValueError, match="nonnegative"):
        recorder.record(
            TraceEventType.RETRIEVAL_QUERY,
            run_id="run-1",
            data=RetrievalQuery(requested_k=-1),
        )

    assert path.read_text(encoding="utf-8") == ""
    assert recorder.complete is True
    assert recorder.events() == ()
    valid = recorder.record(TraceEventType.ERROR, run_id="run-1", data=TraceError())
    assert valid.sequence == 1
