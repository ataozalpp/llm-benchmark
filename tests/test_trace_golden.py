"""Golden trace tests: deterministic synthetic traces compared byte for byte.

Each evaluation family writes a ``trace.jsonl`` from a synthetic run with an
injected wall clock, an injected monotonic clock and a fixed run ID, and the
file must equal the committed fixture in ``tests/fixtures/traces/``.

Regenerate after an intentional trace change with:

    pytest tests/test_trace_golden.py --update-golden

RULE: a golden file is never updated without reviewing its diff by hand
(``git diff tests/fixtures/traces``). An unexpected change in event order,
payload fields or values is a contract change, not a fixture refresh.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from functools import partial
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from llm_benchmark.config import load_config
from llm_benchmark.rag import run_service as rag_run_service
from llm_benchmark.rag.run_config import load_rag_run_config
from llm_benchmark.runner import execute_benchmark
from llm_benchmark.tool_use.run_config import load_tool_run_config
from llm_benchmark.tool_use.run_service import run_tool_benchmark
from llm_benchmark.trace import InMemoryTraceRecorder, TraceFamily
from llm_benchmark.trace_storage import JsonlTraceRecorder

GOLDEN_DIR = Path(__file__).parent / "fixtures" / "traces"
FIXED_TIMESTAMP = "2026-11-26T12:00:00+00:00"


def fixed_monotonic(step_seconds: float = 0.25) -> Callable[[], float]:
    ticks: Iterator[float] = count(start=1000.0, step=step_seconds)
    return lambda: next(ticks)


def assert_matches_golden(
    request: pytest.FixtureRequest, actual: str, name: str
) -> None:
    path = GOLDEN_DIR / name
    if request.config.getoption("--update-golden"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual, encoding="utf-8", newline="\n")
    assert path.exists(), f"missing golden file {name}; run with --update-golden"
    expected = path.read_text(encoding="utf-8")
    assert actual == expected, (
        f"{name} differs from the golden trace; review the diff before "
        "regenerating with --update-golden"
    )


class _FixedDatetime(datetime):
    @classmethod
    def now(cls, tz: timezone | None = None) -> _FixedDatetime:  # type: ignore[override]
        return cls(2026, 11, 26, 12, 0, 0, tzinfo=tz or timezone.utc)


def test_mcq_golden_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    # Fix the run ID (timestamp + uuid suffix) so the envelope is stable.
    monkeypatch.setattr("llm_benchmark.runner.datetime", _FixedDatetime)
    monkeypatch.setattr(
        "llm_benchmark.runner.uuid",
        SimpleNamespace(uuid4=lambda: SimpleNamespace(hex="0" * 32)),
    )
    config = load_config(
        Path("configs/mock_smoke.yaml"),
        [f"output_dir={json.dumps(str(tmp_path))}"],
    )

    execution = execute_benchmark(
        config,
        trace_recorder_factory=lambda: InMemoryTraceRecorder(
            family=TraceFamily.MCQ,
            clock=lambda: FIXED_TIMESTAMP, monotonic=fixed_monotonic()
        ),
    )

    actual = (execution.run_dir / "trace.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in actual.splitlines()]
    assert {row["event_type"] for row in rows} >= {
        "scenario_started",
        "model_request",
        "model_response",
        "task_evaluation",
        "scenario_completed",
    }
    assert_matches_golden(request, actual, "mcq_golden.jsonl")


def test_rag_golden_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    # Fixed run ID, injected trace clocks and a fixed latency clock in the suite.
    monkeypatch.setattr(
        "llm_benchmark.rag.run_service.uuid4",
        lambda: SimpleNamespace(hex="0" * 32),
    )
    monkeypatch.setattr(
        "llm_benchmark.rag.run_service.JsonlTraceRecorder",
        partial(
            JsonlTraceRecorder,
            clock=lambda: FIXED_TIMESTAMP,
            monotonic=fixed_monotonic(),
        ),
    )
    monkeypatch.setattr(
        "llm_benchmark.rag.suite.time",
        SimpleNamespace(perf_counter=fixed_monotonic(step_seconds=0.125)),
    )
    suite = Path(__file__).parents[1] / "examples/rag/policy_qa_smoke.json"
    (tmp_path / "suite.json").write_bytes(suite.read_bytes())
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "suite_path": "suite.json",
                "retriever": "bm25",
                "k": 2,
                "max_context_chars": 2000,
                "provider": "synthetic",
                "output_dir": "runs",
            }
        ),
        encoding="utf-8",
    )

    run_dir, _ = rag_run_service.run_rag_benchmark(load_rag_run_config(config_path))

    actual = (run_dir / "trace.jsonl").read_text(encoding="utf-8")
    assert_matches_golden(request, actual, "rag_golden.jsonl")


def test_tool_golden_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    # Fixed run ID, injected trace clocks and a fixed loop latency clock.
    monkeypatch.setattr(
        "llm_benchmark.tool_use.run_service.uuid4",
        lambda: SimpleNamespace(hex="0" * 32),
    )
    monkeypatch.setattr(
        "llm_benchmark.tool_use.run_service.JsonlTraceRecorder",
        partial(
            JsonlTraceRecorder,
            clock=lambda: FIXED_TIMESTAMP,
            monotonic=fixed_monotonic(),
        ),
    )
    # Budget checks use monotonic; loop_latency_ms uses perf_counter.
    monkeypatch.setattr(
        "llm_benchmark.tool_use.loop.time",
        SimpleNamespace(
            monotonic=fixed_monotonic(),
            perf_counter=fixed_monotonic(step_seconds=0.125),
        ),
    )
    # The v2 trajectory suite covers tool, no-tool and two-step cases.
    config = load_tool_run_config(
        Path(__file__).resolve().parents[1]
        / "configs"
        / "tool_trajectory_mock_smoke.yaml"
    ).model_copy(update={"output_dir": tmp_path})

    directory, _ = run_tool_benchmark(config)

    actual = (directory / "trace.jsonl").read_text(encoding="utf-8")
    assert_matches_golden(request, actual, "tool_golden.jsonl")
