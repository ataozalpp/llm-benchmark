import json
from dataclasses import replace
from pathlib import Path

import pytest

from llm_benchmark.cli import main
from llm_benchmark.tool_use import run_service
from llm_benchmark.tool_use.builtin_tools import create_example_tool_registry
from llm_benchmark.tool_use.calling import NormalizationToolTurn
from llm_benchmark.tool_use.demo_provider import DemoToolProvider
from llm_benchmark.tool_use.evaluation import TrajectoryErrorCategory
from llm_benchmark.tool_use.loop import (
    ToolLoopPolicy,
    ToolLoopStopReason,
    run_tool_loop,
)
from llm_benchmark.tool_use.provider_models import (
    ToolProviderErrorCode,
    ToolProviderResult,
    ToolProviderStatus,
)
from llm_benchmark.tool_use.run_config import ToolRunConfig, load_tool_run_config
from llm_benchmark.tool_use.run_service import run_tool_benchmark
from llm_benchmark.tool_use.runtime import ToolCall
from llm_benchmark.tool_use.scenario_requests import build_tool_scenario_request
from llm_benchmark.tool_use.scenarios import create_example_tool_scenarios
from llm_benchmark.tool_use.suite import run_tool_suite


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_demo_artifacts_and_fingerprints(tmp_path):
    config = ToolRunConfig(output_dir=tmp_path)
    first, summary = run_tool_benchmark(config)
    second, _ = run_tool_benchmark(config)
    a, b = read_json(first / "manifest.json"), read_json(second / "manifest.json")
    assert first != second
    assert a["run_fingerprint"] == b["run_fingerprint"]
    assert a["status"] == "completed"
    assert a["synthetic"] is True
    assert summary["completion"] == {"numerator": 2, "denominator": 2, "rate": 1.0}
    assert summary["all_case_final_answer_accuracy"]["rate"] == 1.0
    results = read_lines(first / "results.jsonl")
    assert len(results) == 2
    assert results[0]["provider_telemetry"] == [None, None]
    assert summary["token_usage"]["total_tokens"] == {
        "observed_sum": None,
        "measured_turn_count": 0,
        "total_turn_count": 3,
    }
    events = read_lines(first / "trace.jsonl")
    assert [row["sequence"] for row in events] == list(range(1, len(events) + 1))
    assert all(row["schema_version"] == 2 for row in events)
    assert [
        row["event_type"] for row in events if row["sample_id"] == "calculator-multiply"
    ] == [
        "scenario_started",
        "model_request",
        "model_response",
        "tool_call",
        "tool_result",
        "model_request",
        "model_response",
        "final_answer",
        "task_evaluation",
        "scenario_completed",
    ]
    assert all(
        "arguments" not in row["data"] and "output" not in row["data"] for row in events
    )
    changed, _ = run_tool_benchmark(
        config.model_copy(update={"max_wall_time_seconds": 120})
    )
    assert (
        read_json(changed / "manifest.json")["run_fingerprint"] != a["run_fingerprint"]
    )


def test_provider_failure_preserves_partial_results_without_secret(
    tmp_path, monkeypatch
):
    original = DemoToolProvider.generate_tool_conversation

    def fail_second(self, request):
        if request.conversation.messages[0].content.startswith("Return exactly"):
            raise RuntimeError("Authorization: Bearer private-value C:\\private\\file")
        return original(self, request)

    monkeypatch.setattr(DemoToolProvider, "generate_tool_conversation", fail_second)
    with pytest.raises(RuntimeError, match="Tool run failed"):
        run_tool_benchmark(ToolRunConfig(output_dir=tmp_path))
    directory = next(tmp_path.iterdir())
    assert read_json(directory / "manifest.json")["status"] == "failed"
    assert read_json(directory / "manifest.json")["completed_case_count"] == 1
    assert len(read_lines(directory / "results.jsonl")) == 1
    assert read_lines(directory / "trace.jsonl")[-1]["event_type"] == "model_request"
    assert not (directory / "summary.json").exists()
    artifacts = "".join(p.read_text(encoding="utf-8") for p in directory.iterdir())
    assert "private-value" not in artifacts
    assert "C:\\private" not in artifacts
    trace_text = (directory / "trace.jsonl").read_text(encoding="utf-8")
    assert "private-value" not in trace_text and "C:\\private" not in trace_text


def test_deadline_stops_after_slow_provider_before_tool_execution():
    now = [0.0]
    registry = create_example_tool_registry()
    case = create_example_tool_scenarios()[0]

    class SlowProvider(DemoToolProvider):
        def generate_tool_conversation(self, request):
            now[0] = 2.0
            return super().generate_tool_conversation(request)

    events = []
    result = run_tool_loop(
        provider=SlowProvider(),
        request=build_tool_scenario_request(scenario=case, registry=registry),
        policy=replace(case.policy, max_wall_time_seconds=1.0),
        clock=lambda: now[0],
        observer=lambda kind, data: events.append(kind),
    )
    assert result.stop_reason is ToolLoopStopReason.WALL_TIME_LIMIT
    assert not result.tool_results
    assert "tool_call" not in events
    # Scenario start/completion belong to the suite, not the loop.
    assert events == ["model_request", "model_response"]


@pytest.mark.parametrize("value", [0, -1, True, "1", float("inf"), float("nan")])
def test_invalid_wall_budget(value):
    with pytest.raises(ValueError):
        ToolLoopPolicy(2, 1, max_wall_time_seconds=value)


def test_suite_callbacks_preserve_case_identity():
    cases = create_example_tool_scenarios()
    observed, completed = [], []
    result = run_tool_suite(
        scenarios=cases,
        registry=create_example_tool_registry(),
        provider_factory=DemoToolProvider,
        observer=lambda case_id, kind, data: observed.append((case_id, kind)),
        on_case_completed=lambda case, loop, evaluation: completed.append(
            (case.case_id, evaluation)
        ),
    )
    assert tuple(e for _, e in completed) == result.evaluations
    assert {case_id for case_id, _ in observed} == {case.case_id for case in cases}


def test_cli_demo(tmp_path, capsys):
    config_path = tmp_path / "run.yaml"
    config_path.write_text(
        json.dumps({"output_dir": str(tmp_path / "outputs")}), encoding="utf-8"
    )
    main(["tool-run", "--config", str(config_path)])
    output = json.loads(capsys.readouterr().out)
    assert output["overall"]["synthetic"] is True


def test_invalid_config_does_not_echo_secrets(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text("unknown: private-value", encoding="utf-8")
    with pytest.raises(ValueError, match="^Invalid tool-run configuration.$"):
        load_tool_run_config(path)


def test_real_provider_requires_compatible_model():
    with pytest.raises(ValueError):
        ToolRunConfig(provider="openai_compatible")


def test_normalized_provider_failure_is_completed_evaluation(tmp_path, monkeypatch):
    original = DemoToolProvider.generate_tool_conversation

    def fail_second(self, request):
        if request.conversation.messages[0].content.startswith("Return exactly"):
            return ToolProviderResult(
                status=ToolProviderStatus.REQUEST_FAILED,
                error_code=ToolProviderErrorCode.TIMEOUT,
            )
        return original(self, request)

    monkeypatch.setattr(DemoToolProvider, "generate_tool_conversation", fail_second)
    directory, summary = run_tool_benchmark(ToolRunConfig(output_dir=tmp_path))
    assert read_json(directory / "manifest.json")["status"] == "completed"
    assert summary["completion"]["rate"] == 0.5
    assert summary["final_answer_match"]["rate"] == 1.0
    assert summary["all_case_final_answer_accuracy"]["rate"] == 0.5
    results = read_lines(directory / "results.jsonl")
    assert results[1]["provider_outcomes"][0]["error_code"] == "timeout"


def test_deadline_after_tool_retains_result_and_prevents_next_turn():
    from llm_benchmark.tool_use.runtime import ToolRuntime

    now = [0.0]
    registry = create_example_tool_registry()
    case = create_example_tool_scenarios()[0]
    runtime = ToolRuntime(registry)

    class SlowExecutor:
        def execute(self, call):
            now[0] = 2.0
            return runtime.execute(call)

    result = run_tool_loop(
        provider=DemoToolProvider(),
        request=build_tool_scenario_request(scenario=case, registry=registry),
        policy=replace(case.policy, max_wall_time_seconds=1.0),
        executor=SlowExecutor(),
        clock=lambda: now[0],
    )
    assert result.stop_reason is ToolLoopStopReason.WALL_TIME_LIMIT
    assert result.provider_turn_count == 1
    assert len(result.tool_results) == 1


def test_runtime_defaults_to_local():
    config = ToolRunConfig()

    assert config.runtime == "local"
    assert config.mcp_profile is None


def test_calculator_mcp_profile_is_accepted():
    config = ToolRunConfig(
        runtime="mcp_stdio",
        mcp_profile="calculator",
    )

    assert config.runtime == "mcp_stdio"
    assert config.mcp_profile == "calculator"


@pytest.mark.parametrize(
    "values",
    [
        {"runtime": "local", "mcp_profile": "calculator"},
        {"runtime": "mcp_stdio"},
        {"runtime": "mcp_stdio", "mcp_profile": "unknown"},
        {"runtime": "unknown"},
    ],
)
def test_invalid_runtime_config_is_rejected(values):
    with pytest.raises(ValueError):
        ToolRunConfig(**values)


def test_local_config_snapshot_preserves_legacy_fields():
    config = ToolRunConfig()

    snapshot = config.identity_snapshot()

    assert set(snapshot) == {
        "schema_version",
        "suite",
        "provider",
        "model",
        "max_wall_time_seconds",
    }


def test_local_manifest_keeps_legacy_config_hash(tmp_path):
    from llm_benchmark.tool_use.artifacts import fingerprint

    config = ToolRunConfig(output_dir=tmp_path)
    legacy_snapshot = {
        "schema_version": 1,
        "suite": "example-tools-v1",
        "provider": "synthetic",
        "model": None,
        "max_wall_time_seconds": 60.0,
    }
    directory, _ = run_tool_benchmark(config)
    manifest = read_json(directory / "manifest.json")

    assert manifest["config_hash"] == fingerprint(legacy_snapshot)
    assert manifest["runtime_type"] == "local"


def test_mcp_missing_launch_setting_creates_no_artifacts(
    monkeypatch,
    tmp_path,
):
    monkeypatch.delenv("LLM_BENCHMARK_MCP_PYTHON", raising=False)

    config = ToolRunConfig(
        runtime="mcp_stdio",
        mcp_profile="calculator",
        output_dir=tmp_path / "runs",
    )

    with pytest.raises(ValueError, match="LLM_BENCHMARK_MCP_PYTHON"):
        run_tool_benchmark(config, project_root=tmp_path)

    assert not config.output_dir.exists()


def test_mcp_yaml_loads():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "configs" / "tool_mcp_smoke.yaml"
    config = load_tool_run_config(path)

    assert config.runtime == "mcp_stdio"
    assert config.mcp_profile == "calculator"
    assert config.provider == "synthetic"


def test_local_run_does_not_import_mcp(monkeypatch, tmp_path):
    import builtins

    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in {"mcp", "mcp_types", "fastmcp"}:
            raise AssertionError("Local execution must not import MCP packages.")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    directory, _ = run_tool_benchmark(ToolRunConfig(output_dir=tmp_path))
    assert read_json(directory / "manifest.json")["status"] == "completed"


def test_shared_artifact_runner_uses_supplied_runtime_and_callbacks(tmp_path):
    from llm_benchmark.tool_use.artifacts import fingerprint
    from llm_benchmark.tool_use.run_service import _run_tool_benchmark_with_artifacts

    scenarios = create_example_tool_scenarios()
    invocations = []
    catalog = [{"name": "calculator", "source": "test-runtime"}]

    def execute_suite(provider_factory, observer, on_case_completed):
        invocations.append(True)
        return run_tool_suite(
            scenarios=scenarios,
            registry=create_example_tool_registry(),
            provider_factory=provider_factory,
            observer=observer,
            on_case_completed=on_case_completed,
        )

    directory, summary = _run_tool_benchmark_with_artifacts(
        config=ToolRunConfig(output_dir=tmp_path),
        scenarios=scenarios,
        catalog=catalog,
        runtime_type="test-runtime",
        runtime_version="test-runtime-v1",
        execute_suite=execute_suite,
    )

    manifest = read_json(directory / "manifest.json")
    assert invocations == [True]
    assert manifest["runtime_type"] == "test-runtime"
    assert manifest["runtime_version"] == "test-runtime-v1"
    assert manifest["tool_catalog_hash"] == fingerprint(catalog)
    assert manifest["status"] == "completed"
    assert summary["case_count"] == 2
    assert len(read_lines(directory / "results.jsonl")) == 2
    assert read_lines(directory / "trace.jsonl")


def test_manifest_records_trajectory_evaluator_identity(tmp_path):
    from llm_benchmark.tool_use.identity import (
        TOOL_ARTIFACT_SCHEMA_VERSION,
        TOOL_EVALUATOR_VERSION,
        TOOL_RESULT_ROW_SCHEMA_VERSION,
    )

    directory, summary = run_tool_benchmark(ToolRunConfig(output_dir=tmp_path))
    manifest = read_json(directory / "manifest.json")

    assert TOOL_EVALUATOR_VERSION == "tool-trajectory-v1"
    assert manifest["evaluator_version"] == TOOL_EVALUATOR_VERSION
    assert manifest["artifact_schema_version"] == TOOL_ARTIFACT_SCHEMA_VERSION == 3
    assert TOOL_RESULT_ROW_SCHEMA_VERSION == 3
    rows = read_lines(directory / "results.jsonl")
    assert {row["schema_version"] for row in rows} == {TOOL_RESULT_ROW_SCHEMA_VERSION}
    assert {row["case_id"]: row["tool_necessity"] for row in rows} == {
        "calculator-multiply": "required",
        "direct-answer": "not_needed",
    }
    assert all(row["trajectory_error"] is None for row in rows)
    assert summary["trajectory_match"] == {"numerator": 2, "denominator": 2, "rate": 1.0}


def test_v2_synthetic_run_reports_explicit_denominators(tmp_path):
    config = load_tool_run_config(
        Path(__file__).resolve().parents[1]
        / "configs"
        / "tool_trajectory_mock_smoke.yaml"
    ).model_copy(update={"output_dir": tmp_path})

    directory, summary = run_tool_benchmark(config)
    rows = {row["case_id"]: row for row in read_lines(directory / "results.jsonl")}

    assert set(rows) == {
        "calculator-multiply",
        "direct-answer",
        "calculator-add-commutative",
        "no-tool-arithmetic",
        "two-step",
    }
    # The demo deliberately uses the second accepted argument order.
    assert rows["calculator-add-commutative"]["matched_trajectory_index"] == 1
    assert rows["two-step"]["requested_tool_call_count"] == 2
    assert summary["case_count"] == 5
    assert summary["tool_use_when_required"] == {
        "numerator": 3,
        "denominator": 3,
        "rate": 1.0,
    }
    assert summary["tool_abstention_when_not_needed"] == {
        "numerator": 2,
        "denominator": 2,
        "rate": 1.0,
    }
    assert summary["final_answer_match"]["numerator"] == 5
    errors = summary["trajectory_error_counts"]
    assert list(errors) == [category.value for category in TrajectoryErrorCategory]
    assert all(
        item == {"count": 0, "denominator": 5, "rate": 0.0} for item in errors.values()
    )
    manifest = read_json(directory / "manifest.json")
    v1_directory, _ = run_tool_benchmark(ToolRunConfig(output_dir=tmp_path / "v1"))
    v1_manifest = read_json(v1_directory / "manifest.json")
    assert manifest["suite"] == "example-tools-v2"
    assert manifest["suite_hash"] != v1_manifest["suite_hash"]
    assert manifest["run_fingerprint"] != v1_manifest["run_fingerprint"]


def test_unnecessary_tool_call_is_a_case_result_not_a_crash(tmp_path, monkeypatch):
    original = DemoToolProvider.generate_tool_conversation

    def call_tool_anyway(self, request):
        messages = request.conversation.messages
        if messages[0].content.startswith("Return exactly") and len(messages) == 1:
            return ToolProviderResult(
                status=ToolProviderStatus.SUCCEEDED,
                turn=NormalizationToolTurn(
                    None,
                    (
                        ToolCall(
                            call_id="unneeded",
                            tool_name="calculator",
                            arguments={"operation": "add", "left": 1, "right": 1},
                        ),
                    ),
                    "tool_calls",
                ),
            )
        return original(self, request)

    monkeypatch.setattr(
        DemoToolProvider, "generate_tool_conversation", call_tool_anyway
    )
    directory, summary = run_tool_benchmark(ToolRunConfig(output_dir=tmp_path))
    rows = {row["case_id"]: row for row in read_lines(directory / "results.jsonl")}

    assert rows["direct-answer"]["trajectory_error"] == "unnecessary_tool_call"
    assert summary["tool_abstention_when_not_needed"] == {
        "numerator": 0,
        "denominator": 1,
        "rate": 0.0,
    }
    assert summary["trajectory_error_counts"]["unnecessary_tool_call"]["count"] == 1
    assert read_json(directory / "manifest.json")["status"] == "completed"


def test_trajectory_example_configs_load():
    root = Path(__file__).resolve().parents[1] / "configs"

    synthetic = load_tool_run_config(root / "tool_trajectory_mock_smoke.yaml")
    real = load_tool_run_config(root / "tool_trajectory_openai_compatible_smoke.yaml")

    assert synthetic.suite == real.suite == "example-tools-v2"
    assert synthetic.provider == "synthetic"
    assert real.provider == "openai_compatible"
    assert real.model.model_id == "replace-with-your-model-id"


def test_unknown_suite_is_rejected_by_config():
    with pytest.raises(ValueError):
        ToolRunConfig(suite="example-tools-v3")


def fake_environment(commit):
    return lambda: {"git_commit": commit, "git_dirty": False, "git_commit_source": "git"}


def test_environment_records_code_origin_outside_identity(tmp_path, monkeypatch):
    config = ToolRunConfig(output_dir=tmp_path)
    monkeypatch.setattr(run_service, "environment_snapshot", fake_environment("1" * 40))
    first, _ = run_tool_benchmark(config)
    monkeypatch.setattr(run_service, "environment_snapshot", fake_environment("2" * 40))
    second, _ = run_tool_benchmark(config)

    environment = read_json(first / "environment.json")
    assert environment["git_commit"] == "1" * 40
    assert environment["git_commit_source"] == "git"
    one, two = read_json(first / "manifest.json"), read_json(second / "manifest.json")
    assert one["run_fingerprint"] == two["run_fingerprint"]
    assert "1" * 40 not in (first / "manifest.json").read_text(encoding="utf-8")


def test_real_environment_snapshot_has_origin_keys(tmp_path):
    directory, _ = run_tool_benchmark(ToolRunConfig(output_dir=tmp_path))
    environment = read_json(directory / "environment.json")
    assert {"git_commit", "git_dirty", "git_commit_source"} <= environment.keys()


# --- Suite files and the execution hook (API/worker entry point) ------------

FIXTURE = Path(__file__).resolve().parents[1] / "data/fixtures/tool/example_tools_v2.json"


def comparable(rows):
    """Result rows without loop-measured latencies."""
    stripped = []
    for row in rows:
        row = json.loads(json.dumps(row))
        for key in ("provider_outcomes", "tool_outcomes"):
            for item in row[key]:
                item.pop("loop_latency_ms")
        stripped.append(row)
    return stripped


def test_suite_path_replaces_default_suite():
    config = ToolRunConfig(suite_path="suite.json")

    assert config.suite is None
    assert config.suite_path == "suite.json"


@pytest.mark.parametrize(
    "values",
    [
        {"suite": "example-tools-v1", "suite_path": "suite.json"},
        {"suite": None},
        {"suite_path": " "},
        {"suite_path": "a\x00b"},
        {"suite_path": 1},
        {"suite_path": "suite.json", "runtime": "mcp_stdio", "mcp_profile": "calculator"},
    ],
)
def test_invalid_suite_source_is_rejected(values):
    with pytest.raises(ValueError):
        ToolRunConfig(**values)


def test_suite_path_is_not_part_of_config_identity():
    one = ToolRunConfig(suite_path="a/suite.json")
    two = ToolRunConfig(suite_path="C:/elsewhere/suite.json")

    assert one.identity_snapshot() == two.identity_snapshot()
    assert "suite_path" not in one.identity_snapshot()
    assert one.identity_snapshot()["suite"] is None


def test_builtin_v2_config_snapshot_is_unchanged():
    assert ToolRunConfig(suite="example-tools-v2").identity_snapshot() == {
        "schema_version": 1,
        "suite": "example-tools-v2",
        "provider": "synthetic",
        "model": None,
        "max_wall_time_seconds": 60.0,
    }


def test_suite_file_run_matches_builtin_suite(tmp_path):
    builtin_dir, builtin_summary = run_tool_benchmark(
        ToolRunConfig(suite="example-tools-v2", output_dir=tmp_path / "builtin")
    )
    file_dir, file_summary = run_tool_benchmark(
        ToolRunConfig(suite_path=str(FIXTURE), output_dir=tmp_path / "file")
    )
    builtin, from_file = (
        read_json(builtin_dir / "manifest.json"),
        read_json(file_dir / "manifest.json"),
    )

    for key in (
        "suite",
        "suite_hash",
        "tool_catalog_hash",
        "evaluator_version",
        "runtime_version",
        "artifact_schema_version",
        "scenario_ids",
        "loop_policies",
    ):
        assert from_file[key] == builtin[key], key
    assert from_file["suite"] == "example-tools-v2"
    assert from_file["status"] == "completed"
    assert comparable(read_lines(file_dir / "results.jsonl")) == comparable(
        read_lines(builtin_dir / "results.jsonl")
    )
    for key in ("case_count", "completion", "trajectory_match", "final_answer_match"):
        assert file_summary[key] == builtin_summary[key]


def test_execute_reports_run_directory_then_each_recorded_row(tmp_path):
    from llm_benchmark.tool_use.run_service import execute_tool_benchmark

    events = []

    def recorded(row):
        # The row is already on disk when the callback runs.
        directory = events[0][1]
        persisted = read_lines(directory / "results.jsonl")
        events.append(("case", row["case_id"], len(persisted)))
        assert json.loads(json.dumps(row)) == persisted[-1]

    execution = execute_tool_benchmark(
        ToolRunConfig(suite_path=str(FIXTURE), output_dir=tmp_path),
        on_run_started=lambda directory: events.append(("started", directory)),
        on_case_recorded=recorded,
    )

    assert events[0] == ("started", execution.run_dir)
    assert events[1:] == [
        ("case", case_id, index)
        for index, case_id in enumerate(
            read_json(execution.run_dir / "manifest.json")["scenario_ids"], start=1
        )
    ]
    assert execution.manifest == read_json(execution.run_dir / "manifest.json")
    assert execution.manifest["status"] == "completed"
    assert execution.summary == read_json(execution.run_dir / "summary.json")


def test_execute_uses_supplied_suite(tmp_path):
    from llm_benchmark.tool_use.run_service import execute_tool_benchmark
    from llm_benchmark.tool_use.suite_file import load_tool_suite_file

    # The worker passes the suite it loaded; suite_path is then an opaque key.
    execution = execute_tool_benchmark(
        ToolRunConfig(suite_path="upload://sha256/" + "0" * 64 + ".json", output_dir=tmp_path),
        suite=load_tool_suite_file(FIXTURE),
    )

    assert execution.manifest["suite"] == "example-tools-v2"
    assert execution.summary["case_count"] == 5


def test_execute_rejects_mcp_runtime(tmp_path):
    from llm_benchmark.tool_use.run_service import execute_tool_benchmark

    config = ToolRunConfig(
        runtime="mcp_stdio", mcp_profile="calculator", output_dir=tmp_path / "runs"
    )
    with pytest.raises(ValueError, match="local runtime"):
        execute_tool_benchmark(config)
    assert not (tmp_path / "runs").exists()


def test_recorded_callback_failure_fails_run_after_row_is_written(tmp_path):
    from llm_benchmark.tool_use.run_service import execute_tool_benchmark

    def fail(row):
        raise RuntimeError("database down C:\\private")

    with pytest.raises(RuntimeError, match="Tool run failed"):
        execute_tool_benchmark(ToolRunConfig(output_dir=tmp_path), on_case_recorded=fail)

    directory = next(tmp_path.iterdir())
    manifest = read_json(directory / "manifest.json")
    assert manifest["status"] == "failed"
    assert manifest["completed_case_count"] == 0
    assert len(read_lines(directory / "results.jsonl")) == 1
    assert not (directory / "summary.json").exists()
    assert "private" not in (directory / "manifest.json").read_text(encoding="utf-8")


def test_suite_file_gold_never_reaches_provider_requests(tmp_path, monkeypatch):
    from llm_benchmark.config import ModelConfig
    from llm_benchmark.tool_use.requests import build_openai_tool_conversation_payload

    document = {
        "schema_version": 1,
        "suite_id": "gold-check",
        "cases": [
            {
                "case_id": "gold-case",
                "user_text": "Multiply two numbers with the calculator.",
                "available_tools": ["calculator"],
                "policy": {"max_provider_turns": 2, "max_tool_calls": 1},
                "tool_necessity": "required",
                "accepted_trajectories": [
                    [
                        {
                            "name": "calculator",
                            "arguments": {
                                "operation": "subtract",
                                "left": 987123,
                                "right": 456789,
                            },
                        }
                    ]
                ],
                "expected_final_text": "GOLD-SENTINEL-TEXT",
            }
        ],
    }
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    model = ModelConfig(provider="openai_compatible", model_id="m", base_url="http://x")
    payloads = []
    original = DemoToolProvider.generate_tool_conversation

    def capture(self, request):
        payloads.append(
            json.dumps(build_openai_tool_conversation_payload(model, request))
        )
        return original(self, request)

    monkeypatch.setattr(DemoToolProvider, "generate_tool_conversation", capture)
    run_tool_benchmark(ToolRunConfig(suite_path=str(path), output_dir=tmp_path / "out"))

    assert payloads
    for payload in payloads:
        for secret in ("GOLD-SENTINEL-TEXT", "987123", "456789"):
            assert secret not in payload


def test_cli_resolves_suite_path_relative_to_config(tmp_path, capsys):
    suite_dir = tmp_path / "suites"
    suite_dir.mkdir()
    (suite_dir / "suite.json").write_bytes(FIXTURE.read_bytes())
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "run.yaml"
    config_path.write_text(
        json.dumps(
            {"suite_path": "../suites/suite.json", "output_dir": str(tmp_path / "out")}
        ),
        encoding="utf-8",
    )

    config = load_tool_run_config(config_path)
    assert Path(config.suite_path) == (suite_dir / "suite.json").resolve()

    main(["tool-run", "--config", str(config_path)])
    output = json.loads(capsys.readouterr().out)
    assert output["overall"]["case_count"] == 5


def test_cli_rejects_invalid_suite_file(tmp_path):
    (tmp_path / "suite.json").write_text("{}", encoding="utf-8")
    config_path = tmp_path / "run.yaml"
    config_path.write_text(
        json.dumps({"suite_path": "suite.json", "output_dir": str(tmp_path / "out")}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid tool suite file"):
        run_tool_benchmark(load_tool_run_config(config_path))
    assert not (tmp_path / "out").exists()
