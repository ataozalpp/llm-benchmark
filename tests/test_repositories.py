from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy import delete, event
from sqlalchemy.exc import IntegrityError

from llm_benchmark.db import Base, create_db_engine, create_session_factory
from llm_benchmark.db.errors import (
    InactiveDependencyError,
    InvalidStateTransitionError,
    RecordNotFoundError,
    UniquenessConflictError,
)
from llm_benchmark.db.models import ProviderEndpoint, RunStatus, TaskType
from llm_benchmark.db.records import (
    RagCaseResultCreate,
    SampleResultCreate,
    ToolCaseResultCreate,
)
from llm_benchmark.db.repositories import (
    BenchmarkRunRepository,
    DatasetRepository,
    ModelRepository,
    ProviderEndpointRepository,
    RagCaseResultRepository,
    SampleResultRepository,
    ToolCaseResultRepository,
)


@pytest.fixture
def repositories(tmp_path: Path) -> dict[str, Any]:
    engine = create_db_engine(
        f"sqlite:///{(tmp_path / 'repositories.sqlite').as_posix()}"
    )
    Base.metadata.create_all(engine)
    session_factory = create_session_factory(engine)
    return {
        "engine": engine,
        "session_factory": session_factory,
        "endpoints": ProviderEndpointRepository(session_factory),
        "models": ModelRepository(session_factory),
        "datasets": DatasetRepository(session_factory),
        "runs": BenchmarkRunRepository(session_factory),
        "samples": SampleResultRepository(session_factory),
        "rag_cases": RagCaseResultRepository(session_factory),
        "tool_cases": ToolCaseResultRepository(session_factory),
    }


def create_dependencies(
    repositories: dict[str, Any], suffix: str = ""
) -> tuple[Any, Any, Any]:
    endpoint = repositories["endpoints"].create(
        name=f"endpoint{suffix}",
        provider_type="lm_studio_native",
        base_url="http://127.0.0.1:1234",
    )
    model = repositories["models"].create(
        name=f"model{suffix}",
        model_identifier=f"model-id{suffix}",
        endpoint_id=endpoint.id,
        reasoning_policy="toggle",
        capabilities={"reasoning_output": True},
        default_generation_config={"temperature": 0},
        metadata={"family": "test"},
    )
    dataset = repositories["datasets"].create(
        name=f"dataset{suffix}",
        source_type="fixture",
        source_uri=f"data/fixture{suffix}.jsonl",
        revision="fixture-v1",
        split="test",
        task_type="multiple_choice",
        adapter_type="local_jsonl",
        license="CC0-1.0",
        checksum=f"checksum{suffix}",
    )
    return endpoint, model, dataset


def create_run(repositories: dict[str, Any], suffix: str = "") -> Any:
    _, model, dataset = create_dependencies(repositories, suffix)
    return repositories["runs"].create_queued(
        experiment_name=f"experiment{suffix}",
        model_id=model.id,
        dataset_id=dataset.id,
        resolved_config={"schema_version": 1, "suffix": suffix},
        config_hash=("a" * 63) + (suffix[-1:] or "a"),
        seed=42,
        sample_count=2,
        artifact_directory=f"outputs/run{suffix}",
    )


def sample(sample_id: str, *, ttft_ms: float | None = None) -> SampleResultCreate:
    return SampleResultCreate(
        sample_id=sample_id,
        category="test",
        correct_answer="B",
        parsed_answer="B",
        raw_response="B",
        request_status="succeeded",
        parse_status="normalized_label",
        evaluation_status="correct",
        is_correct=True,
        input_tokens=10,
        output_tokens=1,
        reasoning_tokens=0,
        total_tokens=11,
        latency_ms=25.0,
        ttft_ms=ttft_ms,
        throughput_tokens_per_second=None,
    )


def test_endpoint_crud_active_listing_soft_delete_and_conflict(
    repositories: dict[str, Any],
) -> None:
    repository = repositories["endpoints"]
    endpoint = repository.create(
        name="local",
        provider_type="lm_studio_native",
        base_url="http://127.0.0.1:1234",
        credential_env_var="LOCAL_API_KEY",
    )
    assert repository.get_by_id(endpoint.id).name == "local"
    assert [item.id for item in repository.list_active()] == [endpoint.id]

    updated = repository.update(
        endpoint.id, name="local-updated", credential_env_var=None
    )
    assert updated.name == "local-updated"
    assert updated.credential_env_var is None
    assert updated.updated_at >= endpoint.updated_at

    with pytest.raises(UniquenessConflictError):
        repository.create(
            name="local-updated",
            provider_type="mock",
            base_url="mock://provider",
        )

    deleted = repository.soft_delete(endpoint.id)
    assert deleted.is_active is False
    assert repository.list_active() == []
    assert repository.get_by_id(endpoint.id).is_active is False

    with pytest.raises(RecordNotFoundError):
        repository.get_by_id(999_999)


def test_model_crud_capability_validation_and_soft_delete(
    repositories: dict[str, Any],
) -> None:
    endpoint = repositories["endpoints"].create(
        name="model-endpoint", provider_type="mock", base_url="mock://provider"
    )
    repository = repositories["models"]
    model = repository.create(
        name="model",
        model_identifier="model-1",
        endpoint_id=endpoint.id,
        reasoning_policy="unsupported",
        capabilities={"streaming": False},
    )
    updated = repository.update(
        model.id,
        reasoning_policy="toggle",
        capabilities={"reasoning_output": True, "streaming": True},
        default_generation_config={"temperature": 0.5},
        metadata={"owner": "team"},
    )
    assert updated.capabilities_json == {"reasoning_output": True, "streaming": True}
    assert updated.default_generation_config_json == {"temperature": 0.5}
    assert updated.metadata_json == {"owner": "team"}
    assert repository.get_by_id(model.id).reasoning_policy.value == "toggle"

    with pytest.raises(ValidationError):
        repository.update(model.id, capabilities={"unknown": True})
    with pytest.raises(UniquenessConflictError):
        repository.create(
            name="duplicate",
            model_identifier="model-1",
            endpoint_id=endpoint.id,
            reasoning_policy="unsupported",
        )

    repository.soft_delete(model.id)
    assert repository.list_active() == []
    assert repository.get_by_id(model.id).is_active is False


def test_dataset_crud_and_both_identity_policies(repositories: dict[str, Any]) -> None:
    repository = repositories["datasets"]
    versioned = repository.create(
        name="versioned",
        source_type="huggingface",
        source_uri="TIGER-Lab/MMLU-Pro",
        revision="abc123",
        split="test",
        task_type="multiple_choice",
        adapter_type="mmlu_pro",
    )
    updated = repository.update(
        versioned.id,
        name="versioned-updated",
        license="MIT",
        checksum="sha256:value",
        metadata={"homepage": "example"},
    )
    assert updated.license == "MIT"
    assert updated.metadata_json == {"homepage": "example"}

    versioned_kwargs = {
        "name": "duplicate",
        "source_type": "huggingface",
        "source_uri": "TIGER-Lab/MMLU-Pro",
        "revision": "abc123",
        "split": "test",
        "task_type": "multiple_choice",
        "adapter_type": "mmlu_pro",
    }
    with pytest.raises(UniquenessConflictError):
        repository.create(**versioned_kwargs)

    unversioned_kwargs = {
        "name": "unversioned",
        "source_type": "local",
        "source_uri": "data/local.jsonl",
        "revision": None,
        "split": "test",
        "task_type": "multiple_choice",
        "adapter_type": "local_jsonl",
    }
    unversioned = repository.create(**unversioned_kwargs)
    with pytest.raises(UniquenessConflictError):
        repository.create(**unversioned_kwargs)

    repository.soft_delete(unversioned.id)
    assert [item.id for item in repository.list_active()] == [versioned.id]
    assert repository.get_by_id(unversioned.id).is_active is False


def test_inactive_dependencies_reject_new_models_and_runs(
    repositories: dict[str, Any],
) -> None:
    endpoint, model, dataset = create_dependencies(repositories, "-inactive")
    repositories["endpoints"].soft_delete(endpoint.id)
    with pytest.raises(InactiveDependencyError):
        repositories["models"].create(
            name="blocked",
            model_identifier="blocked",
            endpoint_id=endpoint.id,
            reasoning_policy="unsupported",
        )
    with pytest.raises(InactiveDependencyError):
        repositories["runs"].create_queued(
            experiment_name="blocked-endpoint",
            model_id=model.id,
            dataset_id=dataset.id,
            resolved_config={},
            config_hash="b" * 64,
            seed=42,
            sample_count=1,
            artifact_directory="outputs/blocked",
        )

    endpoint2, model2, dataset2 = create_dependencies(repositories, "-model")
    repositories["models"].soft_delete(model2.id)
    with pytest.raises(InactiveDependencyError):
        repositories["runs"].create_queued(
            experiment_name="blocked-model",
            model_id=model2.id,
            dataset_id=dataset2.id,
            resolved_config={},
            config_hash="c" * 64,
            seed=42,
            sample_count=1,
            artifact_directory="outputs/blocked",
        )

    endpoint3, model3, dataset3 = create_dependencies(repositories, "-dataset")
    repositories["datasets"].soft_delete(dataset3.id)
    with pytest.raises(InactiveDependencyError):
        repositories["runs"].create_queued(
            experiment_name="blocked-dataset",
            model_id=model3.id,
            dataset_id=dataset3.id,
            resolved_config={},
            config_hash="d" * 64,
            seed=42,
            sample_count=1,
            artifact_directory="outputs/blocked",
        )


def test_queued_run_persists_immutable_inputs_and_lists(
    repositories: dict[str, Any],
) -> None:
    _, model, dataset = create_dependencies(repositories, "-run")
    resolved_config = {"schema_version": 1, "provider": {"type": "mock"}}
    run = repositories["runs"].create_queued(
        experiment_name="queued-run",
        model_id=model.id,
        dataset_id=dataset.id,
        resolved_config=resolved_config,
        config_hash="e" * 64,
        seed=42,
        sample_count=14,
        artifact_directory="outputs/queued",
    )
    resolved_config["schema_version"] = 99

    persisted = repositories["runs"].get_by_id(run.id)
    assert persisted.status is RunStatus.QUEUED
    assert persisted.resolved_config_json["schema_version"] == 1
    assert persisted.config_hash == "e" * 64
    assert persisted.artifact_directory == "outputs/queued"
    assert [item.id for item in repositories["runs"].list_runs()] == [run.id]


def test_claim_next_queued_returns_none_for_empty_queue(
    repositories: dict[str, Any],
) -> None:
    assert repositories["runs"].claim_next_queued() is None


def test_claim_next_queued_claims_oldest_once_and_sets_started_at(
    repositories: dict[str, Any],
) -> None:
    oldest = create_run(repositories, "-claim-oldest")
    newest = create_run(repositories, "-claim-newest")

    first = repositories["runs"].claim_next_queued()
    second = repositories["runs"].claim_next_queued()

    assert first is not None
    assert first.id == oldest.id
    assert first.status is RunStatus.RUNNING
    assert first.started_at is not None
    assert first.completed_at is None
    assert second is not None
    assert second.id == newest.id
    assert second.status is RunStatus.RUNNING
    assert repositories["runs"].claim_next_queued() is None


def test_claim_next_queued_skips_nonqueued_runs(repositories: dict[str, Any]) -> None:
    running = create_run(repositories, "-claim-running")
    completed = create_run(repositories, "-claim-completed")
    failed = create_run(repositories, "-claim-failed")
    cancelled = create_run(repositories, "-claim-cancelled")
    queued = create_run(repositories, "-claim-queued")
    repositories["runs"].transition_status(running.id, RunStatus.RUNNING)
    repositories["runs"].transition_status(completed.id, RunStatus.RUNNING)
    repositories["runs"].transition_status(completed.id, RunStatus.COMPLETED)
    repositories["runs"].transition_status(failed.id, RunStatus.FAILED)
    repositories["runs"].transition_status(cancelled.id, RunStatus.CANCELLED)

    claimed = repositories["runs"].claim_next_queued()

    assert claimed is not None
    assert claimed.id == queued.id
    assert repositories["runs"].claim_next_queued() is None


def test_claim_next_queued_rolls_back_failed_write(
    repositories: dict[str, Any],
) -> None:
    queued = create_run(repositories, "-claim-rollback")

    def fail_claim(
        connection: object,
        cursor: object,
        statement: str,
        parameters: object,
        context: object,
        executemany: bool,
    ) -> None:
        del connection, cursor, parameters, context, executemany
        if statement.lstrip().upper().startswith("UPDATE BENCHMARK_RUNS"):
            raise RuntimeError("simulated claim write failure")

    event.listen(repositories["engine"], "before_cursor_execute", fail_claim)
    try:
        with pytest.raises(RuntimeError, match="simulated claim write failure"):
            repositories["runs"].claim_next_queued()
    finally:
        event.remove(repositories["engine"], "before_cursor_execute", fail_claim)

    persisted = repositories["runs"].get_by_id(queued.id)
    assert persisted.status is RunStatus.QUEUED
    assert persisted.started_at is None


def test_competing_claims_return_a_queued_run_only_once(
    repositories: dict[str, Any],
) -> None:
    queued = create_run(repositories, "-claim-race")

    with ThreadPoolExecutor(max_workers=2) as executor:
        claims = list(
            executor.map(lambda _: repositories["runs"].claim_next_queued(), range(2))
        )

    claimed = [item for item in claims if item is not None]
    assert [item.id for item in claimed] == [queued.id]
    assert repositories["runs"].get_by_id(queued.id).status is RunStatus.RUNNING


@pytest.mark.parametrize(
    "terminal", [RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED]
)
def test_valid_running_to_terminal_transitions(
    repositories: dict[str, Any], terminal: RunStatus
) -> None:
    run = create_run(repositories, f"-{terminal.value}")
    running = repositories["runs"].transition_status(run.id, RunStatus.RUNNING)
    assert running.started_at is not None
    assert running.completed_at is None

    terminal_run = repositories["runs"].transition_status(
        run.id,
        terminal,
        summary={"accuracy": 0.5},
        artifact_directory=f"outputs/{terminal.value}",
        error_type="server_error" if terminal is RunStatus.FAILED else None,
        error_message="authorization = sensitive-value\nprovider failed"
        if terminal is RunStatus.FAILED
        else None,
    )
    assert terminal_run.completed_at is not None
    assert terminal_run.summary_json == {"accuracy": 0.5}
    assert terminal_run.artifact_directory == f"outputs/{terminal.value}"
    if terminal is RunStatus.FAILED:
        assert terminal_run.error_type == "server_error"
        assert "sensitive-value" not in (terminal_run.error_message or "")


@pytest.mark.parametrize("terminal", [RunStatus.FAILED, RunStatus.CANCELLED])
def test_valid_queued_to_terminal_transitions(
    repositories: dict[str, Any], terminal: RunStatus
) -> None:
    run = create_run(repositories, f"-queued-{terminal.value}")
    result = repositories["runs"].transition_status(run.id, terminal)
    assert result.status is terminal
    assert result.started_at is None
    assert result.completed_at is not None


def test_invalid_and_terminal_run_transitions(repositories: dict[str, Any]) -> None:
    run = create_run(repositories, "-invalid")
    with pytest.raises(InvalidStateTransitionError):
        repositories["runs"].transition_status(run.id, RunStatus.QUEUED)
    completed = repositories["runs"].transition_status(run.id, RunStatus.RUNNING)
    completed = repositories["runs"].transition_status(
        completed.id, RunStatus.COMPLETED
    )
    with pytest.raises(InvalidStateTransitionError):
        repositories["runs"].transition_status(completed.id, RunStatus.FAILED)


def test_soft_delete_preserves_referenced_history_and_foreign_keys(
    repositories: dict[str, Any],
) -> None:
    endpoint, model, dataset = create_dependencies(repositories, "-history")
    run = repositories["runs"].create_queued(
        experiment_name="history",
        model_id=model.id,
        dataset_id=dataset.id,
        resolved_config={},
        config_hash="f" * 64,
        seed=42,
        sample_count=1,
        artifact_directory="outputs/history",
    )
    repositories["endpoints"].soft_delete(endpoint.id)
    repositories["models"].soft_delete(model.id)
    repositories["datasets"].soft_delete(dataset.id)
    assert repositories["runs"].get_by_id(run.id).id == run.id

    with repositories["session_factory"]() as session:
        with pytest.raises(IntegrityError):
            with session.begin():
                session.execute(
                    delete(ProviderEndpoint).where(ProviderEndpoint.id == endpoint.id)
                )


def test_single_and_bulk_sample_results_preserve_nullable_metrics(
    repositories: dict[str, Any],
) -> None:
    run = create_run(repositories, "-samples")
    first = repositories["samples"].add_one(run.id, sample("one"))
    assert first.ttft_ms is None
    assert first.throughput_tokens_per_second is None

    unsafe_error = sample("three").model_copy(
        update={"provider_error_message": "token: sensitive-value provider failed"}
    )
    bulk = repositories["samples"].add_many(
        run.id,
        [
            sample("two", ttft_ms=12.5),
            unsafe_error,
        ],
    )
    assert [item.sample_id for item in bulk] == ["two", "three"]
    persisted = repositories["samples"].list_by_run_id(run.id)
    assert [item.sample_id for item in persisted] == ["one", "two", "three"]
    assert persisted[1].ttft_ms == 12.5
    assert "sensitive-value" not in (persisted[2].provider_error_message or "")


def test_bulk_sample_failure_rolls_back_entire_transaction(
    repositories: dict[str, Any],
) -> None:
    run = create_run(repositories, "-rollback")
    with pytest.raises(UniquenessConflictError):
        repositories["samples"].add_many(
            run.id, [sample("duplicate"), sample("duplicate")]
        )
    assert repositories["samples"].list_by_run_id(run.id) == []


def create_rag_run(repositories: dict[str, Any], suffix: str = "-rag") -> Any:
    _, model, _ = create_dependencies(repositories, suffix)
    dataset = repositories["datasets"].create(
        name=f"rag-suite{suffix}",
        source_type="uploaded",
        source_uri=f"upload://sha256/{'b' * 64}.json",
        revision=None,
        split="test",
        task_type="rag",
        adapter_type="rag_suite_json_v1",
        license=None,
        checksum=f"sha256:{'b' * 64}",
    )
    return repositories["runs"].create_queued(
        experiment_name="rag",
        model_id=model.id,
        dataset_id=dataset.id,
        resolved_config={"schema_version": 1},
        config_hash="c" * 64,
        seed=None,
        sample_count=2,
        artifact_directory="outputs/api/rag",
        task_type="rag",
    )


def rag_case(query_id: str, **changes: Any) -> RagCaseResultCreate:
    values: dict[str, Any] = {
        "query_id": query_id,
        "answerable": True,
        "status": "completed",
        "retrieved_chunk_ids": ["a", "b"],
        "context_chunk_ids": ["a"],
        "raw_response": '{"answer": "x", "citations": ["a"], "abstained": false}',
        "finish_reason": "stop",
        "parsed_answer": {"answer": "x", "citations": ["a"], "abstained": False},
        "evaluation": {"answer_exact_match": True},
        "input_tokens": 10,
        "output_tokens": 5,
        "retrieval_latency_ms": 1.5,
        "generation_latency_ms": 20.0,
    }
    values.update(changes)
    return RagCaseResultCreate(**values)


def test_runs_default_to_multiple_choice(repositories: dict[str, Any]) -> None:
    run = create_run(repositories)
    assert run.task_type is TaskType.MULTIPLE_CHOICE
    assert run.seed == 42


def test_rag_run_has_no_seed_and_persists_case_results(
    repositories: dict[str, Any],
) -> None:
    run = create_rag_run(repositories)
    assert run.task_type is TaskType.RAG
    assert run.seed is None

    stored = repositories["rag_cases"].add_many(
        run.id,
        [
            rag_case("q1", scenario_type="single_hop"),
            rag_case(
                "q2",
                answerable=False,
                status="invalid_response",
                failure_code="abstention_with_content",
                parsed_answer=None,
                evaluation=None,
            ),
        ],
    )
    assert [item.query_id for item in stored] == ["q1", "q2"]
    listed = repositories["rag_cases"].list_by_run_id(run.id)
    assert listed == stored
    assert listed[0].context_chunk_ids == ["a"]
    assert listed[1].failure_code == "abstention_with_content"
    assert listed[0].scenario_type == "single_hop"
    assert listed[1].scenario_type is None


def test_rag_case_results_are_atomic_and_unique(repositories: dict[str, Any]) -> None:
    run = create_rag_run(repositories)
    with pytest.raises(UniquenessConflictError):
        repositories["rag_cases"].add_many(run.id, [rag_case("q1"), rag_case("q1")])
    assert repositories["rag_cases"].list_by_run_id(run.id) == []


def test_rag_case_results_require_a_rag_run(repositories: dict[str, Any]) -> None:
    run = create_run(repositories)
    with pytest.raises(ValueError, match="RAG run"):
        repositories["rag_cases"].add_many(run.id, [rag_case("q1")])


def test_run_task_type_must_match_dataset(repositories: dict[str, Any]) -> None:
    _, model, dataset = create_dependencies(repositories)
    with pytest.raises(ValueError, match="does not match"):
        repositories["runs"].create_queued(
            experiment_name="mismatch",
            model_id=model.id,
            dataset_id=dataset.id,
            resolved_config={},
            config_hash="d" * 64,
            seed=None,
            sample_count=1,
            artifact_directory="outputs",
            task_type="rag",
        )


def test_multiple_choice_runs_require_a_seed(repositories: dict[str, Any]) -> None:
    _, model, dataset = create_dependencies(repositories)
    with pytest.raises(ValueError, match="require a seed"):
        repositories["runs"].create_queued(
            experiment_name="no-seed",
            model_id=model.id,
            dataset_id=dataset.id,
            resolved_config={},
            config_hash="e" * 64,
            seed=None,
            sample_count=1,
            artifact_directory="outputs",
        )


def create_tool_run(repositories: dict[str, Any], suffix: str = "-tool") -> Any:
    _, model, _ = create_dependencies(repositories, suffix)
    dataset = repositories["datasets"].create(
        name=f"tool-suite{suffix}",
        source_type="uploaded",
        source_uri=f"upload://sha256/{'e' * 64}.json",
        revision=None,
        split="test",
        task_type="tool_use",
        adapter_type="tool_suite_json_v1",
        license=None,
        checksum=f"sha256:{'e' * 64}",
    )
    return repositories["runs"].create_queued(
        experiment_name="tool",
        model_id=model.id,
        dataset_id=dataset.id,
        resolved_config={"schema_version": 1},
        config_hash="f" * 64,
        seed=None,
        sample_count=3,
        artifact_directory="outputs/api/tool",
        task_type="tool_use",
    )


def tool_case(case_id: str, **changes: Any) -> ToolCaseResultCreate:
    values: dict[str, Any] = {
        "case_id": case_id,
        "tool_necessity": "required",
        "stop_reason": "final_response",
        "completed": True,
        "tool_sequence_match": True,
        "arguments_match": True,
        "final_answer_match": True,
        "matched_trajectory_index": 0,
        "accepted_trajectory_count": 1,
        "trajectory_error": None,
        "requested_tool_call_count": 1,
        "executed_tool_call_count": 1,
        "successful_tool_call_count": 1,
        "provider_turn_count": 2,
        "provider_outcomes": [
            {
                "status": "succeeded",
                "error_code": None,
                "normalization_error_code": None,
                "loop_latency_ms": 1.25,
            },
            {
                "status": "succeeded",
                "error_code": None,
                "normalization_error_code": None,
                "loop_latency_ms": None,
            },
        ],
        "tool_outcomes": [
            {
                "call_id": "c1",
                "tool_name": "calculator",
                "status": "succeeded",
                "error_code": None,
                "loop_latency_ms": 0.5,
            }
        ],
        "provider_telemetry": [None, {"input_tokens": 3, "output_tokens": None}],
    }
    values.update(changes)
    return ToolCaseResultCreate(**values)


def test_tool_run_has_no_seed_and_persists_cases_one_at_a_time(
    repositories: dict[str, Any],
) -> None:
    run = create_tool_run(repositories)
    assert run.task_type is TaskType.TOOL_USE
    assert run.seed is None

    first = repositories["tool_cases"].add(run.id, tool_case("z-first"))
    second = repositories["tool_cases"].add(
        run.id,
        tool_case(
            "a-second",
            stop_reason="provider_failed",
            completed=False,
            tool_sequence_match=False,
            arguments_match=None,
            final_answer_match=None,
            matched_trajectory_index=None,
            trajectory_error="missing_tool_call",
            requested_tool_call_count=0,
            executed_tool_call_count=0,
            successful_tool_call_count=0,
            provider_turn_count=1,
            provider_outcomes=[],
            tool_outcomes=[],
            provider_telemetry=[None],
        ),
    )
    third = repositories["tool_cases"].add(run.id, tool_case("m-third"))

    listed = repositories["tool_cases"].list_by_run_id(run.id)
    # Insertion (execution) order, not case_id order.
    assert [item.case_id for item in listed] == ["z-first", "a-second", "m-third"]
    assert listed == [first, second, third]
    assert listed[0].provider_outcomes[1]["loop_latency_ms"] is None
    assert listed[0].provider_telemetry == [
        None,
        {"input_tokens": 3, "output_tokens": None},
    ]
    assert listed[1].arguments_match is None
    assert listed[1].final_answer_match is None
    assert listed[1].trajectory_error == "missing_tool_call"


def test_tool_case_results_are_unique_per_run(repositories: dict[str, Any]) -> None:
    run = create_tool_run(repositories)
    repositories["tool_cases"].add(run.id, tool_case("c1"))
    with pytest.raises(UniquenessConflictError):
        repositories["tool_cases"].add(run.id, tool_case("c1"))
    assert [item.case_id for item in repositories["tool_cases"].list_by_run_id(run.id)] == [
        "c1"
    ]


def test_tool_case_results_require_a_tool_run(repositories: dict[str, Any]) -> None:
    run = create_rag_run(repositories)
    with pytest.raises(ValueError, match="tool-use run"):
        repositories["tool_cases"].add(run.id, tool_case("c1"))
    with pytest.raises(RecordNotFoundError):
        repositories["tool_cases"].add(999_999, tool_case("c1"))
    with pytest.raises(RecordNotFoundError):
        repositories["tool_cases"].list_by_run_id(999_999)


def test_tool_case_result_create_is_strict() -> None:
    with pytest.raises(ValidationError):
        tool_case("c1", unknown=True)
    with pytest.raises(ValidationError):
        ToolCaseResultCreate(case_id="c1")


def test_tool_run_task_type_must_match_dataset(repositories: dict[str, Any]) -> None:
    run = create_rag_run(repositories)
    with pytest.raises(ValueError, match="does not match"):
        repositories["runs"].create_queued(
            experiment_name="mismatch",
            model_id=run.model_id,
            dataset_id=run.dataset_id,
            resolved_config={},
            config_hash="d" * 64,
            seed=None,
            sample_count=1,
            artifact_directory="outputs",
            task_type="tool_use",
        )
