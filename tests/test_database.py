from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from pydantic import ValidationError
from sqlalchemy import Enum as SqlEnum
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from llm_benchmark.db import (
    DATABASE_URL_ENV,
    DEFAULT_DATABASE_URL,
    Base,
    create_db_engine,
    create_session_factory,
    get_database_url,
)
from llm_benchmark.db.models import ProviderEndpoint, RegisteredModel
from llm_benchmark.db.schemas import ModelCapabilities

EXPECTED_TABLES = {
    "provider_endpoints",
    "models",
    "datasets",
    "benchmark_runs",
    "sample_results",
    "rag_case_results",
    "tool_case_results",
}
HEAD_REVISION = "20261212_0004"


def sqlite_url(path: Path) -> str:
    return f"sqlite:///{path.as_posix()}"


def alembic_config(database_url: str) -> Config:
    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", database_url)
    return config


def test_database_url_uses_runtime_default_and_environment_override() -> None:
    assert get_database_url({}) == DEFAULT_DATABASE_URL
    assert (
        get_database_url({DATABASE_URL_ENV: "sqlite:///custom.db"})
        == "sqlite:///custom.db"
    )


def test_database_imports_do_not_create_runtime_files(tmp_path: Path) -> None:
    environment = os.environ.copy()
    environment.pop(DATABASE_URL_ENV, None)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import llm_benchmark.db; import llm_benchmark.db.models; import llm_benchmark.db.engine",
        ],
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert not (tmp_path / "runtime").exists()
    assert not list(tmp_path.glob("*.db"))
    assert not list(tmp_path.glob("*.sqlite*"))


def test_engine_session_and_sqlite_foreign_keys(tmp_path: Path) -> None:
    engine = create_db_engine(sqlite_url(tmp_path / "session.sqlite"))
    Base.metadata.create_all(engine)

    with engine.connect() as connection:
        assert connection.scalar(text("PRAGMA foreign_keys")) == 1

    session_factory = create_session_factory(engine)
    with session_factory() as session:
        endpoint = ProviderEndpoint(
            name="local-test",
            provider_type="lm_studio_native",
            base_url="http://127.0.0.1:1234",
        )
        session.add(endpoint)
        session.commit()
        assert endpoint.id is not None

    with session_factory() as session:
        session.add(
            RegisteredModel(
                name="orphan",
                model_identifier="missing-endpoint-model",
                endpoint_id=999_999,
                reasoning_policy="unsupported",
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()


def test_initial_migration_creates_registry_schema(tmp_path: Path) -> None:
    database_url = sqlite_url(tmp_path / "migration.sqlite")
    config = alembic_config(database_url)

    command.upgrade(config, "head")

    engine = create_db_engine(database_url)
    inspector = inspect(engine)
    assert EXPECTED_TABLES <= set(inspector.get_table_names())

    with engine.connect() as connection:
        revision = connection.scalar(text("SELECT version_num FROM alembic_version"))
    assert revision == HEAD_REVISION


def test_alembic_honors_database_url_environment_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database_path = tmp_path / "environment-selected.sqlite"
    database_url = sqlite_url(database_path)

    monkeypatch.setenv(DATABASE_URL_ENV, database_url)

    config = Config("alembic.ini")
    command.upgrade(config, "head")

    assert database_path.exists()

    engine = create_db_engine(database_url)
    try:
        inspector = inspect(engine)
        assert EXPECTED_TABLES <= set(inspector.get_table_names())

        with engine.connect() as connection:
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )
        assert revision == HEAD_REVISION
    finally:
        engine.dispose()


def test_initial_migration_supports_upgrade_downgrade_reupgrade(tmp_path: Path) -> None:
    database_url = sqlite_url(tmp_path / "migration-cycle.sqlite")
    config = alembic_config(database_url)

    command.upgrade(config, "head")
    assert EXPECTED_TABLES <= set(
        inspect(create_db_engine(database_url)).get_table_names()
    )

    command.downgrade(config, "base")
    assert EXPECTED_TABLES.isdisjoint(
        inspect(create_db_engine(database_url)).get_table_names()
    )

    command.upgrade(config, "head")
    assert EXPECTED_TABLES <= set(
        inspect(create_db_engine(database_url)).get_table_names()
    )


def test_migration_has_expected_foreign_keys_and_uniqueness(tmp_path: Path) -> None:
    database_url = sqlite_url(tmp_path / "constraints.sqlite")
    config = alembic_config(database_url)
    command.upgrade(config, "head")

    inspector = inspect(create_db_engine(database_url))

    model_foreign_keys = inspector.get_foreign_keys("models")
    assert {
        (item["referred_table"], tuple(item["constrained_columns"]))
        for item in model_foreign_keys
    } == {("provider_endpoints", ("endpoint_id",))}

    run_foreign_keys = inspector.get_foreign_keys("benchmark_runs")
    assert {
        (item["referred_table"], tuple(item["constrained_columns"]))
        for item in run_foreign_keys
    } == {
        ("datasets", ("dataset_id",)),
        ("models", ("model_id",)),
    }

    rag_foreign_keys = inspector.get_foreign_keys("rag_case_results")
    assert [
        (item["referred_table"], item["options"].get("ondelete"))
        for item in rag_foreign_keys
    ] == [("benchmark_runs", "CASCADE")]
    rag_uniques = {
        tuple(item["column_names"])
        for item in inspector.get_unique_constraints("rag_case_results")
    }
    assert ("run_id", "query_id") in rag_uniques

    result_foreign_keys = inspector.get_foreign_keys("sample_results")
    assert {
        (item["referred_table"], tuple(item["constrained_columns"]))
        for item in result_foreign_keys
    } == {("benchmark_runs", ("run_id",))}

    endpoint_uniques = {
        tuple(item["column_names"])
        for item in inspector.get_unique_constraints("provider_endpoints")
    }
    model_uniques = {
        tuple(item["column_names"])
        for item in inspector.get_unique_constraints("models")
    }
    result_uniques = {
        tuple(item["column_names"])
        for item in inspector.get_unique_constraints("sample_results")
    }
    assert ("name",) in endpoint_uniques
    assert ("endpoint_id", "model_identifier") in model_uniques
    assert ("run_id", "sample_id") in result_uniques

    result_columns = {
        item["name"]: item for item in inspector.get_columns("sample_results")
    }
    assert result_columns["ttft_ms"]["nullable"] is True
    assert result_columns["throughput_tokens_per_second"]["nullable"] is True


def test_historical_foreign_keys_do_not_cascade(tmp_path: Path) -> None:
    database_url = sqlite_url(tmp_path / "ondelete.sqlite")
    config = alembic_config(database_url)
    command.upgrade(config, "head")
    inspector = inspect(create_db_engine(database_url))

    assert inspector.get_foreign_keys("models")[0]["options"].get("ondelete") is None
    for foreign_key in inspector.get_foreign_keys("benchmark_runs"):
        assert foreign_key["options"].get("ondelete") is None
    assert (
        inspector.get_foreign_keys("sample_results")[0]["options"].get("ondelete")
        == "CASCADE"
    )


def test_registry_schema_has_no_secret_value_columns_and_uses_portable_enums(
    tmp_path: Path,
) -> None:
    forbidden_columns = {
        "api_key",
        "bearer_token",
        "password",
        "secret",
        "secret_value",
    }
    orm_columns = {
        column.name
        for table in Base.metadata.tables.values()
        for column in table.columns
    }
    assert forbidden_columns.isdisjoint(orm_columns)
    assert "credential_env_var" in orm_columns

    enum_columns = [
        column
        for table in Base.metadata.tables.values()
        for column in table.columns
        if isinstance(column.type, SqlEnum)
    ]
    assert enum_columns
    assert all(column.type.native_enum is False for column in enum_columns)
    assert all(column.type.create_constraint is True for column in enum_columns)

    database_url = sqlite_url(tmp_path / "schema-security.sqlite")
    config = alembic_config(database_url)
    command.upgrade(config, "head")
    inspector = inspect(create_db_engine(database_url))
    migration_columns = {
        column["name"]
        for table_name in EXPECTED_TABLES
        for column in inspector.get_columns(table_name)
    }
    assert forbidden_columns.isdisjoint(migration_columns)
    assert "credential_env_var" in migration_columns

    check_constraints = {
        constraint["name"]
        for table_name in ("provider_endpoints", "models", "benchmark_runs")
        for constraint in inspector.get_check_constraints(table_name)
    }
    assert any(name.endswith("_provider_type") for name in check_constraints)
    assert any(name.endswith("_reasoning_policy") for name in check_constraints)
    assert any(name.endswith("_run_status") for name in check_constraints)
    assert "ck_benchmark_runs_task_type" in check_constraints


def test_model_capabilities_validate_known_shape() -> None:
    capabilities = ModelCapabilities(reasoning_output=True, streaming=False)
    assert capabilities.reasoning_output is True
    assert capabilities.streaming is False

    with pytest.raises(ValidationError):
        ModelCapabilities(unknown_capability=True)


def test_task_type_migration_preserves_existing_runs(tmp_path: Path) -> None:
    database_url = sqlite_url(tmp_path / "task-type.sqlite")
    config = alembic_config(database_url)
    command.upgrade(config, "20260817_0001")

    engine = create_db_engine(database_url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO provider_endpoints (name, provider_type, base_url) "
                "VALUES ('e', 'mock', 'http://localhost')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO models (name, model_identifier, endpoint_id, "
                "reasoning_policy, capabilities_json, "
                "default_generation_config_json, metadata_json) "
                "VALUES ('m', 'm', 1, 'unsupported', '{}', '{}', '{}')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO datasets (name, source_type, source_uri, split, "
                "task_type, adapter_type, metadata_json) VALUES "
                "('d', 'local', 'x', 'test', 'multiple_choice', 'a', '{}')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO benchmark_runs (experiment_name, model_id, dataset_id, "
                "resolved_config_json, config_hash, seed, sample_count, "
                "artifact_directory) VALUES ('x', 1, 1, '{}', 'h', 42, 1, 'o')"
            )
        )
    engine.dispose()

    command.upgrade(config, "head")
    engine = create_db_engine(database_url)
    try:
        columns = {
            item["name"]: item for item in inspect(engine).get_columns("benchmark_runs")
        }
        assert columns["seed"]["nullable"] is True
        assert columns["status"]["nullable"] is False
        with engine.connect() as connection:
            assert connection.execute(
                text("SELECT task_type, seed FROM benchmark_runs")
            ).all() == [("multiple_choice", 42)]
            with pytest.raises(IntegrityError):
                connection.execute(text("UPDATE benchmark_runs SET task_type = 'other'"))
    finally:
        engine.dispose()


def test_downgrade_removes_rag_runs_and_restores_seed(tmp_path: Path) -> None:
    database_url = sqlite_url(tmp_path / "task-type-down.sqlite")
    config = alembic_config(database_url)
    command.upgrade(config, "head")

    engine = create_db_engine(database_url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO provider_endpoints (name, provider_type, base_url) "
                "VALUES ('e', 'mock', 'http://localhost')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO models (name, model_identifier, endpoint_id, "
                "reasoning_policy, capabilities_json, "
                "default_generation_config_json, metadata_json) "
                "VALUES ('m', 'm', 1, 'unsupported', '{}', '{}', '{}')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO datasets (name, source_type, source_uri, split, "
                "task_type, adapter_type, metadata_json) VALUES "
                "('d', 'local', 'x', 'test', 'rag', 'a', '{}')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO benchmark_runs (experiment_name, task_type, model_id, "
                "dataset_id, resolved_config_json, config_hash, seed, "
                "sample_count, artifact_directory) "
                "VALUES ('x', 'rag', 1, 1, '{}', 'h', NULL, 1, 'o')"
            )
        )
    engine.dispose()

    command.downgrade(config, "20260817_0001")
    engine = create_db_engine(database_url)
    try:
        inspector = inspect(engine)
        columns = {item["name"]: item for item in inspector.get_columns("benchmark_runs")}
        assert "task_type" not in columns
        assert columns["seed"]["nullable"] is False
        assert "rag_case_results" not in inspector.get_table_names()
        with engine.connect() as connection:
            assert connection.scalar(text("SELECT COUNT(*) FROM benchmark_runs")) == 0
    finally:
        engine.dispose()


def _insert_rag_case(engine, columns: str = "", values: str = "") -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO provider_endpoints (name, provider_type, base_url) "
                "VALUES ('e', 'mock', 'http://localhost')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO models (name, model_identifier, endpoint_id, "
                "reasoning_policy, capabilities_json, "
                "default_generation_config_json, metadata_json) "
                "VALUES ('m', 'm', 1, 'unsupported', '{}', '{}', '{}')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO datasets (name, source_type, source_uri, split, "
                "task_type, adapter_type, metadata_json) VALUES "
                "('d', 'local', 'x', 'test', 'rag', 'a', '{}')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO benchmark_runs (experiment_name, task_type, model_id, "
                "dataset_id, resolved_config_json, config_hash, seed, "
                "sample_count, artifact_directory) "
                "VALUES ('x', 'rag', 1, 1, '{}', 'h', NULL, 1, 'o')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO rag_case_results (run_id, query_id, answerable, status, "
                f"retrieved_chunk_ids, context_chunk_ids{columns}) "
                f"VALUES (1, 'q1', 1, 'completed', '[]', '[]'{values})"
            )
        )


def test_scenario_type_migration_upgrade_downgrade_reupgrade(tmp_path: Path) -> None:
    database_url = sqlite_url(tmp_path / "scenario-type.sqlite")
    config = alembic_config(database_url)
    command.upgrade(config, "20261110_0002")

    engine = create_db_engine(database_url)
    _insert_rag_case(engine)
    engine.dispose()

    # Existing rows survive the upgrade without a type.
    command.upgrade(config, "head")
    engine = create_db_engine(database_url)
    try:
        columns = {
            item["name"]: item
            for item in inspect(engine).get_columns("rag_case_results")
        }
        assert columns["scenario_type"]["nullable"] is True
        with engine.begin() as connection:
            assert connection.execute(
                text("SELECT query_id, scenario_type FROM rag_case_results")
            ).all() == [("q1", None)]
            connection.execute(
                text("UPDATE rag_case_results SET scenario_type = 'multi_hop'")
            )
    finally:
        engine.dispose()

    command.downgrade(config, "20261110_0002")
    engine = create_db_engine(database_url)
    try:
        columns = {
            item["name"] for item in inspect(engine).get_columns("rag_case_results")
        }
        assert "scenario_type" not in columns
        with engine.connect() as connection:
            assert connection.scalar(text("SELECT COUNT(*) FROM rag_case_results")) == 1
    finally:
        engine.dispose()

    command.upgrade(config, "head")
    engine = create_db_engine(database_url)
    try:
        with engine.connect() as connection:
            assert connection.execute(
                text("SELECT scenario_type FROM rag_case_results")
            ).all() == [(None,)]
    finally:
        engine.dispose()


def _insert_tool_run(connection, case_id: str = "c1") -> None:
    connection.execute(
        text(
            "INSERT INTO benchmark_runs (experiment_name, task_type, model_id, "
            "dataset_id, resolved_config_json, config_hash, seed, "
            "sample_count, artifact_directory) "
            "VALUES ('tool', 'tool_use', 1, 1, '{}', 'h', NULL, 1, 'o')"
        )
    )
    run_id = connection.scalar(text("SELECT MAX(id) FROM benchmark_runs"))
    connection.execute(
        text(
            "INSERT INTO tool_case_results (run_id, case_id, tool_necessity, "
            "stop_reason, completed, tool_sequence_match, arguments_match, "
            "final_answer_match, matched_trajectory_index, "
            "accepted_trajectory_count, trajectory_error, "
            "requested_tool_call_count, executed_tool_call_count, "
            "successful_tool_call_count, provider_turn_count, provider_outcomes, "
            "tool_outcomes, provider_telemetry) VALUES (:run_id, :case_id, "
            "'required', 'final_response', 1, 1, 1, 1, 0, 1, NULL, 1, 1, 1, 2, "
            "'[]', '[]', '[null, null]')"
        ),
        {"run_id": run_id, "case_id": case_id},
    )


def _check_names(engine) -> set[str]:
    return {
        item["name"] for item in inspect(engine).get_check_constraints("benchmark_runs")
    }


def test_tool_use_migration_upgrade_downgrade_reupgrade(tmp_path: Path) -> None:
    database_url = sqlite_url(tmp_path / "tool-use.sqlite")
    config = alembic_config(database_url)
    command.upgrade(config, "20261209_0003")

    engine = create_db_engine(database_url)
    _insert_rag_case(engine, ", scenario_type", ", 'single_hop'")
    with engine.connect() as connection:
        with pytest.raises(IntegrityError):
            connection.execute(
                text("UPDATE benchmark_runs SET task_type = 'tool_use'")
            )
    engine.dispose()

    # Existing rows survive; the new value is accepted, others are not.
    command.upgrade(config, "head")
    engine = create_db_engine(database_url)
    try:
        assert {"ck_benchmark_runs_task_type", "ck_benchmark_runs_run_status"} <= (
            _check_names(engine)
        )
        with engine.begin() as connection:
            assert connection.execute(
                text("SELECT id, task_type FROM benchmark_runs")
            ).all() == [(1, "rag")]
            assert connection.execute(
                text("SELECT query_id, scenario_type FROM rag_case_results")
            ).all() == [("q1", "single_hop")]
            _insert_tool_run(connection)
        with engine.connect() as connection:
            with pytest.raises(IntegrityError):
                connection.execute(
                    text("UPDATE benchmark_runs SET task_type = 'bogus' WHERE id = 1")
                )
        with engine.connect() as connection:
            with pytest.raises(IntegrityError):
                connection.execute(
                    text("UPDATE benchmark_runs SET status = 'bogus' WHERE id = 1")
                )
    finally:
        engine.dispose()

    # Downgrading deletes tool runs and their table; RAG data stays.
    command.downgrade(config, "20261209_0003")
    engine = create_db_engine(database_url)
    try:
        assert "tool_case_results" not in inspect(engine).get_table_names()
        assert {"ck_benchmark_runs_task_type", "ck_benchmark_runs_run_status"} <= (
            _check_names(engine)
        )
        with engine.connect() as connection:
            assert connection.execute(
                text("SELECT id, task_type FROM benchmark_runs")
            ).all() == [(1, "rag")]
            assert connection.scalar(text("SELECT COUNT(*) FROM rag_case_results")) == 1
            with pytest.raises(IntegrityError):
                connection.execute(
                    text("UPDATE benchmark_runs SET task_type = 'tool_use'")
                )
    finally:
        engine.dispose()

    command.upgrade(config, "head")
    engine = create_db_engine(database_url)
    try:
        with engine.begin() as connection:
            _insert_tool_run(connection)
            assert connection.scalar(text("SELECT COUNT(*) FROM tool_case_results")) == 1
    finally:
        engine.dispose()


def test_tool_case_results_cascade_with_their_run(tmp_path: Path) -> None:
    database_url = sqlite_url(tmp_path / "tool-cascade.sqlite")
    command.upgrade(alembic_config(database_url), "head")
    engine = create_db_engine(database_url)
    _insert_rag_case(engine)
    try:
        with engine.begin() as connection:
            _insert_tool_run(connection, "a")
            with pytest.raises(IntegrityError):
                with connection.begin_nested():
                    _insert_tool_run_case(connection, run_id=2, case_id="a")
            connection.execute(text("DELETE FROM benchmark_runs WHERE id = 2"))
            assert connection.scalar(text("SELECT COUNT(*) FROM tool_case_results")) == 0
    finally:
        engine.dispose()


def _insert_tool_run_case(connection, *, run_id: int, case_id: str) -> None:
    connection.execute(
        text(
            "INSERT INTO tool_case_results (run_id, case_id, tool_necessity, "
            "stop_reason, completed, tool_sequence_match, "
            "accepted_trajectory_count, requested_tool_call_count, "
            "executed_tool_call_count, successful_tool_call_count, "
            "provider_turn_count, provider_outcomes, tool_outcomes, "
            "provider_telemetry) VALUES (:run_id, :case_id, 'not_needed', "
            "'final_response', 1, 1, 1, 0, 0, 0, 1, '[]', '[]', '[null]')"
        ),
        {"run_id": run_id, "case_id": case_id},
    )


def test_tool_use_migration_keeps_sample_results(tmp_path: Path) -> None:
    # The SQLite rebuild of benchmark_runs must not cascade into child tables.
    database_url = sqlite_url(tmp_path / "tool-use-samples.sqlite")
    config = alembic_config(database_url)
    command.upgrade(config, "20261209_0003")
    engine = create_db_engine(database_url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO provider_endpoints (name, provider_type, base_url) "
                "VALUES ('e', 'mock', 'http://localhost')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO models (name, model_identifier, endpoint_id, "
                "reasoning_policy, capabilities_json, "
                "default_generation_config_json, metadata_json) "
                "VALUES ('m', 'm', 1, 'unsupported', '{}', '{}', '{}')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO datasets (name, source_type, source_uri, split, "
                "task_type, adapter_type, metadata_json) VALUES "
                "('d', 'local', 'x', 'test', 'multiple_choice', 'a', '{}')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO benchmark_runs (experiment_name, model_id, dataset_id, "
                "resolved_config_json, config_hash, seed, sample_count, "
                "artifact_directory) VALUES ('x', 1, 1, '{}', 'h', 42, 1, 'o')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO sample_results (run_id, sample_id, request_status, "
                "parse_status, evaluation_status, is_correct) "
                "VALUES (1, 's1', 'succeeded', 'parsed', 'correct', 1)"
            )
        )
    engine.dispose()

    for target in ("head", "20261209_0003", "head"):
        if target == "head":
            command.upgrade(config, target)
        else:
            command.downgrade(config, target)
        engine = create_db_engine(database_url)
        try:
            with engine.connect() as connection:
                assert connection.execute(
                    text("SELECT run_id, sample_id FROM sample_results")
                ).all() == [(1, "s1")]
                # Application connections still enforce foreign keys.
                assert connection.scalar(text("PRAGMA foreign_keys")) == 1
        finally:
            engine.dispose()
