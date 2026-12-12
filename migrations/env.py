from __future__ import annotations

import os
from logging.config import fileConfig

from alembic import context

from llm_benchmark.db import models as registry_models  # noqa: F401
from llm_benchmark.db.base import Base
from llm_benchmark.db.engine import DATABASE_URL_ENV, create_db_engine

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def get_migration_database_url() -> str:
    if DATABASE_URL_ENV in os.environ:
        return os.environ[DATABASE_URL_ENV]
    return config.get_main_option("sqlalchemy.url")


def run_migrations_offline() -> None:
    url = get_migration_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def _require_foreign_key_integrity(connection) -> None:
    """Fail the migration (and roll it back) if a rebuild broke a reference."""
    if connection.exec_driver_sql("PRAGMA foreign_key_check").first() is not None:
        raise RuntimeError("Migration left rows with broken foreign keys.")


def run_migrations_online() -> None:
    connectable = create_db_engine(get_migration_database_url())
    try:
        with connectable.connect() as connection:
            sqlite = connection.dialect.name == "sqlite"
            if sqlite:
                # Batch migrations rebuild tables on SQLite. With foreign keys
                # on, dropping the old parent table runs ON DELETE CASCADE and
                # deletes child rows (e.g. rag_case_results). The pragma only
                # takes effect outside a transaction, so set it first.
                connection.exec_driver_sql("PRAGMA foreign_keys=OFF")
                connection.commit()
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                compare_type=True,
            )
            with context.begin_transaction():
                context.run_migrations()
                if sqlite:
                    _require_foreign_key_integrity(connection)
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
