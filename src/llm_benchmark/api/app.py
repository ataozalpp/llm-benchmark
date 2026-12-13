"""FastAPI application factory for the registry API."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from llm_benchmark.application import RegistrationMismatchError
from llm_benchmark.config import RunConfig
from llm_benchmark.dataset_adapters import DatasetAdapterError
from llm_benchmark.dataset_storage import (
    DatasetFileTooLargeError,
    DatasetFinalizationError,
    DatasetStorageWriteError,
    DatasetStreamError,
    LocalDatasetStorage,
    UnsupportedDatasetFormatError,
)
from llm_benchmark.datasets import DatasetLoader
from llm_benchmark.db.errors import (
    InactiveDependencyError,
    RecordNotFoundError,
    RepositoryError,
    UniquenessConflictError,
)
from llm_benchmark.db.registry import RegistryRepositories, create_registry_repositories
from llm_benchmark.rag.embedding_profiles import (
    embeddings_available,
    load_embedding_profiles,
)
from llm_benchmark.rag.run_preflight import (
    EmbeddingsUnavailableError,
    RagRunGuardrailPolicy,
)
from llm_benchmark.rag.run_resolution import RagRunRequestError
from llm_benchmark.retrieval.run_config import DenseEmbeddingConfig
from llm_benchmark.run_artifacts import (
    ArtifactPathRejectedError,
    TraceNotFoundError,
    TraceTooLargeError,
    TraceUnreadableError,
    UnsupportedTraceSchemaError,
)
from llm_benchmark.run_preflight import (
    DatasetPreflightError,
    RunApiGuardrailPolicy,
    RunGuardrailViolationError,
    RunSelectionValidationError,
)
from llm_benchmark.run_resolution import RunConfigResolutionError
from llm_benchmark.runner import PipelineExecution, execute_benchmark
from llm_benchmark.tool_use.run_preflight import ToolRunGuardrailPolicy
from llm_benchmark.tool_use.run_resolution import ToolRunRequestError

from .comparison_common import ComparisonRequestError
from .cors import cors_origins_from_env, install_cors


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]


def create_app(
    registry: RegistryRepositories | None = None,
    *,
    registry_factory: Callable[[], RegistryRepositories] = create_registry_repositories,
    benchmark_executor: Callable[[RunConfig], PipelineExecution] = execute_benchmark,
    run_output_root: Path = Path("outputs/api"),
    dataset_storage_root: Path = Path("runtime/datasets"),
    run_guardrail_policy: RunApiGuardrailPolicy | None = None,
    rag_guardrail_policy: RagRunGuardrailPolicy | None = None,
    tool_guardrail_policy: ToolRunGuardrailPolicy | None = None,
    embedding_profiles: dict[str, DenseEmbeddingConfig] | None = None,
    embeddings_check: Callable[[], bool] = embeddings_available,
    cors_origins: tuple[str, ...] | None = None,
) -> FastAPI:
    app = FastAPI(title="LLM Benchmark Registry API", version="1.0.0")
    app.state.registry = registry
    app.state.registry_factory = registry_factory
    app.state.registry_lock = Lock()
    app.state.run_output_root = run_output_root
    app.state.dataset_storage_root = dataset_storage_root
    dataset_loader = DatasetLoader(LocalDatasetStorage(dataset_storage_root)).load
    app.state.dataset_loader = dataset_loader
    app.state.benchmark_executor = (
        partial(execute_benchmark, dataset_loader=dataset_loader)
        if benchmark_executor is execute_benchmark
        else benchmark_executor
    )
    app.state.run_guardrail_policy = run_guardrail_policy or RunApiGuardrailPolicy()
    app.state.rag_guardrail_policy = rag_guardrail_policy or RagRunGuardrailPolicy()
    app.state.tool_guardrail_policy = tool_guardrail_policy or ToolRunGuardrailPolicy()
    app.state.embedding_profiles = (
        load_embedding_profiles() if embedding_profiles is None else embedding_profiles
    )
    app.state.embeddings_check = embeddings_check
    install_cors(app, cors_origins_from_env() if cors_origins is None else cors_origins)
    _install_exception_handlers(app)

    from .routes import router

    app.include_router(router)

    @app.get("/health", response_model=HealthResponse, tags=["health"])
    def health() -> HealthResponse:
        # Liveness only: it never touches the database.
        return HealthResponse(status="ok")

    return app


def _install_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def request_validation(
        _: Request, error: RequestValidationError
    ) -> JSONResponse:
        safe_errors = [
            {
                "loc": list(item.get("loc", ())),
                "msg": item.get("msg", "Invalid request"),
                "type": item.get("type", "validation_error"),
            }
            for item in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": safe_errors})

    @app.exception_handler(DatasetFileTooLargeError)
    async def dataset_file_too_large(
        _: Request,
        __: DatasetFileTooLargeError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=413,
            content={
                "detail": ("Dataset exceeds the upload size limit"),
                "code": "dataset_file_too_large",
            },
        )

    @app.exception_handler(UnsupportedDatasetFormatError)
    async def unsupported_dataset_format(
        _: Request,
        __: UnsupportedDatasetFormatError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=415,
            content={
                "detail": "Dataset format is unsupported",
                "code": "unsupported_dataset_format",
            },
        )

    @app.exception_handler(DatasetAdapterError)
    async def invalid_uploaded_dataset(
        _: Request,
        __: DatasetAdapterError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Uploaded dataset is invalid",
                "code": "invalid_uploaded_dataset",
            },
        )

    @app.exception_handler(DatasetStreamError)
    async def dataset_stream_failed(
        _: Request,
        __: DatasetStreamError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "detail": ("Dataset upload could not be read"),
                "code": "dataset_stream_failed",
            },
        )

    @app.exception_handler(DatasetStorageWriteError)
    @app.exception_handler(DatasetFinalizationError)
    async def dataset_storage_failed(
        _: Request,
        __: (DatasetStorageWriteError | DatasetFinalizationError),
    ) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Dataset storage failed",
                "code": "dataset_storage_failed",
            },
        )

    @app.exception_handler(RecordNotFoundError)
    async def record_not_found(
        _: Request,
        error: RecordNotFoundError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={
                "detail": (f"{error.entity} record was not found"),
                "record_id": error.record_id,
            },
        )

    @app.exception_handler(ComparisonRequestError)
    async def comparison_request_invalid(
        _: Request, error: ComparisonRequestError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=error.status_code,
            content={"detail": error.detail, "code": error.code},
        )

    @app.exception_handler(TraceNotFoundError)
    async def trace_not_found(_: Request, __: TraceNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"detail": "Run has no trace", "code": "trace_not_found"},
        )

    def trace_conflict(
        detail: str, code: str, found_schema_version: int | None = None
    ) -> JSONResponse:
        # Bodies never carry a path or the stored directory.
        return JSONResponse(
            status_code=409,
            content={
                "detail": detail,
                "code": code,
                "found_schema_version": found_schema_version,
            },
        )

    @app.exception_handler(UnsupportedTraceSchemaError)
    async def unsupported_trace_schema(
        _: Request, error: UnsupportedTraceSchemaError
    ) -> JSONResponse:
        return trace_conflict(
            "Run trace uses an unsupported schema version; only version 2 is served",
            "unsupported_trace_schema_version",
            error.found_version,
        )

    @app.exception_handler(TraceUnreadableError)
    async def trace_unreadable(_: Request, __: TraceUnreadableError) -> JSONResponse:
        return trace_conflict("Run trace is unreadable", "trace_unreadable")

    @app.exception_handler(TraceTooLargeError)
    async def trace_too_large(_: Request, __: TraceTooLargeError) -> JSONResponse:
        return trace_conflict("Run trace exceeds the read limit", "trace_too_large")

    @app.exception_handler(ArtifactPathRejectedError)
    async def artifact_path_rejected(
        _: Request, __: ArtifactPathRejectedError
    ) -> JSONResponse:
        return trace_conflict(
            "Run artifact location was rejected", "artifact_path_rejected"
        )

    @app.exception_handler(UniquenessConflictError)
    async def uniqueness_conflict(
        _: Request, __: UniquenessConflictError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=409, content={"detail": "Resource already exists"}
        )

    @app.exception_handler(InactiveDependencyError)
    async def inactive_dependency(
        _: Request, error: InactiveDependencyError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={
                "detail": f"{error.entity} is inactive",
                "record_id": error.record_id,
            },
        )

    @app.exception_handler(RunConfigResolutionError)
    async def run_config_resolution(
        _: Request, __: RunConfigResolutionError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={"detail": "Registered run configuration is invalid"},
        )

    @app.exception_handler(RegistrationMismatchError)
    async def registration_mismatch(
        _: Request, __: RegistrationMismatchError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={"detail": "Run configuration conflicts with registrations"},
        )

    @app.exception_handler(RunGuardrailViolationError)
    async def run_guardrail_violation(
        _: Request, __: RunGuardrailViolationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Run request exceeds the synchronous API limits",
                "code": "run_guardrail_violation",
            },
        )

    @app.exception_handler(RunSelectionValidationError)
    async def run_selection_invalid(
        _: Request, __: RunSelectionValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Requested dataset selection is invalid",
                "code": "invalid_dataset_selection",
            },
        )

    @app.exception_handler(DatasetPreflightError)
    async def dataset_preflight_failed(
        _: Request, __: DatasetPreflightError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={
                "detail": "Registered dataset is unavailable for preflight",
                "code": "dataset_preflight_failed",
            },
        )

    @app.exception_handler(RagRunRequestError)
    async def rag_run_request_invalid(
        _: Request, __: RagRunRequestError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "detail": "RAG run settings are invalid",
                "code": "invalid_rag_run_request",
            },
        )

    @app.exception_handler(ToolRunRequestError)
    async def tool_run_request_invalid(
        _: Request, error: ToolRunRequestError
    ) -> JSONResponse:
        detail = (
            "The MCP runtime is available from the CLI only"
            if error.code == "mcp_runtime_unsupported"
            else "Tool run settings are invalid"
        )
        return JSONResponse(
            status_code=422, content={"detail": detail, "code": error.code}
        )

    @app.exception_handler(EmbeddingsUnavailableError)
    async def embeddings_unavailable(
        _: Request, __: EmbeddingsUnavailableError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={
                "detail": "Dense and hybrid retrieval are not installed on this server",
                "code": "embeddings_unavailable",
            },
        )

    @app.exception_handler(RepositoryError)
    async def repository_failure(_: Request, __: RepositoryError) -> JSONResponse:
        return JSONResponse(
            status_code=500, content={"detail": "Registry persistence failed"}
        )

    @app.exception_handler(Exception)
    async def unexpected_failure(_: Request, __: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500, content={"detail": "Internal server error"}
        )
