"""Build a tool-use run configuration from registered resources.

Clients choose registered model and dataset IDs, the per-case wall-time
budget and the runtime. Endpoint URLs, model identifiers, storage keys and
output paths come from the server. The API runs the built-in local toolset
only: the MCP runtime stays CLI-only and is rejected here, before any
registration is read.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import ValidationError

from ..dataset_ingestion import TOOL_SUITE_ADAPTER_TYPE
from ..db.records import DatasetRecord, ModelRecord, ProviderEndpointRecord
from ..run_resolution import RunConfigResolutionError
from .run_config import ToolRunConfig

DEFAULT_MAX_OUTPUT_TOKENS = 512
DEFAULT_TIMEOUT_SECONDS = 30.0

type ToolRunRequestErrorCode = Literal[
    "invalid_tool_run_request", "mcp_runtime_unsupported"
]


class ToolRunRequestError(ValueError):
    """Raised when client-selected tool-run settings are invalid together."""

    def __init__(
        self,
        message: str,
        *,
        code: ToolRunRequestErrorCode = "invalid_tool_run_request",
    ) -> None:
        super().__init__(message)
        self.code = code


class EndpointReader(Protocol):
    def get_by_id(self, endpoint_id: int) -> ProviderEndpointRecord: ...


class ModelReader(Protocol):
    def get_by_id(self, model_id: int) -> ModelRecord: ...


class DatasetReader(Protocol):
    def get_by_id(self, dataset_id: int) -> DatasetRecord: ...


@dataclass(frozen=True)
class ToolRunRequest:
    experiment_name: str
    model_id: int
    dataset_id: int
    max_wall_time_seconds: float
    runtime: str = "local"


@dataclass(frozen=True)
class ResolvedToolRun:
    experiment_name: str
    endpoint: ProviderEndpointRecord
    model: ModelRecord
    dataset: DatasetRecord
    config: ToolRunConfig


class RegisteredToolRunConfigResolver:
    def __init__(
        self,
        *,
        endpoints: EndpointReader,
        models: ModelReader,
        datasets: DatasetReader,
        output_root: Path,
    ) -> None:
        self._endpoints = endpoints
        self._models = models
        self._datasets = datasets
        self._output_root = output_root

    def resolve(self, request: ToolRunRequest) -> ResolvedToolRun:
        if request.runtime != "local":
            raise ToolRunRequestError(
                "The MCP runtime is available from the CLI only.",
                code="mcp_runtime_unsupported",
            )
        model = self._models.get_by_id(request.model_id)
        endpoint = self._endpoints.get_by_id(model.endpoint_id)
        dataset = self._datasets.get_by_id(request.dataset_id)
        validate_registrations(endpoint, model, dataset)

        values: dict[str, Any] = {
            "schema_version": 1,
            # The opaque storage key; the worker verifies and resolves it.
            "suite_path": dataset.source_uri,
            "max_wall_time_seconds": request.max_wall_time_seconds,
            "output_dir": str(self._output_root / "tool"),
            "runtime": "local",
        }
        if endpoint.provider_type.value == "mock":
            values["provider"] = "synthetic"
        else:
            values["provider"] = "openai_compatible"
            values["model"] = _model_values(endpoint, model)

        try:
            config = ToolRunConfig.model_validate(values)
        except ValidationError:
            # Includes a registered timeout above the requested wall time.
            raise ToolRunRequestError("Tool run settings are invalid.") from None

        return ResolvedToolRun(
            experiment_name=request.experiment_name,
            endpoint=endpoint,
            model=model,
            dataset=dataset,
            config=config,
        )


def validate_registrations(
    endpoint: ProviderEndpointRecord, model: ModelRecord, dataset: DatasetRecord
) -> None:
    if not (endpoint.is_active and model.is_active and dataset.is_active):
        raise RunConfigResolutionError("Registered resources must be active")
    if model.endpoint_id != endpoint.id:
        raise RunConfigResolutionError("Model does not belong to the endpoint")
    if endpoint.provider_type.value not in {"mock", "openai_compatible"}:
        raise RunConfigResolutionError(
            "Tool runs support mock and OpenAI-compatible endpoints only"
        )
    if endpoint.credential_env_var is not None:
        raise RunConfigResolutionError("Tool runs do not support credentials")
    if (
        dataset.task_type != "tool_use"
        or dataset.source_type != "uploaded"
        or dataset.adapter_type != TOOL_SUITE_ADAPTER_TYPE
        or dataset.checksum is None
    ):
        raise RunConfigResolutionError("Dataset is not an uploaded tool suite")


def _model_values(
    endpoint: ProviderEndpointRecord, model: ModelRecord
) -> dict[str, Any]:
    defaults = model.default_generation_config_json
    temperature = defaults.get("temperature", 0)
    if temperature != 0:
        raise RunConfigResolutionError("Tool runs use temperature zero")
    return {
        "provider": "openai_compatible",
        "endpoint_alias": endpoint.name,
        "model_id": model.model_identifier,
        "base_url": endpoint.base_url,
        "temperature": 0,
        "max_output_tokens": defaults.get(
            "max_output_tokens", DEFAULT_MAX_OUTPUT_TOKENS
        ),
        "timeout_seconds": defaults.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS),
    }
