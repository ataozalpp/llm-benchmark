"""Separate, versioned CLI configuration; MCQ config hashes are unchanged."""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictStr, model_validator

from llm_benchmark.config import ModelConfig

type ExampleToolSuiteName = Literal["example-tools-v1", "example-tools-v2"]


class ToolRunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    # Exactly one of ``suite`` (a built-in suite) and ``suite_path`` (a
    # ``tool_suite_json_v1`` file, or an upload storage key over the API).
    suite: ExampleToolSuiteName | None = "example-tools-v1"
    suite_path: StrictStr | None = None
    provider: Literal["synthetic", "openai_compatible"] = "synthetic"
    model: ModelConfig | None = None
    max_wall_time_seconds: float = Field(default=60, gt=0, le=3600, allow_inf_nan=False)
    output_dir: Path = Path("outputs/tool")
    runtime: Literal["local", "mcp_stdio"] = "local"
    mcp_profile: Literal["calculator"] | None = None

    @model_validator(mode="before")
    @classmethod
    def default_suite_for_suite_path(cls, data: Any) -> Any:
        # A suite file replaces the built-in default suite unless both are set.
        if isinstance(data, dict) and data.get("suite_path") is not None:
            if "suite" not in data:
                return {**data, "suite": None}
        return data

    @model_validator(mode="after")
    def validate_suite_source(self) -> "ToolRunConfig":
        if (self.suite is None) == (self.suite_path is None):
            raise ValueError("Select exactly one of suite and suite_path.")
        if self.suite_path is not None and (
            not self.suite_path.strip() or "\x00" in self.suite_path
        ):
            raise ValueError("suite_path must be a nonblank valid string.")
        return self

    @model_validator(mode="after")
    def validate_provider(self) -> "ToolRunConfig":
        if self.provider == "synthetic" and self.model is not None:
            raise ValueError("Synthetic runs must not include a model configuration.")
        if self.provider == "openai_compatible":
            if self.model is None or self.model.provider != "openai_compatible":
                raise ValueError(
                    "An OpenAI-compatible model configuration is required."
                )
            if self.model.timeout_seconds > self.max_wall_time_seconds:
                raise ValueError(
                    "Provider timeout must not exceed the scenario budget."
                )
        return self

    @model_validator(mode="after")
    def validate_runtime(self) -> "ToolRunConfig":
        if self.runtime == "local":
            if self.mcp_profile is not None:
                raise ValueError("Local runs must not include an MCP profile.")
        else:
            if self.mcp_profile != "calculator":
                raise ValueError("MCP stdio runs require the calculator profile.")
            if self.suite_path is not None:
                raise ValueError("MCP stdio runs use built-in suites only.")

        return self

    def identity_snapshot(self) -> dict[str, object]:
        """Config fields hashed into ``config_hash``.

        Locations are left out: ``output_dir`` and ``suite_path`` (the suite
        content is identified by ``suite_hash``). Local runs also leave out the
        runtime fields, so built-in suite configs keep their earlier hash.
        """
        excluded = {"output_dir", "suite_path"}
        if self.runtime == "local":
            excluded.update({"runtime", "mcp_profile"})
        return self.model_dump(mode="json", exclude=excluded)


def load_tool_run_config(path: Path) -> ToolRunConfig:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        config = ToolRunConfig.model_validate(payload)
        if config.suite_path is not None:
            # Relative suite paths resolve against the config file, as in RAG.
            candidate = Path(config.suite_path)
            if not candidate.is_absolute():
                candidate = path.resolve().parent / candidate
            config = config.model_copy(update={"suite_path": str(candidate.resolve())})
        return config
    except (OSError, yaml.YAMLError, ValueError):
        raise ValueError("Invalid tool-run configuration.") from None
