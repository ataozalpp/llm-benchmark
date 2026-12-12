"""Tool suites stored as JSON files (``tool_suite_json_v1``).

A suite file carries the same scenario fields as the built-in example suites
and as the run manifest's suite snapshot, so identical content produces an
identical ``suite_hash``. The run-level wall-time budget is not part of the
file. Every listed tool must be a registered built-in tool, and each expected
call's arguments must validate against that tool's argument model, so an
accepted trajectory that can never match is rejected at load time.

This module imports neither the MCP SDK nor the database layer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator

from llm_benchmark.tool_use.builtin_tools import create_example_tool_registry
from llm_benchmark.tool_use.evaluation import (
    ExpectedToolCall,
    ExpectedTrajectory,
    ToolEvaluationCase,
    ToolNecessity,
)
from llm_benchmark.tool_use.loop import ToolLoopPolicy
from llm_benchmark.tool_use.runtime import ToolRegistry
from llm_benchmark.tool_use.scenarios import ToolScenario

TOOL_SUITE_FILE_SCHEMA_VERSION = 1
MAX_TOOL_SUITE_BYTES = 1024 * 1024
MAX_TOOL_SUITE_CASES = 1000


class ToolSuiteFileError(ValueError):
    """The suite file is unreadable or invalid; the message never echoes content."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class _ExpectedCall(_Strict):
    name: StrictStr
    arguments: dict[str, object]


class _Policy(_Strict):
    max_provider_turns: StrictInt
    max_tool_calls: StrictInt


class _Case(_Strict):
    case_id: StrictStr
    user_text: StrictStr
    available_tools: list[StrictStr] = Field(min_length=1)
    policy: _Policy
    tool_necessity: Literal["required", "not_needed"]
    accepted_trajectories: list[list[_ExpectedCall]] = Field(min_length=1)
    expected_final_text: StrictStr


class _Suite(_Strict):
    schema_version: StrictInt
    suite_id: StrictStr = Field(
        min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
    )
    cases: list[_Case] = Field(min_length=1, max_length=MAX_TOOL_SUITE_CASES)

    @field_validator("schema_version")
    @classmethod
    def validate_version(cls, value: int) -> int:
        if value != TOOL_SUITE_FILE_SCHEMA_VERSION:
            raise ValueError("Unsupported tool suite version.")
        return value


@dataclass(frozen=True)
class LoadedToolSuite:
    """Scenarios of one suite plus the label recorded as the manifest ``suite``."""

    suite_id: str
    scenarios: tuple[ToolScenario, ...]


def load_tool_suite_file(
    path: Path, *, registry: ToolRegistry | None = None
) -> LoadedToolSuite:
    """Load and validate a ``tool_suite_json_v1`` file."""
    try:
        with Path(path).open("rb") as stream:
            raw = stream.read(MAX_TOOL_SUITE_BYTES + 1)
        if len(raw) > MAX_TOOL_SUITE_BYTES:
            raise ValueError("Suite too large.")
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
        return parse_tool_suite(payload, registry=registry)
    except (OSError, TypeError, ValueError, RecursionError):
        raise ToolSuiteFileError("Invalid tool suite file.") from None


def parse_tool_suite(
    payload: object, *, registry: ToolRegistry | None = None
) -> LoadedToolSuite:
    """Validate an already decoded suite document."""
    tools = create_example_tool_registry() if registry is None else registry
    data = _Suite.model_validate(payload)
    scenarios = tuple(_scenario(case, tools) for case in data.cases)
    case_ids = [scenario.case_id for scenario in scenarios]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("Duplicate case IDs.")
    return LoadedToolSuite(suite_id=data.suite_id, scenarios=scenarios)


def _scenario(case: _Case, registry: ToolRegistry) -> ToolScenario:
    for name in case.available_tools:
        if registry.get(name) is None:
            raise ValueError("Unknown tool.")
    trajectories = tuple(
        ExpectedTrajectory(tuple(_expected_call(call, registry) for call in calls))
        for calls in case.accepted_trajectories
    )
    return ToolScenario(
        user_text=case.user_text,
        available_tools=tuple(case.available_tools),
        policy=ToolLoopPolicy(
            max_provider_turns=case.policy.max_provider_turns,
            max_tool_calls=case.policy.max_tool_calls,
        ),
        evaluation=ToolEvaluationCase(
            case_id=case.case_id,
            tool_necessity=ToolNecessity(case.tool_necessity),
            accepted_trajectories=trajectories,
            expected_final_text=case.expected_final_text,
        ),
    )


def _expected_call(call: _ExpectedCall, registry: ToolRegistry) -> ExpectedToolCall:
    registration = registry.get(call.name)
    if registration is None:
        raise ValueError("Unknown tool.")
    # A call the tool would reject as invalid arguments can never be matched.
    registration.argument_model.model_validate(call.arguments)
    return ExpectedToolCall(tool_name=call.name, arguments=call.arguments)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key.")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise ValueError("Non-finite JSON number.")
