import copy
import json
from pathlib import Path

import pytest

from llm_benchmark.tool_use import suite_file
from llm_benchmark.tool_use.run_service import tool_suite_snapshot
from llm_benchmark.tool_use.scenarios import create_example_tool_scenarios
from llm_benchmark.tool_use.suite_file import (
    ToolSuiteFileError,
    load_tool_suite_file,
    parse_tool_suite,
)

FIXTURE = Path(__file__).resolve().parents[1] / "data/fixtures/tool/example_tools_v2.json"


def fixture_document() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def write(tmp_path: Path, document: object) -> Path:
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_fixture_matches_builtin_v2_suite_content():
    loaded = load_tool_suite_file(FIXTURE)

    assert loaded.suite_id == "example-tools-v2"
    assert tool_suite_snapshot(loaded.scenarios) == tool_suite_snapshot(
        create_example_tool_scenarios("example-tools-v2")
    )


def test_loaded_scenarios_have_no_run_level_wall_time():
    loaded = load_tool_suite_file(FIXTURE)

    assert all(case.policy.max_wall_time_seconds is None for case in loaded.scenarios)


def mutate(path: str, value):
    def apply(document):
        target = document
        keys = path.split(".")
        for key in keys[:-1]:
            target = target[int(key)] if key.isdigit() else target[key]
        last = keys[-1]
        if value is DELETE:
            del target[last]
        else:
            target[int(last) if last.isdigit() else last] = value
        return document

    return apply


DELETE = object()


@pytest.mark.parametrize(
    "change",
    [
        mutate("schema_version", 2),
        mutate("schema_version", True),
        mutate("suite_id", ""),
        mutate("suite_id", "../escape"),
        mutate("cases", []),
        mutate("extra", 1),
        mutate("cases.0.extra", 1),
        mutate("cases.0.policy.max_wall_time_seconds", 5),
        mutate("cases.0.policy.max_tool_calls", 0),
        mutate("cases.0.policy.max_tool_calls", 1.0),
        mutate("cases.0.available_tools", []),
        mutate("cases.0.available_tools", ["shell"]),
        mutate("cases.0.available_tools", ["calculator", "calculator"]),
        mutate("cases.0.tool_necessity", "optional"),
        mutate("cases.0.accepted_trajectories", []),
        mutate("cases.0.expected_final_text", " "),
        mutate("cases.0.user_text", ""),
        mutate("cases.0.case_id", "direct-answer"),
        mutate("cases.0.case_id", DELETE),
        # Expected call to a tool that is not available in the case.
        mutate("cases.0.accepted_trajectories.0.0.name", "lookup_city_code"),
        # Arguments the calculator would reject can never be matched.
        mutate("cases.0.accepted_trajectories.0.0.arguments", {"operation": "pow"}),
        mutate(
            "cases.0.accepted_trajectories.0.0.arguments",
            {"operation": "add", "left": 1.5, "right": 2},
        ),
        # Required cases cannot accept the empty trajectory.
        mutate("cases.0.accepted_trajectories", [[]]),
        # Not-needed cases accept only the empty trajectory.
        mutate(
            "cases.1.accepted_trajectories",
            [
                [
                    {
                        "name": "calculator",
                        "arguments": {"operation": "add", "left": 1, "right": 2},
                    }
                ]
            ],
        ),
    ],
)
def test_invalid_suites_are_rejected(tmp_path, change):
    path = write(tmp_path, change(copy.deepcopy(fixture_document())))

    with pytest.raises(ToolSuiteFileError, match="^Invalid tool suite file.$"):
        load_tool_suite_file(path)


def test_duplicate_json_keys_are_rejected(tmp_path):
    path = tmp_path / "suite.json"
    path.write_text(
        '{"schema_version": 1, "schema_version": 1, "suite_id": "x", "cases": []}',
        encoding="utf-8",
    )

    with pytest.raises(ToolSuiteFileError):
        load_tool_suite_file(path)


def test_non_finite_numbers_and_invalid_utf8_are_rejected(tmp_path):
    path = tmp_path / "suite.json"
    path.write_text('{"schema_version": NaN}', encoding="utf-8")
    with pytest.raises(ToolSuiteFileError):
        load_tool_suite_file(path)

    path.write_bytes(b'{"suite_id": "\xff"}')
    with pytest.raises(ToolSuiteFileError):
        load_tool_suite_file(path)


def test_oversized_suite_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(suite_file, "MAX_TOOL_SUITE_BYTES", 64)

    with pytest.raises(ToolSuiteFileError):
        load_tool_suite_file(FIXTURE)


def test_missing_file_is_a_suite_error(tmp_path):
    with pytest.raises(ToolSuiteFileError):
        load_tool_suite_file(tmp_path / "absent.json")


def test_error_message_does_not_echo_content(tmp_path):
    document = fixture_document()
    document["cases"][0]["available_tools"] = ["secret-tool-name-C:\\private"]
    path = write(tmp_path, document)

    with pytest.raises(ToolSuiteFileError) as error:
        load_tool_suite_file(path)

    assert "secret" not in str(error.value)
    assert "private" not in str(error.value)


def test_city_lookup_tool_is_available_to_suite_files():
    loaded = parse_tool_suite(
        {
            "schema_version": 1,
            "suite_id": "city-codes",
            "cases": [
                {
                    "case_id": "city",
                    "user_text": "Find the code for northport.",
                    "available_tools": ["lookup_city_code", "calculator"],
                    "policy": {"max_provider_turns": 2, "max_tool_calls": 1},
                    "tool_necessity": "required",
                    "accepted_trajectories": [
                        [{"name": "lookup_city_code", "arguments": {"city": "northport"}}]
                    ],
                    "expected_final_text": "SYN-001",
                }
            ],
        }
    )

    assert loaded.scenarios[0].available_tools == ("lookup_city_code", "calculator")
