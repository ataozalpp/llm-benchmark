from pathlib import Path

import pytest

from scripts.export_openapi import build_openapi, main, render_openapi


def test_export_writes_deterministic_lf_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    first = tmp_path / "first" / "openapi.json"
    second = tmp_path / "second" / "openapi.json"

    assert main(["--output", str(first)]) == 0
    assert main(["--output", str(second)]) == 0

    data = first.read_bytes()
    assert data == second.read_bytes()
    assert b"\r\n" not in data
    assert data.endswith(b"}\n")
    # No database, runtime directory or other file is created on the side.
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == [
        "openapi.json",
        "openapi.json",
    ]


def test_export_contains_routes_the_ui_reads() -> None:
    document = build_openapi()
    paths = document["paths"]

    assert document["info"]["title"] == "LLM Benchmark Registry API"
    assert "/health" in paths
    assert "/api/v1/runs" in paths
    assert "/api/v1/runs/compare" in paths
    assert render_openapi(document) == render_openapi(build_openapi())

