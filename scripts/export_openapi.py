"""Writes the API's OpenAPI document without starting a server.

The results UI generates its TypeScript API types from this file
(`ui/src/api/openapi.json`); CI regenerates it and fails on drift.
The app is built with no registry, no embedding profiles and the default
CORS origins, so no database, config file or environment variable is read.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from llm_benchmark.api import create_app
from llm_benchmark.api.cors import DEFAULT_CORS_ORIGINS

DEFAULT_OUTPUT = Path("ui/src/api/openapi.json")


def build_openapi() -> dict[str, Any]:
    app = create_app(
        registry=None,
        embedding_profiles={},
        embeddings_check=lambda: False,
        cors_origins=DEFAULT_CORS_ORIGINS,
    )
    return app.openapi()


def render_openapi(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Destination file (default: {DEFAULT_OUTPUT.as_posix()})",
    )
    args = parser.parse_args(argv)
    output: Path = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    # LF on every platform, so Windows and CI produce identical bytes.
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_openapi(build_openapi()))
    print(f"Wrote {output.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
