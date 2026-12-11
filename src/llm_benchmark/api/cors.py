"""Cross-origin settings for the read API consumed by the browser UI."""

from __future__ import annotations

import os
from collections.abc import Mapping
from urllib.parse import urlsplit

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

CORS_ORIGINS_ENV = "LLM_BENCHMARK_CORS_ORIGINS"
DEFAULT_CORS_ORIGINS: tuple[str, ...] = ("http://localhost:5173",)
CORS_ALLOWED_METHODS: tuple[str, ...] = ("GET", "POST")
CORS_ALLOWED_HEADERS: tuple[str, ...] = ("Content-Type",)


class InvalidCorsOriginError(ValueError):
    """Raised when a configured origin is not an exact http(s) origin."""


def validate_cors_origin(value: str) -> str:
    """Return the origin unchanged, or reject wildcards and anything that is
    not exactly ``scheme://host[:port]``."""

    origin = value.strip()
    if not origin or "*" in origin:
        raise InvalidCorsOriginError(
            "CORS origins must be explicit; '*' is not allowed"
        )
    try:
        parts = urlsplit(origin)
        parts.port  # noqa: B018 - raises ValueError for an invalid port
    except ValueError as error:
        raise InvalidCorsOriginError("CORS origin is not a valid URL") from error
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.path
        or parts.query
        or parts.fragment
        or origin.endswith(("?", "#"))
    ):
        raise InvalidCorsOriginError(
            "CORS origin must be scheme://host[:port] with no path, query or credentials"
        )
    return origin


def parse_cors_origins(raw: str) -> tuple[str, ...]:
    origins = tuple(validate_cors_origin(item) for item in raw.split(","))
    return tuple(dict.fromkeys(origins))


def cors_origins_from_env(
    environ: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    raw = (os.environ if environ is None else environ).get(CORS_ORIGINS_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_CORS_ORIGINS
    return parse_cors_origins(raw)


def install_cors(app: FastAPI, origins: tuple[str, ...]) -> None:
    validated = tuple(validate_cors_origin(origin) for origin in origins)
    if not validated:
        raise InvalidCorsOriginError("At least one CORS origin is required")
    app.state.cors_origins = validated
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(validated),
        allow_credentials=False,
        allow_methods=list(CORS_ALLOWED_METHODS),
        allow_headers=list(CORS_ALLOWED_HEADERS),
    )
