"""Register the Kelpline suite and run its real-model baseline through the API.

Recreates the five recorded CLI baseline runs (``configs/local/kelp_*.yaml``)
as API runs executed by the worker, so the database holds real RAG runs and
the API path can be compared with the CLI. The API and a worker must already
be running, and the OpenAI-compatible endpoint must already serve the model;
nothing is downloaded or started here.

The served model identifier is never stored in this file: pass
``--model-identifier`` or put ``{"model_identifier": "..."}`` in the
untracked ``--local-settings`` file.

Registration and submission are idempotent. Matching endpoint, model and
dataset records are reused, and a record whose fields differ stops the
script instead of being used. A completed run with the same experiment name
is reused unless ``--resubmit`` is given.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import httpx
except ImportError:  # pragma: no cover - httpx ships with the dev extra
    print("httpx is required: python -m pip install -e \".[dev]\"", file=sys.stderr)
    raise SystemExit(2) from None

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_API_BASE = "http://127.0.0.1:8000"
DEFAULT_LM_STUDIO_BASE = "http://127.0.0.1:1234/v1"
DEFAULT_LOCAL_SETTINGS = Path("configs/local/kelp_api_seed.json")
DEFAULT_OUT_FILE = Path("outputs/api/kelpline_seed_runs.json")
SUITE_PATH = ROOT / "examples/rag/kelpline_docs_scenarios.json"

# The endpoint name becomes the run's endpoint_alias, which is part of the
# generation_config_hash; it must equal the CLI configs' endpoint_alias.
ENDPOINT_NAME = "local-rag"
MODEL_NAME = "kelpline-local"
# Per-model on the API: temperature, max_output_tokens and timeout_seconds
# cannot be set per run.
GENERATION_DEFAULTS = {"temperature": 0, "max_output_tokens": 256, "timeout_seconds": 60}
DATASET_NAME = "kelpline-docs-scenarios-v1"
# Identity of the suite the CLI baseline ran on (manifests of the reference runs).
EXPECTED_SUITE_HASH = "d82e3f0027acddce1a26c43b25fe1626e2330c3b84f5809e81323b79e3e7ba8e"
EXPECTED_CORPUS_HASH = "5561448ccf440d6efa831dd8fe171f47bc3a070b7e052f3377003b4ddfb4ff2b"

MAX_CONTEXT_CHARS = 1200
EMBEDDING_PROFILE = "minilm-l6-v2"
HYBRID_SETTINGS = {"candidate_k": 8, "rank_constant": 60}
EXPERIMENT_PREFIX = "kelpline-baseline-api/"
TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})


@dataclass(frozen=True)
class RunSpec:
    label: str
    cli_run_id: str
    retriever: str
    k: int
    prompt_version: str

    @property
    def experiment_name(self) -> str:
        return EXPERIMENT_PREFIX + self.label

    def body(self, *, model_id: int, dataset_id: int) -> dict[str, Any]:
        body: dict[str, Any] = {
            "experiment_name": self.experiment_name,
            "model_id": model_id,
            "dataset_id": dataset_id,
            "retriever": self.retriever,
            "k": self.k,
            "max_context_chars": MAX_CONTEXT_CHARS,
            "prompt_version": self.prompt_version,
            "structured_output": "none",
        }
        if self.retriever == "hybrid":
            body["embedding_profile"] = EMBEDDING_PROFILE
            body["hybrid"] = dict(HYBRID_SETTINGS)
        return body


RUN_MATRIX = (
    RunSpec("bm25-k4-v3", "6e2a7d1afed74c3f9f8bd470ad3ad4e6", "bm25", 4, "rag-grounded-json-v3"),
    RunSpec("hybrid-k4-v3", "604b717c252f44b3bc5d72b737a9a208", "hybrid", 4, "rag-grounded-json-v3"),
    RunSpec("bm25-k2-v3", "b5a20dd5c0e4482c8e8ea4d119bdce3b", "bm25", 2, "rag-grounded-json-v3"),
    RunSpec("hybrid-k2-v3", "27cd5eef224a442d8c4fbeef210c1009", "hybrid", 2, "rag-grounded-json-v3"),
    RunSpec("bm25-k4-v1", "51d9b60e73f3406da08a9b867cabbe18", "bm25", 4, "rag-grounded-json-v1"),
)


class SeedError(Exception):
    """A precondition failed; nothing further is submitted."""


def _json(response: httpx.Response, action: str) -> Any:
    if response.is_error:
        detail = response.text[:500]
        raise SeedError(f"{action} failed: HTTP {response.status_code}: {detail}")
    try:
        return response.json()
    except ValueError:
        raise SeedError(f"{action} returned invalid JSON") from None


# Transient connection errors (for example a keep-alive connection the server
# closed between polls) on idempotent GETs are retried a few times. POSTs are
# never retried: a POST whose response was lost may already have created a run.
GET_ATTEMPTS = 4
RETRY_DELAY_SECONDS = 1.0
TRANSIENT_ERRORS = (httpx.ReadError, httpx.RemoteProtocolError, httpx.ConnectError)


def _send(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    retry_sleep: Callable[[float], None] = time.sleep,
    **kwargs,
) -> httpx.Response:
    attempts = GET_ATTEMPTS if method == "GET" else 1
    for attempt in range(1, attempts + 1):
        try:
            return client.request(method, url, **kwargs)
        except TRANSIENT_ERRORS:
            if attempt == attempts:
                raise
            retry_sleep(RETRY_DELAY_SECONDS * attempt)
    raise AssertionError("unreachable")


def _request(
    client: httpx.Client,
    method: str,
    url: str,
    action: str,
    *,
    retry_sleep: Callable[[float], None] = time.sleep,
    **kwargs,
) -> Any:
    try:
        response = _send(client, method, url, retry_sleep=retry_sleep, **kwargs)
    except httpx.HTTPError as error:
        raise SeedError(f"{action} failed: {type(error).__name__}: {error}") from None
    return _json(response, action)


def resolve_model_identifier(argument: str | None, settings_path: Path) -> str:
    if argument:
        return argument
    if not settings_path.is_file():
        raise SeedError(
            "No model identifier: pass --model-identifier or create "
            f"{settings_path} with {{\"model_identifier\": \"...\"}}"
        )
    try:
        payload = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise SeedError(f"{settings_path} is not valid JSON") from None
    value = payload.get("model_identifier") if isinstance(payload, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise SeedError(f"{settings_path} has no model_identifier string")
    return value


def check_lm_studio(client: httpx.Client, model_identifier: str) -> dict[str, Any]:
    """Confirm the endpoint serves the model; record what it reports about it.

    The OpenAI-compatible ``/models`` entry is required. LM Studio's native
    ``/api/v0/models/{id}`` (architecture, quantization) and a ``server``
    header are recorded when available and ``null`` otherwise.
    """
    try:
        response = _send(client, "GET", "models")
    except httpx.HTTPError as error:
        raise SeedError(f"Model endpoint unreachable: {type(error).__name__}") from None
    payload = _json(response, "Listing endpoint models")
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise SeedError("Endpoint /models response has no data list")
    entry = next(
        (item for item in entries if isinstance(item, dict) and item.get("id") == model_identifier),
        None,
    )
    if entry is None:
        served = sorted(str(item.get("id")) for item in entries if isinstance(item, dict))
        raise SeedError(f"Model {model_identifier!r} is not served; served: {served}")

    native = None
    root = str(client.base_url).rstrip("/")
    if root.endswith("/v1"):
        try:
            native_response = client.get(f"{root[:-3]}/api/v0/models/{model_identifier}")
            if native_response.is_success:
                native = native_response.json()
        except (httpx.HTTPError, ValueError):
            native = None
    return {
        "base_url": root,
        "model_entry": entry,
        "native_model_info": native,
        "server_header": response.headers.get("server"),
    }


def register_endpoint(client: httpx.Client, base_url: str) -> dict[str, Any]:
    expected = {
        "name": ENDPOINT_NAME,
        "provider_type": "openai_compatible",
        "base_url": base_url,
    }
    for item in _request(client, "GET", "/api/v1/endpoints", "Listing endpoints"):
        if item.get("name") != ENDPOINT_NAME:
            continue
        mismatched = [
            field
            for field, value in (
                ("provider_type", "openai_compatible"),
                ("credential_env_var", None),
            )
            if item.get(field) != value
        ]
        if str(item.get("base_url", "")).rstrip("/") != base_url.rstrip("/"):
            mismatched.append("base_url")
        if mismatched:
            raise SeedError(
                f"Endpoint {ENDPOINT_NAME!r} (id {item.get('id')}) differs: "
                + ", ".join(mismatched)
            )
        return {**item, "reused": True}
    created = _request(client, "POST", "/api/v1/endpoints", "Creating endpoint", json=expected)
    return {**created, "reused": False}


def register_model(
    client: httpx.Client, *, endpoint_id: int, model_identifier: str
) -> dict[str, Any]:
    for item in _request(client, "GET", "/api/v1/models", "Listing models"):
        if item.get("name") != MODEL_NAME:
            continue
        mismatched = [
            field
            for field, value in (
                ("model_identifier", model_identifier),
                ("endpoint_id", endpoint_id),
                ("default_generation_config", GENERATION_DEFAULTS),
            )
            if item.get(field) != value
        ]
        if mismatched:
            raise SeedError(
                f"Model {MODEL_NAME!r} (id {item.get('id')}) differs: "
                + ", ".join(mismatched)
            )
        return {**item, "reused": True}
    created = _request(
        client,
        "POST",
        "/api/v1/models",
        "Creating model",
        json={
            "name": MODEL_NAME,
            "model_identifier": model_identifier,
            "endpoint_id": endpoint_id,
            "reasoning_policy": "unsupported",
            "default_generation_config": dict(GENERATION_DEFAULTS),
        },
    )
    return {**created, "reused": False}


def register_rag_suite(client: httpx.Client, suite_path: Path) -> dict[str, Any]:
    """Reuse or upload the suite, then require the CLI baseline's identity."""
    content = suite_path.read_bytes()
    checksum = "sha256:" + hashlib.sha256(content).hexdigest()
    dataset = None
    for item in _request(client, "GET", "/api/v1/datasets", "Listing datasets"):
        if item.get("name") != DATASET_NAME:
            continue
        if item.get("checksum") != checksum or item.get("task_type") != "rag":
            raise SeedError(
                f"Dataset {DATASET_NAME!r} (id {item.get('id')}) has a different "
                "checksum or task type"
            )
        dataset = {**item, "reused": True}
        break
    if dataset is None:
        created = _request(
            client,
            "POST",
            "/api/v1/datasets/upload",
            "Uploading suite",
            data={"name": DATASET_NAME, "file_format": "rag_json"},
            files={"file": (suite_path.name, content, "application/json")},
        )
        dataset = {**created, "reused": False}

    metadata = dataset.get("metadata") or {}
    mismatched = [
        field
        for field, expected in (
            ("suite_hash", EXPECTED_SUITE_HASH),
            ("corpus_hash", EXPECTED_CORPUS_HASH),
        )
        if metadata.get(field) != expected
    ]
    if mismatched:
        raise SeedError(
            "Registered suite does not match the CLI baseline: " + ", ".join(mismatched)
        )
    return dataset


def list_runs_named(
    client: httpx.Client, *, model_id: int, experiment_name: str
) -> list[dict[str, Any]]:
    """Runs of this model with the experiment name, newest first."""
    found: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = _request(
            client,
            "GET",
            "/api/v1/runs",
            "Listing runs",
            params={"task_type": "rag", "model_id": model_id, "limit": 100, "offset": offset},
        )
        items = page.get("items", [])
        found.extend(item for item in items if item.get("experiment_name") == experiment_name)
        offset += len(items)
        if not items or offset >= page.get("total", 0):
            return found


def _check_run_matches(run: dict[str, Any], spec: RunSpec, dataset_id: int) -> None:
    mismatched = [
        field
        for field, value in (
            ("retriever", spec.retriever),
            ("k", spec.k),
            ("prompt_version", spec.prompt_version),
        )
        if run.get(field) != value
    ]
    if (run.get("dataset") or {}).get("id") != dataset_id:
        mismatched.append("dataset")
    if mismatched:
        raise SeedError(
            f"Existing run {run.get('id')} named {spec.experiment_name!r} differs: "
            + ", ".join(mismatched)
        )


def submit_rag_run(
    client: httpx.Client,
    spec: RunSpec,
    *,
    model_id: int,
    dataset_id: int,
    resubmit: bool = False,
) -> tuple[dict[str, Any], str]:
    """Return the run to wait on and whether it was reused, attached or submitted."""
    if not resubmit:
        existing = list_runs_named(
            client, model_id=model_id, experiment_name=spec.experiment_name
        )
        for status, how in (("completed", "reused"), ("running", "attached"), ("queued", "attached")):
            match = next((run for run in existing if run.get("status") == status), None)
            if match is not None:
                _check_run_matches(match, spec, dataset_id)
                return match, how
    created = _request(
        client,
        "POST",
        "/api/v1/rag-runs",
        f"Submitting {spec.label}",
        json=spec.body(model_id=model_id, dataset_id=dataset_id),
    )
    return created, "submitted"


def wait_run(
    client: httpx.Client,
    run_id: int,
    *,
    poll_seconds: float,
    timeout_seconds: float,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    deadline = clock() + timeout_seconds
    while True:
        detail = _request(
            client,
            "GET",
            f"/api/v1/runs/{run_id}",
            f"Polling run {run_id}",
            retry_sleep=sleep,
        )
        if detail.get("status") in TERMINAL_STATUSES:
            return detail
        if clock() >= deadline:
            raise SeedError(f"Run {run_id} still {detail.get('status')!r} at timeout")
        sleep(poll_seconds)


def _run_entry(spec: RunSpec, detail: dict[str, Any], how: str) -> dict[str, Any]:
    identity = detail.get("identity") or {}
    return {
        "label": spec.label,
        "experiment_name": spec.experiment_name,
        "cli_run_id": spec.cli_run_id,
        "api_run_id": detail.get("id"),
        "artifact_run_id": identity.get("artifact_run_id"),
        "run_fingerprint": identity.get("run_fingerprint"),
        "status": detail.get("status"),
        "case_count": detail.get("case_count"),
        "error_type": detail.get("error_type"),
        "submission": how,
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(encoded)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def seed(
    api: httpx.Client,
    lm_studio: httpx.Client,
    *,
    model_identifier: str,
    specs: tuple[RunSpec, ...] = RUN_MATRIX,
    suite_path: Path = SUITE_PATH,
    resubmit: bool = False,
    poll_seconds: float = 3.0,
    timeout_seconds: float = 1800.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    on_progress: Callable[[str], None] = lambda _: None,
) -> dict[str, Any]:
    endpoint_info = check_lm_studio(lm_studio, model_identifier)
    endpoint = register_endpoint(api, endpoint_info["base_url"])
    model = register_model(api, endpoint_id=endpoint["id"], model_identifier=model_identifier)
    dataset = register_rag_suite(api, suite_path)
    on_progress(
        f"endpoint {endpoint['id']}, model {model['id']}, dataset {dataset['id']} ready"
    )

    runs = []
    for spec in specs:
        run, how = submit_rag_run(
            api, spec, model_id=model["id"], dataset_id=dataset["id"], resubmit=resubmit
        )
        on_progress(f"{spec.label}: run {run['id']} {how}")
        detail = wait_run(
            api,
            run["id"],
            poll_seconds=poll_seconds,
            timeout_seconds=timeout_seconds,
            sleep=sleep,
            clock=clock,
        )
        runs.append(_run_entry(spec, detail, how))
        on_progress(f"{spec.label}: run {run['id']} {detail.get('status')}")

    return {
        "schema_version": 1,
        "written_at": datetime.now(timezone.utc).isoformat(),
        "lm_studio": endpoint_info,
        "endpoint": {"id": endpoint["id"], "name": endpoint["name"], "reused": endpoint["reused"]},
        "model": {
            "id": model["id"],
            "name": model["name"],
            "model_identifier": model["model_identifier"],
            "default_generation_config": model["default_generation_config"],
            "reused": model["reused"],
        },
        "dataset": {
            "id": dataset["id"],
            "name": dataset["name"],
            "checksum": dataset["checksum"],
            "suite_hash": dataset["metadata"]["suite_hash"],
            "corpus_hash": dataset["metadata"]["corpus_hash"],
            "reused": dataset["reused"],
        },
        "runs": runs,
    }


def _select_specs(labels: list[str] | None) -> tuple[RunSpec, ...]:
    if not labels:
        return RUN_MATRIX
    known = {spec.label: spec for spec in RUN_MATRIX}
    unknown = sorted(set(labels) - set(known))
    if unknown:
        raise SeedError(f"Unknown run labels {unknown}; known: {sorted(known)}")
    return tuple(spec for spec in RUN_MATRIX if spec.label in set(labels))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--lm-studio-base", default=DEFAULT_LM_STUDIO_BASE)
    parser.add_argument("--model-identifier")
    parser.add_argument("--local-settings", type=Path, default=DEFAULT_LOCAL_SETTINGS)
    parser.add_argument("--only", nargs="+", metavar="LABEL")
    parser.add_argument("--poll-seconds", type=float, default=3.0)
    parser.add_argument("--timeout-minutes", type=float, default=30.0)
    parser.add_argument("--out-file", type=Path, default=DEFAULT_OUT_FILE)
    parser.add_argument(
        "--resubmit",
        action="store_true",
        help="Submit new runs even when a completed run with the same name exists.",
    )
    args = parser.parse_args(argv)
    if args.poll_seconds <= 0 or args.timeout_minutes <= 0:
        parser.error("--poll-seconds and --timeout-minutes must be positive")

    try:
        specs = _select_specs(args.only)
        model_identifier = resolve_model_identifier(args.model_identifier, args.local_settings)
        with (
            httpx.Client(base_url=args.api_base, timeout=30.0) as api,
            httpx.Client(base_url=args.lm_studio_base.rstrip("/") + "/", timeout=10.0) as lm,
        ):
            report = seed(
                api,
                lm,
                model_identifier=model_identifier,
                specs=specs,
                resubmit=args.resubmit,
                poll_seconds=args.poll_seconds,
                timeout_seconds=args.timeout_minutes * 60,
                on_progress=lambda message: print(message, file=sys.stderr),
            )
        write_json_atomic(args.out_file, report)
    except SeedError as error:
        print(f"Seed stopped: {error}", file=sys.stderr)
        return 2

    print(
        json.dumps(
            {
                "out_file": str(args.out_file.resolve()),
                "runs": [
                    {key: run[key] for key in ("label", "api_run_id", "status", "submission")}
                    for run in report["runs"]
                ],
            },
            indent=2,
        )
    )
    return 0 if all(run["status"] == "completed" for run in report["runs"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
