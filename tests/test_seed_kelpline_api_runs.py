"""Offline tests for the Kelpline API seed script (httpx.MockTransport)."""

import hashlib
import json

import httpx
import pytest

from llm_benchmark.rag.dataset import load_rag_dataset
from llm_benchmark.rag.identity import corpus_fingerprint, suite_fingerprint
from scripts import seed_kelpline_api_runs as seed_module
from scripts.seed_kelpline_api_runs import (
    EXPECTED_CORPUS_HASH,
    EXPECTED_SUITE_HASH,
    GENERATION_DEFAULTS,
    GET_ATTEMPTS,
    RUN_MATRIX,
    SUITE_PATH,
    SeedError,
    main,
    register_endpoint,
    register_model,
    register_rag_suite,
    resolve_model_identifier,
    seed,
    submit_rag_run,
    wait_run,
)

MODEL = "test-model"
LM_BASE = "http://lm.test/v1/"


class FakeServices:
    """Just enough of the API and of an OpenAI-compatible endpoint."""

    def __init__(self):
        suite = load_rag_dataset(SUITE_PATH)
        self.suite_metadata = {
            "suite_hash": suite_fingerprint(suite.scenarios),
            "corpus_hash": corpus_fingerprint(suite.chunks),
        }
        self.served = [MODEL]
        self.endpoints: list[dict] = []
        self.models: list[dict] = []
        self.datasets: list[dict] = []
        self.runs: list[dict] = []
        self.posts: list[str] = []
        self.status_on_poll = "completed"

    def _create(self, collection, payload):
        item = {"id": len(collection) + 1, **payload}
        collection.append(item)
        return item

    def handle(self, request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        if request.url.host == "lm.test":
            if path == "/v1/models":
                return httpx.Response(
                    200,
                    json={"data": [{"id": name, "object": "model"} for name in self.served]},
                    headers={"server": "fake-lm"},
                )
            if path.startswith("/api/v0/models/"):
                return httpx.Response(200, json={"id": MODEL, "quantization": "Q4_K_M"})
            return httpx.Response(404)

        if method == "POST":
            self.posts.append(path)
        if path == "/api/v1/endpoints":
            if method == "GET":
                return httpx.Response(200, json=self.endpoints)
            body = json.loads(request.content)
            item = self._create(self.endpoints, {**body, "credential_env_var": None})
            return httpx.Response(201, json=item)
        if path == "/api/v1/models":
            if method == "GET":
                return httpx.Response(200, json=self.models)
            return httpx.Response(201, json=self._create(self.models, json.loads(request.content)))
        if path == "/api/v1/datasets":
            return httpx.Response(200, json=self.datasets)
        if path == "/api/v1/datasets/upload":
            checksum = "sha256:" + hashlib.sha256(SUITE_PATH.read_bytes()).hexdigest()
            item = self._create(
                self.datasets,
                {
                    "name": "kelpline-docs-scenarios-v1",
                    "task_type": "rag",
                    "checksum": checksum,
                    "metadata": dict(self.suite_metadata),
                },
            )
            return httpx.Response(201, json=item)
        if path == "/api/v1/runs" and method == "GET":
            return httpx.Response(200, json={"items": self.runs, "total": len(self.runs)})
        if path == "/api/v1/rag-runs":
            body = json.loads(request.content)
            run = {
                "id": len(self.runs) + 100,
                "experiment_name": body["experiment_name"],
                "status": "queued",
                "retriever": body["retriever"],
                "k": body["k"],
                "prompt_version": body["prompt_version"],
                "dataset": {"id": body["dataset_id"], "name": "kelpline"},
                "body": body,
            }
            self.runs.insert(0, run)
            return httpx.Response(201, json=run)
        if path.startswith("/api/v1/runs/"):
            run_id = int(path.rsplit("/", 1)[1])
            run = next(item for item in self.runs if item["id"] == run_id)
            run["status"] = self.status_on_poll
            return httpx.Response(
                200,
                json={
                    **run,
                    "case_count": 22,
                    "error_type": None,
                    "identity": {"artifact_run_id": f"art{run_id}", "run_fingerprint": "fp"},
                },
            )
        return httpx.Response(404)


@pytest.fixture
def services():
    return FakeServices()


def clients(services):
    transport = httpx.MockTransport(services.handle)
    return (
        httpx.Client(base_url="http://api.test", transport=transport),
        httpx.Client(base_url=LM_BASE, transport=transport),
    )


def run_seed(services, **kwargs):
    api, lm = clients(services)
    return seed(api, lm, model_identifier=MODEL, sleep=lambda _: None, **kwargs)


def test_expected_hashes_match_the_suite_file(services):
    assert services.suite_metadata == {
        "suite_hash": EXPECTED_SUITE_HASH,
        "corpus_hash": EXPECTED_CORPUS_HASH,
    }


def test_seed_registers_and_submits_all_runs(services):
    report = run_seed(services)

    assert [run["label"] for run in report["runs"]] == [spec.label for spec in RUN_MATRIX]
    assert all(run["submission"] == "submitted" for run in report["runs"])
    assert all(run["status"] == "completed" for run in report["runs"])
    assert services.endpoints[0]["name"] == "local-rag"
    assert services.endpoints[0]["base_url"] == "http://lm.test/v1"
    assert services.models[0]["default_generation_config"] == GENERATION_DEFAULTS
    assert report["lm_studio"]["model_entry"]["id"] == MODEL
    assert report["lm_studio"]["native_model_info"]["quantization"] == "Q4_K_M"
    assert report["lm_studio"]["server_header"] == "fake-lm"

    hybrid = next(run["body"] for run in services.runs if run["body"]["retriever"] == "hybrid")
    assert hybrid["embedding_profile"] == "minilm-l6-v2"
    assert hybrid["hybrid"] == {"candidate_k": 8, "rank_constant": 60}
    bm25 = next(run["body"] for run in services.runs if run["body"]["retriever"] == "bm25")
    assert "embedding_profile" not in bm25 and "hybrid" not in bm25
    assert {run["body"]["max_context_chars"] for run in services.runs} == {1200}


def test_second_seed_reuses_registrations_and_completed_runs(services):
    run_seed(services)
    posts_before = list(services.posts)

    report = run_seed(services)

    assert services.posts == posts_before
    assert report["endpoint"]["reused"] and report["model"]["reused"]
    assert report["dataset"]["reused"]
    assert all(run["submission"] == "reused" for run in report["runs"])


def test_resubmit_creates_new_runs(services):
    run_seed(services)
    report = run_seed(services, resubmit=True)

    assert all(run["submission"] == "submitted" for run in report["runs"])
    assert len(services.runs) == 2 * len(RUN_MATRIX)


def test_failed_run_is_not_reused(services):
    services.status_on_poll = "failed"
    run_seed(services, specs=RUN_MATRIX[:1])
    services.status_on_poll = "completed"

    report = run_seed(services, specs=RUN_MATRIX[:1])

    assert report["runs"][0]["submission"] == "submitted"


def test_existing_run_with_other_settings_stops(services):
    run_seed(services, specs=RUN_MATRIX[:1])
    services.runs[0]["k"] = 99
    api, _ = clients(services)

    with pytest.raises(SeedError, match="differs: k"):
        submit_rag_run(api, RUN_MATRIX[0], model_id=1, dataset_id=1)


def test_endpoint_field_mismatch_stops(services):
    services.endpoints.append(
        {
            "id": 1,
            "name": "local-rag",
            "provider_type": "openai_compatible",
            "base_url": "http://elsewhere/v1",
            "credential_env_var": None,
        }
    )
    api, _ = clients(services)

    with pytest.raises(SeedError, match="base_url"):
        register_endpoint(api, "http://lm.test/v1")
    assert services.posts == []


def test_model_field_mismatch_stops(services):
    services.models.append(
        {
            "id": 1,
            "name": "kelpline-local",
            "model_identifier": MODEL,
            "endpoint_id": 1,
            "default_generation_config": {**GENERATION_DEFAULTS, "max_output_tokens": 512},
        }
    )
    api, _ = clients(services)

    with pytest.raises(SeedError, match="default_generation_config"):
        register_model(api, endpoint_id=1, model_identifier=MODEL)


def test_suite_hash_mismatch_opens_no_run(services):
    services.suite_metadata["suite_hash"] = "0" * 64

    with pytest.raises(SeedError, match="suite_hash"):
        run_seed(services)
    assert "/api/v1/rag-runs" not in services.posts


def test_existing_dataset_with_other_checksum_stops(services):
    services.datasets.append(
        {"id": 1, "name": "kelpline-docs-scenarios-v1", "task_type": "rag", "checksum": "sha256:x"}
    )
    api, _ = clients(services)

    with pytest.raises(SeedError, match="checksum"):
        register_rag_suite(api, SUITE_PATH)
    assert services.posts == []


def test_unserved_model_stops_before_registration(services):
    services.served = ["other-model"]

    with pytest.raises(SeedError, match="not served"):
        run_seed(services)
    assert services.posts == []


def test_model_identifier_from_argument_or_local_file(tmp_path):
    settings = tmp_path / "seed.json"
    assert resolve_model_identifier("cli-value", settings) == "cli-value"

    with pytest.raises(SeedError, match="No model identifier"):
        resolve_model_identifier(None, settings)

    settings.write_text(json.dumps({"model_identifier": "file-value"}), encoding="utf-8")
    assert resolve_model_identifier(None, settings) == "file-value"

    settings.write_text(json.dumps({"other": 1}), encoding="utf-8")
    with pytest.raises(SeedError, match="no model_identifier"):
        resolve_model_identifier(None, settings)


def test_main_without_model_identifier_exits_2(tmp_path, capsys):
    code = main(["--local-settings", str(tmp_path / "missing.json")])

    assert code == 2
    assert "No model identifier" in capsys.readouterr().err


def test_main_rejects_unknown_label(tmp_path, capsys):
    code = main(["--model-identifier", MODEL, "--only", "nope"])

    assert code == 2
    assert "Unknown run labels" in capsys.readouterr().err


def test_main_writes_out_file(services, tmp_path, monkeypatch):
    transport = httpx.MockTransport(services.handle)
    real_client = httpx.Client

    def fake_client(*args, **kwargs):
        return real_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(seed_module.httpx, "Client", fake_client)
    monkeypatch.setattr(seed_module.time, "sleep", lambda _: None)
    out_file = tmp_path / "seed.json"

    code = main(
        [
            "--model-identifier", MODEL,
            "--lm-studio-base", "http://lm.test/v1",
            "--api-base", "http://api.test",
            "--only", "bm25-k4-v3",
            "--out-file", str(out_file),
        ]
    )

    assert code == 0
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert [run["label"] for run in written["runs"]] == ["bm25-k4-v3"]
    assert written["runs"][0]["artifact_run_id"] == "art100"


def flaky(services, *, path_prefix, failures, error=httpx.ReadError):
    """Raise a transient connection error for the first matching requests."""
    calls = {"count": 0}

    def handle(request):
        if request.url.path.startswith(path_prefix):
            calls["count"] += 1
            if calls["count"] <= failures:
                raise error("connection aborted", request=request)
        return services.handle(request)

    return handle, calls


def test_get_is_retried_after_transient_errors(services):
    run_seed(services, specs=RUN_MATRIX[:1])
    handle, calls = flaky(services, path_prefix="/api/v1/runs/", failures=2)
    api = httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(handle))
    sleeps = []

    detail = wait_run(api, 100, poll_seconds=3, timeout_seconds=60, sleep=sleeps.append)

    assert detail["status"] == "completed"
    assert calls["count"] == 3
    assert len(sleeps) == 2


def test_get_fails_once_retries_are_exhausted(services):
    run_seed(services, specs=RUN_MATRIX[:1])
    handle, calls = flaky(
        services,
        path_prefix="/api/v1/runs/",
        failures=GET_ATTEMPTS,
        error=httpx.RemoteProtocolError,
    )
    api = httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(handle))

    with pytest.raises(SeedError, match="Polling run 100 failed: RemoteProtocolError"):
        wait_run(api, 100, poll_seconds=3, timeout_seconds=60, sleep=lambda _: None)
    assert calls["count"] == GET_ATTEMPTS


def test_post_is_never_retried(services):
    handle, calls = flaky(
        services, path_prefix="/api/v1/rag-runs", failures=1, error=httpx.ConnectError
    )
    api = httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(handle))

    with pytest.raises(SeedError, match="Submitting bm25-k4-v3 failed: ConnectError"):
        submit_rag_run(api, RUN_MATRIX[0], model_id=1, dataset_id=1, resubmit=True)
    assert calls["count"] == 1
    assert services.runs == []
