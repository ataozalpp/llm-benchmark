# LLM Benchmark

LLM Benchmark is a Python 3.12 backend proof of concept for reproducible
multiple-choice evaluation of language-model service profiles. In addition to
CLI execution, it provides registry persistence, queued benchmark APIs,
uploaded-dataset ingestion, and strict completed-run comparison. It keeps
quality, token usage, latency, reliability, and format compliance as separate
measurements under explicit datasets, prompts, parser versions, and request
parameters.

Tool evaluation lives in `src/llm_benchmark/tool_use/`, external tool validation
in `tool_use/external/`, and MCP adapters in `src/llm_benchmark/mcp_integration/`.
See [package organization](docs/architecture.md#package-organization) for import
boundaries. Existing CLI and demo commands are unchanged.

> [!WARNING]
> `MockProvider` scores and telemetry are synthetic software-validation
> results. They are not measurements of real LLM performance. The recorded
> single-sample, three-sample, and reasoning experiments are operational
> calibrations, not benchmark scores.

## Current implementation

- A project-owned FastMCP calculator server supports local discovery and calls
  through a separate stdio client, with descriptor/result mapping, admission
  checks and integration tests. The server uses a separate Python environment;
  see [MCP setup and validation](docs/mcp.md). MCP is connected to the tool suite
  and `tool-run`, with discovered-catalog provenance and completion after session
  closure. MCP stays CLI-only; the API rejects it.

- Local and calculator MCP tool suites have a separate `tool-run` CLI, versioned manifests,
  incremental metadata-only traces and case results, and explicit conditional
  versus all-case final accuracy. Scenario wall-time budgets are cooperative;
  OpenAI-compatible transport timeouts are clamped to the remaining budget.
  Built-in tool suites also run through the API and worker (see
  [Tool-use runs through the API](#tool-use-runs-through-the-api)). Trajectory evaluation
  (`tool-trajectory-v1`) adds no-tool cases, multiple accepted trajectories, and
  a single-label error taxonomy with explicit denominators; `example-tools-v2`
  exercises them.

  ```powershell
  python -m llm_benchmark tool-run --config configs/tool_mock_smoke.yaml
  python -m llm_benchmark tool-run --config configs/tool_trajectory_mock_smoke.yaml
  ```

  After setting up the separate server environment, run the synthetic MCP profile
  from the repository root:

  ```powershell
  $env:LLM_BENCHMARK_MCP_PYTHON = (Resolve-Path .\.venv-mcp\Scripts\python.exe).Path
  .\.venv\Scripts\python.exe -m llm_benchmark tool-run --config configs/tool_mcp_smoke.yaml
  ```

- Standalone immutable tool descriptors separate schema data from executable
  handlers. Local registration conversion preserves example-tool payloads;
  descriptor-only requests and loop execution with an explicit trusted executor
  are supported. The calculator MCP runtime uses this suite boundary. See
  [Tool descriptors](docs/architecture.md#tool-descriptors).

- Strict, immutable Pydantic `schema_version: 1` YAML configuration with CLI
  overrides.
- Project-owned local JSONL fixture data and a pinned
  `TIGER-Lab/MMLU-Pro` Hugging Face source.
- Deterministic sampling, versioned prompts, a strict multiple-choice parser,
  deterministic evaluation, metrics, and reproducibility hashes.
- A framework-independent task-adapter boundary; the implemented
  `MultipleChoiceTaskAdapter` preserves the existing prompt, strict parsing,
  and correctness behavior while the runner retains orchestration.
- A framework-independent execution-trace boundary with immutable, typed
  lifecycle events and best-effort artifact-only `trace.jsonl` output.
- A standalone synchronous tool runtime with strict JSON snapshots, Pydantic
  argument validation, closed error codes, and a UTF-8 output-size limit.
  Deterministic offline examples include a bounded integer calculator and a
  synthetic city-code lookup.
  See [Tool runtime boundary](docs/architecture.md#tool-runtime-boundary).
- Pure normalization of supplied OpenAI-compatible tool-call responses into
  immutable text, ordered calls, and finish reason, with strict JSON arguments
  and UTF-8 argument budgets. This does not make requests or execute tools;
  see [Tool-call response normalization](docs/architecture.md#tool-call-response-normalization).
- Pure initial tool-request mapping and a separate
  `OpenAICompatibleProvider.generate_tool_turn()` operation with immutable
  results and nullable telemetry, validated through mock HTTP transport.
  It does not execute tools or start an agent loop; real-endpoint tool-call
  interoperability is not yet verified. See
  [Initial tool-turn provider boundary](docs/architecture.md#initial-tool-turn-provider-boundary).
- Immutable tool conversations and a standalone synchronous bounded loop with
  selected-tool enforcement, provider-turn/tool-call budgets, and explicit stop
  reasons. Conversation-based provider requests share the existing tool transport.
  Scripted-provider tests validate execution, not model quality;
  benchmark-pipeline integration remains future work. See
  [Bounded tool loop](docs/architecture.md#bounded-tool-loop).
  Tool execution is injectable through a synchronous executor contract; the
  existing local runtime remains the default. This is not MCP integration.
- Standalone deterministic tool-loop evaluation compares expected tool order,
  type-sensitive JSON arguments, and exact final text separately, retaining
  completion status and requested/executed/successful call counts. No combined
  score or real-model quality claim is produced. See
  [Tool-loop evaluation](docs/architecture.md#tool-loop-evaluation).
- Synthetic tool scenarios, selected-tool request preparation, and a standalone
  sequential evaluation suite with separate match rates, coverage counts, and
  stop-reason distribution. Expectations stay outside generated provider
  requests. Suites accept local registrations or descriptors with an explicit
  executor factory; local CLI artifact persistence is available, while suite DB/API
  persistence and MCP integration are not implemented. See
  [Tool-evaluation suites](docs/architecture.md#tool-evaluation-suites).
- External descriptor catalogs can pass an explicit name allowlist, tool-count
  limit, and aggregate parameter-schema byte budget before suite execution.
  All admitted schemas are checked against a restricted Draft 2020-12 profile
  before factories run; selected-tool arguments are validated before delegate
  execution. This is not full JSON Schema support, sandboxing, or MCP transport. See
  [External tool admission](docs/architecture.md#external-tool-admission).
- `MockProvider`, LM Studio native, and generic OpenAI-compatible provider
  adapters behind one normalized provider boundary.
- Append-friendly JSONL results and JSON summary, configuration, manifest, and
  environment artifacts.
- Synchronous SQLAlchemy 2.x persistence with SQLite for local/development use
  and Alembic migrations.
- Repositories and immutable application-facing records for registered
  endpoints, models, datasets, benchmark runs, and sample results.
- A provider-neutral FastAPI registry API, submission-only Run API, and a
  separate database-backed benchmark worker.
- A framework-independent `BenchmarkApplicationService`, safe registered
  `RunConfig` resolution, and pre-execution Run API guardrails.
- Bounded CSV/JSONL upload, SHA-256 content-addressed local storage, pandas
  adapters, portable dataset provenance, and execution of uploaded datasets
  through the existing benchmark pipeline.
- A framework-independent, read-only `BenchmarkComparisonService` for strict
  comparison of two completed runs.
- Docker Compose PostgreSQL integration runtime and Ruff lint tooling for local
  development.
- A read-only React results UI in `ui/`, still a scaffold: the app shell,
  routes, an API status indicator and an API client typed from the generated
  OpenAPI schema. See [Running the results UI](#running-the-results-ui).
- Offline validation coverage and checkpoint history in [Validation](docs/validation.md).

## Architecture

The CLI and registered Run API share the benchmark runner but have different
orchestration and persistence boundaries.

```mermaid
flowchart LR
    CLI[CLI and YAML] --> Core[Benchmark runner]
    Client[Client or Swagger] --> RegistryAPI[Registry and upload API]
    Client --> RunAPI
    RegistryAPI --> Repositories[Repositories]
    RegistryAPI --> Upload[Bounded upload and adapters]
    Upload --> DatasetFiles[(Content-addressed files)]
    RunAPI[Run submission API] --> Resolver[RegisteredRunConfigResolver]
    Resolver --> Preflight[RunPreflightService]
    DatasetFiles --> Preflight
    Preflight --> Queue[(Queued benchmark run)]
    Worker[Database-backed worker] --> Queue
    Worker --> Service[BenchmarkApplicationService]
    Service --> Core

    Core --> Providers[Provider adapters]
    Core --> Artifacts[JSONL and JSON artifacts]
    Core --> Trace[Best-effort trace.jsonl]

    Service --> Repositories
    Repositories --> DB[(SQLite or PostgreSQL via SQLAlchemy)]
```

See [Architecture](docs/architecture.md) for component, transaction, and
lifecycle details.

Strict comparison requires identical sample-ID populations and aligns samples
deterministically by `sample_id`. It reports quality, format compliance,
reliability, token usage, and latency separately at aggregate, category, and
sample levels. Model differences are expected; provider and generation-policy
differences are retained as interpretation context. No composite score is
generated. Over the API, `GET /api/v1/runs/compare?baseline=&candidate=`
compares two completed MCQ, RAG or tool-use runs, and reports the reasons when
the runs cannot be compared. See
[Run comparison](docs/architecture.md#run-comparison) and
[Validation](docs/validation.md).

## Installation

Requirements:

- Python `>=3.12,<3.13`
- Git
- Network access only for dependency installation or an explicitly approved
  initial Hugging Face download

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Add optional Hugging Face support when required:

```powershell
python -m pip install -e ".[dev,huggingface]"
```

## Offline tests

Latest pre-MCP tool-run checkpoint (2026-09-28): **1596 passed, 7 skipped** on
Python 3.12.10; Ruff passed. Five PostgreSQL tests require an unconfigured test
database and two symlink tests were unavailable on this Windows environment.
See [Validation](docs/validation.md#pre-mcp-tool-run-checkpoint-2026-09-28).

The complete suite can be forced offline:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python -m pytest
```

Ruff is installed through the existing `dev` optional dependency group. The
recommended local validation order is to activate the project environment, run
the lint gate, then run pytest after forcing the three offline modes shown
above:

```powershell
& ".\.venv\Scripts\Activate.ps1"
ruff check .
pytest -q
```

The current Ruff gate performs linting only; `ruff format` is not enforced.
Ruff complements and does not replace the offline pytest suite.

The historical PostgreSQL-inclusive development snapshot is `411 passed, 2 skipped, 0
failed`. It includes all five PostgreSQL integration tests. The two
platform-dependent symlink/junction tests were skipped because symbolic-link
creation was unavailable in the Windows validation environment; the
deterministic physical-containment regression test passed. Older counts in the
validation history are labelled as historical checkpoints.
For tool-runtime coverage, focused commands, and the previously reported
checkpoint, see [Tool-runtime validation](docs/validation.md#tool-runtime-validation).
For supplied-response normalization coverage and its limits, see
[Tool-call normalization validation](docs/validation.md#tool-call-normalization-validation).
Conversation and loop coverage is described in
[Bounded tool-loop validation](docs/validation.md#bounded-tool-loop-validation).
Evaluation rules and coverage are described in
[Tool-loop evaluation validation](docs/validation.md#tool-loop-evaluation-validation).

## CLI execution

Run the fully offline fixture pipeline:

```powershell
python -m llm_benchmark run --config configs/mock_smoke.yaml
```

The installed console entry point is equivalent:

```powershell
llm-benchmark run --config configs/mock_smoke.yaml
```

Explicit overrides are supported:

```powershell
llm-benchmark run --config configs/mock_smoke.yaml --set dataset.sample_size=4
```

CLI runs call the runner directly. They do not use the registry, database
repositories, application service, or Run API guardrails. In particular, the
CLI retains the configured `full` profile behavior.

## Dataset commands

Pinned MMLU-Pro MockProvider smoke:

```powershell
python -m llm_benchmark run --config configs/mmlu_pro_smoke.yaml
```

Cached local-model MMLU-Pro smoke:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python -m llm_benchmark run --config configs/mmlu_pro_lm_studio_smoke.yaml
```

Local provider commands are opt-in and require an already running endpoint.
The benchmark does not download, load, start, stop, or orchestrate local
models. See [Local model setup](docs/local-model-setup.md).

## Persistence and migrations

The default development database URL is:

```text
sqlite:///runtime/llm_benchmark.db
```

It can be changed with `LLM_BENCHMARK_DATABASE_URL`. Actual credential values
must never be included in database URLs committed to the repository.

Apply the current migration:

```powershell
alembic upgrade head
```

This may create the ignored local runtime database. The schema contains:

- `provider_endpoints`
- `models`
- `datasets`
- `benchmark_runs` (with `task_type`: `multiple_choice` or `rag`)
- `sample_results` (multiple-choice samples)
- `rag_case_results` (RAG cases)

Migration `20261110_0002` adds `task_type` (existing runs become
`multiple_choice`), makes `seed` nullable for RAG runs, and creates
`rag_case_results`. Downgrading it deletes RAG runs.

The schema uses portable SQLAlchemy types and generic JSON fields. PostgreSQL
16 integration has been validated through Psycopg 3, Alembic, the synchronous
repositories, and the FastAPI application. SQLite remains the default
local/offline database.

## Running the API locally

Install the project and development dependencies into the existing virtual
environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Configure an ignored development database, apply the migrations, and start
Uvicorn on localhost:

```powershell
$env:LLM_BENCHMARK_DATABASE_URL = "sqlite:///runtime/api_runtime_dev.db"
.\.venv\Scripts\python.exe -m alembic upgrade head
& ".\.venv\Scripts\python.exe" -m llm_benchmark.api
```

Equivalent explicit Uvicorn command:

```powershell
& ".\.venv\Scripts\python.exe" -m uvicorn llm_benchmark.api:create_app --factory --host 127.0.0.1 --port 8000
```

Database migrations must be applied before using database-backed routes. While
the server is running, the local documentation endpoints are:

- Swagger UI: <http://127.0.0.1:8000/docs>
- OpenAPI schema: <http://127.0.0.1:8000/openapi.json>
- ReDoc: <http://127.0.0.1:8000/redoc>
- Liveness: <http://127.0.0.1:8000/health> (`{"status": "ok"}`, no database
  access)

Browser access is limited to the exact origins in
`LLM_BENCHMARK_CORS_ORIGINS` (comma-separated, default
`http://localhost:5173` for the results UI). `*`, paths and invalid origins
stop the server at startup; only `GET` and `POST` are allowed cross-origin.

Press `Ctrl+C` to stop the server. A `404` response for `/` or `/favicon.ico`
is currently expected because those routes are not implemented. The documented
command binds Uvicorn only to `127.0.0.1`.

The API provides registry CRUD routes for provider endpoints, models, and
datasets, plus queued benchmark submission and result routes. Run the worker
in a second shell with the same database URL to process queued runs:

```powershell
& ".\.venv\Scripts\python.exe" -m llm_benchmark.worker
```

The bounded worker is appropriate for this POC but is not a production task
queue. Runtime SQLite databases and generated benchmark artifacts must remain
untracked.

## Running the results UI

`ui/` holds a read-only React results UI (Vite, TypeScript, Tailwind). Step 3
of the [Roadmap](docs/roadmap.md) builds it in stages. So far it has the app
shell, the routes `/runs`, `/runs/:runId`, `/compare`, `/datasets` and
`/models` as empty pages, a 404 page and an API status indicator bound to
`/health`. It needs Node.js 26 (`ui/.nvmrc`; `engine-strict` rejects other
major versions) and npm.

Run the API and the UI in two terminals:

```powershell
# Terminal 1: the API on 127.0.0.1:8000 (see Running the API locally)
$env:LLM_BENCHMARK_DATABASE_URL = "sqlite:///runtime/api_runtime_dev.db"
& ".\.venv\Scripts\python.exe" -m llm_benchmark.api

# Terminal 2: the UI dev server on http://localhost:5173
cd ui
npm ci
npm run dev
```

Open <http://localhost:5173>. The dev server forwards `/api` and `/health` to
`http://127.0.0.1:8000`. Set `VITE_PROXY_TARGET` before `npm run dev` to forward
them to a different API address.

**How the UI reaches the API, and where CORS applies:**

- **Proxy (default).** `VITE_API_BASE` is unset, so the browser sends every
  request to its own origin (`http://localhost:5173`) and Vite forwards it. The
  browser never makes a cross-origin request, so the API's CORS policy is not
  involved.
- **Direct.** Set `VITE_API_BASE` (for example
  `$env:VITE_API_BASE = "http://127.0.0.1:8000"` before `npm run dev`). The
  browser then calls the API across origins, and the UI's origin must be listed
  in `LLM_BENCHMARK_CORS_ORIGINS`. The default, `http://localhost:5173`,
  matches the dev server, which always runs on `localhost:5173`
  (`strictPort`). `http://127.0.0.1:5173` counts as a different origin and
  would have to be added. `VITE_API_BASE` is read at build time, so it has to
  be set before `npm run dev` or `npm run build` runs.

Other commands, run in `ui/`: `npm run lint`, `npm run typecheck`, `npm test`
(Vitest, including the type tests in `*.test-d.ts`) and `npm run build`
(output in `ui/dist/`).

**API types are generated, never hand-written.** `ui/src/api/openapi.json` is
exported from the FastAPI app without starting a server.
`ui/src/api/schema.ts` is generated from it with `openapi-typescript`. Both
files are committed. After a change to an API route or model, regenerate them:

```powershell
python -m scripts.export_openapi   # from the repository root
cd ui; npm run gen:api
```

CI regenerates both files and fails if they differ from the committed ones.
The export is pinned to the FastAPI and Pydantic versions in
`ui/openapi-constraints.txt`. When you upgrade those packages, update that
file and the schema in the same commit.

## Running the API with Docker

The Docker POC uses Python 3.12 slim and runs the application as the non-root
`benchmark` user. Build the reusable image, start the migration and API
services, inspect their state, and stop them with:

```powershell
docker compose build
docker compose up
docker compose ps -a
docker compose down
```

Compose starts PostgreSQL 16, waits for its health check, and then runs
`python -m alembic upgrade head` in the separate `migrate` service. The `api`
and `worker` services start only after that migration completes successfully.
All three use the same PostgreSQL database. API and worker share uploaded
datasets through `benchmark_runtime` and generated artifacts through
`benchmark_outputs`; PostgreSQL data uses `postgres_data`. `docker compose
down` preserves all named volumes unless they are explicitly removed with a
volume-deletion option.

The Compose username and `llm_benchmark_dev` password are reproducible local
development placeholders, not production credentials. Production secrets,
pool tuning, backups, high availability, and deployment hardening are outside
this POC.

The container listens on `0.0.0.0:8000`, while Compose publishes the API only
on host address `127.0.0.1:8000`:

- Swagger UI: <http://127.0.0.1:8000/docs>
- OpenAPI schema: <http://127.0.0.1:8000/openapi.json>

The PostgreSQL Docker validation observed a healthy `postgres` service, a
successfully completed `migrate` service, and running `api` and `worker`
services. A single uploaded synthetic multiple-choice sample was submitted as
`queued`, claimed by the worker, and completed with one persisted correct
`MockProvider` result and the expected artifacts. Restarting the worker did not
execute that completed run again. This validates bounded claim behavior, not
general crash recovery or production readiness.

## Registry CRUD API

The FastAPI application factory is:

```python
from llm_benchmark.api import create_app

app = create_app()
```

Registered endpoints, models, and datasets expose create, active-only list,
individual get, partial update, and soft-delete routes under `/api/v1`:

```text
POST   /api/v1/endpoints
GET    /api/v1/endpoints
GET    /api/v1/endpoints/{id}
PATCH  /api/v1/endpoints/{id}
DELETE /api/v1/endpoints/{id}

POST   /api/v1/models
GET    /api/v1/models
GET    /api/v1/models/{id}
PATCH  /api/v1/models/{id}
DELETE /api/v1/models/{id}

POST   /api/v1/datasets
POST   /api/v1/datasets/upload
GET    /api/v1/datasets
GET    /api/v1/datasets/{id}
PATCH  /api/v1/datasets/{id}
DELETE /api/v1/datasets/{id}
```

Only credential environment-variable names may be registered. API keys,
passwords, bearer tokens, and other secret values are rejected and are not
stored. Uvicorn is available for the documented local/Docker POC runtime, but
the API is not production-ready.

## Uploaded dataset API

`POST /api/v1/datasets/upload` accepts one `multipart/form-data` file plus:

- `name`
- `file_format`: `csv` or `jsonl`
- `split` (default `test`)
- optional `revision`
- optional `license`

The server streams the file with a bounded size policy, computes SHA-256,
validates and normalizes it, stores it beneath the configured runtime dataset
root, and creates a dataset registration. SQLite stores metadata rather than
the uploaded rows. `source_uri` is an opaque key such as
`upload://sha256/<64-lowercase-hex>.csv`; the checksum and adapter type are
also registered. Physical dataset paths are not portable provenance.

CSV requires `sample_id`, `question`, `correct_answer`, `category`, and at
least two contiguous ordered option columns beginning with `option_A` and
ending no later than `option_J`. JSONL requires `sample_id`, `question`, an
`options` list, `correct_answer`, and `category`. IDs must be unique; textual
fields must be non-empty; and `correct_answer` must match a label derived from
the ordered available options.

Small synthetic CSV example:

```csv
sample_id,question,option_A,option_B,correct_answer,category
demo-1,Which option is second?,First,Second,B,synthetic
```

Equivalent JSONL shape:

```json
{"sample_id":"demo-1","question":"Which option is second?","options":["First","Second"],"correct_answer":"B","category":"synthetic"}
```

Before uploaded content is benchmarked, its opaque key and registered checksum
must agree with the actual file digest. The resolved file must remain beneath
the resolved storage root, so escaping symlink/junction targets are rejected.
Verification itself creates no files or directories. Valid content is returned
as the same `DatasetExample` representation used by the benchmark pipeline.

## API workflow

The registered workflow is:

1. `POST /api/v1/endpoints` with `name`, `provider_type`, `base_url`, and an
   optional `credential_env_var`.
2. `POST /api/v1/models` with `name`, `model_identifier`, `endpoint_id`, and
   `reasoning_policy` plus optional capability/default metadata.
3. `POST /api/v1/datasets/upload` with the multipart fields above; retain the
   returned dataset `id`.
4. `POST /api/v1/runs` with `experiment_name`, `model_id`, `dataset_id`, and
   optional `seed`, `profile`, `sample_size`, `sample_ids`, or
   `category_filter`.
5. The separate worker atomically claims the queued run and executes it.
6. Poll `GET /api/v1/runs/{run_id}` for queued, running, completed, or failed
   state and the eventual summary.
7. `GET /api/v1/runs/{run_id}/results` for persisted sample outcomes.

Creates return HTTP `201`; successful get/list operations return HTTP `200`.
Registry routes manage registrations, the upload route stores and registers
portable provenance, and Run routes resolve registrations, preflight the exact
selection, and persist a queued submission. Provider execution is outside the
API request.

## Queued registered Run API

```text
POST /api/v1/runs
GET  /api/v1/runs?limit=&offset=&task_type=&status=&model_id=
GET  /api/v1/runs/{run_id}
GET  /api/v1/runs/{run_id}/trace?limit=&offset=&sample_id=
GET  /api/v1/runs/{run_id}/results
```

The list is paginated (`limit` up to 100) and compact; the detail returns a
typed summary per task type, a safe config view without URLs, paths or
credential variable names, and environment and identity read from the run's
artifacts; the trace route serves schema version 2 events and answers 409 for
legacy traces. See
[Read API for the results UI](docs/architecture.md#read-api-for-the-results-ui).
The list and detail routes cover MCQ and RAG runs.

Clients select registered model and dataset IDs. They cannot directly override
the provider, endpoint URL, credential value, model identifier, physical
dataset path, storage root, dataset source URI, checksum, adapter type,
artifact path, or output root. `RegisteredRunConfigResolver` constructs a
validated configuration from active registrations.

Before any run record is created, `RunPreflightService` applies the default
bounded API policy:

- `smoke` and `poc` are allowed.
- `full` is rejected by the Run API only.
- `max_selected_samples=100`.
- `max_sample_ids=100`.
- The dataset is loaded and existing sampling rules produce the exact
  selection.
- Unknown sample IDs, unknown categories, mixed valid/invalid categories, and
  empty selections are rejected.

A rejected preflight performs no provider call and creates no benchmark-run
row, sample-result row, or artifact directory. An accepted POST returns HTTP
`201` with `status=queued`, persists the exact preflight-selected sample count,
and leaves summary/start/completion fields null. It creates neither samples nor
artifacts. Clients poll the run GET route while the worker executes separately.

## Run lifecycle and durability

For an accepted registered run, `BenchmarkApplicationService` preserves short
transactions:

```text
queued transaction in the API request
-> atomic worker claim and running transaction
-> provider execution outside the API request with no open database transaction
-> atomic sample_results transaction
-> completed or failed transaction
```

Unparseable and request-failed samples are benchmark outcomes when the pipeline
completes; they are not orchestration failures.

CLI artifacts and API database records have different guarantees:

- CLI: artifacts under `outputs/<run_id>/`; JSONL append and JSON replacement
  are not one database transaction.
- Registered Run API: artifacts under `outputs/api/<run_id>/` plus durable run
  and sample records. Sample rows are written atomically, but database and
  filesystem artifacts do not form one cross-storage transaction.

Generated outputs, runtime databases, downloaded datasets, model weights, and
local caches are ignored by Git.

## Providers

- `MockProvider`: deterministic, offline, synthetic validation only.
- `LMStudioProvider`: native `POST /api/v1/chat`, explicit native reasoning
  mode, `store=false`, and message-only scoring.
- `OpenAICompatibleProvider`: `POST {base_url}/chat/completions`, optional
  request-time Bearer credential resolution, and no unverified native
  reasoning fields.

Reasoning content is never parsed as the final answer unless it is also
present in the provider's standard final-message field. Missing telemetry is
stored as null rather than invented.

## Datasets and attribution

The local fixture contains eight project-owned synthetic multiple-choice
questions. Its output is software-validation data, not a model score.

Uploaded CSV/JSONL datasets are stored in ignored runtime storage and are not
tracked by Git. Their registration records retain an opaque storage key,
checksum, adapter, split, license when supplied, and compact metadata; complete
dataset rows are not copied into SQLite.

The real benchmark source is:

- Dataset: `TIGER-Lab/MMLU-Pro`
- Homepage: <https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro>
- Pinned revision: `475d58ba0cc18a15fd5d4221f41919199e692331`
- Evaluated split: `test`
- Citation: MMLU-Pro, arXiv:2406.01574
- Recorded dataset license metadata: `MIT`

The dataset is not redistributed in this repository. Dataset licensing and
project licensing are separate and must be reviewed independently.

## Metrics and reproducibility

Current outputs include quality counts and rates, token usage, provider-reported
reasoning/final-output telemetry, successful and failed latency distributions,
run wall time, logical-duration sum, error distributions, category breakdowns,
resolved-config hash, dataset-manifest hash, prompt hash, parser/evaluator
versions, environment metadata, and a combined run fingerprint. Pricing and
cost calculation are not implemented.

## Local retrieval evaluation

Run the model-independent keyword baseline with versioned inputs and local artifacts:

```powershell
.\.venv\Scripts\python.exe -m llm_benchmark retrieval-run --config configs/retrieval_keyword_smoke.yaml
```

The four-query example reports hit rate 0.75, mean precision 0.375, mean recall
0.75, and MRR 0.75 at K=2. Each invocation writes a manifest, per-query JSONL,
and summary under `outputs/retrieval/<run_id>/`. No model or MCP server is needed.
See [Retrieval](docs/retrieval.md) for input schemas, path resolution, identity,
timing definitions, failure handling, and current scope.

## Local RAG evaluation

Run retrieval, bounded context construction, generation, and deterministic
answer/evidence evaluation over a small QA fixture:

```powershell
.\.venv\Scripts\python.exe -m llm_benchmark rag-run --config configs/rag_synthetic_smoke.yaml
```

The synthetic provider needs no model or network and validates the pipeline
only. Keyword, BM25, dense, and hybrid retrievers are supported; the
`*_openai_compatible_smoke.yaml` configs call a local OpenAI-compatible
endpoint after you set `model_id`. Each run writes a manifest, per-case JSONL,
and summary under `outputs/rag/<run_id>/`. Retrieval evidence recall, exact
match, abstention, citation validity, status counts, and token usage are
reported separately, without a combined score. See [RAG](docs/rag.md).

The config selects a registered prompt with `prompt_version` (default
`rag-grounded-json-v1`) and can request schema-constrained decoding with
`structured_output: json_schema`; both are recorded in the run identity.
Compare two recorded runs over the same suite and evaluation settings:

```powershell
.\.venv\Scripts\python.exe -m scripts.compare_rag_runs --suite examples/rag/policy_qa_smoke.json --baseline outputs/rag/<a> --candidate outputs/rag/<b> --output outputs/rag/<b>/comparison.json
```

## RAG runs through the API

Upload a RAG suite (the same strict JSON as `rag-run`) and submit a run
against a registered model:

```text
POST /api/v1/datasets/upload        file_format=rag_json
POST /api/v1/rag-runs               {"experiment_name", "model_id", "dataset_id",
                                     "retriever", "k", "max_context_chars",
                                     "embedding_profile"?, "hybrid"?,
                                     "prompt_version"?, "structured_output"?}
GET  /api/v1/runs/{run_id}          status, task_type, summary
GET  /api/v1/rag-runs/{run_id}/results
```

The same worker processes RAG runs. A mock endpoint selects the synthetic
provider; an OpenAI-compatible endpoint uses the registered model identifier
and base URL, with `max_output_tokens` and `timeout_seconds` taken from the
model's default generation config (256 and 60 when absent). Preflight limits
are 100 scenarios, `k` 20, `max_context_chars` 20000, and hybrid
`candidate_k` 100. Dense and hybrid runs name a server-side profile from
`configs/api/embedding_profiles.yaml` and need the `embeddings` extra:

```powershell
python -m pip install -e ".[dev,embeddings]"
```

Models load from the local Hugging Face cache only. In Docker, build with
`INSTALL_EMBEDDINGS=true docker compose build`, then populate the worker's
`hf_cache` volume once with an explicit download (the only step that uses the
network):

```powershell
docker compose run --rm --no-deps -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 worker python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', device='cpu')"
```

See [RAG](docs/rag.md#api-and-worker-runs).

## Tool-use runs through the API

Upload a `tool_suite_json_v1` suite (for example
`data/fixtures/tool/example_tools_v2.json`; the CLI reads the same format
through `suite_path`) and submit a run with the built-in local toolset:

```text
POST /api/v1/datasets/upload        file_format=tool_json
POST /api/v1/tool-runs              {"experiment_name", "model_id", "dataset_id",
                                     "max_wall_time_seconds"?, "runtime"?}
GET  /api/v1/runs/{run_id}          status, task_type, summary, config, identity
GET  /api/v1/runs/{run_id}/trace
GET  /api/v1/tool-runs/{run_id}/results
```

A mock endpoint selects the scripted demo provider (pipeline validation only,
scripted for the example suites); an OpenAI-compatible endpoint uses the
registered model with temperature 0 (`max_output_tokens` 512 and
`timeout_seconds` 30 when absent from the model's defaults). `runtime:
"mcp_stdio"` is rejected with 422 `mcp_runtime_unsupported`. Preflight limits
are 100 cases, a 120 s wall-time budget, and 8 provider turns and 8 tool calls
per case. Case rows are stored as the suite runs, so a failed run keeps the
rows recorded before the failure. See
[Tool-use API runs](docs/architecture.md#tool-use-api-runs).

## Security boundaries and limitations

- No authentication or authorization.
- One worker processes runs sequentially. There is no retry, lease, heartbeat,
  stale-run recovery, cancellation, resume, concurrency, or rate limiting.
  Only the run list is paginated.
- No endpoint SSRF allowlist or local dataset-root allowlist.
- No explicit Hugging Face cache-only/download policy in the API.
- Preflight and execution currently load the dataset independently.
- Uploaded files currently use local disk storage; there is no object storage
  or distributed locking.
- Generic registry CRUD is an administrative trust boundary that still needs
  explicit hardening and authorization.
- No streaming transport.
- No production deployment configuration.
- Sample-result API responses include raw model responses and should not be
  exposed to untrusted users.
- Public run responses omit persisted internal failure messages and expose
  only the high-level error type.
- Actual secrets are never persisted; only credential environment-variable
  names may be stored.
- The registered API/worker path runs multiple-choice and RAG evaluations.
  Tool-use and standalone retrieval evaluation have separate CLI commands and
  are not integrated into it. RAG API runs support mock (synthetic) and
  credential-free OpenAI-compatible endpoints only; the worker loads the
  embedding model once per dense/hybrid run.
- Execution traces are diagnostic lifecycle data. Events are buffered in
  memory and successful pipelines write `trace.jsonl` on a best-effort basis;
  missing trace persistence is not reported separately in the summary or DB.

## Validation and roadmap

Historical local-model and reasoning calibration results are recorded in
[Validation](docs/validation.md). They describe specific local configurations
and do not establish statistical model quality, general provider reliability,
or production readiness.

Run comparison is available over the API as `GET /api/v1/runs/compare` for
MCQ, RAG and tool-use runs. The bounded queued-run worker is also implemented.
Suggested next increments are authentication/authorization and explicit worker
reliability policies, only after the current contracts stabilize. Leases,
heartbeat/stale recovery, retry/resume, pricing, and additional deterministic
task families remain future work.

The step-by-step plan, phase status, and branch/PR workflow are in
[Roadmap](docs/roadmap.md). CI (`.github/workflows/ci.yml`) runs on every pull
request and on `main`, in two jobs:

- **Python:** `ruff check .` and the offline `pytest -q` suite.
- **Frontend:** lint, typecheck, tests and build for `ui/`, plus the OpenAPI
  drift check.

No project license has been selected yet.
