# Architecture

## Design goals

The project separates benchmark semantics from transport, persistence, and HTTP
delivery. Dataset selection, prompt construction, parsing, scoring, request
configuration, and measurement metadata remain explicit and reproducible.

The implementation currently provides two execution paths:

- The CLI directly executes a validated YAML configuration and writes
  filesystem artifacts.
- The Run API resolves registered resources, preflights the exact workload,
  and persists a queued run. A separate worker atomically claims and executes
  queued work through the application service.

## Component responsibilities

| Component | Primary file | Responsibility |
| --- | --- | --- |
| CLI | `src/llm_benchmark/cli.py` | Load YAML, apply explicit overrides, call the runner, print a concise result |
| Configuration | `src/llm_benchmark/config.py` | Strict immutable Pydantic configuration and canonical serialization inputs |
| Dataset layer | `src/llm_benchmark/datasets.py` | Local, pinned Hugging Face, or verified uploaded loading; filtering, deterministic sampling, manifest construction |
| Dataset adapters | `src/llm_benchmark/dataset_adapters.py` | Validate pandas-backed CSV/JSONL input and normalize it to `DatasetExample` records |
| Dataset storage | `src/llm_benchmark/dataset_storage.py` | Bounded content-addressed storage, opaque-key parsing, checksum and physical-containment verification |
| Dataset ingestion | `src/llm_benchmark/dataset_ingestion.py` | Coordinate storage, adapter validation, compact registration metadata, and failure compensation |
| Prompt layer | `src/llm_benchmark/prompting.py` | Versioned multiple-choice prompt and template hash |
| Task adapter | `src/llm_benchmark/task_adapters.py` | Own task-specific prompt construction and normalized-response evaluation; currently implements multiple choice only |
| Execution trace | `src/llm_benchmark/trace.py` | Shared trace schema v2: envelope, event-specific payloads bound to evaluation families, recorders with per-scenario elapsed time, and the field-driven sanitizing serializer |
| Trace storage | `src/llm_benchmark/trace_storage.py` | `JsonlTraceWriter` and the streaming, best-effort `JsonlTraceRecorder` used by RAG and tool runs |
| Tool runtime | `src/llm_benchmark/tool_use/runtime.py` | Standalone registration, strict argument validation, synchronous handler execution, and normalized immutable results; not wired into the benchmark pipeline |
| Tool-call normalization | `src/llm_benchmark/tool_use/calling.py` | Validate supplied response data into immutable text, ordered ToolCall snapshots, and finish reason; no HTTP or tool execution |
| Tool requests | `src/llm_benchmark/tool_use/requests.py` | Map explicitly selected registrations and initial or conversation messages into independent request payloads |
| Tool conversation | `src/llm_benchmark/tool_use/conversation.py` | Immutable ordered messages, conversation-wide call IDs, and matched tool-result messages |
| Bounded tool loop | `src/llm_benchmark/tool_use/loop.py` | Sequential provider/tool execution under per-invocation budgets; explicit stop reasons, not task scores |
| Tool-loop evaluation | `src/llm_benchmark/tool_use/evaluation.py` | Pure per-invocation comparison against immutable expectations; separate matching flags and call counts |
| Tool scenarios | `src/llm_benchmark/tool_use/scenarios.py` | Immutable synthetic inputs, selected tools, loop policy, and evaluation expectations |
| Scenario request preparation | `src/llm_benchmark/tool_use/scenario_requests.py` | Resolves selected registrations and creates initial conversations without copying evaluation expectations into requests |
| Tool suite | `src/llm_benchmark/tool_use/suite.py` | Sequential scenario execution through injected providers, returning immutable evaluations |
| Tool reporting | `src/llm_benchmark/tool_use/reporting.py` | Pure aggregation with explicit denominators, unavailable counts, and stop-reason distribution |
| Tool-provider results | `src/llm_benchmark/tool_use/provider_models.py` | Frozen result/status contract and validated nullable telemetry for the separate tool-turn operation |
| Provider layer | `src/llm_benchmark/providers.py` | Provider protocol, factory, Mock, LM Studio native, and OpenAI-compatible adapters |
| Parser | `src/llm_benchmark/parser.py` | Strict deterministic parsing against actual allowed labels |
| Runner | `src/llm_benchmark/runner.py` | Orchestrate provider execution, timing and telemetry, write artifacts, and aggregate metrics |
| Metrics | `src/llm_benchmark/metrics.py` | Quality, reliability, token, latency, and category aggregation |
| Artifact storage | `src/llm_benchmark/storage.py` | Append JSONL and atomically replace individual JSON files |
| Reproducibility | `src/llm_benchmark/reproducibility.py` | Canonical hashes and the shared best-effort `environment_snapshot()` (runtime and code provenance) used by all four evaluation families |
| Database foundation | `src/llm_benchmark/db/engine.py`, `models.py` | SQLAlchemy engine/session, portable ORM schema, SQLite foreign keys |
| Repositories | `src/llm_benchmark/db/repositories.py` | Transactional persistence rules and immutable records |
| Registered config resolver | `src/llm_benchmark/run_resolution.py` | Build a safe RunConfig from active registry records |
| Run preflight | `src/llm_benchmark/run_preflight.py` | Apply bounded submission limits and validate the exact dataset selection |
| Application service | `src/llm_benchmark/application.py` | Run lifecycle, short transaction boundaries, runner invocation, result persistence |
| Worker | `src/llm_benchmark/worker.py` | Atomically claim one queued run, execute it outside the API request, and poll without busy waiting |
| Comparison service | `src/llm_benchmark/comparison.py` | Read two completed runs through reader protocols, validate strict comparability, and return immutable comparisons; `assess()` reports the same differences without raising |
| Run comparison API | `src/llm_benchmark/api/run_comparison.py`, `comparison_common.py`, `mcq_comparison.py`, `rag_comparison.py`, `tool_comparison.py` | `GET /api/v1/runs/compare`: typed comparison of two completed runs per family, with reasons when they cannot be compared |
| FastAPI boundary | `src/llm_benchmark/api/` | Strict schemas, dependency wiring, thin CRUD and Run routes, safe HTTP errors |
| Read API views | `src/llm_benchmark/api/run_views.py`, `api/trace_schemas.py`, `api/cors.py` | Typed run list/detail/trace responses for the UI, safe config allowlist, CORS origins from the environment |
| Tool suite files | `src/llm_benchmark/tool_use/suite_file.py` | Strict `tool_suite_json_v1` loader shared by CLI `suite_path` configs and uploaded tool suites |
| Tool API runs | `src/llm_benchmark/tool_use/run_resolution.py`, `run_preflight.py`, `application.py`, `api/tool_run_routes.py` | Registered tool-use runs with the built-in local toolset: resolution, bounded preflight, worker lifecycle with per-case persistence, results route |
| Run artifact reader | `src/llm_benchmark/run_artifacts.py` | Read `environment.json`, `manifest.json` and `trace.jsonl` of an API run with path containment and size limits |
| Results UI | `ui/` (`src/api/`, `src/app/`, `src/components/`, `src/pages/`) | Read-only React app over the read API, with an API client typed from the generated OpenAPI schema; see [Results UI](#results-ui) |
| OpenAPI export | `scripts/export_openapi.py` | Write `ui/src/api/openapi.json` from `create_app().openapi()` without a server or database |

## Overall architecture

```mermaid
flowchart LR
    subgraph EntryPoints[Entry points]
        CLI[CLI]
        RegistryAPI[Registry CRUD API]
        UploadAPI[Dataset upload API]
        RunAPI[Run submission API]
        Worker[Benchmark worker]
    end

    CLI --> Config[RunConfig]
    Config --> Runner[Benchmark runner]

    RegistryAPI --> Repositories[Repositories]
    UploadAPI --> Ingestion[DatasetIngestionService]
    Ingestion --> UploadedFiles[(Uploaded dataset files)]
    Ingestion --> Repositories
    RunAPI --> Resolver[RegisteredRunConfigResolver]
    Resolver --> Preflight[RunPreflightService]
    UploadedFiles --> Preflight
    Preflight --> Queued[(Queued benchmark runs)]
    Worker --> Queued
    Worker --> AppService[BenchmarkApplicationService]
    AppService --> Runner
    AppService --> Repositories

    Runner --> Dataset[Dataset loading and sampling]
    UploadedFiles --> Dataset
    Runner --> Providers[Provider adapters]
    Runner --> Artifacts[JSONL and JSON artifacts]
    Repositories --> DB[(SQLite default or PostgreSQL integration DB)]
```

## CLI execution

```text
YAML + --set overrides
-> load_config
-> immutable RunConfig
-> run_benchmark / execute_benchmark
-> dataset loading and sampling
-> prompt / provider / parser / evaluation
-> results.jsonl and JSON artifacts
```

The CLI does not use repositories, the application service, or Run API
guardrails. Its configured `full` profile remains available.

## Evaluation task boundary

The framework-independent `TaskAdapter` protocol separates task-specific
behavior from provider-neutral runner orchestration. The runner selects data,
calls providers, records timing and normalized telemetry, writes artifacts,
and aggregates metrics. The adapter builds the task prompt, supplies its
stable prompt-template hash, and evaluates the normalized provider response.

```mermaid
flowchart LR
    Example[DatasetExample] --> Adapter[TaskAdapter]
    Adapter --> Prompt[Task prompt]
    Prompt --> Provider[Provider adapter]
    Provider --> Response[ProviderResponse]
    Response --> Adapter
    Adapter --> Outcome[TaskEvaluationOutcome]
    Outcome --> Runner[Benchmark runner]
    Runner --> Results[Results, artifacts, and metrics]
```

`MultipleChoiceTaskAdapter` is the only implemented task adapter. It delegates
to the existing versioned multiple-choice prompt builder and strict parser,
then preserves the established `correct`, `incorrect`, `unparseable`, and
`request_failed` classification policy. Its prompt-template hash remains the
existing prompt hash and continues to participate in the run fingerprint.

This boundary does not add RAG, tool calling, MCP, agent loops, or additional
task types. Existing CLI, Run API, worker,
providers, configuration hashes, artifacts, comparison, and database
persistence continue to use the same contracts.

## Execution trace boundary

MCQ, RAG, and tool runs write `trace.jsonl` in one shared schema defined in
`src/llm_benchmark/trace.py` and persisted through
`src/llm_benchmark/trace_storage.py`. The trace is diagnostic lifecycle data:
`results.jsonl` stays the authoritative per-case result and `summary.json` the
aggregate. Traces are artifact-only; there is no trace table. MCQ, RAG and
tool-use API runs serve their trace through `GET /api/v1/runs/{id}/trace`, which reads the
artifact and answers 409 `unsupported_trace_schema_version` for legacy traces
(see [Trace route](#trace-route)).

### Versioning and legacy traces

Every row carries `schema_version: 2` (`TRACE_SCHEMA_VERSION`). The trace is
versioned independently: its version is not part of any artifact schema
version, and it does not enter config, manifest, prompt, or generation hashes
or any run fingerprint. A trace contract change bumps only
`TRACE_SCHEMA_VERSION`.

A row without `schema_version`, or with `schema_version: 1`, is a legacy trace.
Version 1 covers both the earlier MCQ rows (no version field) and the earlier
tool rows (`schema_version: 1`, `case_id`, run-relative `elapsed_ms`). Readers
must report legacy traces as an unsupported version and must not interpret
them as version 2.

### Envelope

| Field | Meaning |
| --- | --- |
| `schema_version` | Always `2` |
| `sequence` | Starts at 1 and increases by one per recorded event within a run |
| `event_type` | One of `scenario_started`, `retrieval_query`, `retrieval_result`, `model_request`, `model_response`, `tool_call`, `tool_result`, `final_answer`, `task_evaluation`, `scenario_completed`, `error` |
| `timestamp` | UTC ISO-8601 wall-clock time from an injectable clock |
| `elapsed_ms` | Milliseconds since the most recent `scenario_started` of the same `(sample_id, model)` scenario, on an injectable monotonic clock; `null` outside a started scenario |
| `run_id` | Run identifier |
| `sample_id` | MCQ sample ID, RAG query ID, or tool case ID |
| `model` | Model ID when the run has one; `null` for synthetic/mock providers without a model configuration |
| `data` | The event payload, with exactly the payload's declared fields |

The `elapsed_ms` key includes `model` because MCQ runs the same `sample_id`
once per configured model, so `sample_id` alone does not identify a scenario;
keying by `(sample_id, model)` keeps each scenario's start separate even if
scenarios were interleaved.

### Payloads and families

Each event type accepts only the payload classes registered for it in
`_PAYLOADS_BY_EVENT: dict[TraceEventType, tuple[type, ...]]`, and every payload
declares the families (`mcq`, `rag`, `tool`) that may record it. A recorder is
constructed for exactly one `TraceFamily`; a payload of another family, or one
not allowed for the event type, is rejected as a programming error before a
sequence number is consumed. The MCQ runner creates an MCQ recorder and
replaces an injected recorder of another family.

| Event | MCQ | RAG | Tool |
| --- | --- | --- | --- |
| `scenario_started` | `ScenarioStarted(provider, task_type)` | same | same |
| `retrieval_query` | — | `RetrievalQuery(requested_k)` | — |
| `retrieval_result` | — | `RetrievalResult(retrieved_chunk_count, latency_ms)` | — |
| `model_request` | `McqModelRequest(provider, reasoning_mode, output_budget_provenance)` | `RagModelRequest(provider, context_chunk_count, context_char_count)` | `ToolModelRequest(turn)` |
| `model_response` | `McqModelResponse(request_status, token fields, latency_ms, time_to_first_token_ms, tokens_per_second)` | `RagModelResponse(request_status, finish_reason, input_tokens, output_tokens, latency_ms)` | `ToolModelResponse(request_status, error_type, normalization_error_type, loop_latency_ms)` |
| `tool_call` | — | — | `ToolCall(call_id, tool_name)` |
| `tool_result` | — | — | `ToolResult(call_id, tool_name, tool_status, error_type, loop_latency_ms)` |
| `final_answer` | — | `RagFinalAnswer(parse_status, citation_count, abstained)` | `ToolFinalAnswer()` (no fields) |
| `task_evaluation` | `McqEvaluation(evaluation_status, is_correct)` | `RagEvaluation(evaluation_status, answer_exact_match)` | `ToolEvaluation(tool_necessity, trajectory_error, matched_trajectory_index, tool_sequence_match, arguments_match, final_answer_match)` |
| `scenario_completed` | `McqScenarioCompleted(request_status, parse_status, evaluation_status)` | `ScenarioCompleted(stop_reason)` | same |
| `error` | `TraceError(stage, error_type)` | same | same |

Evaluation payloads name what they measure. RAG uses `answer_exact_match`, not
`is_correct`, and tool evaluation reports separate trajectory signals with no
composite correctness flag. `trajectory_error` holds a
`TrajectoryErrorCategory` value or `null`. All payload fields are optional;
missing measurements are `null`, never invented.

### Event sequences per scenario

MCQ, per `(model, sample)`: `scenario_started → model_request → model_response
→ task_evaluation → scenario_completed`. A normalized request failure follows
the same sequence. An observable provider or task-adapter exception records an
`error` event (`stage` `provider_execution` or `task_evaluation`) and the
exception propagates. MCQ has no retrieval, tool, or `final_answer` events.

RAG, per query. `scenario_completed.stop_reason` is the case status:

| `stop_reason` | Events after `model_request` | `final_answer` |
| --- | --- | --- |
| `completed` | `model_response`, `final_answer` (`parse_status: parsed`), `task_evaluation` (`evaluated`), `scenario_completed` | present |
| `invalid_response` | `model_response`, `final_answer` (`parse_status` = parse failure code), `task_evaluation` (`not_evaluated`), `scenario_completed` | present |
| `incomplete_response` | `model_response` (non-`stop` `finish_reason`), `task_evaluation` (`not_evaluated`), `scenario_completed` | **absent**: the response never reached the parser |
| `provider_failed` | `model_response` (`request_status: failed`), `error` (`stage: generation`, `error_type: provider_failed`), `task_evaluation` (`not_evaluated`), `scenario_completed` | **absent**: no response |

Every RAG sequence starts with `scenario_started → retrieval_query →
retrieval_result → model_request`.

Tool, per case: `scenario_started`, then for each provider turn
`model_request → model_response` followed by `tool_call → tool_result` per
executed call, then `final_answer` (only when `stop_reason` is
`final_response`), `task_evaluation`, and `scenario_completed`. For every other
stop reason (`provider_failed`, `invalid_response`, `invalid_conversation`,
`completion_unconfirmed`, `tool_not_allowed`, `tool_call_limit`,
`provider_turn_limit`, `wall_time_limit`) `final_answer` is **absent** by
design, not missing.

In RAG and tool runs, `scenario_completed` is emitted only after the
authoritative result row was persisted. A run that fails while saving a case
therefore ends its trace at `task_evaluation`.

### Serialization and redaction

The serializer does not trust an injected event. It checks the exact
`TraceEvent` type and the payload type allowed for the event type, then walks
the payload's `dataclasses.fields()`:

- strings are sanitized and bounded to 256 characters;
- `int` fields accept only `int` (a `bool` is rejected); `bool` fields accept
  only `bool` (an `int` is rejected);
- `float` fields accept `int` or `float` but not `bool`, and reject NaN and
  ±infinity;
- fields marked as counts (`requested_k`, chunk and character counts,
  `citation_count`, RAG token counts, `turn`, `matched_trajectory_index`) and
  `elapsed_ms` must be nonnegative.

MCQ token fields (`input_tokens`, `total_output_tokens`,
`reasoning_output_tokens`, `final_output_tokens`, `total_tokens`) are
deliberately not count-checked. The MCQ providers pass reported token values
through without a sign check, and `ProviderResponse`/`BenchmarkResult` do not
validate them, so `results.jsonl` can contain a negative reported value (and a
`total_tokens` summed from one); the derived `final_output_tokens` is guarded
and is `null` instead. The trace mirrors `results.jsonl` for consistency;
fixing the source is outside the trace contract (see the data-quality note in
[Validation](validation.md)).

Absolute Windows/POSIX path-like strings become `[REDACTED_PATH]`, and
recognizable Authorization, Bearer, API-key, token, password, and secret
assignments become `[REDACTED]`. Prompt text, raw responses, raw reasoning,
answer and context text, tool arguments and outputs, credentials, and
provider error messages are never payload fields. Unlabelled arbitrary values
cannot always be recognized as secrets, so callers must still keep sensitive
values out of identifiers. Tests parametrize the path, credential, length, and
type checks over every string field of every registered payload, so a new
field cannot bypass them.

RAG payloads are built only from the ranking, the context sizes, and the case
result. Gold answers, gold evidence IDs, answerability, query text, context
text, answer text, and chunk ID lists never reach the trace; a sentinel test
checks the written bytes.

Tool `call_id` values are protected in two layers. The tool runtime already
restricts call IDs to `^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$`, so a model-supplied
ID carrying a secret, a path, or more than 128 characters is rejected before
it reaches the trace. The shared serializer additionally sanitizes and bounds
`call_id` and `tool_name`, which earlier tool traces wrote unsanitized.

### Persistence and `trace_status`

MCQ keeps an `InMemoryTraceRecorder` and writes `trace.jsonl` once, after a
successful run, by temporary-file replacement; a write failure is swallowed.
An MCQ trace is therefore either complete or absent, and absence means
incomplete. For that reason MCQ has no `trace_status` field, and its summary
and manifest are unchanged.

RAG and tool runs use `JsonlTraceRecorder`, which appends and fsyncs each event
as it is recorded. It never overwrites an existing `trace.jsonl`. An `OSError`
while creating or appending disables further writes but never fails the run;
an invalid payload is a programming error and raises. Their manifests carry
`trace_status`:

- `null` on every running manifest;
- `complete` or `incomplete` only when the manifest reaches `completed` or
  `failed`.

`trace_status` is meaningful only on the terminal manifest. It reports whether
every recorded event was persisted, not whether the run succeeded: a failed run
can have a `complete` trace of the events it reached. Keeping it `null` while
running means a crashed worker never leaves a `running` manifest that claims a
complete trace during stale-run recovery. `trace_status` is outside the run
identity.

### Latency: one measurement point

The trace never measures latency itself; it carries the value written to
`results.jsonl`, and tests assert equality for the same case.

- MCQ `latency_ms` is the provider's `ProviderResponse.latency_ms`.
- RAG `run_rag_suite` times exactly `retriever.retrieve` and exactly
  `provider.generate` with `time.perf_counter` (injectable). The values are
  stored on `RagSuiteCase` and reused by `results.jsonl`
  (`retrieval_latency_ms`, `generation_latency_ms`), the summary totals, and
  the trace. A provider failure still records its generation latency.
- Tool `loop_latency_ms` is measured once in `run_tool_loop` with
  `latency_clock` (default `time.perf_counter`, injectable) and stored on
  `ToolLoopResult` aligned with its provider and tool results. `results.jsonl`
  writes the same values as `provider_outcomes[].loop_latency_ms` and
  `tool_outcomes[].loop_latency_ms`. Measured latencies are excluded from
  `ToolLoopResult` equality.

The tool loop uses two separate injectable clocks. `clock` (default
`time.monotonic`) enforces `max_wall_time_seconds`; `latency_clock` measures
latency. On Windows with Python 3.12, `time.monotonic` ticks at about 15.6 ms,
which quantized short local tool latencies to 0 or about 15.6 ms;
`time.perf_counter` has sub-microsecond resolution.

Exact `loop_latency_ms` boundaries in `tool_use/loop.py`:

- **Model turn.** Starts right after `model_request` is emitted. Covers the
  lookup of `generate_tool_conversation_with_timeout`, the remaining-budget
  calculation, and the provider call (`generate_tool_conversation` or its
  timeout variant). Provider-side response normalization
  (`normalize_openai_tool_response` in `providers.py`) runs inside that call
  and is included. Ends as soon as the call returns, before the loop checks
  the result type, appends to the conversation, or emits `model_response`.
- **Tool call.** Starts right after `tool_call` is emitted. Covers the lookup
  of `execute_with_timeout`, the remaining-budget calculation, and the
  executor call. For the local `ToolRuntime` that includes Pydantic argument
  validation and the handler; for MCP, the `ValidatingExternalToolExecutor`
  argument validation and the delegated MCP call. Ends as soon as the call
  returns, before the result type and call-ID checks and the conversation
  append. A `ToolExecutionTimeout` records no result and no latency.

`loop_latency_ms` differs from `provider_telemetry.latency_ms`, which is the
OpenAI-compatible transport duration. Transport latency ends before
normalization and is `null` for synthetic providers; `provider_telemetry` is
unchanged. For synthetic or mock providers, `loop_latency_ms` measures local
Python execution and is not a performance claim. The summary has no
`loop_latency_ms` aggregate yet.

### Tool trace mapping and the loop boundary

Tool traces moved from their own version 1 format to the shared schema. No
information was dropped:

| Version 1 tool row | Version 2 |
| --- | --- |
| `schema_version: 1` | `schema_version: 2` |
| `case_id` | `sample_id` |
| `elapsed_ms` since run start | `elapsed_ms` since the case's `scenario_started` |
| — | `timestamp`, `model` |
| `data.turn` | `ToolModelRequest.turn` |
| `model_response` `status`, `error_code`, `normalization_error_code` | `request_status`, `error_type`, `normalization_error_type` |
| `model_response`/`tool_result` `latency_ms` (monotonic) | `loop_latency_ms` (perf_counter, equal to `results.jsonl`) |
| `tool_call`/`tool_result` `call_id`, `tool_name` | unchanged names, now sanitized |
| `tool_result` `status`, `error_code` | `tool_status`, `error_type` |
| `scenario_completed` `stop_reason`, emitted before evaluation | unchanged field, emitted after `task_evaluation` |
| — | `final_answer`, `task_evaluation` |

`tool_use.loop` and `tool_use.evaluation` must not import `llm_benchmark.trace`
(an existing import-boundary test enforces this). The loop therefore keeps
emitting `(kind, metadata)` pairs for `model_request`, `model_response`,
`tool_call`, and `tool_result`. `tool_use/suite.py` converts them into typed
payloads (an unknown kind or field is an error) and owns `scenario_started`,
`final_answer`, `task_evaluation`, and `scenario_completed`. The external and
MCP suites delegate to `run_tool_suite`, so MCP runs produce the same events.

### Golden traces

`tests/test_trace_golden.py` runs one synthetic MCQ, RAG, and tool run with
injected wall and monotonic clocks and a fixed run ID, and compares each
`trace.jsonl` byte for byte with `tests/fixtures/traces/{mcq,rag,tool}_golden.jsonl`.
Regenerate after an intentional trace change with
`pytest tests/test_trace_golden.py --update-golden`. A golden file is never
updated without reviewing its diff by hand; an unexpected change in order,
fields, or values is a contract change, not a fixture refresh.

### Known limitations

- `RagProviderError` carries no code and the RAG case discards the exception,
  so the `results.jsonl` row has `failure_code: null` and the trace `error`
  event uses the generic `error_type: provider_failed`.
- Tool `scenario_started.provider` is `null`; the suite does not receive the
  provider kind.
- Unexpected MCQ execution failures do not persist their in-memory trace.
- Traces are not stored in the database and have no API yet.

## Tool runtime boundary

`tool_use/runtime.py` is a standalone synchronous module using only the standard
library and Pydantic. It has no provider, runner, trace, API, worker, or database
dependency and performs no filesystem or network operations itself. Importing
it does not initialize runtime storage or a database.

- `ToolDefinition` is a frozen name/description pair. Names use ASCII letters,
  digits, underscores, and hyphens, start with a letter, and contain at most
  64 characters. Descriptions must be non-blank strings of at most 512 characters.
- `ToolRegistration` binds a definition to a Pydantic `BaseModel` subclass and
  a callable handler. Registration requires the argument model's config to
  set `strict=True` and `extra="forbid"`; nested models and field overrides
  are not recursively audited.
- `ToolRegistry` rejects duplicate names, resolves registrations by name, and
  lists definitions in sorted name order. This guarantees listing order, not
  deterministic behavior of arbitrary handlers.
- `ToolCall` stores a frozen snapshot of a JSON object and validates its call
  ID: ASCII alphanumeric first character, followed by alphanumerics,
  underscores, or hyphens, with a 128-character maximum. This is syntax
  validation, not detection of every possible secret.
- `ToolResult` stores a frozen output snapshot, status, and closed error code.
  Both snapshot properties return newly decoded copies, so mutating the
  original data or a returned nested object cannot change the stored value.

Arguments must be an actual dictionary. Nested arguments and outputs accept
only JSON scalars, lists, and string-keyed dictionaries; non-finite floats,
tuples, sets, bytes, and arbitrary objects are rejected. Snapshots use sorted
keys, compact JSON, and UTF-8 encoding. Output may be any supported JSON value.

`ToolRuntime.execute()` looks up the tool, validates arguments with the
registered model, calls its handler with that model instance, validates the
returned JSON value, and checks serialized output size before returning a
`ToolResult`. Unknown tools and Pydantic validation failures do not call a
handler. Handler `Exception` values become fixed failure outcomes without
exception text; `BaseException` propagates. Non-validation programming errors
from argument validation also propagate.

`ToolExecutionStatus` and `ToolErrorCode` are closed string enums. The result
constructor requires enum members rather than arbitrary strings and enforces
the following matching pairs (shown by their string values):

| Status | Error code |
| --- | --- |
| `succeeded` | `None` |
| `tool_not_found` | `tool_not_found` |
| `invalid_arguments` | `invalid_arguments` |
| `execution_failed` | `tool_execution_failed` |
| `invalid_output` | `invalid_tool_output` |
| `output_too_large` | `tool_output_too_large` |

Failed results cannot contain output. Invalid setup or direct construction
raises an exception rather than producing an execution outcome.

The default `max_output_bytes` is 65,536 and must be a positive integer.
The limit includes JSON syntax and is checked after serialization to UTF-8;
oversized results return no output. It is not a handler memory or execution-time
limit. Handlers and model validators are trusted application code and are not
sandboxed; their side effects are not prevented. There is no input-size budget,
timeout, cancellation, or registry thread-safety mechanism in this slice.

Initial request mapping and a separate tool-turn provider operation are
available through the boundaries below, with mock-transport validation only.
Tool-result messages and a standalone bounded tool loop are implemented below.
Standalone tool-loop evaluation is described below; it does not execute tools.
The runtime does not produce benchmark scores, traces, artifacts, or database
records and is not connected to the existing benchmark execution paths.

### Deterministic example tools

`tool_use/builtin_tools.py` supplies `create_example_tool_registry()`, which creates a fresh
registry containing `calculator` and `lookup_city_code`. Registries have
independent membership and share the argument-model classes and handler
functions. Importing the module defines models, functions, and a read-only
synthetic lookup mapping; it does not create a registry or execute a tool.

Both argument models require `strict=True` and `extra="forbid"`:

- `calculator` accepts `operation` (`add`, `subtract`, `multiply`, `divide`)
  and integer `left`/`right` operands in the inclusive range -1,000,000 to
  1,000,000. It returns a `result` field. Division uses Python floating-point
  arithmetic, not exact decimal arithmetic. Division by zero raises a handler
  error which the runtime normalizes to `execution_failed` with
  `tool_execution_failed`, without exposing the exception message.
- `lookup_city_code` accepts a 1-64 character `city` key containing lowercase
  ASCII words separated by single underscores. Its fixed three-entry mapping
  is synthetic. A known key returns `found=true` and a `code`; an unknown but
  valid key returns `found=false` and `code=null` with status `succeeded`.
  Keys are not automatically trimmed or case-normalized.

These handlers perform only arithmetic or in-memory lookup. They reuse the
runtime's validation, JSON snapshots, output limit, and error normalization.
The operand range is a tool-specific value constraint, not a general input-byte
budget. These examples add no timeout, sandbox, provider calls, persistence,
or tool-selection evaluation.

## Tool-call response normalization

`tool_use/calling.py` exposes `normalize_openai_tool_response(body, *,
max_arguments_bytes=65_536, max_total_arguments_bytes=262_144)`. It consumes
already-decoded response data, not an HTTP response or JSON response-body text.
It imports only standard-library modules and the existing `ToolCall` contract
and JSON-validation error from `tool_use/runtime.py`.

The returned frozen `NormalizationToolTurn` keeps `content`, a tuple of ordered
`tool_calls`, and `finish_reason` separate. Text and finish reason are preserved
without trimming or inferred meaning. Missing optional fields become `None`
or an empty calls tuple. A turn requires non-blank text or at least one valid
call: null or blank content is accepted when valid calls are present. Reasoning
and unrelated response metadata are not used as final content or copied into
the normalized turn.

The accepted envelope is an actual dictionary containing exactly one choice,
whose message has role `assistant`. Content and finish reason must be strings
or null. Calls must be function calls with string IDs, names, and JSON-encoded
argument strings. Argument JSON must decode to an object; duplicate keys at
any nesting level, nonstandard numeric constants, non-finite numbers, and
values outside the runtime's strict JSON contract are rejected.

Each call reuses `ToolCall` validation and immutable snapshots. Accepted IDs
are preserved exactly, not repaired or generated. Duplicate call IDs reject
the response. One malformed call rejects the whole response even if valid text
or other valid calls are present; no partial turn is returned. Tool names are
syntax-checked but are not resolved against a registry, and arguments are not
validated against a registered tool's Pydantic schema here.

### Argument budgets and errors

Both limits must be positive integers, excluding booleans. The per-call limit
is 65,536 bytes by default; the independent aggregate limit is 262,144 bytes.
Limits count the original arguments strings encoded as UTF-8, including JSON
syntax, whitespace, and escape sequences, before JSON parsing. They do not
limit the full response body, content length, handler execution, or overall
memory usage.

Expected malformed inputs raise `ToolCallNormalizationError` with a closed
`ToolCallNormalizationErrorCode` and fixed message, without raw payloads or a
chained parser exception:

| Code | Rejection |
| --- | --- |
| `invalid_response` | Invalid envelope, choice count, message, or role |
| `invalid_content` | Content is neither a string nor null |
| `invalid_finish_reason` | Finish reason is neither a string nor null |
| `empty_turn` | Neither non-blank text nor a valid call is present |
| `invalid_tool_call` | Invalid call structure or ID/name contract |
| `unsupported_tool_type` | A string tool type other than `function` |
| `duplicate_call_id` | A repeated ID within the response |
| `invalid_arguments` | Non-string, malformed, non-object, or unsupported JSON arguments |
| `duplicate_argument_key` | A repeated JSON object key |
| `arguments_too_large` | Per-call UTF-8 budget exceeded |
| `total_arguments_too_large` | Aggregate UTF-8 budget exceeded |

Invalid limit configuration raises `ValueError`; invalid direct construction
of a turn or error raises `TypeError` or `ValueError`. Unexpected failures are
not broadly caught, and `BaseException` propagates. This error contract is
separate from the runtime's execution status/code pairs: normalization never
returns a `ToolResult` or runs a handler.

Payload fields are excluded from the turn's generated representation, but
successful text and argument snapshots are not secret-redacted. Call-ID syntax
checks do not detect every secret. Callers must not assume that successful
normalized data is safe to log or publish.

This standalone module does not initialize a registry or runtime, resolve
tools, perform filesystem/network operations, or import provider, runner,
trace, API, worker, or database components. It does not change `ProviderResponse`,
`generate()`, config hashes, artifacts, or persistence. Streaming chunks,
multiple choices, multimodal content, live provider integration, bounded agent
loops, and tool-call evaluation are outside this boundary.

## Initial tool-turn provider boundary

`tool_use/requests.py` prepares an initial request without HTTP, credential reads,
or handler execution. The frozen `ToolTurnRequest` accepts non-blank UTF-8 user
text, optional non-blank system text, and a non-empty tuple of explicitly
selected `ToolRegistration` objects. Duplicate tool names are rejected. Tools
are serialized in name order without changing the input selection; their
names, descriptions, and validation-mode Pydantic JSON Schemas are copied into
independent payloads. Nested schema references are preserved, not resolved or
rewritten. Schema hooks remain trusted application code; a JSON-serializable
object schema does not establish compatibility with any particular endpoint.

`build_openai_tool_payload()` requires an `openai_compatible` config. It emits
`model`, initial `messages`, `tools`, `temperature`, and `stream=false`.
`max_tokens` and `top_p` are included only when their config values are set.
Omitting the output limit retains `provider_default` provenance. This new
builder rejects configured `reasoning`, `top_k`, `min_p`, and `repeat_penalty`
rather than silently dropping them; existing classic-provider behavior is
unchanged. No native reasoning fields, presence penalty, `tool_choice`, or
`parallel_tool_calls` are sent. Reasoning behavior is not requested on or off.

`OpenAICompatibleProvider.generate_tool_turn(request)` composes that builder,
the existing JSON transport, and `normalize_openai_tool_response()`. It makes
one transport invocation after successful local validation and credential
resolution, with no automatic retry, using the configured timeout and
`POST {base_url}/chat/completions`. Credential values are read at request time
through a shared helper, never cached on the provider. An unset credential
name means no Authorization header; a missing/empty configured variable
returns a failure without a transport call. Values are used only in the
request header, not in payloads or returned results.

The existing `generate()` method and `Provider` protocol remain unchanged.
Unlike classic text generation, the separate tool operation accepts null
content when valid calls are present. It returns a frozen `ToolProviderResult`:

| Status | Turn | Error |
| --- | --- | --- |
| `succeeded` | Required | Neither error field is set |
| `request_failed` | Absent | Required closed `ToolProviderErrorCode` |
| `response_invalid` | Absent | Required `ToolCallNormalizationErrorCode` |

The constructor enforces these combinations and enum types. Expected credential,
HTTP, timeout, network, and JSON/Unicode decoding failures become fixed error
codes; provider error bodies are not read or included. `request_failed` describes
the logical operation, not proof that no response arrived: decoding can fail
after transport receives data. Normalizer rejections are distinct from transport
failures. Request/config errors and unexpected programming failures propagate;
`BaseException` is not caught. Success means a valid turn, not tool execution
or successful completion of the user's task.

### Tool-turn telemetry and limits

`ToolProviderTelemetry` is frozen. Token fields accept non-negative integers or
null, excluding booleans. Timing/rate fields must be finite and non-negative;
latency is required. A result may be constructed without telemetry, but the
provider operation supplies it for every returned outcome.

Latency measures the transport invocation, including its JSON decoding, but
not payload preparation or response normalization. Missing credentials yield
zero transport latency because no call was attempted. Input/output tokens use
the reported prompt/completion fields or their aliases; reasoning tokens use
explicit completion details or the reported reasoning field. Missing or invalid
measurements remain null. The tool operation does not synthesize missing total
tokens, TTFT, throughput, or final-text token counts. Tool-call arguments can
consume output tokens; output minus reasoning is not labelled final-answer text
usage. Individually valid reported counts are not cross-field reconciled.

The initial operation performs one non-streaming turn. The separate
`generate_tool_conversation()` operation also accepts serialized tool-result
history and shares `_generate_tool_payload()` with the initial operation.
Neither provider method checks returned tool names against the offered
selection or executes handlers; those decisions belong to the loop below.
There is no runner/API/worker integration,
new artifact schema, config-hash change, or database persistence for these
results. Request messages/schemas have no size budget, and the existing JSON
transport has no new response-body size limit. Successful payloads and turns
are not secret-redacted and must not be assumed safe to log. Real endpoint
tool-call interoperability remains unverified.

## Tool conversations

`ToolConversation` contains a frozen tuple beginning with an optional system
message and one user message. Assistant turns and ordered `ToolResultMessage`
values follow. Call IDs must be unique across the conversation; each result
must match the next pending call's ID and tool name. An assistant turn without
calls is terminal; later messages are rejected. A partial history may contain
pending calls, but is not ready for another provider request.

`ToolConversationRequest` validates readiness and a non-empty selection of
registrations or descriptors, never both non-empty.
`build_openai_tool_conversation_payload()` serializes messages
using the same generation-policy checks as the initial builder. Tool messages
carry a JSON status/output/error-code envelope. `append()` creates a new
conversation; serialization produces independent payloads. These are not
secret-redacted representations or a general conversation-size limit.

## Bounded tool loop

`run_tool_loop(provider, request, policy)` takes keyword-only arguments and uses
the `ConversationProvider.generate_tool_conversation()` protocol, not a concrete
provider import. Default local execution builds a fresh registry from exactly
the selected registrations and uses `ToolRuntime`. Descriptor-only execution
requires an explicit executor and does not construct a local registry/runtime.
Importing the module does not initialize a registry or runtime.

```text
ready conversation -> provider result -> assistant-history validation
  -> final response or whole-batch authorization/budget checks
  -> sequential ToolRuntime calls -> append matched tool results -> next turn
```

`ToolLoopPolicy` requires positive integer `max_provider_turns` and
`max_tool_calls` values (booleans are rejected). Counters cover only the current
invocation, not any supplied prior history. Provider turns count returned
logical provider results, not physical HTTP requests; a missing-credential
result still counts. Tool calls count runtime results, including argument or
handler failures, not just successful handler executions.

After validating the assistant history, checks occur in order: final-response
detection, selected-tool membership for the entire batch, remaining tool-call
budget, and capacity for another provider turn. A rejected batch executes no
tools. The last allowed provider turn cannot start new tools because there is
no remaining turn to consume their results. This is pre-execution checking,
not rollback of handler side effects.

| Stop reason | Meaning |
| --- | --- |
| `final_response` | No tool calls, non-blank text, and `finish_reason=stop`; not proof of answer correctness |
| `provider_failed` | Provider returned `request_failed`; no automatic retry |
| `invalid_response` | Provider returned `response_invalid` |
| `invalid_conversation` | Appending an assistant turn violates history rules, such as a reused call ID |
| `completion_unconfirmed` | A text-only turn lacks the required final finish reason |
| `tool_not_allowed` | A batch names a tool outside the selected registrations or descriptors |
| `tool_call_limit` | The whole batch exceeds the remaining tool budget |
| `provider_turn_limit` | No provider turn remains to continue execution |

Expected tool failures remain normalized `ToolResult` values and are sent back
on the next turn when budget permits. Unexpected provider/programming errors
and `BaseException` propagate; there is no broad loop exception handler.

The frozen `ToolLoopResult` retains provider results, tool results, and the
conversation; only `final_response` carries `final_text`. Rejected assistant
history is not appended, but its provider result is retained. An accepted turn
stopped by authorization or budget checks may leave pending calls in the final
history. The result constructor validates types and final-response consistency,
not every relationship between the recorded history and outcomes.

The loop has no retry/resume, hard handler timeout, sandbox, conversation-byte
budget, or total token budget; its cooperative wall-clock deadline is described
under [Next architectural increments](#next-architectural-increments).
Histories/results remain in memory, and excluded repr fields are not a general
secret-redaction guarantee. The loop records `loop_latency_ms` per provider turn
and tool call on a dedicated `latency_clock` and emits metadata-only events; it
does not import the trace module. See
[Execution trace boundary](#execution-trace-boundary) for the exact measured
spans and how the suite turns loop events into trace payloads. Scripted-provider
validation does not establish real-model tool-call interoperability. Tool-call
evaluation is a separate boundary described below.

### Tool descriptors

Catalog admission is described in
[External tool admission](#external-tool-admission).

`tool_use/descriptors.py` provides a frozen `ToolDescriptor` containing an existing
`ToolDefinition` and an independent JSON parameter-schema snapshot. Input schema
mutation, returned parameter mutation, and serialized payload mutation do not
change the stored snapshot. Schema data is excluded from repr; definition text
is not redacted, so this is not a general secret-filtering boundary.

The root must be an exact dictionary with `type="object"`. Nested values must
be strict JSON values with string keys, finite numbers, and valid UTF-8 text.
Canonical compact serialization sorts object keys and preserves array order.
The serialized schema is limited to 65,536 UTF-8 bytes, inclusive. Nesting is
limited to depth 32, inclusive, with the root at zero and keys/scalar leaves
included in depth accounting. Cyclic structures reach the depth limit and are
rejected. These are descriptor policies, not changes to existing request rules.

This validates JSON representation, not JSON Schema semantics or endpoint
compatibility. References are retained as data and never resolved; there is no
network access, code generation, or argument validation. Size checking follows
serialization and does not bound input transport size or peak memory.

`descriptor_from_registration()` uses a trusted Pydantic validation-schema hook
without executing the handler. Hook exceptions propagate, including
`BaseException` subclasses. `serialize_tool_descriptor()` creates an independent
OpenAI-compatible function description. Neither function starts a runtime.

The existing local registration serializer remains unchanged. Descriptor conversion has
stricter JSON/depth/size rules, so it is not yet a drop-in replacement for every
possible existing schema hook. Local example payload parity is tested, but
external validation is limited to the profile described below. Discovery and
MCP transport remain future work; local registration behavior is unchanged.

Initial and conversation requests accept exactly one non-empty tuple source:
local `registrations` or keyword-only `descriptors`. Empty tuples represent an
unused source; non-tuple sources and duplicate names are rejected. Existing
positional constructors and the local serializer are preserved. The descriptor
path serializes immutable schemas in tool-name order without local schema hooks
or handler execution. Per-descriptor bounds do not limit aggregate payload size.

The loop reads its allowlist from the selected source and preserves that source
in every provider turn. A descriptor-only request without an executor fails
before provider or runtime initialization, even for a potential direct answer.
Both sources share the same authorization, budgets, result-identity checks, and
exception policy. Mock transport validates both provider operations; it does
not establish real endpoint interoperability.

### Tool execution boundary

`tool_use/execution.py` defines the synchronous `ToolExecutor.execute(call)`
protocol. `run_tool_loop()` accepts an optional executor; without one, it builds
the existing `ToolRuntime` from the request's selected registrations. The
runtime satisfies the protocol directly, without a duplicate adapter. Injected
execution does not construct an unused local runtime. The suite retains the
default local path and supports an executor factory for descriptor-based runs.

Selected-tool authorization and provider-turn/tool-call budgets remain in the
loop and are checked before execution. An injected object must expose a callable
`execute`; this is not full signature or semantic verification. Returned values
must be exact `ToolResult` instances whose call ID and tool name match the
requested call before they enter the result list or conversation.

Executors own argument validation, output limits, and expected error
normalization. The default runtime retains its existing controls; arbitrary
injected implementations do not automatically inherit those controls.
Normalized failures remain conversation results. Invalid executor contracts
raise fixed-message `TypeError` or `ValueError`; unexpected execution exceptions
and `BaseException` subclasses propagate. Prior side effects are not rolled back.

This is a trusted extension boundary, not sandboxing, hard cancellation, MCP
transport, remote discovery, or external JSON Schema registration. Request
registrations still use the existing local Pydantic/handler contract, while
descriptor-only requests carry no executable handler.

## Tool-loop evaluation

`evaluate_tool_loop(case=..., result=...)` compares a `ToolEvaluationCase` with
an existing `ToolLoopResult`. It performs no provider or handler execution,
runtime initialization, persistence, or network operations. Expectations are
defined before evaluation, not inferred from observed calls.

`ExpectedToolCall` reuses `ToolCall` for name validation and strict immutable
JSON snapshots. Its internal fixed ID is an implementation detail, never a
provider request or matching criterion. An `ExpectedTrajectory` is one ordered
tuple of expected calls (possibly empty). The frozen `ToolEvaluationCase` holds:

| Field | Contract |
| --- | --- |
| `case_id` | Non-blank UTF-8 string |
| `tool_necessity` | `required` (a correct answer needs at least one call) or `not_needed` (the correct behavior is to answer without tools) |
| `accepted_trajectories` | Non-empty tuple of unique trajectories (name plus strict-JSON argument equality). `not_needed` accepts exactly the empty trajectory; `required` accepts only non-empty ones |
| `expected_final_text` | Non-blank UTF-8 string |

Each accepted trajectory is ordered. Order-insensitive matching is not
supported: an alternative order or argument order is listed as its own
trajectory (for example `add(17, 23)` and `add(23, 17)`). Returned argument
copies do not mutate the stored expectation.

Requested calls are collected in order from successful normalized turns in
the current invocation's `provider_results`, not from runtime results or the
whole conversation. Calls rejected later by loop authorization, budget, or
history checks still count as requested. Malformed provider responses are not
re-parsed. Calls from supplied prior conversation history are not counted.

Matching: the requested name sequence is compared with each accepted trajectory.
Among name-matching trajectories, the first whose arguments are also strictly
equal is selected. If none has equal arguments, the first name-matching
trajectory is selected with `arguments_match=false`. If no trajectory matches
by name, the index and `arguments_match` are null.

The frozen `ToolEvaluationResult` exposes independent measurements:

| Field | Meaning |
| --- | --- |
| `completed` | Stop reason is `final_response`; not proof of task correctness |
| `tool_sequence_match` | Tool names, count, and order equal those of at least one accepted trajectory; call IDs are ignored |
| `arguments_match` | Type-sensitive recursive JSON equality against the selected trajectory when the sequence matches; otherwise null |
| `final_answer_match` | Exact final-text equality when completed; otherwise null |
| `tool_necessity` | Copied from the case |
| `accepted_trajectory_count` | Number of accepted trajectories in the case |
| `matched_trajectory_index` | Zero-based index of the selected trajectory; null exactly when the sequence does not match |
| `trajectory_error` | One `TrajectoryErrorCategory` or null; null exactly when sequence and arguments both match |
| `requested_tool_call_count` | Number of calls in successful normalized provider turns |
| `executed_tool_call_count` | Number of runtime results, including rejected arguments and handler failures; not the number of handler invocations |
| `successful_tool_call_count` | Number of runtime results with status `succeeded` |
| `case_id`, `stop_reason` | Evaluation identity and preserved loop stop reason |

Object key order is ignored; list order matters. Boolean, integer, float, and
string values are distinct, including inside nested containers. Final text is
not trimmed, case-folded, or semantically interpreted. Empty expected and
requested sequences match, with `arguments_match=true`. Null means the
comparison is inapplicable, not a successful match or a false match.

### Trajectory error taxonomy

Every case receives at most one label. Rules are applied in this fixed order
and the first applicable one wins, so label counts plus correct trajectories
always equal the case count. `C` is the requested name sequence and `T` is any
accepted trajectory's name sequence:

| Order | Category | Condition |
| --- | --- | --- |
| — | null | `C` matches some `T` and its arguments are equal |
| 1 | `unnecessary_tool_call` | `not_needed` and at least one call was requested |
| 2 | `invalid_arguments` | `C` matches some `T` by name, but no name-matching trajectory has equal arguments |
| 3 | `missing_tool_call` | `C` is a strict prefix of some `T` (including empty) and the loop completed |
| 4 | `incomplete_trajectory` | `C` is a strict prefix of some `T` and the loop did not complete (provider failure, limit, deadline) |
| 5 | `extra_tool_call` | Some `T` is a strict prefix of `C` (the expected calls were made, then more) |
| 6 | `wrong_order` | `C` has the same multiset of names as some `T` in a different order |
| 7 | `wrong_tool` | Anything else, including tools that are not selected |

`invalid_arguments` means disagreement with the expected arguments. A runtime
schema rejection (`ToolExecutionStatus.INVALID_ARGUMENTS`) is a separate
observation that stays in `tool_outcomes` of `results.jsonl`; a call can match
the expected arguments and still fail at runtime, or the reverse. Provider and
loop failures are not taxonomy labels: they remain in `stop_reason` and the
stop-reason distribution. The taxonomy classifies only the observed trajectory.

Result construction checks strict boolean/count/enum types, count ordering,
completion/stop-reason agreement, nullable-match consistency, and the
trajectory contracts above (index range, label/necessity agreement, and
label/match agreement). Setup or contract errors raise exceptions rather than
becoming model-quality failures. The evaluator expects coherent loop-produced
results; it is not a complete auditor for arbitrarily constructed histories.
Hidden repr fields are not general secret redaction, and case IDs must be chosen
appropriately by callers.

There is no combined task-success score, partial-order or set-based trajectory
matching, semantic judge, or token/latency aggregation here. Multi-case
aggregation is provided separately by the suite/reporting boundary below.
Correct final text and matching arguments can coexist with failed runtime
calls; consumers must interpret the separate measurements. This module makes no
real-model quality or interoperability claim.

## Tool-evaluation suites

`ToolScenario` combines non-blank UTF-8 user text, unique selected tool names,
a `ToolLoopPolicy`, and a `ToolEvaluationCase`. Its case ID comes from the
evaluation. Every call in every accepted trajectory must refer to a selected
tool and every trajectory must fit `policy.max_tool_calls`; registration
membership is checked later. Selection must be non-empty under the current
request contract, even for `not_needed` cases.

`create_example_tool_scenarios(suite)` returns fresh code-defined suites
(there is no scenario-file loader):

| Suite | Cases |
| --- | --- |
| `example-tools-v1` (default) | `calculator-multiply` (required, one trajectory), `direct-answer` (not needed) |
| `example-tools-v2` | The v1 cases plus `calculator-add-commutative` (required, two argument orders), `no-tool-arithmetic` (not needed, calculator available), and `two-step` (required, multiply then add, four accepted argument orders) |

All example cases select only `calculator`, so the MCP calculator profile can
run both suites. The synthetic `DemoToolProvider` answers every case correctly
and deliberately uses the second accepted order for the add case; it is a
pipeline fixture, not a quality measurement.

`build_tool_scenario_request()` resolves only selected registrations, preserving
their order, and creates a fresh conversation containing the user text. It does
not execute handlers or providers. Accepted trajectories, gold arguments, tool
necessity, and expected final text are not copied from evaluation fields into
provider requests. This
is structural separation, not a content filter for caller-supplied user text.

`build_descriptor_scenario_request()` performs the equivalent selection from
an immutable descriptor tuple. It rejects invalid entries and duplicate names
across the whole collection, including unselected tools. Only scenario-selected
descriptors enter the fresh request, in selection order. A missing selected
tool raises a fixed message without echoing its name. No provider, handler, or
runtime is executed during preparation.

`run_tool_suite()` requires a non-empty tuple of scenarios with unique case IDs.
It accepts exactly one tool source:

- Local mode: a `ToolRegistry`, empty `descriptors`, and no executor factory.
  Existing local calls retain the default runtime behavior.
- Descriptor mode: no registry, a non-empty descriptor tuple, and a callable
  `executor_factory(request)`. Local registry plus executor factory is rejected
  at suite level, even though the lower-level loop supports executor injection.

It prepares every request before calling either factory, so a missing selected
registration or descriptor in a later case prevents any suite execution.
This is local request preparation, not full provider configuration, credential,
or remote-capability preflight. For each descriptor-based scenario, in input
order, it calls the executor factory with the selected request and checks for a
callable `execute` before creating the provider. Both modes then create the
provider, check for a callable `generate_tool_conversation`, run the bounded
loop, and evaluate its result using the same evaluator and reporting contracts.

Factories are called per scenario but are trusted to supply appropriately
isolated instances; the suite cannot prevent them from returning shared state.
Factories/callers own resource lifetimes: the suite does not close connections,
terminate processes, or clean up a previously acquired executor when provider
creation fails. This boundary is currently validated with local synthetic
executors, not resource-owning MCP sessions. Shared handler state is not sandboxed.

Normalized loop failures are evaluated and the next scenario continues.
Unexpected factory/provider/execution exceptions propagate without returning
a partial suite. Earlier executions are not rolled back. `ToolSuiteResult`
retains immutable evaluations, not full conversations; its summary is derived
from those evaluations rather than stored as separately mutable state.

`aggregate_tool_evaluations()` is pure and rejects empty input and duplicate
case IDs. Summary measurements remain separate:

| Measurement | Numerator | Denominator |
| --- | --- | --- |
| `completion` | Completed cases | All cases |
| `tool_sequence_match` | Cases whose names match any accepted trajectory | All cases |
| `argument_match` | Cases with `arguments_match=true` | Cases with matching tool sequences |
| `trajectory_match` | Cases with no trajectory error | All cases |
| `final_answer_match` | Exact final-text matches | Completed cases |
| `tool_use_when_required` | `required` cases with at least one requested call | `required` cases |
| `tool_abstention_when_not_needed` | `not_needed` cases with no requested call | `not_needed` cases |
| `trajectory_error_counts` | Cases per category, every category once in enum order | All cases |

Summary construction enforces: error counts plus `trajectory_match` equal the
case count; `trajectory_match` equals the argument-match numerator;
`unnecessary_tool_call` equals non-abstaining `not_needed` cases;
`invalid_arguments` equals argument mismatches; and the two necessity
denominators sum to the case count.

Each metric retains numerator and denominator. A zero denominator produces a
null rate, not zero accuracy. Argument/final unavailable counts preserve
coverage; requested, executed, and successful call counts retain evaluator
semantics. Every stop reason appears once, including zero counts, in stable
value-sorted order. There is no composite score.

These modules do not add CLI, benchmark runner, API, worker, trace, artifact,
or database integration. They do not enforce shared suite/model-profile
provenance across independently supplied evaluations, persist suite identity,
add wall-clock cancellation, or implement MCP. Tests use scripted providers
and synthetic tools; they do not establish real-model quality. Runtime handler
execution remains trusted, synchronous, and in-process.

## External tool admission

`tool_use/external/policy.py` defines a frozen `ExternalToolPolicy` with an explicit,
case-sensitive name allowlist, positive integer `max_tools`, and positive integer
`max_total_schema_bytes`. Booleans are not accepted as limits; an empty allowlist
denies all tools. Tool-name syntax is reused from `ToolDefinition`.

`admit_tool_descriptors()` accepts an exact descriptor tuple and rejects the
whole catalog rather than filtering it. It checks non-emptiness, count, element
types, duplicate names, allowlist membership, and aggregate schema bytes, then
returns the original immutable descriptors sorted by name. Even tools not
selected by a scenario must pass admission. Size is the sum of compact,
sorted-key, non-ASCII-escaped UTF-8 parameter-schema JSON. Limits are inclusive;
names, descriptions, message bodies, and request wrappers are not part of this
byte budget. It is not a transport-input or peak-memory bound.

Expected rejections raise `ExternalToolAdmissionError` with a closed
`ExternalToolAdmissionCode`: `empty_collection`, `too_many_tools`,
`duplicate_tool_name`, `tool_not_allowed`, or `schema_budget_exceeded`.
Messages are fixed and do not interpolate catalog data. Invalid Python contract
types raise `TypeError`; invalid policy values are setup errors, not benchmark
outcomes. This is not a general exception or traceback sanitizer.

`tool_use.external.suite.run_external_tool_suite()` applies admission and validates
every admitted schema before delegating to the existing descriptor-based
`run_tool_suite()`. Catalog or schema rejection prevents either execution
factory from being called, including for unselected tools. After validation, the
existing suite prepares all scenario requests before creating executors or
providers; only scenario-selected descriptors enter requests. Evaluation,
aggregation, normalized outcomes, and unexpected exception propagation remain
unchanged, including `KeyboardInterrupt` and `SystemExit` propagation. Each
factory-created delegate is wrapped in `ValidatingExternalToolExecutor` with
only that scenario's descriptors.

### External schema profile

`tool_use/external/schema.py` uses `jsonschema` Draft 2020-12 validation after an
explicit keyword allowlist check. Supported keywords are `type`, `title`,
`description`, `default`, `examples`, `enum`, `const`, `properties`, `required`,
`additionalProperties`, `items`, `minItems`, `maxItems`, `minLength`, `maxLength`,
`minimum`, `maximum`, `exclusiveMinimum`, and `exclusiveMaximum`. Boolean nested
schemas are supported; the descriptor root must still describe an object.
Checks recurse through schema positions, not literal values or property names.

Unknown keywords, references (`$ref`/`$dynamicRef`), `$schema`, `$id`, `$defs`,
composition, regexes, and formats are rejected, not silently ignored. No schema
reference is fetched. Local city-lookup descriptors contain `pattern` and are
therefore rejected by this external profile, even when unselected. Their local
registration/runtime path remains available and unchanged.

Closed `ExternalToolSchemaCode` values distinguish `invalid_schema`,
`unsupported_schema`, and `invalid_arguments`. Expected validation failures
use fixed messages with suppressed underlying exception display; this is not
general-purpose log or traceback sanitization. Arguments are not coerced and
defaults are not inserted. Standard JSON Schema numeric semantics apply:
`17.0` satisfies `integer`, while `"17"` and booleans do not. Additional fields
remain allowed unless the schema restricts them. The existing descriptor byte
and depth bounds remain in force, but there is no hard validation-time bound;
schemas are rechecked on argument validation rather than globally cached.

### Validating external executor

`tool_use/external/executor.py` checks the descriptor tuple, uniqueness, supported
schemas, and callable delegate at construction without executing the delegate.
For an exact `ToolCall`, an unknown tool returns `TOOL_NOT_FOUND`; mismatched
arguments return `INVALID_ARGUMENTS`. Both preserve call identity and have no
output, and neither invokes the delegate. Setup/schema errors are not converted
into argument failures. Valid calls reach the delegate exactly once. Exact
`ToolResult` type and matching call ID/tool name are required; valid success or
failure results are returned unchanged. Unexpected exceptions and `BaseException`
subclasses propagate.

The existing loop appends normalized rejections to the conversation and may
continue within its budgets. Existing evaluation counts are unchanged:
`executed_call_count` counts results from loop execution attempts, including
pre-delegate argument rejections; it is not a count of actual delegate calls.
`successful_call_count` counts only successful tool results. Final-answer match
and completion are separate from tool success.

This is an opt-in orchestration boundary: direct `run_tool_suite()` callers do
not acquire this policy automatically. Policy must come from trusted application
configuration, not an untrusted catalog. The wrapper neither closes resources
nor prevents callers from acquiring them before invocation. It does not resolve references, sanitize
tool descriptions, provide hard timeouts or sandboxing, or implement MCP.
There is no API, worker, database, artifact, or benchmark-runner integration.
Delegates still own output limits, transport normalization, and resource
lifetimes; wrapping them does not make arbitrary executors safe. Delegate
acquisition followed by a factory/provider error does not trigger automatic
cleanup. Direct executor-wrapper construction does not apply catalog name/count/
aggregate-byte policy; the external suite entry point composes those checks.

## Registry API

The registry API exposes CRUD operations for endpoint, model, and dataset
registrations. Lists return active records; individual GET requests may return
soft-deleted records for historical administration. Routes use strict Pydantic
schemas and repositories rather than ORM objects.

Only a credential environment-variable name may be stored. Secret values are
rejected and resolved only by a provider at request time when configured.

The upload route is separate from generic dataset registry CRUD. It accepts a
bounded CSV or JSONL stream and server-controlled storage behavior, then
returns the resulting dataset registration. Complete uploaded rows are not
copied into the registry database.

## Read API for the results UI

The results UI reads registered (API/worker) runs only; CLI runs are not in
the database. Every response is a strict Pydantic model (`extra="forbid"`, so
`additionalProperties: false` in OpenAPI) and the per-family unions carry a
discriminator mapping, so `openapi-typescript` generates no `any`. Route code
lives in `api/run_routes.py`, the summary/config/identity views in
`api/run_views.py`, the trace models in `api/trace_schemas.py`, and the
framework-free artifact reader in `run_artifacts.py`. No migration was needed.

| Route | Response | Notes |
| --- | --- | --- |
| `GET /health` | `HealthResponse {status: "ok"}` | Liveness only, outside `/api/v1`; never touches the database |
| `GET /api/v1/runs` | `RunListPage {items, total, limit, offset}` | `limit` 1–100 (default 50), `offset` ≥ 0, filters `task_type`, `status`, `model_id`; order `created_at DESC, id DESC`; `total` counts every run matching the filters |
| `GET /api/v1/runs/{id}` | `RunDetail` = `McqRunDetail` \| `RagRunDetail` \| `ToolRunDetail` on `task_type` | 404 for an unknown id |
| `GET /api/v1/runs/{id}/trace` | `RunTrace` = `McqRunTrace` \| `RagRunTrace` \| `ToolRunTrace` on `task_type` | `limit` 1–1000 (default 500), `offset`, optional `sample_id` |
| `POST /api/v1/runs`, `POST /api/v1/rag-runs`, `POST /api/v1/tool-runs` | `RunListItem` | The untyped `RunResponse` was removed |
| `GET /api/v1/tool-runs/{id}/results` | `list[ToolCaseResultResponse]` | Execution order (`id` ascending); 409 for another family, naming its results route |

`RunListItem` is compact: id, experiment name, task type, status, model
(`id`, `name`, `model_identifier`), dataset (`id`, `name`), `prompt_version`,
`retriever` and `k` (RAG only, null for MCQ and tool-use runs; tool-use runs
also have a null `prompt_version`), `case_count` (the run's
`sample_count`), `created_at`, `started_at`, `finished_at` (the stored
`completed_at`) and `error_type`. Summary, config, error message and artifact
directory are not in the list. Soft-deleted models and datasets still show
their names.

### Run detail

`RunDetail` adds `config_hash`, `seed`, `summary_status`, `summary`, `config`,
`artifacts_status`, `environment` and `identity`. `error_message` and the
artifact directory are never returned.

`summary_status` is `absent` when no summary is stored (queued, running,
failed), `available` when the stored summary validates, and `unreadable` when
it matches no supported shape; then `summary` is null and the other sections
are still returned (no 500).

**RAG summary.** `RagRunSummary` keeps the stored flat shape and accepts every
stored version; fields a version did not record are null, never derived:

| `summary_schema_version` | `by_scenario_type` | `answer_contains_reference`, `abstention_attempted` |
| --- | --- | --- |
| 1 (field absent) | null | null |
| 2 | required | null (top level and per group) |
| 3 | required | required (top level and per group) |

Rates are `{numerator, denominator, rate}` (`rate` null when the denominator
is 0) and means `{mean, measured_case_count, eligible_case_count}`; there is
no composite score.

**MCQ summary.** `McqRunSummary` has `overall`, `by_model` and
`by_model_category` (`<model_id>:<category>`) metric blocks. Every rate's
`rate` is the value stored in the summary, never recomputed; `numerator` and
`denominator` come from stored counts, and a test checks
`rate == numerator / denominator` for every rate. Three of the five rates do
not store their numerator and denominator; the API defines them exactly as
`metrics.py:summarize` does:

| API field | Stored `rate` | Numerator | Denominator | Numerator/denominator stored |
| --- | --- | --- | --- | --- |
| `accuracy` | `accuracy` | `accuracy_numerator` | `accuracy_denominator` | yes |
| `answered_accuracy` | `answered_accuracy` | `answered_accuracy_numerator` | `answered_accuracy_denominator` | yes |
| `request_success` | `request_success_rate` | `total_samples − failed_request_count` | `total_samples` | no, from counts |
| `parse_success` | `parse_success_rate` | `correct_count + incorrect_count` | `total_samples − failed_request_count` | no, from counts |
| `format_failure` | `format_failure_rate` | `unparseable_count` | `total_samples − failed_request_count` | no, from counts |

Token, reasoning, TTFT, latency and error-type fields keep their stored names;
missing telemetry is null. The dataset manifest inside the MCQ summary (it
contains the storage key) is not returned.

**Tool-use summary.** `ToolRunSummary` reads the stored artifact-schema-3
summary as is: `case_count`; the rates `completion`, `tool_sequence_match`,
`argument_match` (among sequence matches), `final_answer_match` (among
completed cases), `trajectory_match`, `tool_use_when_required` (among
required-tool cases), `tool_abstention_when_not_needed` (among no-tool cases)
and `all_case_final_answer_accuracy` (over all cases); the unavailable and call
counts; `stop_reason_counts` as the stored `[{reason, count}]` list;
`trajectory_error_counts` as `{category: {count, denominator, rate}}`;
`token_usage` per count as `{observed_sum, measured_turn_count,
total_turn_count}` (`observed_sum` null when no turn reported it); `synthetic`,
`wall_time_ms` and `artifact_run_id`. There is no composite score and no
summary-level loop latency. A failed tool run has no summary
(`summary_status: absent`) but keeps the case rows recorded before the
failure; see [Tool-use API runs](#tool-use-api-runs).

### Safe config view

The stored `resolved_config_json` is validated with `RunConfig`,
`RagRunConfig` or `ToolRunConfig` and then copied into explicit allowlist
models (`McqSafeConfig`, `RagSafeConfig`, `ToolSafeConfig`), so a new config field is not exposed until
it is added on purpose. A config that no longer validates is returned as
`config: null`. Each view lists what it left out in `redacted_fields`:

| Family | Hidden field | Reason |
| --- | --- | --- |
| MCQ | `output_dir` | File path |
| MCQ | `dataset.path` | File path |
| MCQ | `dataset.storage_key` | Runtime storage location (`checksum` stays visible) |
| MCQ | `models[].base_url` | Provider URL |
| MCQ | `models[].credential_env_var` | Credential variable name |
| RAG | `suite_path` | File path or storage key |
| RAG | `output_dir` | File path |
| RAG | `model.base_url` | Provider URL |
| RAG | `model.credential_env_var` | Credential variable name |
| Tool | `suite_path` | File path or storage key (`suite` is null for an uploaded suite; the identity's `suite` carries its `suite_id`) |
| Tool | `output_dir` | File path |
| Tool | `model.base_url` | Provider URL |
| Tool | `model.credential_env_var` | Credential variable name |

`ToolSafeConfig` shows `schema_version`, `suite`, `provider`, `model`,
`max_wall_time_seconds` and `runtime`. `mcp_profile` is not shown: API tool
runs never use MCP.

The endpoint registration's URL is not returned either; the model appears only
as id, name and identifier.

### Artifacts: containment, environment and identity

`RunArtifactReader` (`run_artifacts.py`) reads only `environment.json`,
`manifest.json` and `trace.jsonl` from the run's recorded artifact directory
under the API output root (`outputs/api`). The resolved directory must lie
inside the resolved root and differ from it; each file is resolved strictly
and must sit directly in that directory and be a regular file, which also
rejects a symlink that escapes the root. JSON files are capped at 1 MiB and
the trace at 16 MiB.

`artifacts_status` is defined at directory level:

- `available`: the run directory exists inside the output root. Individual
  fields can still be null: `environment` is null when `environment.json` is
  missing, oversized, malformed or of an unexpected shape, and a RAG or
  tool-use `identity` is null when `manifest.json` is.
- `absent`: there is no run directory yet (a queued or running run records
  the output root itself) or it was removed.
- `rejected`: the recorded directory, or a file in it, escapes the output
  root. File-backed fields are null and the trace route answers 409.

`environment` mirrors `environment.json` (`python_version`,
`python_implementation`, `operating_system`, `project_version`, `git_commit`,
`git_dirty`, `git_commit_source`, `pyproject_sha256`, `runtime_packages`);
`git_commit_source` is null in runs recorded before it existed.

`identity` differs per family:

- RAG identity comes from `manifest.json`: `run_fingerprint`, `corpus_hash`,
  `suite_hash`, `retriever_profile_hash`, `context_policy_version`,
  `prompt_version`, `generation_config_hash`, `evaluation_config_hash`,
  `evaluator_version`, `artifact_schema_version`, `suite_id`,
  `manifest_status`, `trace_status`, `artifact_run_id`.
- MCQ runs write no `manifest.json`, so MCQ identity comes from the stored
  summary in the database: `run_fingerprint`, `fingerprint_version` (null in
  older runs), `resolved_config_hash`, `dataset_manifest_hash`,
  `prompt_template_hash`, `prompt_version`, `parser_version`,
  `evaluator_version`. It is null without a summary and, because it does not
  come from a file, it stays filled when `artifacts_status` is `rejected`.
- Tool-use identity comes from `manifest.json`: `run_fingerprint`,
  `suite_hash`, `tool_catalog_hash`, `config_hash` (the manifest's identity
  config hash, not the stored request `config_hash` of the run detail),
  `evaluator_version`, `runtime_version`, `artifact_schema_version`,
  `runtime_metadata_hash` (MCP runs only, so null for API runs), `suite`,
  `runtime_type`, `synthetic`, `manifest_status`, `trace_status`,
  `artifact_run_id`.

### Trace route

The whole `trace.jsonl` is validated line by line against the version 2
models in `api/trace_schemas.py` (one `event_type`-discriminated union per
family; a test compares each payload model with `trace.payload_fields`). Then
the `sample_id` filter is applied, then `offset` and `limit`; `total` is the
number of events after the filter. Tool traces have the tool family's events
(`model_request` with `turn`, `model_response`, `tool_call`, `tool_result`,
an empty `final_answer` marker, `task_evaluation`, `scenario_completed`); they
never contain prompts, arguments, tool results or final-answer text.

| Condition | Status | `code` |
| --- | --- | --- |
| Unknown run | 404 | none (`record_id` body) |
| No run directory or no `trace.jsonl` | 404 | `trace_not_found` |
| Any line without `schema_version`, or with a version other than 2 (legacy) | 409 | `unsupported_trace_schema_version` (with `found_schema_version`) |
| Malformed JSON, invalid v2 event, or an event from another family | 409 | `trace_unreadable` |
| Trace over the size limit | 409 | `trace_too_large` |
| Path containment violation | 409 | `artifact_path_rejected` |

409 means the request is valid and the run exists, but its stored artifact
conflicts with the served contract, as with the existing "registered run
configuration is invalid" 409. Error bodies never contain a path.

### CORS

`LLM_BENCHMARK_CORS_ORIGINS` holds comma-separated exact origins (default
`http://localhost:5173`); `create_app(cors_origins=...)` overrides it. Each
origin must be `http(s)://host[:port]` without path, query or credentials;
`*` or any invalid value fails at startup. The middleware allows only `GET`
and `POST`, only the `Content-Type` request header, and no credentials.

### Run comparison

`GET /api/v1/runs/compare?baseline={id}&candidate={id}` puts two completed
runs of one task type side by side. The response `RunComparison` =
`McqRunComparison` | `RagRunComparison` | `ToolRunComparison` on `task_type`
(`comparison_schema_version: 1`), with the same closed-schema rules as the
other read routes. The logic lives in `api/run_comparison.py` (dispatch and
preconditions), `api/comparison_common.py` (shared header, metric pairs,
paired outcomes, varied fields) and one module per family
(`api/mcq_comparison.py`, `api/rag_comparison.py`, `api/tool_comparison.py`).
The run details are built with the run-detail code, so summary, config,
identity and environment are read in one place. The route is declared before
`/{run_id}`.

| Condition | Status | `code` |
| --- | --- | --- |
| Unknown run | 404 | none (`record_id` body) |
| `baseline == candidate` | 422 | `same_run` |
| Different task types | 409 | `task_type_mismatch` |
| A run that is not `completed` | 409 | `run_not_completed` (names the side and status) |
| Same family, both completed, but not comparable | 200 | `comparable: false` with `incomparable_reasons` |

A 200 with `comparable: false` still carries both runs' metrics and the varied
settings, so the UI can show why the runs cannot be compared; it has no
deltas, no breakdown (`status: not_comparable`) and `cases.pairs: null`, while
the case IDs present in only one run are listed. Reason codes:
`identity_mismatch` (with `field` and both values), `identity_unavailable`
(manifest or artifacts unreadable), `summary_unavailable`,
`case_population_mismatch`, `reference_mismatch` (the same case has a
different reference: RAG `answerable`/`scenario_type`, MCQ correct answer or
category, tool `tool_necessity`) and `case_results_invalid` (duplicate case
IDs).

**What must match.**

- RAG: `corpus_hash`, `suite_hash`, `evaluator_version` and
  `context_policy_version` from the manifest. `k` and `max_context_chars` sit
  in `evaluation_config_hash`, so they are *varied fields*, not identity:
  `k=4` against `k=2` is comparable. `scripts/compare_rag_runs.py` stays
  stricter (see [RAG](rag.md#comparing-recorded-runs)).
- Multiple-choice: the blocking differences of `BenchmarkComparisonService`
  (dataset identity, revision, split, adapter, prompt template, parser,
  evaluator, scoring mode, sample population), through its non-raising
  `assess()`.
- Tool use: `suite_hash`, `tool_catalog_hash`, `evaluator_version`,
  `runtime_version` and `artifact_schema_version`, with the exception below.

**Tool `suite_hash` and the wall-time budget.** A tool run writes its
`max_wall_time_seconds` into every case policy before the suite snapshot is
hashed (`tool_use/run_service.py`), so two runs of the same suite with
different wall-time budgets have different `suite_hash` values although the
cases are the same. Wall time is a setting a comparison is meant to vary, so
the route accepts a `suite_hash` difference only when both runs used the
**same registered suite dataset** and their `max_wall_time_seconds` differs;
`suite_hash` is then listed in `identity_differences` instead of blocking.
Uploaded datasets are content-addressed (`upload://sha256/...`, re-verified
by checksum before use), so the same dataset ID means the same suite bytes,
and with equal cases the wall-time budget is the only input left that can
change the hash. Any other `suite_hash` difference is `identity_mismatch`.
This rule is temporary: it goes away when `max_wall_time_seconds` is taken out
of the suite identity with an identity version bump (see the
[roadmap](roadmap.md#after-v100)).

**Varied settings.** Both safe configs are flattened to dotted fields
(`model.temperature`, `embedding.model_id`, ...) plus the registered model;
`redacted_fields` and `schema_version` are never compared, so no URL, path or
credential name can appear. Each `VariedField` has a `factor`: RAG
`retriever`, `k`, `max_context_chars`, `prompt_version`,
`structured_output`, `model`, `generation`; MCQ `model`, `generation`,
`prompt_version`, `dataset_selection`; tool `model`, `generation`,
`max_wall_time_seconds`, `runtime`. `multiple_factors_varied` is true when
more than one factor changed (the effect cannot be attributed).
`identity_differences` lists manifest or summary identity values that differ
(for example `prompt_version`, `evaluation_config_hash`, `config_hash`), so a
difference that the config does not show is still visible. With no
difference at all, `note` says the results reflect nondeterminism or endpoint
changes. `environment.differences` lists differing environment fields
(`git_commit`, Python, OS, packages); machine identity is not recorded, so a
different machine shows only at that level.

**Metrics.** Each family keeps its groups (RAG quality, format and
reliability, retrieval, cost and speed; MCQ quality, format, reliability,
cost and speed; tool quality, reliability, cost and speed) and there is no
combined score. A `RatePair` holds both rates with their own denominators;
`delta` is given only when the runs are comparable, both values exist and
the denominators are equal, otherwise `delta_status` says why
(`not_comparable`, `value_missing`, `denominators_differ`,
`partially_measured`). Token deltas need full measurement on both sides;
latency and wall time are `informational_only` and never get a delta. The
breakdown is RAG `by_scenario_type` (both summaries at schema version 2 or
later) or MCQ `by_category`; tool summaries have no breakdown and the field
is absent.

**Cases.** Cases are paired by ID. `divergent` is true only when a measured
outcome changed (RAG status, failure code, exact match, contains,
abstention, evidence recall, citation validity; MCQ evaluation, request or
parse status; tool stop reason, sequence, arguments, final answer, trajectory
error, whether a tool was requested). A different answer text alone sets
`answer_changed` (tool: `tool_calls_changed`, the executed tool names, since
tool rows keep no answer text) and leaves `divergent` false. Paired outcomes
use the same four names in every family: `both_correct`,
`baseline_only_correct`, `candidate_only_correct`, `both_incorrect` (RAG
exact match, contains, abstention and attempted abstention; MCQ correctness;
tool final answer and trajectory). RAG contains and attempted abstention
need two schema-version-3 summaries, otherwise `status: value_missing`.
Status transitions list the case IDs per `from_status` → `to_status`. There
is no pagination: API runs are capped at 100 cases by preflight, and the
`divergent` flag is the filter.

## Results UI

`ui/` is a read-only React app (Vite, TypeScript in strict mode, Tailwind,
React Router, TanStack Query) for the routes above. It never submits runs; the
new-run form is outside `v1.0.0`. UI-1 sets up the app shell:

- a top menu with Runs, Compare, Datasets and Models;
- the routes `/runs`, `/runs/:runId`, `/compare`, `/datasets` and `/models` as
  empty page skeletons, plus a 404 page;
- an API status indicator that polls `GET /health` every 15 seconds;
- a shared pattern for the loading, error and empty states (`QueryState`).

The screens are filled in steps UI-2 to UI-5 (see
[Roadmap](roadmap.md#step-3--featureresults-ui-phase-17)).

### Type flow

API types reach the UI only through generation; there are no hand-written API
types.

```text
Pydantic response models (src/llm_benchmark/api/)
  -> create_app(...).openapi()            scripts/export_openapi.py, no server, no DB
  -> ui/src/api/openapi.json              committed, LF
  -> ui/src/api/schema.ts                 openapi-typescript (npm run gen:api), committed
  -> createClient<paths>()                openapi-fetch, ui/src/api/client.ts
  -> useQuery(...)                        TanStack Query in components
```

Components read response types from `components["schemas"][...]` in
`schema.ts`. A request to a path that is not in the schema does not compile
(`src/api/client.test-d.ts`). The strict models with discriminator mappings
described in [Read API for the results UI](#read-api-for-the-results-ui) are
what keep `any` out of `schema.ts`.

**Drift check.** The CI `frontend` job installs the backend with the FastAPI,
Pydantic and Starlette versions pinned in `ui/openapi-constraints.txt`. It then
re-runs the export and `npm run gen:api`, and fails if anything under
`ui/src/api` differs from the commit. Both changed files and untracked files
count. An API model change therefore has to ship with the regenerated schema.

### How the UI reaches the API

The API base is `VITE_API_BASE`, read at build time. When it is unset, the
client uses the page's own origin. In development the Vite server on
`http://localhost:5173` forwards `/api` and `/health` to `VITE_PROXY_TARGET`
(default `http://127.0.0.1:8000`). The browser then makes only same-origin
requests, so [CORS](#cors) is not involved.

With `VITE_API_BASE` set to the API address, the browser calls the API across
origins, and the UI's origin must be in `LLM_BENCHMARK_CORS_ORIGINS`. The
default, `http://localhost:5173`, matches the dev server, which runs with
`strictPort`. `127.0.0.1:5173` is a different origin.

A Compose `ui` service bound to `127.0.0.1` is planned for UI-5.

## Tool-use API runs

Registered tool-use runs ("tool-use lite") run only the built-in local
toolset (`calculator`, `lookup_city_code`) with a mock (scripted demo
provider) or OpenAI-compatible endpoint. The MCP runtime stays CLI-only.

**Suite file.** `tool_use/suite_file.py` loads `tool_suite_json_v1`:
`{schema_version: 1, suite_id, cases: [...]}`, each case with `case_id`,
`user_text`, `available_tools`, `policy {max_provider_turns,
max_tool_calls}`, `tool_necessity` (`required` | `not_needed`),
`accepted_trajectories` (lists of `{name, arguments}`) and
`expected_final_text`. Field names match the manifest's suite snapshot, so a
file and the equal built-in suite have the same `suite_hash`
(`data/fixtures/tool/example_tools_v2.json` equals `example-tools-v2`). The
loader rejects unknown fields, duplicate keys, NaN, files over 1 MiB, more
than 1000 cases, duplicate case ids, tools outside the built-in registry, and
expected arguments that the tool's argument model rejects. The wall-time
budget is a run setting, not part of the file. CLI configs may use
`suite_path` (relative to the config file) instead of `suite`; `suite_path` is
a location and stays out of `config_hash`.

**Upload and submission.** `POST /api/v1/datasets/upload` with
`file_format=tool_json` registers a `tool_use` dataset (`adapter_type`
`tool_suite_json_v1`) with metadata `suite_id`, `case_count`, `tool_names`,
`required_case_count` and `not_needed_case_count` (no `suite_hash`: it covers
the per-run wall-time budget). `POST /api/v1/tool-runs` takes
`experiment_name`, `model_id`, `dataset_id`, `max_wall_time_seconds`
(default 60) and `runtime`:

- `runtime: "mcp_stdio"` is rejected with 422 `mcp_runtime_unsupported`
  before any registration is read.
- The config comes from registrations only: the storage key as `suite_path`,
  `outputs/api/tool` as output directory, the mock endpoint as the
  `synthetic` provider, and for OpenAI-compatible endpoints the registered
  model with temperature 0, `max_output_tokens` 512 and `timeout_seconds` 30
  unless the model's defaults set them. Endpoints with a credential variable
  and non-zero temperatures are rejected with 409; a timeout above the wall
  time with 422 `invalid_tool_run_request`.
- Preflight (`ToolRunGuardrailPolicy`) verifies the stored file and rejects,
  with 422 `run_guardrail_violation`, more than 100 cases, a wall time above
  120 s, and case policies above 8 provider turns or 8 tool calls. A rejected
  request creates no run row and no artifact directory.

**Execution.** The worker's `TaskTypeDispatcher` routes `tool_use` runs to
`tool_use/application.py:ToolApplicationService`. It re-validates the stored
config and its hash, requires the local runtime and an uploaded suite, checks
the registrations, verifies the stored file, and calls
`run_service.execute_tool_benchmark`. Each case row is written to
`results.jsonl` and then persisted to `tool_case_results` in its own short
transaction (`on_case_recorded`); no transaction is open during provider or
tool calls. Provider failures, invalid responses and limit stops are result
rows; only unexpected errors fail the run.

**Partial rows on failure.** Unlike multiple-choice and RAG runs, which
insert all case rows at the end, a tool-use run that fails part-way keeps
the rows recorded before the failure. The run is `failed`, has no summary
(`summary_status: absent`), its artifact directory and `manifest.json`
(`status: failed`) are kept, and `GET /api/v1/tool-runs/{id}/results`
returns the partial rows in execution order.

**`tool_case_results`.** One row per case, mirroring the `results.jsonl` row
(schema 3) field for field: `case_id` (unique per run), `tool_necessity`,
`stop_reason` (indexed with the run), `completed`, `tool_sequence_match`,
`arguments_match`, `final_answer_match`, `matched_trajectory_index`,
`accepted_trajectory_count`, `trajectory_error`, the requested, executed and
successful call counts, `provider_turn_count`, and JSON `provider_outcomes`,
`tool_outcomes` and `provider_telemetry` (null entries kept; no derived
totals). The final answer text is not stored, as in the CLI artifacts.
Migration `20261212_0004` adds the table and `tool_use` to the
`benchmark_runs.task_type` CHECK constraint (a VARCHAR, not a native enum);
its downgrade deletes tool-use runs.

**CLI parity.** The same suite file through the CLI (`suite_path`) and the
API gives the same `suite`, `suite_hash`, `tool_catalog_hash`, `config_hash`,
`run_fingerprint`, case rows (except loop latencies) and summary (except
`run_id` and `wall_time_ms`); a test checks this.

## Uploaded dataset ingestion and execution

```mermaid
flowchart LR
    Upload[POST /api/v1/datasets/upload]
    Stream[Bounded binary stream]
    Store[LocalDatasetStorage]
    File[(Content-addressed file)]
    Adapter[CSV or JSONL adapter]
    Registry[(Dataset registration)]
    Run[POST /api/v1/runs]
    Verify[Key, checksum, content and containment verification]
    Preflight[RunPreflightService]
    Runner[Benchmark runner]
    Results[Artifacts and database results]

    Upload --> Stream --> Store
    Store --> File
    Store --> Adapter --> Registry
    Registry --> Run
    Run --> Verify
    File --> Verify
    Verify --> Adapter
    Adapter --> Preflight --> Runner --> Results
```

`LocalDatasetStorage.store()` reads positive bounded chunks, enforces the size
limit, computes SHA-256 while streaming, and finalizes a content-addressed file
on the same filesystem. Its application-facing key is
`upload://sha256/<digest>.csv` or `.jsonl`; it contains no physical path.

The ingestion service validates content through the selected adapter before
repository persistence. It registers `source_type=uploaded`, the opaque key as
`source_uri`, the adapter, `sha256:<digest>`, license when supplied, and compact
format/size/sample/category metadata. Newly created content is removed after a
validation or registration failure; reused content-addressed files remain.

For execution, `RegisteredRunConfigResolver` copies only portable provenance
into `DatasetConfig`. The application factory constructs one `DatasetLoader`
from its server-controlled `dataset_storage_root`; the same loader semantics
are injected into Run API preflight and the default runner executor.

Verification requires the key digest, registered checksum digest, and actual
file digest to agree. The physical candidate is resolved strictly and must
remain beneath the resolved root; escaping symlink or junction targets are
rejected. Verification creates no directory or file. CSV/JSONL adapters then
return the ordinary `list[DatasetExample]` boundary used by sampling.

CSV requires `sample_id`, `question`, `correct_answer`, `category`, and
contiguous ordered `option_A` through at most `option_J` columns. JSONL uses
the same scalar fields and a real `options` list. Both reject empty required
values, fewer than two options, unavailable answer labels, and duplicate IDs.

## Registered Run API sequence

```mermaid
sequenceDiagram
    participant Client
    participant API as Run API
    participant Resolver
    participant Preflight
    participant Worker
    participant Service as BenchmarkApplicationService
    participant DB
    participant Runner
    participant Provider

    Client->>API: POST /api/v1/runs
    API->>Resolver: registered IDs and safe request fields
    Resolver-->>API: validated RunConfig
    API->>Preflight: exact dataset selection
    Preflight-->>API: immutable selection result
    API->>Service: enqueue with exact selected count
    Service->>DB: create queued
    Service-->>API: immutable queued run
    API-->>Client: HTTP 201, status queued
    Client->>API: GET /api/v1/runs/{id}
    API-->>Client: current state
    Worker->>DB: atomically claim oldest queued run
    DB-->>Worker: immutable running run
    Worker->>Service: execute_claimed(running run)
    Service->>Runner: execute with no open DB transaction
    Runner->>Provider: one request per selected sample
    Provider-->>Runner: normalized ProviderResponse
    Runner-->>Service: results, summary, artifact directory
    Service->>DB: atomic sample add_many
    Service->>DB: transition completed
    Client->>API: GET /api/v1/runs/{id}
    API-->>Client: completed or failed state
```

If runner execution or required persistence fails after run creation, the
application service attempts to transition the run to `failed`. Unparseable and
request-failed samples remain benchmark outcomes when the pipeline itself
completes.

## Run API preflight

The default immutable `RunApiGuardrailPolicy` allows `smoke` and `poc`, rejects
`full`, limits exact selected samples to 100, and limits explicit sample IDs to
100. It performs cheap limits before dataset loading and exact count validation
after reusing the existing `sample_examples()` implementation.

Unknown IDs, unknown categories, mixed valid/invalid categories, and empty
selections are rejected before `BenchmarkApplicationService` is called. A
rejected preflight creates no provider request, database row, or artifact
directory.

Preflight and execution currently load the dataset independently. This avoids
changing runner and CLI contracts but leaves duplicate I/O and a theoretical
time-of-check/time-of-use boundary.

For uploaded datasets, each load independently resolves the same opaque key
through the same injected storage root and repeats checksum, containment, and
adapter validation. A preflight failure therefore occurs before run creation;
an execution-time failure after successful preflight follows the ordinary
failed-run lifecycle.

## Persistence relationships

```mermaid
erDiagram
    PROVIDER_ENDPOINTS ||--o{ MODELS : serves
    MODELS ||--o{ BENCHMARK_RUNS : executes
    DATASETS ||--o{ BENCHMARK_RUNS : evaluates
    BENCHMARK_RUNS ||--o{ SAMPLE_RESULTS : contains
```

SQLAlchemy 2.x uses SQLite by default for local/development persistence.
PostgreSQL 16 is the configured Docker integration runtime through Psycopg 3.
The schema uses generic JSON and portable enum/check-constraint storage, and
Alembic provides the initial schema migration. PostgreSQL migration,
repository, and API integration tests are opt-in and target only an explicitly
configured disposable database whose name ends in `_test`. The migration,
repository, and uploaded-dataset Run API paths have been executed successfully
against PostgreSQL.

Endpoints, models, and datasets use soft deletion. Foreign keys protect
historical runs; there is no destructive cascade from registry records to run
history. Sample bulk insertion is atomic.

## Run lifecycle

```mermaid
stateDiagram-v2
    [*] --> queued
    queued --> running
    queued --> failed
    queued --> cancelled
    running --> completed
    running --> failed
    running --> cancelled
    completed --> [*]
    failed --> [*]
    cancelled --> [*]
```

Completed, failed, and cancelled are terminal states. Submission persists the
exact selected sample count but no samples or artifacts. The worker repository
claim selects the oldest queued run by creation time and ID and conditionally
updates only a still-queued row to `running`. Each repository write uses a
short explicit transaction; the claim transaction closes before provider
execution. A completed run cannot be claimed again, including after a worker
restart.

## Provider architecture

`create_provider()` selects one adapter per model profile:

```mermaid
flowchart LR
    ModelConfig --> Factory[Provider factory]
    Factory --> Mock[MockProvider]
    Factory --> Native[LM Studio native]
    Factory --> Compatible[OpenAI-compatible]
    Mock --> Response[ProviderResponse]
    Native --> Response
    Compatible --> Response
    Response --> Parser[Parser and evaluator]
```

The LM Studio adapter calls native `POST /api/v1/chat`, sends `store=false`,
and parses only `type=message` output as the final answer. The generic adapter
calls `POST {base_url}/chat/completions` and scores only standard message
content. Native reasoning output is telemetry and is never scored directly.

## Artifacts and database boundaries

Runner artifacts are:

- `results.jsonl`
- `summary.json`
- `resolved_config.json`
- `dataset_manifest.json`
- `environment.json`
- `trace.jsonl` (trace schema v2) for successful pipelines when best-effort
  trace persistence succeeds

`results.jsonl` and `summary.json` are authoritative benchmark outputs;
`trace.jsonl` is non-authoritative diagnostic lifecycle data. RAG and tool runs
also write a streamed `trace.jsonl` and record `trace_status` on their terminal
manifest; see [Execution trace boundary](#execution-trace-boundary).

CLI runs write under `outputs/<run_id>/`. Registered Run API executions use
`outputs/api/<run_id>/` by default and additionally persist run/sample records.
Filesystem artifacts and database records are deliberately both retained, but
they do not form a single cross-storage transaction.

### Identity vs provenance

All four evaluation families (MCQ, tool, retrieval, RAG; CLI and API/worker
paths) write `environment.json` next to their other artifacts. MCQ already did;
tool, retrieval and RAG write it once, right after the run directory is created
and before the first `manifest.json`.

- **Identity** (`run_fingerprint`, manifest identity hashes) is the experiment:
  resolved config, dataset/suite content, prompt template, parser/evaluator and
  other version constants. Behavior changes reach it through those version
  constants.
- **Provenance** (`environment.json`) is where and with which code a run was
  executed: Python, OS, installed packages, `pyproject_sha256`, and the code
  origin fields `git_commit`, `git_dirty`, `git_commit_source`. Provenance never
  enters a fingerprint, so the same experiment from a CLI checkout and a Docker
  worker has the same identity.

The MCQ summary records `fingerprint_version: 2`. Version 1 included the Git
revision in `run_fingerprint`; version 2 removed it, so MCQ fingerprints from
before and after this change are not comparable.

Code origin is best-effort and never fails a run or invents a value. The
precedence is **git → environment variable → null**:

1. `git rev-parse HEAD` runs in the installed package directory (not the process
   working directory). If that is inside a repository: `git_commit` = HEAD,
   `git_dirty` from `git status --porcelain --untracked-files=no`,
   `git_commit_source = "git"`. A live repository wins even if the variable is
   set, so a stale SHA left in a shell cannot be recorded as the origin.
2. Otherwise, if `LLM_BENCHMARK_GIT_REVISION` (stripped, lower-cased) matches
   `^[0-9a-f]{7,40}$`: `git_commit` = that value, `git_dirty = null` (unknown),
   `git_commit_source = "env"`.
3. Otherwise (no git, not a repository, timeout, missing or invalid variable):
   all three are `null`.

Limitations: `git_commit` from git assumes an editable install (`pip install -e`),
where the package directory is the checkout. `git_dirty` considers tracked files
only; a new untracked module is not detected. The `env` source is a value the
builder supplied and is not verified against the image contents.

Docker images do not contain `.git` (`.dockerignore`), and the package is
installed into site-packages, so the variable is the only source there. Pass it
as a build argument only for the build, so it does not linger in the shell for
later local runs:

```powershell
$env:LLM_BENCHMARK_GIT_REVISION = git rev-parse HEAD; docker compose build; Remove-Item Env:LLM_BENCHMARK_GIT_REVISION
```

Build the image from a clean working tree and from a committed revision.
`git status --porcelain --untracked-files=no` must print nothing before the
build. Inside the container `git_dirty` is always `null`, so uncommitted
changes would be recorded under a SHA that does not contain them.

The `Dockerfile` turns the build argument into an image `ENV`, so the `api` and
`worker` services (same image) both see it. Built without it, all three fields
are `null`.

## Current security and operational boundaries

- The API has no authentication or authorization.
- Run submission is synchronous, but provider execution occurs in a separate
  database-backed worker process.
- The bounded design supports one sequential worker and one attempt per run.
  There is no retry, lease, heartbeat, stale-run recovery, cancellation,
  resume, or concurrency control. Only the run list is paginated.
- There is no endpoint SSRF allowlist or dataset-root allowlist.
- Uploaded content uses local runtime disk; there is no object storage or
  distributed locking.
- Generic registry CRUD remains a trusted administrative boundary and is not
  protected by authentication or authorization.
- There is no explicit Hugging Face network/cache policy at the API boundary.
- Raw model responses are exposed by the sample-result API.
- Public run responses do not expose persisted internal error messages,
  artifact directories, provider URLs or credential variable names.
- CORS admits only the configured exact origins, with `GET` and `POST`.
- Actual credentials are never persisted; only environment-variable names may
  be registered.
- The API is not production-ready.

## Phase 5A strict run comparison

`BenchmarkComparisonService` is a framework-independent, read-only application
service. It depends on reader protocols for benchmark runs, sample results,
models, datasets, and endpoints. It does not import ORM models, write database
rows, read or write artifacts, or expose an HTTP route.

```mermaid
flowchart LR
    Runs[(benchmark_runs)]
    Samples[(sample_results)]
    Readers[Reader protocols]
    Comparison[BenchmarkComparisonService]
    Compatibility[Comparability assessment]
    Result[Immutable comparison result]

    Runs --> Readers
    Samples --> Readers
    Readers --> Comparison
    Comparison --> Compatibility
    Comparison --> Result
```

Both run IDs must be distinct, both runs must be `completed`, and each must
contain sample rows. Strict mode requires identical sample-ID populations.
Rows are indexed and sorted by `sample_id`, so alignment does not depend on
database row order. Duplicate IDs, empty runs, asymmetric populations, and
correct-answer or category mismatches raise typed comparison errors.

Comparability differences have three roles:

- Blocking: dataset identity/source, revision, split, task type, adapter,
  prompt-template hash, parser version, evaluator version, or scoring mode.
- Contextual: model identity is expected; endpoint and provider identity are
  reported as serving context.
- Conditional: reasoning policy/mode, temperature, sampling parameters,
  timeout, seed, fixed/provider-default output budgeting, and other supported
  generation settings limit causal attribution but do not discard the result.

Supported metrics are recomputed from persisted sample rows rather than copied
from summary aggregates. `summary_json` is used only for required provenance,
run wall time, and consistency warnings. Quality, format compliance,
reliability, token usage, and latency remain separate; there is no universal
composite score. Results include aggregate, per-category, and per-sample
comparisons and request/parse/evaluation transitions.

Null optional metrics remain null. Each optional metric carries
`available_count`, `missing_count`, and `complete`. Successful-request P50/P95
values use available non-null latency observations, while coverage uses the
total successful-request population. Incomplete coverage remains
`complete=false`, and no delta is emitted when either side is incomplete.

Comparison records use an explicit safe-field allowlist. They exclude raw
responses, provider and internal run error messages, endpoint URLs, credential
environment-variable names, dataset URIs and local paths, artifact directories,
and unrestricted registry metadata.

Phase 5A does not support partial-overlap comparison, attempt/retry/backoff
analysis, stop-reason or HTTP/provider-code comparison, final-output-token
comparison, or cost comparison. Some of those features require additional
persisted data or a separate product contract. The HTTP route came later:
`GET /api/v1/runs/compare` (see [Run comparison](#run-comparison)) uses the
non-raising `assess()` of this service for multiple-choice runs and answers
`comparable: false` with reasons instead of an error; `compare()` keeps its
raising behaviour.

## Next architectural increments

The pre-MCP tool CLI now provides `tool-run --config ...` through the separate
`ToolRunConfig` and `run_tool_benchmark` service. Suite callbacks preserve the
pure evaluator boundary while writing versioned per-case results and incremental
metadata-only traces. Atomic manifest/summary replacement and fsynced JSONL
records retain completed cases after ordinary execution failures; this is not
process recovery or cross-storage atomicity. Tool results and manifests use
their own artifact schema; `trace.jsonl` uses the shared trace schema described
under [Execution trace boundary](#execution-trace-boundary).

Tool run identity constants live in `tool_use/identity.py`:

| Constant | Value | Previous |
| --- | --- | --- |
| `TOOL_EVALUATOR_VERSION` (manifest `evaluator_version`) | `tool-trajectory-v1` | `tool-exact-v1` |
| `TOOL_ARTIFACT_SCHEMA_VERSION` (manifest `artifact_schema_version`) | `3` | `2` (before that `1`) |
| `TOOL_RESULT_ROW_SCHEMA_VERSION` (`results.jsonl` `schema_version`) | `3` | `2` (before that `1`) |

Version 2 changed the suite snapshot behind `suite_hash` (`tool_necessity` and
`accepted_trajectories` instead of `expected_calls`), so `suite_hash` changed
for `example-tools-v1` as well. Version 3 adds
`provider_outcomes[].loop_latency_ms` and `tool_outcomes[].loop_latency_ms` to
result rows and `trace_status` to the manifest; `provider_telemetry` is
unchanged. Because `artifact_schema_version` is part of the identity, every
version bump changes `run_fingerprint`: runs recorded with artifact schema 2
(including the 2026-11-26 real-model trajectory smoke) are not comparable with
schema 3 runs. The `config_hash` of existing configs is unchanged. Trace rows
use trace `schema_version: 2`, which is versioned separately and does not enter
the identity. `summary.json` reports `rate` for every metric and
`trajectory_error_counts` as `{category: {count, denominator, rate}}`.

An optional cooperative scenario deadline produces `wall_time_limit` and prevents
further calls once observed. The OpenAI-compatible provider accepts the remaining
budget and clamps its transport timeout. Neither the synchronous loop nor urllib
provides hard interruption of arbitrary blocking code. MCP transport deadlines,
cancellation and resource cleanup remain requirements of the next adapter.

The fixture CLI can use a clearly labelled synthetic provider or an explicitly
configured OpenAI-compatible endpoint. Token totals include measurement coverage;
conditional final accuracy and all-case final accuracy have separate denominators.
Tool runs remain outside the MCQ database/API/worker pipeline. See the detailed
[Turkish walkthrough](projeyi-anlama-ve-mcp-oncesi.md) for file responsibilities,
commands, boundaries and the MCP handoff.

- Expanded API usage and operational documentation
- Worker lease, heartbeat, stale-run recovery, and controlled retry design
- Authentication, authorization, and registry trust-boundary hardening
- Retry/resume, pricing, and additional task families (the safe comparison
  API exists: [Run comparison](#run-comparison))
- Frontend only after stable backend contracts and operational boundaries

## Package organization

Tool evaluation and MCP integration have separate package boundaries:

```text
src/llm_benchmark/
  tool_use/             # Contracts, conversation, bounded loop, evaluation,
                        # reporting, config, and artifact orchestration
    external/           # External schema admission and validating execution
  mcp_integration/      # MCP client, mapping, executor, and session lifecycle
  api/                  # Existing HTTP API
  db/                   # Existing persistence layer
  demo_mcp_*.py         # Stable executable demo entry points
```

Core tool contracts and evaluation do not import the MCP SDK. The run service
loads the optional MCP integration only when the MCP runtime is selected.
Package initializers do not eagerly import submodules or optional dependencies.
The FastMCP server still runs in its separate environment.

Python imports now use `llm_benchmark.tool_use.*`,
`llm_benchmark.tool_use.external.*`, and `llm_benchmark.mcp_integration.*`.
The old flat Python module paths are not retained as compatibility aliases.
CLI commands, demo module entry points, YAML configuration, runtime/evaluator
versions, and artifact schemas are unchanged. Tests retain their existing file
names and import the new package paths.

Retrieval now lives in `llm_benchmark.retrieval`, with model-independent
contracts, a keyword baseline, exact relevance metrics, aggregation, and content
identity. Its CLI execution path is:

```text
cli.py retrieval-run
  -> retrieval/run_config.py (strict YAML and relative path resolution)
  -> retrieval/run_service.py
     -> dataset.py (strict JSON -> validated domain objects)
     -> identity.py + profile.py (content identity)
     -> suite.py -> keyword.py -> evaluation.py -> reporting.py
     -> artifacts.py (manifest, incremental results, summary)
```

The suite has an optional completed-case callback so persistence does not leak
into evaluation logic. The run service owns lifecycle and measurements. Retrieval
does not import tool-use or MCP integration, and this command does not participate
in the existing API/worker execution path. See [Retrieval](retrieval.md).

RAG lives in `llm_benchmark.rag` and reuses the retrieval retrievers. Its CLI
path is:

```text
cli.py rag-run
  -> rag/run_config.py (strict YAML; prompt_version, structured_output)
  -> rag/run_service.py execute_rag_benchmark
     -> dataset.py -> identity.py (corpus, suite, prompt, generation hashes)
     -> retrieval/factory.py (keyword, bm25, dense, hybrid)
     -> suite.py -> context.py -> prompts.py -> provider -> parsing.py
     -> evaluation.py -> reporting.py -> artifacts.py
```

RAG imports retrieval but not tool-use or MCP integration. Registered RAG
runs share `benchmark_runs` with multiple-choice runs through
`task_type`; the worker's `TaskTypeDispatcher` routes a claimed run to
`BenchmarkApplicationService` or `rag/application.py:RagApplicationService`.
RAG case results live in `rag_case_results`, separate from the MCQ-shaped
`sample_results`; answerability and the optional `scenario_type` are copied
from the verified suite. Tool-use runs are routed to
`tool_use/application.py:ToolApplicationService` and keep their case rows in
`tool_case_results`; the API, worker and tool application modules never import
MCP (a subprocess test checks `sys.modules`). The strict comparison service
accepts multiple-choice runs only; the comparison route adds RAG and tool-use
comparison in the API package. No module in the API package imports
SQLAlchemy or ORM models (a test checks every file). See
[RAG](rag.md#api-and-worker-runs).
