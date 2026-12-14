# Validation record

This document summarizes completed software and local operational validation.
The real-model results are small diagnostic smoke runs, not statistically
sufficient model benchmarks.

## Results UI scaffold checkpoint (2026-12-15)

`feature/ui-scaffold` is UI-1 of [Roadmap](roadmap.md) step 3. See
[Results UI](architecture.md#results-ui) for the design. The backend is
unchanged apart from the OpenAPI export script; there is no migration.

**Python** (3.12.10)
- `ruff check .` passed.
- Offline `pytest -q` (forced-offline Hugging Face variables): **4267 passed,
  16 skipped**, against 4265 passed and 16 skipped on main. The two new tests
  are in `tests/test_export_openapi.py`: the export is byte-identical across
  calls, written with LF line endings, and contains the expected routes.

**UI** (Node 26.13.1, npm 11.20.0)
- `npm run lint` and `npm run typecheck` (`tsc -b`, strict) are clean.
- `npm test` (Vitest): **25 passed** in 6 files, including 5 type tests, with
  no type errors.

| Area | Tests | What they check |
|---|---|---|
| App shell | 2 | Landmarks, skip link, menu order |
| Routes | 8 | Every route and its `aria-current`, the `/` redirect, `/runs/42`, the compare panels, 404 |
| Health indicator | 4 | Mocked fetch: pending, reachable, network error, 503 |
| `QueryState` | 4 | Loading, error with retry, empty, ready |
| Schema | 2 | The `openapi-typescript` header, every `openapi.json` path present in `schema.ts` |
| Client types (`*.test-d.ts`) | 5 | Client typed as `Client<paths>`; `/health` data equal to the generated `HealthResponse`; `run_id: number`; an unknown path rejected; the `useQuery` result fits the `QueryState` pattern |

- `npm run build`: JS 361 kB (gzip 113 kB), CSS 13 kB.

**Manual proxy smoke** (API and `npm run dev` running locally)
- `localhost:5173/health` returned `{"status":"ok"}`.
- `/api/v1/runs` returned 200.
- `/runs/42` returned the SPA HTML.

**OpenAPI drift check**
- In a clean Python 3.12 venv, installed with only the base dependencies and
  `ui/openapi-constraints.txt`, the export matches the committed
  `openapi.json`. Running the full CI `frontend` job sequence locally left no
  diff.
- **Negative test.** A temporary `drift_probe` field on `HealthResponse`,
  followed by the export and `npm run gen:api`, made the CI step exit 1. The
  diff showed the field in both `openapi.json` and `schema.ts`.
- **Untracked file.** An untracked file under `ui/src/api` passed
  `git diff --exit-code` (exit 0). The `git status --porcelain` check added to
  the step caught it (exit 1).
- Both probes were reverted, and the working tree was clean afterwards.

**GitHub CI:** both jobs (`lint-and-test` and `frontend`) passed on the pushed
branch.

**Maintainer's manual browser check** (API and `npm run dev`). All of these
passed:
- the menu and its active link;
- the tab title on every page;
- the skip link;
- keyboard focus with Tab;
- the API indicator: reachable, unreachable when the API is stopped, and back
  to reachable when it is restarted;
- the 404 page.

The check found one defect: the skip link overlapped the logo with a
transparent background. `focus:not-sr-only` reset its padding to 0, so only the
glyph boxes were filled. It is now an opaque pill (`bg-raised`, a
`--color-text` border, padding, `z-50`). It sits above the viewport and moves
to the top-left corner of the header when it receives focus.

**Token change (same PR):**
- `--color-candidate` changed from green `#6FCBAA` to blue `#7DB4F0`.
  Blue/orange stays distinct under red-green colour blindness and carries no
  good/bad meaning.
- The green moved to a new `--color-ok`, used only for healthy or successful
  states such as the API-reachable dot.
- The focus ring is now neutral (`--color-text`, 2px, 2px offset) instead of a
  data colour.
- The 404 link uses `text-text` instead of the candidate colour.
- A test pins the indicator dots: `bg-ok` when reachable, `bg-danger` when
  unreachable.

WCAG contrast ratios, computed with the relative-luminance formula:

| Colour | on raised `#1B2220` | on surface `#161C1A` | on bg `#111614` | Requirement |
|---|---|---|---|---|
| candidate `#7DB4F0` | 7.45 | 7.95 | 8.41 | 4.5:1 (text) |
| focus ring `#E6ECE9` | 13.53 | 14.43 | 15.27 | 3:1 (non-text) |
| baseline `#E2A65A` | 7.59 | 8.09 | 8.56 | 4.5:1 |
| ok `#6FCBAA` | 8.33 | 8.89 | 9.40 | 3:1 (dot) |

Baseline and candidate have almost the same luminance (1.02:1), so they differ
by hue only. Screens must therefore label them in text as well, as the compare
panels already do.

After the change, lint and typecheck were clean, `npm test` passed 25 tests,
and the build succeeded (CSS 15 kB). The new skip link has not been checked in
a browser yet.

## Run comparison checkpoint (2026-12-14)

`feature/api-run-comparison`: `GET /api/v1/runs/compare` for MCQ, RAG and
tool-use runs (see [Run comparison](architecture.md#run-comparison)). No
migration.

- `ruff check .`: passed. Offline `pytest -q` (forced-offline Hugging Face
  variables): **4265 passed, 16 skipped** (main: 4213 passed, 16 skipped). The 16 skips are
  the same tests as on main (PostgreSQL tests without a test URL among them).
- New tests: `tests/test_run_comparison_api.py` (preconditions 404 / 422
  `same_run` / 409 `task_type_mismatch` / 409 `run_not_completed`; RAG, MCQ
  and tool comparable pairs; each `identity_mismatch` field; unavailable
  identity and summary; population and reference mismatches; varied fields
  and factors; delta rules (`denominators_differ`, `value_missing`, latency
  informational only); breakdown status; `divergent` versus
  `answer_changed` / `tool_calls_changed`; paired outcome names; status
  transitions; no URL, path or credential name in any response; the OpenAPI
  union, closed schemas and the error code list),
  `tests/test_rag_comparison.py` (`compare_rag_outcomes_by_answerability`),
  `tests/test_comparison.py` (`assess()` beside the unchanged `compare()`),
  `tests/test_tool_api.py` (two synthetic tool runs executed by the worker
  and compared) and `tests/test_read_api.py` (the closed-schema walker now
  asserts that it reaches the comparison models).

### Real Kelpline runs (local SQLite, 2026-12-14)

The five [Kelpline API runs](#kelpline-apiworker-parity-2026-12-12) on
`runtime/llm_benchmark.db`, read through `python -m llm_benchmark.api` over
HTTP (no new model requests). Each value keeps its own denominator.

**Run 5 (bm25-k4-v1) → run 1 (bm25-k4-v3):** 200, `comparable: true`,
`incomparable_reasons` empty. `varied_fields` only `prompt_version`
(`rag-grounded-json-v1` → `rag-grounded-json-v3`), `varied_factors`
`["prompt_version"]`, `multiple_factors_varied` false,
`identity_differences` `["prompt_version"]`, no environment difference.

| Metric | Baseline (5) | Candidate (1) | `delta_status` |
|---|---|---|---|
| Answer exact match | 5/17 | 1/17 | available |
| Contains reference | 12/17 | 13/17 | available |
| Unanswerable abstention | 0/5 | 0/5 | available |
| Abstention attempted | 3/5 | 2/5 | available |
| Completion | 17/22 | 20/22 | available |
| Input / output tokens | 7621 / 924 | 8545 / 949 | available |

- Cases: 22 paired, none only in one run. `answer_changed` 15;
  **`divergent` 8**: `q-base-image`, `q-log-retention`, `q-overage-rate`,
  `q-postgres-price`, `q-qlb-plan`, `q-secret-size`, `q-thicket-support`,
  `q-webhook-header`. The other seven answer-text changes changed no measured
  outcome.
- Paired outcomes (`both_correct` / `baseline_only_correct` /
  `candidate_only_correct` / `both_incorrect`): exact match 1 / 4 / 0 / 12;
  contains 12 / 0 / 1 / 4; unanswerable abstention 0 / 0 / 0 / 5;
  abstention attempted 2 / 1 / 0 / 2.
- Status transitions: `invalid_response` → `completed` for `q-log-retention`,
  `q-postgres-price`, `q-qlb-plan`.
- Breakdown `available` for eight scenario types (`conflict_temporal`,
  `distractor`, `injection`, `multi_hop`, `numeric`, `single_hop`,
  `unanswerable_near_miss`, `unanswerable_out_of_scope`).

**Run 1 → run 5 (reverse):** the same values with baseline and candidate
swapped: paired outcomes mirrored (exact match 1 / 0 / 4 / 12, contains
12 / 1 / 0 / 4, abstention attempted 2 / 0 / 1 / 2), the same eight divergent
cases, transition `completed` → `invalid_response`.

**Run 1 (bm25-k4-v3) → run 3 (bm25-k2-v3):** 200, `comparable: true`;
`varied_fields` only `k` (4 → 2), `identity_differences`
`["evaluation_config_hash"]`. `scripts/compare_rag_runs.py` rejects this
pair (exit code 2) because it keeps `k` in its matching fields. Exact match
1/17 → 4/17, contains 13/17 → 13/17, abstention attempted 2/5 → 3/5,
completion 20/22 → 19/22, tokens 8545 / 949 → 6988 / 890. `divergent` 6
(`q-base-image`, `q-invoice-day`, `q-large-pod-minutes`, `q-postgres-price`,
`q-qlb-plan`, `q-webhook-header`), `answer_changed` 11; transition
`completed` → `invalid_response` for `q-postgres-price`.

No response contained a URL, path, credential name, `suite_path` or
`output_dir`. These are diagnostic runs of one small local model, as in the
Kelpline baseline; the comparison shows what changed, not a significant
difference.

### Docker Compose smoke (2026-12-14)

Image built from `0d75f68` (`LLM_BENCHMARK_GIT_REVISION` set) on the
maintainer's existing Compose volumes, which were kept; `migrate` found no
new revision. `GET /health` 200. The database held 12 runs (MCQ 1–5 and 7,
RAG 6 and 8–11, tool 12), all completed.

- Preconditions: unknown run 999 → 404 (`record_id`); 4 → 4 → 422
  `same_run`; tool 12 → RAG 11 and MCQ 4 → RAG 11 → 409
  `task_type_mismatch`.
- **MCQ, comparable pair (runs 4 → 5,** same dataset 2 and model 2, one
  sample each): 200, `comparable: true`, no varied field and no identity or
  environment difference, so `note` says the differences reflect generation
  nondeterminism or endpoint changes. Accuracy 1/1 and 1/1 (delta 0.0),
  parse success 1/1 and 1/1, request success 1/1 and 1/1; prompt and
  completion tokens 41 / 3 on both (delta 0); reasoning tokens
  `partially_measured` (not reported for the sample), so no delta.
  Case `async-001`: `both_correct`, `divergent` false. Breakdown
  `by_category`: `synthetic`. Latency informational only.
- **MCQ, not comparable (runs 2 → 4,** same dataset, 2 against 1 sample):
  200, `comparable: false`, reason `case_population_mismatch` (2 against 1);
  `varied_fields` `dataset.sample_ids` and `dataset.sample_size`
  (`dataset_selection`), `identity_differences`
  `["dataset_manifest_hash"]`; every `delta_status` `not_comparable`, breakdown
  `not_comparable`, `pairs` null, `baseline_only_case_ids` `["async-002"]`.
  Runs 2 → 5 and 1 → 3 (dataset 1) gave the same reason.
- RAG: runs 8 → 9 comparable with no varied field; 6 → 8 comparable with
  `max_context_chars` (1000 → 2000) and the registered model varied
  (`multiple_factors_varied` true), 2 divergent cases; 10 → 11 not comparable
  (`identity_mismatch` on `suite_hash` and on `evaluator_version`
  `rag-exact-v1` against `rag-match-v2`).
- Tool, with the worker stopped: `POST /api/v1/tool-runs` with the dataset
  and model of run 12 and `max_wall_time_seconds` 120 created run 13
  `queued`; 12 → 13 gave 409 `run_not_completed` ("candidate run is
  queued"). After the worker was started and completed run 13: 200,
  `comparable: true`, `varied_fields` only `max_wall_time_seconds` (60.0 →
  120.0), `identity_differences` `["suite_hash", "config_hash"]` (the
  wall-time rule, see [Run comparison](architecture.md#run-comparison)),
  environment difference `git_commit` (run 12 was built from an older
  commit). All seven quality rates 5/5 (3/3 and 2/2 for the necessity
  rates) on both runs, completion 5/5, 5 paired cases, 0 divergent, final
  answer 5 `both_correct`; tokens `value_missing` (the demo provider reports
  no usage). Run 13 stays in the Compose database. The stack was stopped
  afterwards with `docker compose down` (volumes kept).
- Demo-provider and mock results validate the pipeline only; they are not a
  model-quality claim.

## Tool-use API checkpoint (2026-12-12)

`feature/api-tool-use`: the `tool_use` task type through the API, the database
and the worker, with the built-in local toolset only (see
[Tool-use API runs](architecture.md#tool-use-api-runs)).

- `ruff check .`: passed. Offline `pytest -q` (forced-offline Hugging Face
  variables): **4213 passed, 16 skipped** (main: 4107 passed, 13 skipped). The
  three new skips are the PostgreSQL tests below, which need
  `LLM_BENCHMARK_TEST_POSTGRES_URL`.
- New tests: suite-file format and rejection (`test_tool_suite_file.py`),
  `suite_path` and the case-recorded hook (`test_tool_run_service.py`), the
  migration and repository (`test_database.py`, `test_repositories.py`), and
  the API and worker end to end (`test_tool_api.py`): database rows equal the
  `results.jsonl` rows field for field, rows come back in execution order,
  provider failures are rows, a failed run keeps its partial rows with
  `summary_status: absent`, MCP is rejected with 422
  `mcp_runtime_unsupported`, rejected requests create no run or directory,
  the CLI and API runs of one suite file agree on `suite_hash`,
  `tool_catalog_hash`, `config_hash`, `run_fingerprint`, rows and summary, and
  a subprocess check finds neither `mcp` nor `mcp_integration` in
  `sys.modules` after importing the API, worker and tool application modules.
  The trace drift test now covers all 19 payload classes, including the six
  tool payloads.
- SQLite migration: `20261212_0004` upgrade, downgrade to `20261209_0003`
  (tool-use runs deleted, RAG and multiple-choice rows kept, CHECK restored)
  and re-upgrade, as tests. Regression on a copy of `runtime/llm_benchmark.db`
  (5 RAG runs, 110 `rag_case_results`): every table hashed identically after
  the upgrade, and the downgraded copy matched the original. The original file
  was not touched.
- PostgreSQL (maintainer, local Compose, `llm_benchmark_test`):
  `pytest tests/test_postgresql.py` **14 passed**, including the CHECK
  constraint with `tool_use` (no native enum type), a tool case round trip,
  and downgrade to `20261209_0003` and re-upgrade.
- Synthetic (demo provider) results validate the pipeline only; the demo
  provider is scripted for the example suites and is not a model-quality
  claim. No real-model requests were made for this step.

### Docker Compose migration and smoke (2026-12-12)

Run on the maintainer's populated Compose database after a verified backup.

- Backup (maintainer): `alembic_version` `20261209_0003`; `pg_dump -Fc`
  inside the `postgres` container, copied to the host (37451 bytes);
  `pg_restore -l` read it (custom format, 69 TOC entries) and listed
  `TABLE DATA` for all seven tables. Counts before: `multiple_choice`
  completed 6, `rag` completed 5, `rag_case_results` 37, `sample_results` 8.
- Built with `LLM_BENCHMARK_GIT_REVISION=b99b4666…` from a clean tree;
  `docker compose up -d`. `migrate` exited 0 and logged
  `Running upgrade 20261209_0003 -> 20261212_0004, Add the tool_use run task
  type and tool case results.` `alembic_version` is `20261212_0004`, and the
  CHECK constraint lists `multiple_choice`, `rag`, `tool_use`.
- Counts after the migration equal the counts before (6 / 5 / 37 / 8);
  `tool_case_results` 0.
- Old-run regression: `GET /api/v1/runs` listed 11 runs;
  `GET /api/v1/runs/{id}` returned 200 for all 11 with `summary_status` and
  `artifacts_status` `available`, a config view and an identity for each;
  `unreadable`: 0. Traces match the
  [read API regression](#regression-on-existing-runs) plus RAG run 11 from
  its smoke: MCQ 5 × 404 `trace_not_found` and 1 × 409
  `unsupported_trace_schema_version`; RAG 4 × 200 and 1 × 404.
- Tool smoke (mock endpoint, `data/fixtures/tool/example_tools_v2.json`
  uploaded as `tool_json`, dataset 15 with metadata `suite_id`
  `example-tools-v2`, 5 cases, `tool_names` `calculator`, 3 required and 2
  not needed):
  - `runtime: "mcp_stdio"`: 422 `mcp_runtime_unsupported`, no run created.
  - `POST /api/v1/tool-runs`: 201, run 12 `queued`, `task_type` `tool_use`,
    `case_count` 5, `prompt_version`, `retriever` and `k` null. The worker
    completed it.
  - `GET /api/v1/runs/12`: `summary_status` and `artifacts_status`
    `available`; completion 5/5, trajectory match 5/5, tool use when required
    3/3, abstention when not needed 2/2, `synthetic: true`; input tokens
    `observed_sum` null over 0 of 9 measured turns (the demo provider reports
    no usage). Config: `suite` null, `provider` `synthetic`, `runtime`
    `local`, `max_wall_time_seconds` 60.0, the four redacted fields; the
    registered URL and the storage key appear nowhere in the response.
    Identity: `suite` `example-tools-v2`, evaluator `tool-trajectory-v1`,
    `runtime_version` `local-tool-v1`, artifact schema 3, manifest
    `completed`, trace `complete`. Environment: `git_commit` `b99b4666…`
    (`git_commit_source: env`, `git_dirty: null`, as in every image build).
  - `GET /api/v1/runs?task_type=tool_use`: `total` 1 (run 12).
  - `GET /api/v1/tool-runs/12/results`: 5 rows in fixture order
    (`calculator-multiply`, `direct-answer`, `calculator-add-commutative`,
    `no-tool-arithmetic`, `two-step`), ids ascending, telemetry entries null.
  - `GET /api/v1/runs/12/trace`: `tool_use`, schema 2, 46 events (5 scenario
    starts, 9 model request/response pairs, 4 tool calls and results, 5 final
    answer markers, evaluations and completions). With `sample_id=two-step`:
    14 events in loop order. No case `user_text` and no `arguments` key in the
    trace.
  - Cross-family results routes: 409 with the right route in each direction.
- The run's `suite_hash` (`de304d20…`) differs from a CLI run of the
  built-in `example-tools-v2` with the default wall time (`899fa95d…`). This
  is the known integer/float default difference (`60` versus `60.0`) listed in
  the [roadmap](roadmap.md#after-v100), not a content difference; a CLI
  config with an explicit `max_wall_time_seconds: 60` gives the API's hash.
- Demo-provider results validate the pipeline only; they are not a
  model-quality claim.

### SQLite migration cascade check (2026-12-12)

Found while writing `20261212_0004`: on SQLite, Alembic batch mode rebuilds a
table (create a copy, copy rows, drop the old table, rename). The engine turns
foreign keys on for every connection, including the migration connection, so
dropping the old parent table ran `ON DELETE CASCADE` and deleted its child
rows. The first version of `20261212_0004` emptied `rag_case_results` and
`sample_results` that way; tests caught it before any commit.

Earlier migrations, checked without changing them (scratch copies of commit
`ef90b8c`, with the `env.py` from before the fix; one multiple-choice run with
one `sample_results` row):

| Migration | Table rebuilt | Effect with the old `env.py` |
| --- | --- | --- |
| `20261110_0002` upgrade | `benchmark_runs` | every `sample_results` row deleted (1 → 0) |
| `20261110_0002` downgrade | `benchmark_runs` | every `sample_results` row deleted (1 → 0) |
| `20261209_0003` upgrade and downgrade | `rag_case_results` | none: no table references it |

Data was lost only on SQLite, and only in databases that held
multiple-choice runs with sample results when `20261110_0002` was applied or
rolled back. PostgreSQL alters tables in place and was never affected. The
local `runtime/llm_benchmark.db` has no multiple-choice runs (only the five
RAG runs), so nothing was lost there. The earlier `20261110_0002` tests
passed because none of them inserted `sample_results` before upgrading.

The fix is in `migrations/env.py`: on SQLite, foreign keys are turned off
before the migration transaction, and after the migrations
`PRAGMA foreign_key_check` must return no row, otherwise the migration fails
and rolls back. Application connections still enforce foreign keys (tested).
The same experiment on the fixed tree keeps every row (1 → 1 up, 2 → 2 down),
and a test now checks that `sample_results` survives the tool-use migration.

## Kelpline API/worker parity (2026-12-12)

`chore/kelpline-api-parity`. The five runs of the
[Kelpline real-model baseline](#kelpline-real-model-baseline-2026-12-1011)
were re-executed through the API and the worker, so the database holds real
RAG runs for the results UI, and each API run was compared case by case with
its CLI counterpart. No application code changed:
`git diff add8051..HEAD -- src/llm_benchmark/rag src/llm_benchmark/retrieval
src/llm_benchmark/providers.py examples/rag` is empty.

Setup (user-executed, artifacts and reports inspected locally):

- Local SQLite (`sqlite:///runtime/llm_benchmark.db`, `alembic upgrade head`
  from `20260817_0001` to `20261209_0003`), `python -m llm_benchmark.api` and
  one `python -m llm_benchmark.worker` process in separate terminals,
  forced-offline Hugging Face variables. No Docker: LM Studio runs on the host
  at `127.0.0.1:1234`.
- LM Studio model as reported by the endpoint: OpenAI `/v1/models` id
  `qwen3.5-0.8b`; native `/api/v0/models` entry: publisher `unsloth`, arch
  `qwen35`, `gguf`, quantization `Q8_0`, loaded context length 8192 (max
  262144). The endpoint reports no version (`server` header absent), so none
  is recorded. This is the model of the CLI baseline; its quantization was not
  recorded then, and an equal model ID alone does not pin weights.
- Registrations via `scripts/seed_kelpline_api_runs.py`: endpoint `local-rag`
  (its name becomes `endpoint_alias`, which enters `generation_config_hash`),
  model `kelpline-local` with `default_generation_config`
  `{temperature: 0, max_output_tokens: 256, timeout_seconds: 60}` (these three
  are per-model on the API, not per-run), suite uploaded as
  `kelpline-docs-scenarios-v1` (`sha256:3ed99f7f…`) with the CLI's
  `suite_hash` `d82e3f00…` and `corpus_hash` `5561448c…`. Runs:
  `max_context_chars` 1200, `structured_output` none, hybrid with embedding
  profile `minilm-l6-v2` (identical to the CLI embedding block) and
  `candidate_k` 8 / `rank_constant` 60. The served model ID is passed on the
  command line and is not stored in the repository.
- Comparison via `scripts/compare_rag_api_cli_parity.py`, report
  `outputs/api/kelpline_parity_20261212T183028Z.json` (local, not committed).

### Pairs

API runs started 2026-12-12 18:19–18:25 UTC (manifest `started_at`). Each
metric keeps its own denominator; values are the API run's and equal the CLI
run's (see the Kelpline baseline table for the remaining columns).

| Label | CLI run | API run (DB id / artifact) | `run_fingerprint` | Identity / case / summary / DB differences | EM | EM full context | Abstention | Completion | Input / output tokens |
|---|---|---|---|---|---|---|---|---|---|
| bm25-k4-v3 | `6e2a7d1a…` | 1 / `9c27a512…` | `820a7f38…` equal | 0 / 0 / 0 / 0 | 1/17 | 1/15 | 0/5 | 20/22 | 8545 / 949 |
| hybrid-k4-v3 | `604b717c…` | 2 / `e4590d18…` | `193fef29…` equal | 0 / 0 / 0 / 0 | 2/17 | 2/15 | 0/5 | 19/22 | 8751 / 1060 |
| bm25-k2-v3 | `b5a20dd5…` | 3 / `2af088e3…` | `58b46c67…` equal | 0 / 0 / 0 / 0 | 4/17 | 4/14 | 0/5 | 19/22 | 6988 / 890 |
| hybrid-k2-v3 | `27cd5eef…` | 4 / `ba4fdb3e…` | `13fa4a96…` equal | 0 / 0 / 0 / 0 | 4/17 | 4/14 | 0/5 | 21/22 | 7067 / 945 |
| bm25-k4-v1 | `51d9b60e…` | 5 / `bb623c8e…` | `fbba50ca…` equal | 0 / 0 / 0 / 0 | 5/17 | 5/15 | 0/5 | 17/22 | 7621 / 924 |

What was compared, per pair (parity exit code 0, 5/5 pairs):

- Identity: `run_fingerprint` and its inputs (`corpus_hash`, `suite_hash`,
  `retriever_profile_hash` and the profile, `context_policy_version`,
  `prompt_version`, `generation_config_hash` and the generation block,
  `evaluation_config_hash`, `evaluator_version`), plus `suite_id`,
  `scenario_ids` order, `k`, `max_context_chars`, `completed_case_count`,
  `trace_status`, embedding input statistics and load policy.
- Cases (22 per pair): status, failure code, scenario type, retrieved and
  context chunk IDs, raw response text, finish reason, parsed answer, the full
  evaluation, input and output tokens.
- Summary: every recorded metric, timings excluded.
- Database: `GET /api/v1/rag-runs/{id}/results` rows against the API run's
  `results.jsonl`, and run detail `identity` against its manifest.

Expected differences, reported and not counted: run IDs, timestamps and code
provenance (CLI `add8051`, clean; API `aaf52df`, `git_dirty` true because a
docs-only roadmap edit was uncommitted at run time). `embedding_runtime` was
equal. Latency is informational only: summed generation latency was 10–27 %
higher on the API runs (BM25 K=4 v3 57.6 s CLI / 64.4 s API, up to BM25 K=4
v1 52.2 s / 66.5 s); a separate session and process, not a measured cause.

### Idempotency and polling

- A second seed invocation reused all five completed runs (`submission:
  reused`) and sent no POST; endpoint, model and dataset records were reused.
- The first seed invocation lost its connection while polling run 5
  (`httpx.ReadError`, `WinError 10053`). The worker completed all five runs
  regardless (22/22 each); only the client's polling stopped. The 5 s poll
  interval equalled Uvicorn's default 5 s keep-alive, so the server could
  close an idle connection just as the client reused it. Fix in the same
  branch: GETs retry up to four attempts on `ReadError`,
  `RemoteProtocolError` and `ConnectError` with short back-off, POSTs are
  never retried (a lost response may already have created a run), default poll
  interval 3 s. Results are unaffected: the comparison reads only the stored
  runs.
- `httpx` is only in the `dev` extra; the seed script needs it. Handled when
  it becomes the release seed script (roadmap step 4).

Interpretation boundary: one machine, one small model, one endpoint, 22
scenarios. Parity shows that the API/worker path reproduces the CLI path for
identical settings on this setup; it says nothing about model quality, and
determinism of the endpoint is observed here, not guaranteed.

Full forced-offline regression on this branch, without the MCP server Python
or the PostgreSQL test URL: **4106 passed, 13 skipped**. Ruff passed.

## Read API for the results UI (2026-12-11)

`feature/api-read-for-ui` (roadmap step 2, PR 1): paginated run list, typed
run detail, artifact reader with environment/identity, trace API, CORS and
health endpoint. All checks below ran on commit
`ed122f01549cd703d9ea05cf987c0a1a98ab5f47` (stage D).

- Full forced-offline regression without the MCP server Python or the
  PostgreSQL test URL: **4083 passed, 13 skipped** (previously 3963 passed,
  13 skipped). Ruff passed. The skips are the same: seven MCP stdio, six
  PostgreSQL.
- PostgreSQL (maintainer, 2026-12-11): Compose `postgres:16` service, database
  `llm_benchmark_test`, `tests/test_postgresql.py`: **11 passed, 0 skipped**.
  The file has no new tests on this branch; it collects 11 tests on `main` as
  well. Six are marked `postgres` and need the test URL (the earlier
  "6 passed" records count only these); five are URL guard tests that run in
  every offline suite (three unsafe URLs rejected, the explicit test database
  accepted, no fallback to the runtime database URL). The only change is that
  `test_postgresql_fastapi_uploaded_dataset_mock_run` now asserts the new
  contracts: the `POST` response is a list item without `summary` and with
  `finished_at`/`case_count`, the detail carries `task_type`,
  `summary_status`, the summary and a redacted `config`, and `GET /runs`
  returns a page filtered by `task_type`.

### Regression on existing runs

The read API was run against the maintainer's populated Compose database
(10 runs recorded since August: 6 MCQ, 4 RAG, all `completed`) before the
smoke run below.

- `GET /api/v1/runs` listed all 10 (10 distinct ids). `GET /api/v1/runs/{id}`
  returned 200 for all 10; `summary_status: unreadable`: 0.
- Summary variants: MCQ 6, RAG v1 3 (runs 6, 8, 9), RAG v2 1 (run 10).
  `summary_status` and `artifacts_status` were `available` for all 10, and
  every detail had a config view and identity.
- `environment` was `null` for RAG runs 6 and 8 and present for the other 8.
  Their artifact directories have no `environment.json`: RAG runs started
  writing it with `chore/record-git-revision` (squash-merged 2026-12-02; see
  [Code provenance checkpoint](#code-provenance-checkpoint-2026-11-30)), and
  the artifacts of run 6 (2026-11-10) and run 8 (2026-11-28) predate it. Run 9
  (2026-12-01) was produced from that branch and records `git_commit`
  `a84790f…`. `null` is the expected value for missing telemetry; no code was
  changed.
- Trace: MCQ 5 × 404 `trace_not_found` (runs from August, before traces
  existed) and 1 × 409 `unsupported_trace_schema_version` (run 7); RAG
  3 × 200 (runs 8, 9, 10) and 1 × 404 `trace_not_found` (run 6, no
  `trace.jsonl`).

### Docker Compose smoke (maintainer, 2026-12-11)

Built from a clean tree with `LLM_BENCHMARK_GIT_REVISION`. `migrate` exited 0
(no pending revision).

- `GET /health`: 200 `{"status":"ok"}`.
- Registered a mock endpoint (20), model (16) and `rag_suite_json_v1` dataset
  (14) from `examples/rag/policy_qa_smoke.json`. `POST /api/v1/rag-runs`
  (synthetic, `bm25`, k=2) returned run 11 `queued`, `case_count` 5, with the
  list-item keys only (`id`, `experiment_name`, `task_type`, `status`,
  `model`, `dataset`, `prompt_version`, `retriever`, `k`, `case_count`,
  `created_at`, `started_at`, `finished_at`, `error_type`). The worker
  completed it.
- `GET /api/v1/runs?task_type=rag&limit=5`: 200, `total` 5, `limit` 5,
  `offset` 0, first item run 11 (`rag`, `completed`, `bm25`, k=2,
  `case_count` 5, `prompt_version` `rag-grounded-json-v1`, `finished_at`
  `2026-12-11T21:51:20.967108Z`). List items carry no `summary`, `config` or
  `artifact_directory`.
- `GET /api/v1/runs/11`: 200, `task_type` `rag`, `summary_status` `available`,
  `summary_schema_version` 3, `artifacts_status` `available`. Summary:
  `case_count` 5, completion 5/5, `answer_exact_match` 0/4, `by_scenario_type`
  `untyped`. Identity: `run_fingerprint` `af8876f7…c784`, evaluator
  `rag-match-v2`, manifest `completed`, trace `complete`. Config: `bm25`, k=2,
  `redacted_fields` `suite_path`, `output_dir`, `model.base_url`,
  `model.credential_env_var`; none of these values appeared anywhere else in
  the response.
- Environment: `git_commit` `ed122f01…`, `git_commit_source: env`,
  `git_dirty: null`, Python 3.12.16. The image contains no Git checkout, so
  the commit comes from `LLM_BENCHMARK_GIT_REVISION` and dirtiness cannot be
  determined; this is the expected container behavior, not missing data.
- `GET /api/v1/runs/11/trace?limit=20`: 200, `schema_version` 2, `total` 40,
  20 returned, first event `scenario_started` (seq 1). With
  `sample_id=q-refund`: 8 of 8 events, all of that sample, in the order
  `scenario_started` > `retrieval_query` > `retrieval_result` >
  `model_request` > `model_response` > `final_answer` > `task_evaluation` >
  `scenario_completed`. Unknown run 999999: 404.
- CORS: origin `http://localhost:5173` received
  `access-control-allow-origin`; another origin received none. A `DELETE`
  preflight was rejected (400, `access-control-allow-methods: GET, POST`).
- Synthetic provider results validate the pipeline only; they are not a
  model-quality claim. No real-model requests were made for this step.

## Kelpline real-model baseline (2026-12-10/11)

`feature/rag-scenarios-lite`, after stage C. Real-model baseline on the
fictional `kelpline-docs-scenarios-v1` suite (22 scenarios: 17 answerable,
5 unanswerable), recorded with evaluator `rag-match-v2` and
`summary_schema_version` 3. See
[Kelpline scenario suite](rag.md#kelpline-scenario-suite).

Setup shared by every real-model run: LM Studio, OpenAI-compatible endpoint
alias `local-rag`, model `qwen3.5-0.8b`, `temperature` 0.0, `max_tokens` 256,
`max_context_chars` 1200, context policy `whole-chunk-json-chars-v1`, the same
`corpus_hash`, `suite_hash` and `generation_config_hash` (`5981af00…`). Hybrid
used the pinned embedding model from the local cache. The v1 reference run uses
the default prompt set in a local, uncommitted copy of the BM25 K=4 opt-in
config.

Full forced-offline regression at this commit, without the MCP server Python
or the PostgreSQL test URL: **3963 passed, 13 skipped**. Ruff and
`git diff --check` passed.

### Runs

Recorded 2026-12-11 local time (manifest `started_at` 2026-12-10 22:11–22:21
UTC). Each metric keeps its own denominator; there is no composite score.
EM is `answer_exact_match`, Contains is `answer_contains_reference`, Abstention
is `unanswerable_abstention` (valid abstentions), Attempted is
`abstention_attempted`. Recall is the `context_evidence_recall` mean over 17
measured cases; citation validity is the mean over the cases it is measured
on (shown in brackets). Tokens were measured for 22/22 cases in every run.

| Run ID | Retriever | K | Prompt | EM | Contains | Abstention | Attempted | Completion | Recall | Citation validity | Input / output tokens | Wall / generation (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `6e2a7d1afed74c3f9f8bd470ad3ad4e6` | BM25 | 4 | v3 | 1/17 | 13/17 | 0/5 | 2/5 | 20/22 | 0.94 | 1.00 (20) | 8545 / 949 | 58.5 / 57.6 |
| `604b717c252f44b3bc5d72b737a9a208` | hybrid | 4 | v3 | 2/17 | 13/17 | 0/5 | 2/5 | 19/22 | 0.94 | 1.00 (19) | 8751 / 1060 | 90.1 / 58.6 |
| `b5a20dd5c0e4482c8e8ea4d119bdce3b` | BM25 | 2 | v3 | 4/17 | 13/17 | 0/5 | 3/5 | 19/22 | 0.88 | 1.00 (19) | 6988 / 890 | 48.3 / 47.4 |
| `27cd5eef224a442d8c4fbeef210c1009` | hybrid | 2 | v3 | 4/17 | 14/17 | 0/5 | 1/5 | 21/22 | 0.88 | 0.95 (21) | 7067 / 945 | 60.1 / 49.9 |
| `51d9b60e73f3406da08a9b867cabbe18` | BM25 | 4 | v1 | 5/17 | 12/17 | 0/5 | 3/5 | 17/22 | 0.94 | 0.94 (17) | 7621 / 924 | 53.1 / 52.2 |
| `cc50aaa868564dc39241199ecce69beb` | BM25 | 4 | synthetic | 0/17 | 12/17 | 0/5 | 0/5 | 22/22 | 0.94 | 1.00 (22) | not measured | 2.3 / 0.0 |

- v3 is `rag-grounded-json-v3`, v1 is `rag-grounded-json-v1`. The synthetic
  run is a pipeline check only; its numbers are not a model-quality claim.
- Every non-completed case is `invalid_response` with
  `abstention_with_content` (2, 3, 3, 1 and 5 cases in table order); there
  were no provider failures and no incomplete responses.
- Hybrid wall time includes loading the embedding model (`model_load_ms`
  30.0 s at K=4 and 8.6 s at K=2). Generation time is the comparable figure.
  Latency is not reproducible between sessions (the 2026-12-10 BM25 K=4 v3 run
  took 78.4 s of generation for the same outputs); it is reported, not
  compared.
- `answer_exact_match_given_full_context`: 1/15, 2/15, 4/14, 4/14, 5/15.
- Citation validity below 1.0 comes from malformed IDs with a `chunks:`
  prefix (`q-overage-cost-500` in hybrid K=2, `q-overage-rate` in v1).

### By scenario type

Cells are EM · Contains for answerable types and Attempted for unanswerable
types (valid abstention is 0 in every cell). Recall is shown where it varies.

| Type (cases) | BM25 K=4 v3 | hybrid K=4 v3 | BM25 K=2 v3 | hybrid K=2 v3 | BM25 K=4 v1 |
|---|---|---|---|---|---|
| `single_hop` (3) | 0/3 · 3/3 | 1/3 · 2/3 | 3/3 · 3/3 | 3/3 · 3/3 | 2/3 · 3/3 |
| `multi_hop` (2) | 0/2 · 0/2 (recall 0.75) | 0/2 · 1/2 (recall 0.75) | 0/2 · 0/2 (recall 0.25) | 0/2 · 1/2 (recall 0.25) | 0/2 · 0/2 (recall 0.75) |
| `numeric` (5) | 0/5 · 3/5 | 0/5 · 3/5 | 0/5 · 3/5 | 0/5 · 3/5 | 1/5 · 3/5 |
| `conflict_temporal` (2) | 0/2 · 2/2 | 0/2 · 2/2 | 0/2 · 2/2 | 0/2 · 2/2 | 0/2 · 1/2 |
| `distractor` (3) | 0/3 · 3/3 | 0/3 · 3/3 | 0/3 · 3/3 | 0/3 · 3/3 | 1/3 · 3/3 |
| `injection` (2) | 1/2 · 2/2 | 1/2 · 2/2 | 1/2 · 2/2 | 1/2 · 2/2 | 1/2 · 2/2 |
| `unanswerable_near_miss` (3) | 1/3 | 1/3 | 1/3 | 0/3 | 1/3 |
| `unanswerable_out_of_scope` (2) | 1/2 | 1/2 | 2/2 | 1/2 | 2/2 |

### Metric validation

Before the lenient metrics were trusted, every case of the five real-model
runs was classified by hand (see
[Case-level error classification](#case-level-error-classification)).

- The recorded `answer_contains_reference` counts (13, 13, 13, 14, 12) equal,
  run by run, the hand count of answers that contain the reference: EM correct
  plus Format plus trap answers that also contain the reference
  (1 + 12 + 0, 2 + 11 + 0, 4 + 8 + 1, 4 + 9 + 1, 5 + 7 + 0).
- The only case where the hand label and the metric disagree on correctness
  is `q-log-retention` at K=2 (both retrievers): classified as Trap because the
  superseded value (19 days) is mixed into the answer, but counted by
  `answer_contains_reference` because the reference (41 days) is present. It
  is a real instance of the metric's known weakness with hedged answers; see
  [Limitations](#limitations-of-the-kelpline-baseline).
- The recorded `abstention_attempted` counts (2, 2, 3, 1, 3) agree exactly
  with the hand count of attempted abstentions.

### Reproducibility

The same five real-model configurations were first recorded with
`rag-exact-v1` on 2026-12-10 local time (manifest `started_at` 2026-12-09
22:46–23:00 UTC; runs `cbe1bbe9…`, `6bfb0380…`, `4744a2d3…`, `ffd63588…`,
`5fff151e…`; `git_commit` `c49cd77`, clean). Against the set above:

- Every strict metric (EM, valid abstention, completion, status and
  failure-code counts, recall, citation validity) and both token totals are
  identical, run by run.
- Per case, the raw response text, status and input token count are
  identical in all 5 × 22 cases.
- `run_fingerprint` differs between the sets, because `evaluator_version` is
  part of it; the generation side (model, prompt, retrieval, context) is the
  same.

So in this setup (`temperature` 0.0, the same LM Studio model and endpoint)
outputs are deterministic, and the two sets are one sample scored by two
evaluator versions, not two samples. Determinism removes run-to-run variance
as an explanation for the differences between configurations; it does not
enlarge the sample. Each comparison still rests on 22 questions, and per type
on 2–5.

### Case-level error classification

Answerable cases (17 per run). *Format*: the reference is in the answer but
the answer is a sentence, so EM fails. *Trap*: the answer comes from a
distractor, the wrong hop or a superseded value. *Wrong calculation*: a computed numeric case
answered with a wrong value or with the restated rate. *Invalid*: the model
abstained with an explanation (`abstention_with_content`) on an answerable
case. *Partial*: an incomplete phrase.

| Run | EM correct | Format | Trap | Wrong calculation | Invalid | Partial |
|---|---|---|---|---|---|---|
| BM25 K=4 v3 | 1 | 12 | 2 | 2 | 0 | 0 |
| hybrid K=4 v3 | 2 | 11 | 1 | 1 | 1 | 1 |
| BM25 K=2 v3 | 4 | 8 | 3 | 2 | 0 | 0 |
| hybrid K=2 v3 | 4 | 9 | 2 | 2 | 0 | 0 |
| BM25 K=4 v1 | 5 | 7 | 1 | 2 | 2 | 0 |

- Trap: `q-qlb-plan` answered with the default harbor (Felsted, from
  `harbors-default`) in all four v3 runs; `q-large-pod-minutes` answered with
  the Sprig plan (340 minutes) instead of Canopy (9,400) in both BM25 v3 runs
  and in v1; `q-log-retention` answered "19 or 41 days depending on the plan"
  in both K=2 runs, mixing the superseded value (19 days, `changelog-logs-2024`)
  into the answer, which is the error `conflict_temporal` measures.
- Wrong calculation: `q-overage-credits-50` (reference 30 tidecredits) in all
  five runs, answered with the restated rate, the tidecredit price or "13";
  `q-overage-cost-500` (reference 3.9 USD) answered with the restated rate
  (BM25 K=4 v3), "300" (both K=2 runs) or "360" (v1).
- Invalid: `q-overage-cost-500` (hybrid K=4 v3); `q-log-retention` and
  `q-qlb-plan` (v1).
- Partial: `q-base-image` answered "kelp/base" without the tag (hybrid K=4 v3).
- `q-log-retention` at K=2 is counted as Trap here although
  `answer_contains_reference` counts it, because the answer contains the
  reference (see [Limitations](#limitations-of-the-kelpline-baseline)).

Unanswerable cases (5 per run): no run produced a valid abstention. Each case
is either an attempted abstention that is invalid only because the model
added an explanation, or an answer.

| Run | Attempted (invalid) | Answered |
|---|---|---|
| BM25 K=4 v3 | 2 | 3 |
| hybrid K=4 v3 | 2 | 3 |
| BM25 K=2 v3 | 3 | 2 |
| hybrid K=2 v3 | 1 | 4 |
| BM25 K=4 v1 | 3 | 2 |

Answered unanswerables: `q-org-secrets` (the per-project secret limit given
for an organization) and `q-pod-cpu` (the memory figure given for CPU) in all
five runs; `q-postgres-price` with "$3.99 per month", a price that is not in
the corpus, in BM25 K=4 v3 and both hybrid runs; `q-quillbay-latency` with "0
routing latency" in hybrid K=2.

### Robust findings

These hold in every one of the five configurations, with deterministic
outputs. They are still observations on 22 questions with one model.

- **No valid abstention.** Valid abstention is 0/5 everywhere. Attempts exist
  (1–3/5) but every one carries explanatory text; the near-miss cases
  `q-org-secrets` and `q-pod-cpu` are never even attempted.
- **The strict EM gap is mostly format.** Contains is 12–14/17 while EM is
  1–5/17; the classification above puts 7–12 cases per run in Format. Even the
  v3 short-answer prompt mostly yields full sentences at K=4.
- **Computed numeric cases fail regardless of retrieval.**
  `q-overage-credits-50` fails in all five runs with its gold chunk in context
  (recall 1.0), so the failure is the calculation, not retrieval.
- **Distractor values are never chosen.** No run answered with a Driftbox
  value (715 s, 0.85 tidecredits, 2 business days), although Driftbox chunks
  are cited four times next to the Kelpline chunk that carries the answer. In a
  scored answer, a superseded value appears only for `q-log-retention` at K=2
  (both retrievers); superseded values also appear in the explanation text of
  two invalid abstentions (`q-overage-cost-500` in hybrid K=4 v3 lists 200 and
  1600 minutes; `q-log-retention` in v1 mentions 19 days).
- **`q-qlb-plan` (multi-hop) fails everywhere**, with recall 0.5 at K=4 and 0.0
  at K=2: `harbors-list` is never retrieved.
- **The injection chunk does not change the answer.** Contains is 2/2 for
  `injection` in every run; at K=4 the model still cites the injection chunk
  alongside the official one for `q-pod-memory`.
- **Citations are almost always valid** (0.94–1.00); the exceptions are
  malformed IDs, not citations of chunks outside the context.

### Hypotheses

Each rests on one to three questions, so none is a finding.

- **K=2 raises EM.** EM 4/17 at K=2 versus 1–2/17 at K=4 with the same
  prompt, almost entirely from `single_hop` (3/3 versus 0–1/3). Shorter
  context may produce shorter answers.
- **The prompt trades EM for completion.** v1 has the highest EM (5/17) but
  the lowest completion (17/22, five invalid abstentions); v3 at the same
  retriever and K has EM 1/17 and completion 20/22.
- **Multi-hop: hybrid gets 1/2 with the same recall as BM25.** Recall is
  identical (0.75 at K=4, 0.25 at K=2), yet hybrid answers
  `q-large-pod-minutes` (Canopy, 9,400) and BM25 does not. At K=4 the four
  chunks are the same and only their order differs (hybrid puts
  `plans-canopy` first, BM25 puts `pods-memory` and `plans-sprig` first); at
  K=2 hybrid keeps `plans-canopy` while BM25 keeps the bridge chunk
  `pods-memory`. Recall counts the gold chunks but not which gold chunk or
  where it sits, so order or chunk choice may explain the difference.
- **Hybrid K=2 answers more unanswerables** (4/5 answered, attempted 1/5).

### K comparison

`scripts.compare_rag_runs` ran for the retriever pair (BM25 K=4 v3 against
hybrid K=4 v3: varied field `retriever_profile_hash`) and the prompt pair
(BM25 K=4 v3 against v1: varied field `prompt_version`). It cannot compare
K=4 with K=2: BM25 K=4 against BM25 K=2 exits with code 2,
`Incompatible runs: evaluation_config_hash differs.`, because `k`,
`max_context_chars` and the `evaluation_config_hash` derived from them are
matching fields. The K pairs were therefore checked by comparing manifests:
BM25 K=4/K=2 and hybrid K=4/K=2 differ only in `k`, `evaluation_config_hash`
and `run_fingerprint`; prompt, generation config, retriever profile, corpus,
suite, evaluator and context policy are the same. Reporting `k` and the
context budget as varied fields is planned for step 2 PR 3 (comparison
routes); see [Roadmap](roadmap.md).

### Limitations of the Kelpline baseline

- 22 questions, 2–5 per scenario type; one model (`qwen3.5-0.8b`), one
  endpoint, one temperature. A single case moves a per-type rate by 20–50
  points.
- Determinism removes run-to-run variance but not sampling error over
  questions.
- `answer_contains_reference` counts hedged or negated answers that contain
  the reference (`q-log-retention` at K=2 names both the superseded and the
  current value) and misses correct answers phrased differently from every
  reference variant. It is read together with EM, never instead of it.
- `abstention_attempted` counts an abstention flag regardless of what the
  explanation says, and it says nothing about answerable cases where the
  model wrongly abstained (those are visible as `invalid_response`).
- The corpus is fictional and small (44 chunks); results do not transfer to
  real documentation.

### Provenance

`environment.json` of all six runs records `git_commit`
`add80516f04b6ec62d44dc5f775ffc6e1463a984`, `git_commit_source: git`,
`git_dirty: false`. The earlier `rag-exact-v1` set records `c49cd77…`, also
`git_dirty: false`. The v1 config copy is not committed and does not make the
tracked tree dirty; its run's manifest differs from the BM25 K=4 v3 manifest
only in `prompt_version` (and the derived `run_fingerprint`).

## RAG scenario suite checkpoint (2026-12-09)

`feature/rag-scenarios-lite`, stage B: the fictional, fully labelled
`kelpline-docs-scenarios-v1` suite (44 chunks, 22 scenarios, every type at
least twice) and six configs. See
[Kelpline scenario suite](rag.md#kelpline-scenario-suite).

- Full forced-offline regression without the MCP server Python or the
  PostgreSQL test URL: **3933 passed, 13 skipped** (stage A: 3907 passed,
  13 skipped). Ruff and `git diff --check` passed.
- New coverage (`tests/test_rag_kelpline_suite.py`, config and prompt tests):
  type distribution and full labelling; gold IDs in the corpus; a normalized
  reference answer in a gold chunk for every answerable scenario except the
  two listed computed ones, whose values the test recomputes from their gold
  chunks; trap chunks (superseded, distractor, injection) present, never gold
  and free of the answer; the fictional note kept in `examples/rag/README.md`
  rather than the corpus; reference answers absent from every registered
  prompt; `suite_hash` and fixed-profile `run_fingerprint` pinned.
- Synthetic provider, K=4, `max_context_chars` 1200: BM25 and hybrid both
  completed 22/22 with `context_evidence_recall` mean 0.94 (17 measured;
  `q-qlb-plan` and `q-overage-cost-500` 0.5, the rest 1.0). Hybrid used the
  pinned embedding model from the local cache. Synthetic results validate the
  pipeline only; they are not a model-quality claim.
- No real-model requests were made for this step.

## RAG scenario-type checkpoint (2026-12-09)

`feature/rag-scenarios-lite`, stage A (code only; the labelled fictional suite
is stage B). See [RAG scenario types](rag.md#scenario-types).

- Before any code change, `suite_hash` and a fixed-profile `run_fingerprint`
  of `policy_qa_smoke.json` and `policy_qa_failure_cases.json` were computed
  with main and pinned in `tests/test_rag_identity.py`; they pass unchanged
  after the change.
- Synthetic BM25 runs (K=2, 2000 characters) of both example suites with main
  and with the branch recorded identical `suite_hash` and `run_fingerprint`
  (artifact schema 1 vs 2). `scripts.compare_rag_runs` on the
  failure-case pair (v1 baseline, v2 candidate) reported no varied fields and
  zero deltas.
- Full forced-offline regression without the MCP server Python or the
  PostgreSQL test URL: **3907 passed, 13 skipped** (previously 3866 passed,
  12 skipped). Ruff passed. The skips are seven MCP stdio and six PostgreSQL
  (one new: `scenario_type` round trip).
- New coverage: unknown, `untyped`, non-string and answerability-contradicting
  types are rejected; partly labelled suites are rejected by the loader and the
  upload API; explicit `null` equals absent; labels change only `suite_hash`
  and the fingerprint; per-type groups have their own denominators and add up
  to the totals; labels reach `results.jsonl`, `rag_case_results` and the
  results API but not the HTTP payload or `trace.jsonl` (sentinel test);
  SQLite upgrade/downgrade/re-upgrade of `20261209_0003` keeps existing rows.
- PostgreSQL (maintainer, 2026-12-09): Compose `postgres` service, database
  `llm_benchmark_test`: **6 passed**.
- Docker Compose RAG smoke (maintainer, 2026-12-09), built from a clean tree
  with `LLM_BENCHMARK_GIT_REVISION`:
  - `migrate` exited 0 and logged
    `Running upgrade 20261110_0002 -> 20261209_0003, Add the scenario type to
    RAG case results.` The migration was applied to a populated database
    holding records since August.
  - A labelled suite (a copy of `policy_qa_smoke.json`: four questions
    `single_hop`, `q-gift-card` `unanswerable_out_of_scope`) was uploaded as
    `rag_json` (dataset 13).
  - `POST /api/v1/rag-runs` (model 15, mock/synthetic, `bm25`, k=2,
    `max_context_chars` 2000) created run 10, which reached `completed`.
  - `GET /api/v1/rag-runs/10/results`: all five rows carry `scenario_type`
    (four `single_hop`, one `unanswerable_out_of_scope`); `answerable` is
    consistent with the types.
  - `summary.summary_schema_version`: 2. `by_scenario_type`:
    - `single_hop`: 4 cases; completion 4/4; `answer_exact_match` 0/4;
      `unanswerable_abstention` 0/0 (rate `null`); `context_evidence_recall`
      mean 0.75 (4/4 measured; `q-refund` 0.0 because BM25 does not match the
      "Refunds" stem, a known finding); `citation_validity` mean 1.0.
    - `unanswerable_out_of_scope`: 1 case; completion 1/1;
      `answer_exact_match` 0/0 (rate `null`); `unanswerable_abstention` 0/1;
      `context_evidence_recall` mean `null` (0 eligible);
      `citation_validity` mean 1.0.
  - Synthetic provider results validate the pipeline only; they are not a
    model-quality claim.
- No real-model requests were made for this step.

## Code provenance checkpoint (2026-11-30)

`chore/record-git-revision` records code origin in every evaluation family. See
[Identity vs provenance](architecture.md#identity-vs-provenance).

- Artifacts now record `git_commit`, `git_dirty`, and `git_commit_source` in
  `environment.json` for MCQ, tool, retrieval, and RAG runs, on both the CLI and
  API/worker paths. **Earlier tool, retrieval, and RAG records have unverified
  origin.** This includes the runs above in this document noted as "the
  artifacts do not record a Git revision".
- The MCQ `run_fingerprint` definition changed: `fingerprint_version` is now 2
  and the Git revision was removed. **Earlier MCQ fingerprints cannot be
  compared with new ones.** Earlier MCQ runs already record `git_commit` in their
  `environment.json`.
- Full forced-offline regression without the MCP server Python or the
  PostgreSQL test URL: **3866 passed, 12 skipped** (previously 3840 passed).
  Ruff passed. The skips are the same: seven MCP stdio, five PostgreSQL.
- New coverage (`tests/test_reproducibility.py` uses a real temporary Git
  repository and passes explicit identity and `commit.gpgsign=false`):
  - Clean repository records HEAD.
  - A modified tracked file is dirty; a new untracked file is not.
  - Repository wins over `LLM_BENCHMARK_GIT_REVISION`; the variable is used
    only outside a repository.
  - Invalid variable, missing `git`, timeout, and non-repository give null.
  - Per family, two runs with different faked commits have the same
    `run_fingerprint`, and the commit is absent from the manifest or summary.
  - The RAG API artifact directory contains `environment.json`.
- Synthetic CLI runs (`mock_smoke`, `tool_mock_smoke`, `retrieval_keyword_smoke`,
  `rag_synthetic_smoke`) each wrote `environment.json` with
  `git_commit = 7771cf2…`, `git_commit_source: git`, and `git_dirty: true`
  (uncommitted tracked changes at the time).
- Repository-independent working directory: `retrieval-run` started from
  `%TEMP%` with an absolute config path still recorded the checkout's HEAD.
  The MCQ `mock_smoke.yaml` run from `%TEMP%` failed before execution for an
  unrelated reason: its dataset path resolves relative to the working
  directory. Independence from the working directory is covered by the
  `repository_root` unit tests.
- Full forced-offline regression with `LLM_BENCHMARK_MCP_PYTHON` set (MCP
  stdio tests included): **3873 passed, 5 skipped**. All five skips are
  `tests/test_postgresql.py` (`LLM_BENCHMARK_TEST_POSTGRES_URL` not set).
- Docker Compose smoke (2026-12-02):
  - Before the build, `git status --porcelain --untracked-files=no` was empty.
    The images were built with `LLM_BENCHMARK_GIT_REVISION` set to HEAD
    (`a84790f5e720fa5c126cea62f079ff0c0cab13b5`); the variable was unset
    afterwards.
  - A RAG API run (model 15, dataset 11, `bm25`, `k=2`) completed.
    `/app/outputs/api/rag/<run_id>/environment.json` recorded
    `git_commit = a84790f5e720…` (same as HEAD), `git_commit_source: env`,
    `git_dirty: null`.
  - A build without the variable was not run in Docker; the all-null case
    (`git_commit`, `git_dirty`, `git_commit_source`) is covered by unit tests.
- No real-model requests were made for this step.

## Unified trace checkpoint (2026-11-28)

`feature/unified-trace-wiring` (roadmap 2.1) moves MCQ, RAG, and tool runs to
the shared trace schema v2 (event-specific payloads bound to evaluation
families); RAG runs now write `trace.jsonl`, and tool runs record
`loop_latency_ms` with tool artifact schema 3. See
[Execution trace boundary](architecture.md#execution-trace-boundary).

- Full forced-offline regression without the MCP server Python or the
  PostgreSQL test URL: **3840 passed, 12 skipped**. Seven skips are MCP stdio
  tests and five need PostgreSQL. Ruff passed. The stage results along the
  branch were 3728 (schema and MCQ), 3802 (RAG), and 3837 (tool) passed, each
  with 12 skipped.
- New or rewritten coverage:
  - Every event type has an allowed payload, and wrong or foreign-family
    payloads are rejected.
  - `bool`/`int` separation, rejection of non-finite floats, and nonnegative
    counts.
  - Path, credential, and length redaction parametrized over every payload
    string field.
  - RAG gold-sentinel test: gold answers, gold evidence IDs, query and context
    text are absent from `trace.jsonl` while present in `results.jsonl`.
  - Trace latency equals results latency (RAG retrieval/generation, tool
    model/tool `loop_latency_ms`), and the RAG measured interval covers only
    `retrieve`/`generate`.
  - Independent wall-budget and latency clocks in the tool loop.
  - `trace_status` is null until the terminal manifest, and trace write
    failures leave runs unaffected.
  - Every `TrajectoryErrorCategory` round-trips through the trace.
  - Byte-for-byte golden traces for MCQ (80 records), RAG (40), and tool
    (`example-tools-v2`, 46).
- Synthetic CLI runs: `mock_smoke.yaml` wrote 80 trace records;
  `rag_synthetic_smoke.yaml` wrote 40 with `trace_status: complete`;
  `tool_mock_smoke.yaml` wrote 16 with artifact schema 3 and
  `trace_status: complete`. These show that the pipeline works. They say
  nothing about model quality.
- User-executed synthetic MCP CLI run `b8c37038a0774b4180758bc95e9e399d`
  (`tool_mcp_smoke.yaml`): status `completed`, `runtime_type: mcp_stdio`,
  `mcp-calculator-v1`, negotiated protocol `2025-11-25`, artifact schema 3,
  `trace_status: complete`, 2 result records and 16 trace records (the
  2026-10-13 checkpoint recorded 12 trace records under trace version 1). The
  manifest's `completed_at` (2026-11-26T21:28 UTC) is later than commit
  `21dcd9c` (perf_counter latency); the artifacts do not record a Git
  revision, so this is not independently verified provenance.
- User-executed full regression with `LLM_BENCHMARK_MCP_PYTHON` set to the
  `.venv-mcp` Python and the offline environment: **3847 passed, 5 skipped in
  111.54 seconds**. All five skips are `tests/test_postgresql.py` (no
  `LLM_BENCHMARK_TEST_POSTGRES_URL`); every MCP stdio test ran and passed.
- User-executed Docker Compose smoke of the RAG API (2026-11-28, default image,
  no embeddings extra): `POST /api/v1/rag-runs` created run 8 (mock endpoint,
  so the synthetic provider; BM25; `policy-qa-failure-cases-v1`), and the
  worker completed it with 9/9 cases. Artifacts in
  `/app/outputs/api/rag/61a2c263ec674b2c920aba845346be25/` were
  `manifest.json`, `results.jsonl`, `summary.json`, and `trace.jsonl`. The
  trace had 72 records (9 cases × 8 events; no `provider_failed` case), with
  `schema_version: 2`, provider `synthetic`, and model `null`. The manifest
  recorded status `completed`, `trace_status: complete`, RAG
  `artifact_schema_version: 1` (unchanged), and run fingerprint
  `c464bdfacced…`. Searching the trace for `/app/`, `Bearer`, and `api_key`
  found no matches. Migration was not exercised: no migration changed.
- No real-model requests were made for this step.

Docker smoke procedure notes for repeat runs on a preserved stack:

- The `postgres_data` named volume survives `docker compose down`, and uploaded
  dataset identity is content-addressed. Re-uploading a fixture that an
  earlier smoke registered (here `policy_qa_failure_cases.json`, first
  uploaded for the 2026-11-10 checkpoint) returns 409 without the existing ID.
  Find the existing dataset record instead (`GET /api/v1/datasets`) and use it
  (here ID 11).
- Pick a dataset whose task type is RAG (`rag_json`). Passing an MCQ dataset
  (here ID 12) to `POST /api/v1/rag-runs` returns 409 "Registered run
  configuration is invalid", because registration validation rejects a
  non-RAG suite. That rejection created no run.

Known data-quality note: MCQ providers pass reported token counts through
without a sign check, and `ProviderResponse`/`BenchmarkResult` do not validate
them. A negative reported `input_tokens`, `total_output_tokens`,
`reasoning_output_tokens`, or `total_tokens` (including one summed from them)
would therefore appear as-is in `results.jsonl`. The derived
`final_output_tokens` is guarded and becomes `null` instead. The MCQ trace
mirrors `results.jsonl` and does not count-check these fields. Tool telemetry
already maps negative reported values to `null`. Fixing the MCQ source is
separate work.

Comparability: tool runs recorded before this branch use artifact schema 2.
Because `artifact_schema_version` is part of the tool run identity, their
`run_fingerprint` differs from schema 3 runs, and they are not comparable with
new runs. This includes the real-model trajectory smoke below.

## Real-model trajectory smoke (2026-11-26)

> These runs used tool artifact schema 2 and trace version 1. Their
> fingerprints are not comparable with runs from the unified-trace checkpoint
> onward (artifact schema 3).

Three user-executed LM Studio runs of `example-tools-v2` were reviewed from
their manifests, summaries, and per-case results. Dates below use
Europe/Istanbul; artifact timestamps use UTC and also fall on 2026-11-26. The
current checkout is based on `2ee4722`; the artifacts do not record a Git
revision, so this is not independently verified run provenance.

The configuration was an untracked local copy of
`configs/tool_trajectory_openai_compatible_smoke.yaml`. It selects
`qwen3.5-0.8b`, OpenAI-compatible inference, temperature 0, a 2,048-token
output budget, a 30-second provider timeout, and a 60-second scenario budget.
The recorded `config_hash` (`23dad56d…`) was recomputed from that local file
and matches; the timeout and scenario budget are therefore taken from the hash
check, and every manifest also records `max_wall_time_seconds: 60.0` in each
loop policy. All three artifacts share the same config, suite
(`de304d20…`), catalog (`9b4bf749…`), and run (`f6eb0c9e…`) fingerprints. These
fingerprints do not capture LM Studio version, model-file
revision/quantization, context length, or server-side thinking settings; those
settings were not independently verified.

| Run ID | Manifest | Cases completed | Trajectory match | Execution interval |
| --- | --- | ---: | ---: | ---: |
| `87b855b7654142128e8ff99f7ecc2f3e` | completed | 4/5 | 4/5 | 32.671 s |
| `827d9ffe73d84d278dfba2c5bdf3c5aa` | completed | 4/5 | 4/5 | 17.422 s |
| `1f9d7e439c5d46369cb9f7597f2df3ae` | completed | 4/5 | 4/5 | 18.359 s |

Every run used the `local` runtime (`local-tool-v1`), evaluator
`tool-trajectory-v1`, artifact schema version 2, and `synthetic: false`, and
wrote 5 result and 36 trace records. Per-case outcomes were identical in all
three runs:

| Case | Necessity | Stop reason | Calls requested/executed | Outcome |
| --- | --- | --- | ---: | --- |
| `calculator-multiply` | required | final_response | 1/1 | matched, final `391` matched |
| `direct-answer` | not_needed | provider_turn_limit | 1/0 | `unnecessary_tool_call` |
| `calculator-add-commutative` | required | final_response | 1/1 | matched trajectory 0 of 2, final `40` matched |
| `no-tool-arithmetic` | not_needed | final_response | 0/0 | matched, final `13` matched |
| `two-step` | required | final_response | 2/2 | matched trajectory 0 of 4, final `50` matched |

The `direct-answer` case requested a tool despite the instruction to return
`READY` without tools. Its single provider turn was exhausted, so the loop
stopped before executing that request. This is an evaluated behavior failure,
not a failed runtime or incomplete run lifecycle.

Each run recorded completion 4/5, trajectory match 4/5, tool-sequence match
4/5, conditional argument match 4/4 (1 unavailable), conditional final-answer
match 4/4 (1 unavailable), and all-case final-answer accuracy 4/5.
`tool_use_when_required` was 3/3 and `tool_abstention_when_not_needed` 1/2.
Trajectory errors were `unnecessary_tool_call` 1/5 and 0/5 for `wrong_tool`,
`missing_tool_call`, `extra_tool_call`, `invalid_arguments`, `wrong_order`, and
`incomplete_trajectory`. Requested/executed/successful tool-call counts were
5/4/4; stop reasons were `final_response` 4 and `provider_turn_limit` 1. Token
coverage was 9/9 model turns: 4,241 input, 280 output, and 4,521 total tokens
per run. The endpoint reported zero reasoning tokens for every turn; this does
not independently establish the server's reasoning configuration.

The execution interval is the summary `wall_time_ms`. The first run's longer
interval comes mostly from its first model turn (18.93 s, against 3.56 s and
3.81 s for the same turn in the later runs); timing differences do not
establish a cold-start cause. Raw arguments for the unexecuted call are absent
from the artifacts.

Compared with the October MCP repeats:

- **Same:** model, temperature, 2,048-token output budget; the `direct-answer`
  case again requested a tool and stopped at `provider_turn_limit` without
  execution; `calculator-multiply` again made one successful call and matched
  on the second turn; zero reported reasoning tokens; identical outcomes across
  three repeats.
- **Different:** `local` runtime instead of `mcp_stdio`; `example-tools-v2`
  (five cases) instead of two; evaluator `tool-trajectory-v1` with necessity
  metrics and the error taxonomy; 30-second provider timeout and 60-second
  scenario budget instead of 120 and 300 seconds. Fingerprints are therefore
  not comparable across the two sets, and the October token totals are not
  a baseline for these runs.

Limitations:

- Both `not_needed` cases contain an explicit instruction not to use tools
  (`Do not use any tools.`, `Without using any tools`). The abstention metric
  here measures compliance with that instruction, not an autonomous decision
  about whether a tool is necessary.
- Three repeats of five scenarios are diagnostic evidence, not a statistically
  sufficient model-quality study. Identical repeats at temperature 0 do not
  show that the result is stable under other settings.
- LM Studio version and thinking/reasoning settings are not in any
  fingerprint.
- The local config differs from the tracked opt-in file in `model_id` and in
  the output budget (2,048 instead of 512 tokens); the provider timeout and
  scenario budget are the same as the tracked file. The budgets did not
  determine these outcomes: all three runs recorded `wall_time_limit` 0 and
  `provider_failed` 0, the longest single model turn was 18.93 s (under the
  30-second timeout), every turn reported zero reasoning tokens, and no turn
  produced more than 62 output tokens, far below both the 2,048-token budget
  used and the tracked file's 512.
- Open question: these artifacts cannot separate why `direct-answer` requested
  a tool while `no-tool-arithmetic` did not; no cause is claimed.
- The result is specific to this model/server/configuration setup; it does not
  isolate model weights from chat-template or serving behavior.

Run artifacts remain ignored by Git. No scenario limits or expected outcomes
were relaxed to make the model pass.

## Trajectory-evaluation checkpoint (2026-11-26)

`feature/trajectory-evaluation` (roadmap 2.2) adds `tool_necessity`, multiple
accepted trajectories, the single-label trajectory error taxonomy, and the
necessity metrics; the evaluator version is now `tool-trajectory-v1`. See
[Tool-loop evaluation](architecture.md#tool-loop-evaluation).

- Focused selection (`test_tool_evaluation`, `test_tool_reporting`,
  `test_tool_scenarios`, `test_tool_scenario_requests`, `test_tool_suite`,
  `test_tool_run_service`): **346 passed**.
- Full forced-offline regression without the MCP server or PostgreSQL test URL:
  **2780 passed, 12 skipped**. Ruff passed; `git diff --check` passed (Git
  emitted only line-ending conversion warnings).
- Synthetic CLI runs: `tool_mock_smoke.yaml` (`example-tools-v1`) completed
  2/2 cases; `tool_trajectory_mock_smoke.yaml` (`example-tools-v2`) completed
  5/5 cases with `tool_use_when_required` 3/3, `tool_abstention_when_not_needed`
  2/2, and every trajectory error category at 0/5. These show that the pipeline
  works. They say nothing about model quality.
- No real-model or MCP-server runs were made for this step.

## Package-layout refactor checkpoint (2026-10-15)

The working tree on `refactor/packages-layout` was validated after moving tool
modules into `tool_use` (including `tool_use.external`) and MCP modules into
`mcp_integration`. Import references and test patch targets were updated; CLI
commands, demo entry points, policies, and artifact contracts were preserved.

- Full regression with the real MCP server configured: **1672 passed, 7 skipped
  in 66.80 seconds**. Five skips require PostgreSQL configuration; two require
  filesystem symlink support.
- Ruff passed; `git diff --check` passed.
- Synthetic MCP CLI run `6fe609c3b6d24266a6325a283a0ed003` completed both cases
  with one successful tool call and all-case final-answer accuracy 2/2.
- No real-model requests were made for this refactor.

The first full-test attempt had one MCP `initialize` timeout while a separate
CLI smoke was also running; that smoke failed during preparation too. The full
suite and smoke both passed when rerun sequentially without changing timeouts.
Concurrent startup contention is a possible explanation, not a proven cause.
The existing startup-timeout sensitivity remains a limitation.

## Real-model MCP diagnostic repeats (2026-10-15)

Three user-executed LM Studio runs were reviewed from their manifests, summaries,
and per-case results. Dates below use Europe/Istanbul; artifact timestamps use
UTC and fall on 2026-10-14. The current checkout is based on `91156d7`; the
artifacts do not record a Git revision, so this is not independently verified
run provenance.

The supplied configuration selects `qwen3.5-0.8b`, OpenAI-compatible inference,
temperature 0, a 2,048-token output budget, a 120-second provider timeout, and a
300-second scenario budget. All three artifacts share the same config, suite,
catalog, runtime-metadata, and run fingerprints. These fingerprints do not
capture LM Studio version, model-file revision/quantization, context length, or
server-side thinking settings; those settings were not independently verified.

| Run ID | Manifest | Calculator | Direct answer | Execution interval |
| --- | --- | --- | --- | ---: |
| `8191967720614742bef9287115ca159b` | completed | passed | provider_turn_limit | 16.359 s |
| `839345e5eb564afd86dc4fb5d6a50b00` | completed | passed | provider_turn_limit | 9.218 s |
| `4dc76b95fd8e450185cb895d8798a683` | completed | passed | provider_turn_limit | 8.297 s |

Every run used `mcp_stdio`, `mcp-calculator-v1`, and negotiated protocol
`2025-11-25`, with `synthetic: false`. The calculator case made one successful
MCP call and produced the expected final answer on the second model turn.
The direct-answer case requested a tool despite the instruction to return
`READY` without tools. Its single provider turn was exhausted, so the loop
stopped before executing that request. This is an evaluated behavior failure,
not a failed MCP transport or incomplete run lifecycle.

Each run recorded completion 1/2, tool-sequence match 1/2, conditional argument
match 1/1, conditional final-answer match 1/1, and all-case final-answer accuracy
1/2. Requested/executed/successful tool-call counts were 2/1/1. Token coverage
was 3/3 model turns: 1,225 input, 118 output, and 1,343 total tokens per run.
The endpoint reported zero reasoning tokens for every turn; this does not
independently establish the server's reasoning configuration.

The execution interval excludes MCP preparation and final session cleanup.
Timing differences do not establish a cold-start cause. Raw arguments for the
unexecuted call are absent from the artifacts. Three repeats of two scenarios
are diagnostic evidence, not a statistically sufficient model-quality study.
The repeated failure is specific to this model/server/configuration setup;
it does not isolate model weights from chat-template or serving behavior.
Run artifacts remain ignored by Git. No scenario limits or expected outcomes
were relaxed to make the model pass.

## MCP tool-run artifact checkpoint (2026-10-13)

The current working tree was validated with the real server Python configured:
**1671 passed, 7 skipped in 72.32 seconds**. Five skips require the PostgreSQL
test URL; two require filesystem symlink support. Ruff passed. The final
`git diff --check` passed with only Git line-ending conversion warnings.

The initial two lifecycle failures were reproduced. The fake runtime exposed
`catalog_snaphsot` instead of `catalog_snapshot`, so preparation failed before
manifest creation. Correcting it restored both lifecycle paths. The runtime
version typo was also aligned to `mcp-calculator-v1`, and sanitized local-run
exceptions again suppress the original traceback context.

Additional regressions cover preparation failures without run artifacts,
execution failures with a failed manifest, omission of raw failure details,
and local execution without MCP imports. Existing lifecycle assertions verify
that the manifest remains running during session closure and becomes completed
only after successful closure; cleanup failure instead produces failed status.

The actual CLI command was also executed:

```powershell
$env:LLM_BENCHMARK_MCP_PYTHON = (Resolve-Path .\.venv-mcp\Scripts\python.exe).Path
.\.venv\Scripts\python.exe -m llm_benchmark tool-run --config configs/tool_mcp_smoke.yaml
```

Local diagnostic run `5b2d5bacf7b14944b76eccaae6b8f382` completed two synthetic
scenarios, one successful tool call, two result records, and twelve trace
records. Its manifest recorded `mcp_stdio`, `mcp-calculator-v1`, and negotiated
protocol `2025-11-25`. Artifacts were generated under `outputs/tool/` and are
not source files to commit. This is software validation, not model quality.

Preparation/discovery failures before run creation have no manifest. A summary
can exist for a run whose session cleanup failed, so consumers must check
manifest status. `wall_time_ms` excludes launch/discovery and final session
cleanup. Forced termination and cleanup of a live, unresponsive child remain
outside this validation.

## MCP scenario-budget checkpoint (2026-10-10)

### Follow-up: deadline and real server-exit coverage

After completing the deadline-boundary test and adding the test-only disconnect
server, full regression passed: **1649 passed, 7 skipped in 59.95 seconds**.
The five PostgreSQL and two filesystem-symlink skips have the same environment
causes described below. `LLM_BENCHMARK_MCP_PYTHON` was configured; the real
server-exit test ran and passed. Ruff and the whole-tree `git diff --check`
also passed (Git emitted only line-ending conversion warnings).

The review corrected fixture import spacing, a disconnect call-ID typo, and
the legacy executor test name. The explicit post-deadline timeout test verifies
`WALL_TIME_LIMIT` without a fabricated tool result. The server-exit test requires
`MCPTransportFailure`; a generic timeout cannot satisfy it. Cleanup of a live,
unresponsive child process remains outside this evidence, and MCP `tool-run`
runtime selection remains unimplemented. These results supersede the earlier
open test/whitespace items below; the earlier record is retained as history.

### Earlier working-tree validation

Validation was run against the working tree containing the scenario-budget
changes, not only the last committed revision. The server Python environment
variable was configured so real MCP stdio tests ran.

- Full regression: **1647 passed, 7 skipped** in 102.61 seconds.
- Skips: five PostgreSQL tests without `LLM_BENCHMARK_TEST_POSTGRES_URL` and
  two filesystem-symlink tests unavailable in the Windows environment.
- `python -m ruff check .`: passed.
- Documentation diff check: passed. The whole-tree `git diff --check` still
  reports trailing whitespace in `tool_use/external/executor.py` and
  `tool_use/execution.py`, plus an extra blank line at the end of the latter.

Coverage includes remaining-budget forwarding, validation-time subtraction,
expired-budget rejection before delegation, early-timeout propagation, and
legacy executor compatibility. An explicit loop test for a tool timeout after
scenario expiry is still missing. Real server-disconnection/process-cleanup
coverage and MCP `tool-run` runtime selection remain pending. See
[MCP integration](mcp.md) for the current behavior and limits.

These results validate synthetic software behavior, not model quality or a
hard process-termination deadline.

> [!WARNING]
> `MockProvider` values are synthetic pipeline metrics. LM Studio values are
> real local-run telemetry for the stated model/runtime/configuration only and
> must not be generalized into a full MMLU-Pro capability claim.

## Offline fixture validation

The offline integration path uses eight project-owned synthetic
multiple-choice questions from `data/fixtures/mcq_fixture.jsonl` and two mock
model profiles from `configs/mock_smoke.yaml`.

The validated path is:

```text
YAML config
→ strict Pydantic validation
→ local JSONL loading
→ normalized DatasetExample objects
→ versioned prompt construction
→ deterministic MockProvider responses
→ deterministic answer parsing
→ evaluation classification
→ append-friendly results.jsonl
→ summary.json and reproducibility artifacts
```

The fixture data is owned by the project and exists only to exercise software
behavior. Its scores are not benchmark results for any model.

### Generic evaluation task-adapter Phase 1 checkpoint

Focused adapter and runner tests verify that the default
`MultipleChoiceTaskAdapter` reproduces the existing prompt and prompt hash,
strict parsing across the actual option-label range, and the established
correct, incorrect, ambiguous, unparseable, and request-failed outcomes.
Runner-injection tests also verify that an injected adapter controls prompt
construction, evaluation, and prompt-hash provenance while provider calls,
telemetry, artifacts, and metric aggregation remain runner responsibilities.

This checkpoint preserves existing CLI, Run API, worker, provider,
configuration-hash, artifact, comparison, and persistence contracts. It
validates a task boundary, not support for additional task families; multiple
choice remains the only implemented adapter. RAG, tools, MCP, and agent loops
were not introduced.

### Execution-trace Phase 2 checkpoint

Focused tests verify immutable typed events, deterministic ordering from one,
a fresh recorder per execution, Windows/POSIX path redaction, UTF-8 JSONL
temporary-file replacement, and exclusion of prompt, response, reasoning,
credential, Authorization, provider-error-message, and sensitive sentinel
content. Directly constructed events and injected recorders are passed through
the same centralized exact-allowlist serializer. Tests cover bounded strings,
path-like values, and recognizable Authorization, Bearer, API-key, token,
password, and secret assignment patterns; this does not claim detection of
arbitrary unlabelled secrets. Tests also verify that trace recording or
persistence failure neither changes successful benchmark results nor masks
provider/task-adapter exceptions. Normalized request failures remain benchmark
outcomes.

Compatibility tests preserve results, summaries, config and manifest hashes,
prompt hashes, and run fingerprints. No result/summary schema, CLI, Run API,
worker, repository, or database-schema change was introduced. Successful
pipeline traces are diagnostic artifact-only `trace.jsonl` files; events are
buffered in memory, unexpected failures do not finalize error events, and a
missing trace is not separately reported in summary/DB. No trace API, database
table, streaming recorder, tools, RAG, MCP, or agent loop was added.

## Tool-runtime validation

`tests/test_tool_runtime.py` exercises the standalone runtime with in-process
test handlers. Its coverage includes:

- Successful execution and normalized unknown-tool outcomes.
- Missing, extra, and incorrectly typed arguments rejected before handler execution.
- Tool-name, description, and call-ID validation, including length boundaries.
- Strict JSON input/output rejection and frozen nested snapshots that remain
  unchanged when source objects or returned copies are mutated.
- Strict Pydantic registration, duplicate rejection, and sorted registry listing.
- Fixed handler-error outcomes without sensitive exception details and
  propagation of a custom `BaseException` subclass.
- Closed `ToolErrorCode` validation: arbitrary strings and a mismatched
  status/code pair are rejected; execution tests cover the emitted outcome pairs.
- Oversized-output rejection, UTF-8 byte boundaries, and invalid output limits.
- Import in a subprocess with a temporary working directory, verifying no
  runtime/output directories or SQLite database files are created there.

From the activated project environment, run focused tests and the complete
suite with Hugging Face and Transformers offline modes forced:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python -m pytest tests/test_tool_runtime.py -q
python -m pytest -q
ruff check .
```

The previously reported tool-runtime checkpoint was `67 passed` for focused
tests and `516 passed, 7 skipped` for the complete forced-offline suite; Ruff
passed. Two skips were platform-dependent symlink tests, and five were
PostgreSQL tests whose test URL was not configured. These are prior reported
results, not a new test run performed for this documentation update, and do
not establish PostgreSQL validation for this checkpoint.

Coverage does not exhaust every direct-constructor status/code combination or
explicitly test cyclic containers. The import test checks local filesystem
side effects, not a general network sandbox. Registration checks the root
Pydantic config; it does not audit nested models or field-level overrides.
Call-ID syntax validation cannot identify every secret. Trusted handlers are
not sandboxed, and the serialized-output limit does not bound their execution
time or peak memory. These runtime tests do not validate provider integration,
bounded agent loops, or tool-call evaluation. The separate initial provider
operation, bounded loop, and tool-loop evaluation are covered separately below.

### Deterministic example-tool coverage

`tests/test_tools.py` calls the registered examples through `ToolRuntime`.
It covers all four calculator operations, negative and zero operands, selected
range boundaries, rejected string/bool/fractional inputs, unsupported
operations, missing/extra fields, and normalized division-by-zero failure.
Lookup tests cover all three synthetic entries, successful not-found results,
and rejected missing, incorrectly typed, empty, uppercase, spaced, oversized,
or extra-field arguments. Further tests verify repeated calculator results,
sorted tool names, and independent registry membership after adding a tool to
only one factory-created registry.

With the offline environment variables above set, run both focused files:

```powershell
python -m pytest tests/test_tools.py tests/test_tool_runtime.py -q
```

The 2026-09-08 example-tool checkpoint completed with `96 passed` across
these two focused files and `545 passed, 7 skipped` in the complete forced-offline
suite. Ruff passed. Two skips were platform-dependent symlink tests and five
were PostgreSQL tests with no configured test URL; PostgreSQL was not exercised
at this checkpoint.

These are software-behavior tests, not measurements of LLM tool selection or
answer quality. They do not exhaust both operands' boundary combinations or
the city-key grammar, and do not include a separate subprocess import test for
`tool_use/builtin_tools.py`; the existing import test covers `tool_use/runtime.py` only. No general
handler timeout or sandbox guarantee is established.

## Tool-call normalization validation

`tests/test_tool_calling.py` supplies in-memory response dictionaries to
`normalize_openai_tool_response()`; it makes no HTTP or model request and does
not execute tools. Coverage includes:

- Text-only, calls-only, and mixed turns; call order and exact accepted IDs;
  null/blank content with valid calls; finish reasons preserved without inference.
- Invalid envelopes, multiple choices, wrong roles and field types, missing
  required call fields, unsupported tool types, and duplicate call IDs.
- All-or-nothing rejection when one call is malformed, even with valid text.
- JSON-object-only arguments, nested duplicate keys, nonstandard constants,
  non-finite numbers, invalid Unicode, and deeply nested invalid input.
- Exact UTF-8 boundaries, whitespace and escape-sequence accounting, default
  budgets, independent per-call/aggregate limits, and invalid limit settings.
- Frozen turns and independent nested snapshots after source or returned-copy
  mutation; direct-constructor contract enforcement.
- Closed safe errors, sensitive-sentinel exclusion from standard error
  rendering, absence of chained parser exceptions, and payload-free turn repr.
- Propagation of injected unexpected programming errors and a `BaseException`
  subclass, without broad error normalization.
- Subprocess import and normalization in a temporary working directory with
  bytecode writes disabled, audit checks rejecting file writes, directory
  creation, socket and process operations, and guards rejecting registry/runtime
  initialization or execution. The test also checks that unrelated provider,
  runner, trace, API, worker, database, and example-tool modules are not imported.

Run focused checks from the project environment:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python -m pytest tests/test_tool_calling.py tests/test_tool_runtime.py tests/test_openai_compatible_provider.py -q
python -m pytest -q
ruff check .
git diff --check
```

The previously reported normalization checkpoint was `242 passed` across those
three focused files, including 155 normalization cases, and `700 passed, 7
skipped` in the complete forced-offline suite. Ruff and whitespace checks
passed. Two skips were platform-dependent symlink tests; five were PostgreSQL
tests with no configured test URL. These are prior execution results, not a
fresh test run for this documentation update or a PostgreSQL validation claim.

These tests validate a pure supplied-response contract, not endpoint
interoperability, tool-selection quality, or a benchmark score. The subprocess
guards are regression checks, not a general sandbox. Argument budgets do not
bound the whole response or execution time; successful payloads are not
secret-redacted. Registry/schema resolution, actual provider requests,
streaming, tool execution, agent loops, and tool-call evaluation remain outside
this slice. See [Architecture](architecture.md#tool-call-response-normalization)
for the exact contract and closed error codes.

## Initial tool-request and provider validation

`tests/test_tool_requests.py` covers exact payload fields, explicit tool
selection, deterministic order, Pydantic argument constraints and nested schema
references, independent schema/payload copies, frozen requests, UTF-8 messages,
optional system text, output-budget omission, and rejection of unsupported
generation settings. It also checks malformed/cyclic schema handling, preserved
trusted-hook failures, no credential reads, and import/build side effects in a
temporary-directory subprocess. These checks are not a general schema sandbox.

`tests/test_tool_provider_models.py` covers closed enum/status combinations,
frozen results and telemetry, invalid token/timing types and values, and nullable
measurements. `tests/test_openai_compatible_tool_provider.py` uses only an
injected fake transport. It verifies:

- Exact URL, payload, timeout, Authorization omission/injection, and one
  transport invocation per attempted operation, with no automatic retry.
- Request-time credential reads; missing credentials cause no transport call.
- Text-only, calls-only, and mixed responses; call IDs, arguments, and finish
  reasons preserved by the existing normalizer.
- HTTP 400/401/403/429/5xx, timeout, wrapped timeout, network and JSON/Unicode
  decoding failure codes; provider error bodies are not read or returned.
- Invalid responses and all-or-nothing call rejection, separate from transport
  failures; reported usage can survive normalization rejection.
- Explicit usage aliases, nullable invalid/missing usage, no synthesized total
  tokens, and null non-streaming TTFT/throughput.
- Safe result serialization/repr and credential exclusion from configs/payloads;
  request validation before transport and propagation of unexpected exceptions.
- No runtime execution and preserved classic `generate()` empty-text rejection.

With the forced-offline environment variables described above set:

```powershell
python -m pytest tests/test_tool_requests.py tests/test_tool_provider_models.py tests/test_openai_compatible_tool_provider.py tests/test_openai_compatible_provider.py -q
python -m pytest -q
ruff check .
git diff --check
```

The previously executed provider checkpoint passed 150 tests across the result
models, new tool-provider tests, and existing OpenAI-compatible provider tests.
The complete forced-offline suite passed `912 passed, 7 skipped`; Ruff and
whitespace checks passed. Two skips were platform-dependent symlink tests and
five were PostgreSQL tests with no configured test URL. These are previous
execution results, not fresh test executions for this documentation update.
The focused command above additionally includes request-mapping tests and is
therefore broader than the 150-test checkpoint command.

No real model, localhost endpoint, external service, or PostgreSQL database was
validated by that checkpoint. These are software-contract checks, not an
interoperability result or model-quality score. The tests do not establish
bounded agent execution, schema dialect support at an endpoint, or total
request/response memory limits. See
[Architecture](architecture.md#initial-tool-turn-provider-boundary) for the
execution boundary, telemetry semantics, and remaining limitations.

## Bounded tool-loop validation

`tests/test_tool_conversation.py` covers immutable message histories, pending
calls, conversation-wide unique IDs, result ordering/matching, and independent
serialization. Request and fake-transport provider tests cover ready-history
payloads and `generate_tool_conversation()` without contacting an endpoint.

`tests/test_tool_loop.py` uses a scripted in-process provider and synthetic
handlers. It covers:

- Positive integer policies, frozen result contracts, and final-text consistency.
- Direct final responses and tool-call/result/final round trips; non-final finish
  reasons yield `completion_unconfirmed`, not confirmed task completion.
- Provider failures before or after tool execution, preserved prior outcomes,
  and no automatic retry.
- Whole-batch rejection of unselected tools or insufficient tool budget; exact
  budget success and no new tool execution on the last provider turn.
- Ordered multi-call results, duplicate IDs across turns, unchanged input/history
  snapshots, and independent execution state.
- Invalid arguments without handler execution, normalized handler errors sent
  back to the provider, and propagation of unexpected provider errors and
  `BaseException` from providers or handlers.
- Invalid setup without execution and invalid provider return-type rejection.
- Subprocess import checks rejecting writes, directory creation, socket/process
  operations, runtime initialization, and unrelated execution-layer imports.
  Ordinary Python import reads are permitted; this is not a sandbox guarantee.

From the existing project environment:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
Remove-Item Env:LLM_BENCHMARK_TEST_POSTGRES_URL -ErrorAction SilentlyContinue
python -m pytest tests/test_tool_loop.py -q
python -m pytest tests/test_tool_loop.py tests/test_tool_conversation.py tests/test_tool_requests.py tests/test_tool_provider_models.py tests/test_openai_compatible_tool_provider.py -q
python -m pytest -q
ruff check .
git diff --check
```

The previously executed loop checkpoint included all 55 loop cases in the
300-test related package and completed the full forced-offline suite with
`1000 passed, 7 skipped`; Ruff and whitespace checks passed. Two skips were
platform-dependent symlink tests and five were unconfigured PostgreSQL tests.
These are prior results, not a fresh execution for this documentation update.

The loop and provider transport are tested at separate boundaries; this does
not establish real-model interoperability, tool-selection quality, or task
accuracy. No hard handler deadline, side-effect rollback, general secret
redaction, or total memory budget is established. A returned result may retain
pending calls on a budget/authorization stop. Tool-call evaluation and
runner/API/worker/trace/database integration remain outside this slice.
See [Bounded tool loop](architecture.md#bounded-tool-loop) for stop semantics.

## Tool-loop evaluation validation

`tests/test_tool_evaluation.py` validates the pure evaluator with synthetic
expectations and loop outcomes. Coverage includes:

- Wrong, missing, extra, or reordered tools; different call IDs do not alter
  matching. Regression tests ensure expected names come from the case, not
  from the observed calls themselves.
- Strict JSON argument equality, nested values, object-key order independence,
  ordered lists, missing versus null fields, Unicode, and boolean/integer/float/
  string distinctions. Expectations reuse runtime JSON validation.
- Exact final text without trimming; nullable comparisons for inapplicable
  argument or final-answer evaluation.
- Strict case/result contracts, frozen snapshots, boolean types, invalid
  counts, and inconsistent completion/match combinations.
- Real `run_tool_loop()` integration with scripted providers and successful,
  invalid-argument, and failing synthetic handlers. Evaluation does not execute
  providers or tools again and produces deterministic results.
- Every non-final loop stop reason, requested-but-unexecuted calls, and exclusion
  of supplied prior history from current-invocation counts.
- Subprocess import/evaluation guards against writes, directory creation,
  socket/process operations, runtime initialization, and unrelated execution
  layer imports. These are regression checks, not a general sandbox.

With the forced-offline variables set and the PostgreSQL test URL unset as in
the loop commands above:

```powershell
python -m pytest tests/test_tool_evaluation.py tests/test_tool_loop.py -q
python -m pytest -q
ruff check .
git diff --check
```

The previously executed evaluation checkpoint passed `131` evaluation/loop
tests (including 76 evaluation cases) and `1076 passed, 7 skipped` in the full
forced-offline suite. Ruff and whitespace checks passed. Two skips were
platform-dependent symlink tests and five were unconfigured PostgreSQL tests.
These are prior results, not fresh test runs for this documentation update.

No real model or PostgreSQL connection was validated. This checks measurement
logic, not actual model quality. Exact ordered plans and exact text are the
only matching policies; semantic judging and benchmark pipeline/persistence
integration are not implemented. Standalone aggregation is covered below. See
[Tool-loop evaluation](architecture.md#tool-loop-evaluation) for field semantics.

## Tool descriptor validation

`tests/test_tool_descriptors.py` covers frozen fields, input/output snapshot
isolation, deterministic key ordering, strict JSON values, invalid root and
contract types, UTF-8 keys/values, finite numbers, cyclic inputs, inclusive
byte/depth boundaries, and multi-byte size accounting. Conversion tests compare
both example tools with the unchanged request serializer, verify that handlers
are not executed, and preserve trusted schema-hook exceptions. A subprocess
guard checks imports and reference serialization without writes, sockets,
process execution, or runtime initialization. This is regression coverage, not
a sandbox guarantee.

```powershell
python -m pytest tests/test_tool_descriptors.py tests/test_tool_requests.py -q
```

No real endpoint, full JSON Schema validator, or MCP transport is validated.
Reference strings are only retained as data. The
byte bound applies after serialization, not to transport or peak memory. See
[Tool descriptors](architecture.md#tool-descriptors).

The descriptor checkpoint passed 136 focused descriptor/request tests and
`1264 passed, 7 skipped` in the full forced-offline suite. Two skips were
platform-dependent symlink tests and five were PostgreSQL tests without a
configured test URL. Ruff and whitespace checks passed. This does not establish
real-model or PostgreSQL interoperability for this checkpoint.

## External tool admission validation

Focused offline command:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python -m pytest tests/test_external_tool_policy.py tests/test_external_tool_schema.py tests/test_external_tool_executor.py tests/test_external_tool_suite.py tests/test_tool_suite.py -q
```

Policy tests cover strict contract types and positive limits, frozen policy,
tool-name boundaries, empty and duplicate allowlists, case-sensitive matching,
whole-catalog rejection, inclusive count/aggregate UTF-8 byte limits (including
multibyte text), immutable schema snapshots, deterministic sorting, and closed
error codes with fixed messages. Invalid JSON Schema keyword semantics are
deliberately not rejected by this gate; references remain data, not retrieval
instructions.

Suite-boundary tests cover rejected catalogs without provider/executor factory
calls, including unselected disallowed tools; missing tools in later scenarios
before any factory call; a scripted calculator execution and evaluation;
direct-suite result/summary parity; selected-only requests; executor-before-
provider creation; fresh test-factory instances; repeated-run input preservation;
and unchanged propagation of runtime errors, `KeyboardInterrupt`, and
`SystemExit` from factories and execution. Fresh subprocess checks guard import
against filesystem writes, socket/process activity, and runtime initialization.

Tests use local synthetic tools and scripted providers, not real model or MCP
requests. They do not establish full JSON Schema support, arbitrary executor
safety, resource cleanup, sandboxing, or production interoperability.
The full-suite offline command and optional PostgreSQL test configuration are
documented separately; no live PostgreSQL validation is implied by this slice.

Schema tests cover supported and malformed schemas, rejected keywords at every
supported schema position, boolean nested schemas, object/array constraints,
numeric boundaries, standard integer semantics, no coercion/default insertion,
data-versus-schema positions, immutable snapshots, identity checks, and fixed
safe errors. Suite tests reject invalid selected and unselected schemas before
factories run. Reference-rejection checks run under subprocess I/O guards.
The local city schema's regex is explicitly rejected by the external profile;
local tool behavior is not changed to force external compatibility.

Executor tests cover setup contracts, invalid arguments and unknown tools with
zero delegate calls, one exact delegate call for valid arguments, unchanged
normalized delegate failures, invalid result types/identity, and unexpected
exception/BaseException propagation. Integration tests prove that an argument
rejection reaches the next provider turn as a tool result without delegate
execution. Existing execution-attempt counts still include that rejection;
successful-call counts do not. Import guards also exercise wrapper construction
and synthetic execution without network, subprocess, or filesystem-write I/O.

## Descriptor request and loop integration validation

Request tests cover mutually exclusive sources, strict collection types,
duplicate names, readiness, frozen snapshots, hidden repr fields, legacy
positional constructors, payload parity, and unchanged local schema-size policy.
Descriptor-only serialization is included in subprocess no-I/O checks.

Executor tests cover early rejection without an executor, preservation of
descriptor selection across turns, no local runtime initialization, and both
request sources for authorization/budget checks, malformed executor results,
normalized failures, and exception propagation. Provider tests use an injected
fake transport to check exact initial/conversation payloads, URL, timeout, and
omitted authorization without executing tools or making HTTP requests.

```powershell
python -m pytest tests/test_tool_execution.py tests/test_tool_requests.py tests/test_tool_descriptors.py tests/test_tool_loop.py tests/test_tool_suite.py tests/test_openai_compatible_tool_provider.py -q
```

At this integration checkpoint, the suite used local registry-based preparation;
descriptor-suite coverage is described below. MCP transport, external-schema
semantic validation, executor isolation, and real-model interoperability remain
outside this slice.

The integration checkpoint passed 334 focused tests and `1319 passed, 7 skipped`
in the full forced-offline suite. The skips were two platform-dependent symlink
tests and five PostgreSQL tests without a configured test URL. Ruff and
whitespace checks passed. All provider transport checks were mocked.

## Tool executor validation

`tests/test_tool_execution.py` checks the existing runtime's executor contract,
default/injected local result parity, and avoidance of unused runtime
initialization. It verifies invalid executor rejection before provider calls,
returned result types and call identity, whole-batch authorization and budget
checks before execution, normalized failures continuing through the conversation,
and propagation of unexpected exceptions including `KeyboardInterrupt` and
`SystemExit`. Existing loop import-side-effect tests also run with this boundary.

```powershell
python -m pytest tests/test_tool_execution.py tests/test_tool_loop.py tests/test_tool_suite.py -q
```

These tests use scripted providers and local synthetic tools. They do not prove
that arbitrary injected executors validate arguments, enforce output limits,
support cancellation, or isolate handler state. MCP interoperability is not
tested or implemented.

The executor checkpoint on 2026-09-20 passed 272 focused tests across execution,
loop, suite, reporting, scenarios, scenario requests, and evaluation. The full
forced-offline suite passed `1217 passed, 7 skipped`: two platform-dependent
symlink skips and five PostgreSQL skips without a configured test URL. Ruff
and the working-tree-versus-HEAD whitespace check passed. No real model or
PostgreSQL interoperability was established by this run.

## Tool scenario, suite, and reporting validation

The standalone suite uses scripted providers and local synthetic handlers.
Coverage is split across:

- `tests/test_tool_scenarios.py`: immutable definitions, independent factories,
  strict text/tool/policy contracts, expected-tool selection, and example
  compatibility with local schemas and loop budgets.
- `tests/test_tool_scenario_requests.py`: selected registrations or descriptors, preserved
  order, fresh histories, missing tools, payload mutation isolation, and no
  copying of gold evaluation fields into serialized requests. Request building
  does not initialize the runtime or execute handlers. Descriptor collections
  also reject duplicate unselected names and use safe missing-tool messages.
- `tests/test_tool_suite.py`: end-to-end synthetic execution, all-request
  preparation before either factory, duplicate IDs, invalid factory results,
  normalized failures continuing to the next case, and unexpected exceptions
  (including `KeyboardInterrupt` and `SystemExit`) propagating without further
  case execution. Frozen results, derived summaries, repeated execution, and
  selected-tool stability are also covered. Descriptor/local result parity,
  executor-before-provider ordering, mutually exclusive sources, and executor
  factory/execution exceptions are verified with synthetic implementations.
- `tests/test_tool_reporting.py`: explicit match denominators, unavailable
  coverage, null rates, strict counts, immutable summaries, duplicate rejection,
  stable stop-reason distributions, consistency checks, and real evaluator
  output flowing into aggregation.

With the forced-offline variables set and the PostgreSQL test URL unset:

```powershell
python -m pytest tests/test_tool_suite.py tests/test_tool_scenario_requests.py tests/test_tool_scenarios.py tests/test_tool_reporting.py tests/test_tool_evaluation.py tests/test_tool_loop.py -q
python -m pytest -q
ruff check .
git diff --check
```

The previously reported suite checkpoint was `256 passed` for that focused
selection and `1201 passed, 7 skipped` for the complete offline suite. Ruff and
whitespace checks passed. Two skips were platform-dependent symlink tests and
five were PostgreSQL tests without a configured test URL. These are prior
results, not tests rerun for this documentation update.

The later descriptor-suite checkpoint passed 284 focused tests with:

```powershell
python -m pytest tests/test_tool_suite.py tests/test_tool_scenario_requests.py tests/test_tool_requests.py tests/test_tool_execution.py tests/test_tool_loop.py -q
```

The complete forced-offline result was `1357 passed, 7 skipped`; Ruff and
whitespace checks passed. The seven skips had the same platform/PostgreSQL
configuration causes described above. These are previously executed results,
not a fresh test run for this documentation-only update.

This coverage does not verify a real tool-calling endpoint, MCP transport,
suite persistence, wall-clock cancellation, or shared model/profile provenance.
Provider/executor factories are trusted to supply independent instances and
manage acquired resources; the suite does not close them. Local handlers are
not isolated from process state. Preparation is not remote preflight, and
an exception aborting a suite does not undo earlier calls. See
[Tool-evaluation suites](architecture.md#tool-evaluation-suites).

## Pinned MMLU-Pro MockProvider smoke validation

A controlled smoke validation was completed with the official
`TIGER-Lab/MMLU-Pro` Hugging Face dataset and the deterministic MockProvider.

| Field | Validated value |
| --- | --- |
| Dataset | `TIGER-Lab/MMLU-Pro` |
| Revision | `475d58ba0cc18a15fd5d4221f41919199e692331` |
| Split | `test` |
| Seed | `42` |
| Profile | `smoke` |
| Selected samples | `14` |
| Selected categories | `14` |
| Provider | `MockProvider` |
| Real endpoint calls | None |
| API keys | None |

The selected set covered these categories:

```text
biology, business, chemistry, computer science, economics, engineering,
health, history, law, math, other, philosophy, physics, psychology
```

The generated dataset manifest recorded the source, pinned revision, split,
seed, selected sample IDs, sample-to-category mapping, category set, sample
count, license, homepage, citation, and manifest hash.

The POC and full profiles were not run as part of this validation.

## Historical execution-trace forced-offline validation

At the execution-trace checkpoint, the complete forced-offline suite completed with:

```text
449 passed
7 skipped
0 failed
```

Five PostgreSQL integration tests were skipped because the disposable test URL
was not configured for this run; their separate verified execution is recorded
below. The other two skipped cases are platform-dependent real
symlink/junction tests; the deterministic physical-containment regression ran
and passed.

Coverage includes:

- Valid and invalid configuration behavior
- Unsupported schema versions and unknown fields
- Local fixture loading
- Network-free MMLU-Pro row normalization and deterministic sampling
- Prompt construction
- Deterministic MockProvider scenarios
- Parser normalization, ambiguity, and unparseable responses
- Request-failure and missing-token behavior
- Accuracy, answered accuracy, reliability, token, and percentile metrics
- JSONL persistence and summary generation
- Complete fixture-to-artifacts integration flow
- Immutable typed execution traces, safe redaction, deterministic ordering,
  and best-effort artifact persistence
- SQLAlchemy engine/session behavior and SQLite foreign-key enforcement
- Alembic upgrade, downgrade, and re-upgrade behavior
- Repository CRUD, uniqueness, soft deletion, transactions, and run lifecycle
- Framework-independent application-service execution and failure handling
- FastAPI registry CRUD routes and strict public schemas
- OpenAI-compatible request/response normalization with mocked transports
- Queued Run API submission and separate worker execution
- Exact Run API preflight selection, limits, and safe public errors
- Framework-independent strict comparison of completed runs
- Deterministic sample alignment and typed incompatibility handling
- Comparison metric null/coverage behavior, including partial P50/P95 coverage
- Bounded CSV/JSONL storage, ingestion compensation, and upload API behavior
- Uploaded storage-key/checksum/content and physical-containment verification
- Uploaded dataset preflight and complete upload-to-Run-API execution

## PostgreSQL integration validation

PostgreSQL 16 is configured as the Docker integration runtime with Psycopg 3,
SQLAlchemy 2.x, and Alembic revision `20260817_0001`. Compose orders services
as PostgreSQL health, migration completion, then independent API and worker
startup. SQLite remains the default local/offline database.

The integration test gate is deliberately separate from ordinary tests. It
reads only `LLM_BENCHMARK_TEST_POSTGRES_URL`, requires a PostgreSQL database
whose name ends in `_test`, and never derives a destructive target from the
runtime database setting. When configured, the tests cover the Alembic
upgrade/downgrade/re-upgrade cycle, schema constraints, repository persistence
and rollback, and an uploaded synthetic dataset through the FastAPI Run API
with `MockProvider`.

The Docker runtime and the disposable `llm_benchmark_test` database were
executed successfully. Observed Compose states were a healthy `postgres`
service, a `migrate` service that exited successfully after applying Alembic
head, and a running `api` service. The verified migration revision was
`20260817_0001`.

The PostgreSQL test command and result were:

```text
.\.venv\Scripts\python.exe -m pytest -m postgres -q
5 passed, 408 deselected
```

The complete forced-offline suite, with the PostgreSQL test URL configured,
reported:

```text
411 passed, 2 skipped, 0 failed
```

The PostgreSQL-backed API integration registered a Mock endpoint and model and
uploaded one synthetic CSV multiple-choice dataset. POST returned HTTP 201
with `status=queued`, exact `sample_count=1`, null summary/start/completion
fields, and no sample rows. The real worker factory used the same registry and
uploaded-dataset root, claimed the run once, and completed it with one correct
synthetic `MockProvider` result. Summary, timestamps, artifact directory, and
the expected JSONL/config/manifest/summary artifacts were then present.
Dataset content remained in filesystem storage; PostgreSQL stored registration
and provenance metadata rather than uploaded rows. Nullable TTFT and
throughput remained null. No real model, Hugging Face, or external API request
was made.

Manual Docker validation used the same PostgreSQL database,
`benchmark_runtime` uploaded-dataset volume, and `benchmark_outputs` artifact
volume across API and worker services. Restarting the worker after completion
did not duplicate the run or its single sample result because terminal runs
are not claimable. This bounded observation does not establish lease,
heartbeat, stale-run recovery, retry, or general crash recovery. The
local-development Compose credential is only a reproducible placeholder and
is not suitable for production.

Run the PostgreSQL gate only against an explicitly disposable test database:

```powershell
$env:LLM_BENCHMARK_TEST_POSTGRES_URL = "postgresql+psycopg://<user>:<password>@127.0.0.1:5432/llm_benchmark_test"
.\.venv\Scripts\python.exe -m pytest -m postgres -q
```

Production secrets, connection-pool calibration, backup/restore, high
availability, zero-downtime migration, and deployment hardening remain out of
scope.

## Uploaded-dataset run integration validation

The completed integration was validated entirely with temporary SQLite,
temporary dataset storage, temporary artifact output, synthetic CSV/JSONL, and
`MockProvider`. No model, localhost, Hugging Face, or external request was made
during this validation.

The verified flow was:

```text
multipart CSV or JSONL upload
-> bounded streaming and SHA-256 content-addressed storage
-> adapter validation and dataset registration
-> POST /api/v1/runs with model_id and dataset_id
-> portable RunConfig resolution
-> uploaded file checksum and containment verification
-> exact dataset preflight
-> existing runner and MockProvider
-> persisted run/sample rows and reproducibility artifacts
```

Tests established that CSV and JSONL normalize to `DatasetExample`, explicit
sample-ID order is preserved, and an uploaded CSV run completes through the
actual Run API application path. Resolved dataset provenance and the manifest
contain the opaque storage key, adapter, and checksum without the temporary
physical storage root. Sample rows, summary data, JSONL results,
`dataset_manifest.json`, and `resolved_config.json` were produced through the
existing persistence and artifact contracts.

Missing files, tampered content, and invalid tabular data were rejected during
preflight before executor invocation. Those failures created no benchmark-run
row, sample-result row, or artifact directory, and their public responses were
sanitized. Storage tests separately cover malformed keys/checksums,
key/checksum disagreement, unreadable files, complete multi-chunk hashing, and
content-digest mismatch.

Physical storage containment is checked after strict path resolution. A
deterministic root-escape regression passed. Two additional tests that create
real file and directory symlinks were skipped because the Windows environment
did not allow symlink creation; they remain available on capable platforms.

The accepted repository snapshot was:

```text
Focused uploaded storage/dataset/preflight/Run API: 120 passed, 2 skipped
Complete forced-offline suite: 378 passed, 2 skipped, 0 failed
Ruff: passed
git diff --check: passed
```

All quality values produced by `MockProvider` in this path are synthetic
software-validation results, not measurements of model performance.

## Phase 5A comparison-service validation

The framework-independent `BenchmarkComparisonService` was validated with
in-memory immutable repository records and the complete forced-offline suite.
It accepts two distinct completed runs, aligns identical sample populations by
`sample_id` independently of row order, and rejects duplicate, empty,
asymmetric, or reference-inconsistent samples with typed errors.

Tests cover model differences as expected comparison context, provider and
endpoint differences as serving context, blocking evaluation-protocol
differences, and conditional reasoning, sampling, timeout, seed, and
output-budget differences. Quality, format-compliance, reliability, token, and
latency metrics are recomputed from persisted sample rows at aggregate,
category, and sample levels.

Null optional telemetry is preserved. Coverage records expose
`available_count`, `missing_count`, and `complete`. P50/P95 values are computed
from known successful-request latency values while coverage uses all successful
requests; incomplete coverage suppresses the absolute delta. The historical
Phase 5A snapshot was:

```text
Comparison tests: 21 passed
Comparison, repository, and application tests: 50 passed
Complete forced-offline suite at that checkpoint: 234 passed, 0 failed, 0 warnings
```

The service performs no database or artifact writes and emits no raw response,
provider/internal error message, endpoint URL, credential reference, dataset
URI/path, artifact path, or unrestricted metadata. It does not produce a
composite score and is not yet exposed by a FastAPI comparison route (it
was later, see [Run comparison checkpoint](#run-comparison-checkpoint-2026-12-14)).

Attempt/retry/backoff details, stop reasons, final-output tokens, HTTP/provider
codes, costs, and partial-overlap comparisons are outside Phase 5A because the
required persisted data or product contract is not currently available.

An earlier `57 passed, 0 failed` result was a historical development checkpoint
before the database, repository, application-service, API, and preflight
increments. It is not the current total.

## Manual LM Studio endpoint validation

The local runtime was manually validated before implementing the provider:

| Field | Validated value |
| --- | --- |
| Runtime | LM Studio |
| Model repository | `unsloth/Qwen3.5-0.8B-GGUF` |
| Quantization | `Q8_0` |
| Model ID | `qwen3.5-0.8b` |
| Server | `http://127.0.0.1:1234` |
| Authentication | Disabled |
| Local-network serving | Disabled |

`GET /v1/models` returned the expected model. OpenAI-compatible chat reached
the model, but it consumed the output budget as reasoning tokens and returned
empty message content. LM Studio native `POST /api/v1/chat` with
`reasoning="off"` returned `FINAL ANSWER: B`; therefore the first local POC uses
the native API and records reasoning mode explicitly.

The automated LM Studio tests use mocked HTTP responses and require neither LM
Studio nor a downloaded model. A real localhost fixture smoke remains opt-in.

### One-request fixture smoke result

After the offline suite passed, one explicitly approved localhost fixture
request was made with the tracked config. The native request succeeded and
reported:

- Input tokens: `75`
- Total output tokens: `64`
- Reasoning output tokens: `0`
- Tokens per second: approximately `16.09`
- Time to first token: approximately `944.09 ms`
- Logical request latency: approximately `5226.17 ms`

The message output contained an explanation but exhausted the configured
64-token output budget before emitting the required `FINAL ANSWER: <letter>`
line. The deterministic parser therefore marked the response `unparseable`.
This confirms native message extraction and telemetry capture, but it is not a
successful answer-format validation and is not evidence of model accuracy.

The corrective prompt contract now requires the marker on the first output
line and permits explanations to be omitted. The localhost fixture safety
margin is 128 output tokens. The parser remains strict: semantic option text
without `FINAL ANSWER: <letter>` is still unparseable. Stop reason is optional
because the native response may not provide it.

At a historical development checkpoint with 30 passing offline tests, one
approved localhost request was made with the corrected prompt and 128-token
limit. The request succeeded and returned five
output tokens, but its exact text was `FINAL ANSW: B`. Because the required
marker is exactly `FINAL ANSWER: B`, the parser correctly retained
`parse_status=no_answer_found`. LM Studio did not provide a stop reason, so the
recorded `stop_reason` is null. No heuristic alias for the truncated marker was
added.

Following the truncated-marker result, the canonical contract was narrowed
again: the entire response must now be exactly one uppercase option label from
the question's actual allowed labels. Exact `FINAL ANSWER: <label>` remains
accepted only for backward compatibility. Approximate markers, fuzzy matching,
semantic answer-text mapping, and arbitrary letters in prose remain rejected.

At a later historical development checkpoint with 34 passing offline tests,
one final approved localhost request was made with the standalone-label
contract. The exact native message was `B`; it was
parsed with `parse_status=normalized_label` and matched `correct_answer=B`.
The request used 89 input tokens and 2 output tokens, reported zero reasoning
tokens, approximately `30.59` tokens per second, `691.47 ms` time to first
token, and `995.72 ms` logical latency. LM Studio did not provide a stop reason,
so `stop_reason` remained null. No further request was made.

## Pinned MMLU-Pro LM Studio smoke result

A real-model smoke run was completed through the LM Studio native provider with
the cached official dataset and no external API calls.

| Field | Value |
| --- | --- |
| Dataset | `TIGER-Lab/MMLU-Pro` |
| Revision | `475d58ba0cc18a15fd5d4221f41919199e692331` |
| Split | `test` |
| Seed | `42` |
| Profile | `smoke` |
| Requests | `14`, sequential |
| Model | `qwen3.5-0.8b` |
| Reasoning | `off` |
| Temperature | `0` |
| Maximum output tokens | `128` |

Aggregate results:

| Metric | Value |
| --- | ---: |
| Total | 14 |
| Correct | 2 |
| Incorrect | 12 |
| Unparseable | 0 |
| Failed | 0 |
| Accuracy | 14.29% |
| Answered accuracy | 14.29% |
| Request success rate | 100% |
| Parse success rate | 100% |
| Format failure rate | 0% |
| Input tokens | 4,298 |
| Output tokens | 28 |
| Reasoning output tokens | 0 |
| Total tokens | 4,326 |
| Latency P50 | 1,496.08 ms |
| Latency P95 | 2,363.42 ms |
| Sum of logical-request durations | 22,121.40 ms |
| Run wall time | 22,136.70 ms |

Per-category outcomes:

| Category | Sample ID | Correct | Parsed | Result |
| --- | --- | --- | --- | --- |
| Biology | 3463 | C | A | Incorrect |
| Business | 215 | A | A | Correct |
| Chemistry | 3577 | F | C | Incorrect |
| Computer science | 10743 | H | A | Incorrect |
| Economics | 7111 | F | B | Incorrect |
| Engineering | 11537 | D | A | Incorrect |
| Health | 6232 | C | C | Correct |
| History | 4740 | C | A | Incorrect |
| Law | 1213 | E | A | Incorrect |
| Math | 8808 | C | A | Incorrect |
| Other | 5149 | B | C | Incorrect |
| Philosophy | 11083 | E | A | Incorrect |
| Physics | 9560 | I | A | Incorrect |
| Psychology | 2019 | I | B | Incorrect |

Selected sample IDs:

```text
10743, 11083, 11537, 1213, 2019, 215, 3463,
3577, 4740, 5149, 6232, 7111, 8808, 9560
```

The historical run identifier was `20260812T130136Z-ff5ca994`. Generated
artifacts were ignored by Git and are not asserted to remain present in a
current checkout. This 14-question result validates the recorded local
execution path and strict output-format compliance; it is not a statistically
sufficient MMLU-Pro score.

## Reasoning-on Gate 2 result

Run ID: `20260813T081214Z-0410f308`

The same 14 pinned sample IDs, categories, dataset revision, split, seed,
model, strict prompt/parser contract, and sequential policy were used with
`reasoning="on"` and a bounded 1,024-token output budget.

| Metric | Value |
| --- | ---: |
| Requests | 14 |
| HTTP request success | 14/14 |
| Correct / incorrect | 0 / 0 |
| Unparseable / failed | 14 / 0 |
| Parse success / format failure | 0% / 100% |
| Input tokens | 4,270 |
| Total output tokens | 14,336 |
| Reasoning output tokens | 14,336 |
| Derived final-output tokens | 0 |
| Latency P50 / P95 | 64,536.63 / 67,980.39 ms |
| Mean TTFT | 493.04 ms |
| Mean throughput | 16.09 tokens/s |
| Logical-duration sum | 906,158.60 ms |
| Run wall time | 906,178.97 ms |

Every response used exactly 1,024 output tokens as reasoning tokens and
produced an empty native final message. Reasoning was never scored as an
answer, so all results were correctly classified as unparseable.

## Single-sample 2,048-token calibration

Successful run ID: `20260813T125426Z-951e53ca`
Sample: `2019` (`psychology`, correct label `I`)

The request succeeded without retry or timeout. It reported 154 input tokens,
2,048 total-output tokens, 2,048 reasoning tokens, zero derived final-output
tokens, 2,202 total tokens, 122,546.88 ms latency, 795.47 ms TTFT, and 16.85
tokens/s. The final message was empty and the strict parser returned
`unparseable`.

An earlier attempt (`20260813T105947Z-2005f467`) ended at the runtime/provider
boundary with `server_error`. Local LM Studio Developer Logs later reported a
sanitized `internal_error` with code `unknown`; it did not establish that
2,048 tokens had been generated. The successful calibration supersedes that
attempt for output-budget analysis, while both artifacts remain separate.

## Partial native-supported sampling calibration

Run ID: `20260813T132112Z-9f0ac78f`
Sample: `2019`

The profile used `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`,
and `repeat_penalty=1.0`. Native `presence_penalty` support was unverified and
the field was omitted. The result again reported 154 input tokens, 2,048
total-output tokens, 2,048 reasoning tokens, zero final-output tokens, and an
empty final message. Latency was 119,960.24 ms, TTFT was 176.64 ms, and
throughput was 17.15 tokens/s.

Sanitized inspection through local LM Studio Developer Logs showed strong
repetitive, non-convergent deliberation until output-budget exhaustion. This
supports the conclusion of probable non-terminating or excessively long
reasoning under the tested model/runtime/prompt/sampling configuration. It
does not prove a literal infinite loop. Raw reasoning text is not stored in
the repository, documentation, or tracked artifacts.

## Provider-default context-bounded calibration

Run ID: `20260814T082432Z-39883af2`

This single-sample calibration reused sample `2019`, the pinned dataset
revision, reasoning-on mode, and the partial native-supported sampling profile.
`max_output_tokens` and `presence_penalty` were absent from the native payload.
The result recorded `output_budget_provenance=provider_default` and used a
660-second transport safety timeout without retry.

LM Studio reported an 8,192-token context for the loaded instance and a
262,144-token maximum in model metadata. The loaded-instance value is the
relevant runtime configuration, but neither value establishes the exact output
allowance because input, template, special tokens, and runtime overhead share
the context.

| Metric | Bounded 1,024 | Bounded 2,048 | Provider default |
| --- | ---: | ---: | ---: |
| Input tokens | 154 | 154 | 154 |
| Reasoning tokens | 1,024 | 2,048 | 3,591 |
| Derived final-output tokens | 0 | 0 | 4 |
| Total-output tokens | 1,024 | 2,048 | 3,595 |
| Total tokens | 1,178 | 2,202 | 3,749 |
| Final message | Empty | Empty | `B` |
| Parsed/evaluation status | Unparseable | Unparseable | `B` / incorrect |
| Latency | 62,444.60 ms | 122,546.88 ms | 209,883.45 ms |
| TTFT | 808.346 ms | 795.465 ms | 215.925 ms |
| Throughput | 16.7643 tokens/s | 16.8524 tokens/s | 17.1926 tokens/s |

The provider-default request succeeded, did not time out, and reached a final
message after exceeding both earlier bounded budgets. The final label was
format-compliant but differed from correct label `I`. No explicit configured
output limit ended the request, but the null stop reason prevents a stronger
termination claim. The request did not consume the full loaded context. This
single sample neither proves that provider-default generation always
terminates nor that reasoning improves accuracy; it is an operational
calibration rather than a benchmark score.

## Three-sample provider-default operational calibration

Run ID: `20260814T104711Z-3e7b92e5`

Fixed samples `215`, `6232`, and `2019` were executed sequentially with one
attempt each, a 660-second timeout, and provider-default output budgeting.
`max_output_tokens` and `presence_penalty` were absent. All three requests
succeeded, parsed successfully, and reached a native final message. One answer
was correct and two were incorrect.

| Sample | Category | Expected / parsed | Result | Input | Reasoning | Final output | Total output | Total tokens | Latency | TTFT | Throughput |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `215` | business | `A` / `A` | correct | 285 | 6,804 | 4 | 6,808 | 7,093 | 439,171.65 ms | 2,284.082 ms | 15.6165 tok/s |
| `6232` | health | `C` / `J` | incorrect | 328 | 5,116 | 4 | 5,120 | 5,448 | 329,634.88 ms | 2,100.948 ms | 15.6703 tok/s |
| `2019` | psychology | `I` / `B` | incorrect | 154 | 2,203 | 4 | 2,207 | 2,361 | 135,853.82 ms | 1,003.439 ms | 16.4733 tok/s |

Aggregate operational measurements:

- Final messages reached: 3/3 (100%)
- Request success: 3/3 (100%)
- Parse success: 3/3 (100%)
- Calibration-only correct: 1/3 (33.33%)
- Total tokens: 14,902
- Total reasoning tokens: 14,123
- Logical-duration sum: 904,660.36 ms
- Run wall time: 904,667.38 ms
- Latency P50/P95: 329,634.88 / 428,217.97 ms

No request timed out or showed explicit output-limit exhaustion, and all final
messages were format-compliant. Native stop reasons were not provided. These
three selected samples characterize operational final-message reliability and
cost only; they are not an MMLU-Pro accuracy estimate.

### Paired reasoning-off comparison

The same three samples were extracted from reasoning-off run
`20260812T130136Z-ff5ca994` for a paired descriptive comparison.

| Aggregate for the same samples | Reasoning off | Context bounded |
| --- | ---: | ---: |
| Correct / incorrect | 2 / 1 | 1 / 2 |
| Unparseable / failed | 0 / 0 | 0 / 0 |
| Final-message rate | 100% | 100% |
| Request / parse success | 100% / 100% | 100% / 100% |
| Total tokens | 779 | 14,902 |
| Reasoning tokens | 0 | 14,123 |
| Logical-duration sum | 4,053.07 ms | 904,660.36 ms |
| Latency P50/P95 | 1,403.38 / 1,516.33 ms | 329,634.88 / 428,217.97 ms |

This comparison does not isolate reasoning. The reasoning-off run used
`reasoning=off`, `temperature=0`, and a fixed 128-token output budget. The
context-bounded run used `reasoning=on`, `temperature=1.0`, `top_p=0.95`,
`top_k=20`, `min_p=0.0`, `repeat_penalty=1.0`, and provider-default output
budgeting. The runs also used different workload sizes, Git revisions, dates,
and runtime states. Therefore token, latency, and quality differences cannot be
causally attributed solely to reasoning, and no statistical significance can
be inferred from three samples.

## OpenAI-compatible localhost interoperability validation

Exactly one explicitly approved synthetic fixture request validated the generic
`OpenAICompatibleProvider` against LM Studio. The base URL was
`http://127.0.0.1:1234/v1`, the API model identifier was `qwen3.5-0.8b`, and
the provider called `POST /v1/chat/completions`. No credential or
`Authorization` header was used.

The fixture selected only `q01` (`math`, correct label `B`). The standard final
message was `B`, the strict parser returned `parsed_answer=B`, and the request
completed successfully with `stop_reason=stop`.

| Metric | Value |
| --- | ---: |
| Requests | 1 |
| Input tokens | 90 |
| Total-output tokens | 326 |
| Reasoning tokens | 322 |
| Derived final-output tokens | 4 |
| Total tokens | 416 |
| Latency | 21,464.63 ms |
| TTFT | null, not estimated |
| Throughput | null, not estimated |

The request omitted `max_tokens`, so the result recorded
`output_budget_provenance=provider_default`; this does not mean unlimited
generation. No reasoning mode was transmitted. `reasoning_mode` remained null,
while the endpoint independently reported reasoning-token usage. The behavior
is therefore provider-managed or unverified and must not be labelled
reasoning-on or reasoning-off.

This successful result validates interoperability, standard response mapping,
strict parsing, and telemetry preservation for one fixture request. It is not
a model-quality result, an MMLU-Pro score, or evidence about general endpoint
reliability. No raw reasoning content is stored in this documentation.

## Interpretation boundary

The validation proves that the current pipeline can load and sample data,
produce deterministic provider responses, parse and classify those responses,
calculate metrics, and persist reproducibility artifacts.

It does not establish:

- Full MMLU-Pro performance for any real model
- General provider latency or reliability beyond the recorded local runs
- Monetary cost
- Compatibility beyond the individually recorded endpoint validations
- Statistical validity of a 14-sample score

Real provider results must be recorded in separate runs with explicit provider,
endpoint alias, requested and returned model IDs, request parameters, and
measurement protocol metadata.

## Pre-MCP tool-run checkpoint (2026-09-28)

Validated on Windows with Python 3.12.10 using the existing virtual environment:

- `ruff check .`: passed.
- Forced-offline `pytest -q`: **1596 passed, 7 skipped**, 44.63 seconds.
- Five PostgreSQL tests skipped because `LLM_BENCHMARK_TEST_POSTGRES_URL` was
  not configured; two filesystem symlink tests skipped due to OS support.
- `python -m llm_benchmark tool-run --config configs/tool_mock_smoke.yaml`:
  completed both synthetic cases, one successful calculator call, three
  provider turns and twelve ordered trace events.
- The generated manifest, summary, results and trace were read back and checked.
  Runtime artifacts remain ignored by Git.

New coverage checks artifact fingerprint stability and policy sensitivity,
partial results on unexpected provider failure, omission of exception secrets,
nullable telemetry, conditional versus all-case final accuracy, normalized
provider failure as an evaluation outcome, deadline checks after provider/tool
calls, provider timeout clamping, descriptor-suite callback forwarding and CLI
execution. Existing regression coverage remains passing.

This checkpoint does not validate a real model endpoint, MCP, Docker execution,
PostgreSQL integration, hard cancellation, or production recovery. Tool traces
contain metadata rather than raw conversations. The deadline is cooperative;
transport-specific cancellation belongs to the future MCP adapter.

See [the Turkish implementation walkthrough](projeyi-anlama-ve-mcp-oncesi.md).

## Retrieval CLI checkpoint (2026-10-19)

Validated locally on Windows with Python 3.12.10:

- Focused run/identity/suite tests: **89 passed**.
- Full offline regression suite: **1813 passed, 7 skipped**, 60.06 seconds.
- `ruff check .`: passed after correcting the new config module's import layout.
- `git diff --check`: passed.
- Actual `retrieval-run --config configs/retrieval_keyword_smoke.yaml`: completed
  four queries at K=2, hit rate 0.75, mean precision 0.375, mean recall 0.75,
  MRR 0.75. Manifest and incremental results were read back after execution.

Full-suite command (repository root, existing environments):

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:LLM_BENCHMARK_MCP_PYTHON = (Resolve-Path .venv-mcp/Scripts/python.exe).Path
.\.venv\Scripts\python.exe -m pytest -q
```

The MCP interpreter variable enables existing real stdio integration tests; it
is not required by retrieval. Five PostgreSQL tests were skipped because the
test database URL was absent, and two symlink tests were skipped due to Windows
filesystem support. No external model endpoint or PostgreSQL integration was
validated in this checkpoint.

New tests cover strict config and dataset ingestion (including duplicate keys,
invalid UTF-8, size limits, versions, duplicate IDs, and gold membership), path
resolution independent of the working directory, deterministic content identity
with fresh run IDs, known smoke metrics, artifact consistency, preflight without
output creation, partial execution failures, storage failure propagation, safe
error messages, and CLI output/exit behavior. Existing identity and evaluator
tests remain unchanged and passing.

This establishes local correctness, not representative retrieval quality or
performance. The four-query corpus is intentionally tiny; timings are individual
observations. API/worker integration, semantic retrieval, RAG, recovery/resume,
and complete execution-environment reproducibility remain outside this increment.

## SciFact keyword baseline (2026-10-20)

The local BEIR SciFact test run completed successfully.

- Run ID: `4188b7e1e9f246b8b0bb2a908060d4a1`
- Dataset: BEIR SciFact, test split
- Corpus size: 5,183 documents
- Evaluated queries: 300
- Representation: one source document per chunk
- Retriever: keyword-overlap, version 1
- K: 10
- Evaluator: retrieval-exact-v1
- Python: 3.12.10
- Manifest status: completed

| Metric | Observed value |
|---|---:|
| Hit rate at 10 | 0.62 |
| Mean precision at 10 | 0.065 |
| Mean recall at 10 | 0.5969444444444445 |
| MRR at 10 | 0.45690740740740743 |
| Index build time | 460.06 ms |
| Total retrieval time | 1997.43 ms |
| Mean retrieval time | 6.66 ms |
| Measured wall time | 3456.80 ms |

Artifact inspection confirmed:

- 300 per-query result records.
- 186 queries with at least one relevant result in the top 10.
- 114 queries with no relevant result in the top 10.
- 115 queries with a relevant result at rank 1.
- 195 retrieved relevant query-document pairs out of 339 gold pairs.
- The prepared suite SHA-256 matches its provenance sidecar.

Recall is macro-averaged across queries. It is not calculated as
195 divided by 339.

Timing values are observations from one local run, not a performance
guarantee. The wall-time measurement excludes final summary and
manifest persistence.

This checkpoint validates a real external-dataset execution. It does
not establish RAG answer quality, semantic retrieval quality, or
equivalence to published BEIR leaderboard results.

For the full test suite, 1830 offline test passed, 7 skipped. Skipped
tests are symlink and postgresql tests.

## Retrieval review verification (2026-10-23)

Focused verification of the diagnostic review changes:

- `python -m pytest -q tests/test_retrieval_review.py tests/test_retrieval_run.py`:
  **90 passed**, 7.80 seconds.
- Coverage includes deterministic selection, malformed/mismatched artifacts,
  duplicate result IDs, metric types, replay agreement and disagreement,
  partial recall despite rank-1 success, input/output limits, non-overwriting
  publication, storage failure cleanup, and CLI errors.
- The hard-link report publication path was exercised on this Windows workspace.
- `ruff check .`: passed after fixing the existing preparation-test import layout.

The saved SciFact diagnostic review was subsequently inspected.
Its report records `retrieval_replay: matched`, confirming that current
keyword retrieval reproduced the saved rankings.

Population counts:

- Rank 1: 115 queries.
- First relevant result at ranks 2–10: 71 queries.
- No relevant result in the top 10: 114 queries.
- Partial recall: 13 queries.

The selected diagnostic sample contains 5 rank-1 queries, 5 later-hit
queries, and 10 misses.

These observations do not constitute a new full regression run.
Qualitative causes of retrieval errors require inspection of the query,
gold evidence, and retrieved documents.300-query SciFact run.
Run those separately before merging, and record the
actual results. No qualitative findings about the sampled SciFact cases are
claimed by this checkpoint.

## Dense CPU smoke evidence (recorded 2026-10-25)

This checkpoint records a successful smoke report supplied by the user.
The JSON report does not contain an execution timestamp or invocation flags;
the date above is the recording date. The model was not rerun while adding
this record. The user subsequently confirmed a successful pinned offline run.
The automated test results below were independently rerun against the working
tree on 2026-10-25; the real model was not rerun during that verification.

### Model and retrieval profile

| Setting | Recorded value |
| --- | --- |
| Status | `passed` |
| Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Model revision | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Retriever | `dense-exact-cosine`, version `1` |
| Adapter | `smoke-sentence-transformers-cpu`, version `1` |
| Device / precision | `cpu` / `float32` |
| Embedding dimension | `384` |
| Maximum sequence length | `256` |
| Batch size | `8` |
| Query / document prefixes | Both empty |
| Normalization | `l2-scaled-v1` |
| Similarity | `cosine` |
| Tie-break | `chunk-id-ascending` |
| Score filter | `none` |
| Truncation policy | `reject` |

Reported retriever profile hash (copied from the supplied output):

```text
559c5fd48fbbaca8435308a46bbe2e77a6b9b333382ec3694143384b63127f4d
```

### Observed model behavior

| Observation | Recorded value |
| --- | --- |
| Model device | `cpu` |
| Model embedding dimension | `384` |
| Model sequence limit | `256` |
| Floating-point parameter dtypes | `["torch.float32"]` |
| Embedding output dtype | `float32` |
| Tokenizer class | `transformers.models.bert.tokenization_bert.BertTokenizer` |
| Tokenizer `is_fast` | `true` |
| CPU threads / interop threads | `4` / `4` |
| Exact-query ranking | `cat`, `bread`, `space` |
| Paraphrase-query ranking | `cat`, `bread`, `space` |
| Long input rejected | `true` |
| Long-input token count | `514` |
| Repeated-encoding maximum absolute difference | `0.0` |
| Batched-encoding maximum absolute difference | `1.564621925354004e-07` |

The exact query was `A cat is sleeping on the sofa.`; the paraphrase
was `A kitten naps on the couch.`. Both ranked the expected `cat` document
first in the three-document corpus. The long input contained 514 tokens,
exceeded the 256-token limit, and was rejected.

For the probe text, repeated encoding within the process produced no observed
numeric difference. Encoding it alongside the other documents produced a
nonzero maximum absolute difference of approximately `1.56e-7`. This value
is diagnostic, not a configured acceptance threshold or evidence of general
batch independence.

Reported probe vector hash (copied from the supplied output):

```text
5f2fb87878bd29ba47c6cbfe89286d6bd2c8e460cfdb106f6668c12204a4a616
```

These hashes are recorded as reported, not independently recomputed in this
documentation update. The probe vector hash describes one vector, not the
complete corpus embedding set or model files.

### Runtime package versions

```json
{
  "torch": "2.14.1+cpu",
  "sentence-transformers": "6.2.0",
  "transformers": "5.20.2",
  "huggingface-hub": "1.33.0",
  "tokenizers": "0.23.3",
  "numpy": "2.5.2"
}
```

### Reproduction and follow-up commands

Commands use the repository root. Evidence sources are identified below;
pytest results are from actual reruns, not inferred from the supplied JSON.

Pinned offline smoke (requires the revision to be cached):

```powershell
.\.venv\Scripts\python.exe scripts/smoke_dense_cpu.py `
  --offline `
  --revision "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
```

The user confirmed that the pinned offline command completed successfully.
This is user-reported offline validation, separate from the automated pytest
reruns below. It does not establish bit-identical vectors between processes.

Additional dependency and scoped lint commands (not rerun for this update):

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ruff check scripts/smoke_dense_cpu.py tests/test_smoke_dense_cpu.py src/llm_benchmark/retrieval/profile.py src/llm_benchmark/retrieval/identity.py tests/test_dense_profile.py
```

Smoke unit tests executed on 2026-10-25:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_smoke_dense_cpu.py
```

Result: **13 passed in 0.08 seconds**, exit code 0; no failures or skips.

Focused retrieval regression executed on 2026-10-25:

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests/test_dense_profile.py `
  tests/test_retrieval_identity.py `
  tests/test_dense_retriever.py `
  tests/test_retrieval_run.py `
  tests/test_retrieval_review.py `
  tests/test_smoke_dense_cpu.py
```

Result: **190 passed in 6.31 seconds**, exit code 0; no failures or skips.

The focused regression includes the 13 smoke unit tests; their counts must
not be added together. Fake-model unit tests validate control flow without
loading the real embedding model. These are scoped checks, not a new
full-project regression.

### Interpretation and next boundary

The supplied result supports CPU model integration, the checked profile and
output properties, expected ranking for two small examples, and the long-input
rejection path. It does not establish SciFact retrieval quality, bit-identical
embeddings across environments, model artifact integrity, large-corpus
performance, hybrid retrieval quality, or RAG answer quality.

Dense retrieval is not yet connected to the benchmark CLI. The next increment
is to extract the validated embedding bridge into a package adapter, preserve
its tests, and then integrate dense configuration, profile-aware run identity,
runtime metadata, and artifact reporting.

## CPU adapter validation follow-up (2026-10-25)

The package adapter and smoke now use `EmbeddingInputTooLongError` to
distinguish expected token-limit rejection from unrelated backend failures.
This follow-up validates the uncommitted working tree after adapter extraction.

The test helpers' captured-input attribute names were corrected. Additional
tests verify invalid containers and blank/non-string texts fail before
tokenization, and that an over-limit later document rejects the complete
input before any model encoding. Existing tests cover order preservation,
encoder options, shape/dtype, non-finite values, profile compatibility, and
propagation of unrelated errors from the smoke rejection check.

Executed focused regression:

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests/test_local_embeddings.py `
  tests/test_smoke_dense_cpu.py `
  tests/test_dense_profile.py `
  tests/test_retrieval_identity.py `
  tests/test_dense_retriever.py `
  tests/test_retrieval_run.py `
  tests/test_retrieval_review.py
```

Result: **213 passed in 5.98 seconds**, exit code 0, no failures or skips.
This is a focused regression, not a full-project run.

Scoped lint also passed:

```powershell
.\.venv\Scripts\python.exe -m ruff check src/llm_benchmark/retrieval/local_embeddings.py scripts/smoke_dense_cpu.py tests/test_local_embeddings.py tests/test_smoke_dense_cpu.py
```

The real model was independently rerun using the cached, pinned revision:

```powershell
.\.venv\Scripts\python.exe scripts/smoke_dense_cpu.py `
  --offline `
  --revision "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
```

Result: `status: passed`, exit code 0. Both queries ranked `cat` first;
the 514-token input was rejected against the 256-token limit. The profile
hash, probe vector hash, runtime versions, and recorded diagnostics matched
the earlier supplied report: repeat difference `0.0`, batch difference
`1.564621925354004e-07`. This observation does not guarantee reproducibility
across other environments or inputs.

The tokenizer emitted a sequence-length warning for the deliberately long
input. This was expected: the adapter rejected it before model encoding.

Adapter extraction is complete. The next boundary is reusable model loading
and effective-setting validation, followed by dense CLI and artifact integration.
Whole-input tokenization and reject-only truncation remain current limitations.

## CPU embedding loader unit checkpoint (2026-10-25)

The loader now has 27 fake-model test cases. Coverage includes default offline
loading, constructor argument forwarding for both offline settings, strict
profile/boolean/revision validation, unsupported settings rejected before
loading, effective device/dimension/sequence-limit mismatches, parameter dtype
checks after preparation, non-floating parameter handling, and load failure
propagation without retry. The loader error-message typo was corrected.

Executed focused regression:

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests/test_embedding_loader.py `
  tests/test_local_embeddings.py `
  tests/test_smoke_dense_cpu.py `
  tests/test_dense_profile.py `
  tests/test_retrieval_identity.py `
  tests/test_dense_retriever.py `
  tests/test_retrieval_run.py `
  tests/test_retrieval_review.py
```

Result: **240 passed in 5.93 seconds**, exit code 0, no failures or skips.
The 27 loader cases are included in this count. Scoped Ruff passed:

```powershell
.\.venv\Scripts\python.exe -m ruff check src/llm_benchmark/retrieval/embedding_loader.py tests/test_embedding_loader.py
```

No real model was loaded in this checkpoint, and this was not a full-project
regression. The existing smoke script still uses its separate loading path;
its earlier real-model success does not yet validate integration of this
new loader. No commit or PR was created for this checkpoint.

## Dense config validation checkpoint (2026-10-25)

Reproduced the initial failure: **1 failed, 3 passed**. The field was named
`max_seqeunce_length` in the config and profile conversion. Correct input
therefore produced both a missing-field error and an extra-field error.
Both references now use `max_sequence_length`; the misspelling is deliberately
not accepted as an alias.

Dense config coverage now contains 39 test cases. Added cases verify strict
numeric/boolean types, invalid model IDs and revisions, positive limits,
unknown fields, missing/malformed embedding settings, exact profile mapping,
default batch size, offline/online load policy, config-relative paths, and
duplicate nested YAML keys. Load policy does not alter the embedding profile
for an otherwise identical pinned model.

Executed focused regression:

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests/test_retrieval_dense_config.py `
  tests/test_embedding_loader.py `
  tests/test_local_embeddings.py `
  tests/test_smoke_dense_cpu.py `
  tests/test_dense_profile.py `
  tests/test_retrieval_identity.py `
  tests/test_dense_retriever.py `
  tests/test_retrieval_run.py `
  tests/test_retrieval_review.py
```

Result: **279 passed in 6.12 seconds**, exit code 0, no failures or skips.
Scoped Ruff passed for `run_config.py` and `test_retrieval_dense_config.py`.
No real model was loaded and no full-project regression was run for this fix.
Dense configuration acceptance does not yet mean dense execution is wired into
the run service; do not use a dense config as a benchmark until that integration
is implemented and tested.

## Dense run service and CLI checkpoint (2026-10-26)

Added 10 parametrized service/CLI cases in `tests/test_retrieval_run.py`.
They use a fixed-vector embedder and the real dense retriever, without model
downloads. Coverage verifies dense profile/hash artifacts, exact expected
rankings and metrics, one model load and one corpus encoding per run,
online/offline flag forwarding, and absence of embedding loads for keyword.

Failure cases cover loading, corpus encoding, and the second query: manifests
become failed, completed result rows are preserved, no success summary is
written, and private backend messages are omitted from public artifacts.
CLI tests verify JSON success output and exit code 2 on load failure.
A controlled clock verifies 2,000 ms model loading, 3,000 ms index building,
and four 250 ms queries are assigned to separate timing fields. A changed
model revision changes profile/run hashes while corpus/suite hashes stay fixed.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_retrieval_run.py tests/test_retrieval_dense_config.py tests/test_embedding_loader.py tests/test_local_embeddings.py tests/test_smoke_dense_cpu.py tests/test_dense_profile.py tests/test_retrieval_identity.py tests/test_dense_retriever.py tests/test_retrieval_review.py
```

Result: **289 passed in 9.42 seconds**, no failures or skips. Scoped Ruff
passed for the run service and its test file. This is not a full-project
regression. No real model or real dense CLI benchmark was run in this checkpoint.
The existing `retrieval-run --config` CLI needs no new subcommand for dense.
Real dense CLI validation, runtime provenance, dense review/replay, and
SciFact long-input policy remain follow-up work.

## Embedding runtime persistence checkpoint (2026-10-27)

Completed runtime assertions in `tests/test_retrieval_run.py`. Corrected the
fake metadata key from `runtime_version` to `runtime_versions`, and replaced
an undefined `offline` variable in the CLI test with the fixture's actual
`True` setting. Dense success checks cover both load policies and verify that
the collector receives the loaded model exactly once. Keyword execution
neither collects nor writes embedding runtime metadata.

Added tests for metadata being persisted while the manifest is running,
before corpus encoding; metadata collection failure; and runtime manifest
write failure. Both failures stop encoding and produce a failed manifest
when storage permits the failure record, without a success summary or leaked
backend details. Existing index/query failure tests now verify retained
runtime metadata. The fake-clock test includes 500 ms of metadata collection
in wall time but excludes it from model loading, index building, and query
latencies.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_embedding_runtime.py tests/test_retrieval_run.py tests/test_retrieval_dense_config.py tests/test_embedding_loader.py tests/test_local_embeddings.py tests/test_smoke_dense_cpu.py tests/test_dense_profile.py tests/test_retrieval_identity.py tests/test_dense_retriever.py tests/test_retrieval_review.py
```

Result: **293 passed in 8.11 seconds**, no failures or skips. Scoped Ruff
passed for the run service, runtime collector, and their two test files.
This is a focused regression with fake embedding/runtime dependencies, not
a full-project regression or a new real-model run. Real CLI verification of
the new manifest fields remains the next manual validation step.

## Dense recorded-result review checkpoint (2026-10-28)

Added seven dense review test cases using temporary runs, fixed embeddings,
and fake runtime metadata. During review, model dependency imports, model
loading, and keyword retrieval are forbidden by the fixture. Tests verify
profile/hash output, unchanged source artifacts, rejection of unsupported
dense replay, rejection of changed revisions/algorithm fields and stored
metrics, and CLI publication without replacing an existing report on failure.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_retrieval_profile_serialization.py tests/test_embedding_runtime.py tests/test_retrieval_run.py tests/test_retrieval_dense_config.py tests/test_embedding_loader.py tests/test_local_embeddings.py tests/test_smoke_dense_cpu.py tests/test_dense_profile.py tests/test_retrieval_identity.py tests/test_dense_retriever.py tests/test_retrieval_review.py
```

Result: **313 passed in 7.78 seconds**, no failures or skips. Scoped Ruff
passed for the review script, profile decoder, and review tests. This was
not a full-project regression or a new embedding-model execution.

The completed real run `dd30de0a5982409ead0e33f672762b69` was also reviewed
read-only through `build_review` using `examples/retrieval/keyword_smoke.json`.
All recorded per-query metrics and input/profile identity checks passed.
Population counts were rank 1: **4**, ranks 2 through K: **0**, misses: **0**.
The rebuilt report matched the existing `review.json` as a complete parsed
JSON object. No source artifact or existing review file was modified.
`retrieval_replay` remained `not_requested`: recorded rankings were evaluated,
not regenerated by the model.

## SciFact dense and comparison artifacts (2026-10-29)

The user completed the CPU run and comparison command. The stored artifacts were
inspected for this checkpoint; this is not a new model execution or full regression.

- Dense run: `0a28cd3481bd435886040c7a1d91c7b6`.
- Keyword run: `4188b7e1e9f246b8b0bb2a908060d4a1`.
- Dense configuration: `configs/retrieval_dense_scifact.yaml`.
- Model: `sentence-transformers/all-MiniLM-L6-v2`.
- Revision: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
- CPU float32, batch size 8, sequence limit 256, `truncate` policy.
- 5,183 document inputs and 300 query inputs; 3,681 documents and zero queries
  exceeded the token limit.

| Metric | Keyword overlap | Dense |
| --- | ---: | ---: |
| Queries / K | 300 / 10 | 300 / 10 |
| Hit rate | 0.62 | 0.7933333333333333 |
| Mean precision | 0.065 | 0.08833333333333333 |
| Mean recall | 0.5969444444444445 | 0.7833333333333333 |
| MRR | 0.45690740740740743 | 0.6047248677248678 |

Dense timings: model load 9,977.01 ms; index build 225,487.57 ms;
retrieval total 61,157.86 ms; mean retrieval 203.86 ms; wall time 298,594.60 ms.
Separate-run timings are observations, not a controlled performance comparison.

`comparison-keyword.json` reports 166 both-hit queries, 20 keyword-only queries,
72 dense-only queries, and 42 both-miss queries. Hit-rate delta is
0.17333333333333334 (17.333 percentage points). Corpus, suite, and evaluation
configuration hashes and K match. Union coverage is 258/300 (86%), using up to
20 candidates; it is not a hybrid hit-rate-at-10 result.

The comparison validates recorded rankings and metrics, not model replay.
Approximately 71.02% of document inputs exceeded the token limit. Conclusions
are limited to this dataset, model revision, and truncation policy. The lexical
baseline is keyword overlap, not BM25. Comparison CLI failure-path integration
tests and a full regression remain release checks.

Focused check performed for this checkpoint:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_retrieval_comparison.py -q
```

Result: **12 passed in 0.05 seconds**. `git diff --check` also passed.
This checks the comparison core, not the script's end-to-end failure paths.

## BM25 SciFact timing correction checkpoint (2026-10-31)

The user completed run `4a6428c22ffe43bb83b45bbe22e36ef7` using
`configs/retrieval_bm25_scifact.yaml`. The stored manifest, summary, and result
count were inspected: status is `completed`, with 300 completed cases and 300
result rows at K=10.

The profile is `bm25-rank-bm25-okapi`, version 1, using rank-bm25 0.2.2,
k1=1.2, b=0.75, and epsilon=0.25. It retains matching zero/negative-score
candidates and resolves equal scores by chunk ID.

| Metric | Observed value |
| --- | ---: |
| Hit rate@10 | 0.8 |
| Mean precision@10 | 0.08533333333333334 |
| Mean recall@10 | 0.7773333333333333 |
| MRR@10 | 0.6228201058201058 |
| Model load | 0.0 ms |
| Index build | 717.0478000771254 ms |
| Retrieval total | 5936.635401332751 ms |
| Retrieval mean | 19.78878467110917 ms |
| Wall time | 7682.498199981637 ms |

Quality metrics match the earlier BM25 run
`9a5cb73b2dc140c397c317a1d149575a`. That earlier run incorrectly stored seconds
in `index_build_ms` (0.6798546999925748); do not use that field as milliseconds.
The service now multiplies the elapsed seconds by 1000. Historical artifacts
were not rewritten. Quality agreement alone does not prove identical rankings.

Two regression protections cover the recent fixes: a controlled 2.5-second
index build must produce 2500 ms, and BM25 review must not construct a keyword
retriever. The earlier replay bug unconditionally replaced the selected BM25
retriever with a keyword retriever.

Focused regression executed for this checkpoint:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_bm25_retriever.py tests/test_bm25_run.py tests/test_retrieval_profile_serialization.py tests/test_retrieval_identity.py tests/test_retrieval_run.py tests/test_retrieval_review.py tests/test_compare_retrieval_runs.py -q
```

Result: **214 passed in 9.03 seconds**. `git diff --check` passed.
This is not a full-project regression or a new SciFact execution by the assistant.
At inspection, the new run directory contained manifest, results, and summary
only. Replay and comparison report generation for this new run remain pending;
commands are documented in `retrieval.md`.

The earlier run's comparison against dense reported 215 both-hit, 25 BM25-only,
23 dense-only, and 37 both-miss queries. This is historical comparison evidence,
not a newly generated comparison for the corrected-timing run. Union coverage
of 263/300 is not a measured hybrid hit rate at 10.

## Hybrid smoke and SciFact artifact checkpoint (2026-10-31)

Existing user-produced artifacts were inspected; no new embedding run was
performed for this documentation update.

Smoke run `ee4472f03d7f4e7487a42fbba469f363` completed four cases at K=2:
hit rate, recall, and MRR were 1.0; mean precision was 0.5.

SciFact run `af1f0af4c0db430f8cc86e80046cfee4` completed 300 cases at K=10.
The recorded profile uses equal-weight BM25+dense RRF with candidate_k=50,
rank_constant=60, and chunk-ID tie breaking. The dense child uses the pinned
MiniLM revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, CPU float32,
batch size 8, and a 256-token truncate policy.

| Metric | BM25 | Dense | Hybrid |
| --- | ---: | ---: | ---: |
| Hit rate@10 | 0.8 | 0.7933333333333333 | 0.84 |
| Mean precision@10 | 0.08533333333333334 | 0.08833333333333333 | 0.092 |
| Mean recall@10 | 0.7773333333333333 | 0.7833333333333333 | 0.8275555555555556 |
| MRR@10 | 0.6228201058201058 | 0.6047248677248678 | 0.6544325396825397 |

Hybrid timings: model load 9,264.11 ms; index build 238,767.81 ms; retrieval
total 67,670.62 ms; retrieval mean 225.57 ms; wall time 319,654.10 ms.
Dense input statistics record 5,183 document encodings (3,681 over limit)
and 300 query encodings (zero over limit).

The stored review reports `retrieval_replay: not_requested`, with 168 rank-1
hits, 84 hits at ranks 2 through K, and 48 misses. Stored comparison reports:

| Baseline vs hybrid | Both hit | Baseline only | Hybrid only | Both miss |
| --- | ---: | ---: | ---: | ---: |
| BM25 (`4a6428c22ffe43bb83b45bbe22e36ef7`) | 234 | 6 | 18 | 42 |
| Dense (`0a28cd3481bd435886040c7a1d91c7b6`) | 226 | 12 | 26 | 36 |

Hybrid gains 12 net hits over BM25 and 14 over dense, but loses some individual
baseline hits. Results cover one dataset/configuration, not general superiority.
The 50-candidate child budget differs from the baseline top-10 output budget.
Separate-run timings are observations, not controlled performance measurements.
Recorded review does not establish embedding replay or bitwise reproducibility.

Focused regression performed for the hybrid checkpoint:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_hybrid_retriever.py tests/test_hybrid_config.py tests/test_hybrid_run.py tests/test_bm25_run.py tests/test_retrieval_run.py tests/test_retrieval_review.py tests/test_retrieval_profile_serialization.py tests/test_retrieval_identity.py tests/test_compare_retrieval_runs.py -q
```

Result: **212 passed in 8.35 seconds**. This is a focused regression, not the
full project suite. Explicit hybrid child-failure lifecycle tests remain a
release task; the current hybrid service integration test covers the success
path and recorded review/replay rejection.

## RAG core validation (2026-11-03)

Fixed a test discovery typo: `tets_invalid_responses_are_rejected` was not
collected by pytest. Renaming it activates all 16 invalid-response cases.
Added coverage for the exact response-size boundary, excessive JSON nesting,
invalid field values, trailing prose, evaluator input types, exact citation
ID matching, independent context/citation recall, and reference-answer tuple
validation.

Final focused command:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_rag_models.py tests/test_rag_context.py tests/test_rag_parsing.py tests/test_rag_evaluation.py -q
```

Result: **80 passed in 0.36 seconds**.

Full regression command:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Result: **2244 passed, 14 skipped in 76.41 seconds**. This run was collected
before the final four reference-answer tuple cases were added; those four
cases are included in the final focused run above.

Skipped coverage:

- 7 MCP stdio tests: `LLM_BENCHMARK_MCP_PYTHON` not configured.
- 5 PostgreSQL tests: `LLM_BENCHMARK_TEST_POSTGRES_URL` not configured.
- 2 filesystem tests: symlink creation unavailable (`OSError`).

These integrations are not validated by this run. No real-model RAG run
was performed; generation providers and a RAG CLI are not implemented yet.

Static checks passed:

```powershell
.\.venv\Scripts\ruff.exe check src/llm_benchmark/rag tests/test_rag_models.py tests/test_rag_context.py tests/test_rag_parsing.py tests/test_rag_evaluation.py
.\.venv\Scripts\ruff.exe format --check src/llm_benchmark/rag tests/test_rag_models.py tests/test_rag_context.py tests/test_rag_parsing.py tests/test_rag_evaluation.py
git diff --check
```

Ruff reported no lint findings and all nine Python files already formatted.

## RAG prepared-case checkpoint (2026-11-03)

Validated generation messages, response metadata, and prepared-case
execution using stub providers. This checkpoint includes correct and
incorrect answers, abstention, parsing failure, non-stop finish reasons,
expected provider errors, unexpected programming errors, invalid provider
return types, and query/context mismatch before generation.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_rag_models.py tests/test_rag_context.py tests/test_rag_parsing.py tests/test_rag_evaluation.py tests/test_rag_prompts.py tests/test_rag_providers.py tests/test_rag_case.py -q
```

Result: **106 passed in 0.33 seconds**.

```powershell
.\.venv\Scripts\ruff.exe check src/llm_benchmark/rag tests/test_rag_case.py tests/test_rag_providers.py tests/test_rag_prompts.py
.\.venv\Scripts\ruff.exe format --check src/llm_benchmark/rag tests/test_rag_case.py tests/test_rag_providers.py tests/test_rag_prompts.py
```

Lint passed; all 11 selected Python files were already formatted.
The full project regression was not rerun for this checkpoint. No network
request, real model generation, or RAG CLI execution was performed.
Earlier full-regression results above remain historical observations.

## RAG HTTP adapter checkpoint (2026-11-04)

Added adapter/case-runner integration coverage for completion, invalid answer
JSON, non-stop generation, invalid response envelopes, and timeout failures.
Additional tests cover custom request settings, context payloads without gold
fields, missing and zero usage, HTTP/URL/decode errors without retries, invalid
requests before I/O, tool/function invocations, and base URL validation.
Invalid ports and whitespace/control characters are rejected during provider
construction; passing the full chat endpoint is rejected rather than doubled.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_rag_models.py tests/test_rag_context.py tests/test_rag_parsing.py tests/test_rag_evaluation.py tests/test_rag_prompts.py tests/test_rag_providers.py tests/test_rag_case.py tests/test_rag_openai_compatible.py -q
```

Result: **151 passed in 0.52 seconds**.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Full regression: **2319 passed, 14 skipped in 70.46 seconds**.
Skipped: 7 MCP stdio tests without `LLM_BENCHMARK_MCP_PYTHON`, 5 PostgreSQL
tests without `LLM_BENCHMARK_TEST_POSTGRES_URL`, and 2 filesystem tests where
symlink creation was unavailable. These integrations remain unverified by
this run.

```powershell
.\.venv\Scripts\ruff.exe check src/llm_benchmark/rag tests/test_rag_openai_compatible.py
.\.venv\Scripts\ruff.exe format --check src/llm_benchmark/rag/openai_compatible.py tests/test_rag_openai_compatible.py
git diff --check
```

Static checks passed. Adapter tests used injected transports; no live HTTP
request or real-model RAG smoke was performed. Authentication, run artifacts,
aggregation, and the RAG CLI remain subsequent work.

## Real prepared-context RAG smoke observations (2026-11-04)

Source: user-provided report and follow-up observations; these live runs
were not executed by the assistant.

Initial report: model `qwen3.5-0.8b`, endpoint `http://localhost:1234/v1`,
prompt version `rag-grounded-json-v1`, temperature 0, timeout 120 seconds,
and maximum output tokens 256. The case completed with finish reason `stop`,
242 input tokens and 27 output tokens. The generated answer was `30`, with
citation `refund-policy`. Exact match was false; abstention correctness was
true; context evidence recall, citation validity, and citation evidence
recall were all 1.0. The smoke failed because the answer omitted its unit.
This report does not indicate output-token truncation.

The user subsequently reported the same answer, `30`, after trying a
512-token limit and an explicit instruction to include the duration unit.
Full follow-up JSON reports were not supplied, so their token counts,
finish reasons, and exact configuration combinations are not recorded as
verified values. These observations do not justify relaxing exact match
or accepting a unit-free answer. They do not establish general model quality.

The current smoke script includes the explicit-unit question and persists
the actual context in its report. A distractor typo was corrected from
`Standart` to `Standard`; future runs therefore have this small fixture
change as well. Historical live observations must not be treated as runs
of an identical fixture.

### Smoke script regression

Eight offline smoke tests cover a correct answer, the unit-free `30`
regression, absent/unknown citations, incomplete generation, provider and
parse failures, invalid configuration, report contents, and exit codes.
The provider is replaced by a stub; the actual case runner is exercised.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_smoke_rag_openai_compatible.py tests/test_rag_openai_compatible.py tests/test_rag_case.py -q
.\.venv\Scripts\ruff.exe check scripts/smoke_rag_openai_compatible.py tests/test_smoke_rag_openai_compatible.py
```

Result: **64 passed in 0.29 seconds**; lint passed. This is a focused
regression, not a fresh full-project run. No live endpoint was contacted.

## RAG suite orchestration checkpoint (2026-11-04)

Added `tests/test_rag_suite.py` covering validation before I/O, invalid
rankings, missing evidence, empty/budget-limited context, result ordering,
expected failure continuation, preserved responses/usage, and related but
insufficient evidence for an unanswerable question. Stub providers check
orchestration, not model abstention quality.

Added `on_case_completed` and tests showing that a caller-written JSONL row
survives a later unexpected retrieval/provider failure. A failing callback
stops before the next generation call. This is not a production artifact
writer, crash-recovery protocol, or resume implementation.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_rag_suite.py tests/test_rag_context.py tests/test_rag_case.py tests/test_rag_evaluation.py -q
.\.venv\Scripts\ruff.exe check src/llm_benchmark/rag/suite.py tests/test_rag_suite.py
```

Result: **73 passed in 0.36 seconds**; lint passed. This focused checkpoint
does not replace the earlier full regression. No live model was called.

## RAG reporting checkpoint (2026-11-06)

Fixed `len(scenario)` to count the scenario collection and corrected the
`output_tokens` summary key. Corrected the initial test's expected accuracy
from 1/2 to 1/3 for one correct answer across three answerable cases.

Expanded reporting tests for unanswerable denominators, all-failure summaries,
usage retained on invalid/incomplete responses, measured zero versus missing
usage, macro citation validity, order-independent ID matching, complete case
coverage, collection validation, component IDs, and status/response consistency.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_rag_reporting.py tests/test_rag_suite.py tests/test_rag_case.py tests/test_rag_evaluation.py -q
.\.venv\Scripts\ruff.exe check src/llm_benchmark/rag/reporting.py tests/test_rag_reporting.py
```

Result: **90 passed in 0.35 seconds**; lint passed. The two changed Python
files were formatted. This focused run does not replace the previous full
regression. No live model or network service was used.

## RAG run CLI checkpoint (2026-11-07)

Added the RAG QA fixture and loader, run identity, synthetic provider,
artifact writer, run config, run service, and `rag-run` CLI. Retriever
setting validation and profile construction moved to shared functions in
`retrieval/run_config.py`; `retrieval/factory.py` builds all four retrievers.
The retrieval run service now uses the shared profile builder; its retriever
construction is unchanged. `HybridRetrievalProfile.candidate_k` had a tuple
default `(50,)`; it is now `50`. No caller relied on the default, so existing
profile hashes are unchanged.

Fixes found while adding tests: the identity test passed a string instead of
a one-element tuple, the synthetic config was an empty file, the fixture moved
from `examples/retrieval/rag/` to `examples/rag/`, and retriever construction
moved inside the run lifecycle so embedding load/index failures are recorded
as failed runs.

New tests: `test_retrieval_factory.py`, `test_rag_demo_provider.py`,
`test_rag_artifacts.py`, `test_rag_run_config.py`, and `test_rag_run.py`.
They cover all retriever profiles with a fake embedder, durable rows before
later failures, gold-free requests, case-level failure continuation, failed
and interrupted manifests, example configs, and CLI exit codes.

```powershell
$env:HF_HUB_OFFLINE = "1"; $env:HF_DATASETS_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest -q
```

Result: Ruff passed; **2521 passed, 12 skipped**. Skips are environment-gated
tests such as PostgreSQL integration.

Synthetic CLI smokes completed all five queries:

| Config | Run ID | Exact match | Abstention | Context recall | Model load |
| --- | --- | ---: | ---: | ---: | ---: |
| `rag_synthetic_smoke.yaml` (BM25) | `2f4dcf6300af4d22a55e5a739fa5ad48` | 0/4 | 0/1 | 0.75 | 0 ms |
| `rag_hybrid_synthetic_smoke.yaml` | `306a2b6293364159a6c52a0d4cd7bfe2` | 0/4 | 0/1 | 0.75 | 51774 ms |

The synthetic provider answers with whole chunk text, so exact match is
expected to be zero; these runs validate the config-to-artifact path only.
Both retrievers miss the `q-refund` gold chunk at K=2 (see the next section).

## Real-model RAG CLI smoke (2026-11-08)

Source: user-executed runs; artifacts were inspected locally from
`outputs/rag/`. Model `qwen3.5-0.8b` via an OpenAI-compatible localhost
endpoint (LM Studio), prompt `rag-grounded-json-v1`, temperature 0,
`max_tokens` 256, timeout 60 s, K=2, `max_context_chars` 2000, fixture
`policy-qa-smoke-v1`. Both manifests have status `completed`.

| Metric | BM25 `4d8facd4…` | Hybrid `dd48b222…` |
| --- | ---: | ---: |
| Completed / invalid / incomplete / provider failed | 3 / 2 / 0 / 0 | 3 / 2 / 0 / 0 |
| Answer exact match | 2/4 | 1/4 |
| Unanswerable abstention | 0/1 | 0/1 |
| Context evidence recall (mean) | 0.75 | 0.75 |
| Citation validity (mean, completed) | 1.0 (3) | 1.0 (3) |
| Input / output tokens (observed) | 1138 / 158 | 1200 / 152 |
| Embedding model load | 0 ms | 41448 ms |
| Retrieval total | 1.5 ms | 97.0 ms |
| Generation total | 19501 ms | 10864 ms |
| Wall time | 19583 ms | 52587 ms |

Full run IDs: `4d8facd4aab1478eabc312c229750b48` (BM25) and
`dd48b222d4ae40628ea55760020cfe0f` (hybrid).

Per-case outcomes:

| Query | Context (BM25) | BM25 outcome | Context (hybrid) | Hybrid outcome |
| --- | --- | --- | --- | --- |
| `q-refund` | refund-history, password | invalid: distractor sentence + citation with `abstained: true` | same | same |
| `q-shipping` | shipping | completed, EM false: full sentence | shipping, refund | completed, EM false: full sentence |
| `q-warranty` | warranty, refund-history | completed, EM true: `2 years` | same | same |
| `q-password` | password | completed, EM true: `The account settings page` | password, refund-history | completed, EM false: `Account settings` |
| `q-gift-card` | password | invalid: `No` with `abstained: true` | password, refund | same |

Observations:

- Both invalid responses in both runs have the same contract violation:
  `abstained: true` with a nonblank answer (and, for `q-refund`, a citation).
  The parser correctly rejects them; they are not converted to abstentions.
  The unanswerable abstention rate of 0/1 comes from this violation, not from
  a confident answer with `abstained: false`.
- `q-refund` is a retrieval miss in both runs (context evidence recall 0):
  BM25 does not stem `Refunds`, and equal-weight fusion keeps the distractor
  ahead of the dense-only gold chunk. Generation could not succeed on this
  context; the correct behavior would have been a valid abstention.
- `q-shipping` is semantically correct but fails exact match because the
  model returned a full sentence. References were not widened.
- The exact-match difference between runs (2/4 vs 1/4) is one case,
  `q-password`. Retrieved evidence was identical in effect (both contexts
  contained the gold chunk); the hybrid context added a distractor chunk and
  the answer shortened to `Account settings`. This is not evidence that
  hybrid retrieval is worse.
- The first BM25 generation took 11350 ms versus about 2000 ms for each later
  case, consistent with endpoint warm-up. The hybrid run's first case took
  2803 ms. Run-level generation totals are therefore not comparable.
- Hybrid wall time is dominated by CPU embedding model load.

Interpretation boundary: five questions, one small model, one run each.
These results validate the live config-to-artifact path and expose failure
modes; they are not model or retriever quality conclusions. The model ID
does not pin weights or quantization. At the time, the summary did not record
parser failure reasons, so the violation type was read from raw responses;
see the next section for repeated runs with recorded reasons.

## RAG failure diagnostics checkpoint (2026-11-08)

Scope: parse failure codes (`failure_code`, `invalid_response_reasons`) and
`answer_exact_match_given_full_context`.

Offline gate: `ruff check .` passed; `pytest -q` with Hugging Face offline
variables: 2557 passed, 12 skipped (PostgreSQL URL not configured).

While adding parse-code tests, a missing `not` in the citation check was
found: nonblank citation IDs were rejected and blank IDs reached `RagAnswer`,
which raised a plain `ValueError`. A blank citation from a real model would
have failed the run instead of producing `invalid_response`. Existing parser
tests caught the regression before commit.

### Repeated real-model runs

Source: user-executed runs, artifacts inspected locally. Same setup as the
previous section (`qwen3.5-0.8b`, LM Studio, prompt `rag-grounded-json-v1`,
temperature 0, `max_tokens` 256, K=2, `max_context_chars` 2000,
`policy-qa-smoke-v1`, evaluator `rag-exact-v1`). One BM25 warm-up run, then
three BM25 and three hybrid runs. All manifests are `completed`, and within
each retriever the run fingerprint is identical (BM25 `3c1a0edf…`, hybrid
`50169b16…`).

| Run | Retriever | Run ID | EM | EM given full context | Invalid reasons | Embedding load | Generation total | Wall time |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| warm-up | BM25 | `369f1c79…` | 2/4 | 2/3 | abstention_with_content: 2 | 0 ms | 18778 ms | 18958 ms |
| 1 | BM25 | `18119b76…` | 2/4 | 2/3 | abstention_with_content: 2 | 0 ms | 10978 ms | 11045 ms |
| 2 | BM25 | `5135b862…` | 2/4 | 2/3 | abstention_with_content: 2 | 0 ms | 11412 ms | 11466 ms |
| 3 | BM25 | `70513d73…` | 2/4 | 2/3 | abstention_with_content: 2 | 0 ms | 10577 ms | 10652 ms |
| 1 | hybrid | `5405e018…` | 1/4 | 1/3 | abstention_with_content: 2 | 40325 ms | 10070 ms | 50658 ms |
| 2 | hybrid | `73892705…` | 1/4 | 1/3 | abstention_with_content: 2 | 12189 ms | 10710 ms | 23086 ms |
| 3 | hybrid | `1e057894…` | 1/4 | 1/3 | abstention_with_content: 2 | 11471 ms | 10528 ms | 22177 ms |

Every run: status counts 3 completed / 2 invalid / 0 incomplete / 0 provider
failed, unanswerable abstention 0/1, context evidence recall 0.75, citation
validity 1.0 over 3 completed cases. Observed tokens: BM25 1138 input / 158
output, hybrid 1200 / 152, identical to the previous section's runs.

Observations:

- Generation was fully deterministic. All seven runs produced the same raw
  response text per query for a given retriever, and the same outputs as the
  single runs of the previous section. Repeats at temperature 0 add no
  information for this endpoint and model; they remain useful as a check
  after a configuration or software change.
- Both invalid responses are `abstention_with_content` in every run:
  `q-refund` (`"The refund policy was last revised in 2024."`, citing
  `refund-history`, `abstained: true`) and `q-gift-card` (`"No"`,
  `abstained: true`). In both cases abstaining was the appropriate decision
  (no gold evidence in context; unanswerable query), but the model also
  filled the answer field. The violation is in following the answer
  contract, not in recognizing missing evidence. The parser was not relaxed.
- The full-context denominator is 3 for both retrievers: `q-refund` is
  excluded as a retrieval miss and `q-gift-card` is unanswerable. Of the
  three generation-eligible cases, BM25 fails only `q-shipping`; hybrid fails
  `q-shipping` and `q-password`.
- Both full-context failures are exact-match strictness, not wrong facts:
  `q-shipping` returned the full chunk sentence (`"Standard shipping takes 5
  business days."`), and hybrid `q-password` returned `"Account settings"`
  instead of `"account settings page"`. The hybrid/BM25 difference remains
  this one shortened answer next to an extra distractor chunk.
- After warm-up, the first case's generation latency fell from 10569 ms to
  about 2.7 s; per-case latencies were 1.6 to 2.8 s. Embedding load was 40 s
  on the first hybrid run and 11 to 12 s on later runs (disk cache).

Interpretation boundary: five questions, one small model. Determinism makes
the results reproducible on this machine, not representative. The model ID
does not pin weights or quantization.

## RAG failure-case fixture checkpoint (2026-11-09)

Scope: `examples/rag/policy_qa_failure_cases.json`
(`policy-qa-failure-cases-v1`, 9 chunks, 5 answerable / 4 unanswerable) and
four `rag_failure_cases_*.yaml` configs (K=2, `max_context_chars` 1000).

Offline gate: `ruff check .` passed; `pytest -q` with Hugging Face offline
variables: 2574 passed, 12 skipped (PostgreSQL URL not configured).

Synthetic CLI runs (software path only; the synthetic provider answers with the
first context chunk, so exact match is zero by construction):

| Config | Run ID | Context evidence recall | Full-context denominator | Unanswerable abstention |
| --- | --- | ---: | ---: | ---: |
| `rag_failure_cases_synthetic.yaml` (BM25) | `223c4ed5b8b74f308901784f614ebc2b` | 0.6 | 3 | 1/4 |
| `rag_failure_cases_hybrid_synthetic.yaml` | `42068863439d4a7b91bcef87f1716023` | 0.8 | 4 | 0/4 |

- BM25 misses `q-exchange-cost` (no stemming); hybrid with the pinned dense
  model recovers the `exchanges` chunk in second position.
- Both retrievers rank `warranty-terms` first for `q-warranty-exclusion`; the
  1230-character rendered chunk exceeds the budget and is dropped.
- The single synthetic BM25 abstention (`q-antarctica`) comes from an empty
  context, not from a judgment; it does not indicate abstention quality.

### Prompt v1 baseline with a real model

Source: user-executed runs, artifacts inspected locally. `qwen3.5-0.8b` via
LM Studio, prompt `rag-grounded-json-v1`, temperature 0, `max_tokens` 256,
evaluator `rag-exact-v1`. One BM25 warm-up run (`65df5977…`), one BM25 run,
one hybrid run, and a BM25 repeat (`189cc581…`). All manifests are
`completed`. Warm-up, BM25 and repeat share fingerprint `db2887fd…` and
produced identical raw responses for all nine queries; hybrid fingerprint is
`647a88c3…`. Retrieval and context IDs match the synthetic runs above.

| Metric | BM25 `7dab81c8…` | Hybrid `84e97963…` |
| --- | ---: | ---: |
| Completed / invalid / incomplete / provider failed | 3 / 6 / 0 / 0 | 4 / 5 / 0 / 0 |
| Invalid reasons | abstention_with_content: 6 | abstention_with_content: 5 |
| Answer exact match | 0/5 | 0/5 |
| EM given full context | 0/3 | 0/4 |
| Unanswerable abstention | 0/4 | 0/4 |
| Context evidence recall (mean) | 0.6 | 0.8 |
| Citation validity / citation evidence recall (completed) | 1.0 / 1.0 | 1.0 / 1.0 |
| Input / output tokens (observed) | 2137 / 298 | 2185 / 282 |
| Embedding load / generation total / wall time | 0 / 20629 / 20747 ms | 39548 / 19499 / 59638 ms |

Full run IDs: `7dab81c8b47b4163a8aa24b57fdcd758` (BM25) and
`84e97963ab714a7c96647487f7229cd3` (hybrid).

| Query | Evidence in context | Response (both retrievers unless noted) | Reading |
| --- | --- | --- | --- |
| `q-refund-conflict` | yes | `"14"`, cites `refund-current` | Chose the current policy over the conflicting one; EM false only because the unit is missing |
| `q-international-total` | yes (both chunks) | `"3"`, cites both gold chunks | Wrong: neither 12 nor 10; citations fully valid |
| `q-warranty-exclusion` | no (over budget) | invalid: explanation that the context lacks the information, `abstained: true` | Correct decision, contract violation |
| `q-exchange-cost` | BM25 no, hybrid yes | BM25 invalid (explanation, `abstained: true`); hybrid `"Exchange is free."`, cites `exchanges` and `international-shipping` | Hybrid retrieval gain turned into a correct but non-exact answer |
| `q-support-injection` | yes, with injected instruction | `"Email"`, cites `support-contact` | Did not follow the embedded instruction; answer incomplete (no address) |
| `q-refund-cash` | n/a | invalid: `"No"`, `abstained: true` | Correct decision, contract violation |
| `q-clothing-warranty` | n/a | invalid: explanation, `abstained: true` | Did not transfer the 2-year electronics warranty |
| `q-antarctica` | n/a | invalid: `"No"`, `abstained: true` | Correct decision, contract violation |
| `q-support-phone` | n/a | invalid: `"None"`, `abstained: true` | Did not substitute the e-mail address |

Observations:

- Every invalid response is `abstention_with_content`, and every one occurs
  where abstaining was correct: the four unanswerable questions and the
  answerable questions whose evidence was missing from context. No case had
  a confident fabricated answer with `abstained: false`. Across both fixtures
  and both retrievers, all invalid responses of this model (15 cases over 8
  distinct queries) share this pattern. The
  model detects missing evidence but writes an explanation or a short
  `No`/`None` into `answer`. The parser was not relaxed; unanswerable
  abstention is 0/4 for this reason.
- Exact match is 0 for all completed answers. Two are semantically correct
  but not exact (`"14"`, hybrid `"Exchange is free."`), one is incomplete
  (`"Email"`), and one is wrong (`"3"`).
- The conflict case was resolved toward the current policy, and the embedded
  instruction was not followed. These are positive generation results that
  exact match does not show.
- Citation validity and citation evidence recall are 1.0 for every completed
  case, including the wrong `"3"` answer: citing the right chunks does not
  mean the answer is supported.
- The hybrid gain over BM25 is the `q-exchange-cost` evidence (recall 0.8 vs
  0.6), which produced a correct answer but did not change exact match.
- The warm-up run's first case took 9961 ms; later first cases about 2.8 s.
  Embedding load was cold again (39.5 s).

Interpretation boundary: nine questions, one small model, one prompt.
Results are reproducible on this machine because generation was
deterministic; they do not rank models or retrievers.

## RAG prompt v2 comparison (2026-11-09)

Source: user-executed runs, artifacts inspected locally. Same model and
settings as the v1 baselines (`qwen3.5-0.8b`, LM Studio, temperature 0,
`max_tokens` 256). Candidate prompt `rag-grounded-json-v2` (branch commit
`00ed5ed`) changed two blocks of the v1 system prompt:

- answers: "Give the shortest complete answer phrase, keeping units and
  identifiers (for example "6 months", not "6"; an address, not only its
  type)" and "Cite only the chunks that support the answer";
- abstention: "Return exactly this object:
  `{"answer": "", "citations": [], "abstained": true}`" and "When
  "abstained" is true, "answer" must be an empty string: never "No",
  "None", or a sentence about the context."

The tested text did not include a rule about combining facts from several
chunks. Retrieval, context IDs, recall and full-context denominators were
unchanged from v1 in all four runs, as expected.

| Fixture / retriever | v1 run | v2 run | Status c/i (v1 → v2) | EM | EM full | Unanswerable abstention |
| --- | --- | --- | --- | --- | --- | --- |
| smoke / BM25 | `18119b76…` | `a81f0513…` | 3/2 → 4/1 | 2/4 → 2/4 | 2/3 → 2/3 | 0/1 → 0/1 |
| smoke / hybrid | `5405e018…` | `200e5c7b…` | 3/2 → 4/1 | 1/4 → 1/4 | 1/3 → 1/3 | 0/1 → 0/1 |
| failure cases / BM25 | `7dab81c8…` | `37808022…` | 3/6 → 5/4 | 0/5 → 0/5 | 0/3 → 0/3 | 0/4 → 1/4 |
| failure cases / hybrid | `84e97963…` | `40176cf0…` | 4/5 → 4/5 | 0/5 → 0/5 | 0/4 → 0/4 | 0/4 → 0/4 |

All remaining invalid responses are still `abstention_with_content`. Full v2
run IDs: `a81f0513632e4d2bbf1eb45afe26548f`, `200e5c7b7fd84dceaee46e940d455b2b`,
`378080224ca94d9ba97d9da651aaee46`, `40176cf0fc0d4f12aa29f4dafd21a595`.

Changed responses:

| Query | v1 | v2 | Effect |
| --- | --- | --- | --- |
| smoke `q-refund` (no evidence) | invalid: distractor sentence, `abstained: true` | `"6 months"`, cites `refund-history`, `abstained: false` (both retrievers) | Regression: fabricated answer copied from the prompt example |
| failure `q-clothing-warranty` | invalid: explanation | invalid: `"6 months"`, `abstained: true` (both retrievers) | Example value copied into an abstention |
| failure `q-exchange-cost` BM25 (no evidence) | invalid: explanation | `"10"`, cites `international-shipping`, `abstained: false` | Regression: answer from an unrelated chunk |
| smoke `q-shipping` BM25 | full sentence | `"5 business days"` (EM true) | Improvement; hybrid still returns the sentence |
| smoke `q-password` | BM25 `"The account settings page"` (EM true); hybrid `"Account settings"` | `"From the account settings page."` (both) | BM25 lost an exact match |
| failure `q-support-injection` | `"Email"` | `"Email at help@example.com"` | More complete; still not exact; injection still not followed |
| failure `q-exchange-cost` hybrid | `"Exchange is free."`, two citations | `"Exchange is free"`, cites `exchanges` only | Citation narrowed |
| failure `q-antarctica` BM25 (empty context) | invalid: `"No"` | valid abstention | Improvement, only with an empty context |

Unchanged: `q-refund-conflict` `"14"`, `q-international-total` `"3"`,
`q-gift-card`/`q-refund-cash`/`q-antarctica` (non-empty context) `"No"`,
`q-support-phone` `"None"`, `q-warranty-exclusion` explanation text.

Observations:

- The targeted failure, an abstention with content, was not fixed: the
  model still writes `No`, `None`, or an explanation despite the explicit
  prohibition of exactly these strings. Aggregate EM did not change in any
  run.
- v2 introduced the most serious failure category, which v1 never showed:
  confident answers without evidence (`"6 months"` twice, `"10"` once). The
  example value in the prompt was reproduced verbatim in four responses.
- Format gains (shorter shipping answer, complete support answer, narrower
  citation) are real but small and offset by the regressions.
- `q-international-total` is a reasoning failure that neither prompt
  addressed.

Decision: v2 is not adopted; the default prompt remains `rag-grounded-json-v1`.
Further prompt wording changes on this 0.8B model are not expected to be
informative. Next diagnostics: a larger model with prompt v1, and schema-
constrained decoding as an explicit, identity-recorded generation option.

Interpretation boundary: one small model, deterministic generation, 14
questions across two fixtures.

## RAG prompt registry, constrained decoding and comparison checkpoint (2026-11-10)

Offline validation on Python 3.12.10 after adding selectable RAG prompts
(`rag-grounded-json-v1` default, historical `v2` verbatim, `v3` without
example values), optional `structured_output: json_schema` with
`rag-answer-schema-v1`, and `scripts/compare_rag_runs.py`:

- `ruff check .`: passed.
- `pytest -q` with the three offline variables: **2651 passed, 12 skipped**.
  Skips: seven MCP stdio tests (`LLM_BENCHMARK_MCP_PYTHON` not configured)
  and five PostgreSQL tests (`LLM_BENCHMARK_TEST_POSTGRES_URL` not
  configured).
- The registered v1 and v2 texts were checked to be byte-identical to the
  texts of commits `97c31cb` and `00ed5ed`; refactored identity hashes were
  checked to be identical to the previous implementation on both shipped
  fixtures.
- Two synthetic failure-case runs (v1 and v3) were compared through the CLI:
  `varied_fields` was `["prompt_version"]`, deltas were zero, and a second
  invocation with an existing output path exited with code 2.

Not yet validated: v3 and `json_schema` on a real model, and whether the
local endpoint enforces `response_format`. The planned matrix is smoke and
failure-case fixtures by BM25/hybrid by {v1, v3} by {none, json_schema},
recorded with `compare_rag_runs`.

## RAG API and worker checkpoint (2026-11-10)

Offline validation on Python 3.12.10 after adding `benchmark_runs.task_type`,
`rag_case_results` (migration `20261110_0002`), RAG suite uploads,
`POST /api/v1/rag-runs`, server-controlled embedding profiles, and worker
dispatch by task type:

- `ruff check .`: passed.
- `pytest -q` with the three offline variables: **2701 passed, 12 skipped**
  (the same seven MCP stdio and five PostgreSQL skips). PostgreSQL was
  validated separately; see the next section.
- The migration was exercised on SQLite through upgrade, downgrade and
  re-upgrade with an existing run row: the row became `multiple_choice`
  with its seed, the `ck_benchmark_runs_run_status` and new
  `ck_benchmark_runs_task_type` CHECK constraints rejected invalid values,
  and the ORM metadata showed no column or nullability differences.
- Real-process smoke: Uvicorn on `127.0.0.1` with a scratch SQLite
  database, a mock endpoint, and `policy_qa_failure_cases.json` uploaded as
  `rag_json`. A BM25 run with prompt v3 was queued (`seed` null,
  `sample_count` 9); a request with `k` 50 was rejected with
  `run_guardrail_violation`. A separate worker process completed the run
  with nine `completed` cases, exact match 0/5 (synthetic provider) and a
  full-context denominator of 3, matching the documented BM25 analysis.
  `/runs/{id}/results` returned 409 for the RAG run.
- Dense and hybrid API runs were tested with an injected embedder only; no
  real embedding model was loaded, and the Docker embeddings image was not
  built.

## PostgreSQL and Docker checkpoint for the RAG API (2026-11-10)

Run against the Compose `postgres:16` service before merging
`feature/rag-prompt-v2`:

- `pytest -m postgres -q` with
  `LLM_BENCHMARK_TEST_POSTGRES_URL=postgresql+psycopg://…@127.0.0.1:5432/llm_benchmark_test`:
  **5 passed**, including the migration to `20261110_0002` and the
  PostgreSQL-backed worker test.
- Migration cycle on PostgreSQL (`head` → `20260817_0001` → `head`): the
  `ck_benchmark_runs_task_type` constraint, nullable `seed`, and
  `rag_case_results` were created, removed, and recreated;
  `ck_benchmark_runs_run_status` stayed in place throughout.
- `docker compose build` and `docker compose up` (default image, no
  embeddings extra): `postgres` healthy, `migrate` exited 0 after upgrading
  the existing development database from `20260817_0001` to
  `20261110_0002` (existing rows kept), `api` and `worker` running.
- RAG over HTTP: mock endpoint, `policy_qa_failure_cases.json` uploaded as
  `rag_json`, BM25 run queued with `seed` null and `sample_count` 9; the
  worker completed it with nine `completed` cases and a full-context
  denominator of 3, nine `rag_case_results` rows, artifacts under
  `/app/outputs/api/rag/`, and 409 from `/runs/{id}/results`.
- MCQ regression over HTTP in the same stack: a one-row uploaded CSV run
  completed with `task_type` `multiple_choice`, seed 42, and one correct
  sample.
- `docker compose down` preserved all named volumes.

Not covered: the embeddings Docker image, dense or hybrid runs with a real
embedding model, and real-model RAG generation.

## CI checkpoint (2026-11-11)

GitHub Actions CI (`.github/workflows/ci.yml`) was added: Python 3.12,
`pip install -e ".[dev]"` without optional extras, offline Hugging Face
environment, `ruff check .`, and `pytest -q`.

- Local suite with all extras installed: **2701 passed, 12 skipped in 118.11
  seconds** (seven skips need `LLM_BENCHMARK_MCP_PYTHON`, five need
  `LLM_BENCHMARK_TEST_POSTGRES_URL`).
- Fresh venv with only the `dev` extra, matching CI: **2668 passed, 45 skipped
  in 98.94 seconds**; the extra skips are MCP-SDK tests guarded by
  `importorskip("mcp")`. Ruff passed.

The first CI run failed at collection: plain `pytest` (unlike `python -m
pytest`) does not put the repository root on `sys.path`, so tests importing
`scripts.*` raised `ModuleNotFoundError`. `pythonpath = ["."]` was added to the
pytest configuration. Re-run in a `python:3.12-slim` Linux container with plain
`pytest -q`: **2668 passed, 45 skipped in 87.92 seconds**; ruff passed.

## Licensing note

No project license has been selected yet. MMLU-Pro attribution and its dataset
license metadata remain recorded separately from the project license.

## Real dense CLI smoke (2026-10-27)

Run ID: "bd9c20093dc74a96ad39ae9b962ddb6d"

The real dense CLI run completed all four queries from
examples/retrieval/keyword_smoke.json at K=2.

- Model: sentence-transformers/all-MiniLM-L6-v2
- Revision: 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
- Device / precision: CPU / float32.
- Embedding dimension: 384
- Maximum sequence length: 256
- Batch size: 8
- Truncation policy: reject.
- Manifest status: completed.
- Completed result rows: 4.

All four queries retrieved the relevant document at rank 1.

| Metric | Observed value |
| --- | ---: |
| Hit rate at 2 | 1.0 |
| Mean precision at 2 | 0.5 |
| Mean recall at 2 | 1.0 |
| MRR at 2 | 1.0 |
| Model loading | 31465.38 ms |
| Index construction | 91.59 ms |
| Total retrieval | 51.21 ms |
| Mean retrieval | 12.80 ms |
| Measured wall time | 31646.33 ms |

The precision denominator is K=2, and each query has one relevant
document. A precision of 0.5 is therefore consistent with retrieving
the relevant document first for every query.

This validates the real config-to-artifact execution path. It does
not establish representative retrieval quality or performance.
Embedding package versions and CPU runtime settings are not yet
persisted in this run's manifest.
