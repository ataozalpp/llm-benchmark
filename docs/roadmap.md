# Roadmap and Git workflow

This is the repository copy of the working plan. It tracks which parts of the
long-term "LLM evaluation platform" goal are implemented, the order of the
remaining steps, and the branch/PR rules every step follows.

Scope (narrowed 2026-12-09): the project finishes by **showing harness
evaluation through a quality results UI** and releasing `v1.0.0`. Production
hardening (the former S3), agentic RAG and the corpus/chunking redesign move to
[Future work](#future-work) with their reasons.

Levels:

- **S1 — MCQ backend.** Done.
- **S2 — Harness evaluation + results UI.** Current and final target, released
  as `v1.0.0` (the separate `v0.3.0` milestone is dropped).
- **S3 — Production-oriented.** Not scheduled; see [Future work](#future-work).

Releases so far: `v0.2.0` (RAG evaluation through the API and worker).

## Phase status

| Phase | Status | Evidence / gap |
|---|---|---|
| 0 Baseline | Done | Offline suite, PostgreSQL and Docker smoke recorded in [Validation](validation.md) |
| 1 Task adapter | Done | `task_adapters.py` (`MultipleChoiceTaskAdapter`) |
| 2 Execution trace | Done (step 2.1) | Shared trace schema v2 in `trace.py` with event-specific, family-bound payloads; MCQ, RAG and tool runs write it; RAG/tool stream through `JsonlTraceRecorder` with terminal `trace_status`; tool `loop_latency_ms` and artifact schema 3; golden traces and field-driven redaction tests ([Validation](validation.md#unified-trace-checkpoint-2026-11-28)). Trace API is step 2 (`feature/api-for-ui`); traces stay out of the DB |
| 3 Tool runtime | Done | `tool_use/runtime.py`, `builtin_tools.py` |
| 4 Tool-call normalization | Done | `tool_use/calling.py`, `generate_tool_turn()` |
| 5 Bounded loop | Done | `tool_use/loop.py` |
| 6 Tool/trajectory evaluation | Done | `tool_use/evaluation.py`: `tool_necessity`, multiple accepted trajectories, single-label error taxonomy, explicit denominators (`tool-trajectory-v1`); real-model smoke in [Validation](validation.md#real-model-trajectory-smoke-2026-11-26) |
| 7 MCP client | Done | `mcp_integration/` (stdio, separate venv); CLI only, stays disabled over the API |
| 8 Retrieval | Done for scope | keyword/BM25/dense/hybrid + SciFact; chunking policy and span-based gold moved to future work |
| 9 RAG generation | In progress (step 1) | Deterministic metrics, prompt registry, constrained decoding; `scenario_type` and per-type summary in `feature/rag-scenarios-lite`; no judge (future work) |
| 10 Agentic RAG | Deferred | Future work |
| 11 DB extension | Done (step 2) | `task_type` (`multiple_choice`, `rag`, `tool_use`), `rag_case_results`, `tool_case_results` (migration `20261212_0004`) |
| 12 Run API | Done (step 2) | MCQ, RAG and `tool_use` runs (built-in toolset, MCP rejected over the API); `agentic_rag` deferred |
| 13 Worker reliability | Deferred | Future work (S3) |
| 14 Security | Deferred | Future work (S3); UI is local-only: API and UI bound to `127.0.0.1`, CORS limited to the local UI origin |
| 15 vLLM | Deferred | Future work (S3) |
| 16 Comparison API | Done (step 2) | `GET /api/v1/runs/compare` for MCQ, RAG and tool-use runs: comparability with reasons, varied fields (RAG `k`/`max_context_chars` included), separate metric pairs, breakdown, paired cases; see [Run comparison](architecture.md#run-comparison) |
| 17 Results UI | In progress (step 3) | UI-1 scaffold in `feature/ui-scaffold`: app shell, generated API client, frontend CI job with an OpenAPI drift check; screens in UI-2 to UI-5 |
| 18 Release | Planned (step 4) | `release/v1.0.0` |

## Workflow

- **Roles.** Claude writes code, runs tests, commits, and pushes (announcing
  the push). The maintainer opens the PR on GitHub web and squash-merges it.
  After each push Claude provides the compare link
  (`https://github.com/ataozalpp/llm-benchmark/compare/main...<branch>?expand=1`),
  a PR title, and a description containing the checklist below.
- **One session = one step = one branch.** The roadmap is not executed in one
  go; each step ends with a push and PR text.
- **Needs the maintainer:** PostgreSQL URL / Docker Desktop running, real-model
  runs (LM Studio), opening and merging PRs, approving remote branch deletion.
- **Interruption safety:** small, frequent commits and a push at the end of each
  session; a new session resumes from Git state and this file.

### Branch and PR rules

1. Each step is one branch from `main` (`feature/<topic>`, `chore/<topic>`,
   `release/<version>`); one branch = one PR = one squash commit on `main`.
2. Push early (`git push -u origin <branch>`) and at the end of every session.
3. Open a draft PR from the provided link; mark it ready when the gate passes,
   then **Squash and merge** and delete the branch on GitHub.
4. **Merge gate:** CI green (Python job: ruff + offline pytest; frontend job:
   lint, typecheck, tests, build, OpenAPI drift); for migrations, SQLite
   upgrade/downgrade/re-upgrade and `pytest tests/test_postgresql.py` locally;
   for API/worker changes, a Docker Compose smoke; README/docs/validation
   updated; no `outputs/`, `runtime/`, model or dataset caches committed.
5. **After merge:** `git switch main && git pull`, delete the local branch with
   `git branch -D` (squash makes `-d` refuse), start the next branch from the
   updated `main`.
6. **Tags:** annotated tags plus a GitHub Release at milestones: `v0.2.0` and
   `v1.0.0`.
7. **Size:** a PR is roughly one to two weeks of work; split larger phases.

### PR checklist

```text
[ ] CI: ruff check . and offline pytest green; frontend job (lint, typecheck, tests, build, OpenAPI drift) green
[ ] Tests for new/changed behavior; existing contracts (config hashes, prompt/evaluator versions, artifact fields) preserved or versions bumped
[ ] Migration: SQLite upgrade/downgrade/re-upgrade + pytest tests/test_postgresql.py (local)
[ ] API/worker changed: docker compose smoke (submit -> worker -> completed)
[ ] README / docs / docs/validation.md updated
[ ] outputs/, runtime/, model and dataset caches not committed
[ ] Branch deleted after merge
```

## Steps

### Step 0 — Close `feature/rag-prompt-v2` · done

PostgreSQL tests and Docker smoke recorded, PR squash-merged, tag `v0.2.0`.

### Step 1 — Repository hygiene and CI · `chore/ci-and-branch-cleanup`

- This file and a short Workflow section in `CLAUDE.md`.
- `.github/workflows/ci.yml`: Python 3.12, `pip install -e ".[dev]"`, offline
  Hugging Face environment, `ruff check .`, `pytest -q`. PostgreSQL, MCP-SDK
  and network tests skip themselves in CI.
- Delete stale remote branches whose content is already on `main` under
  squash commits: `feature/external-tool-policy`, `feature/mcp-tool-executor`,
  `feature/retrieval-evaluation`, `test/mcp-real-model-smoke`, plus the local
  `feature/rag-failure-cases`.
- After merge: enable branch protection on `main` with the CI status check
  required.

### S2 — completed steps

| # | Branch | Phase | Scope |
|---|---|---|---|
| 2.1 | `feature/unified-trace` | 2 | Done. Shared trace schema v2 across MCQ, RAG and tool runs; secret/path tests |
| 2.2 | `feature/trajectory-evaluation` | 6 | Done. `tool_necessity`, multiple accepted trajectories, error taxonomy, explicit denominators (`tool-trajectory-v1`) |

### Remaining steps to `v1.0.0`

Each step is one branch; step 2 is split into two or three small PRs.

#### Step 1 — `feature/rag-scenarios-lite` (phase 9)

- The v1 RAG suite format is kept; a `scenario_type` field is added with eight
  values: `single_hop`, `multi_hop`, `numeric`, `conflict_temporal`,
  `distractor`, `injection`, `unanswerable_near_miss`,
  `unanswerable_out_of_scope`. Like gold answers, it never reaches the
  generation request.
- Summary gains a per-`scenario_type` breakdown (each metric with its own
  denominator, no composite). Stage A (code) done: labels are all-or-none per
  suite and must match `answerable`; `scenario_type` enters `suite_hash` only
  when set, so unlabelled suites keep their pinned `suite_hash` and
  `run_fingerprint`; `evaluator_version` is unchanged. Results rows,
  `artifact_schema_version` and the new `summary_schema_version` move to 2;
  `rag_case_results.scenario_type` added by migration `20261209_0003`.
- New fictional suite of roughly 16–20 questions covering all eight types.
  Stage B done: `kelpline-docs-scenarios-v1` (22 questions after adding two
  computed numeric cases, 44 chunks) with K=4 and K=2 configs.
- Stage C done (code): two lenient metrics next to the unchanged strict
  ones, also per scenario type and with the same denominators:
  `answer_contains_reference` (reference on word boundaries in the answer;
  hedged or negated answers can count, so it is read with exact match) and
  `abstention_attempted` (`abstained: true` on unanswerable cases, counting
  `abstention_with_content` violations). Evaluator `rag-match-v2`, so
  `run_fingerprint` changes and runs recorded with `rag-exact-v1` cannot be
  compared with newer ones; `summary_schema_version` moves to 3.
- LM Studio baseline recorded in [Validation](validation.md) (needs the
  maintainer's running endpoint); re-recorded with `rag-match-v2`.

#### Step 2 — `feature/api-for-ui` (phases 2, 11, 12, 16; 2–3 small PRs)

Driven by the [API gap analysis](#api-gap-analysis) below. Suggested split:

1. **Read API:** run list with filters and pagination; run detail with
   summary, environment and identity; `GET /runs/{id}/trace` read from the
   artifact (legacy v1 traces answer "unsupported trace schema version"); CORS
   for the local UI origin only; `GET /health`.
   Summaries become typed Pydantic models per family (`McqRunSummary`,
   `RagRunSummary`, `ToolRunSummary`); run detail returns a discriminated union
   on `task_type`, so the TypeScript types generated by `openapi-typescript`
   contain no `any`. The run list returns a lightweight per-row summary model.
   RAG summaries stored in the database come in three shapes: version 1 (runs
   before step 1, no `summary_schema_version`, no `by_scenario_type`),
   version 2, and version 3 (adds `answer_contains_reference` and
   `abstention_attempted`). `RagRunSummary` must accept all three, keyed on
   `summary_schema_version` (absent means 1), rather than rejecting older runs.
   **Done in `feature/api-read-for-ui`** for MCQ and RAG (`ToolRunSummary`
   added in PR 2): `GET /api/v1/runs` (offset pagination, `task_type`/
   `status`/`model_id` filters, `total`), typed `RunDetail` with safe config,
   environment and identity, `GET /api/v1/runs/{id}/trace` (409 for legacy and
   unreadable traces), CORS from `LLM_BENCHMARK_CORS_ORIGINS` (`GET`/`POST`),
   `GET /health`; no migration. See
   [Read API for the results UI](architecture.md#read-api-for-the-results-ui).
   **Real RAG runs in the database** (`chore/kelpline-api-parity`): the five
   Kelpline real-model baseline runs re-executed through API + worker on local
   SQLite, case-for-case identical to the CLI runs; see
   [Kelpline API/worker parity](validation.md#kelpline-apiworker-parity-2026-12-12).
2. **`tool_use` task type:** API/worker execution with a server-controlled
   builtin toolset (MCP stays disabled over the API), resolver/preflight/
   dispatcher pattern, migration + PostgreSQL test, results route.
   **Done in `feature/api-tool-use`:** `tool_suite_json_v1` suite files (CLI
   `suite_path` and `tool_json` uploads), `POST /api/v1/tool-runs` (422
   `mcp_runtime_unsupported` for MCP), worker execution with per-case
   persistence in `tool_case_results` (a failed run keeps its partial rows),
   `GET /api/v1/tool-runs/{id}/results`, `ToolRunDetail` and `ToolRunTrace`
   in the read API, migration `20261212_0004`. See
   [Tool-use API runs](architecture.md#tool-use-api-runs).
3. **Comparison routes:** MCQ (`comparison.py`) and RAG (`rag/comparison.py`).
   The RAG route must be able to report `k` and the retrieval budget
   (`max_context_chars`) as varied fields. Today `scripts/compare_rag_runs.py`
   keeps both, and `evaluation_config_hash` derived from them, in its
   matching fields, so a K=4 versus K=2 pair is rejected as incompatible
   (exit code 2, seen on the Kelpline baseline). `evaluator_version`,
   `corpus_hash`, `suite_hash`, and `context_policy_version` stay matching
   fields.
   **Done in `feature/api-run-comparison`:** `GET /api/v1/runs/compare?baseline=&candidate=`
   returns a `task_type`-discriminated union for MCQ, RAG and tool-use runs.
   Precondition errors are 404 / 422 `same_run` / 409 `task_type_mismatch` /
   409 `run_not_completed`; two completed runs of one family that cannot be
   compared answer 200 with `comparable: false` and the reasons. `k` and
   `max_context_chars` are varied fields; deltas only for equal denominators;
   latency informational only; no composite score. The script keeps its
   stricter matching. See [Run comparison](architecture.md#run-comparison)
   and [Validation](validation.md#run-comparison-checkpoint-2026-12-14).

#### Step 3 — `feature/results-ui` (phase 17)

A read-only results UI in `ui/`:

- **Stack:** React, Vite and TypeScript (strict), Tailwind with the design
  tokens in `@theme`, React Router and TanStack Query.
- **API client:** `openapi-fetch` over types that `openapi-typescript`
  generates from the exported OpenAPI document.
- **No component kit** such as shadcn/ui. Headless Radix primitives are added
  one at a time, and only when a screen needs one.
- **Charting library:** to be decided in the step that first needs a chart.

Split into one branch and PR per sub-step:

1. **UI-1 — scaffold** (`feature/ui-scaffold`).
   - Project setup: Node 26 via `ui/.nvmrc`, `engines` and `engine-strict`.
   - OpenAPI export script and the generated, committed `schema.ts`.
   - App shell with the top menu, the routes as empty page skeletons, a 404
     page and an API status indicator bound to `/health`.
   - Shared loading, error and empty states.
   - A CI `frontend` job: lint, typecheck, tests, build and the OpenAPI drift
     check.
2. **UI-2 — run list and run detail.**
   - Run list with filters and pagination.
   - Run detail with separate metric cards (**no composite score**),
     `scenario_type` and error-taxonomy breakdowns, identity, `git_commit`
     and fingerprint.
3. **UI-3 — comparison** (baseline/candidate). The design is ready, and this is
   the project's main screen.
   - Comparability and its reasons.
   - Varied fields.
   - Separate metric pairs.
   - Paired cases.
4. **UI-4 — case detail and trace timeline.**
5. **UI-5 — Datasets and Models read-only screens,** plus a `ui` service in
   Docker Compose, published on `127.0.0.1` only.

The new-run form, and the read-only "allowed options" endpoint it would need,
are outside `v1.0.0`.

#### Step 4 — `release/v1.0.0` (phase 18)

- Seed script that produces demo data (synthetic/mock runs labelled as
  pipeline validation, not model quality).
  Starts from `scripts/seed_kelpline_api_runs.py`, which needs `httpx`, so far only
  in the `dev` extra: move it to a runtime/seed extra (or drop it) here.
- README rewritten; methodology, metrics glossary, known limitations,
  screenshots.
- Node is pinned to major version 26 (`ui/.nvmrc`, `engines: >=26 <27`,
  `engine-strict`) in UI-1. When the README is rewritten, review whether to
  widen that range so readers on another current LTS can run the UI.
- `pyproject` version bump; annotated tag `v1.0.0` and GitHub Release.

## API gap analysis

Snapshot of `src/llm_benchmark/api/` on 2026-12-09, against the UI screens of
step 3. All routes are under `/api/v1`. PR 1 (`feature/api-read-for-ui`)
closed the run list, run detail, trace timeline and CORS rows; PR 2 the tool
runs row and PR 3 the comparison row; the case-detail filters remain.

### Existing endpoints

| Area | Endpoints | Notes |
|---|---|---|
| Endpoints | `POST/GET /endpoints`, `GET/PATCH/DELETE /endpoints/{id}` | Registry CRUD |
| Models | `POST/GET /models`, `GET/PATCH/DELETE /models/{id}` | Registry CRUD |
| Datasets | `POST/GET /datasets`, `GET/PATCH/DELETE /datasets/{id}`, `POST /datasets/upload` | Content-addressed upload |
| MCQ runs | `POST /runs`, `GET /runs`, `GET /runs/{id}`, `GET /runs/{id}/results` | `results` returns 409 for RAG runs |
| RAG runs | `POST /rag-runs`, `GET /rag-runs/{id}/results` | Run itself is read via `/runs/{id}` |
| Other | `/docs`, `/openapi.json` (FastAPI) | No CORS middleware, no health route (both added in PR 1) |

### Gaps per UI screen

| Screen | Missing | Planned fix (step 2 PR) |
|---|---|---|
| Run list | `GET /runs` returns every run unfiltered and unpaginated, with full `summary` per row; no filter by `task_type`, `status`, `model_id`, `dataset_id`, `experiment_name`; no sort or total count | Compact list item + `limit`/`offset` (or cursor), filters, `total` (PR 1) |
| Run detail | `RunResponse` (removed in PR 1) hid `resolved_config_json` (needs a safe view without URLs/paths), environment (`environment.json`: `git_commit`, `git_dirty`, packages) and identity (RAG manifest hashes + `run_fingerprint`; MCQ has only `config_hash`); `summary` is an untyped `dict`, so generated TS types are `any`; `task_type` literal lacks `tool_use` | Detail schema with safe config, environment and identity read from the run's artifacts (path containment checked); typed per-family summary models (PR 1) |
| Case detail | No single-case route; MCQ and RAG results are separate unpaginated lists with different shapes; RAG rows lack `scenario_type` (step 1) | Add `scenario_type` to RAG results; optional `status`/`failure_code`/`scenario_type` filters; per-case detail can stay client-side because API runs are capped at 100 samples (PR 1) |
| Trace timeline | No endpoint; `trace.jsonl` exists only in the artifact directory | `GET /runs/{id}/trace` (optionally `?case_id=`) streams validated v2 events; 404 when absent; explicit "unsupported trace schema version" for legacy v1 (PR 1) |
| Tool runs | No `tool_use` task type, executor, results storage or routes; tool suites are CLI-only | Task type + migration, builtin toolset only, results route (PR 2, done) |
| Comparison | `BenchmarkComparisonService` (MCQ) has no route; RAG comparison is `scripts/compare_rag_runs` only; no tool comparison | One `GET /runs/compare?baseline=&candidate=` for all three families, reusing the existing services (PR 3, done; tool comparison included) |
| New-run form (optional) | `POST /runs` and `POST /rag-runs` exist, but no catalog of allowed options (prompt versions, retrievers, embedding profiles, guardrail limits) | Not planned: the new-run form is outside `v1.0.0` |
| All screens | Browser access blocked without CORS | CORS for the configured local UI origin only (PR 1) |

## Future work

Moved out of scope on 2026-12-09 so the project can finish with the harness
evaluation UI. Each item is a candidate for a later branch.

- **Chunking policy + span-based gold** (with the `evidence_coverage` and
  `evidence_recall@K` design). Changes corpus identity, retrieval gold and
  evaluation together; it needs its own design pass, and the scenario-type
  breakdown already shows the harness behaviour the UI needs.
- **Agentic RAG** (`search_documents` tool, `agentic_rag` task type). Builds on
  tool use, retrieval and the trace API; it is a new evaluation family rather
  than a gap in the existing ones.
- **Run-family protocol refactor** (one execution/persistence protocol for MCQ,
  RAG and tool runs). Valuable for maintenance but invisible in the UI and risky
  across all four families; the API layer adapts the families instead.
- **LLM judge** (versioned judge model/prompt, groundedness as a separately
  flagged metric). Adds a model dependency and calibration work; deterministic
  metrics are enough to demonstrate the harness.
- **vLLM runtime validation.** Needs a GPU; LM Studio and the OpenAI-compatible
  provider already cover local real-model runs.
- **S3 production hardening.** Worker lease → heartbeat → stale recovery →
  cancellation → resume → retry policy → concurrency limits; authn/authz,
  endpoint allowlist (SSRF), tool risk policy, rate limits and audit. Required
  before any non-local deployment; `v1.0.0` documents the UI/API as local-only
  in its known limitations.

### Tool-use follow-ups (optional before `v1.0.0`, or after)

Left out of `feature/api-tool-use` to keep it small:

- **Argument and final-text recording.** Tool case rows and traces keep
  neither the argument values of the model's tool calls nor its final answer
  text (only names, statuses, match flags and counts), so the UI case detail
  cannot show what a real model actually called or answered. Recording both
  bumps `TOOL_RESULT_ROW_SCHEMA_VERSION` and `TOOL_ARTIFACT_SCHEMA_VERSION`
  (new run fingerprints) and needs the same redaction review as other stored
  model output; it fits one separate small PR before `v1.0.0` and matters most
  for real-model tool runs.
- **Results filters** (`stop_reason`, `trajectory_error`) on
  `GET /tool-runs/{id}/results`; with at most 100 cases the client can filter.
- **Summary-level `loop_latency_ms` aggregate** (also listed below).
- **`_validate_identity` refactor:** RAG and tool application services carry
  near-identical copies; a shared helper is a refactor without behavior change.

### After `v1.0.0`

- **`max_wall_time_seconds` in the tool suite identity.** A tool run writes
  its wall-time budget into every case policy before the suite snapshot is
  hashed, so `suite_hash` changes with the budget although the cases do not.
  Two symptoms: (1) a CLI config that omits `max_wall_time_seconds` keeps the
  unvalidated default `60` (an integer) while any validated value, from YAML
  or the API, is `60.0`, and canonical hashing treats them differently, so the
  same budget gives different `suite_hash` and `config_hash` (and run
  fingerprints); (2) two runs of one suite with different budgets have
  different `suite_hash` values. The fix is to take the budget out of the
  suite snapshot (it stays in `config_hash`) and normalize it to a float,
  with an identity version bump and its own release, not a silent fix: it
  changes existing hashes. The comparison endpoint's temporary rule (a
  `suite_hash` difference is accepted when both runs used the same registered
  suite dataset and only `max_wall_time_seconds` differs; see
  [Run comparison](architecture.md#run-comparison)) is removed with that
  change.

### Smaller follow-ups noted during 2.1 (not scheduled)

- Content-addressed dataset upload: re-uploading identical content returns 409
  without the existing record's ID, so repeat smokes must look it up. Consider
  idempotent upload (return the existing record) or the existing ID in the 409
  body.
- `RagProviderError` carries no code, so `provider_failed` rows and trace
  `error` events use a generic value; a provider error code would make them
  specific.
- MCQ providers accept negative reported token counts without a sign check
  (see the data-quality note in [Validation](validation.md#unified-trace-checkpoint-2026-11-28)).
- A summary-level `loop_latency_ms` aggregate for tool runs.
