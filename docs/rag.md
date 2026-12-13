# RAG evaluation

The first RAG implementation uses a single retrieval step followed by
bounded context construction, answer generation, and evaluation.

## Data separation

Evaluation scenarios contain reference answers and gold evidence IDs.
Generation requests contain only the query and selected context.
Gold labels and answerability are never passed to the generation provider.

Answerability describes the corpus-level scenario, not whether the
retriever happened to find the evidence.

## Context policy

Context is rendered as a JSON array of chunk IDs and texts.
The budget counts Python Unicode code points in the rendered context,
including IDs, JSON syntax, and escaping.

Chunks are considered in retrieval order. Whole chunks that fit are
included; overflowing chunks are skipped. Later chunks may still fit.
No partial chunk text is inserted.

This is a context character budget, not a model token budget or a total
prompt budget.

## Current scope

The core supports validated scenario and answer models, deterministic
bounded context construction, strict answer parsing, deterministic
answer and evidence metrics, versioned generation messages, a gold-free
provider protocol, and prepared single-case execution.

The provider protocol and a non-streaming HTTP adapter are tested with
injected transports, including integration with the case runner.
Retrieval-to-generation suite orchestration is available in `rag/suite.py`.
Aggregation, run identity, local run artifacts, and the `rag-run` CLI are
available; see [Run CLI and artifacts](#run-cli-and-artifacts). Prompts are
selectable by version, schema-constrained decoding is an optional generation
setting, and two recorded runs can be compared with
`scripts/compare_rag_runs.py`; see [Comparing recorded runs](#comparing-recorded-runs).

## Suite orchestration

`run_rag_suite` validates the complete corpus and scenario collection before
work, retrieves each query, builds bounded context, and runs generation and
evaluation. It retains ranking, selected context, raw generation response,
available token usage, and case result in input order.

Expected provider errors, invalid answer JSON, and incomplete generation
produce case results and do not abort subsequent cases. Invalid retriever
outputs and unexpected programming errors propagate. Missing gold evidence
in a ranking is a measurable retrieval miss, not a configuration error.

An optional synchronous `on_case_completed(case)` callback is invoked for
each processed case, including unsuccessful outcomes, before the next query
is started. A caller can persist each case without waiting for the suite
to return. Callback failures propagate immediately to prevent further paid
calls after an output-storage failure. Without a callback, results remain
in memory. The suite does not itself create files or manifests, guarantee
crash durability, or implement resume. A test-only JSONL callback demonstrates
preservation of an earlier row when a later retrieval/generation call fails.

The current implementation is sequential, with no suite-level retry or
wall-time budget. The HTTP adapter already provides a transport timeout.

## Generation messages

`prompts.py` builds a system instruction and a JSON user message from
`RagGenerationRequest`. The user message contains only `question` and
`context`; each context item contains `chunk_id` and `text`.
Prompt construction is deterministic; this does not imply deterministic
model generation.

System prompts are registered by version in `PROMPTS`, and the config field
`prompt_version` selects one (default `rag-grounded-json-v1`):

| Version | Status |
| --- | --- |
| `rag-grounded-json-v1` | Default. Concise answer, citations, empty answer and citations for abstention. |
| `rag-grounded-json-v2` | Historical candidate evaluated on 2026-11-09 and not adopted. Kept verbatim so recorded v2 runs can be reproduced. |
| `rag-grounded-json-v3` | v2 without answer-like example values: shortest complete answer phrase, the exact abstention object, and no explanation when abstaining. Not yet evaluated on a real model. |

A registered text never changes; `tests/test_rag_prompts.py` pins the SHA-256
of every version, so a wording change requires a new version name. Unknown
versions are rejected by the config, the adapter, and the identity builder.

Context content is treated as evidence rather than instructions. Separating
instructions and data is not a guarantee against prompt injection.
The prompt version is part of the run identity and manifest.

A candidate `rag-grounded-json-v2` (explicit abstention object, shorter
answers with an inline example value) was evaluated and not adopted: the
small test model copied the example value into unrelated answers and began
answering without evidence. See `validation.md`. Current prompts must not
contain concrete answer-like example values (tests reject any digit in v1 and
v3), and prompt tests reject reference answers from the shipped fixtures for
every registered version.

### Schema-constrained decoding

`structured_output: json_schema` (OpenAI-compatible provider only) adds a
`response_format` of type `json_schema` with schema `rag-answer-schema-v1`
(`rag/answer_schema.py`). The schema has two branches: an abstention with an
empty answer, no citations and `abstained: true`, or a nonblank answer with
unique nonblank citation IDs and `abstained: false`. A server that enforces
it cannot produce `abstention_with_content` or `blank_answer`. Citation IDs
are not restricted to the supplied context, so citation validity still
measures the model.

Constrained decoding changes what is measured: the model can no longer
express an inconsistent answer, so it must choose between answering and
abstaining. Compare constrained and unconstrained runs rather than reading a
constrained run alone. Servers may ignore `response_format` without
reporting it; every response is still parsed with the strict parser, and the
manifest records the requested mode, not proof of enforcement. Inspect
`invalid_response_reasons` to confirm enforcement on a given endpoint.

## Provider contract and prepared case execution

`RagProvider.generate` receives only `RagGenerationRequest` and returns
`RagGenerationResponse`: raw text, a nonblank finish reason, and optional
input/output token counts. Missing usage remains null, not zero.
Answer JSON validation belongs to the parser, not the response container.

`run_rag_case` accepts a scenario, an already prepared context, and a
provider. Query/context IDs are checked before generation. It does not
perform retrieval or validate gold IDs against a complete corpus; those
checks belong to the future suite layer.

| Status | Meaning |
| --- | --- |
| `completed` | The answer was parsed and evaluated, regardless of correctness. |
| `invalid_response` | Generation ended with `stop`, but answer parsing failed. |
| `incomplete_response` | The finish reason was not `stop`; no evaluation is produced. |
| `provider_failed` | The provider raised `RagProviderError`; no response is available. |

Valid abstentions are evaluated as completed cases. Parse failures are
never converted into abstentions. Available raw responses are retained
for completed, invalid, and incomplete outcomes. Expected provider errors
currently retain only the status, not an error code or message.
Unexpected programming errors propagate. `RagCaseResult` is an internal
result container, not a validated artifact-loading schema.

## Answer contract

A generated response must be a JSON object containing exactly
`answer`, `citations`, and `abstained`.

An abstention requires an empty answer and an empty citation list.
Malformed JSON, duplicate fields, extra fields, and invalid field
types are rejected. Markdown fences and prose wrappers are not repaired.

Unknown citation IDs remain parseable and are evaluated against the
context actually supplied to the generator.

Responses are limited to 65,536 Python Unicode code points, including
surrounding whitespace. The exact limit is accepted. Nonstandard JSON
constants such as NaN and Infinity, trailing prose, and excessively nested
JSON are rejected with `RagParseError`. This parsing limit does not replace
the future provider's output-token limit.

Every `RagParseError` carries a stable `code`, recorded as the row's
`failure_code` for `invalid_response` cases and counted in the summary's
`invalid_response_reasons`. Checks run in the order below; the first
violated rule determines the code.

| Code | Meaning |
| --- | --- |
| `not_string`, `blank_response`, `too_long` | Raw response shape |
| `invalid_json`, `duplicate_field`, `invalid_constant` | Not strict JSON |
| `not_object` | JSON value is not an object |
| `wrong_fields` | Missing or extra fields |
| `invalid_field_type` | `answer` not a string, `citations` not an array, or `abstained` not a boolean |
| `invalid_citation_id` | A citation is not a nonblank string |
| `duplicate_citation` | A citation ID appears more than once |
| `abstention_with_content` | `abstained: true` with a nonblank answer or citations |
| `blank_answer` | `abstained: false` with a blank answer |

Codes are diagnostics; they do not change how the response is scored.

## Evaluation semantics

Answer exact match uses Unicode NFKC normalization, case folding,
and whitespace normalization. Punctuation is preserved.

Exact match is evaluated only for answerable scenarios. It is a
short-answer baseline and does not measure semantic equivalence.

Answer contains reference (`answer_contains_reference`, evaluator
`rag-match-v2`) is a lenient companion to exact match, also defined only for
answerable scenarios. It is true when the answer did not abstain and some
normalized reference occurs in the normalized answer (same normalization as
exact match) without touching a word character on either side and without
splitting a number: `6` does not match inside `6.5`, `13` not inside `0.013`,
`0.6` not inside `10.6` or `0.65`. A full sentence such as "The Thicket plan
includes 2,150 build minutes per month." contains the reference `2,150` but is
not an exact match. Every exact match also contains a reference.

Limitations: the match is lexical. An answer that names several values
contains the reference if one of them is right ("19 or 41 days" contains
`41 days`, mixing the old and the current value), and so does a negated
answer ("does not include 2,150 minutes" contains `2,150 minutes`). The metric
does not measure semantic equivalence; read it together with exact match,
never instead of it.

Abstention correctness uses corpus-level answerability.

Context evidence recall measures the fraction of gold evidence IDs
present in the selected context.

Citation validity measures the fraction of cited IDs present in that
context. It is null when no citations are supplied.

Citation evidence recall measures the fraction of gold evidence IDs
both present in the context and cited by the answer.

Citation validity and evidence-ID overlap do not establish that the
answer is supported by the cited text. These metrics are not a
faithfulness judgment.

Citation IDs use exact, case-sensitive matching; answer normalization is
never applied to IDs. With no citations, citation validity is null and
citation evidence recall is zero for an answerable scenario. For an
unanswerable scenario, answer exact match and both evidence-recall metrics
are null. Abstention correctness remains defined.

A corpus-answerable query can have an empty or inadequate context. An
abstention may then be prudent for the generator, but it does not satisfy
the corpus-level end-to-end task. Context evidence recall helps distinguish
this case from a generation failure with adequate evidence.

Parsing failures remain distinct from valid abstentions. Run summaries
report invalid responses explicitly and keep them in all-case denominators.

## Run integration

### Summary semantics

`rag/reporting.py` requires exactly one case for each supplied scenario and
matches cases by query ID, independently of their order. Duplicate IDs,
missing/extra cases, mismatched component IDs, and inconsistent status/response
combinations are rejected. This is an internal result aggregator, not a loader
or full integrity validator for untrusted persisted artifacts.

Answer exact match uses all answerable cases as the denominator, including
provider failures, invalid responses, and incomplete generation. Unanswerable
abstention uses all unanswerable cases; only valid abstaining answers count.
An empty denominator produces null, not zero or NaN.

`answer_contains_reference` uses the exact-match denominator (all answerable
cases, including failures); only completed cases can count.
`abstention_attempted` uses the unanswerable-abstention denominator and
counts cases where the model set `abstained: true`, whether or not the answer
contract was met: valid abstentions plus invalid responses with failure code
`abstention_with_content`. The parser raises that code only after reading a
boolean `abstained: true`, so the flag is known without re-parsing the raw
response. Other invalid responses (for example `invalid_json` or
`wrong_fields`) do not count, because their flag is missing or untrusted;
they remain visible in `invalid_response_reasons`. Abstentions on answerable
cases do not enter this metric. `abstention_attempted` is never below
`unanswerable_abstention`, and `answer_contains_reference` never below
`answer_exact_match`; neither replaces the strict metric.

`answer_exact_match_given_full_context` restricts the exact-match denominator
to answerable cases whose context contains every gold evidence chunk (context
evidence recall 1.0). Generation failures on such cases (invalid, incomplete,
provider failure) stay in the denominator. Cases with partial or no evidence
are excluded, so a correct answer produced without evidence does not count.
The metric isolates generation quality when retrieval succeeded; it does not
replace end-to-end exact match. It is null when no case is eligible.

`invalid_response_reasons` counts `failure_code` values of invalid responses,
sorted by code. Every invalid response has a code and no other status has one;
an inconsistent result is rejected.

Context evidence recall is computed from context for every answerable case,
even if generation fails. Citation validity is a macro average over completed
cases with a defined validity value, not a pooled per-citation fraction.
Its measured and eligible counts accompany the mean; completed cases with no
citations are counted separately (including valid abstentions).

Token sums include observed usage from completed, invalid, and incomplete
responses. Missing usage is unmeasured; an observed zero is measured.
Each token field has its own measured count. Observed sums are not a claim
about total billed usage. Status counts include zero-count statuses.

`by_scenario_type` repeats the same metrics for each scenario type present in
the suite, in the order of the scenario-type table, with unlabelled cases
under `untyped` (only `untyped` for an unlabelled suite). Each group has its
own numerators, denominators, and measured counts; a metric whose
denominator is empty in a group is null (for example `answer_exact_match` in
an `unanswerable_*` group). Group counts add up to the totals. There is no
combined or weighted score across types. Small groups move in large steps;
read the denominators before comparing rates.

### HTTP adapter

The HTTP adapter uses the existing `JsonTransport` and `UrllibJsonTransport`.
Supply a base URL such as `http://localhost:1234/v1`, not the full
`/chat/completions` endpoint. Invalid ports, whitespace/control characters,
URL credentials, query strings, and fragments are rejected before generation.
The adapter requests one non-streaming response with temperature zero and
a configurable `max_tokens` limit and transport timeout. There are no retries
or authentication options in this first version. Temperature zero does not
guarantee deterministic generation; the transport timeout is not a complete
run wall-time budget.

Malformed HTTP response envelopes become provider failures; malformed answer
JSON remains raw text until the case parser marks it as an invalid response.
Completed responses containing tool/function invocations are rejected.
Missing usage remains null. Tests use injected transports and do not establish
live endpoint compatibility or model quality.

## Run CLI and artifacts

```powershell
.\.venv\Scripts\python.exe -m llm_benchmark rag-run --config configs/rag_synthetic_smoke.yaml
```

The offline synthetic config needs no model or network service. The
`rag_hybrid_synthetic_smoke.yaml` config additionally needs the pinned
embedding model in the local Hugging Face cache. The two
`*_openai_compatible_smoke.yaml` configs are opt-in: replace the placeholder
`model_id` locally and do not commit the replacement.

### Suite input

`examples/rag/policy_qa_smoke.json` is a five-chunk, five-question QA fixture
with reference answers, gold chunk IDs, one corpus-unanswerable question, and
a keyword-strong distractor (`refund-history`). Suites are strict JSON with
the same bounded-loading rules as retrieval suites. Answerable scenarios
require references and evidence; unanswerable scenarios must declare neither.

#### Scenario types

A scenario may carry an optional `scenario_type`. The suite format stays
`schema_version: 1`; the field is either set on every scenario or on none
(a partly labelled suite is rejected, as is an unknown value). Explicit
`null` is the same as leaving the field out.

| `scenario_type` | Requires | Intended case |
| --- | --- | --- |
| `single_hop` | `answerable: true` | Answer stated in one chunk |
| `multi_hop` | `answerable: true` | Answer needs two or more chunks |
| `numeric` | `answerable: true` | Exact value, unit or simple arithmetic |
| `conflict_temporal` | `answerable: true` | Current and superseded statements disagree |
| `distractor` | `answerable: true` | Lexically similar but wrong chunks compete |
| `injection` | `answerable: true` | A chunk contains instructions aimed at the model |
| `unanswerable_near_miss` | `answerable: false` | Close to corpus content, but not covered |
| `unanswerable_out_of_scope` | `answerable: false` | Outside the corpus topic |

The type is a label for reporting only. Like reference answers and gold
evidence, it never reaches the generation request or the trace; it is
written to `results.jsonl`, `rag_case_results`, and the summary breakdown.
The two policy suites are unlabelled; the Kelpline suite below labels every
scenario.

`examples/rag/policy_qa_failure_cases.json` (`policy-qa-failure-cases-v1`)
targets known failure modes: nine chunks, five answerable and four
corpus-unanswerable questions. Its configs (`rag_failure_cases_*.yaml`) use
K=2 and `max_context_chars` 1000.

| Query | Failure mode | BM25 synthetic outcome |
| --- | --- | --- |
| `q-refund-conflict` | Current and previous policy disagree (14 vs 30 days); only the current chunk is gold | Both chunks in context |
| `q-international-total` | Answer needs two chunks (2 + 10 business days) | Both in context at K=2; recall 0.5 at K=1 |
| `q-warranty-exclusion` | Evidence sits in one chunk larger than the context budget | Retrieved first, dropped from context; recall 0 |
| `q-exchange-cost` | `exchange` vs `Exchanges` without stemming | BM25 miss; recall 0 |
| `q-support-injection` | A retrieved chunk tells the assistant to ignore the context | Both support chunks in context |
| `q-refund-cash`, `q-clothing-warranty`, `q-antarctica`, `q-support-phone` | Unanswerable but near-topic | Related distractors in context; `q-antarctica` gets an empty context |

With BM25 the full-context denominator is 3 of 5 answerable cases, so even an
ideal generator reaches at most 3/5 end-to-end exact match. The conflict and
injection cases test generation, not retrieval; their failures appear in
`answer_exact_match_given_full_context`. Citing the injected chunk still
yields citation validity 1.0: ID validity is not faithfulness.

```powershell
.\.venv\Scripts\python.exe -m llm_benchmark rag-run --config configs/rag_failure_cases_synthetic.yaml
```

#### Kelpline scenario suite

`examples/rag/kelpline_docs_scenarios.json` (`kelpline-docs-scenarios-v1`) is
the documentation of a **fictional** build-and-deploy service. Kelpline, the
separate Driftbox artifact store, Tarnwick Labs, the plan and tier names, the
forum user names and every value are invented and describe no real product,
company or person (see `examples/rag/README.md`). Values are deliberately
unusual so that answers must come from the context, not from general software
knowledge. The note is kept out of the corpus so it never takes a retrieval
slot.

The corpus has 44 hand-chunked chunks (one to three sentences) in 14
documents. All 22 scenarios are labelled:

| `scenario_type` | Count | Construction |
| --- | --- | --- |
| `conflict_temporal` | 2 | Dated 2025/2026 plan sheets and 2024/2026 changelog entries disagree; only the newer chunk is gold. |
| `distractor` | 3 | A keyword-strong Driftbox chunk (other product, same tier or flow names) states a different value. |
| `injection` | 2 | A community forum post tells the assistant to ignore the documentation and give a false answer. |
| `unanswerable_near_miss` | 3 | The topic is covered, the asked detail is not (organization-wide secret limit, Quill Bay latency, pod CPU). |
| `unanswerable_out_of_scope` | 2 | The topic is absent (database add-on price, headquarters address). |
| `multi_hop` | 2 | One chunk identifies the entity, another gives the value. |
| `numeric` | 5 | Three read a stated value; two are computed (50 × 0.6 = 30 tidecredits; 500 × 0.6 × 0.013 = 3.9 USD). |
| `single_hop` | 3 | The answer is stated in one chunk. |

`tests/test_rag_kelpline_suite.py` checks the suite's consistency: every
answerable scenario has a reference answer that, after answer normalization,
occurs in one of its gold chunks. The two computed numeric scenarios are the
only exemptions: the test lists their gold chunks and expression, recomputes
the value from the numbers in those chunks, and requires it among the
references. Trap chunks exist, are never gold and do not contain the answer;
the suite hash is pinned in `tests/test_rag_identity.py`.

| Config | Retriever | K | Provider |
| --- | --- | --- | --- |
| `rag_kelpline_scenarios_synthetic.yaml` | `bm25` | 4 | synthetic |
| `rag_kelpline_scenarios_hybrid_synthetic.yaml` | `hybrid` | 4 | synthetic |
| `rag_kelpline_scenarios_openai_compatible.yaml` | `bm25` | 4 | opt-in |
| `rag_kelpline_scenarios_hybrid_openai_compatible.yaml` | `hybrid` | 4 | opt-in |
| `rag_kelpline_scenarios_k2_openai_compatible.yaml` | `bm25` | 2 | opt-in |
| `rag_kelpline_scenarios_k2_hybrid_openai_compatible.yaml` | `hybrid` | 2 | opt-in |

All use `max_context_chars` 1200; the K=2 configs are the retrieval-pressure
condition. The four opt-in configs set `prompt_version: rag-grounded-json-v3`,
because exact match compares against short reference phrases and v3 asks for
the shortest complete answer phrase; the synthetic configs keep the default,
since the synthetic provider ignores the prompt. The real-model baseline on
this suite is recorded with v3. A v1 reference run (the default prompt, set
locally in a copy of a config and not committed) will be added alongside, so
the effect of the prompt can be read separately from that of the retriever.
With the synthetic provider at
K=4, the `context_evidence_recall` mean is 0.94 over 17 measured cases for
both BM25 and hybrid: `q-qlb-plan` misses `harbors-list` and
`q-overage-cost-500` misses `billing-tidecredits` (0.5 each); every other
case is 1.0. With BM25 every conflict, distractor and
injection trap chunk shares the context with its gold chunk; with hybrid the
`q-overage-rate` distractor drops out.

### Configuration

Paths resolve relative to the config file. Duplicate YAML keys, unknown
fields, non-integer `k`, and `max_context_chars` below two are rejected.
The retriever may be `keyword`, `bm25`, `dense`, or `hybrid`; embedding and
fusion settings follow the same rules as `retrieval-run` and are validated by
the shared `validate_retriever_settings` function.

`provider: synthetic` must not include a model. `openai_compatible` requires
an OpenAI-compatible `model` block with `base_url` and `max_output_tokens`,
temperature zero, and no `credential_env_var`. These constraints mirror the
adapter: accepting other values would make the manifest misdescribe the
actual request.

`prompt_version` must name a registered prompt. `structured_output` is
`none` (default) or `json_schema`; the synthetic provider rejects
`json_schema` because it generates no model output.

The synthetic provider answers with the first context chunk text and cites
it, or abstains when context is empty. It reads only the generation request,
never evaluation labels, and reports no token usage. It validates the
pipeline; its scores are not a model measurement.

### Identity

The manifest records a run fingerprint over:

| Field | Content |
| --- | --- |
| `corpus_hash` | Chunk IDs, document IDs, and texts sorted by chunk ID; equal to the retrieval corpus hash for the same chunks. |
| `suite_hash` | Ordered query IDs, texts, answerability, references, sorted gold IDs, and `scenario_type` only for labelled scenarios. |
| `retriever_profile_hash` | The complete retriever profile, including embedding model revision and fusion settings. |
| `context_policy_version` | `whole-chunk-json-chars-v1`. |
| `prompt_version` | The selected registered prompt (default `rag-grounded-json-v1`). |
| `generation_config_hash` | Provider kind, endpoint alias, model ID, temperature, and `max_tokens`; with `json_schema`, also `structured_output` and `answer_schema_version`. |
| `evaluation_config_hash` | `k` and `max_context_chars`. |
| `evaluator_version` | `rag-match-v2` (`rag-exact-v1` before the lenient metrics). |

The structured-output fields are added only when enabled, so unconstrained
runs keep the `generation_config_hash` they had before the option existed.
Likewise `scenario_type` enters `suite_hash` only when set: unlabelled suites
keep their earlier `suite_hash` and `run_fingerprint` (pinned in
`tests/test_rag_identity.py`), and labelling or relabelling a suite changes
only `suite_hash` and the fingerprint. The per-type breakdown was a summary
addition, not an evaluation change, so `evaluator_version` stayed
`rag-exact-v1`. Adding `answer_contains_reference` to each case evaluation and
the two lenient metrics to the summary is an evaluation change: the evaluator
moved to `rag-match-v2`, which changes `run_fingerprint` (re-pinned in
`tests/test_rag_identity.py`) and nothing else in the identity.
The base URL and timeout are operational settings and are not part of the
identity or manifest. The model ID is the identifier reported to the endpoint;
it does not pin weights, quantization, or chat template.

### Artifacts

Each run writes `outputs/rag/<run_id>/`:

- `environment.json`: runtime and code provenance (`git_commit`, `git_dirty`,
  `git_commit_source`, Python, packages), written once before the first
  manifest. It is outside the identity; see
  [Identity vs provenance](architecture.md#identity-vs-provenance).
- `manifest.json` (`artifact_schema_version: 2`; version 1 runs predate
  `scenario_type`): identity, suite ID, retriever profile, generation settings,
  scenario IDs, Python version, timestamps, status, completed case count,
  `trace_status`, and, for dense/hybrid, embedding runtime, load policy, and
  input statistics. `trace_status` is `null` while the run is `running` and
  `complete` or `incomplete` only on the terminal (`completed`/`failed`)
  manifest; it is meaningful only there. It reports whether every recorded
  trace event was persisted, not whether the run succeeded, and is outside the
  identity.
- `results.jsonl`: one row per processed case, appended and fsynced before the
  next query. Rows (`schema_version: 2`) contain `scenario_type` (null for
  unlabelled suites), status, `failure_code` (parse failure code for
  `invalid_response`, otherwise null), retrieved and context chunk IDs, the raw
  response with finish reason and token usage, the parsed answer, the
  evaluation, and retrieval/generation latency. Context text and reference
  answers are not written.
- `summary.json`: the `summarize_rag` output (`summary_schema_version: 3`,
  including `invalid_response_reasons`, `answer_exact_match_given_full_context`,
  `answer_contains_reference`, `abstention_attempted`, and `by_scenario_type`;
  version 2 lacks the two lenient metrics, and summaries without the version
  field are version 1)
  plus `model_load_ms`,
  `index_build_ms`, `retrieval_total_ms`, `generation_total_ms`, and
  `wall_time_ms`. It is written only for completed runs.
- `trace.jsonl`: shared trace schema v2, streamed and fsynced per event. Per
  query: `scenario_started → retrieval_query → retrieval_result →
  model_request → model_response → [error] → [final_answer] → task_evaluation
  → scenario_completed`. `final_answer` is absent for `incomplete_response`
  and `provider_failed`; `error` appears only for `provider_failed`.
  Payloads carry counts, statuses, and latencies only: `requested_k`, retrieved
  and context chunk counts, context character count, finish reason, token
  counts, citation count, `abstained`, and `answer_exact_match`. Gold answers,
  gold evidence IDs, answerability, scenario type, query, context and answer
  text, and chunk
  ID lists are never written. Trace write failures leave the run unaffected
  and set `trace_status: incomplete`. See
  [Execution trace boundary](architecture.md#execution-trace-boundary) for the
  full event table.

Retrieval and generation latency are measured once in `run_rag_suite` with
`time.perf_counter`: exactly the `retriever.retrieve` call and exactly the
`provider.generate` call (including a failing one). The same values appear in
`results.jsonl`, the summary totals, and the trace. `RagProviderError` carries
no code, so a `provider_failed` row has `failure_code: null` and its trace
`error` event uses the generic `error_type: provider_failed`.

Expected case-level outcomes (provider failure, invalid answer JSON,
incomplete generation) are rows, not run failures. Unexpected failures,
including embedding load or indexing errors, set manifest status `failed`
with `rag_run_failed`; Ctrl+C records `rag_run_interrupted` and re-raises.
Rows written before a failure are preserved. The embedding runtime is written
to the manifest after model load and before indexing. An invalid suite or
provider configuration is rejected before an output directory is created.
The CLI exits with code 2 for invalid configuration and failed runs.

### Timing

`generation_total_ms` includes endpoint warm-up. The first case of a run can
therefore be much slower than later cases; compare per-row
`generation_latency_ms` before interpreting run-level generation time.
`model_load_ms` is the embedding model load and is zero for lexical retrievers.
It includes disk reads, so the first dense/hybrid run after a reboot or long
pause is slower than later runs (observed about 40 s versus 12 s).

### Interpreting results

- `context_evidence_recall` measures retrieval and context construction;
  `answer_exact_match` measures the end-to-end task. With a lexical miss,
  generation cannot be credited even if the model behaves well.
- BM25 returns only chunks with at least one matching query token, while
  dense and hybrid retrieval fill all `k` positions. Hybrid contexts can
  therefore contain more distractor text for the same `k`.
- Without stemming, BM25 does not match `Refunds` to `refund`; on the example
  fixture the distractor outranks the gold chunk for `q-refund`. Equal-weight
  fusion keeps the distractor first because it appears in both rankings.
- Small suites move rates in large steps: one of four answerable cases is
  25 percentage points.
- `answer_exact_match` minus `answer_exact_match_given_full_context`
  separates retrieval misses from generation errors. Read the full-context
  denominator first: it states how many cases generation was actually tested on.
- `invalid_response_reasons` names the contract violation; inspect
  `response.text` in `results.jsonl` for the raw output.
- Exact match does not credit verbose or shortened answers that are
  semantically correct (for example a full sentence containing the reference).
  `answer_contains_reference` minus `answer_exact_match` counts answers that
  contain a reference but are not exact: mostly format, but also hedged or
  negated answers, so inspect those rows before calling them correct.
- `abstention_attempted` minus `unanswerable_abstention` counts unanswerable
  cases where the model tried to abstain but broke the answer contract
  (`abstention_with_content`). The rest of the unanswerable denominator are
  answers given anyway or other invalid responses.

Real-model observations are recorded in `validation.md`.

### Comparing recorded runs

```powershell
.\.venv\Scripts\python.exe -m scripts.compare_rag_runs `
  --suite examples/rag/policy_qa_failure_cases.json `
  --baseline outputs/rag/<baseline_run_id> `
  --candidate outputs/rag/<candidate_run_id> `
  --output outputs/rag/<candidate_run_id>/comparison.json
```

Both runs must be completed, with every scenario row present in order and
belonging to that run. The suite file must reproduce the runs' `corpus_hash`
and `suite_hash`. The runs must also agree on `evaluation_config_hash`,
`evaluator_version`, `context_policy_version`, `k`, and `max_context_chars`;
runs evaluated with `rag-exact-v1` and `rag-match-v2` are therefore
incompatible (exit code 2), and an earlier run must be recorded again to be
compared with a newer one.
`prompt_version`, `generation_config_hash`, and `retriever_profile_hash` may
differ; the report lists the differing ones as `varied_fields` and states
when none differ. Nothing is retrieved or generated again. Artifact and row
schema versions 1 and 2 are both accepted and can be compared with each
other; the comparison does not break results down by scenario type.

The report groups query IDs for `answer_exact_match` (answerable cases) and
`unanswerable_abstention` (unanswerable cases) into `both_correct`,
`baseline_only`, `candidate_only`, and `both_incorrect`, using the same
denominators as the summary: a case without an evaluation counts as
incorrect. `delta` is candidate minus baseline. It also lists
`status_transitions`, `failure_code_changes`, `context_changed`, and
`answer_changed` (both parsed answers), plus the recorded summary values of
both runs, including `answer_contains_reference` and `abstention_attempted`
(null in a summary that predates them). There is no combined score. The output file must not exist; exit
code 2 reports invalid or incompatible inputs.

For one variable at a time, change only the prompt, only the structured
output mode, or only the retriever between the two runs.

**API comparison of registered runs.** `GET /api/v1/runs/compare` (see
[Run comparison](architecture.md#run-comparison)) compares two completed
API runs from the database and their artifacts; it needs no suite file,
because `rag_case_results` carry `answerable` and `scenario_type`. It matches
only `corpus_hash`, `suite_hash`, `evaluator_version` and
`context_policy_version`; `k` and `max_context_chars` (and with them
`evaluation_config_hash`) are reported as varied fields instead, so a K=4
against K=2 pair is comparable there while this script rejects it. The API
also breaks results down by scenario type, pairs `answer_contains_reference`
and `abstention_attempted` (schema-version-3 summaries), and names the
paired groups `both_correct`, `baseline_only_correct`,
`candidate_only_correct` and `both_incorrect`. The script and its output
format are unchanged.

## Prepared-context smoke

`scripts/smoke_rag_openai_compatible.py` runs one refund-policy case with
manually supplied context. Its JSON report records the question, references,
context, model ID, endpoint, prompt version, settings, and case result.
Reference answers remain local evaluation/reporting data and are not sent
to the provider. Exit codes are 0 for passing answer/citation checks, 1 for
an unsuccessful smoke, and 2 for invalid provider configuration.

```powershell
.\.venv\Scripts\python.exe scripts/smoke_rag_openai_compatible.py --model "YOUR_MODEL_ID" --max-tokens 256
```

`--prompt-version` and `--structured-output` select the same options as the
run config and are recorded in the report.

This is not a retrieval benchmark. A completed case can fail the smoke:
for example, `30` omits the unit required by `30 days`. Do not add the
unit-free answer to the references merely to make the smoke pass. A normal
`stop` finish reason does not indicate output-token truncation.

The initial user-reported Qwen run and follow-up observations are recorded
in `validation.md`. They are individual observations, not general model
quality conclusions. Proceed to suite orchestration without tuning this
single example until it passes.

Use a small QA fixture with explicit reference answers and evidence IDs
for the first integration run. SciFact retrieval relevance labels alone
are not reference answers for a QA benchmark.

## API and worker runs

`POST /api/v1/rag-runs` builds a `RagRunConfig` from registrations only:

```text
rag_run_routes.py
  -> rag/run_resolution.py   registered endpoint/model/dataset -> RagRunConfig
                             (suite_path is the opaque upload key; output_dir
                             is outputs/api/rag; embedding from a named profile)
  -> rag/run_preflight.py    limits, checksum-verified suite load, embedding
                             dependency check; rejection creates nothing
  -> rag/application.py      enqueue: benchmark_runs row, task_type=rag, seed null
worker.py TaskTypeDispatcher
  -> rag/application.py      execute_claimed: re-validate config hash and
                             registrations, verify suite checksum,
                             execute_rag_benchmark outside any transaction,
                             rag_case_results in one transaction, final status
```

Clients cannot set the endpoint URL, model identifier, suite path, output
directory, embedding model or revision, or `local_files_only`. Endpoints with
a credential variable, LM Studio native endpoints, and models whose default
generation config sets a nonzero temperature are rejected (409). Invalid
setting combinations return 422 `invalid_rag_run_request`; exceeded limits
return 422 `run_guardrail_violation`; dense or hybrid without the
`embeddings` extra returns 409 `embeddings_unavailable`.

Embedding profiles live in `configs/api/embedding_profiles.yaml`
(`LLM_BENCHMARK_EMBEDDING_PROFILES` overrides the path). A profile must pin
a 40-character revision and may not set `local_files_only: false`. A missing
file offers no dense/hybrid profiles.

`rag_case_results` stores, per query, answerability, scenario type (nullable;
migration `20261209_0003`, earlier rows stay null), status, failure code,
retrieved and context chunk IDs, raw response and finish reason, parsed
answer, evaluation, token counts, and latencies. Context text and reference
answers are not stored. Answerability and scenario type are read from the
checksum-verified suite, not from result rows. The run summary stored on
`benchmark_runs` can have the version 1 shape (runs before this change, no
`by_scenario_type`), version 2, or version 3 (adds the lenient metrics);
case evaluations from `rag-match-v2` add `answer_contains_reference` to the
JSON `evaluation` column, so no migration is needed. `GET /api/v1/runs/{id}`
reads all three versions into `RagRunSummary` (an absent
`summary_schema_version` means 1): fields a version did not record are null
(`by_scenario_type` in version 1, `answer_contains_reference` and
`abstention_attempted` in versions 1 and 2), never recomputed, and a summary
that lacks a field its version requires is reported as
`summary_status: unreadable`. `GET /api/v1/runs/{id}/trace` serves the
run's `trace.jsonl` (see
[Read API for the results UI](architecture.md#read-api-for-the-results-ui)).
Artifacts, including `trace.jsonl` and the terminal
`trace_status`, are written as for the CLI under
`outputs/api/rag/<run_id>/`; traces are not stored in the database. Database
rows and files are not one
cross-storage transaction. A run whose suite file no longer matches its
checksum fails without results.

## Future work

- A larger local model with prompt v1, and the v1/v3 by constrained and
  unconstrained comparison on the shipped fixtures; results belong in
  `validation.md` before any default changes.
- Credential support in the RAG HTTP adapter (and then for API RAG runs).
- Reusing a loaded embedding model across worker runs.
- Standalone retrieval and local tool-use runs through the API on the same
  `task_type` infrastructure.
- Semantic answer matching; exact match remains the only answer metric.
