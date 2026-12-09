# RAG example suites

| File | Suite ID | Content |
| --- | --- | --- |
| `policy_qa_smoke.json` | `policy-qa-smoke-v1` | Five-chunk store-policy smoke fixture, unlabelled. |
| `policy_qa_failure_cases.json` | `policy-qa-failure-cases-v1` | Known failure modes on the store-policy corpus, unlabelled. |
| `kelpline_docs_scenarios.json` | `kelpline-docs-scenarios-v1` | Developer-tool documentation corpus with every `scenario_type` labelled. |

`kelpline_docs_scenarios.json` is entirely fictional. Kelpline, Driftbox,
Tarnwick Labs, the plan and tier names, the forum user names, and every limit,
duration and price in it are invented for RAG evaluation and describe no real
product, company or person. The values are deliberately unusual so that a
model cannot answer from general software knowledge instead of the context.
The note is kept here rather than in a corpus chunk, so it never competes for
retrieval slots.

See [RAG evaluation](../../docs/rag.md#suite-input) for the scenario types and
the configs that use each suite.
