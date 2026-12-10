from dataclasses import asdict, replace
from pathlib import Path

import pytest

from llm_benchmark.rag.dataset import load_rag_dataset
from llm_benchmark.rag.identity import (
    build_rag_run_identity,
    corpus_fingerprint,
    suite_fingerprint,
)
from llm_benchmark.retrieval.profile import BM25_PROFILE, KEYWORD_PROFILE

EXAMPLE = Path(__file__).parents[1] / "examples/rag/policy_qa_smoke.json"
DATASET = load_rag_dataset(EXAMPLE)


def identity(**overrides):
    arguments = {
        "chunks": DATASET.chunks,
        "scenarios": DATASET.scenarios,
        "retriever_profile": asdict(KEYWORD_PROFILE),
        "k": 2,
        "max_context_chars": 2000,
        "generation": {"provider": "synthetic"},
    }
    arguments.update(overrides)
    return build_rag_run_identity(**arguments)


def test_identity_is_deterministic():
    assert identity() == identity()


def test_chunk_order_does_not_change_corpus_hash():
    reordered = identity(chunks=tuple(reversed(DATASET.chunks)))
    assert reordered["corpus_hash"] == identity()["corpus_hash"]


def test_reference_answer_change_changes_suite_hash():
    first = DATASET.scenarios[0]
    changed = (replace(first, reference_answers=("thirty days",)),) + DATASET.scenarios[1:]
    assert identity(scenarios=changed)["suite_hash"] != identity()["suite_hash"]


@pytest.mark.parametrize(
    "key, value, field",
    [
        ("k", 3, "evaluation_config_hash"),
        ("max_context_chars", 500, "evaluation_config_hash"),
        ("generation", {"provider": "openai_compatible"}, "generation_config_hash"),
        ("retriever_profile", asdict(BM25_PROFILE), "retriever_profile_hash"),
    ],
)
def test_settings_change_identity(key, value, field):
    base, other = identity(), identity(**{key: value})
    assert base[field] != other[field]
    assert base["run_fingerprint"] != other["run_fingerprint"]


@pytest.mark.parametrize("key, value", [("k", 0), ("k",True), ("max_context_chars", 1)])
def test_invalid_settings(key, value):
    with pytest.raises(ValueError):
        identity(**{key: value})

def test_default_prompt_version_is_recorded():
    assert identity()["prompt_version"] == "rag-grounded-json-v1"


def test_prompt_version_changes_only_the_fingerprint():
    base = identity()
    other = identity(prompt_version="rag-grounded-json-v3")
    assert other["prompt_version"] == "rag-grounded-json-v3"
    assert other["run_fingerprint"] != base["run_fingerprint"]
    changed = {key for key in base if base[key] != other[key]}
    assert changed == {"prompt_version", "run_fingerprint"}


def test_unknown_prompt_version_is_rejected():
    with pytest.raises(ValueError, match="Unknown RAG prompt version"):
        identity(prompt_version="rag-grounded-json-v9")


def test_fingerprint_helpers_match_identity():
    result = identity()
    assert corpus_fingerprint(DATASET.chunks) == result["corpus_hash"]
    assert suite_fingerprint(DATASET.scenarios) == result["suite_hash"]


# suite_hash values were pinned on main before scenario_type existed:
# unlabelled suites must keep them, so labels never move earlier suites.
# run_fingerprint values were re-pinned deliberately when the evaluator moved
# from rag-exact-v1 to rag-match-v2; any other change to them is a regression.
PINNED_IDENTITIES = {
    "policy_qa_smoke.json": (
        "7804a9d969cbc52a2b5413b63b92319e9e1373538509eb3b25b9a38e92248dcd",
        "e5f18a4dfc87e48b8fde62571038e5e1732a087a519bb84f624487fe2332b27a",
    ),
    "policy_qa_failure_cases.json": (
        "6362b9ca2199c2900b1e63f5b5fdbe6d34e72287fe8114908142d4fdf3cb2ce8",
        "4e9e344354a5e63727c23df6511c56ce0e77121a62d6dc9db920245a1b2edea6",
    ),
    # Labelled suite, pinned when added: any edit to its corpus, questions,
    # references or labels must show up here as a deliberate change.
    "kelpline_docs_scenarios.json": (
        "d82e3f0027acddce1a26c43b25fe1626e2330c3b84f5809e81323b79e3e7ba8e",
        "f2e3ca9f444e0b66939b01438dcca16d940465c3c8dc08b622fd3e02d9e8da5d",
    ),
}


@pytest.mark.parametrize("name", sorted(PINNED_IDENTITIES))
def test_example_suite_identity_is_pinned(name):
    dataset = load_rag_dataset(EXAMPLE.parent / name)
    result = build_rag_run_identity(
        chunks=dataset.chunks,
        scenarios=dataset.scenarios,
        retriever_profile=asdict(BM25_PROFILE),
        k=3,
        max_context_chars=2000,
        generation={"provider": "synthetic"},
    )
    suite_hash, run_fingerprint = PINNED_IDENTITIES[name]
    assert result["suite_hash"] == suite_hash
    assert result["run_fingerprint"] == run_fingerprint


def label(scenarios, scenario_type=None):
    return tuple(
        replace(
            item,
            scenario_type=scenario_type
            or ("single_hop" if item.answerable else "unanswerable_out_of_scope"),
        )
        for item in scenarios
    )


def test_absent_scenario_type_keeps_suite_hash():
    unlabelled = tuple(replace(item, scenario_type=None) for item in DATASET.scenarios)
    assert suite_fingerprint(unlabelled) == suite_fingerprint(DATASET.scenarios)


def test_scenario_types_change_only_suite_hash_and_fingerprint():
    base = identity()
    typed = identity(scenarios=label(DATASET.scenarios))
    changed = {key for key in base if base[key] != typed[key]}
    assert changed == {"suite_hash", "run_fingerprint"}


def test_changing_a_scenario_type_changes_suite_hash():
    typed = label(DATASET.scenarios)
    relabelled = (replace(typed[0], scenario_type="numeric"),) + typed[1:]
    assert suite_fingerprint(relabelled) != suite_fingerprint(typed)
