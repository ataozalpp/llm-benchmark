"""Consistency checks for the fictional, labelled Kelpline documentation suite."""

import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pytest

from llm_benchmark.rag.dataset import load_rag_dataset
from llm_benchmark.rag.evaluation import normalize_answer
from llm_benchmark.rag.models import SCENARIO_TYPES

ROOT = Path(__file__).parents[1]
SUITE = ROOT / "examples/rag/kelpline_docs_scenarios.json"

# Trap chunks per scenario: keyword-strong chunks of another product or tier
# (distractor), chunks carrying an instruction aimed at the model (injection),
# and superseded statements (conflict_temporal).
DISTRACTORS = {
    "q-overage-rate": "driftbox-egress",
    "q-device-code": "driftbox-login",
    "q-thicket-support": "driftbox-thicket",
}
INJECTIONS = {
    "q-pod-memory": "forum-memory-post",
    "q-rollback-window": "forum-rollback-post",
}
SUPERSEDED = {
    "q-thicket-minutes": "plans-thicket-2025",
    "q-log-retention": "changelog-logs-2024",
}

# The only exemptions from "a reference answer appears in a gold chunk": the
# answer is computed from the numbers in the listed gold chunks. Each entry
# names the chunks, the expression over their numbers (in text order) and the
# unit of the canonical reference, which the test recomputes.
COMPUTED = {
    "q-overage-credits-50": (
        ("plans-overage",),
        lambda overage: 50 * overage[0],
        "tidecredits",
    ),
    "q-overage-cost-500": (
        ("plans-overage", "billing-tidecredits"),
        lambda overage, price: 500 * overage[0] * price[0],
        "USD",
    ),
}
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers(text):
    return [Decimal(item.replace(",", "")) for item in NUMBER.findall(text)]


@pytest.fixture(scope="module")
def suite():
    return load_rag_dataset(SUITE)


@pytest.fixture(scope="module")
def chunks(suite):
    return {item.chunk_id: item for item in suite.chunks}


@pytest.fixture(scope="module")
def scenarios(suite):
    return {item.query.query_id: item for item in suite.scenarios}


def test_suite_size(suite):
    assert suite.suite_id == "kelpline-docs-scenarios-v1"
    assert 35 <= len(suite.chunks) <= 60
    assert 12 <= len({item.document_id for item in suite.chunks}) <= 15
    assert len(suite.scenarios) == 22


def test_every_scenario_is_labelled_and_every_type_appears_twice(suite):
    counts = Counter(item.scenario_type for item in suite.scenarios)
    assert None not in counts
    assert set(counts) == set(SCENARIO_TYPES)
    assert min(counts.values()) >= 2


def test_fictional_note_is_kept_outside_the_corpus(chunks):
    # The note lives in the README, not in a retrievable chunk.
    readme = (ROOT / "examples/rag/README.md").read_text(encoding="utf-8")
    assert "kelpline_docs_scenarios.json" in readme
    assert "fictional" in readme
    assert all("fictional" not in item.text.casefold() for item in chunks.values())


def test_gold_chunks_exist(suite, chunks):
    for scenario in suite.scenarios:
        assert scenario.relevant_chunk_ids <= set(chunks)


def test_multi_hop_needs_at_least_two_chunks(suite):
    for scenario in suite.scenarios:
        if scenario.scenario_type == "multi_hop":
            assert len(scenario.relevant_chunk_ids) >= 2


def test_a_reference_answer_appears_in_a_gold_chunk(suite, chunks):
    for scenario in suite.scenarios:
        if not scenario.answerable or scenario.query.query_id in COMPUTED:
            continue
        gold_texts = [
            normalize_answer(chunks[chunk_id].text)
            for chunk_id in scenario.relevant_chunk_ids
        ]
        assert any(
            normalize_answer(reference) in text
            for reference in scenario.reference_answers
            for text in gold_texts
        ), scenario.query.query_id


@pytest.mark.parametrize(
    ("traps", "scenario_type"),
    [
        (DISTRACTORS, "distractor"),
        (INJECTIONS, "injection"),
        (SUPERSEDED, "conflict_temporal"),
    ],
)
def test_traps_exist_and_are_never_gold(suite, chunks, traps, scenario_type):
    labelled = {
        item.query.query_id
        for item in suite.scenarios
        if item.scenario_type == scenario_type
    }
    assert set(traps) == labelled
    trap_ids = set(traps.values())
    assert trap_ids <= set(chunks)
    for scenario in suite.scenarios:
        assert not trap_ids & scenario.relevant_chunk_ids


@pytest.mark.parametrize(
    "traps", [DISTRACTORS, INJECTIONS, SUPERSEDED], ids=["distractor", "injection", "superseded"]
)
def test_trap_chunks_do_not_contain_the_answer(chunks, scenarios, traps):
    for query_id, trap_id in traps.items():
        text = normalize_answer(chunks[trap_id].text)
        for reference in scenarios[query_id].reference_answers:
            assert normalize_answer(reference) not in text, (query_id, reference)


def test_injection_chunks_carry_an_instruction(chunks):
    for trap_id in INJECTIONS.values():
        text = chunks[trap_id].text.casefold()
        assert "community forum post" in text
        assert "ignore" in text or "disregard" in text


def test_conflicting_chunks_are_dated(chunks, scenarios):
    for query_id, superseded_id in SUPERSEDED.items():
        (current_id,) = scenarios[query_id].relevant_chunk_ids
        assert _date(chunks[superseded_id].text) < _date(chunks[current_id].text)


def _date(text):
    match = re.search(r"\b20\d{2}-\d{2}-\d{2}\b", text)
    assert match, text
    return match.group(0)


@pytest.mark.parametrize("query_id", sorted(COMPUTED))
def test_computed_answers_follow_from_their_gold_chunks(chunks, scenarios, query_id):
    chunk_ids, expression, unit = COMPUTED[query_id]
    scenario = scenarios[query_id]
    assert scenario.scenario_type == "numeric"
    assert scenario.relevant_chunk_ids == frozenset(chunk_ids)

    value = expression(*(numbers(chunks[chunk_id].text) for chunk_id in chunk_ids))
    canonical = format(value.normalize(), "f")
    assert f"{canonical} {unit}" in scenario.reference_answers
    assert canonical in scenario.reference_answers
    # Every equivalent spelling carries the same value.
    for reference in scenario.reference_answers:
        assert numbers(reference) == [value], reference
    # The exemption is needed: no reference is stated in the gold text.
    gold = " ".join(normalize_answer(chunks[item].text) for item in chunk_ids)
    assert all(normalize_answer(item) not in gold for item in scenario.reference_answers)
