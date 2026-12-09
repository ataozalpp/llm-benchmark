import pytest

from llm_benchmark.rag.evaluation import evaluate_rag_answer
from llm_benchmark.rag.models import RagAnswer, RagContext, RagScenario
from llm_benchmark.retrieval.models import Chunk, RetrievalQuery


def make_scenario(
    *,
    references=("30 days", "thirty days"),
    gold=frozenset({"refund"}),
    answerable=True,
):
    return RagScenario(
        query=RetrievalQuery(query_id="q1", text="What is the refund period?"),
        reference_answers=references,
        relevant_chunk_ids=gold,
        answerable=answerable,
    )


def make_context(*chunk_ids):
    return RagContext(
        query_id="q1",
        chunks=tuple(
            Chunk(
                chunk_id=chunk_id,
                document_id=f"doc-{chunk_id}",
                text=f"Evidence for {chunk_id}.",
            )
            for chunk_id in chunk_ids
        ),
    )


def test_correct_answer_with_valid_evidence():
    result = evaluate_rag_answer(
        scenario=make_scenario(),
        context=make_context("refund"),
        answer=RagAnswer(answer="30 days", citations=("refund",)),
    )

    assert result.answer_exact_match is True
    assert result.abstention_correct is True
    assert result.context_evidence_recall == 1.0
    assert result.citation_validity == 1.0
    assert result.citation_evidence_recall == 1.0
    assert result.citation_count == 1


@pytest.mark.parametrize("text", ["  THIRTY   DAYS ", "３０ days"])
def test_reference_aliases_and_normalization(text):
    result = evaluate_rag_answer(
        scenario=make_scenario(),
        context=make_context("refund"),
        answer=RagAnswer(answer=text, citations=()),
    )

    assert result.answer_exact_match is True


@pytest.mark.parametrize(
    ("reference", "generated"),
    [
        ("1.0", "10"),
        ("30 days", "The answer might be 30 days or 60 days."),
    ],
)
def test_normalization_does_not_create_false_matches(reference, generated):
    result = evaluate_rag_answer(
        scenario=make_scenario(references=(reference,)),
        context=make_context("refund"),
        answer=RagAnswer(answer=generated, citations=()),
    )

    assert result.answer_exact_match is False


def test_unknown_citation_reduces_validity():
    result = evaluate_rag_answer(
        scenario=make_scenario(),
        context=make_context("refund"),
        answer=RagAnswer(
            answer="30 days",
            citations=("refund", "invented"),
        ),
    )

    assert result.citation_validity == 0.5
    assert result.citation_evidence_recall == 1.0


def test_gold_id_outside_context_does_not_count_as_valid_evidence():
    result = evaluate_rag_answer(
        scenario=make_scenario(),
        context=make_context("other"),
        answer=RagAnswer(answer="30 days", citations=("refund",)),
    )

    assert result.answer_exact_match is True
    assert result.context_evidence_recall == 0.0
    assert result.citation_validity == 0.0
    assert result.citation_evidence_recall == 0.0


def test_missing_citations_are_not_perfect_validity():
    result = evaluate_rag_answer(
        scenario=make_scenario(),
        context=make_context("refund"),
        answer=RagAnswer(answer="30 days", citations=()),
    )

    assert result.citation_count == 0
    assert result.citation_validity is None
    assert result.citation_evidence_recall == 0.0


def test_partial_evidence_recall():
    result = evaluate_rag_answer(
        scenario=make_scenario(gold=frozenset({"a", "b"})),
        context=make_context("a"),
        answer=RagAnswer(answer="30 days", citations=("a",)),
    )

    assert result.context_evidence_recall == 0.5
    assert result.citation_evidence_recall == 0.5


def test_valid_but_irrelevant_citation():
    result = evaluate_rag_answer(
        scenario=make_scenario(),
        context=make_context("refund", "other"),
        answer=RagAnswer(answer="30 days", citations=("other",)),
    )

    assert result.citation_validity == 1.0
    assert result.citation_evidence_recall == 0.0


def test_abstention_on_answerable_scenario():
    result = evaluate_rag_answer(
        scenario=make_scenario(),
        context=make_context(),
        answer=RagAnswer(answer="", citations=(), abstained=True),
    )

    assert result.answer_exact_match is False
    assert result.abstention_correct is False


@pytest.mark.parametrize("abstained", [True, False])
def test_unanswerable_scenario(abstained):
    result = evaluate_rag_answer(
        scenario=make_scenario(
            references=(),
            gold=frozenset(),
            answerable=False,
        ),
        context=make_context(),
        answer=RagAnswer(
            answer="" if abstained else "An unsupported answer",
            citations=(),
            abstained=abstained,
        ),
    )

    assert result.abstention_correct is abstained
    assert result.answer_exact_match is None
    assert result.context_evidence_recall is None
    assert result.citation_evidence_recall is None


def test_mismatched_query_ids_are_rejected():
    with pytest.raises(ValueError, match="IDs"):
        evaluate_rag_answer(
            scenario=make_scenario(),
            context=RagContext(query_id="other", chunks=()),
            answer=RagAnswer(answer="30 days", citations=()),
        )


@pytest.mark.parametrize("field", ["scenario", "context", "answer"])
def test_invalid_input_types_are_rejected(field):
    values = {
        "scenario": make_scenario(),
        "context": make_context("refund"),
        "answer": RagAnswer(answer="30 days", citations=("refund",)),
    }
    values[field] = None

    with pytest.raises(TypeError, match="Expected"):
        evaluate_rag_answer(**values)


def test_citation_ids_are_not_answer_normalized():
    result = evaluate_rag_answer(
        scenario=make_scenario(),
        context=make_context("refund"),
        answer=RagAnswer(answer="30 days", citations=("REFUND",)),
    )

    assert result.answer_exact_match is True
    assert result.citation_validity == 0.0
    assert result.citation_evidence_recall == 0.0


def test_context_recall_and_citation_recall_are_independent():
    result = evaluate_rag_answer(
        scenario=make_scenario(gold=frozenset({"a", "b"})),
        context=make_context("a", "b"),
        answer=RagAnswer(answer="30 days", citations=("a",)),
    )

    assert result.context_evidence_recall == 1.0
    assert result.citation_validity == 1.0
    assert result.citation_evidence_recall == 0.5


# --- answer_contains_reference (rag-match-v2) -------------------------------


def contains(answer, references, *, abstained=False):
    return evaluate_rag_answer(
        scenario=make_scenario(references=references),
        context=make_context("refund"),
        answer=RagAnswer(answer=answer, citations=(), abstained=abstained),
    )


@pytest.mark.parametrize(
    ("answer", "references"),
    [
        (
            "The Thicket plan includes 2,150 build minutes per month.",
            ("2,150 build minutes", "2,150"),
        ),
        ("Each pod has 6.5 GiB of memory.", ("6.5 GiB",)),
        ("One tidecredit costs $0.013.", ("$0.013",)),
        ("Pods start from the base image kelp/base:tern-4.", ("kelp/base:tern-4",)),
        ("THE X-KELP-SIG HEADER carries it.", ("X-Kelp-Sig",)),
    ],
)
def test_format_difference_contains_reference_but_is_not_exact(answer, references):
    result = contains(answer, references)

    assert result.answer_contains_reference is True
    assert result.answer_exact_match is False


@pytest.mark.parametrize(
    ("answer", "references"),
    [
        ("The Sprig plan includes 340 build minutes per month.", ("9,400", "9400")),
        ("kelp/base", ("kelp/base:tern-4",)),
        # A number is never split at a decimal or grouping separator.
        ("Each pod has 6.5 GiB of memory.", ("6",)),
        ("One tidecredit costs 0.013 USD.", ("13",)),
        ("The rate is 10.6 tidecredits.", ("0.6",)),
        ("The rate is 0.65 tidecredits.", ("0.6",)),
        ("It includes 12,150 minutes.", ("2,150",)),
        # Word characters on either side block a match.
        ("Retained for 410 days.", ("41",)),
        ("Use the 9thday flag.", ("9th",)),
    ],
)
def test_wrong_or_partial_value_does_not_contain_reference(answer, references):
    result = contains(answer, references)

    assert result.answer_contains_reference is False
    assert result.answer_exact_match is False


def test_hedged_answer_contains_reference_documented_limitation():
    # Documented limitation: an answer naming several values (here the old
    # and the current retention) still contains the reference. Exact match
    # stays false, so the two metrics are read together.
    result = contains(
        "build logs are retained for 19 or 41 days depending on the plan",
        ("41 days", "41"),
    )

    assert result.answer_contains_reference is True
    assert result.answer_exact_match is False


def test_negated_answer_contains_reference_documented_limitation():
    # The metric is lexical, not semantic: a negation still contains it.
    result = contains("The plan does not include 2,150 minutes.", ("2,150 minutes",))

    assert result.answer_contains_reference is True
    assert result.answer_exact_match is False


@pytest.mark.parametrize(
    "answer", ["30 days", "  THIRTY   DAYS ", "３０ days", "thirty days"]
)
def test_exact_match_implies_contains_reference(answer):
    result = contains(answer, ("30 days", "thirty days"))

    assert result.answer_exact_match is True
    assert result.answer_contains_reference is True


def test_abstention_on_answerable_scenario_does_not_contain_reference():
    result = contains("", ("30 days",), abstained=True)

    assert result.answer_contains_reference is False


@pytest.mark.parametrize("abstained", [True, False])
def test_unanswerable_scenario_has_no_contains_reference(abstained):
    result = evaluate_rag_answer(
        scenario=make_scenario(references=(), gold=frozenset(), answerable=False),
        context=make_context(),
        answer=RagAnswer(
            answer="" if abstained else "30 days",
            citations=(),
            abstained=abstained,
        ),
    )

    assert result.answer_contains_reference is None
