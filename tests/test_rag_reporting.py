import json
from dataclasses import replace

import pytest

from llm_benchmark.rag.case import run_rag_case
from llm_benchmark.rag.models import RagContext, RagScenario
from llm_benchmark.rag.providers import (
    RagGenerationResponse,
    RagProviderError,
)
from llm_benchmark.rag.reporting import summarize_rag
from llm_benchmark.rag.suite import RagSuiteCase, run_rag_suite
from llm_benchmark.retrieval.models import (
    Chunk,
    RankedRetrieval,
    RetrievalQuery,
)


class StubRetriever:
    def retrieve(self, query, *, top_k):
        return RankedRetrieval(
            query_id=query.query_id,
            chunk_ids=("refund",),
        )


class StubProvider:
    def generate(self, request):
        if request.query.query_id == "failed":
            raise RagProviderError("Unavailable")

        answer = "30 days" if request.query.query_id == "correct" else "60 days"

        return RagGenerationResponse(
            text=(
                '{"answer":"' + answer + '","citations":["refund"],"abstained":false}'
            ),
            finish_reason="stop",
            input_tokens=20,
            output_tokens=10,
        )


def test_provider_failure_remains_in_accuracy_denominator():
    scenarios = tuple(
        RagScenario(
            query=RetrievalQuery(query_id=query_id, text="Refund period?"),
            reference_answers=("30 days",),
            relevant_chunk_ids=frozenset({"refund"}),
        )
        for query_id in ("correct", "wrong", "failed")
    )

    suite = run_rag_suite(
        chunks=(
            Chunk(
                chunk_id="refund",
                document_id="policy",
                text="Refunds are available within 30 days.",
            ),
        ),
        scenarios=scenarios,
        retriever=StubRetriever(),
        provider=StubProvider(),
        k=1,
        max_context_chars=1000,
    )

    summary = summarize_rag(
        scenarios=scenarios,
        cases=suite.cases,
    )

    assert summary["case_count"] == 3
    assert summary["answer_exact_match"] == {
        "numerator": 1,
        "denominator": 3,
        "rate": 1 / 3,
    }
    assert summary["completion"]["numerator"] == 2
    assert summary["status_counts"]["provider_failed"] == 1

    assert summary["context_evidence_recall"]["mean"] == 1.0

    assert summary["token_usage"]["input_tokens"] == {
        "observed_sum": 40,
        "measured_case_count": 2,
        "total_case_count": 3,
    }


def make_case(
    query_id="q1",
    *,
    answerable=True,
    answer="30 days",
    citations=("refund",),
    abstained=False,
    status="completed",
    input_tokens=None,
    output_tokens=None,
    context_chunk_id="refund",
    scenario_type=None,
):
    scenario = RagScenario(
        query=RetrievalQuery(query_id=query_id, text="Refund period?"),
        reference_answers=("30 days",) if answerable else (),
        relevant_chunk_ids=frozenset({"refund"}) if answerable else frozenset(),
        answerable=answerable,
        scenario_type=scenario_type,
    )
    context = RagContext(
        query_id=query_id,
        chunks=(Chunk(chunk_id=context_chunk_id, document_id="policy", text="30 days."),),
    )

    class Provider:
        def generate(self, request):
            if status == "provider_failed":
                raise RagProviderError("Unavailable")
            return RagGenerationResponse(
                text="bad json"
                if status == "invalid_response"
                else json.dumps(
                    {
                        "answer": answer,
                        "citations": citations,
                        "abstained": abstained,
                    }
                ),
                finish_reason="length" if status == "incomplete_response" else "stop",
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

    result = run_rag_case(scenario=scenario, context=context, provider=Provider())
    return scenario, RagSuiteCase(
        ranking=RankedRetrieval(query_id=query_id, chunk_ids=("refund",)),
        context=context,
        result=result,
    )


def summarize_pairs(*pairs):
    return summarize_rag(
        scenarios=tuple(p[0] for p in pairs), cases=tuple(p[1] for p in pairs)
    )


def test_unanswerable_denominators_include_failures_and_wrong_answers():
    report = summarize_pairs(
        make_case("a", answerable=False, answer="", citations=(), abstained=True),
        make_case("b", answerable=False),
        make_case("c", answerable=False, status="provider_failed"),
    )
    assert report["answer_exact_match"] == {
        "numerator": 0,
        "denominator": 0,
        "rate": None,
    }
    assert report["unanswerable_abstention"] == {
        "numerator": 1,
        "denominator": 3,
        "rate": 1 / 3,
    }
    assert report["context_evidence_recall"] == {
        "mean": None,
        "measured_case_count": 0,
        "eligible_case_count": 0,
    }


def test_all_failure_statuses_remain_in_denominator_and_retain_observed_usage():
    report = summarize_pairs(
        make_case("a", status="invalid_response", input_tokens=5, output_tokens=2),
        make_case("b", status="incomplete_response", input_tokens=7, output_tokens=3),
        make_case("c", status="provider_failed"),
    )
    assert report["completion"] == {"numerator": 0, "denominator": 3, "rate": 0.0}
    assert report["answer_exact_match"]["denominator"] == 3
    assert report["context_evidence_recall"]["mean"] == 1.0
    assert report["citation_validity"]["mean"] is None
    assert report["token_usage"]["output_tokens"] == {
        "observed_sum": 5,
        "measured_case_count": 2,
        "total_case_count": 3,
    }
    assert report["token_usage"]["input_tokens"]["observed_sum"] == 12
    assert set(report["token_usage"]) == {"input_tokens", "output_tokens"}


def test_missing_usage_is_distinct_from_measured_zero():
    report = summarize_pairs(
        make_case("a"), make_case("b", input_tokens=0, output_tokens=0)
    )
    for name in ("input_tokens", "output_tokens"):
        assert report["token_usage"][name] == {
            "observed_sum": 0,
            "measured_case_count": 1,
            "total_case_count": 2,
        }


def test_citation_mean_is_per_case_and_excludes_undefined_values():
    report = summarize_pairs(
        make_case("a", citations=()),
        make_case("b", citations=("refund",)),
        make_case("c", citations=("refund", "fake")),
    )
    assert report["citation_validity"] == {
        "mean": 0.75,
        "measured_case_count": 2,
        "eligible_case_count": 3,
    }
    assert report["no_citation_case_count"] == 1
    assert report["unanswerable_abstention"]["rate"] is None
    assert report["status_counts"]["provider_failed"] == 0


def test_result_order_does_not_change_summary():
    a, b = make_case("a"), make_case("b", answer="60 days")
    expected = summarize_pairs(a, b)
    assert summarize_rag(scenarios=(a[0], b[0]), cases=(b[1], a[1])) == expected
    json.dumps(expected, allow_nan=False)


@pytest.mark.parametrize(
    "kind", ["missing", "extra", "duplicate_case", "duplicate_scenario"]
)
def test_invalid_case_coverage_is_rejected(kind):
    a, b = make_case("a"), make_case("b")
    scenarios, cases = (a[0],), (a[1],)
    if kind == "missing":
        cases = ()
    elif kind == "extra":
        cases = (a[1], b[1])
    elif kind == "duplicate_case":
        cases = (a[1], a[1])
    else:
        scenarios = (a[0], a[0])
    with pytest.raises(ValueError):
        summarize_rag(scenarios=scenarios, cases=cases)


@pytest.mark.parametrize(
    ("scenarios", "cases"),
    [([], ()), ((), []), ((), ()), ((None,), ()), ((make_case()[0],), (None,))],
)
def test_invalid_collections_are_rejected(scenarios, cases):
    with pytest.raises((TypeError, ValueError)):
        summarize_rag(scenarios=scenarios, cases=cases)


@pytest.mark.parametrize("field", ["ranking", "context", "evaluation"])
def test_mismatched_component_ids_are_rejected(field):
    scenario, case = make_case()
    if field == "evaluation":
        case = replace(
            case,
            result=replace(
                case.result,
                evaluation=replace(case.result.evaluation, query_id="other"),
            ),
        )
    else:
        case = replace(case, **{field: replace(getattr(case, field), query_id="other")})
    with pytest.raises(ValueError):
        summarize_pairs((scenario, case))


@pytest.mark.parametrize("field", ["answer", "evaluation", "response"])
def test_completed_requires_all_components(field):
    scenario, case = make_case()
    case = replace(case, result=replace(case.result, **{field: None}))
    with pytest.raises(ValueError):
        summarize_pairs((scenario, case))


@pytest.mark.parametrize(
    "status", ["unknown", "provider_failed", "invalid_response", "incomplete_response"]
)
def test_unsuccessful_status_cannot_keep_completed_fields(status):
    scenario, case = make_case()
    case = replace(case, result=replace(case.result, status=status))
    with pytest.raises(ValueError):
        summarize_pairs((scenario, case))


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        ("completed", "length"),
        ("invalid_response", "length"),
        ("incomplete_response", "stop"),
    ],
)
def test_finish_reason_must_match_status(status, reason):
    scenario, case = make_case(status=status)
    case = replace(
        case,
        result=replace(
            case.result, response=replace(case.result.response, finish_reason=reason)
        ),
    )
    with pytest.raises(ValueError):
        summarize_pairs((scenario, case))


@pytest.mark.parametrize("status", ["invalid_response", "incomplete_response"])
def test_unsuccessful_generated_case_requires_response(status):
    scenario, case = make_case(status=status)
    case = replace(case, result=replace(case.result, response=None))
    with pytest.raises(ValueError):
        summarize_pairs((scenario, case))


def test_provider_failure_cannot_have_response():
    scenario, case = make_case(status="provider_failed")
    case = replace(
        case, result=replace(case.result, response=make_case()[1].result.response)
    )
    with pytest.raises(ValueError):
        summarize_pairs((scenario, case))


def test_invalid_response_reasons_are_counted():
    summary = summarize_pairs(
        make_case("q1", status="invalid_response"),
        make_case("q2", status="invalid_response"),
        make_case("q3"),
    )
    assert summary["invalid_response_reasons"] == {"invalid_json": 2}
    assert summary["status_counts"]["invalid_response"] == 2


def test_no_invalid_responses_give_empty_reasons():
    summary = summarize_pairs(
        make_case("q1"),
        make_case("q2", status="provider_failed"),
        make_case("q3", status="incomplete_response"),
    )
    assert summary["invalid_response_reasons"] == {}


def test_invalid_response_without_code_is_rejected():
    scenario, case = make_case(status="invalid_response")
    case = replace(case, result=replace(case.result, failure_code=None))
    with pytest.raises(ValueError, match="require a failure code"):
        summarize_pairs((scenario, case))


@pytest.mark.parametrize(
    "status", ["completed", "provider_failed", "incomplete_response"]
)
def test_failure_code_on_other_statuses_is_rejected(status):
    scenario, case = make_case(status=status)
    case = replace(case, result=replace(case.result, failure_code="invalid_json"))
    with pytest.raises(ValueError, match="Only invalid responses"):
        summarize_pairs((scenario, case))

def test_full_context_accuracy_excludes_retrieval_misses():
    summary = summarize_pairs(
        make_case("q1"),
        make_case("q2", context_chunk_id="other", citations=("other",)),
    )
    assert summary["answer_exact_match"] == {
        "numerator": 2,
        "denominator": 2,
        "rate": 1.0,
    }
    assert summary["answer_exact_match_given_full_context"] == {
        "numerator": 1,
        "denominator": 1,
        "rate": 1.0,
    }


def test_full_context_denominator_includes_generation_failures():
    summary = summarize_pairs(
        make_case("q1"),
        make_case("q2", status="invalid_response"),
        make_case("q3", status="provider_failed"),
    )
    assert summary["answer_exact_match_given_full_context"] == {
        "numerator": 1,
        "denominator": 3,
        "rate": 1 / 3,
    }


def test_full_context_rate_is_null_without_eligible_cases():
    summary = summarize_pairs(
        make_case("q1", context_chunk_id="other", citations=("other",)),
        make_case("q2", answerable=False, answer="", citations=(), abstained=True),
    )
    assert summary["answer_exact_match_given_full_context"] == {
        "numerator": 0,
        "denominator": 0,
        "rate": None,
    }


def test_unanswerable_cases_are_not_full_context_eligible():
    summary = summarize_pairs(
        make_case("q1"),
        make_case("q2", answerable=False, answer="", citations=(), abstained=True),
    )
    assert summary["answer_exact_match_given_full_context"]["denominator"] == 1


# --- Per-scenario-type breakdown ------------------------------------------


def test_summary_is_versioned():
    assert summarize_pairs(make_case("a"))["summary_schema_version"] == 3


def test_unlabelled_suite_reports_one_untyped_group_equal_to_the_total():
    report = summarize_pairs(
        make_case("a"),
        make_case("b", answer="60 days"),
        make_case("c", answerable=False, answer="", citations=(), abstained=True),
    )
    groups = report["by_scenario_type"]
    assert list(groups) == ["untyped"]
    overall = {
        key: value
        for key, value in report.items()
        if key not in {"summary_schema_version", "by_scenario_type"}
    }
    assert groups["untyped"] == overall


def test_breakdown_keeps_metrics_separate_with_their_own_denominators():
    report = summarize_pairs(
        make_case("n1", scenario_type="numeric", input_tokens=4),
        make_case("n2", scenario_type="numeric", answer="60 days"),
        make_case("m1", scenario_type="multi_hop", status="provider_failed"),
        make_case(
            "u1",
            answerable=False,
            scenario_type="unanswerable_near_miss",
            answer="",
            citations=(),
            abstained=True,
        ),
        make_case("u2", answerable=False, scenario_type="unanswerable_near_miss"),
    )
    groups = report["by_scenario_type"]
    # Canonical SCENARIO_TYPES order, only types present in the suite.
    assert list(groups) == ["multi_hop", "numeric", "unanswerable_near_miss"]

    numeric = groups["numeric"]
    assert numeric["case_count"] == 2
    assert numeric["answer_exact_match"] == {
        "numerator": 1,
        "denominator": 2,
        "rate": 0.5,
    }
    assert numeric["unanswerable_abstention"]["denominator"] == 0
    assert numeric["unanswerable_abstention"]["rate"] is None
    assert numeric["token_usage"]["input_tokens"] == {
        "observed_sum": 4,
        "measured_case_count": 1,
        "total_case_count": 2,
    }

    multi_hop = groups["multi_hop"]
    assert multi_hop["completion"] == {"numerator": 0, "denominator": 1, "rate": 0.0}
    assert multi_hop["answer_exact_match"] == {
        "numerator": 0,
        "denominator": 1,
        "rate": 0.0,
    }
    assert multi_hop["citation_validity"]["eligible_case_count"] == 0

    near_miss = groups["unanswerable_near_miss"]
    assert near_miss["answer_exact_match"]["denominator"] == 0
    assert near_miss["answer_exact_match"]["rate"] is None
    assert near_miss["unanswerable_abstention"] == {
        "numerator": 1,
        "denominator": 2,
        "rate": 0.5,
    }
    assert near_miss["context_evidence_recall"]["eligible_case_count"] == 0

    # Group counts add up to the totals; no combined score is produced.
    for key in ("case_count", "answerable_case_count", "unanswerable_case_count"):
        assert sum(group[key] for group in groups.values()) == report[key]
    assert not {"score", "overall_score", "composite"} & set(report)


# --- Lenient metrics (rag-match-v2) -----------------------------------------


def test_contains_reference_uses_the_exact_match_denominator():
    report = summarize_pairs(
        make_case("exact"),
        make_case("sentence", answer="The refund period is 30 days."),
        make_case("wrong", answer="The refund period is 60 days."),
        make_case("abstained", answer="", citations=(), abstained=True),
        make_case("invalid", status="invalid_response"),
        make_case("failed", status="provider_failed"),
        make_case("unanswerable", answerable=False),
    )

    assert report["answer_exact_match"] == {
        "numerator": 1,
        "denominator": 6,
        "rate": 1 / 6,
    }
    assert report["answer_contains_reference"] == {
        "numerator": 2,
        "denominator": 6,
        "rate": 2 / 6,
    }


def abstention_cases():
    return (
        # Valid abstention: counts for both metrics.
        make_case("valid", answerable=False, answer="", citations=(), abstained=True),
        # Contract violation: abstained true with an explanation.
        make_case(
            "with_content",
            answerable=False,
            answer="The context does not contain this.",
            citations=(),
            abstained=True,
        ),
        # Contract violation: abstained true with citations.
        make_case(
            "with_citations",
            answerable=False,
            answer="",
            citations=("refund",),
            abstained=True,
        ),
        # Confident wrong answer, unreadable JSON and a provider failure.
        make_case("confident", answerable=False, answer="96"),
        make_case("bad_json", answerable=False, status="invalid_response"),
        make_case("failed", answerable=False, status="provider_failed"),
    )


def test_abstention_attempted_counts_contract_violations_with_abstained_true():
    report = summarize_pairs(*abstention_cases())

    assert report["invalid_response_reasons"] == {
        "abstention_with_content": 2,
        "invalid_json": 1,
    }
    assert report["unanswerable_abstention"] == {
        "numerator": 1,
        "denominator": 6,
        "rate": 1 / 6,
    }
    assert report["abstention_attempted"] == {
        "numerator": 3,
        "denominator": 6,
        "rate": 0.5,
    }
    assert (
        report["abstention_attempted"]["numerator"]
        >= report["unanswerable_abstention"]["numerator"]
    )


def test_abstention_attempted_ignores_answerable_cases():
    report = summarize_pairs(
        make_case("abstained", answer="", citations=(), abstained=True),
        make_case("with_content", answer="Not stated.", citations=(), abstained=True),
    )

    assert report["invalid_response_reasons"] == {"abstention_with_content": 1}
    assert report["abstention_attempted"] == {
        "numerator": 0,
        "denominator": 0,
        "rate": None,
    }


def test_lenient_metrics_appear_per_scenario_type_with_their_own_denominators():
    report = summarize_pairs(
        make_case("n1", scenario_type="numeric", answer="It is 30 days."),
        make_case("n2", scenario_type="numeric", answer="60 days"),
        make_case(
            "u1",
            answerable=False,
            scenario_type="unanswerable_near_miss",
            answer="Not in the context.",
            citations=(),
            abstained=True,
        ),
        make_case("u2", answerable=False, scenario_type="unanswerable_near_miss"),
    )
    numeric = report["by_scenario_type"]["numeric"]
    near_miss = report["by_scenario_type"]["unanswerable_near_miss"]

    assert numeric["answer_contains_reference"] == {
        "numerator": 1,
        "denominator": 2,
        "rate": 0.5,
    }
    assert numeric["abstention_attempted"]["rate"] is None
    assert near_miss["answer_contains_reference"]["rate"] is None
    assert near_miss["abstention_attempted"] == {
        "numerator": 1,
        "denominator": 2,
        "rate": 0.5,
    }
    assert near_miss["unanswerable_abstention"]["numerator"] == 0
