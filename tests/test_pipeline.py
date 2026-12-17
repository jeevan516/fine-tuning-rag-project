import pytest

from src.models import SearchHit
from src.pipeline import answer_with_evidence, check_citations, citations_in, is_fallback
from src.prompts import FALLBACK_ANSWER
from tests.conftest import ScriptedGenerator


def _hit(doc="refunds"):
    return SearchHit(
        chunk_id=f"{doc}-0",
        document_id=doc,
        title="T",
        position=0,
        text="x",
        score=0.9,
        lexical=0.5,
    )


def test_citation_extraction_is_ordered_and_unique():
    assert citations_in("a [refunds] b [shipping] c [refunds]") == ["refunds", "shipping"]


@pytest.mark.parametrize(
    ("answer", "ok"),
    [
        ("Refunds take three days. [refunds]", True),
        ("Refunds take three days.", False),  # no citation
        ("Refunds take three days. [shipping]", False),  # not retrieved
        ("Yes. [refunds] [made-up]", False),  # one fabricated id is enough
        ("[refunds]", False),  # nothing but a citation
    ],
)
def test_check_citations(answer, ok):
    assert check_citations(answer, [_hit()])[0] is ok


def test_valid_citation_is_answered(retriever):
    q = "How long does standard shipping take?"
    hits, decision = retriever.retrieve(q)
    gen = ScriptedGenerator("Standard shipping takes three to five business days. [shipping]")
    a = answer_with_evidence("rag-base", q, hits, decision, gen)
    assert a.status == "answered" and a.citations == ["shipping"] and gen.calls == [q]


def test_invented_citation_is_rejected_and_raw_kept(retriever):
    q = "How long does standard shipping take?"
    hits, decision = retriever.retrieve(q)
    gen = ScriptedGenerator("Three to five days. [warranty]")
    a = answer_with_evidence("rag-lora", q, hits, decision, gen)
    assert a.status == "rejected" and a.answer == FALLBACK_ANSWER
    assert a.raw_answer == "Three to five days. [warranty]" and "warranty" in a.reason


def test_uncited_answer_is_rejected(retriever):
    q = "How long does standard shipping take?"
    hits, decision = retriever.retrieve(q)
    a = answer_with_evidence(
        "rag-base", q, hits, decision, ScriptedGenerator("Three to five days.")
    )
    assert a.status == "rejected" and a.reason == "no citation"


def test_unsupported_question_abstains_without_calling_the_model(retriever):
    q = "Where can I find next week's cafeteria menu?"
    hits, decision = retriever.retrieve(q)
    gen = ScriptedGenerator("should never be used [refunds]")
    a = answer_with_evidence("rag-lora", q, hits, decision, gen)
    assert a.status == "abstained" and a.answer == FALLBACK_ANSWER and gen.calls == []
    assert a.top_score is not None and "min" in a.reason


def test_model_fallback_reply_counts_as_abstention(retriever):
    q = "How long does standard shipping take?"
    hits, decision = retriever.retrieve(q)
    a = answer_with_evidence("rag-base", q, hits, decision, ScriptedGenerator(FALLBACK_ANSWER))
    assert a.status == "abstained" and "fallback" in a.reason


def test_base_only_has_no_gate_and_no_citation_requirement():
    a = answer_with_evidence("base-only", "Q?", [], None, ScriptedGenerator("Some answer."))
    assert a.status == "answered" and a.retrieved_sources == []


def test_same_evidence_reaches_both_systems(retriever):
    q = "How long does standard shipping take?"
    hits, decision = retriever.retrieve(q)
    seen = []

    class Spy(ScriptedGenerator):
        def generate(self, question, hits_):
            seen.append([h.chunk_id for h in hits_])
            return "Ok. [shipping]"

    answer_with_evidence("rag-base", q, hits, decision, Spy("x"))
    answer_with_evidence("rag-lora", q, hits, decision, Spy("x"))
    assert seen[0] == seen[1] != []


def test_is_fallback_tolerates_trailing_period():
    assert is_fallback(FALLBACK_ANSWER) and is_fallback(FALLBACK_ANSWER.rstrip("."))
    assert not is_fallback("Something else.")
