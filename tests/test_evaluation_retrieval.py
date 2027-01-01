import pytest

from evaluation.retrieval import (
    RetrievalCase,
    evaluate_retrieval,
    ranked_paper_ids,
    reciprocal_rank,
)
from src.models import Chunk, RetrievedChunk
from datetime import date


def _hit(paper_id: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=f"{paper_id}::0",
            paper_id=paper_id,
            text="evidence",
            section="Abstract",
            published_date=date(2025, 1, 1),
            chunk_type="abstract",
        ),
        score=1.0,
    )


def test_ranked_paper_ids_deduplicates_chunks_in_rank_order():
    assert ranked_paper_ids([_hit("a"), _hit("a"), _hit("b")]) == ["a", "b"]


def test_reciprocal_rank_uses_first_acceptable_paper():
    assert reciprocal_rank(["noise", "target", "other"], ["target", "alternate"]) == 0.5
    assert reciprocal_rank(["noise"], ["target"]) == 0.0


def test_evaluate_retrieval_reports_hit_rate_and_mrr():
    cases = (
        RetrievalCase("pass", "first", ("target",), top_k=2),
        RetrievalCase("miss", "second", ("missing",), top_k=2),
    )

    def search(*, query, top_k, search_mode):
        return [_hit("target")] if query == "first" else [_hit("noise")]

    results, summary = evaluate_retrieval(cases, search)
    assert [result["hit_at_k"] for result in results] == [True, False]
    assert summary == {"cases": 2, "hit_rate": 0.5, "mrr": 0.5}


@pytest.mark.parametrize("field,value", [("top_k", 0), ("search_mode", "invalid")])
def test_evaluation_case_rejects_invalid_configuration(field, value):
    raw = {
        "case_id": "case",
        "query": "query",
        "expected_paper_ids": ["paper"],
        field: value,
    }
    with pytest.raises(ValueError):
        RetrievalCase.from_mapping(raw)
