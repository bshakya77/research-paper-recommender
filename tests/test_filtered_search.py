from datetime import date

import faiss
import numpy as np
import pytest

from src.models import Chunk
from src.vectorstore import FaissVectorStore


@pytest.fixture
def store(monkeypatch):
    # All 22 distractors score higher than either eligible abstract.
    day = date(2025, 1, 2)
    store = FaissVectorStore()
    for i in range(24):
        store.chunks.append(Chunk(
            chunk_id=str(i), paper_id=str(i), section="Summary", text="document",
            published_date=date(2025, 1, 1) if i == 21 else day,
            chunk_type="fulltext" if i < 21 else "abstract",
        ))
    vectors = np.array([[1, 0]] * 22 + [[0, 1], [0.6, 0.8]], dtype="float32")
    store.index = faiss.IndexFlatIP(2)
    store.index.add(vectors)
    store._refresh_lexical_index()
    monkeypatch.setattr("src.embedding.embed", lambda texts: vectors[:1])
    return store


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_filters_apply_before_candidate_limit(store, mode):
    day = date(2025, 1, 2)
    results = store.search("query", top_k=1, start_date=day, end_date=day,
                           chunk_type="abstract", search_mode=mode)
    assert [result.chunk.paper_id for result in results] == ["23"]


def test_empty_and_paper_scoped_search(store):
    assert store.search("query", paper_id="missing") == []
    results = store.search("query", paper_id="22", search_mode="semantic")
    assert [result.chunk.paper_id for result in results] == ["22"]


def test_paper_evidence_uses_pdf_or_abstract_fallback(store):
    # Give paper 23 a PDF passage which shares no words with the query.
    store.chunks[0].paper_id = "23"
    store.chunks[0].text = "The evaluation used twelve sites."
    store._refresh_lexical_index()
    hits = store.search_paper_evidence("document", "23", top_k=3)
    assert [hit.chunk.text for hit in hits] == ["The evaluation used twelve sites."]
    hits = store.search_paper_evidence("document", "22", top_k=3)
    assert [(hit.chunk.paper_id, hit.chunk.chunk_type) for hit in hits] == [("22", "abstract")]
