from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock

import pymupdf
from streamlit.testing.v1 import AppTest

from src.chat import paper_chat
from src.generation import analysis
from src.generation.citations import resolve_citations
from src.ingestion.pdf_parser import parse_pdf
from src.models import Paper, RetrievedChunk
from src.processing.chunker import chunk_paper


def test_analysis_accepts_legacy_cached_chunk(monkeypatch):
    paper = Paper(paper_id="study", title="Study", published_date=date.today())
    legacy = SimpleNamespace(paper_id="study", text="Evidence", section="Results", page=3)
    store = Mock()
    store.search_paper_evidence.return_value = [SimpleNamespace(chunk=legacy)]
    monkeypatch.setattr(analysis, "load_catalog", lambda: {"study": paper})
    monkeypatch.setattr(analysis, "get_vectorstore", lambda: store)
    generate = Mock(return_value=SimpleNamespace(text="Answer [1] and [4]", provider="test", model="test"))
    monkeypatch.setattr(analysis, "generate", generate)

    result = analysis.analyze_paper("study")
    assert result.evidence_refs[0].page_label == "p. 3"
    assert "[invalid source: 4]" in result.analysis
    assert "[1]" in result.analysis
    assert "p. 3\nEvidence" in generate.call_args.args[1]


def test_resolve_citations_accepts_provider_line_citations():
    refs = [
        SimpleNamespace(source_url="https://example.test/paper.pdf#page=1"),
        SimpleNamespace(source_url="https://example.test/paper.pdf#page=2"),
    ]

    result = resolve_citations("The result is supported【2†L1-L4】.", refs)

    assert "[2](<https://example.test/paper.pdf#page=2>)" in result
    assert "No numbered source was cited" not in result


def test_pdf_page_ranges_reach_chat_sources(tmp_path, chunk_tokenizer, monkeypatch):
    pdf = tmp_path / "study.pdf"
    with pymupdf.open() as doc:
        for line in ("one two three four five six", "seven eight nine ten eleven twelve"):
            doc.new_page().insert_text((50, 60), line)
        doc.save(pdf)

    paper = Paper(paper_id="study", title="Study", published_date=date.today(),
                  pdf_url="https://arxiv.org/pdf/test")
    parsed = parse_pdf(pdf, paper.paper_id)
    chunks = chunk_paper(paper, parsed, size=4, overlap=0)
    hits = [RetrievedChunk(chunk=c, score=1) for c in chunks if c.chunk_type == "fulltext"]
    assert [(r.chunk.text, r.chunk.page_label) for r in hits] == [
        ("one two three four", "p. 1"),
        ("five six seven eight", "pp. 1–2"),
        ("nine ten eleven twelve", "p. 2"),
    ]

    monkeypatch.setattr(paper_chat, "load_catalog", lambda: {"study": paper})
    store = Mock()
    store.search_paper_evidence.return_value = hits
    monkeypatch.setattr(paper_chat, "get_vectorstore", lambda: store)
    chain = Mock()
    chain.invoke.return_value = dict(answer="See [2] and [3], not [4].", provider="test", model="test")
    monkeypatch.setattr(paper_chat, "_build_chat_chain", lambda: chain)
    response = paper_chat.chat_with_paper("study", "Where are the numbers?")
    assert "pp. 1–2\nfive six seven eight" in chain.invoke.call_args.args[0]["context"]
    assert "[2](<https://arxiv.org/pdf/test#page=1>)" in response.answer
    assert "[3](<https://arxiv.org/pdf/test#page=2>)" in response.answer
    assert "[invalid source: 4]" in response.answer

    app = AppTest.from_string(
        "import streamlit as st\nfrom app.main import _show_evidence\n"
        "_show_evidence(st.session_state.refs)"
    )
    app.session_state["refs"] = response.evidence_refs
    app.run()
    assert not app.exception
    sources = [m.value for m in app.expander[0].markdown]
    assert "pp. 1–2**\n\n> five six seven eight" in sources[1]
    assert "p. 2**\n\n> nine ten eleven twelve" in sources[2]
