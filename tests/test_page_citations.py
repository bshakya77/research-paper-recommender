from datetime import date
from unittest.mock import Mock

import pymupdf
from streamlit.testing.v1 import AppTest

from src.chat import paper_chat
from src.ingestion.pdf_parser import parse_pdf
from src.models import Paper, RetrievedChunk
from src.processing.chunker import chunk_paper


def test_pdf_page_ranges_reach_chat_sources(tmp_path, chunk_tokenizer, monkeypatch):
    pdf = tmp_path / "study.pdf"
    with pymupdf.open() as doc:
        for line in ("one two three four five six", "seven eight nine ten eleven twelve"):
            doc.new_page().insert_text((50, 60), line)
        doc.save(pdf)

    paper = Paper(paper_id="study", title="Study", published_date=date.today())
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
    store.search.return_value = hits
    monkeypatch.setattr(paper_chat, "get_vectorstore", lambda: store)
    chain = Mock()
    chain.invoke.return_value = dict(answer="See [2] and [3].", provider="test", model="test")
    monkeypatch.setattr(paper_chat, "_build_chat_chain", lambda: chain)
    response = paper_chat.chat_with_paper("study", "Where are the numbers?")
    assert "pp. 1–2\nfive six seven eight" in chain.invoke.call_args.args[0]["context"]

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
