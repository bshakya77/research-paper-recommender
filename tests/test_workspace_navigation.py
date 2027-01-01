from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from src.models import Paper


def test_navigate_populated_workspace_and_discover(monkeypatch):
    paper = Paper(paper_id="example", title="Example paper", published_date=date.today())
    monkeypatch.setattr("src.ingestion.deduplicator.load_catalog", lambda: {"example": paper})
    store = Mock(chunks=[SimpleNamespace(paper_id="example")])
    store.has_full_text.return_value = False
    monkeypatch.setattr("src.vectorstore.get_vectorstore", lambda: store)

    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app/main.py").run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Paper workspace").run()
    assert not app.exception and not app.error
    assert app.header[0].value == paper.title
    app.sidebar.radio[0].set_value("Discover").run()
    assert not app.exception and not app.error
    assert app.selectbox[0].options == ["hybrid", "semantic", "keyword"]
