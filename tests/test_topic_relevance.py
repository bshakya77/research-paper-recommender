from datetime import date, timedelta
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from streamlit.testing.v1 import AppTest

from src.models import Paper


def test_topic_relevance_filters_before_ranking_and_can_abstain(monkeypatch):
    today = date.today()
    papers = [Paper(paper_id=str(i), title=title, abstract=title, published_date=day, hf_votes=votes)
              for i, (title, day, votes) in enumerate([
                  ("Catalog of applications", today, 900),
                  ("Recognizing handwritten digits", today, 0),
                  ("Older paper", today - timedelta(days=1), 0),
              ])]
    fetch = Mock(return_value=papers)
    monkeypatch.setattr("src.ingestion.hf_feed.fetch_topic_papers", fetch)

    def vectors(texts):
        assert "Older paper" not in texts
        return np.asarray([[1, 0] if text in ("reading written numbers", papers[1].title)
                           else [0, 1] if text == "Catalog of applications"
                           else [-1, 0] for text in texts], dtype="float32")

    monkeypatch.setattr("src.ingestion.topic_relevance.embed", vectors)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app/main.py", default_timeout=30).run()
    app.date_input[0].set_value(today)
    app.text_input[0].input("reading written numbers")
    app.button[0].click().run()
    assert not app.exception and not app.error
    fetch.assert_called_once_with("reading written numbers", limit=20)
    report_key = "hf_search_report_Search by topic"
    assert app.session_state[report_key].papers == [papers[1]]
    app.text_input[0].input("unrelated topic")
    app.button[0].click().run()
    assert not app.session_state[report_key].papers
    assert any("No confident topic match" in msg.value for msg in app.info)
