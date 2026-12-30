from datetime import date
from unittest.mock import Mock

import numpy as np

from src.config import settings
from src.indexing import build_index
from src.ingestion.deduplicator import save_catalog
from src.ingestion.pdf_parser import save_parsed
from src.models import Paper, ParsedPaper, Section
from src.vectorstore import FaissVectorStore


def test_incremental_fulltext_upgrade(tmp_path, monkeypatch, chunk_tokenizer):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "parsed_dir", tmp_path / "parsed")
    monkeypatch.setattr(settings, "index_dir", tmp_path / "index")
    embed = Mock(side_effect=lambda texts: np.eye(2, dtype="float32")[
        [int("other" in text) for text in texts]
    ])
    monkeypatch.setattr("src.embedding.embed", embed)
    save_catalog({pid: Paper(paper_id=pid, title=pid, published_date=date.today())
                  for pid in ("target", "other")})
    assert build_index().added_papers == 2
    before = FaissVectorStore().load()
    other_vector = before.index.reconstruct(1)

    parsed = ParsedPaper(paper_id="target", title="target", num_pages=1, pages=[],
                         sections=[Section(heading="Results", text="quasar calibration",
                                           start_page=1, end_page=1)])
    save_parsed(parsed)
    upgrade = build_index(["target"])
    assert (upgrade.added_papers, upgrade.updated_papers, upgrade.total_chunks) == (0, 1, 3)
    after = FaissVectorStore().load()
    assert after.chunks[0] == before.chunks[1]
    np.testing.assert_array_equal(after.index.reconstruct(0), other_vector)
    assert all("other" not in text for text in embed.call_args.args[0])
    hits = after.search("quasar", paper_id="target", search_mode="keyword")
    assert [hit.chunk.text for hit in hits] == ["quasar calibration"]

    parsed.sections[0].text = "updated measurement"
    save_parsed(parsed)
    assert build_index().updated_papers == 1
    refreshed = FaissVectorStore().load()
    assert not refreshed.search("quasar", search_mode="keyword")
    assert refreshed.search("measurement", search_mode="keyword")[0].chunk.paper_id == "target"
    embed.reset_mock()
    unchanged = build_index()
    assert (unchanged.added_chunks, unchanged.updated_papers, unchanged.total_chunks) == (0, 0, 3)
    embed.assert_not_called()
