import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from threading import Event

import faiss
import numpy as np
import pytest

from src.config import settings
from src.indexing import build_index
from src.ingestion.deduplicator import save_catalog
from src.ingestion.pdf_parser import save_parsed
from src.models import Paper, ParsedPaper, Section
from src.paper_management import delete_paper_data
from src.vectorstore import FaissVectorStore


@pytest.fixture
def library(tmp_path, monkeypatch, chunk_tokenizer):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    for field in ("index_dir", "parsed_dir", "raw_dir"):
        monkeypatch.setattr(settings, field, tmp_path / field)
    ids = ("quasar", "orchid")
    save_catalog({pid: Paper(paper_id=pid, title=pid, published_date=date.today()) for pid in ids})
    for page, pid in enumerate(ids, 2):
        save_parsed(ParsedPaper(
            paper_id=pid, title=pid, num_pages=page, pages=[],
            sections=[Section(heading="Results", text=f"{pid} observations",
                              start_page=page, end_page=page)],
        ))

    def embed(texts):
        return np.asarray([[float(pid in text) for pid in ids] for text in texts], dtype="float32")

    monkeypatch.setattr("src.embedding.embed", embed)
    return embed


def test_interrupted_publish_preserves_previous_index(library, monkeypatch):
    build_index(["quasar"])

    def interrupted(*args):
        raise OSError("simulated interruption")

    with monkeypatch.context() as patch:
        patch.setattr("src.vectorstore.os.replace", interrupted)
        with pytest.raises(OSError, match="simulated"):
            build_index(["orchid"])
    store = FaissVectorStore().load()
    assert {c.paper_id for c in store.chunks} == {"quasar"}
    assert store.search("quasar", chunk_type="fulltext")[0].chunk.page == 2
    assert build_index(["orchid"]).total_papers == 2


def test_overlapping_incremental_builds_preserve_paper_and_page(library, monkeypatch):
    embedding, release, second_started = Event(), Event(), Event()

    def paused_embed(texts):
        if "quasar" in texts[0]:
            embedding.set()
            assert release.wait(10)
        return library(texts)

    def second_build():
        second_started.set()
        return build_index(["orchid"])

    monkeypatch.setattr("src.embedding.embed", paused_embed)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(build_index, ["quasar"])
        assert embedding.wait(10)
        second = pool.submit(second_build)
        assert second_started.wait(10)
        release.set()
        first.result()
        assert second.result().total_papers == 2
    store = FaissVectorStore().load()
    for page, pid in enumerate(("quasar", "orchid"), 2):
        hit = store.search(pid, chunk_type="fulltext", search_mode="semantic", top_k=1)[0].chunk
        assert (hit.paper_id, hit.page) == (pid, page)
    delete_paper_data("quasar")
    assert {c.paper_id for c in FaissVectorStore().load().chunks} == {"orchid"}


def test_legacy_migration_and_count_validation(library):
    build_index(["quasar"])
    store = FaissVectorStore().load()
    directory = settings.index_dir
    faiss.write_index(store.index, str(directory / "papers.faiss"))
    metadata = directory / "chunks.json"
    metadata.write_text("[]")
    (directory / "snapshot.zip").unlink()
    with pytest.raises(ValueError, match="counts do not match"):
        build_index(["orchid"])
    metadata.write_text(json.dumps([c.model_dump(mode="json") for c in store.chunks]))
    assert build_index(["orchid"]).total_papers == 2
    metadata.unlink()
    migrated = FaissVectorStore().load()
    assert migrated.index.ntotal == len(migrated.chunks) == 4
    migrated.chunks.pop()
    with pytest.raises(ValueError, match="counts do not match"):
        migrated.save()
