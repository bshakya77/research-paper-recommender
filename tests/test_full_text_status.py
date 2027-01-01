from datetime import date
import sys

import pymupdf
import pytest

from scripts import ingest
from src.config import settings
from src.ingestion.deduplicator import load_catalog, save_catalog
from src.ingestion.workflow import NO_READABLE_TEXT, ingest_selected_papers
from src.ingestion.pdf_parser import load_parsed
from src.models import Paper
from src.processing.chunker import chunk_paper


@pytest.mark.parametrize("entrypoint", ["streamlit_workflow", "cli"])
def test_pdf_text_status(tmp_path, monkeypatch, chunk_tokenizer, entrypoint):
    for name in ("data", "raw", "parsed", "index"):
        monkeypatch.setattr(settings, name + "_dir", tmp_path / name)
    settings.ensure_dirs()
    papers = []
    for kind in ("blank", "image", "readable"):
        paper = Paper(paper_id=kind, title=kind, abstract="Searchable abstract", published_date=date.today())
        papers.append(paper)
        with pymupdf.open() as doc:
            page = doc.new_page()
            if kind == "image":
                image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 16, 16), False)
                image.clear_with(80)
                page.insert_image(page.rect, pixmap=image)
            elif kind == "readable":
                page.insert_text((40, 60), "Brief readable result.")
            doc.save(settings.raw_dir / f"{kind}.pdf")

    def run():
        if entrypoint == "cli":
            monkeypatch.setattr(ingest, "fetch_daily_papers", lambda days: papers)
            monkeypatch.setattr(sys, "argv", ["ingest"])
            ingest.main()
        else:
            report = ingest_selected_papers([p.paper_id for p in papers], tuple(papers))
            assert report.full_text_count == 1
            assert set(report.failures) == {"blank", "image"}

    run()
    catalog = load_catalog()
    # Reproduce old catalog flags that claimed empty cached parses were full text.
    for kind in ("blank", "image"):
        assert catalog[kind].full_text_error == NO_READABLE_TEXT
        catalog[kind].full_text_available = True
        catalog[kind].full_text_error = None
    save_catalog(catalog)
    run()
    catalog = load_catalog()
    for kind, paper in catalog.items():
        parsed = load_parsed(kind)
        assert parsed is not None
        chunks = chunk_paper(paper, parsed)
        assert paper.full_text_available == (kind == "readable")
        if kind == "readable":
            assert paper.full_text_error is None
            assert any(c.chunk_type == "fulltext" for c in chunks)
        else:
            assert paper.full_text_error == NO_READABLE_TEXT
            assert [c.chunk_type for c in chunks] == ["abstract"]
