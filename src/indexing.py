"""Reusable incremental FAISS indexing workflow for CLI and UI callers."""

from collections import defaultdict
from dataclasses import dataclass

from src.config import settings
from src.ingestion.deduplicator import load_catalog
from src.ingestion.pdf_parser import load_parsed, parse_pdf, save_parsed
from src.models import Chunk
from src.processing.chunker import chunk_paper
from src.vectorstore import FaissVectorStore, clear_vectorstore_cache, index_exists, index_lock


@dataclass
class IndexBuildReport:
    requested_papers: int
    added_papers: int
    added_chunks: int
    total_papers: int
    total_chunks: int
    updated_papers: int = 0


def build_index(paper_ids: list[str] | None = None, rebuild: bool = False) -> IndexBuildReport:
    """Index new or changed chunks for the requested papers (all by default)."""
    with index_lock("writer"):
        return _build_index(paper_ids, rebuild)


def _build_index(paper_ids: list[str] | None, rebuild: bool) -> IndexBuildReport:
    catalog = load_catalog()
    if not catalog:
        raise ValueError("No papers found — run ingestion first")

    selected_ids = list(dict.fromkeys(paper_ids if paper_ids is not None else catalog.keys()))
    missing_ids = [paper_id for paper_id in selected_ids if paper_id not in catalog]
    if missing_ids:
        raise ValueError(f"Paper IDs are missing from the catalog: {', '.join(missing_ids)}")
    if not selected_ids:
        raise ValueError("Select at least one paper to index")

    reuse_index = not rebuild and index_exists()
    if reuse_index:
        store = FaissVectorStore().load()
    else:
        store = FaissVectorStore()

    existing: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in store.chunks:
        existing[chunk.paper_id].append(chunk)
    updated_ids: set[str] = set()
    added_papers = 0
    chunks: list[Chunk] = []
    for paper_id in selected_ids:
        previous = existing.get(paper_id, [])
        parsed = load_parsed(paper_id)
        if parsed and any(not s.page_starts and s.start_page != s.end_page for s in parsed.sections):
            pdf = settings.raw_dir / f"{paper_id.replace('/', '_')}.pdf"
            if pdf.is_file():
                parsed = parse_pdf(pdf, paper_id, catalog[paper_id].title)
                save_parsed(parsed)
        # Without the parse, migrate any legacy oversized passages from stored text.
        stored = tuple(c for c in previous if c.chunk_type == "fulltext") if parsed is None else ()
        current = chunk_paper(catalog[paper_id], parsed, stored_fulltext=stored)
        if current == previous:
            continue
        if previous:
            updated_ids.add(paper_id)
        else:
            added_papers += 1
        chunks.extend(current)

    if chunks:
        if not reuse_index:
            store.build(chunks)
        else:
            if updated_ids:
                store.remove_papers(updated_ids)
            store.add(chunks)
        store.save()
        clear_vectorstore_cache()

    total_papers = len({chunk.paper_id for chunk in store.chunks})
    return IndexBuildReport(
        requested_papers=len(selected_ids),
        added_papers=added_papers,
        updated_papers=len(updated_ids),
        added_chunks=len(chunks),
        total_papers=total_papers,
        total_chunks=len(store.chunks),
    )
