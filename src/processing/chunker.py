"""
src/processing/chunker.py — Stage 3
Split papers into overlapping chunks with paper_id/date/section/page/url metadata.
Token windows use the embedding model's tokenizer and preserve source text.
"""

from bisect import bisect_right

from src.config import settings
from src.embedding import load_model
from src.models import Chunk, Paper, ParsedPaper


def _token_spans(text: str, tokenizer, budget: int, overlap: int) -> list[tuple[int, int]]:
    encoded = tokenizer(text, add_special_tokens=False, truncation=False,
                        return_offsets_mapping=True, verbose=False)
    offsets = encoded["offset_mapping"]
    if len(offsets) <= budget:
        return [(0, len(text))]

    pieces = []
    start = 0
    while start < len(offsets):
        end = min(start + budget, len(offsets))
        # A window starting mid-word can tokenize differently as standalone text.
        while end > start:
            piece = text[offsets[start][0]:offsets[end - 1][1]]
            count = len(tokenizer(piece, add_special_tokens=False, truncation=False,
                                  verbose=False)["input_ids"])
            if count <= budget:
                break
            end -= max(1, count - budget)
        else:
            raise ValueError("Token budget too small to encode a source span")
        pieces.append((offsets[start][0], offsets[end - 1][1]))
        if end == len(offsets):
            break
        start = max(start + 1, end - overlap)
    return pieces


def abstract_chunk(paper: Paper) -> Chunk:
    """Title and abstract with metadata for paper-level search, before windowing."""
    return Chunk(chunk_id=f"{paper.paper_id}::abstract", paper_id=paper.paper_id,
                 text=f"{paper.title}\n\n{paper.abstract}", section="Abstract", page=1,
                 published_date=paper.published_date,
                 url=str(paper.source_url) if paper.source_url else None, chunk_type="abstract")


def chunk_paper(paper: Paper, parsed: ParsedPaper | None,
                size: int | None = None, overlap: int | None = None,
                stored_fulltext: tuple[Chunk, ...] = ()) -> list[Chunk]:
    """Split title/abstract and each section without exceeding the encoder limit."""
    model = load_model()
    tokenizer = model.tokenizer
    budget = min(settings.chunk_size if size is None else size,
                 model.max_seq_length - tokenizer.num_special_tokens_to_add(pair=False))
    if budget < 1:
        raise ValueError("Chunk size must leave room for at least one content token")
    overlap = min(settings.chunk_overlap if overlap is None else overlap, budget - 1)
    if overlap < 0:
        raise ValueError("Chunk overlap cannot be negative")
    abstract = abstract_chunk(paper)
    chunks = []
    for i, (start, stop) in enumerate(_token_spans(abstract.text, tokenizer, budget, overlap)):
        cid = abstract.chunk_id if i == 0 else f"{abstract.chunk_id}:{i}"
        chunks.append(abstract.model_copy(update={"chunk_id": cid, "text": abstract.text[start:stop]}))
    if parsed is not None and not parsed.has_readable_body:
        return chunks

    sections = ((s.text, s.heading, s.start_page, s.end_page, s.page_starts)
                for s in parsed.sections) if parsed else (
        (c.text, c.section, c.page, c.end_page, {}) for c in stored_fulltext
    )
    idx = 0
    for text, heading, first_page, last_page, page_starts in sections:
        if not text.strip():
            continue
        offsets = sorted(page_starts)
        for start, stop in _token_spans(text, tokenizer, budget, overlap):
            page, end_page = first_page, last_page
            if offsets:
                page = page_starts[offsets[bisect_right(offsets, start) - 1]]
                end_page = page_starts[offsets[bisect_right(offsets, stop - 1) - 1]]
            chunks.append(Chunk(chunk_id=f"{paper.paper_id}::{idx}", paper_id=paper.paper_id,
                                text=text[start:stop], section=heading, page=page,
                                end_page=end_page if end_page != page else None,
                                published_date=paper.published_date,
                                url=str(paper.pdf_url) if paper.pdf_url else None))
            idx += 1
    return chunks
