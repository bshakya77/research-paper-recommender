"""
src/models.py
─────────────
Pydantic data models shared across all pipeline stages.

Keeping the corpus (Paper / ParsedPaper) separate from the vector index
(Chunk) mirrors the roadmap guidance: the corpus holds source text and
bibliographic metadata; the index holds searchable embeddings + chunk metadata.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, Field, HttpUrl


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — Paper metadata (from HF Daily Papers feed)
# ─────────────────────────────────────────────────────────────────────────────
class Paper(BaseModel):
    """Normalized bibliographic record for one paper."""

    paper_id: str = Field(..., description="Canonical ID, e.g. arXiv ID '2410.12345'")
    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    published_date: date = Field(..., description="HF feature date for feed entries, publication date for topic hits")
    hf_votes: int = Field(default=0, description="HF community upvotes (trending signal)")
    source_url: Optional[HttpUrl] = Field(default=None, description="HF paper page URL")
    pdf_url: Optional[HttpUrl] = Field(default=None, description="Direct PDF link (arXiv)")

    # Populated during Stage 2
    full_text_available: bool = False
    full_text_error: Optional[str] = Field(
        default=None, description="Reason the PDF could not be obtained/parsed"
    )

    ingested_at: datetime = Field(default_factory=datetime.utcnow)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — Parsed full text (structure-preserving)
# ─────────────────────────────────────────────────────────────────────────────
class PageText(BaseModel):
    """Raw text of one PDF page."""

    page_number: int = Field(..., ge=1)
    text: str


class Section(BaseModel):
    """A logical section detected in the paper (e.g. 'Introduction')."""

    heading: str
    text: str
    start_page: int = Field(..., ge=1)
    end_page: int = Field(..., ge=1)
    # Character offset in section text -> physical PDF page, at each page change.
    page_starts: dict[int, int] = Field(default_factory=dict)


class ParsedPaper(BaseModel):
    """Full-text representation saved to data/parsed/<paper_id>.json."""

    paper_id: str
    title: str
    pages: list[PageText] = Field(default_factory=list)
    sections: list[Section] = Field(default_factory=list)
    num_pages: int = 0
    parser: str = Field(default="pymupdf", description="Which parser produced this")

    @property
    def has_readable_body(self) -> bool:
        """Check indexable section text, not page count, metadata, or PDF size."""
        for section in self.sections:
            letters = 0
            for char in section.text:
                letters += char.isalpha()
                if letters >= 6:
                    return True
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — Chunk (unit stored in the vector index)
# ─────────────────────────────────────────────────────────────────────────────
class PageLocation(BaseModel):
    page: int = Field(default=1, ge=1)
    end_page: int | None = Field(default=None, ge=1)

    @property
    def page_label(self) -> str:
        if self.end_page is not None and self.end_page != self.page:
            return f"pp. {self.page}–{self.end_page}"
        return f"p. {self.page}"


class Chunk(PageLocation):
    """
    A retrievable text segment. Metadata fields enable filtered retrieval:
      - paper_id   → paper-scoped chat (Stage 6)
      - published_date → date-range search (Stage 4)
      - section / page → evidence references (Stage 5)
    """

    chunk_id: str = Field(..., description="'<paper_id>::<index>'")
    paper_id: str
    text: str
    section: str = "Unknown"
    published_date: date
    url: Optional[str] = None
    chunk_type: str = Field(
        default="fulltext", description="'abstract' (paper-level search) or 'fulltext'"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4+ — Retrieval output
# ─────────────────────────────────────────────────────────────────────────────
class RetrievedChunk(BaseModel):
    """A chunk returned from the vector store along with its similarity score."""

    chunk: Chunk
    score: float


class SearchResult(BaseModel):
    """Paper-level search result aggregating its best-matching chunks."""

    paper: Paper
    score: float
    matched_chunks: list[RetrievedChunk] = Field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 6+ — Chat
# ─────────────────────────────────────────────────────────────────────────────
class EvidenceRef(PageLocation):
    """Pointer from an answer claim back to its source."""

    paper_id: str
    section: str
    page: int
    snippet: str
    source_url: HttpUrl | None = None

    @classmethod
    def from_chunk(cls, chunk: Chunk, paper: Paper | None = None) -> "EvidenceRef":
        """Older cached chunks have a start page but no end page or label."""
        is_pdf = getattr(chunk, "chunk_type", "fulltext") == "fulltext"
        url = getattr(chunk, "url", None)
        if not url and paper:
            url = paper.pdf_url if is_pdf else paper.source_url
        if url and is_pdf:
            url = f"{str(url).partition('#')[0]}#page={chunk.page}"
        return cls(paper_id=chunk.paper_id, section=chunk.section, page=chunk.page,
                   end_page=getattr(chunk, "end_page", None), snippet=chunk.text[:500],
                   source_url=url)


class PaperAnalysis(BaseModel):
    """LLM-generated analysis grounded in retrieved paper chunks."""

    paper_id: str
    title: str
    question: str
    analysis: str
    provider: str
    model: str
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)


class PaperChatResponse(BaseModel):
    """One grounded follow-up response in a paper-scoped chat session."""

    session_id: str
    paper_id: str
    title: str
    question: str
    answer: str
    provider: str
    model: str
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
