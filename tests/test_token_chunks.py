from datetime import date

from src.models import Paper, ParsedPaper, Section
from src.processing.chunker import chunk_paper


def test_wordpieces_fit_with_special_tokens_and_preserve_tail(chunk_tokenizer):
    text = "astrophysics " * 25 + "tail"
    paper = Paper(paper_id="test", title="Title", abstract=text, published_date=date.today())
    parsed = ParsedPaper(paper_id="test", title="Title", pages=[], num_pages=1, sections=[
        Section(text=text, heading="Results", start_page=1, end_page=1)
    ])
    chunks = chunk_paper(paper, parsed, size=512, overlap=3)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for kind in ("abstract", "fulltext"):
        passages = [c for c in chunks if c.chunk_type == kind]
        assert len(passages) > 1
        assert passages[-1].text.endswith("tail")
        assert all(len(chunk_tokenizer(c.text)["input_ids"]) <= 16 for c in passages)
