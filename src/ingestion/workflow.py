"""Reusable Stage 1–2 workflows for the CLI and Streamlit UI."""

from dataclasses import dataclass
from datetime import date, timedelta
import os
import re

import requests

from src.ingestion.deduplicator import deduplicate, load_catalog, save_catalog
from src.ingestion.hf_feed import fetch_daily_papers_for_date
from src.ingestion.pdf_downloader import download_pdf
from src.ingestion.pdf_parser import load_parsed, parse_pdf, save_parsed
from src.models import Paper, ParsedPaper


NO_READABLE_TEXT = "Abstract only — no readable PDF text."


def update_full_text_status(paper: Paper, parsed: ParsedPaper | None) -> None:
    paper.full_text_available = parsed is not None and parsed.has_readable_body
    if paper.full_text_available:
        paper.full_text_error = None
    elif parsed is not None:
        paper.full_text_error = NO_READABLE_TEXT


def ingest_pdf(paper: Paper) -> None:
    """Reuse readable parses; retry failed or unreadable parses on ingestion."""
    update_full_text_status(paper, load_parsed(paper.paper_id))
    if paper.full_text_available:
        return
    pdf = download_pdf(paper)
    if pdf is None:
        return
    try:
        parsed = parse_pdf(pdf, paper.paper_id, paper.title)
        save_parsed(parsed)
        update_full_text_status(paper, parsed)
    except Exception as exc:
        paper.full_text_error = f"parse_error: {exc}"


@dataclass
class PaperSearchReport:
    papers: list[Paper]
    fetched_count: int
    matched_count: int
    failed_dates: list[str]
    citation_counts: dict[str, int] | None = None


@dataclass
class PaperIngestionReport:
    selected_count: int
    full_text_count: int
    failures: dict[str, str]


def matches_keyword(paper_title: str, abstract: str, keyword: str) -> bool:
    terms = set(re.findall(r"\w+", keyword.casefold()))
    paper_terms = set(re.findall(r"\w+", f"{paper_title}\n{abstract}".casefold()))
    return bool(terms) and terms.issubset(paper_terms)


def fetch_citation_counts(papers: list[Paper]) -> dict[str, int]:
    """Semantic Scholar's batch endpoint returns records in input order."""
    counts = {}
    api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
    for offset in range(0, len(papers), 500):
        batch = papers[offset:offset + 500]
        try:
            response = requests.post(
                "https://api.semanticscholar.org/graph/v1/paper/batch",
                params={"fields": "citationCount"},
                json={"ids": [f"ARXIV:{paper.paper_id}" for paper in batch]},
                headers={"x-api-key": api_key} if api_key else {},
                timeout=30,
            )
            response.raise_for_status()
            records = response.json()
        except requests.RequestException:
            continue
        if not isinstance(records, list) or len(records) != len(batch):
            continue
        for paper, record in zip(batch, records):
            count = record.get("citationCount") if isinstance(record, dict) else None
            if type(count) is int and count >= 0:
                counts[paper.paper_id] = count
    return counts


def rank_papers(papers: list[Paper], limit: int, ranking: str = "votes",
                citation_counts: dict[str, int] | None = None) -> list[Paper]:
    """Rank papers by votes (newest fill) or newest date, matching Stage 1 rules."""
    if limit < 1:
        raise ValueError("Result limit must be at least 1")
    if ranking == "citations":
        counts = citation_counts or {}
        return sorted(
            (paper for paper in papers if paper.paper_id in counts),
            key=lambda paper: (-counts[paper.paper_id], paper.paper_id),
        )[:limit]
    if ranking == "latest":
        return sorted(
            papers,
            key=lambda paper: (-paper.published_date.toordinal(), -paper.hf_votes, paper.paper_id),
        )[:limit]
    if ranking != "votes":
        raise ValueError("ranking must be 'votes', 'latest', or 'citations'")

    voted = sorted(
        (paper for paper in papers if paper.hf_votes > 0),
        key=lambda paper: (-paper.hf_votes, paper.paper_id),
    )[:limit]
    selected_ids = {paper.paper_id for paper in voted}
    if len(voted) < limit:
        voted.extend(sorted(
            (paper for paper in papers if paper.paper_id not in selected_ids),
            key=lambda paper: (-paper.published_date.toordinal(), paper.paper_id),
        )[:limit - len(voted)])
    return voted


def search_daily_papers(start_date: date, end_date: date, keyword: str,
                        limit: int = 5, ranking: str = "votes", *,
                        fetch_day=None) -> PaperSearchReport:
    """Search a date range and rank matching HF Daily Papers like Stage 1."""
    if start_date > end_date:
        raise ValueError("Start date must be on or before end date")
    if limit < 1:
        raise ValueError("Result limit must be at least 1")
    if ranking not in {"votes", "latest", "citations"}:
        raise ValueError("ranking must be 'votes', 'latest', or 'citations'")
    keyword = keyword.strip()
    if not keyword and ranking != "citations":
        raise ValueError("Enter a topic keyword")

    fetched: list[Paper] = []
    failed_dates = []
    current = start_date
    while current <= end_date:
        try:
            fetched.extend((fetch_day or fetch_daily_papers_for_date)(current))
        except requests.RequestException:
            failed_dates.append(current.isoformat())
        current += timedelta(days=1)

    matched = [
        paper for paper in deduplicate(fetched)
        if not keyword or matches_keyword(paper.title, paper.abstract, keyword)
    ]

    catalog = load_catalog()
    for paper in matched:
        existing = catalog.get(paper.paper_id)
        if existing:
            paper.hf_votes = max(paper.hf_votes, existing.hf_votes)
            # Preserve prior ingestion state while refreshing feed metadata.
            paper.full_text_available = existing.full_text_available
            paper.full_text_error = existing.full_text_error
            update_full_text_status(paper, load_parsed(paper.paper_id))
        catalog[paper.paper_id] = paper
    if matched:
        save_catalog(catalog)

    counts = fetch_citation_counts(matched) if ranking == "citations" else None
    ranked = rank_papers(matched, limit, ranking, counts)

    return PaperSearchReport(
        papers=ranked,
        fetched_count=len(fetched),
        matched_count=len(matched),
        failed_dates=failed_dates,
        citation_counts=counts,
    )


def ingest_selected_papers(paper_ids: list[str], candidates: tuple[Paper, ...] = ()) -> PaperIngestionReport:
    """Download and parse selected papers, recording per-paper failures."""
    catalog = load_catalog()
    for paper in candidates:
        if paper.paper_id in paper_ids:
            catalog.setdefault(paper.paper_id, paper)
    failures: dict[str, str] = {}
    for paper_id in dict.fromkeys(paper_ids):
        paper = catalog.get(paper_id)
        if paper is None:
            failures[paper_id] = "Paper metadata is missing from the catalog"
            continue

        ingest_pdf(paper)
        if not paper.full_text_available:
            failures[paper_id] = paper.full_text_error or "PDF download failed"

    save_catalog(catalog)
    return PaperIngestionReport(
        selected_count=len(set(paper_ids)),
        full_text_count=sum(
            1 for paper_id in set(paper_ids)
            if paper_id in catalog and catalog[paper_id].full_text_available
        ),
        failures=failures,
    )
