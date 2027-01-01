"""Add the sample PDFs in docs/research_papers to the local evaluation corpus."""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pymupdf

from src.config import settings
from src.indexing import build_index
from src.ingestion.deduplicator import load_catalog, save_catalog
from src.ingestion.pdf_parser import parse_pdf, save_parsed
from src.ingestion.workflow import update_full_text_status
from src.models import Paper


PAPER_METADATA = (
    ("Fiaz et al.", "local-fiaz-2025", "A Systematic Review of Federated and Cloud Computing Approaches for Predicting Mental Health Risks", 2025),
    ("He et al.", "local-he-2025", "NeuroSymAD: A Neuro-Symbolic Framework for Interpretable Alzheimer's Disease Diagnosis", 2025),
    ("Jha et al. - 2017", "local-jha-2017", "Diagnosis of Alzheimer's Disease Using Dual-Tree Complex Wavelet Transform, PCA, and Feed-Forward Neural Network", 2017),
    ("Jha et al. - 2021", "local-jha-2021", "Real-Time Polyp Detection, Localization and Segmentation in Colonoscopy Using Deep Learning", 2021),
    ("Khanal et al.", "local-khanal-2024", "Prevalence and covariates of depression among older adults in Nepal: A systematic review and meta-analysis", 2024),
    ("Niraula et al.", "local-niraula-2026", "Prevalence and Contributing Factors of Depression Among the Older Adults in Sundarharaincha Municipality of Eastern Nepal", 2026),
)


def _abstract_from_pdf(path: Path) -> str:
    with pymupdf.open(path) as document:
        text = "\n".join(page.get_text() for page in document[:2])
    normalized = re.sub(r"\s+", " ", text).strip()
    match = re.search(
        r"\babstract\b\s+(.*?)(?=\s+(?:keywords?|introduction|1\s+introduction)\b)",
        normalized,
        flags=re.IGNORECASE,
    )
    return (match.group(1) if match else normalized)[:5000].strip()


def prepare(directory: Path) -> list[str]:
    settings.ensure_dirs()
    catalog = load_catalog()
    paper_ids: list[str] = []
    for prefix, paper_id, title, year in PAPER_METADATA:
        matches = sorted(directory.glob(f"{prefix}*.pdf"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected one PDF beginning with {prefix!r}, found {len(matches)}")
        pdf = matches[0]
        paper = catalog.get(paper_id) or Paper(
            paper_id=paper_id,
            title=title,
            abstract=_abstract_from_pdf(pdf),
            published_date=date(year, 1, 1),
        )
        parsed = parse_pdf(pdf, paper_id, title)
        save_parsed(parsed)
        update_full_text_status(paper, parsed)
        catalog[paper_id] = paper
        paper_ids.append(paper_id)

    save_catalog(catalog)
    report = build_index(paper_ids=paper_ids)
    print(
        f"Prepared {len(paper_ids)} local papers; added {report.added_chunks} chunks "
        f"({report.total_chunks} total chunks across {report.total_papers} papers)"
    )
    return paper_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare local sample papers for evaluation")
    parser.add_argument("--directory", type=Path, default=Path("docs/research_papers"))
    args = parser.parse_args()
    prepare(args.directory)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))
