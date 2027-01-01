"""Deterministic retrieval evaluation against a small golden query set."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

VALID_SEARCH_MODES = frozenset({"hybrid", "semantic", "keyword"})


@dataclass(frozen=True)
class RetrievalCase:
    """One query and the paper IDs that are acceptable answers."""

    case_id: str
    query: str
    expected_paper_ids: tuple[str, ...]
    top_k: int = 5
    search_mode: str = "hybrid"

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "RetrievalCase":
        required = {"case_id", "query", "expected_paper_ids"}
        missing = required - raw.keys()
        if missing:
            raise ValueError(f"Evaluation case is missing: {', '.join(sorted(missing))}")

        case_id = str(raw["case_id"]).strip()
        query = str(raw["query"]).strip()
        expected = tuple(str(paper_id).strip() for paper_id in raw["expected_paper_ids"])
        top_k = int(raw.get("top_k", 5))
        search_mode = str(raw.get("search_mode", "hybrid")).strip().lower()

        if not case_id or not query or not expected or any(not paper_id for paper_id in expected):
            raise ValueError("Evaluation cases require non-empty case_id, query, and paper IDs")
        if top_k < 1:
            raise ValueError("Evaluation case top_k must be at least 1")
        if search_mode not in VALID_SEARCH_MODES:
            allowed = ", ".join(sorted(VALID_SEARCH_MODES))
            raise ValueError(f"search_mode must be one of: {allowed}")

        return cls(case_id, query, expected, top_k, search_mode)


def load_cases(path: str | Path) -> tuple[RetrievalCase, ...]:
    """Load and validate a JSON list of golden retrieval cases."""

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Evaluation case file must contain a JSON list")
    return tuple(RetrievalCase.from_mapping(case) for case in raw)


def ranked_paper_ids(results: Sequence[Any]) -> list[str]:
    """Collapse chunk results to unique paper IDs while preserving rank order."""

    paper_ids: list[str] = []
    for result in results:
        chunk = result.get("chunk") if isinstance(result, Mapping) else getattr(result, "chunk", None)
        paper_id = chunk.get("paper_id") if isinstance(chunk, Mapping) else getattr(chunk, "paper_id", None)
        if paper_id and paper_id not in paper_ids:
            paper_ids.append(str(paper_id))
    return paper_ids


def reciprocal_rank(ranked_ids: Sequence[str], expected_ids: Sequence[str]) -> float:
    """Return the reciprocal rank of the first acceptable paper, or zero."""

    expected = set(expected_ids)
    for rank, paper_id in enumerate(ranked_ids, start=1):
        if paper_id in expected:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(
    cases: Sequence[RetrievalCase],
    search: Callable[..., Sequence[Any]],
) -> tuple[list[dict[str, Any]], dict[str, float | int]]:
    """Evaluate cases using a search callable compatible with ``FaissVectorStore.search``."""

    results: list[dict[str, Any]] = []
    for case in cases:
        hits = search(query=case.query, top_k=case.top_k, search_mode=case.search_mode)
        ranked_ids = ranked_paper_ids(hits)
        score = reciprocal_rank(ranked_ids, case.expected_paper_ids)
        results.append({
            "case_id": case.case_id,
            "hit_at_k": score > 0,
            "reciprocal_rank": score,
            "expected_paper_ids": list(case.expected_paper_ids),
            "returned_paper_ids": ranked_ids[:case.top_k],
        })

    count = len(results)
    summary = {
        "cases": count,
        "hit_rate": sum(result["hit_at_k"] for result in results) / count if count else 0.0,
        "mrr": sum(result["reciprocal_rank"] for result in results) / count if count else 0.0,
    }
    return results, summary
