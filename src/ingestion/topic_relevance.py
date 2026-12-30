"""Rerank HF's date-eligible candidates locally; never write to the paper index."""

from src.embedding import embed
from src.models import Paper


# A cosine-similarity cutoff, not a probability. Applied before the UI's top five.
MIN_TOPIC_SIMILARITY = 0.35


def rank_by_topic(query: str, candidates: list[Paper]) -> list[Paper]:
    if not candidates:
        return []

    # Give the paper's stated focus more weight than a mention in its abstract.
    titles = [p.title or p.abstract for p in candidates]
    abstracts = [p.abstract or p.title for p in candidates]
    vectors = embed([query.strip(), *titles, *abstracts])
    split = 1 + len(candidates)
    title_scores = vectors[1:split] @ vectors[0]
    abstract_scores = vectors[split:] @ vectors[0]
    scores = 0.6 * title_scores + 0.4 * abstract_scores
    ranked = sorted(zip(candidates, scores), key=lambda item: item[1], reverse=True)
    return [paper for paper, score in ranked if score >= MIN_TOPIC_SIMILARITY]
