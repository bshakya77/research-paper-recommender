"""Run the deterministic retrieval portion of the evaluation suite."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.retrieval import evaluate_retrieval, load_cases
from src.vectorstore import get_vectorstore


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval against a golden query set")
    parser.add_argument("--cases", required=True, help="Path to a JSON golden-case file")
    parser.add_argument("--json", action="store_true", help="Print machine-readable output")
    args = parser.parse_args()

    cases = load_cases(args.cases)
    store = get_vectorstore()
    results, summary = evaluate_retrieval(
        cases,
        lambda *, query, top_k, search_mode: store.search(
            query, top_k=top_k, chunk_type="abstract", search_mode=search_mode
        ),
    )

    payload = {"summary": summary, "cases": results}
    if args.json:
        print(json.dumps(payload, indent=2))
        return

    print(f"Cases: {summary['cases']}")
    print(f"Hit rate: {summary['hit_rate']:.1%}")
    print(f"MRR: {summary['mrr']:.3f}")
    for result in results:
        status = "PASS" if result["hit_at_k"] else "MISS"
        returned = ", ".join(result["returned_paper_ids"]) or "(none)"
        print(f"{status} {result['case_id']}: {returned}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
