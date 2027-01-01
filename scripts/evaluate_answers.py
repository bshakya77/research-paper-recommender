"""Generate and perform deterministic checks for the answer-quality cases."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generation.analysis import analyze_paper


_CITATION_LABEL = re.compile(r"\[(\d+)\]")


def evaluate_case(case: dict) -> dict:
    started = time.perf_counter()
    result = analyze_paper(case["paper_id"], question=case["question"])
    answer = result.analysis
    labels = [int(label) for label in _CITATION_LABEL.findall(answer)]
    evidence_count = len(result.evidence_refs)
    invalid_labels = [label for label in labels if not 1 <= label <= evidence_count]
    automatic = {
        "answer_present": bool(answer.strip()),
        "evidence_present": evidence_count > 0,
        "citation_present": bool(labels),
        "citation_labels_in_range": not invalid_labels,
        "invalid_source_marker_absent": "invalid source:" not in answer,
        "no_citation_warning_absent": "No numbered source was cited" not in answer,
    }
    return {
        "case_id": case["case_id"],
        "paper_id": result.paper_id,
        "question": result.question,
        "provider": result.provider,
        "model": result.model,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "answer": answer,
        "evidence": [
            {
                "section": ref.section,
                "page_label": ref.page_label,
                "snippet": ref.snippet,
            }
            for ref in result.evidence_refs
        ],
        "expected_concepts": case["expected_concepts"],
        "acceptable_evidence": case["acceptable_evidence"],
        "citation_labels": labels,
        "invalid_citation_labels": invalid_labels,
        "automated_checks": automatic,
        "manual_review": {
            "claim_support": None,
            "citation_validity": None,
            "page_accuracy": None,
            "completeness": None,
            "abstention": None,
            "score": None,
            "notes": "",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate grounded paper-analysis answers")
    parser.add_argument("--cases", default="evaluation/answers.json")
    parser.add_argument("--output", default="evaluation/answer_results.json")
    args = parser.parse_args()

    payload = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    results = []
    for case in payload["cases"]:
        try:
            results.append(evaluate_case(case))
            print(f"PASS generated {case['case_id']}")
        except Exception as exc:
            results.append({
                "case_id": case["case_id"],
                "paper_id": case["paper_id"],
                "question": case["question"],
                "error": f"{type(exc).__name__}: {exc}",
                "automated_checks": {},
                "manual_review": {"score": None, "notes": "Generation failed"},
            })
            print(f"ERROR {case['case_id']}: {exc}")

    output = {
        "rubric_version": payload["rubric_version"],
        "generated_cases": len(results),
        "successful_cases": sum("answer" in result for result in results),
        "provider_counts": dict(Counter(
            result["provider"] for result in results if "provider" in result
        )),
        "results": results,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "generated_cases": output["generated_cases"],
        "successful_cases": output["successful_cases"],
        "provider_counts": output["provider_counts"],
        "output": str(output_path),
    }, indent=2))


if __name__ == "__main__":
    main()
