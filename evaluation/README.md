# Evaluation Suite

The evaluation suite uses a small, versioned golden set rather than live Hugging
Face results. Each case records a query and one or more acceptable paper IDs.
This keeps retrieval scores reproducible as the index and ranking code change.

## Prepare the golden set

1. Run `python scripts/prepare_local_evaluation.py` to parse and index the six
   sample PDFs in `docs/research_papers`.
2. Review or extend `cases.json` with representative questions and acceptable
   results from that corpus.
3. Add cases for paraphrases, exact technical terms, date filters, paper-scoped
   evidence, and queries where no confident match is expected.

`answers.json` pairs the same cases with answer questions, expected concepts,
acceptable evidence locations, and a five-criterion manual review rubric.

Generate answer-review records with:

```bash
python scripts/evaluate_answers.py
```

This performs automated citation and evidence checks, but leaves the rubric
scores blank for human review. It writes the generated answers to
`evaluation/answer_results.json`.

## Run retrieval evaluation

```bash
python scripts/evaluate.py --cases evaluation/cases.json
```

The first evaluator reports hit rate and mean reciprocal rank (MRR). It is
deliberately independent of an LLM so retrieval regressions can be detected
without provider cost or answer-generation variability.

## Current baseline

The six sample papers in `docs/research_papers` are indexed under stable local
IDs and evaluated by `cases.json`. The current run returned the expected paper
at rank 1 for all six queries:

| Cases | Hit rate | MRR |
|---:|---:|---:|
| 6 | 100% | 1.000 |

This is a small, corpus-specific baseline. It should be expanded with
paraphrases, hard negatives, date-filter cases, and no-match cases before
public deployment.

## Evaluation layers

- **Retrieval:** hit rate, MRR, and later Recall@k/nDCG on the golden set.
- **Grounding:** valid citation labels, page mapping, and human claim-support
  review for a sample of generated answers.
- **Index integrity:** existing regression tests for incremental updates,
  deletion, snapshot publication, and legacy migration.
- **UI workflow:** existing Streamlit `AppTest` coverage, followed by Playwright
  smoke tests against a staging deployment.
- **Operations:** provider fallback, latency, rate limits, and cost measured in
  staging before public deployment.

## Manual answer-review rubric

Review a fixed sample of generated answers after retrieval metrics pass:

| Criterion | Pass rule |
|---|---|
| Claim support | The cited passage directly supports the claim, or the answer clearly labels uncertainty. |
| Citation validity | Every numbered citation resolves to an evidence item from the current turn. |
| Page accuracy | The displayed page or page range contains the cited passage. |
| Completeness | The answer addresses the question without omitting a material limitation in the evidence. |
| Abstention | The answer says when the indexed evidence is insufficient instead of inventing a result. |
