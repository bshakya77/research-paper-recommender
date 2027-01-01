# Research Paper Recommender

A RAG-based application for discovering, analyzing, and chatting with recent AI/ML research papers from Hugging Face Daily Papers.

## System Architecture

![Research Paper Recommender updated architecture](docs/images/research-paper-recommender-architecture-v2.png)

## Technologies and RAG techniques

| Technique | How the application uses it |
|---|---|
| Tokenizer-aware chunking | Sentence Transformers' MiniLM tokenizer splits abstracts and sections into overlapping passages that fit the embedding model without losing their endings to truncation. |
| Hybrid retrieval | FAISS finds semantically similar passages; BM25 finds keyword matches. Reciprocal rank fusion (RRF) combines the two rankings for local search. |
| Incremental indexing | When a paper gains full text or its passages change, only that paper's embeddings are replaced. |
| Page-aware evidence | PyMuPDF page offsets follow each passage into the generated answer's source list, including page ranges for passages crossing a page break. |
| Conversational RAG | LangChain combines a follow-up question with recent user questions for retrieval, then supplies fresh evidence from the selected paper to the LLM. Groq is the primary generation provider, with Gemini as a fallback. |

## Quickstart

Use **Python 3.12** (tested locally with CPython 3.12.10 on Windows). The HF
search workflow was checked with Requests 2.34.2 and Pydantic 2.14.1. The same
environment has Streamlit 1.66.1, FAISS CPU 1.15.1, and sentence-transformers
6.2.0. These are reference versions, [requirements.txt](requirements.txt)
specifies lower bounds.

The commands below use Bash. On Windows you can run them in Git Bash.

```bash
# 1. Clone and set up environment
git clone https://github.com/bshakya77/research-paper-recommender.git
cd research-paper-recommender
python -m venv .venv
source .venv/bin/activate      # Windows Git Bash: source .venv/Scripts/activate
python -m pip install -r requirements.txt

# 2. Optional: create .env in the repository root and edit it locally.
# Public HF ingestion and indexing do not require a provider key.
# For analysis or chat, add GROQ_API_KEY=your-key or GEMINI_API_KEY=your-key.

# 3. Ingest the last 7 days of computer vision papers, downloading the top 10 by upvotes
python scripts/ingest.py --days 7 --top 10 --keyword "computer vision"

# 4. Build or incrementally update the FAISS index
python scripts/build_index.py

# Run a hybrid search; each result prints its score, indexed paper ID, and title.
python scripts/build_index.py --query "models for visual perception"

# 5. Copy an ID from those results and paste it at the prompt.
read -r -p "Indexed paper ID: " PAPER_ID
python scripts/analyze_paper.py --paper-id "$PAPER_ID"

# Ask a focused question about that paper
python scripts/analyze_paper.py --paper-id "$PAPER_ID" --question "What is its main contribution and evidence?"

# 6. Optional: chat with a paper; follow-up turns reuse this session's history
python scripts/chat_paper.py --paper-id "$PAPER_ID"

# For specific paper_id search
python -c "import sys; from src.vectorstore import FaissVectorStore; s=FaissVectorStore().load(); r=s.search('What approach does this paper use?', top_k=5, search_mode='hybrid', paper_id=sys.argv[1]); [print(x.chunk.paper_id, x.chunk.section, x.chunk.text[:100]) for x in r]" "$PAPER_ID"

# Use --rebuild when switching embedding models
python scripts/build_index.py --rebuild

# 7. Launch the app (Stage 7)
streamlit run app/main.py
```

The ingestion command keeps metadata for all distinct papers returned in the date
range, but downloads and parses PDFs only for the top `--top` papers by Hugging
Face upvotes (`10` by default). Papers with positive upvotes are selected first,
ordered by vote count and then ID. If fewer than `--top` unprocessed, upvoted
papers are available, the remaining slots are filled by the newest matching papers.
When `--keyword` is provided, every whole-word term must appear in the combined
title and abstract, in any order and ignoring case. For example, `computer vision`
matches “vision on a computer” but not “computer visionaries” alone. This same
filter applies to **Browse Daily Papers**, not **Search by topic**. Without
it, all papers are eligible. Use `--no-pdf` for metadata-only ingestion.

Indexing compares each requested paper's current chunks with its stored chunks.
When an abstract-only paper gains parsed full text, the next index run replaces
that paper's chunks. Unchanged papers keep their embeddings. Use
`python scripts/build_index.py --rebuild` when changing embedding models.

Titles with abstracts and full-text sections are split using the embedding model's
tokenizer. The default window is 240 content tokens with a 64-token overlap;
larger configured windows are capped to leave room for the model's special tokens.
Run the normal incremental index command to update older oversized passages.

Search combines FAISS semantic rankings with BM25 keyword rankings using
reciprocal rank fusion (RRF). This supports both conceptual queries and exact
technical terms. Call `FaissVectorStore.search(..., search_mode="semantic")` or
`search_mode="keyword"` to use one ranking method on its own; the default is
`search_mode="hybrid"`.

- `Semantic` ranks by embedding similarity.
- `Hybrid` combines semantic and keyword (BM25) rankings.
- `Keyword` uses BM25 alone.

Stage 5 analysis uses Groq as the primary provider and uses Gemini when Groq's
key is missing or Groq encounters rate limits, connection/timeouts, and
transient service errors. At least one provider key must be set. Configure:
`GROQ_API_KEY`, `GROQ_MODEL_ID`, `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), and
`GEMINI_MODEL_ID` (or `GOOGLE_MODEL_ID`) in `.env`. It retrieves evidence only
from the requested paper and returns the analysis with paper, section, and page
references plus the provider/model used. Authentication, permission, and
unrelated request errors are surfaced; a Groq `model_not_found` error triggers
Gemini fallback. The paper must already exist in the catalog and vector index.

Stage 6 provides LangChain follow-up chat through `scripts/chat_paper.py`. Each
turn retrieves fresh hybrid evidence from the selected paper and returns source
references. The bounded in-memory cache keeps up to six turns per session and
128 least-recently-used sessions; sessions are cleared when the process exits.
Enter `/exit` to end the chat.

In **Find papers on HF → Search by topic**, choose how to order the results:

| Option | What it does | When to use it |
|---|---|---|
| **Most relevant** (default) | Ranks titles and abstracts by similarity to your query, ignoring upvotes. It can return no confident match. | “Which papers are actually about my topic?” |
| **HF search order** | Preserves Hugging Face’s order without local reranking or a relevance cutoff. | “What did HF return, including papers the app might filter out?” |
| **Most upvoted** | Sorts topic candidates by community upvotes, keeping HF order for ties. Votes measure popularity, not citations or topic relevance. | “Which of these papers got the most community interest?” |

All three modes make one request and show up to five results after filtering by
publication date. **Most relevant** and **Most upvoted** request up to 20 candidates.
**HF search order** requests five by default, or up to 20 with a start date.
**Most relevant** uses MiniLM embeddings by default to compare your query with each
paper: **score = 0.60 × query–title cosine similarity + 0.40 × query–abstract cosine similarity**.
Scores below 0.35 are filtered out; the score is not a probability.

Leave **Published from** blank for no lower date limit, or select a start date to include papers published
from that day through today. **Published through (today)** is fixed and cannot be edited.
This is not an exhaustive date or popularity search across the Hub. Topic search
does not require every query word to appear. Selecting results does
not repeat the search. Only submitted selections are downloaded and indexed.

Alternatively, choose **Browse Daily Papers** to search an inclusive range of HF feature dates and rank
up to five matching Daily Papers by HF votes, latest feature date, or **Most cited**.
Most cited uses lifetime citation counts from Semantic Scholar, not HF upvotes.
Leave topic keywords blank in this mode to include all papers in the range.
Papers without a known count are excluded; a known zero is eligible. If needed,
set the optional `SEMANTIC_SCHOLAR_API_KEY` environment variable for API access. Select one
or all results and submit to download/parse PDFs and incrementally add chunks and
embeddings to FAISS. The UI also provides paper details, grounded analysis, and
paper-scoped follow-up chat with source references. Use the sidebar to switch
between workflows. `Reload paper index` refreshes an index rebuilt while the UI
process is running.

In **Paper workspace**, select an indexed paper and choose **Delete selected
paper** beside its links. After confirmation, the app removes the paper's FAISS
embeddings and chunks, catalog entry, parsed text, and downloaded PDF if present.

## Project Structure

```
src/
├── config.py          # Central settings (env vars, paths, model IDs)
├── models.py          # Pydantic data models
├── ingestion/         # HF feed fetch, PDF download & parse, dedup
├── processing/        # Chunking and text normalization
├── embedding.py       # Sentence Transformers wrapper
├── indexing.py        # Build or incrementally update the paper index
├── paper_management.py # Remove a paper and its local data
├── vectorstore.py     # FAISS build / persist / load and semantic/hybrid search
├── generation/        # Groq/Gemini provider fallback and grounded analysis 
├── chat/              # LangChain paper-scoped follow-up chat 
└── evaluation/        # Golden cases and retrieval evaluation helpers

app/                   # Streamlit UI 
scripts/               # Available: ingest.py, build_index.py, analyze_paper.py, chat_paper.py, evaluate.py
data/
├── raw/               # Downloaded PDFs 
├── parsed/            # Extracted JSON 
└── index/             # FAISS index files 
```

## Limitations

Use **Open** for unresolved issues, **In progress** once work begins, and
**Verified** after a check through the affected workflow passes.

| Priority | Issue | Fix and verification | Status |
|---|---|---|---|
| High | Users previously had to match every topic term to find HF papers. | **Search by topic** now uses native HF results without the app’s whole-word filter. A live search returned five papers; strict matching remains available in **Browse Daily Papers**. | Verified |
| High | Topic search lacked publication-date and popularity controls. | Accepted: optional start date through today, with optional upvote sorting. Checked inclusive boundaries, exclusion of out-of-range hits, and HF ordering for tied votes. | Verified |
| High | Native HF ordering can surface tangential papers; upvotes measure popularity, not topic fit. | Local semantic reranking and a similarity cutoff. Checked paraphrase, popular passing mention, unrelated query, and a live HF search. [UI regression](tests/test_topic_relevance.py) checks date filtering and abstention. Ranking is limited to the retrieved pool. | Verified |
| High | Word-based chunks could exceed MiniLM’s input limit, hiding evidence near the end. | [Token-window tests](tests/test_token_chunks.py) cover abstracts and full text. A legacy-index upgrade with MiniLM kept every passage within 256 tokens and retrieved the tail evidence first for a related query. | Verified |
| High | Incremental indexing previously skipped papers that gained full text. | [Regression test](tests/test_incremental_index.py): new and edited full text becomes searchable, unrelated vectors stay unchanged, and an unchanged run writes no chunks. | Verified |
| High | Page citations previously pointed to the section’s first page. | [PDF-to-chat test](tests/test_page_citations.py) verifies a later page and a passage spanning two pages in the Sources display. Incremental indexing upgrades older multi-page parses when the local PDF is available; without it, an older parse can only supply the section range. | Verified |
| High | Filtered semantic and hybrid search could miss eligible abstracts outside the global candidate pool. | Apply metadata filters before FAISS ranking. [Regression tests](tests/test_filtered_search.py) cover both modes, a specific paper, and no matches. | Verified |
| Medium | Blank or image-only PDFs previously appeared to have full text. | Ingestion checks the extracted body sections, not just whether the PDF opened. If no section contains at least six alphabetic characters, only the abstract is indexed; no OCR is performed. [Regression tests](tests/test_full_text_status.py) cover both ingestion paths and previously incorrect catalog flags. | Verified |
| Medium | A valid citation number does not guarantee the passage supports the claim. | Analysis and chat now check numeric citations against the current answer’s evidence, flag invalid labels and uncited answers, and link to the source when available (PDF links open at the passage’s first page). [Regression tests](tests/test_page_citations.py) cover invalid labels and page links. Claim-support and evidence-sufficiency checks remain open. | In progress |
| Medium | Separate writes could leave search vectors out of sync with paper and page metadata. | Index updates and deletions now share a writer lock. Vectors and metadata are published together in a versioned snapshot and their counts are checked. Existing indexes remain readable and migrate on the next index write, without re-embedding unchanged papers. [Regression tests](tests/test_index_snapshot.py) cover failed publication, overlapping builds, deletion, and legacy migration. | Verified |
| Medium | The previous Streamlit minimum allowed untested UI component APIs. | Pinned Streamlit to 1.66.1. Offline UI tests cover [HF topic search](tests/test_topic_relevance.py) and [navigation through a populated Paper workspace and Discover](tests/test_workspace_navigation.py). | Verified |

## Evaluation Suite

**Status: ✅ Done for the current pre-deployment scope.** The versioned golden
set, deterministic retrieval checks, answer-review rubric, regression coverage,
and UI workflow checks are in place. LangGraph is intentionally deferred; the
current pipeline is the system under evaluation. Provider operations and
staging performance measurements remain deployment-stage work.

| Area | Method and metric | Current coverage | Status |
|---|---|---|---|
| Retrieval relevance | Golden queries with hit rate, MRR, and later Recall@k/nDCG | [Local corpus preparation](scripts/prepare_local_evaluation.py), [golden cases](evaluation/cases.json), and [deterministic evaluator](scripts/evaluate.py); six cases achieved 100% hit rate and MRR 1.000 | Verified baseline |
| Citation and page accuracy | Valid citation labels, page mapping, source-link checks | [Page citation tests](tests/test_page_citations.py) cover page ranges, links, and invalid labels | Partial |
| Ingestion and index integrity | Full-text detection, incremental updates, deletion, snapshot consistency | [Regression tests](tests/test_full_text_status.py), [incremental indexing](tests/test_incremental_index.py), and [snapshot tests](tests/test_index_snapshot.py) are in place | Verified |
| UI workflows | Streamlit smoke tests, then Playwright staging smoke tests | [Offline UI tests](tests/test_topic_relevance.py) and [workspace navigation](tests/test_workspace_navigation.py) are in place; browser smoke tests remain | Partial |
| Answer quality | Grounded generation, deterministic citation checks, and human claim-support review | [Answer cases and rubric](evaluation/answers.json) plus [answer evaluator](scripts/evaluate_answers.py) are ready; generated answers require rubric scoring | Ready for review |
| Provider resilience | Mocked fallback failures plus staging checks for rate limits and timeouts | Not yet covered by the evaluation suite | Planned |
| Performance and cost | Staging latency, error rate, and provider-cost measurements | Requires a staging deployment | Planned |

The first evaluation command is:

```bash
python scripts/evaluate.py --cases evaluation/cases.json
```

Prepare the sample corpus first, then run the retrieval baseline:

```bash
python scripts/prepare_local_evaluation.py
python scripts/evaluate.py --cases evaluation/cases.json
```

## Stage Roadmap

| Stage | Focus | Status |
|---|---|---|
| 1 | Ingest HF Daily Papers metadata | ✅ Implemented |
| 2 | Download and parse PDFs | ✅ Implemented |
| 3 | Build FAISS retrieval index | ✅ Implemented |
| 4 | Semantic/hybrid search + date filters | ✅ Implemented |
| 5 | Groq analysis with Gemini fallback | ✅ Implemented |
| 6 | LangChain paper-scoped follow-up chat with bounded memory | ✅ Implemented |
| 7 | Streamlit UI | ✅ Implemented |
| 8 | Evaluation suite | ✅ Done |
| 9 | Staging deployment + monitoring | 🔜 Next |
| 10 | Public beta deployment + documentation | 🔜 Next |

## Deployment

The application is deployable as a Streamlit app. The recommended first public
target is **Streamlit Community Cloud**.

1. Push this repository to GitHub, including `data/papers.json`, the generated
   files under `data/index/` and `data/parsed/`, and the application source.
   Large downloaded PDFs under `data/raw/` remain local and are intentionally
   excluded from Git.
2. Create a new app in Streamlit Community Cloud using `app/main.py` as the
   entry point and the repository's `main` branch.
3. Add the secrets `GROQ_API_KEY` and `GEMINI_API_KEY` in the app settings.
   `HF_API_TOKEN` is optional for public Hugging Face endpoints. The app can
   load the indexed corpus without LLM secrets, but analysis and paper chat
   require at least one configured provider.
4. After deployment, verify the **Find papers on HF**, **Paper workspace**, and
   **Discover** workflows against the public URL before calling the deployment
   a beta release.

The expected Streamlit entry point is:

```text
app/main.py
```
