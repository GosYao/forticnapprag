# FortiCNAPP Local RAG

Local Retrieval-Augmented-Generation over the FortiCNAPP markdown documentation. Uses LangChain (phase 1) + Streamlit. Local embeddings via `sentence-transformers`, hybrid retrieval with Chroma + BM25, swappable Claude / Gemini backends.

## Layout

```
src/
  config.py     # config.yaml + .env loader
  utils.py      # whitespace normalization, filename metadata parser
  ingest.py     # full rebuild (load -> split -> embed -> persist)
  sync.py       # incremental sync via langchain.indexes.index + SQLRecordManager
  fetcher.py    # upstream doc fetcher (URL strategy TBD)
  retriever.py  # Chroma + BM25 EnsembleRetriever
  llm.py        # Claude / Gemini provider factory
  chain.py      # LCEL RAG chain (retrieve -> prompt -> llm -> parser)
app.py          # Streamlit UI
scripts/
  resync.sh     # fetch -> git commit corpus -> incremental sync
  reindex.sh    # full rebuild from scratch
  smoke_test.py # headless retrieval sanity check
tests/          # pytest suite
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # fill in ANTHROPIC_API_KEY, GOOGLE_API_KEY
```

The corpus lives at `/Users/gyao/project/forticnapp_md/` (~3,131 markdown files). Make it a git repo so refreshes are versioned:

```bash
cd /Users/gyao/project/forticnapp_md
git init && git add -A && git commit -m "initial corpus"
```

## Build the index

First-time build (populates Chroma + the SQLRecordManager together):

```bash
python -m src.sync
```

Expect ~10K-12K chunks and 5-10 minutes on an M-series MacBook. Final `chroma_db/` ~25MB.

## Run the UI

```bash
streamlit run app.py
```

Sidebar: provider dropdown (Claude Haiku / Sonnet, Gemini Flash / Pro, retrieval-only), top-k slider, category filter.

## Refresh

When upstream FortiCNAPP docs change:

```bash
bash scripts/resync.sh
```

This fetches the latest docs, commits the diff to `forticnapp_md/.git`, and runs an incremental sync that only re-embeds changed files.

## Tests

```bash
pytest tests/
```

`tests/test_sync.py` verifies the incremental sync invariant: identical inputs result in zero re-embeds.

## Cost

Embedding and retrieval are local (free). Per-query LLM cost (top-k=8):

- Claude Haiku: ~$0.008
- Gemini Flash: ~$0.002
- Retrieval-only: $0
