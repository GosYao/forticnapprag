# Build Procedure — FortiCNAPP Local RAG

A chronological record of how this project was built, including the bug we hit and how we resolved it. Useful as a postmortem and as the source material for the workshop in `WORKSHOP.md`.

## 0. Inputs

- **Corpus**: 3,131 markdown files at `/Users/gyao/project/forticnapp_md/` (~22 MB), spanning 8 categories. Filenames follow `latest_<category>_<doc_id>_<slug>.md`.
- **Project dir**: `/Users/gyao/project/forticnapprag/` (started empty).
- **Goals** (in priority order): learn RAG with standard tools (LangChain), keep search local, cost/token efficient, swappable Claude/Gemini, browsable Streamlit UI, manual `resync.sh` to refresh from upstream.

## 1. Plan

The full plan is in `/Users/gyao/.claude/plans/polymorphic-marinating-kahn.md`. Sections covered: context, architecture, project layout, dependencies, module-by-module detail, doc-lifecycle / change-tracking layer, phase-1 execution order, phase 1.5 polishing, phase 2 (LangGraph), verification, cost.

Stack (locked in during planning):

| Layer | Choice |
|---|---|
| Language | Python 3.14 |
| Framework | LangChain 1.x (+ `langchain_classic` shim for `index()` and `EnsembleRetriever`) |
| Doc loader | `pathlib.Path.glob` + custom `normalize_whitespace` |
| Splitter | `MarkdownHeaderTextSplitter` → `RecursiveCharacterTextSplitter` |
| Embeddings | `HuggingFaceEmbeddings(BAAI/bge-small-en-v1.5)` on MPS |
| Vector store | `Chroma` (persistent local) |
| Hybrid retrieval | `EnsembleRetriever(Chroma, BM25Retriever)` weights `[0.6, 0.4]` |
| LLM providers | `ChatAnthropic`, `ChatGoogleGenerativeAI` |
| Index sync | `langchain_classic.indexes.index` + `SQLRecordManager` |
| UI | Streamlit |
| Doc fetcher | `httpx` + `beautifulsoup4` + `markdownify` |
| Doc versioning | `git init` on `forticnapp_md/` |

## 2. Step-by-step build log

### 2.1 Project skeleton

```bash
mkdir -p src scripts tests
```

Wrote: `requirements.txt`, `.env.example`, `.gitignore`, `config.yaml`, `src/__init__.py`, `tests/__init__.py`.

### 2.2 Virtualenv + dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Notable installed versions: `langchain 1.2.15`, `langchain-classic 1.0.4`, `langchain-core 1.3.2`, `chromadb 1.5.8`, `sentence-transformers 5.4.1`, `streamlit 1.56.0`, `torch 2.11.0`. Install was clean on Python 3.14.3.

### 2.3 Config + utils + first tests

Wrote `src/config.py` (yaml + dotenv loader) and `src/utils.py` (`normalize_whitespace`, `parse_filename_metadata`).

`tests/test_utils.py` covers four whitespace cases and three filename-parsing cases. `pytest tests/test_utils.py` → 7/7 pass.

### 2.4 Ingestion pipeline (`src/ingest.py`)

Pipeline: `load_raw_documents` → `split_documents` → `build_indexes`. Two-stage splitter:

1. `MarkdownHeaderTextSplitter` on `#`/`##`/`###` (headers preserved as metadata).
2. `RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)` on each section.

Per-chunk metadata: `{source, category, doc_id, slug, h1, h2, h3, chunk_index}`.

### 2.5 Retriever, LLM factory, RAG chain

- `src/retriever.py` — module-level caches for embeddings/Chroma/BM25, hybrid `EnsembleRetriever` with optional category filter.
- `src/llm.py` — `get_llm(provider_key)` returns the right `ChatAnthropic` or `ChatGoogleGenerativeAI` based on `config.yaml`.
- `src/chain.py` — LCEL chain: retriever → format_context → prompt → llm → `StrOutputParser`. Returns `{answer, docs}` so the UI can show citations.

### 2.6 Streamlit UI (`app.py`)

Sidebar: provider dropdown (Claude/Gemini/retrieval-only), top-k slider, category multiselect. Chat area uses `st.chat_input` and persists history in `st.session_state`. Each answer renders a "Sources (N)" expander with chunk previews.

### 2.7 Sync (`src/sync.py`)

Uses `langchain_classic.indexes.index()` + `SQLRecordManager` for incremental upsert. Initial config: `cleanup="incremental"`, default `batch_size`.

### 2.8 Fetcher skeleton (`src/fetcher.py`)

Idempotent contract written:

- `discover_doc_urls()` returns `[{url, category, doc_id, slug}, ...]`.
- For each: fetch HTML → `markdownify` → `normalize_whitespace` → sha256 → write only if different.
- Write `manifest.json` with `{file: {url, sha256, fetched_at}}`.
- Detect upstream deletions (in old manifest, missing this run) and remove locally.

`discover_doc_urls()` body is `NotImplementedError` — actual URL strategy fills in once we inspect the FortiCNAPP docs site.

### 2.9 Scripts

- `scripts/resync.sh` — fetcher → git commit on corpus → sync. The single command to refresh.
- `scripts/reindex.sh` — wipe + full rebuild from scratch.
- `scripts/smoke_test.py` — non-UI retrieval check.

### 2.10 Sync test fixtures

`tests/test_sync.py` covers four invariants on a tiny fixture corpus:
1. First run adds all chunks.
2. Identical second run skips all.
3. Modifying one source file re-embeds only that one.
4. Deleting one source file propagates the deletion.

### 2.11 LangChain 1.x import migration

LangChain 1.x moved `langchain.indexes` and `langchain.retrievers` to the `langchain_classic` namespace. We patched two imports:

```python
from langchain_classic.indexes import index, SQLRecordManager
from langchain_classic.retrievers import EnsembleRetriever
```

### 2.12 Corpus git init

```bash
cd /Users/gyao/project/forticnapp_md
git init -q
git config user.email "forticnapprag@local"
git config user.name "forticnapprag"
git add -A
git commit -q -m "initial corpus snapshot (3,131 docs)"
# 50af6d0 initial corpus snapshot (3,131 docs)
```

### 2.13 Initial index build

```bash
python -m src.sync
```

Output:

```
loaded 3131 source files
produced 13967 chunks
sync: {'num_added': 13967, 'num_updated': 0, 'num_skipped': 0, 'num_deleted': 0}
bm25 pickle: ./chroma_db/bm25_docs.pkl (13967 chunks)
```

Sizes after first build: `chroma_db/` 93 MB, `record_manager.sqlite3` 10 MB. Wall time ~6 min on M-series MPS. Largest single source: `latest_lql-reference_771173_datasource-metadata.md` → 571 chunks.

## 3. The bug: idempotency wasn't clean

### 3.1 Symptom

A second `python -m src.sync` (no source changes) reported:

```
sync: {'num_added': 1028, 'num_updated': 0, 'num_skipped': 12939, 'num_deleted': 1028}
```

Reproduced on the third run with the same numbers. So 1,028 chunks (~7%) were re-embedded on every refresh.

### 3.2 Investigation

1. Wrote a same-process determinism test for `split_documents`. Verdict: `len_a==len_b==13967, diffs=0`. Splitting is deterministic.
2. Wrote a same-process hash test using `_calculate_hash` + `_hash_nested_dict` on every chunk. Verdict: 0 hash diffs. Hashing is deterministic.
3. Counted chunks per source. Top sources: 571, 85, 71, 51, 42 chunks each.
4. Re-read the docstring for `index()` carefully:

> In incremental mode, if documents associated with a particular source id appear across different batches, the indexing API will do some redundant work. This will still result in the correct end state of the index, but will unfortunately not be 100% efficient.

That's the smoking gun — default `batch_size=100`, so any source with >100 chunks crosses batch boundaries. The 571-chunk file alone explains most of the churn.

### 3.3 First fix attempt: bump `batch_size` to 2000

Result: churn dropped from 1,028 → 75. Some sources still spanning batches. Bumping further would require `batch_size >= total_chunks` (defeats the purpose of batching).

### 3.4 Second fix: `cleanup="scoped_full"`

Switched to `scoped_full` (cleanup runs once at end of pass instead of per-batch). Idempotency went clean (`num_added=0, num_skipped=13967`), but the sync test for source deletion failed — `scoped_full` only cleans up source IDs **seen during indexing**, so when a file is removed from the corpus its chunks aren't deleted.

### 3.5 Final fix: `cleanup="full"`

`full` deletes any chunk not seen in the current run, which is the right behavior when the loader returns the entire corpus every time (which ours does). Cleanup still runs once at end-of-pass, so multi-batch sources don't cycle.

```python
result = index(
    chunks,
    record_manager,
    vectorstore,
    cleanup="full",
    source_id_key="source",
    batch_size=CFG["sync"]["batch_size"],  # 2000
)
```

### 3.6 Verification after fix

| Check | Result |
|---|---|
| First sync (clean DB) | `num_added=13967, skipped=0, deleted=0` |
| Second sync (no changes) | `num_added=0, skipped=13967, deleted=0`, ~10 s |
| `pytest tests/` | 11/11 pass (utils 7, sync 4) |
| Smoke test queries (5) | All return topically-relevant docs |

### 3.7 What we learned

- Idempotency of an indexer is a property worth testing directly. The first build "succeeded" but was silently inefficient.
- LangChain's `index()` has three cleanup modes — pick based on whether your loader returns a **complete** dataset or only a **subset**:
  - `incremental` — partial datasets, cleanup per batch (multi-batch source caveat).
  - `scoped_full` — partial datasets, cleanup at end (no source deletion handling).
  - `full` — complete datasets, cleanup at end (handles source deletion).
- For a "scrape the entire docs site every time" workflow, `full` is the right choice.

## 4. Final state

```
/Users/gyao/project/forticnapprag/        # phase-1 commit 17ed4e6
├── README.md
├── requirements.txt
├── .env.example          # ANTHROPIC_API_KEY=, GOOGLE_API_KEY=
├── .gitignore
├── config.yaml           # all knobs (chunk size, top_k, providers, batch_size)
├── src/
│   ├── config.py
│   ├── utils.py
│   ├── ingest.py
│   ├── sync.py           # cleanup="full", batch_size=2000
│   ├── retriever.py
│   ├── llm.py
│   ├── chain.py
│   └── fetcher.py        # discover_doc_urls() = NotImplementedError stub
├── app.py                # Streamlit UI
├── scripts/
│   ├── resync.sh
│   ├── reindex.sh
│   └── smoke_test.py
├── tests/
│   ├── test_utils.py     # 7 cases
│   └── test_sync.py      # 4 invariants
├── chroma_db/            # 114 MB (gitignored)
└── record_manager.sqlite3 # 10 MB (gitignored)

/Users/gyao/project/forticnapp_md/        # corpus repo, commit 50af6d0
├── .git/
└── *.md                  # 3,131 files
```

Per-query cost estimate (top-k=8): Claude Haiku ~$0.008, Gemini Flash ~$0.002, retrieval-only $0.

## 5. Deferred work

| Item | Why deferred |
|---|---|
| `discover_doc_urls()` body | Need to inspect FortiCNAPP docs site (sitemap? category index? auth required?) before deciding strategy |
| Phase 1.5: cross-encoder reranker | High ROI but optional; only needed if retrieval quality is insufficient |
| Phase 2: LangGraph agentic RAG | Build after phase 1.5 stabilizes |
| MCP server wrapper | Stretch goal — exposes the retriever as an MCP tool for Claude Code |
| Scheduled `launchd`/`cron` resync | Only add if manual `resync.sh` becomes a chore |
