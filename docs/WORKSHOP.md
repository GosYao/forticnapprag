# Hands-On Workshop — Build Your Own Local RAG

A 9-module curriculum that takes a student with **zero prior exposure** to LangChain, embeddings, vector databases, or Streamlit and walks them all the way to the working FortiCNAPP RAG in this repo. Total time: ~8–10 hours of instruction + exercises. Can be run as a 1-day intensive or split across 3 evenings.

Each module follows the same shape:

> **Goal** — what the student can do after  
> **Concepts** — vocabulary they need first (explained from scratch)  
> **Code walkthrough** — the file(s) we build or read together  
> **Exercise** — they type code and run it  
> **Checkpoint** — a verifiable result before moving on

The reference solution is the codebase in this repo. Encourage students to *write code along with you*, not copy-paste — the whole point is to build the pipeline by hand at least once.

---

## Pre-flight (15 min)

What the student needs in advance:
- A Mac (or Linux) with terminal access.
- Python 3.11+ installed (`python3 --version` to check).
- A code editor they're comfortable with (VS Code is fine).
- Optional: an Anthropic API key (we'll use $0.50 of credit at most). Without one, students still complete 8 of 9 modules — only the LLM-answer step needs a key.

The instructor pre-creates a tarball of ~50 sample markdown docs from `/Users/gyao/project/forticnapp_md/` so students don't need to scrape anything. Smaller corpus = faster feedback loops in class.

---

## Module 0 — What is RAG, and why? (30 min, lecture + diagram)

**Goal**: Student can explain in two minutes what problem RAG solves and what the major components are.

### Concepts

- **LLMs are stateless and context-bounded.** A model like Claude only "knows" what's in its prompt. If your domain knowledge isn't there, it makes things up (hallucinates) or refuses.
- **Two ways to give it your knowledge**: (1) bake it into the model with fine-tuning (slow, expensive, gets stale), or (2) **fetch the right snippets at query time and put them in the prompt** — that's RAG.
- **The four moves of RAG**:
  1. **Index**: split your docs into chunks, turn each chunk into a vector (number list), store the vectors.
  2. **Retrieve**: turn the user's question into a vector too, find the closest chunks.
  3. **Augment**: stuff those chunks into the prompt as "context".
  4. **Generate**: let the LLM answer using that context.

### Live diagram

Draw the diagram from `docs/PROCEDURE.md` or §2 of the plan. Two boxes: ingestion (offline, slow) vs query-time (per question, fast).

### Checkpoint

Ask the class: "If a doc gets updated, what has to happen?" Answer: re-embed only that doc's chunks. That motivates Module 8 (incremental sync).

---

## Module 1 — Setup & Project Layout (45 min)

**Goal**: Student has a working Python venv with all deps installed and can run `python -c "import langchain"` without error.

### Concepts

- **Virtualenv (`venv`)**: a self-contained directory with its own Python and its own `pip install` cache. Activating it isolates the project from the OS Python — no version conflicts. Mantra: *one project, one venv*.
- **`requirements.txt`**: the pinned list of packages. Reproducibility — anyone can recreate your env.
- **`.env`**: a private file for secrets (API keys). **Never** commit it. `.env.example` is the public template.
- **Project structure**: `src/` for library code, `tests/` for tests, `scripts/` for runnable shell, `app.py` for the entry point. Convention; you'll see the same shape in most Python projects.

### Walkthrough

```bash
mkdir myrag && cd myrag
mkdir -p src scripts tests
python3 -m venv .venv
source .venv/bin/activate
python -V    # confirm 3.11+
```

Drop in `requirements.txt` from this repo. Then:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Create `.env.example`, `.env` (copy of example, blank values), and `.gitignore` (must include `.env`, `.venv/`, `chroma_db/`).

### Exercise

1. Activate the venv. Run `python -c "import langchain, chromadb, streamlit; print('ok')"`.
2. Try `deactivate` then re-import — observe the failure. That's why we activate.

### Checkpoint

`pip list | grep langchain` shows `langchain`, `langchain-core`, `langchain-classic`, `langchain-chroma`, etc.

---

## Module 2 — Documents, Cleaning, and Metadata (60 min)

**Goal**: Student can load a directory of markdown files, clean whitespace, and attach structured metadata to each one.

### Concepts

- **`Document`** in LangChain is just a dataclass with two fields: `page_content` (str) and `metadata` (dict). That's it. Everything downstream consumes this shape.
- **Why metadata matters**: it lets you filter at query time ("only search the CLI reference"), and it threads source attribution all the way through to the answer's citations.
- **Whitespace normalization**: scraped HTML→markdown often has runaway indentation. Normalize once at ingest time so chunks compare cleanly later (this matters for the incremental sync hash).

### Walkthrough — `src/utils.py`

Build `normalize_whitespace` together using three regexes:
1. `[ \t]+` → single space.
2. ` +\n` → strip trailing.
3. `\n{3,}` → collapse to `\n\n`.

Then `parse_filename_metadata`: a single regex over `latest_<category>_<id>_<slug>.md`.

### Walkthrough — `src/ingest.py::load_raw_documents`

```python
for path in sorted(docs_dir.glob("*.md")):
    text = path.read_text(...)
    text = normalize_whitespace(text)
    meta = {"source": str(path), **parse_filename_metadata(path)}
    docs.append(Document(page_content=text, metadata=meta))
```

### Exercise

Write `tests/test_utils.py` for both functions. Run `pytest tests/test_utils.py`.

### Checkpoint

7/7 tests green. `len(load_raw_documents(...))` returns 50 (sample corpus size).

---

## Module 3 — Chunking: Why and How (60 min)

**Goal**: Student can explain why we split, choose `chunk_size` and `overlap` deliberately, and use a two-stage splitter that preserves headers.

### Concepts

- **Why chunk?** Two reasons. (1) Embedding models have a context limit (typical 512 tokens). (2) Smaller chunks mean *more relevant* hits — a 5-page doc has too many topics for a single embedding to represent well.
- **Chunk size trade-off**: small chunks → tighter relevance, but lose surrounding context. Large chunks → preserve context, but dilute relevance. Practical defaults: 500–1000 tokens, with 100–200 token overlap so important sentences don't get cut in half.
- **Header-aware splitting**: technical docs have hierarchy. Splitting on `##` keeps each section semantically coherent and lets us put `h1 > h2 > h3` into metadata for nicer citations.
- **Two-stage splitter**: split by header first (semantic), then split each section by characters (size-bounded).

### Walkthrough — `src/ingest.py::split_documents`

Step through `MarkdownHeaderTextSplitter` → `RecursiveCharacterTextSplitter`. Show how merged metadata flows through.

### Exercise

Take one sample doc. Split with `chunk_size=200` then `chunk_size=2000`. Print chunks and discuss: which feels right for retrieval?

### Checkpoint

`split_documents(load_raw_documents(...))` returns ~200 chunks for 50 docs (depends on content).

---

## Module 4 — Embeddings: From Words to Vectors (75 min)

**Goal**: Student can explain in plain English what an embedding is, run a sentence through `sentence-transformers`, and reason about cosine similarity.

### Concepts

- **A vector is a list of numbers**. An embedding model takes text and outputs a vector (e.g. 384 floats for `bge-small-en`). Similar meanings → similar vectors.
- **Cosine similarity**: a number between -1 and 1 measuring "how aligned" two vectors are. 1 = identical direction (same meaning), 0 = unrelated, -1 = opposite. Math: dot product over magnitudes, but treat it as a black box at first.
- **Why local?** Local models are free, private, and unlimited. The trade-off is they're a bit weaker than `text-embedding-3-large` from OpenAI. For technical docs, `BAAI/bge-small-en-v1.5` is competitive.
- **MPS on Apple Silicon**: PyTorch can use the M-series GPU. ~10× faster than CPU for embeddings.

### Walkthrough — interactive session

```python
from langchain_huggingface import HuggingFaceEmbeddings
emb = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "mps"},
    encode_kwargs={"normalize_embeddings": True},
)

v_aws = emb.embed_query("AWS integration setup steps")
v_azure = emb.embed_query("Azure configuration walkthrough")
v_pizza = emb.embed_query("Best pizza in Brooklyn")

import numpy as np
def cos(a, b): return float(np.dot(a, b))   # already normalized
print(cos(v_aws, v_azure))   # ~0.7
print(cos(v_aws, v_pizza))   # ~0.1
print(len(v_aws))            # 384
```

Live: run it. Make sure students *see* the numbers.

### Exercise

Each student picks 4 sentences (2 similar, 2 unrelated), embeds them, and computes the 4×4 similarity matrix.

### Checkpoint

The matrix's diagonal is 1.0. Off-diagonals match intuition (close meanings → higher similarity).

---

## Module 5 — Vector Store with Chroma (60 min)

**Goal**: Student can persist embeddings to disk, query by similarity, and filter by metadata.

### Concepts

- **A vector store is a database for vectors.** Stores `(vector, metadata, original_text)` rows; supports "give me the K nearest neighbors of this query vector".
- **Persistence**: Chroma writes a SQLite + binary blob to a directory. Load it from disk later — no re-embedding.
- **Metadata filters**: SQL-like `where` clauses on the stored metadata (e.g. `category == "cli-reference"`).
- **Collections**: a namespace inside one Chroma instance. Use one collection per dataset.

### Walkthrough — building the index

```python
from langchain_chroma import Chroma
vs = Chroma.from_documents(
    chunks, embedding=emb,
    collection_name="forticnapp",
    persist_directory="./chroma_db",
)
```

Then re-open and query:

```python
vs = Chroma(collection_name="forticnapp",
            embedding_function=emb,
            persist_directory="./chroma_db")
hits = vs.similarity_search("aws integration", k=5,
                            filter={"category": "administration-guide"})
for h in hits:
    print(h.metadata["slug"])
```

### Exercise

1. Build the index from the 50-doc sample.
2. Run 3 queries and read the top hits aloud — sanity check.
3. Add a filter; verify it constrains results.

### Checkpoint

Top hit for "aws integration" is from the `administration-guide` category and mentions AWS. `du -sh chroma_db/` shows ~few MB.

---

## Module 6 — Hybrid Retrieval: BM25 + Vector (45 min)

**Goal**: Student understands when keyword search beats vector search and vice-versa, and can wire an `EnsembleRetriever`.

### Concepts

- **BM25** is a 1990s keyword-matching algorithm. Excellent at exact terms, codes, error messages, version strings — places where the *literal token* matters more than meaning. Vector search misses these because "PolicyId-1234" and "PolicyId-5678" embed nearly identically.
- **Vector search** is great at paraphrase, synonyms, conceptual matches. "How do I scan containers?" → finds docs about "container vulnerability assessment" even though the words are different.
- **Hybrid retrieval** runs both, fuses the result lists. Reciprocal Rank Fusion (RRF) is the most common fusion. LangChain's `EnsembleRetriever` does it.

### Walkthrough — `src/retriever.py`

```python
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

vector = vs.as_retriever(search_kwargs={"k": 8})
bm25 = BM25Retriever.from_documents(chunks)
bm25.k = 8
hybrid = EnsembleRetriever(retrievers=[vector, bm25], weights=[0.6, 0.4])

hits = hybrid.invoke("PolicyId 1234 not triggering")
```

### Exercise

Pick 3 queries — one paraphrase-style, one error-code style, one mixed. Run each against `vector`, `bm25`, and `hybrid`. Compare top-5 lists.

### Checkpoint

Vector loses on the error-code query, BM25 loses on the paraphrase, hybrid is reasonable on all three.

---

## Module 7 — Chains, Prompts, and the LCEL Pipe (75 min)

**Goal**: Student can compose a chain using LangChain's `|` operator and explain what each segment does.

### Concepts

- **LCEL = LangChain Expression Language**. The `|` pipe connects "runnables": `retriever | format_context | prompt | llm | parser`. Each segment takes the previous one's output as input.
- **`ChatPromptTemplate`**: a templated chat (system + human messages) with `{placeholder}` slots filled at invoke time.
- **Output parser**: takes the LLM's `AIMessage` object and turns it into something useful — most commonly a `StrOutputParser` for plain text.
- **Why LCEL?** Composability without writing a class. Streaming, async, batching all come for free.

### Walkthrough — `src/chain.py`

Build it line by line. Show:
- The `format_context` helper that numbers chunks (`[1]`, `[2]`, ...) and adds source paths so the LLM can cite.
- The system prompt (rules: cite as `[N]`, say "I don't know" if unsupported).
- The chain itself, then `chain.invoke(question)`.

### Exercise (requires API key)

Ask 3 questions through the chain. Verify the answer cites sources by `[N]`. Try one question whose answer is **not** in the corpus — expect a graceful "I don't know".

### Checkpoint

A real answer with at least one `[N]` citation, where the cited chunk's path matches the answer.

### Stretch

Swap providers: change `provider_key="claude-haiku"` to `"gemini-flash"`. Same answer quality, different latency/cost.

---

## Module 8 — Streamlit: From Script to App (60 min)

**Goal**: Student can run a local web UI that wraps the chain.

### Concepts

- **Streamlit's mental model**: every interaction re-runs the whole script top to bottom. State you want to keep across reruns lives in `st.session_state`. Expensive resources go behind `@st.cache_resource`.
- **Widgets are functions that return values**: `st.selectbox(...)` returns the current selection. The script reads them on each run.
- **Chat UI primitives**: `st.chat_input`, `st.chat_message`, `st.session_state["history"]`.

### Walkthrough — `app.py`

Sidebar (settings) → main pane (chat). Build minimum first, then add: provider dropdown, top-k slider, category filter, retrieval-only mode, source expander.

```bash
streamlit run app.py
```

### Exercise

Add a "save chat to file" button (`st.download_button` with `json.dumps(history)`). Confirm the chat history really persists across queries within one session.

### Checkpoint

App opens at `http://localhost:8501`. Asking a question shows the answer + an expandable Sources panel.

---

## Module 9 — Incremental Sync, and a Real Bug (75 min)

**Goal**: Student understands why naive re-embedding wastes money and can use LangChain's indexing API to only re-embed what changed. They also learn to *test for idempotency* and how subtle the failure modes can be.

### Concepts

- **The cost driver**: embedding 14K chunks isn't free in time (5–10 min) and is wasteful if you re-do it for unchanged content. Multiply by daily refreshes and "wasteful" becomes "unacceptable".
- **Hash-based deduplication**: hash each chunk's content+metadata. Store in a small bookkeeping DB. On the next run, only embed chunks whose hash isn't already there.
- **`SQLRecordManager` + `index()`**: LangChain's built-in primitives for exactly this.
- **Three cleanup modes** — `incremental`, `scoped_full`, `full`. Picking wrong leaves behind stale chunks (or wastes embeddings re-doing fresh ones).

### Walkthrough — `src/sync.py`

Step through. Highlight `cleanup="full"`, `source_id_key="source"`, `batch_size=2000`.

### Exercise A — see idempotency in action

```bash
python -m src.sync   # first time: lots added
python -m src.sync   # second time: should be 0 added
```

### Exercise B — observe a deletion

```bash
echo "# Delete me\n" > /path/to/sample/latest_test_999_synthetic.md
python -m src.sync   # adds 1
rm /path/to/sample/latest_test_999_synthetic.md
python -m src.sync   # deletes 1
```

### War story — the bug we hit (live walk-through)

Show the actual investigation in `docs/PROCEDURE.md §3`. Beats:

1. Symptom: 1,028 chunks re-embedded every run despite no source changes.
2. Hypothesis 1 (split non-determinism) → ruled out with a same-process test.
3. Hypothesis 2 (hash non-determinism) → ruled out the same way.
4. Re-read the docstring carefully. Catch the line about multi-batch sources.
5. Confirm: largest source has 571 chunks > default `batch_size=100`.
6. Fix attempt 1: bump `batch_size`. Doesn't fully solve it.
7. Fix attempt 2: `cleanup="scoped_full"`. Idempotent! But breaks deletion handling.
8. Fix 3: `cleanup="full"`. Both idempotent **and** handles deletions. Ship it.

### Checkpoint

`pytest tests/test_sync.py` → 4/4 pass. Re-running `python -m src.sync` reports `num_added=0`.

### Lesson

> *"It works the first time" is not the same as "it's right." Test the second time, the third time, and the deletion case.*

---

## Module 10 (preview / stretch) — Phase 2: LangGraph Agentic RAG (45 min)

**Goal**: Student has seen the difference between a linear LCEL chain and a LangGraph state machine and can articulate why the upgrade matters for harder questions.

### Concepts

- **Limitations of single-shot RAG**: if the user's phrasing is bad, retrieval fails and the LLM fails. We can't recover.
- **Agentic patterns**:
  - **Query rewriting** — let the LLM rephrase the question before retrieving.
  - **Self-grading** — score retrieved chunks; if they look thin, retrieve again with a broader query.
  - **Answer checking** — score the answer; if it's hallucinating, regenerate.
- **LangGraph** is a state-machine framework on top of LangChain. Nodes mutate a shared `TypedDict` state; edges decide where to go next. Cycles allowed.

### Walkthrough

Sketch the graph (rewrite → retrieve → grade → generate → check → END). Show the state shape from `polymorphic-marinating-kahn.md §8`.

### Stretch exercise

Implement just `rewrite_query` as a single LangGraph node and run it standalone — see the rephrased question come out.

### Checkpoint

Student can articulate: "phase 1 is a chain, phase 2 is a graph; the graph wins when a single retrieval pass isn't enough."

---

## Suggested schedules

**1-day intensive (8 hours including breaks)**:
- 09:00 – Module 0 (concept) + 1 (setup)
- 10:00 – Module 2 (docs/cleaning) + 3 (chunking)
- 11:30 – Module 4 (embeddings)
- 13:30 – Module 5 (Chroma) + 6 (hybrid)
- 15:30 – Module 7 (chains)
- 16:30 – Module 8 (Streamlit)
- 17:30 – Module 9 (sync + war story) — keep momentum, end on the bug fix

**3-evening track (3 hours each)**:
- Night 1: Modules 0–4. Concepts + first piece of code (cleaned + split docs).
- Night 2: Modules 5–8. The full single-shot RAG + UI.
- Night 3: Module 9. Sync, the bug, and Module 10 preview.

---

## Instructor notes

- **Pair programming if class size > 6.** One driver, one navigator. Switch every 25 minutes.
- **Always run things twice.** Once is anecdote; twice tells you whether it was deterministic. This is doubly true for Module 9.
- **Don't skip the determinism test in Module 4.** Embeddings are the most magic-feeling component; making students compute the similarity matrix demystifies it more than any slide.
- **Have a backup corpus.** If a student's `forticnapp_md/` link breaks, hand them the 50-doc tarball.
- **Budget**: with cached models and the sample corpus, Module 7 + 8 use about $0.10 of API credit per student. Total class budget for 12 students: under $5.

## Assessment (optional)

A short capstone: have the student add **one** of the following on top of the working repo:

1. A new metadata field (e.g. `last_modified` from the file's mtime) and a Streamlit widget that filters on it.
2. A second collection (e.g. release notes only) plus a sidebar toggle that switches between collections.
3. A reranker step (Phase 1.5) that retrieves top-30 and reranks with `bge-reranker-base` to top-5.
4. A LangGraph-driven query-rewrite step (Phase 2 starter).

Grade on: did they understand which layer to touch (retriever vs chain vs UI), and is the result still idempotent?
