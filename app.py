from __future__ import annotations
import streamlit as st

from src.chain import build_rag_chain
from src.llm import list_providers
from src.config import CFG

st.set_page_config(page_title="FortiCNAPP Local RAG", layout="wide")

ALL_CATEGORIES = [
    "administration-guide",
    "lacework-forticnapp-policies",
    "alerts-reference",
    "cli-reference",
    "release-notes",
    "agent-support",
    "api-reference",
    "lql-reference",
]

with st.sidebar:
    st.header("Settings")
    provider = st.selectbox(
        "LLM provider",
        list_providers() + ["retrieval-only"],
        index=0,
    )
    top_k = st.slider("Top-K chunks", 3, 20, CFG["retrieval"]["top_k"])
    categories = st.multiselect("Filter categories", ALL_CATEGORIES, default=[])
    if st.button("Clear chat"):
        st.session_state.pop("history", None)
        st.rerun()


@st.cache_resource(show_spinner="Loading index...")
def get_chain(provider: str, k: int, cats_key: tuple):
    cats = list(cats_key) or None
    if provider == "retrieval-only":
        from src.retriever import build_retriever
        retriever = build_retriever(top_k=k, category_filter=cats)

        def run(q: str):
            return {"answer": None, "docs": retriever.invoke(q)}

        return run
    return build_rag_chain(provider_key=provider, top_k=k, category_filter=cats)


chain = get_chain(provider, top_k, tuple(categories))

st.title("FortiCNAPP Local RAG")
st.caption("Local Chroma + BM25 hybrid retrieval over FortiCNAPP docs.")


def render_sources(docs):
    with st.expander(f"Sources ({len(docs)})"):
        for i, d in enumerate(docs, start=1):
            slug = d.metadata.get("slug", "?")
            cat = d.metadata.get("category", "?")
            src = d.metadata.get("source", "?")
            st.markdown(f"**[{i}] {slug}** _({cat})_  \n`{src}`")
            preview = d.page_content[:800] + ("..." if len(d.page_content) > 800 else "")
            st.code(preview, language="markdown")


history = st.session_state.setdefault("history", [])
for msg in history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("docs"):
            render_sources(msg["docs"])

if q := st.chat_input("Ask about FortiCNAPP..."):
    history.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving..."):
            result = chain(q)
        if result["answer"]:
            st.markdown(result["answer"])
        else:
            st.info("Retrieval-only mode: returning top chunks without LLM synthesis.")
        render_sources(result["docs"])
    history.append({
        "role": "assistant",
        "content": result["answer"] or "_(retrieval-only)_",
        "docs": result["docs"],
    })
