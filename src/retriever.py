from __future__ import annotations
import pickle
from typing import Any
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

from src.config import CFG

_embeddings = None
_chroma = None
_bm25_docs = None


def _get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=CFG["embeddings"]["model_name"],
            model_kwargs={"device": CFG["embeddings"]["device"]},
            encode_kwargs={"normalize_embeddings": CFG["embeddings"]["normalize"]},
        )
    return _embeddings


def _get_chroma() -> Chroma:
    global _chroma
    if _chroma is None:
        _chroma = Chroma(
            collection_name=CFG["paths"]["collection"],
            embedding_function=_get_embeddings(),
            persist_directory=CFG["paths"]["chroma_dir"],
        )
    return _chroma


def _get_bm25_docs():
    global _bm25_docs
    if _bm25_docs is None:
        with open(CFG["paths"]["bm25_pickle"], "rb") as f:
            _bm25_docs = pickle.load(f)
    return _bm25_docs


def build_retriever(top_k: int | None = None,
                    category_filter: list[str] | None = None) -> EnsembleRetriever:
    k = top_k or CFG["retrieval"]["top_k"]
    search_kwargs: dict[str, Any] = {"k": k}
    if category_filter:
        search_kwargs["filter"] = {"category": {"$in": list(category_filter)}}

    vector = _get_chroma().as_retriever(search_kwargs=search_kwargs)

    bm25_docs = _get_bm25_docs()
    if category_filter:
        bm25_docs = [d for d in bm25_docs if d.metadata.get("category") in category_filter]
    bm25 = BM25Retriever.from_documents(bm25_docs)
    bm25.k = k

    return EnsembleRetriever(
        retrievers=[vector, bm25],
        weights=CFG["retrieval"]["ensemble_weights"],
    )
