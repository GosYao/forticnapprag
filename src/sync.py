from __future__ import annotations
import pickle
from pathlib import Path
from langchain_classic.indexes import index, SQLRecordManager
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import CFG
from src.ingest import load_raw_documents, split_documents


NAMESPACE = "forticnapp/markdown"


def _embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=CFG["embeddings"]["model_name"],
        model_kwargs={"device": CFG["embeddings"]["device"]},
        encode_kwargs={"normalize_embeddings": CFG["embeddings"]["normalize"]},
    )


def run_sync(chunks: list, persist_dir: str | None = None,
             db_url: str | None = None, namespace: str = NAMESPACE) -> dict:
    persist_dir = persist_dir or CFG["paths"]["chroma_dir"]
    db_url = db_url or CFG["paths"]["record_manager_db"]

    Path(persist_dir).mkdir(parents=True, exist_ok=True)

    vectorstore = Chroma(
        collection_name=CFG["paths"]["collection"],
        embedding_function=_embeddings(),
        persist_directory=persist_dir,
    )

    record_manager = SQLRecordManager(namespace=namespace, db_url=db_url)
    record_manager.create_schema()

    result = index(
        chunks,
        record_manager,
        vectorstore,
        cleanup="full",
        source_id_key="source",
        batch_size=CFG.get("sync", {}).get("batch_size", 2000),
    )
    return dict(result)


def main() -> None:
    docs_dir = Path(CFG["paths"]["docs_dir"])
    raw = load_raw_documents(docs_dir)
    print(f"loaded {len(raw)} source files")
    chunks = split_documents(raw)
    print(f"produced {len(chunks)} chunks")

    result = run_sync(chunks)
    print(f"sync: {result}")

    with open(CFG["paths"]["bm25_pickle"], "wb") as f:
        pickle.dump(chunks, f)
    print(f"bm25 pickle: {CFG['paths']['bm25_pickle']} ({len(chunks)} chunks)")


if __name__ == "__main__":
    main()
