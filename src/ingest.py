from __future__ import annotations
import pickle
from pathlib import Path
from tqdm import tqdm
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from src.config import CFG
from src.utils import normalize_whitespace, parse_filename_metadata


def load_raw_documents(docs_dir: Path) -> list[Document]:
    docs: list[Document] = []
    for path in tqdm(sorted(docs_dir.glob("*.md")), desc="load"):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            print(f"skip {path.name}: {e}")
            continue
        text = normalize_whitespace(text)
        if not text:
            continue
        meta = {"source": str(path), **parse_filename_metadata(path)}
        docs.append(Document(page_content=text, metadata=meta))
    return docs


def split_documents(raw: list[Document]) -> list[Document]:
    headers = [tuple(h) for h in CFG["chunking"]["headers_to_split_on"]]
    md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers, strip_headers=False)
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CFG["chunking"]["chunk_size"],
        chunk_overlap=CFG["chunking"]["chunk_overlap"],
    )
    out: list[Document] = []
    for doc in tqdm(raw, desc="split"):
        try:
            header_chunks = md_splitter.split_text(doc.page_content)
        except Exception:
            header_chunks = []
        if not header_chunks:
            header_chunks = [Document(page_content=doc.page_content, metadata={})]
        for hc in header_chunks:
            merged_meta = {**doc.metadata, **hc.metadata}
            for piece in char_splitter.split_text(hc.page_content):
                out.append(Document(page_content=piece, metadata=dict(merged_meta)))
    for i, d in enumerate(out):
        d.metadata["chunk_index"] = i
    return out


def build_indexes(chunks: list[Document]) -> None:
    emb = HuggingFaceEmbeddings(
        model_name=CFG["embeddings"]["model_name"],
        model_kwargs={"device": CFG["embeddings"]["device"]},
        encode_kwargs={"normalize_embeddings": CFG["embeddings"]["normalize"]},
    )
    chroma_dir = Path(CFG["paths"]["chroma_dir"])
    chroma_dir.mkdir(parents=True, exist_ok=True)
    print(f"embedding {len(chunks)} chunks -> {chroma_dir} ...")
    Chroma.from_documents(
        chunks,
        embedding=emb,
        collection_name=CFG["paths"]["collection"],
        persist_directory=str(chroma_dir),
    )
    with open(CFG["paths"]["bm25_pickle"], "wb") as f:
        pickle.dump(chunks, f)
    print("done.")


def main() -> None:
    docs_dir = Path(CFG["paths"]["docs_dir"])
    raw = load_raw_documents(docs_dir)
    print(f"loaded {len(raw)} source files")
    chunks = split_documents(raw)
    print(f"produced {len(chunks)} chunks")
    build_indexes(chunks)


if __name__ == "__main__":
    main()
