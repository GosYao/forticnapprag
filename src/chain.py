from __future__ import annotations
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src.retriever import build_retriever
from src.llm import get_llm


SYSTEM = """You are a helpful assistant answering questions about FortiCNAPP (Lacework) using ONLY the provided context.
- Cite sources inline as [N] where N matches the numbered context block.
- If the answer is not in the context, say you don't know and suggest which section to check.
- Prefer bullet points and short paragraphs."""

HUMAN = """Context:
{context}

Question: {question}"""


def format_context(docs) -> str:
    lines = []
    for i, d in enumerate(docs, start=1):
        src = d.metadata.get("source", "?")
        section = " > ".join(
            v for k, v in d.metadata.items()
            if k.startswith("h") and isinstance(v, str) and v
        )
        head = f"[{i}] ({section or 'root'}) - {src}"
        lines.append(f"{head}\n{d.page_content}")
    return "\n\n".join(lines)


def build_rag_chain(provider_key: str | None = None,
                    top_k: int | None = None,
                    category_filter: list[str] | None = None):
    retriever = build_retriever(top_k=top_k, category_filter=category_filter)
    llm = get_llm(provider_key)
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])
    answer_chain = prompt | llm | StrOutputParser()

    def run(question: str) -> dict:
        docs = retriever.invoke(question)
        context = format_context(docs)
        answer = answer_chain.invoke({"context": context, "question": question})
        return {"answer": answer, "docs": docs}

    return run
