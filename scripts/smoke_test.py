"""Headless retrieval sanity check. Run after the index is built.

Usage:
    python scripts/smoke_test.py
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retriever import build_retriever  # noqa: E402

QUERIES = [
    "aws integration automated",
    "kubernetes admission controller",
    "create alert channel from cli",
    "container vulnerability policy",
    "azure configuration integration",
]


def main() -> None:
    r = build_retriever(top_k=5)
    for q in QUERIES:
        print(f"\n=== {q} ===")
        for d in r.invoke(q):
            cat = d.metadata.get("category", "?")
            slug = d.metadata.get("slug", "?")
            print(f"  [{cat}] {slug}")


if __name__ == "__main__":
    main()
