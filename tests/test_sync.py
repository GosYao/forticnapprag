"""Verifies the incremental-sync invariant.

First run: all chunks added.
Second identical run: all chunks skipped, nothing added/deleted.
After modifying one source file: only that file's chunks update; others skip.
"""
from __future__ import annotations
import shutil
from pathlib import Path

import pytest

from src.ingest import load_raw_documents, split_documents
from src.sync import run_sync


@pytest.fixture
def fixture_corpus(tmp_path: Path) -> Path:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "latest_administration-guide_1_alpha.md").write_text(
        "# Alpha\n\nSome AWS integration text.\n", encoding="utf-8"
    )
    (corpus / "latest_administration-guide_2_beta.md").write_text(
        "# Beta\n\nKubernetes admission controller details.\n", encoding="utf-8"
    )
    return corpus


def _build_chunks(corpus: Path) -> list:
    raw = load_raw_documents(corpus)
    return split_documents(raw)


def test_first_run_adds_all(tmp_path: Path, fixture_corpus: Path):
    chunks = _build_chunks(fixture_corpus)
    persist_dir = str(tmp_path / "chroma")
    db_url = f"sqlite:///{tmp_path / 'rm.sqlite3'}"
    namespace = "test/first"

    result = run_sync(chunks, persist_dir=persist_dir, db_url=db_url, namespace=namespace)
    assert result["num_added"] == len(chunks)
    assert result["num_skipped"] == 0
    assert result["num_deleted"] == 0


def test_second_identical_run_skips_all(tmp_path: Path, fixture_corpus: Path):
    chunks = _build_chunks(fixture_corpus)
    persist_dir = str(tmp_path / "chroma")
    db_url = f"sqlite:///{tmp_path / 'rm.sqlite3'}"
    namespace = "test/second"

    run_sync(chunks, persist_dir=persist_dir, db_url=db_url, namespace=namespace)
    result = run_sync(chunks, persist_dir=persist_dir, db_url=db_url, namespace=namespace)
    assert result["num_added"] == 0
    assert result["num_skipped"] == len(chunks)
    assert result["num_deleted"] == 0


def test_modifying_one_file_only_re_embeds_that_one(tmp_path: Path, fixture_corpus: Path):
    persist_dir = str(tmp_path / "chroma")
    db_url = f"sqlite:///{tmp_path / 'rm.sqlite3'}"
    namespace = "test/modify"

    chunks_v1 = _build_chunks(fixture_corpus)
    run_sync(chunks_v1, persist_dir=persist_dir, db_url=db_url, namespace=namespace)

    target = fixture_corpus / "latest_administration-guide_1_alpha.md"
    target.write_text("# Alpha\n\nCompletely new content about Azure.\n", encoding="utf-8")

    chunks_v2 = _build_chunks(fixture_corpus)
    result = run_sync(chunks_v2, persist_dir=persist_dir, db_url=db_url, namespace=namespace)

    assert result["num_added"] >= 1
    assert result["num_skipped"] >= 1


def test_deleted_file_propagates(tmp_path: Path, fixture_corpus: Path):
    persist_dir = str(tmp_path / "chroma")
    db_url = f"sqlite:///{tmp_path / 'rm.sqlite3'}"
    namespace = "test/delete"

    run_sync(_build_chunks(fixture_corpus), persist_dir=persist_dir, db_url=db_url, namespace=namespace)

    (fixture_corpus / "latest_administration-guide_2_beta.md").unlink()

    result = run_sync(_build_chunks(fixture_corpus), persist_dir=persist_dir, db_url=db_url, namespace=namespace)
    assert result["num_deleted"] >= 1
