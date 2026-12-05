"""Unit tests for deterministic ingestion, BM25, RRF fusion, and retrieval modes."""

import json
from pathlib import Path

import pytest

from src.config import CHROMA_DB_DIR, CHUNKS_PATH
from src.ingest import build_chunks, is_noise_chunk, load_chunks_jsonl
from src.retriever import PedagogyRetriever, reciprocal_rank_fusion, tokenize_for_bm25


def test_build_chunks_is_deterministic_and_unique():
    chunks_a = build_chunks()
    chunks_b = build_chunks()
    assert len(chunks_a) == len(chunks_b)
    assert len(chunks_a) >= 80
    ids = [c.chunk_id for c in chunks_a]
    assert len(ids) == len(set(ids)), "chunk_ids must be unique"
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
    for c in chunks_a:
        assert not is_noise_chunk(c.text)


def test_chunks_jsonl_matches_disk():
    assert CHUNKS_PATH.exists(), "Run `python -m src.ingest` first."
    records = load_chunks_jsonl(CHUNKS_PATH)
    assert len(records) > 0
    assert all(r.chunk_id and r.text for r in records)


def test_bm25_tokenizer():
    tokens = tokenize_for_bm25("Bloom's Taxonomy: Evaluate, Analyze, 2-Year APR!")
    assert tokens == ["bloom", "s", "taxonomy", "evaluate", "analyze", "2", "year", "apr"]


def test_reciprocal_rank_fusion_combines_and_breaks_ties():
    r1 = ["c1", "c2", "c3"]
    r2 = ["c2", "c4", "c1"]
    fused = reciprocal_rank_fusion([r1, r2], k=60)
    top_ids = [cid for cid, _ in fused]
    # c1 (rank 1 + rank 3) and c2 (rank 2 + rank 1) should outrank c3 and c4
    assert set(top_ids[:2]) == {"c1", "c2"}
    assert fused[0][1] > fused[-1][1]


def test_bm25_and_dense_and_hybrid_retrieve_schema():
    if not CHROMA_DB_DIR.exists():
        pytest.skip("chroma_db not built")
    retriever = PedagogyRetriever()
    for mode in ("dense", "bm25", "hybrid"):
        resp = retriever.retrieve("What are the steps for closing the loop in assessment?", mode=mode, top_k=5)
        assert resp.mode == mode
        assert len(resp.chunks) == 5
        assert resp.total_ms >= 0.0
        assert [c.rank for c in resp.chunks] == [1, 2, 3, 4, 5]
        # Verify closing-the-loop chunk appears in top-5
        assert any(c.chunk_id.startswith("assess_p13_") for c in resp.chunks)
