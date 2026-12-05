"""Unified retriever supporting dense baseline, BM25, Hybrid RRF, and Cross-Encoder reranking."""

from dataclasses import dataclass
from pathlib import Path
import re
import time
from typing import Dict, List, Literal, Optional, Tuple

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.config import (
    CHROMA_DB_DIR,
    CHUNKS_PATH,
    COLLECTION_NAME,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL,
    HYBRID_CANDIDATES_N,
    RERANKER_MODEL,
    RRF_K,
)
from src.ingest import ChunkRecord, build_chunks, load_chunks_jsonl, rebuild_chroma_index, save_chunks_jsonl

RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


def tokenize_for_bm25(text: str) -> List[str]:
    """Lowercase alphanumeric tokenization suitable for pedagogy terms and Bloom's verbs."""
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    source: str
    page: int
    score: float
    rank: int


@dataclass
class RetrievalResponse:
    mode: str
    query: str
    chunks: List[RetrievedChunk]
    retrieval_ms: float
    rerank_ms: float
    total_ms: float


def reciprocal_rank_fusion(
    ranked_lists: List[List[str]],
    k: int = RRF_K,
) -> List[Tuple[str, float]]:
    """Combine multiple ranked lists of chunk_ids via Reciprocal Rank Fusion."""
    scores: Dict[str, float] = {}
    for ranking in ranked_lists:
        for rank_idx, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank_idx)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class PedagogyRetriever:
    """Multi-strategy retriever over the pedagogy knowledge base."""

    def __init__(
        self,
        chunks_path: Path = CHUNKS_PATH,
        chroma_dir: Path = CHROMA_DB_DIR,
        collection_name: str = COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
        reranker_model: str = RERANKER_MODEL,
    ) -> None:
        self.chunks_path = Path(chunks_path)
        self.chroma_dir = Path(chroma_dir)
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model
        self.reranker_model_name = reranker_model

        self.records: List[ChunkRecord] = load_chunks_jsonl(self.chunks_path)
        self.chunk_map: Dict[str, ChunkRecord] = {r.chunk_id: r for r in self.records}

        tokenized_corpus = [tokenize_for_bm25(r.text) for r in self.records]
        self.bm25 = BM25Okapi(tokenized_corpus)

        self._embedder: Optional[HuggingFaceEmbeddings] = None
        self._collection = None
        self._reranker: Optional[CrossEncoder] = None

    @property
    def embedder(self) -> HuggingFaceEmbeddings:
        if self._embedder is None:
            self._embedder = HuggingFaceEmbeddings(
                model_name=self.embedding_model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._embedder

    @property
    def collection(self):
        if self._collection is None:
            client = chromadb.PersistentClient(
                path=str(self.chroma_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            try:
                col = client.get_collection(name=self.collection_name)
                if col.count() == 0:
                    raise ValueError("Empty collection")
                self._collection = col
            except Exception:
                records = self.records or build_chunks()
                if not self.chunks_path.exists():
                    save_chunks_jsonl(records, self.chunks_path)
                rebuild_chroma_index(
                    records,
                    chroma_dir=self.chroma_dir,
                    collection_name=self.collection_name,
                    embedding_model=self.embedding_model_name,
                )
                client = chromadb.PersistentClient(
                    path=str(self.chroma_dir),
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
                self._collection = client.get_collection(name=self.collection_name)
        return self._collection

    @property
    def reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder(self.reranker_model_name, device="cpu")
        return self._reranker

    def warmup(self, include_reranker: bool = True) -> None:
        """Pre-load models so subsequent latency measurements reflect steady-state inference."""
        _ = self.embedder
        _ = self.collection
        if include_reranker:
            _ = self.reranker

    def _dense_search(self, query: str, n_results: int) -> List[Tuple[str, float]]:
        n = min(n_results, len(self.records))
        q_vec = self.embedder.embed_query(query)
        res = self.collection.query(
            query_embeddings=[q_vec],
            n_results=n,
            include=["distances"],
        )
        ids = res["ids"][0]
        distances = res["distances"][0]
        # Chroma cosine distance = 1 - cosine_similarity
        return [(cid, float(1.0 - dist)) for cid, dist in zip(ids, distances)]

    def _bm25_search(self, query: str, n_results: int) -> List[Tuple[str, float]]:
        tokens = tokenize_for_bm25(query)
        if not tokens:
            return [(r.chunk_id, 0.0) for r in self.records[:n_results]]
        scores = self.bm25.get_scores(tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: (-float(scores[i]), self.records[i].chunk_id),
        )[:n_results]
        return [(self.records[i].chunk_id, float(scores[i])) for i in ranked_indices]

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = DEFAULT_TOP_K,
        candidate_n: int = HYBRID_CANDIDATES_N,
    ) -> RetrievalResponse:
        t0 = time.perf_counter()
        rerank_ms = 0.0

        if mode == "dense":
            scored = self._dense_search(query, top_k)
            retrieval_ms = (time.perf_counter() - t0) * 1000.0
        elif mode == "bm25":
            scored = self._bm25_search(query, top_k)
            retrieval_ms = (time.perf_counter() - t0) * 1000.0
        elif mode in ("hybrid", "hybrid_rerank"):
            pool_n = max(candidate_n, top_k)
            dense_ids = [cid for cid, _ in self._dense_search(query, pool_n)]
            bm25_ids = [cid for cid, _ in self._bm25_search(query, pool_n)]
            fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=RRF_K)
            retrieval_ms = (time.perf_counter() - t0) * 1000.0

            if mode == "hybrid":
                scored = fused[:top_k]
            else:
                candidates = fused[:pool_n]
                t_rerank = time.perf_counter()
                pairs = [(query, self.chunk_map[cid].text) for cid, _ in candidates]
                ce_scores = self.reranker.predict(pairs)
                reranked = sorted(
                    [(cid, float(s)) for (cid, _), s in zip(candidates, ce_scores)],
                    key=lambda item: (-item[1], item[0]),
                )
                rerank_ms = (time.perf_counter() - t_rerank) * 1000.0
                scored = reranked[:top_k]
        else:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        total_ms = (time.perf_counter() - t0) * 1000.0
        chunks: List[RetrievedChunk] = []
        for rank_idx, (cid, score) in enumerate(scored, start=1):
            rec = self.chunk_map[cid]
            chunks.append(
                RetrievedChunk(
                    chunk_id=rec.chunk_id,
                    text=rec.text,
                    source=rec.source,
                    page=rec.page,
                    score=round(score, 6),
                    rank=rank_idx,
                )
            )

        return RetrievalResponse(
            mode=mode,
            query=query,
            chunks=chunks,
            retrieval_ms=round(retrieval_ms, 2),
            rerank_ms=round(rerank_ms, 2),
            total_ms=round(total_ms, 2),
        )


_RETRIEVER_CACHE: Optional[PedagogyRetriever] = None


def get_retriever() -> PedagogyRetriever:
    global _RETRIEVER_CACHE
    if _RETRIEVER_CACHE is None:
        _RETRIEVER_CACHE = PedagogyRetriever()
    return _RETRIEVER_CACHE
