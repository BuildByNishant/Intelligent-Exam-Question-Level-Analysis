"""Pydantic schemas for FastAPI endpoints."""

from typing import Any, Dict, List, Literal
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Single exam question to classify.")


class PredictResponse(BaseModel):
    difficulty: str
    confidence_pct: float
    word_count: int
    char_length: int
    probabilities: Dict[str, float]


class AnalyzeRequest(BaseModel):
    questions: List[str] = Field(..., min_length=1, description="List of exam questions to analyze.")
    mode: Literal["dense", "bm25", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=15)


class ChunkOut(BaseModel):
    chunk_id: str
    text: str
    source: str
    page: int
    score: float
    rank: int


class AnalyzeResponse(BaseModel):
    exam_questions: List[str]
    retrieval_mode: str
    predicted_difficulty: str
    retrieved_chunks: List[ChunkOut]
    summary: str
    gaps: str
    advice: str
    refs: str
    disclaimer: str
    cited_chunk_ids: List[str]
    valid_cited_chunk_ids: List[str]
    invalid_cited_chunk_ids: List[str]
    citation_validity_pct: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    cost_per_100_queries_usd: float
    retrieval_ms: float
    rerank_ms: float
    llm_ms: float
    total_ms: float


class HealthResponse(BaseModel):
    status: str
    vector_count: int
    chunks_indexed: int
    m1_model_loaded: bool
    supported_retrieval_modes: List[str]


class MetricsResponse(BaseModel):
    retrieval_comparison: Any = None
    e2e_eval: Any = None
    judge_calibration: Any = None
