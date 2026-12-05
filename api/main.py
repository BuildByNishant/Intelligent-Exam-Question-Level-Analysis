"""FastAPI production API wrapping Milestone 1 ML predictor and Milestone 2 upgraded RAG."""

import json
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException

from api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    HealthResponse,
    MetricsResponse,
    PredictRequest,
    PredictResponse,
)
from src.config import EVAL_RESULTS_DIR
from src.generator import AssessmentRAGPipeline
from src.ml_predictor import DifficultyPredictor, get_predictor
from src.retriever import PedagogyRetriever, get_retriever

app = FastAPI(
    title="Intelligent Exam Question Analyser API",
    version="2.0.0",
    description=(
        "Hybrid BM25 + Dense + Cross-Encoder Reranked RAG Assessment Designer "
        "with cited pedagogy chunks and Milestone 1 ML difficulty prediction."
    ),
)


def get_pipeline_dep() -> AssessmentRAGPipeline:
    return AssessmentRAGPipeline(
        retriever=get_retriever(),
        predictor=get_predictor(),
    )


def get_predictor_dep() -> DifficultyPredictor:
    return get_predictor()


def get_retriever_dep() -> PedagogyRetriever:
    return get_retriever()


@app.get("/health", response_model=HealthResponse)
def health(
    retriever: PedagogyRetriever = Depends(get_retriever_dep),
    predictor: DifficultyPredictor = Depends(get_predictor_dep),
) -> HealthResponse:
    try:
        vec_count = retriever.collection.count()
    except Exception:
        vec_count = 0
    return HealthResponse(
        status="ok",
        vector_count=vec_count,
        chunks_indexed=len(retriever.records),
        m1_model_loaded=predictor.model is not None,
        supported_retrieval_modes=["dense", "bm25", "hybrid", "hybrid_rerank"],
    )


@app.post("/predict", response_model=PredictResponse)
def predict_difficulty(
    payload: PredictRequest,
    predictor: DifficultyPredictor = Depends(get_predictor_dep),
) -> PredictResponse:
    res = predictor.predict(payload.question)
    return PredictResponse(
        difficulty=res.difficulty,
        confidence_pct=res.confidence_pct,
        word_count=res.word_count,
        char_length=res.char_length,
        probabilities=res.probabilities,
    )


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze_questions(
    payload: AnalyzeRequest,
    pipeline: AssessmentRAGPipeline = Depends(get_pipeline_dep),
) -> AnalyzeResponse:
    cleaned = [q.strip() for q in payload.questions if q.strip()]
    if not cleaned:
        raise HTTPException(status_code=400, detail="At least one non-empty question is required.")
    try:
        res = pipeline.analyze_questions(cleaned, mode=payload.mode, top_k=payload.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    data = res.to_dict()
    data.pop("raw_analysis", None)
    return AnalyzeResponse(**data)


def _read_optional_json(path: Path) -> Optional[object]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/metrics", response_model=MetricsResponse)
def get_metrics() -> MetricsResponse:
    e2e = _read_optional_json(EVAL_RESULTS_DIR / "e2e_eval.json")
    if isinstance(e2e, dict) and "records" in e2e:
        e2e = {k: v for k, v in e2e.items() if k != "records"}
    return MetricsResponse(
        retrieval_comparison=_read_optional_json(EVAL_RESULTS_DIR / "retrieval_comparison.json"),
        e2e_eval=e2e,
        judge_calibration=_read_optional_json(EVAL_RESULTS_DIR / "judge_calibration.json"),
    )
