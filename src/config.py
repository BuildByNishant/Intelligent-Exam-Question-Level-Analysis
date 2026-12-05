"""Central configuration for ingestion, retrieval, generation, evaluation, and CI."""

import os
from pathlib import Path
from typing import Dict

# Prevent hf-xet stalls on some platforms when pulling HuggingFace weights
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "pedagogy_knowledge_base"
CHROMA_DB_DIR = PROJECT_ROOT / "chroma_db"
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
EVAL_DATASET_PATH = DATA_DIR / "eval_dataset.jsonl"
EVAL_RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
HUMAN_GRADING_PATH = PROJECT_ROOT / "eval" / "human_grading_20.csv"
THRESHOLDS_PATH = PROJECT_ROOT / "eval" / "thresholds.json"

COLLECTION_NAME = "pedagogy_kb"

# Chunking parameters (chosen to yield ~118 focused, non-duplicate chunks)
CHUNK_SIZE = 350
CHUNK_OVERLAP = 50
MIN_CHUNK_CHARS = 40

# Embedding & Cross-Encoder models (Hugging Face, CPU-friendly)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Retrieval defaults
BASELINE_K = 4
DEFAULT_TOP_K = 5
HYBRID_CANDIDATES_N = 15
RRF_K = 60

# LLM defaults
DEFAULT_LLM_PROVIDER = "groq"
GROQ_MODEL = "llama-3.3-70b-versatile"
GEMINI_MODEL = "gemini-2.0-flash"
LLM_TEMPERATURE = 0.2
JUDGE_TEMPERATURE = 0.0

# Approximate API pricing per 1M tokens (USD) for cost-per-100-queries telemetry.
# Groq free tier has $0 billing up to rate limits; we track equivalent commercial
# rate so cost efficiency is quantifiable across providers.
MODEL_PRICING_PER_1M: Dict[str, Dict[str, float]] = {
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
    "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
}

# Short readable prefix per PDF filename
PDF_PREFIX_MAP: Dict[str, str] = {
    "Assessment-Guide-February-2025.pdf": "assess",
    "revised-blooms-taxonomy-action-verbs.pdf": "bloom",
}
