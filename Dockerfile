FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_XET=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# CPU-only torch first (avoids ~3 GB of CUDA wheels); requirements then reuse it
RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

COPY src/ ./src/
COPY api/ ./api/
COPY eval/ ./eval/
COPY artifacts/ ./artifacts/
COPY pedagogy_knowledge_base/ ./pedagogy_knowledge_base/
COPY data/ ./data/

# Rebuild deterministic ChromaDB inside container so HNSW index matches container libs
RUN python -m src.ingest && python -m src.ingest --verify

# Pre-download the cross-encoder so the container needs no model download at request time
RUN python -c "from sentence_transformers import CrossEncoder; from src.config import RERANKER_MODEL; CrossEncoder(RERANKER_MODEL, device='cpu')"

RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
