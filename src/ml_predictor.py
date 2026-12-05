"""Milestone 1 classical ML difficulty predictor shared across UI and API."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, Optional

import joblib
import numpy as np
import scipy.sparse as sp
from scipy.sparse import hstack

# NumPy 2.0 compatibility for pickled sklearn artifacts
if not hasattr(np, "float_"):
    np.float_ = np.float64  # type: ignore[attr-defined]
if not hasattr(np, "int_"):
    np.int_ = np.int64  # type: ignore[attr-defined]

from src.config import ARTIFACTS_DIR


def clean_question_text(text: str) -> str:
    """Normalize question text identically to Milestone 1 training preprocessing."""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.strip()


@dataclass
class DifficultyPrediction:
    difficulty: str
    confidence_pct: float
    word_count: int
    char_length: int
    probabilities: Dict[str, float]


class DifficultyPredictor:
    """Loads M1 sklearn/xgboost artifacts once and predicts question difficulty."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.vectorizer = joblib.load(self.artifacts_dir / "vectorizer.pkl")
        self.scaler = joblib.load(self.artifacts_dir / "scaler.pkl")
        self.label_encoder = joblib.load(self.artifacts_dir / "encoder.pkl")
        self.model = joblib.load(self.artifacts_dir / "best_model.pkl")

    def predict(self, text: str) -> DifficultyPrediction:
        cleaned = clean_question_text(text)
        word_count = len(cleaned.split())
        char_len = len(cleaned)

        tfidf_features = self.vectorizer.transform([cleaned])
        num_features = self.scaler.transform([[word_count, char_len]])
        X = hstack([tfidf_features, sp.csr_matrix(num_features)])

        pred = self.model.predict(X)
        difficulty = str(self.label_encoder.inverse_transform(pred)[0])
        proba = self.model.predict_proba(X)[0]
        confidence = round(float(max(proba)) * 100.0, 2)
        probs = {
            str(cls): round(float(p) * 100.0, 2)
            for cls, p in zip(self.label_encoder.classes_, proba)
        }
        return DifficultyPrediction(
            difficulty=difficulty,
            confidence_pct=confidence,
            word_count=word_count,
            char_length=char_len,
            probabilities=probs,
        )


_PREDICTOR_CACHE: Optional[DifficultyPredictor] = None


def get_predictor(artifacts_dir: Path = ARTIFACTS_DIR) -> DifficultyPredictor:
    global _PREDICTOR_CACHE
    if _PREDICTOR_CACHE is None:
        _PREDICTOR_CACHE = DifficultyPredictor(artifacts_dir=artifacts_dir)
    return _PREDICTOR_CACHE
