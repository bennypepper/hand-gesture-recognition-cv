"""Base types and shared utilities for gesture classifiers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np

from hand_gesture.config import DEFAULT_MIN_CONFIDENCE, FEATURE_DIM, LABELS


@dataclass(frozen=True)
class Prediction:
    """Result returned by a gesture classifier for a single frame."""

    label: str
    confidence: float
    probabilities: dict[str, float]


class GestureClassifier(Protocol):
    """Common interface implemented by all 3 classifier stages."""

    name: str

    def predict(self, features: np.ndarray) -> Prediction: ...


class SklearnGestureClassifier:
    """Shared wrapper for fitted scikit-learn pipelines with confidence thresholding."""

    name: str = "Sklearn Classifier"

    def __init__(
        self,
        model_path: Path | str,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        pipeline: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.min_confidence = float(min_confidence)
        if pipeline is not None:
            self._pipeline = pipeline
        else:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Trained model not found at '{self.model_path}'. "
                    "Run `uv run python scripts/train_and_evaluate.py` first."
                )
            self._pipeline = joblib.load(self.model_path)

    def predict(self, features: np.ndarray) -> Prediction:
        """Predict gesture class from an 81-dimensional feature vector."""
        vec = np.asarray(features, dtype=np.float32).reshape(1, -1)
        if vec.shape[1] != FEATURE_DIM:
            raise ValueError(
                f"Expected feature vector of length {FEATURE_DIM}, got {vec.shape[1]}."
            )

        probs_arr = np.asarray(self._pipeline.predict_proba(vec)[0], dtype=np.float64)
        classes = [str(c) for c in self._pipeline.classes_]
        prob_map: dict[str, float] = {lbl: 0.0 for lbl in LABELS}
        for cls_name, prob in zip(classes, probs_arr):
            prob_map[cls_name] = float(prob)

        best_idx = int(np.argmax(probs_arr))
        best_label = classes[best_idx]
        best_conf = float(probs_arr[best_idx])

        final_label = best_label if best_conf >= self.min_confidence else "neutral"
        return Prediction(
            label=final_label,
            confidence=best_conf,
            probabilities=prob_map,
        )
