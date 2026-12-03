"""Stage 2: Classical ML gesture classifier (SVM / Random Forest)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hand_gesture.classifiers.base import SklearnGestureClassifier
from hand_gesture.config import DEFAULT_MIN_CONFIDENCE, STAGE2_MODEL_PATH


class ClassicalMLClassifier(SklearnGestureClassifier):
    """Stage 2 classical ML pipeline classifier loaded from joblib."""

    name: str = "Stage 2: Classical ML"

    def __init__(
        self,
        model_path: Path | str = STAGE2_MODEL_PATH,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        pipeline: Any | None = None,
    ) -> None:
        super().__init__(
            model_path=model_path,
            min_confidence=min_confidence,
            pipeline=pipeline,
        )
