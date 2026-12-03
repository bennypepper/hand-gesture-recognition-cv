"""Stage 3: Lightweight MLP neural network gesture classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hand_gesture.classifiers.base import SklearnGestureClassifier
from hand_gesture.config import DEFAULT_MIN_CONFIDENCE, STAGE3_MODEL_PATH


class MLPClassifierModel(SklearnGestureClassifier):
    """Stage 3 scikit-learn MLP pipeline classifier loaded from joblib."""

    name: str = "Stage 3: MLP Neural Net"

    def __init__(
        self,
        model_path: Path | str = STAGE3_MODEL_PATH,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        pipeline: Any | None = None,
    ) -> None:
        super().__init__(
            model_path=model_path,
            min_confidence=min_confidence,
            pipeline=pipeline,
        )
