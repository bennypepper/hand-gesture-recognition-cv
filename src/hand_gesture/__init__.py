"""Real-time 21-landmark hand gesture recognition with Indonesian voice feedback."""

from __future__ import annotations

from hand_gesture.config import (
    ACTIVE_LABELS,
    ASSETS_DIR,
    AUDIO_DIR,
    AUDIO_PHRASES,
    DATA_DIR,
    DEFAULT_CONSENSUS_RATIO,
    DEFAULT_COOLDOWN_SECONDS,
    DEFAULT_HOLD_SECONDS,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_RESET_SECONDS,
    FEATURE_DIM,
    HAND_LANDMARKER_PATH,
    LABELS,
    MODELS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    STAGE2_MODEL_PATH,
    STAGE3_MODEL_PATH,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "LABELS",
    "ACTIVE_LABELS",
    "AUDIO_PHRASES",
    "PROJECT_ROOT",
    "ASSETS_DIR",
    "AUDIO_DIR",
    "MODELS_DIR",
    "DATA_DIR",
    "REPORTS_DIR",
    "HAND_LANDMARKER_PATH",
    "STAGE2_MODEL_PATH",
    "STAGE3_MODEL_PATH",
    "FEATURE_DIM",
    "DEFAULT_HOLD_SECONDS",
    "DEFAULT_MIN_CONFIDENCE",
    "DEFAULT_CONSENSUS_RATIO",
    "DEFAULT_RESET_SECONDS",
    "DEFAULT_COOLDOWN_SECONDS",
]
