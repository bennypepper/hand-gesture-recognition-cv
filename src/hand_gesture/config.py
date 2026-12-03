"""Configuration constants and paths for the hand_gesture package."""

from __future__ import annotations

from pathlib import Path

LABELS: tuple[str, ...] = (
    "jempol",
    "telapak_terbuka",
    "mengepal",
    "ok",
    "neutral",
)

ACTIVE_LABELS: tuple[str, ...] = (
    "jempol",
    "telapak_terbuka",
    "mengepal",
    "ok",
)

AUDIO_PHRASES: dict[str, str] = {
    "jempol": "Jempol.",
    "telapak_terbuka": "Telapak terbuka.",
    "mengepal": "Mengepal.",
    "ok": "Oke.",
}

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
AUDIO_DIR: Path = ASSETS_DIR / "audio"
MODELS_DIR: Path = ASSETS_DIR / "models"
DATA_DIR: Path = PROJECT_ROOT / "data"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

HAND_LANDMARKER_PATH: Path = MODELS_DIR / "hand_landmarker.task"
STAGE2_MODEL_PATH: Path = MODELS_DIR / "stage2_classical.joblib"
STAGE3_MODEL_PATH: Path = MODELS_DIR / "stage3_mlp.joblib"

FEATURE_DIM: int = 81

DEFAULT_HOLD_SECONDS: float = 0.35
DEFAULT_MIN_CONFIDENCE: float = 0.70
DEFAULT_CONSENSUS_RATIO: float = 0.80
DEFAULT_RESET_SECONDS: float = 0.40
DEFAULT_COOLDOWN_SECONDS: float = 2.5

__all__ = [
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
