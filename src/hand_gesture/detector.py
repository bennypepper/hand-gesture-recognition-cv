"""MediaPipe Tasks API HandLandmarker wrapper for 21-landmark detection."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from hand_gesture.config import HAND_LANDMARKER_PATH


@dataclass(frozen=True)
class HandDetection:
    """Single-frame primary hand detection output."""

    landmarks_norm: np.ndarray
    world_landmarks: np.ndarray | None
    landmarks_px: np.ndarray
    handedness: str
    score: float


class HandDetector:
    """21-landmark detector powered by MediaPipe Tasks API (VIDEO mode)."""

    def __init__(
        self,
        model_path: Path | str = HAND_LANDMARKER_PATH,
        num_hands: int = 1,
        min_hand_detection_confidence: float = 0.6,
        min_hand_presence_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Hand landmarker model not found at '{self.model_path}'. "
                "Run `uv run python scripts/download_model.py` first."
            )

        base_options = mp.tasks.BaseOptions(model_asset_path=str(self.model_path))
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_hand_detection_confidence,
            min_hand_presence_confidence=min_hand_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms: int = -1

    def detect(
        self, frame_bgr: np.ndarray, timestamp_ms: int | None = None
    ) -> HandDetection | None:
        """Detect the primary hand in a BGR frame with strictly monotonic timestamps."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        ts = (
            int(time.perf_counter() * 1000)
            if timestamp_ms is None
            else int(timestamp_ms)
        )
        if ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts

        frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._landmarker.detect_for_video(mp_image, ts)

        if not result.hand_landmarks:
            return None

        landmarks_norm = np.array(
            [[lm.x, lm.y, lm.z] for lm in result.hand_landmarks[0]],
            dtype=np.float32,
        )

        world_landmarks: np.ndarray | None = None
        if result.hand_world_landmarks:
            world_landmarks = np.array(
                [[lm.x, lm.y, lm.z] for lm in result.hand_world_landmarks[0]],
                dtype=np.float32,
            )

        height, width = frame_bgr.shape[:2]
        px_x = np.clip(np.rint(landmarks_norm[:, 0] * width), 0, max(width - 1, 0))
        px_y = np.clip(np.rint(landmarks_norm[:, 1] * height), 0, max(height - 1, 0))
        landmarks_px = np.column_stack([px_x, px_y]).astype(np.int32)

        handedness = "Right"
        score = 1.0
        if result.handedness and result.handedness[0]:
            top_cat = result.handedness[0][0]
            handedness = str(top_cat.category_name or "Right")
            score = float(top_cat.score)

        return HandDetection(
            landmarks_norm=landmarks_norm,
            world_landmarks=world_landmarks,
            landmarks_px=landmarks_px,
            handedness=handedness,
            score=score,
        )

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if getattr(self, "_landmarker", None) is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> HandDetector:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
