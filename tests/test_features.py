"""Unit tests for 81-dimensional invariant feature extraction."""

from __future__ import annotations

import numpy as np
import pytest

from hand_gesture.config import FEATURE_DIM
from hand_gesture.features import extract_features


def _sample_hand_landmarks() -> np.ndarray:
    """Create a realistic non-degenerate 21x3 hand skeleton."""
    pts = np.array(
        [
            [0.50, 0.70, 0.00],    # 0 wrist
            [0.44, 0.64, -0.01],   # 1 thumb CMC
            [0.40, 0.58, -0.02],   # 2 thumb MCP
            [0.36, 0.52, -0.03],   # 3 thumb IP
            [0.32, 0.46, -0.04],   # 4 thumb TIP
            [0.44, 0.52, -0.01],   # 5 index MCP
            [0.43, 0.42, -0.02],   # 6 index PIP
            [0.42, 0.35, -0.03],   # 7 index DIP
            [0.41, 0.28, -0.03],   # 8 index TIP
            [0.50, 0.50, 0.00],    # 9 middle MCP
            [0.50, 0.40, -0.01],   # 10 middle PIP
            [0.50, 0.32, -0.02],   # 11 middle DIP
            [0.50, 0.25, -0.02],   # 12 middle TIP
            [0.56, 0.52, 0.01],    # 13 ring MCP
            [0.57, 0.43, 0.00],    # 14 ring PIP
            [0.58, 0.36, -0.01],   # 15 ring DIP
            [0.59, 0.30, -0.01],   # 16 ring TIP
            [0.62, 0.55, 0.02],    # 17 pinky MCP
            [0.64, 0.47, 0.01],    # 18 pinky PIP
            [0.65, 0.41, 0.00],    # 19 pinky DIP
            [0.66, 0.36, 0.00],    # 20 pinky TIP
        ],
        dtype=np.float32,
    )
    return pts


def test_output_shape_dtype_and_finiteness() -> None:
    lm = _sample_hand_landmarks()
    feat = extract_features(lm, handedness="Right")
    assert feat.shape == (FEATURE_DIM,)
    assert feat.dtype == np.float32
    assert np.all(np.isfinite(feat))


def test_translation_invariance() -> None:
    lm = _sample_hand_landmarks()
    shifted = lm + np.array([0.30, -0.20, 0.15], dtype=np.float32)

    f1 = extract_features(lm, handedness="Right")
    f2 = extract_features(shifted, handedness="Right")
    np.testing.assert_allclose(f1, f2, atol=1e-5)


def test_scale_invariance() -> None:
    lm = _sample_hand_landmarks()
    wrist = lm[0:1, :]
    scaled = wrist + (lm - wrist) * 2.75

    f1 = extract_features(lm, handedness="Right")
    f2 = extract_features(scaled, handedness="Right")
    np.testing.assert_allclose(f1, f2, atol=1e-4)


def test_mirror_invariance_left_vs_right() -> None:
    lm_right = _sample_hand_landmarks()
    lm_left = lm_right.copy()
    lm_left[:, 0] = 1.0 - lm_left[:, 0]

    f_right = extract_features(lm_right, handedness="Right")
    f_left = extract_features(lm_left, handedness="Left")
    np.testing.assert_allclose(f_right, f_left, atol=1e-5)


def test_invalid_landmark_shape_raises() -> None:
    with pytest.raises(ValueError):
        extract_features(np.zeros((20, 3), dtype=np.float32))
