"""Canonical 81-dimensional mirror- and scale-invariant hand feature extraction."""

from __future__ import annotations

import numpy as np

from hand_gesture.config import FEATURE_DIM

# MediaPipe 21-landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERTIP_INDICES = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)

FLEXION_TRIPLETS = (
    (THUMB_MCP, THUMB_IP, THUMB_TIP),     # Thumb: (2->3) vs (3->4)
    (INDEX_MCP, INDEX_PIP, INDEX_TIP),    # Index: (5->6) vs (6->8)
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP), # Middle: (9->10) vs (10->12)
    (RING_MCP, RING_PIP, RING_TIP),       # Ring: (13->14) vs (14->16)
    (PINKY_MCP, PINKY_PIP, PINKY_TIP),    # Pinky: (17->18) vs (18->20)
)

SPREAD_PAIRS = (
    (THUMB_TIP, INDEX_TIP),
    (INDEX_TIP, MIDDLE_TIP),
    (MIDDLE_TIP, RING_TIP),
    (RING_TIP, PINKY_TIP),
)

TIP_PIP_PAIRS = (
    (INDEX_TIP, INDEX_PIP),
    (MIDDLE_TIP, MIDDLE_PIP),
    (RING_TIP, RING_PIP),
    (PINKY_TIP, PINKY_PIP),
)

_EPS = 1e-6


def _cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute cosine similarity between two 3D vectors, clamped to [-1, 1]."""
    norm_prod = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if norm_prod <= _EPS:
        return 0.0
    cos_val = float(np.dot(v1, v2) / norm_prod)
    return float(np.clip(cos_val, -1.0, 1.0))


def normalize_landmarks(
    landmarks_norm: np.ndarray, handedness: str = "Right"
) -> np.ndarray:
    """Return wrist-centered, right-canonical, palm-scaled (21, 3) landmarks."""
    lm = np.asarray(landmarks_norm, dtype=np.float32)
    if lm.shape != (21, 3):
        raise ValueError(f"Expected landmarks shape (21, 3), got {lm.shape}.")

    # Translation invariance relative to wrist (landmark 0)
    centered = lm - lm[WRIST]

    # Handedness invariance: mirror Left hands along X into canonical Right orientation
    if handedness.strip().lower() == "left":
        centered = centered.copy()
        centered[:, 0] *= -1.0

    # Scale invariance using palm reference length (wrist 0 -> middle MCP 9)
    palm_scale = float(np.linalg.norm(centered[MIDDLE_MCP] - centered[WRIST])) + _EPS
    return (centered / palm_scale).astype(np.float32)


def extract_features(
    landmarks_norm: np.ndarray, handedness: str = "Right"
) -> np.ndarray:
    """Extract fixed 81-dim float32 mirror- and scale-invariant feature vector."""
    p = normalize_landmarks(landmarks_norm, handedness=handedness)

    # 1. Canonical spatial normalization (63 dims)
    coords_flat = p.reshape(-1)

    # 2. 5 fingertip-to-wrist normalized distances
    tip_wrist_dists = np.array(
        [np.linalg.norm(p[tip] - p[WRIST]) for tip in FINGERTIP_INDICES],
        dtype=np.float32,
    )

    # 3. 5 finger flexion cosines
    flexion_cosines = np.array(
        [
            _cosine_similarity(p[mid] - p[base], p[tip] - p[mid])
            for base, mid, tip in FLEXION_TRIPLETS
        ],
        dtype=np.float32,
    )

    # 4. 4 adjacent fingertip spread distances (normalized by palm scale)
    spread_dists = np.array(
        [np.linalg.norm(p[a] - p[b]) for a, b in SPREAD_PAIRS],
        dtype=np.float32,
    )

    # 5. 4 tip-to-PIP extension ratios (index, middle, ring, pinky)
    ext_ratios = np.array(
        [
            np.linalg.norm(p[tip]) / (float(np.linalg.norm(p[pip])) + _EPS)
            for tip, pip in TIP_PIP_PAIRS
        ],
        dtype=np.float32,
    )

    features = np.concatenate(
        [coords_flat, tip_wrist_dists, flexion_cosines, spread_dists, ext_ratios]
    ).astype(np.float32)
    assert features.shape == (FEATURE_DIM,)
    return features
