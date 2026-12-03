"""Unit tests for Stage 1 RuleBasedClassifier across all 5 gesture classes."""

from __future__ import annotations

import numpy as np
import pytest

from hand_gesture.classifiers.rule_based import RuleBasedClassifier
from hand_gesture.config import LABELS
from hand_gesture.features import extract_features


def _make_skeleton(gesture: str) -> np.ndarray:
    """Build canonical synthetic 21x3 landmarks for each target gesture."""
    lm = np.zeros((21, 3), dtype=np.float32)
    # Palm base
    lm[0] = [0.00, 0.00, 0.00]
    lm[1] = [-0.30, -0.30, 0.00]
    lm[2] = [-0.48, -0.62, 0.00]
    lm[5] = [-0.35, -0.95, 0.00]
    lm[9] = [0.00, -1.00, 0.00]
    lm[13] = [0.32, -0.94, 0.00]
    lm[17] = [0.62, -0.82, 0.00]

    def set_extended() -> None:
        lm[6:9] = [[-0.38, -1.42, 0.0], [-0.40, -1.78, 0.0], [-0.42, -2.10, 0.0]]
        lm[10:13] = [[0.00, -1.48, 0.0], [0.00, -1.86, 0.0], [0.00, -2.20, 0.0]]
        lm[14:17] = [[0.36, -1.42, 0.0], [0.39, -1.76, 0.0], [0.42, -2.06, 0.0]]
        lm[18:21] = [[0.70, -1.24, 0.0], [0.76, -1.52, 0.0], [0.82, -1.78, 0.0]]

    def set_curled() -> None:
        lm[6:9] = [[-0.36, -1.28, -0.10], [-0.35, -1.05, -0.25], [-0.32, -0.82, -0.18]]
        lm[10:13] = [[0.00, -1.32, -0.10], [0.00, -1.08, -0.25], [0.00, -0.85, -0.18]]
        lm[14:17] = [[0.32, -1.26, -0.10], [0.32, -1.02, -0.25], [0.30, -0.80, -0.18]]
        lm[18:21] = [[0.60, -1.14, -0.10], [0.58, -0.94, -0.22], [0.55, -0.74, -0.15]]

    if gesture == "telapak_terbuka":
        set_extended()
        lm[3] = [-0.75, -0.92, 0.0]
        lm[4] = [-1.02, -1.22, 0.0]
    elif gesture == "jempol":
        set_curled()
        lm[3] = [-0.80, -1.02, 0.0]
        lm[4] = [-1.12, -1.42, 0.0]
    elif gesture == "mengepal":
        set_curled()
        lm[3] = [-0.32, -0.92, -0.12]
        lm[4] = [-0.10, -1.00, -0.20]
    elif gesture == "ok":
        set_extended()
        lm[6:9] = [[-0.52, -1.28, -0.05], [-0.64, -1.32, -0.08], [-0.68, -1.20, -0.08]]
        lm[3] = [-0.62, -0.92, -0.05]
        lm[4] = [-0.67, -1.16, -0.08]
    elif gesture == "neutral":
        # Peace sign: index & middle extended, ring & pinky curled, thumb tucked
        set_curled()
        lm[6:9] = [[-0.38, -1.42, 0.0], [-0.40, -1.78, 0.0], [-0.42, -2.10, 0.0]]
        lm[10:13] = [[0.00, -1.48, 0.0], [0.00, -1.86, 0.0], [0.00, -2.20, 0.0]]
        lm[3] = [-0.32, -0.92, -0.12]
        lm[4] = [-0.10, -1.00, -0.20]
    else:
        raise ValueError(f"Unknown synthetic gesture: {gesture}")
    return lm


@pytest.mark.parametrize("expected_label", LABELS)
def test_rule_based_recognizes_all_five_classes(expected_label: str) -> None:
    clf = RuleBasedClassifier()
    lm = _make_skeleton(expected_label)
    features = extract_features(lm, handedness="Right")

    pred = clf.predict(features)
    assert pred.label == expected_label
    assert set(pred.probabilities.keys()) == set(LABELS)
    assert pytest.approx(sum(pred.probabilities.values()), abs=1e-6) == 1.0
    if expected_label == "neutral":
        assert pred.confidence == pytest.approx(0.50)
    else:
        assert pred.confidence >= 0.75


def test_rule_based_handles_mirrored_left_hand() -> None:
    clf = RuleBasedClassifier()
    for expected_label in LABELS:
        lm_right = _make_skeleton(expected_label)
        lm_left = lm_right.copy()
        lm_left[:, 0] *= -1.0
        features = extract_features(lm_left, handedness="Left")
        pred = clf.predict(features)
        assert pred.label == expected_label
