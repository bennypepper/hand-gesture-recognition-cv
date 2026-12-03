"""Stage 1: Deterministic geometric rule-based gesture classifier."""

from __future__ import annotations

import numpy as np

from hand_gesture.classifiers.base import Prediction
from hand_gesture.config import FEATURE_DIM, LABELS


def _make_probabilities(winner: str, confidence: float) -> dict[str, float]:
    """Construct a valid normalized probability map over all LABELS."""
    rem = max(0.0, 1.0 - confidence)
    others = [lbl for lbl in LABELS if lbl != winner]
    other_prob = rem / len(others)
    return {
        lbl: (float(confidence) if lbl == winner else float(other_prob))
        for lbl in LABELS
    }


class RuleBasedClassifier:
    """Stage 1 deterministic baseline using geometric invariants."""

    name: str = "Stage 1: Rule-Based"

    def predict(self, features: np.ndarray) -> Prediction:
        """Classify an 81-dim invariant feature vector using geometric rules."""
        vec = np.asarray(features, dtype=np.float32).reshape(-1)
        if vec.shape[0] != FEATURE_DIM:
            raise ValueError(
                f"Expected feature vector of length {FEATURE_DIM}, got {vec.shape[0]}."
            )

        p = vec[:63].reshape(21, 3)
        tip_dists = vec[63:68]    # [thumb, index, middle, ring, pinky]
        cosines = vec[68:73]      # [thumb, index, middle, ring, pinky]
        spreads = vec[73:77]      # [d(4,8), d(8,12), d(12,16), d(16,20)]
        ext_ratios = vec[77:81]   # [index, middle, ring, pinky]

        # Non-thumb finger extension & curl states (0: index, 1: middle, 2: ring, 3: pinky)
        ext = [
            bool(ext_ratios[i] > 1.15 and cosines[i + 1] > 0.35) for i in range(4)
        ]
        curled = [
            bool(
                ext_ratios[i] < 1.05
                or (cosines[i + 1] < 0.25 and ext_ratios[i] < 1.15)
            )
            for i in range(4)
        ]

        d_4_8 = float(spreads[0])
        d_4_5 = float(np.linalg.norm(p[4] - p[5]))
        d_4_9 = float(np.linalg.norm(p[4] - p[9]))
        cos_thumb = float(cosines[0])
        thumb_tip_dist = float(tip_dists[0])
        thumb_mcp_dist = float(np.linalg.norm(p[2]))

        # 1. OK sign: thumb-index pinch + middle, ring, pinky extended
        if d_4_8 < 0.45 and ext[1] and ext[2] and ext[3]:
            pinch_bonus = float(np.clip((0.45 - d_4_8) / 0.45, 0.0, 1.0))
            conf = 0.80 + 0.15 * pinch_bonus
            return Prediction(
                label="ok",
                confidence=conf,
                probabilities=_make_probabilities("ok", conf),
            )

        # 2. Telapak Terbuka: all 4 non-thumb fingers extended, thumb out, d(4,8) >= 0.45
        if (
            all(ext)
            and d_4_8 >= 0.45
            and cos_thumb > 0.25
            and d_4_9 > 0.55
            and thumb_tip_dist > thumb_mcp_dist
        ):
            openness = float(np.clip(np.mean(ext_ratios) - 1.15, 0.0, 0.6) / 0.6)
            conf = 0.80 + 0.15 * openness
            return Prediction(
                label="telapak_terbuka",
                confidence=conf,
                probabilities=_make_probabilities("telapak_terbuka", conf),
            )

        # 3 & 4. All 4 non-thumb fingers curled -> distinguish Jempol vs Mengepal
        if all(curled):
            thumb_extended_out = (
                cos_thumb > 0.65
                and d_4_5 >= 0.65
                and d_4_9 >= 0.70
                and thumb_tip_dist > thumb_mcp_dist
            )
            if thumb_extended_out:
                align_bonus = float(np.clip((cos_thumb - 0.65) / 0.35, 0.0, 1.0))
                conf = 0.80 + 0.15 * align_bonus
                return Prediction(
                    label="jempol",
                    confidence=conf,
                    probabilities=_make_probabilities("jempol", conf),
                )

            if d_4_5 < 0.65 or d_4_9 < 0.70 or cos_thumb <= 0.65:
                conf = 0.85
                return Prediction(
                    label="mengepal",
                    confidence=conf,
                    probabilities=_make_probabilities("mengepal", conf),
                )

        # 5. Neutral / transitional / ambiguous pose
        conf = 0.50
        return Prediction(
            label="neutral",
            confidence=conf,
            probabilities=_make_probabilities("neutral", conf),
        )
