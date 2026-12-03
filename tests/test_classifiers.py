"""Unit tests for Stage 2 ClassicalMLClassifier and Stage 3 MLPClassifierModel."""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from hand_gesture.classifiers.classical_ml import ClassicalMLClassifier
from hand_gesture.classifiers.mlp_model import MLPClassifierModel
from hand_gesture.config import FEATURE_DIM, LABELS


def _make_synthetic_dataset(
    samples_per_class: int = 25, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Generate separable 81-dim synthetic feature clusters for all 5 LABELS."""
    rng = np.random.default_rng(seed)
    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    for idx, label in enumerate(LABELS):
        center = np.zeros(FEATURE_DIM, dtype=np.float32)
        center[idx * 10 : (idx + 1) * 10] = 3.5
        noise = rng.normal(0.0, 0.25, size=(samples_per_class, FEATURE_DIM)).astype(
            np.float32
        )
        X_parts.append(center + noise)
        y_parts.append(np.full(samples_per_class, label))
    return np.vstack(X_parts), np.concatenate(y_parts)


def test_stage2_and_stage3_train_save_load_and_predict(tmp_path: Path) -> None:
    X, y = _make_synthetic_dataset()

    svm_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="rbf", C=10.0, probability=True, random_state=42)),
        ]
    ).fit(X, y)
    stage2_path = tmp_path / "stage2_classical.joblib"
    joblib.dump(svm_pipe, stage2_path)

    mlp_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(32, 16),
                    max_iter=200,
                    random_state=42,
                ),
            ),
        ]
    ).fit(X, y)
    stage3_path = tmp_path / "stage3_mlp.joblib"
    joblib.dump(mlp_pipe, stage3_path)

    clf2 = ClassicalMLClassifier(model_path=stage2_path, min_confidence=0.70)
    clf3 = MLPClassifierModel(model_path=stage3_path, min_confidence=0.70)

    for idx, expected_label in enumerate(LABELS):
        sample = np.zeros(FEATURE_DIM, dtype=np.float32)
        sample[idx * 10 : (idx + 1) * 10] = 3.5
        for clf in (clf2, clf3):
            pred = clf.predict(sample)
            assert pred.label == expected_label
            assert pred.confidence >= 0.70
            assert set(pred.probabilities.keys()) == set(LABELS)
            assert pytest.approx(sum(pred.probabilities.values()), abs=1e-5) == 1.0


def test_confidence_threshold_maps_uncertain_to_neutral(tmp_path: Path) -> None:
    X, y = _make_synthetic_dataset()
    svm_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="rbf", C=1.0, probability=True, random_state=42)),
        ]
    ).fit(X, y)
    model_path = tmp_path / "stage2.joblib"
    joblib.dump(svm_pipe, model_path)

    # Impossible confidence threshold > 1.0 forces any non-certain prediction to neutral
    clf = ClassicalMLClassifier(model_path=model_path, min_confidence=1.01)
    pred = clf.predict(X[0])
    assert pred.label == "neutral"
    assert pred.confidence < 1.01


def test_missing_model_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ClassicalMLClassifier(model_path=tmp_path / "missing_stage2.joblib")
    with pytest.raises(FileNotFoundError):
        MLPClassifierModel(model_path=tmp_path / "missing_stage3.joblib")


def test_inference_latency_under_5ms_per_sample(tmp_path: Path) -> None:
    X, y = _make_synthetic_dataset()
    mlp_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    max_iter=200,
                    random_state=42,
                ),
            ),
        ]
    ).fit(X, y)
    stage3_path = tmp_path / "stage3_mlp.joblib"
    joblib.dump(mlp_pipe, stage3_path)

    clf = MLPClassifierModel(model_path=stage3_path, min_confidence=0.70)
    sample = X[0]
    # Warm-up
    clf.predict(sample)

    n_runs = 100
    t0 = time.perf_counter()
    for _ in range(n_runs):
        clf.predict(sample)
    ms_per_sample = ((time.perf_counter() - t0) * 1000.0) / n_runs
    assert ms_per_sample < 5.0, f"Inference latency too high: {ms_per_sample:.3f} ms"
