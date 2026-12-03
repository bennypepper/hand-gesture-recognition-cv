"""Unit tests for the OpenCV HUD and 21-landmark skeleton renderer."""

from __future__ import annotations

import numpy as np

from hand_gesture.app import build_parser, load_classifier_for_stage
from hand_gesture.classifiers.rule_based import RuleBasedClassifier
from hand_gesture.detector import HandDetection
from hand_gesture.hud import HAND_CONNECTIONS, HudRenderer
from hand_gesture.stabilizer import StabilizerState


def _make_synthetic_detection() -> HandDetection:
    # Build 21 distinct pixel landmarks inside a 1280x720 frame
    landmarks_px = np.array(
        [[400 + (i % 5) * 35, 500 - (i // 5) * 55] for i in range(21)],
        dtype=np.int32,
    )
    landmarks_norm = np.column_stack(
        [
            landmarks_px[:, 0] / 1280.0,
            landmarks_px[:, 1] / 720.0,
            np.zeros(21, dtype=np.float32),
        ]
    ).astype(np.float32)
    return HandDetection(
        landmarks_norm=landmarks_norm,
        world_landmarks=None,
        landmarks_px=landmarks_px,
        handedness="Right",
        score=0.96,
    )


def test_hand_connections_has_all_21_mediapipe_edges() -> None:
    assert len(HAND_CONNECTIONS) == 21
    for start_idx, end_idx in HAND_CONNECTIONS:
        assert 0 <= start_idx <= 20
        assert 0 <= end_idx <= 20
        assert start_idx != end_idx


def test_render_without_hand_does_not_mutate_input() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    original = frame.copy()
    state = StabilizerState(
        raw_label="neutral",
        confirmed_label="neutral",
        triggered_gesture=None,
        stability_progress=0.0,
        confidence=0.0,
    )

    hud = HudRenderer()
    rendered = hud.render(
        frame,
        detection=None,
        state=state,
        stage_name="[1] Rule-Based",
        fps=30.0,
    )

    assert np.array_equal(frame, original)
    assert rendered.shape == (720, 1280, 3)
    assert rendered.dtype == np.uint8
    assert rendered.sum() > 0


def test_render_with_hand_skeleton_indices_and_toast() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    detection = _make_synthetic_detection()
    state = StabilizerState(
        raw_label="ok",
        confirmed_label="ok",
        triggered_gesture="ok",
        stability_progress=1.0,
        confidence=0.94,
    )
    hud = HudRenderer()

    without_indices = hud.render(
        frame,
        detection=detection,
        state=state,
        stage_name="[3] MLP Neural Net",
        fps=45.2,
        currently_playing="ok",
        show_indices=False,
    )
    with_indices = hud.render(
        frame,
        detection=detection,
        state=state,
        stage_name="[3] MLP Neural Net",
        fps=45.2,
        currently_playing="ok",
        show_indices=True,
        toast_message="Switched to [3] MLP Neural Net",
    )

    # Verify red joint center is rendered at landmark 0
    wrist_x, wrist_y = int(detection.landmarks_px[0, 0]), int(detection.landmarks_px[0, 1])
    b, g, r = without_indices[wrist_y, wrist_x]
    assert r > 200 and g < 50 and b < 50

    # Verify indices + toast draw additional non-zero pixels
    assert not np.array_equal(without_indices, with_indices)


def test_render_small_frame_clipping_is_safe() -> None:
    small_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    state = StabilizerState(
        raw_label="jempol",
        confirmed_label="neutral",
        triggered_gesture=None,
        stability_progress=0.5,
        confidence=0.82,
    )
    hud = HudRenderer()
    rendered = hud.render(
        small_frame,
        detection=None,
        state=state,
        stage_name="[1] Rule-Based",
        fps=24.0,
        muted=True,
    )
    assert rendered.shape == (240, 320, 3)


def test_app_cli_and_stage_fallback(tmp_path: object, monkeypatch: object) -> None:
    import pathlib

    import hand_gesture.app as app_mod

    missing = pathlib.Path(str(tmp_path)) / "nonexistent.joblib"
    monkeypatch.setattr(app_mod, "STAGE2_MODEL_PATH", missing)
    monkeypatch.setattr(app_mod, "STAGE3_MODEL_PATH", missing)

    args = build_parser().parse_args(["--camera", "1", "--no-mirror", "--width", "640", "--height", "480"])
    assert args.camera == 1
    assert args.stage == "auto"
    assert args.no_mirror is True
    assert args.width == 640
    assert args.height == 480

    stage_num, clf = load_classifier_for_stage("auto")
    assert stage_num == 1
    assert isinstance(clf, RuleBasedClassifier)

