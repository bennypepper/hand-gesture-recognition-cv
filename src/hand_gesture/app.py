"""Live webcam application for real-time 21-landmark hand gesture recognition."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any

import cv2

from hand_gesture.audio import AsyncAudioPlayer
from hand_gesture.classifiers.base import GestureClassifier
from hand_gesture.classifiers.classical_ml import ClassicalMLClassifier
from hand_gesture.classifiers.mlp_model import MLPClassifierModel
from hand_gesture.classifiers.rule_based import RuleBasedClassifier
from hand_gesture.config import STAGE2_MODEL_PATH, STAGE3_MODEL_PATH
from hand_gesture.detector import HandDetector
from hand_gesture.features import extract_features
from hand_gesture.hud import HudRenderer
from hand_gesture.stabilizer import TemporalStabilizer

WINDOW_TITLE = "Hand Gesture Recognition (21 Landmarks)"

_STAGE_LABELS: dict[int, str] = {
    1: "[1] Rule-Based",
    2: "[2] Classical ML",
    3: "[3] MLP Neural Net",
}


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``python -m hand_gesture.app``."""
    parser = argparse.ArgumentParser(
        prog="python -m hand_gesture.app",
        description="Real-time 21-landmark hand gesture recognition with voice feedback.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    parser.add_argument(
        "--stage",
        choices=("auto", "1", "2", "3"),
        default="auto",
        help="Classifier stage to load at startup: auto (3->2->1), 1, 2, or 3.",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal selfie mirroring of the webcam feed.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Requested webcam frame width in pixels (default: 1280).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Requested webcam frame height in pixels (default: 720).",
    )
    return parser


def load_classifier_for_stage(stage: str) -> tuple[int, GestureClassifier]:
    """Load the classifier for ``stage`` ('auto', '1', '2', or '3')."""
    if stage == "auto":
        if STAGE3_MODEL_PATH.exists():
            return 3, MLPClassifierModel()
        if STAGE2_MODEL_PATH.exists():
            return 2, ClassicalMLClassifier()
        return 1, RuleBasedClassifier()

    stage_num = int(stage)
    if stage_num == 1:
        return 1, RuleBasedClassifier()
    if stage_num == 2:
        return 2, ClassicalMLClassifier()
    if stage_num == 3:
        return 3, MLPClassifierModel()
    raise ValueError(f"Unsupported classifier stage: {stage!r}")


def format_stage_badge(stage_num: int, classifier: GestureClassifier) -> str:
    """Return a compact display badge for the active classifier stage."""
    return _STAGE_LABELS.get(stage_num, classifier.name)


def cycle_camera(
    current_cap: Any,
    current_index: int,
    *,
    width: int,
    height: int,
    max_index: int = 5,
    capture_factory: Callable[[int], Any] = cv2.VideoCapture,
) -> tuple[Any, int, bool]:
    """Probe and switch to the next working webcam index in wrap-around order."""
    candidates = [(current_index + offset) % (max_index + 1) for offset in range(1, max_index + 1)]
    for idx in candidates:
        if idx == current_index:
            continue
        candidate = capture_factory(idx)
        if candidate is not None and candidate.isOpened():
            ok, frame = candidate.read()
            if ok and frame is not None:
                candidate.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                candidate.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                current_cap.release()
                return candidate, idx, True
        if candidate is not None:
            candidate.release()
    return current_cap, current_index, False


def run_app(argv: Sequence[str] | None = None) -> int:
    """Run the live OpenCV webcam loop and return an exit status code."""
    args = build_parser().parse_args(argv)

    try:
        active_stage, classifier = load_classifier_for_stage(args.stage)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        detector = HandDetector()
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    audio = AsyncAudioPlayer()
    stabilizer = TemporalStabilizer()
    hud = HudRenderer()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(
            f"Error: Unable to open webcam at index {args.camera}. "
            "Try passing `--camera 1` or closing other apps using the camera.",
            file=sys.stderr,
        )
        detector.close()
        audio.close()
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    camera_index = args.camera
    mirror = not args.no_mirror
    show_indices = False
    fps = 0.0
    prev_tick = time.perf_counter()
    toast_message: str | None = None
    toast_until = 0.0

    def set_toast(message: str, duration: float = 2.5) -> None:
        nonlocal toast_message, toast_until
        toast_message = message
        toast_until = time.monotonic() + duration

    set_toast(f"Loaded {format_stage_badge(active_stage, classifier)}", duration=2.0)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Warning: Failed to read frame from webcam; exiting.", file=sys.stderr)
                break

            if mirror:
                frame = cv2.flip(frame, 1)

            now_perf = time.perf_counter()
            dt = now_perf - prev_tick
            prev_tick = now_perf
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = inst_fps if fps == 0.0 else (0.9 * fps + 0.1 * inst_fps)

            now_mono = time.monotonic()
            detection = detector.detect(frame, timestamp_ms=int(now_perf * 1000))

            if detection is not None:
                features = extract_features(
                    detection.landmarks_norm,
                    handedness=detection.handedness,
                )
                prediction = classifier.predict(features)
                state = stabilizer.update(
                    prediction.label,
                    prediction.confidence,
                    timestamp=now_mono,
                )
            else:
                state = stabilizer.update(None, 0.0, timestamp=now_mono)

            if state.triggered_gesture is not None:
                audio.play(state.triggered_gesture)

            active_toast = toast_message if now_mono < toast_until else None
            rendered = hud.render(
                frame,
                detection,
                state,
                stage_name=format_stage_badge(active_stage, classifier),
                fps=fps,
                muted=audio.muted,
                currently_playing=audio.currently_playing,
                show_indices=show_indices,
                mirror=mirror,
                camera_index=camera_index,
                toast_message=active_toast,
            )

            cv2.imshow(WINDOW_TITLE, rendered)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("c"), ord("C")):
                cap, camera_index, switched = cycle_camera(
                    cap,
                    camera_index,
                    width=args.width,
                    height=args.height,
                )
                if switched:
                    stabilizer.reset()
                    set_toast(f"Switched to Camera {camera_index}", 2.0)
                else:
                    set_toast(f"No other camera found (Camera {camera_index})", 2.0)
            elif key in (ord("l"), ord("L")):
                show_indices = not show_indices
                set_toast(f"Landmark indices: {'ON' if show_indices else 'OFF'}", 1.5)
            elif key in (ord("m"), ord("M")):
                muted = audio.toggle_mute()
                set_toast(f"Audio: {'MUTED' if muted else 'UNMUTED'}", 1.5)
            elif key in (ord("f"), ord("F")):
                mirror = not mirror
                set_toast(f"Mirror: {'ON' if mirror else 'OFF'}", 1.5)
            elif key in (ord("1"), ord("2"), ord("3")):
                target_stage = chr(key)
                try:
                    new_stage, new_clf = load_classifier_for_stage(target_stage)
                    active_stage = new_stage
                    classifier = new_clf
                    stabilizer.reset()
                    set_toast(f"Switched to {format_stage_badge(active_stage, classifier)}")
                except FileNotFoundError:
                    set_toast(
                        f"Stage {target_stage} not trained yet — run train_and_evaluate.py",
                        duration=3.0,
                    )

            try:
                if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        audio.close()

    return 0


def main() -> None:
    """CLI entrypoint."""
    raise SystemExit(run_app())


if __name__ == "__main__":
    main()
