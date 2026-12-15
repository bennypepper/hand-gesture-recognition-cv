"""Live webcam application for real-time 21-landmark hand gesture recognition."""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any

import cv2
import numpy as np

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
    2: "[2] Classical ML (SVM)",
    3: "[3] MLP Neural Net",
}


def enable_dpi_awareness() -> None:
    """Enable DPI awareness on Windows so OpenCV windows do not zoom on HiDPI displays."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def get_screen_size() -> tuple[int, int]:
    """Return primary monitor ``(width, height)`` in pixels."""
    if sys.platform == "win32":
        try:
            w = int(ctypes.windll.user32.GetSystemMetrics(0))
            h = int(ctypes.windll.user32.GetSystemMetrics(1))
            if w > 0 and h > 0:
                return w, h
        except Exception:
            pass
    return 1280, 720


def fit_frame_to_bounds(
    frame: np.ndarray,
    max_width: int = 1280,
    max_height: int = 720,
) -> np.ndarray:
    """Downscale ``frame`` preserving aspect ratio if it exceeds target bounds."""
    h, w = frame.shape[:2]
    if w <= 0 or h <= 0 or (w <= max_width and h <= max_height):
        return frame
    scale = min(max_width / w, max_height / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def compute_window_size(
    frame_w: int,
    frame_h: int,
    screen_w: int,
    screen_h: int,
    max_screen_ratio: float = 0.82,
) -> tuple[int, int]:
    """Compute a window ``(width, height)`` fitting comfortably within the monitor."""
    if frame_w <= 0 or frame_h <= 0:
        return 960, 540
    max_w = max(320, int(screen_w * max_screen_ratio))
    max_h = max(240, int(screen_h * max_screen_ratio))
    scale = min(1.0, max_w / frame_w, max_h / frame_h)
    return max(1, int(round(frame_w * scale))), max(1, int(round(frame_h * scale)))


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


def _default_capture_factory(index: int) -> cv2.VideoCapture:
    """Open a webcam capture, preferring DirectShow on Windows to avoid MSMF Mat errors."""
    if sys.platform == "win32":
        return cv2.VideoCapture(index, cv2.CAP_DSHOW)
    return cv2.VideoCapture(index)


def _try_open_camera(
    index: int,
    *,
    width: int,
    height: int,
    capture_factory: Callable[[int], Any] = _default_capture_factory,
) -> Any | None:
    """Open camera ``index``, configure resolution before read, and validate a frame."""
    try:
        cap = capture_factory(index)
    except cv2.error:
        return None
    if cap is None:
        return None
    if not cap.isOpened():
        cap.release()
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    try:
        ok, frame = cap.read()
    except cv2.error:
        cap.release()
        return None
    if ok and frame is not None and frame.size > 0:
        return cap
    cap.release()
    return None


def open_camera(
    preferred_index: int,
    *,
    width: int,
    height: int,
    max_index: int = 5,
    capture_factory: Callable[[int], Any] = _default_capture_factory,
) -> tuple[Any | None, int]:
    """Open ``preferred_index`` or fall back to the first working camera in 0..max_index."""
    order = [preferred_index] + [
        (preferred_index + offset) % (max_index + 1)
        for offset in range(1, max_index + 1)
        if (preferred_index + offset) % (max_index + 1) != preferred_index
    ]
    for idx in order:
        cap = _try_open_camera(idx, width=width, height=height, capture_factory=capture_factory)
        if cap is not None:
            return cap, idx
    return None, preferred_index


def cycle_camera(
    current_cap: Any,
    current_index: int,
    *,
    width: int,
    height: int,
    max_index: int = 5,
    capture_factory: Callable[[int], Any] = _default_capture_factory,
) -> tuple[Any, int, bool]:
    """Probe and switch to the next working webcam index in wrap-around order."""
    candidates = [(current_index + offset) % (max_index + 1) for offset in range(1, max_index + 1)]
    for idx in candidates:
        if idx == current_index:
            continue
        candidate = _try_open_camera(idx, width=width, height=height, capture_factory=capture_factory)
        if candidate is not None:
            current_cap.release()
            return candidate, idx, True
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

    cap, camera_index = open_camera(args.camera, width=args.width, height=args.height)
    if cap is None:
        print(
            f"Error: Unable to open any working webcam (tried starting at index {args.camera}). "
            "Check camera permissions or close other apps using the camera.",
            file=sys.stderr,
        )
        detector.close()
        audio.close()
        return 1

    enable_dpi_awareness()
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    def update_window_title() -> None:
        try:
            cv2.setWindowTitle(
                WINDOW_TITLE,
                f"{WINDOW_TITLE} — {format_stage_badge(active_stage, classifier)}",
            )
        except cv2.error:
            pass

    update_window_title()
    screen_w, screen_h = get_screen_size()
    window_sized = False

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

    if camera_index != args.camera:
        set_toast(f"Loaded {format_stage_badge(active_stage, classifier)} (Cam {camera_index})", duration=2.5)
    else:
        set_toast(f"Loaded {format_stage_badge(active_stage, classifier)}", duration=2.0)

    try:
        while True:
            try:
                ok, frame = cap.read()
            except cv2.error as exc:
                print(f"Warning: Camera read error ({exc}); exiting.", file=sys.stderr)
                break
            if not ok or frame is None:
                print("Warning: Failed to read frame from webcam; exiting.", file=sys.stderr)
                break

            frame = fit_frame_to_bounds(frame, max_width=args.width, max_height=args.height)
            if not window_sized:
                win_w, win_h = compute_window_size(frame.shape[1], frame.shape[0], screen_w, screen_h)
                cv2.resizeWindow(WINDOW_TITLE, win_w, win_h)
                window_sized = True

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
                    window_sized = False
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
                    update_window_title()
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
