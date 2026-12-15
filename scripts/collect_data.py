"""Interactive OpenCV landmark collector for multi-person gesture dataset."""

from __future__ import annotations

import argparse
import csv
import time
import uuid
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from hand_gesture.app import (
    compute_window_size,
    cycle_camera,
    enable_dpi_awareness,
    fit_frame_to_bounds,
    get_screen_size,
    open_camera,
)
from hand_gesture.config import DATA_DIR, HAND_LANDMARKER_PATH, LABELS
from hand_gesture.detector import HandDetector

WINDOW_TITLE = "Hand Gesture Dataset Collector"

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

KEY_TO_LABEL: dict[int, str] = {
    ord("1"): LABELS[0],  # jempol
    ord("2"): LABELS[1],  # telapak_terbuka
    ord("3"): LABELS[2],  # mengepal
    ord("4"): LABELS[3],  # ok
    ord("5"): LABELS[4],  # neutral
}

CSV_HEADER: list[str] = (
    ["timestamp", "person_id", "session_id", "handedness", "label"]
    + [axis for i in range(21) for axis in (f"x{i}", f"y{i}", f"z{i}")]
)

_LEGEND_TEXT = (
    "[1-5] Class  [SPACE] Rec  [U] Undo  [R] Reset Class  "
    "[X] Reset All  [C] Cam  [S/Q] Save  [Esc] Cancel"
)


class SessionBuffer:
    """In-memory buffer supporting undo, per-class reset, full reset, and cancel."""

    def __init__(self) -> None:
        self._rows: list[tuple[str, list[str]]] = []
        self._burst_history: list[int] = []

    def __len__(self) -> int:
        return len(self._rows)

    def start_burst(self) -> None:
        """Begin tracking a new recording burst for single-step undo."""
        self._burst_history.append(0)

    def add(self, label: str, row: list[str]) -> None:
        """Append a recorded sample row to the session buffer."""
        if not self._burst_history:
            self._burst_history.append(0)
        self._rows.append((label, row))
        self._burst_history[-1] += 1

    def undo_last_burst(self) -> int:
        """Remove samples from the most recent non-empty burst and return removed count."""
        while self._burst_history and self._burst_history[-1] == 0:
            self._burst_history.pop()
        if not self._burst_history:
            return 0
        count = min(self._burst_history.pop(), len(self._rows))
        if count > 0:
            del self._rows[-count:]
        return count

    def reset_label(self, label: str) -> int:
        """Remove all unsaved session samples matching ``label``."""
        kept = [(lbl, row) for lbl, row in self._rows if lbl != label]
        removed = len(self._rows) - len(kept)
        if removed > 0:
            self._rows = kept
            self._burst_history.clear()
        return removed

    def reset_all(self) -> int:
        """Discard every unsaved sample in the current session."""
        removed = len(self._rows)
        self._rows.clear()
        self._burst_history.clear()
        return removed

    def label_counts(self) -> Counter[str]:
        """Return unsaved sample counts per label."""
        counts: Counter[str] = Counter()
        for lbl, _ in self._rows:
            counts[lbl] += 1
        return counts

    def save_to_csv(self, csv_path: Path, header: Sequence[str] = CSV_HEADER) -> int:
        """Flush buffered samples to ``csv_path``; no-op when buffer is empty."""
        if not self._rows:
            return 0
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not csv_path.exists() or csv_path.stat().st_size == 0
        with csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if write_header:
                writer.writerow(list(header))
            for _, row in self._rows:
                writer.writerow(row)
        return len(self._rows)


def _load_person_counts(csv_path: Path, person_id: str) -> Counter[str]:
    """Count existing saved samples per label for the given person_id."""
    counts: Counter[str] = Counter()
    if not csv_path.exists():
        return counts
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row.get("person_id") == person_id and row.get("label") in LABELS:
                counts[row["label"]] += 1
    return counts


def _draw_overlay(
    frame: np.ndarray,
    person_id: str,
    active_label: str,
    recording: bool,
    saved_counts: Counter[str],
    session_counts: Counter[str],
    handedness: str | None,
    camera_index: int = 0,
    toast_message: str | None = None,
) -> np.ndarray:
    """Render compact collection HUD with saved + unsaved session counts."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (430, 232), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    status_color = (0, 60, 255) if recording else (180, 180, 180)
    status_text = "REC (~10 Hz)" if recording else "PAUSED [SPACE]"
    cv2.circle(frame, (30, 36), 8, status_color, -1)
    cv2.putText(
        frame, status_text, (48, 42),
        cv2.FONT_HERSHEY_SIMPLEX, 0.62, status_color, 2, cv2.LINE_AA,
    )
    cv2.putText(
        frame, f"Person: {person_id}  Hand: {handedness or 'None'}  Cam: {camera_index}",
        (24, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (230, 230, 230), 1, cv2.LINE_AA,
    )
    cv2.putText(
        frame, f"Active [1-5]: {active_label.upper()}",
        (24, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (80, 230, 140), 2, cv2.LINE_AA,
    )

    y_pos = 124
    for idx, lbl in enumerate(LABELS, start=1):
        prefix = ">" if lbl == active_label else " "
        color = (80, 230, 140) if lbl == active_label else (200, 200, 200)
        saved = saved_counts[lbl]
        sess = session_counts[lbl]
        cv2.putText(
            frame, f"{prefix} [{idx}] {lbl:<16}: {saved:>4} (+{sess})",
            (24, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA,
        )
        y_pos += 20

    if toast_message:
        (tw, th), _ = cv2.getTextSize(toast_message, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        bx1 = max(16, (w - (tw + 28)) // 2)
        bx2 = min(w - 16, bx1 + tw + 28)
        by1 = max(16, h - 78)
        by2 = by1 + 32
        toast_ov = frame.copy()
        cv2.rectangle(toast_ov, (bx1, by1), (bx2, by2), (24, 28, 36), -1)
        cv2.addWeighted(toast_ov, 0.78, frame, 0.22, 0, frame)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (90, 185, 255), 1, cv2.LINE_AA)
        cv2.putText(
            frame, toast_message, (bx1 + 14, by1 + (32 + th) // 2 - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (140, 225, 255), 1, cv2.LINE_AA,
        )

    legend_scale = 0.48 if w >= 1000 else 0.38
    leg_ov = frame.copy()
    cv2.rectangle(leg_ov, (12, h - 38), (w - 12, h - 8), (18, 18, 22), -1)
    cv2.addWeighted(leg_ov, 0.72, frame, 0.28, 0, frame)
    cv2.putText(
        frame, _LEGEND_TEXT,
        (20, h - 17), cv2.FONT_HERSHEY_SIMPLEX, legend_scale, (240, 240, 240), 1, cv2.LINE_AA,
    )
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect 21-landmark hand gesture samples into a 68-column CSV."
    )
    parser.add_argument(
        "--person", type=str, default=None,
        help="Collector identifier (e.g. benny, anggota2). Prompted if omitted.",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument(
        "--output", type=Path, default=DATA_DIR / "landmarks_dataset.csv",
        help="Output CSV path.",
    )
    parser.add_argument("--width", type=int, default=1280, help="Capture width.")
    parser.add_argument("--height", type=int, default=720, help="Capture height.")
    parser.add_argument(
        "--no-mirror", action="store_true", help="Disable horizontal selfie flip."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    person_id = (args.person or input("Enter person_id (e.g. benny): ")).strip()
    if not person_id:
        raise SystemExit("person_id cannot be empty.")

    output_path: Path = args.output
    saved_counts = _load_person_counts(output_path, person_id)
    session = SessionBuffer()
    session_id = uuid.uuid4().hex[:8]
    active_label = LABELS[0]
    recording = False
    sample_interval_sec = 0.10
    last_saved_time = 0.0
    save_on_exit = False
    toast_message: str | None = None
    toast_until = 0.0

    def set_toast(msg: str, duration: float = 2.5) -> None:
        nonlocal toast_message, toast_until
        toast_message = msg
        toast_until = time.monotonic() + duration

    cap, camera_index = open_camera(args.camera, width=args.width, height=args.height)
    if cap is None:
        raise SystemExit(
            f"Could not open any working webcam (tried starting at index {args.camera}). "
            "Check camera permissions or close other apps using the camera."
        )

    detector = HandDetector(model_path=HAND_LANDMARKER_PATH)
    enable_dpi_awareness()
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    screen_w, screen_h = get_screen_size()
    window_sized = False
    try:
        while True:
            try:
                ok, frame = cap.read()
            except cv2.error:
                break
            if not ok or frame is None:
                break
            frame = fit_frame_to_bounds(frame, max_width=args.width, max_height=args.height)
            if not window_sized:
                win_w, win_h = compute_window_size(frame.shape[1], frame.shape[0], screen_w, screen_h)
                cv2.resizeWindow(WINDOW_TITLE, win_w, win_h)
                window_sized = True
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)

            now_ms = int(time.perf_counter() * 1000)
            det = detector.detect(frame, now_ms)

            handedness: str | None = None
            if det is not None:
                handedness = det.handedness
                for a, b in HAND_CONNECTIONS:
                    pt_a = tuple(det.landmarks_px[a])
                    pt_b = tuple(det.landmarks_px[b])
                    cv2.line(frame, pt_a, pt_b, (0, 220, 90), 2, cv2.LINE_AA)
                for pt in det.landmarks_px:
                    cv2.circle(frame, tuple(pt), 4, (40, 40, 240), -1, cv2.LINE_AA)

                now = time.perf_counter()
                if recording and (now - last_saved_time) >= sample_interval_sec:
                    flat_coords = [
                        f"{float(v):.6f}"
                        for v in det.landmarks_norm.reshape(-1)
                    ]
                    row = [
                        f"{time.time():.3f}",
                        person_id,
                        session_id,
                        det.handedness,
                        active_label,
                        *flat_coords,
                    ]
                    session.add(active_label, row)
                    last_saved_time = now

            now_mono = time.monotonic()
            active_toast = toast_message if now_mono < toast_until else None
            _draw_overlay(
                frame,
                person_id,
                active_label,
                recording,
                saved_counts,
                session.label_counts(),
                handedness,
                camera_index=camera_index,
                toast_message=active_toast,
            )
            cv2.imshow(WINDOW_TITLE, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("s"), ord("S"), ord("q"), ord("Q")):
                save_on_exit = True
                break
            if key == 27:  # Esc = cancel without saving
                save_on_exit = False
                break
            if key == ord(" "):
                recording = not recording
                if recording:
                    session.start_burst()
                    set_toast(f"Recording '{active_label}'...", 1.5)
                else:
                    set_toast("Recording PAUSED", 1.5)
            elif key in (ord("u"), ord("U"), 8):  # U or Backspace
                recording = False
                removed = session.undo_last_burst()
                set_toast(
                    f"Undid last burst (-{removed})" if removed > 0 else "Nothing to undo"
                )
            elif key in (ord("r"), ord("R")):
                recording = False
                removed = session.reset_label(active_label)
                set_toast(
                    f"Reset '{active_label}' (-{removed})"
                    if removed > 0
                    else f"No unsaved samples for '{active_label}'"
                )
            elif key in (ord("x"), ord("X")):
                recording = False
                removed = session.reset_all()
                set_toast(
                    f"Cleared session (-{removed})" if removed > 0 else "Session already empty"
                )
            elif key in (ord("c"), ord("C")):
                recording = False
                cap, camera_index, switched = cycle_camera(
                    cap,
                    camera_index,
                    width=args.width,
                    height=args.height,
                )
                if switched:
                    window_sized = False
                set_toast(
                    f"Switched to Camera {camera_index}"
                    if switched
                    else f"No other camera found (Camera {camera_index})"
                )
            elif key in KEY_TO_LABEL:
                active_label = KEY_TO_LABEL[key]
                recording = False
                set_toast(f"Active class: {active_label} (PAUSED)", 1.8)

            try:
                if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    save_on_exit = False
                    break
            except cv2.error:
                save_on_exit = False
                break
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()

    if save_on_exit:
        written = session.save_to_csv(output_path, CSV_HEADER)
        print(f"Saved {written} samples for '{person_id}' to {output_path}.")
    else:
        print(
            f"Cancelled — discarded {len(session)} unsaved samples (dataset unchanged)."
        )


if __name__ == "__main__":
    main()
