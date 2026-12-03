"""Interactive OpenCV landmark collector for multi-person gesture dataset."""

from __future__ import annotations

import argparse
import csv
import time
import uuid
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from hand_gesture.app import cycle_camera, open_camera
from hand_gesture.config import DATA_DIR, HAND_LANDMARKER_PATH, LABELS
from hand_gesture.detector import HandDetector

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


def _load_person_counts(csv_path: Path, person_id: str) -> Counter[str]:
    """Count existing samples per label for the given person_id."""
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
    counts: Counter[str],
    handedness: str | None,
    camera_index: int = 0,
) -> np.ndarray:
    """Render compact collection HUD on top of the webcam frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (400, 220), (18, 18, 22), -1)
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
        cv2.putText(
            frame, f"{prefix} [{idx}] {lbl:<16}: {counts[lbl]:>4}",
            (24, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA,
        )
        y_pos += 19

    cv2.putText(
        frame, "[1-5] Class  [SPACE] Rec/Pause  [C] Camera  [Q/Esc] Quit",
        (16, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA,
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
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output_path.exists() or output_path.stat().st_size == 0

    counts = _load_person_counts(output_path, person_id)
    session_id = uuid.uuid4().hex[:8]
    active_label = LABELS[0]
    recording = False
    sample_interval_sec = 0.10
    last_saved_time = 0.0

    cap, camera_index = open_camera(args.camera, width=args.width, height=args.height)
    if cap is None:
        raise SystemExit(
            f"Could not open any working webcam (tried starting at index {args.camera}). "
            "Check camera permissions or close other apps using the camera."
        )

    detector = HandDetector(model_path=HAND_LANDMARKER_PATH)
    try:
        with output_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if write_header:
                writer.writerow(CSV_HEADER)
                fh.flush()

            while True:
                try:
                    ok, frame = cap.read()
                except cv2.error:
                    break
                if not ok or frame is None:
                    break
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
                        writer.writerow(row)
                        fh.flush()
                        counts[active_label] += 1
                        last_saved_time = now

                _draw_overlay(
                    frame, person_id, active_label, recording, counts, handedness, camera_index
                )
                cv2.imshow("Hand Gesture Dataset Collector", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key == ord(" "):
                    recording = not recording
                elif key in (ord("c"), ord("C")):
                    cap, camera_index, _ = cycle_camera(
                        cap,
                        camera_index,
                        width=args.width,
                        height=args.height,
                    )
                elif key in KEY_TO_LABEL:
                    active_label = KEY_TO_LABEL[key]
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
