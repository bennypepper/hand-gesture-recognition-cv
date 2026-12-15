"""OpenCV translucent HUD and 21-landmark hand skeleton renderer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from hand_gesture.stabilizer import StabilizerState

if TYPE_CHECKING:
    from hand_gesture.detector import HandDetection

# Standard MediaPipe 21 hand bone connections (6 palm + 3*5 finger segments = 21 edges).
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 5),
    (0, 17),
    (5, 9),
    (9, 13),
    (13, 17),
    (1, 2),
    (2, 3),
    (3, 4),
    (5, 6),
    (6, 7),
    (7, 8),
    (9, 10),
    (10, 11),
    (11, 12),
    (13, 14),
    (14, 15),
    (15, 16),
    (17, 18),
    (18, 19),
    (19, 20),
)

_DISPLAY_NAMES: dict[str, str] = {
    "jempol": "JEMPOL",
    "telapak_terbuka": "TELAPAK TERBUKA",
    "mengepal": "MENGEPAL",
    "ok": "OKE",
    "neutral": "NEUTRAL",
}

_HOTKEY_LEGEND = "[1/2/3] Model  [C] Camera  [L] Indices  [M] Mute  [F] Mirror  [Q] Quit"


def format_gesture_name(label: str) -> str:
    """Return an uppercase presentation-friendly gesture label."""
    return _DISPLAY_NAMES.get(label, label.replace("_", " ").upper())


class HudRenderer:
    """Draws the 21-landmark skeleton, status panels, and hotkey legend on frames."""

    def __init__(self, panel_alpha: float = 0.65) -> None:
        self._panel_alpha = float(min(0.95, max(0.1, panel_alpha)))

    def render(
        self,
        frame_bgr: np.ndarray,
        detection: HandDetection | None,
        state: StabilizerState,
        *,
        stage_name: str,
        fps: float,
        muted: bool = False,
        currently_playing: str | None = None,
        show_indices: bool = False,
        mirror: bool = True,
        camera_index: int = 0,
        toast_message: str | None = None,
    ) -> np.ndarray:
        """Return a copy of ``frame_bgr`` overlaid with hand skeleton and HUD."""
        canvas = frame_bgr.copy()
        height, width = canvas.shape[:2]

        if detection is not None:
            self._draw_hand_skeleton(canvas, detection.landmarks_px, show_indices=show_indices)

        self._draw_top_left_panel(canvas, width, height, detection is not None, state)
        self._draw_top_right_panel(
            canvas,
            width,
            height,
            stage_name=stage_name,
            fps=fps,
            handedness=detection.handedness if detection is not None else None,
            muted=muted,
            currently_playing=currently_playing,
            mirror=mirror,
            camera_index=camera_index,
        )
        self._draw_bottom_legend(canvas, width, height)

        if toast_message:
            self._draw_toast(canvas, width, height, toast_message)

        return canvas

    def _draw_translucent_box(
        self,
        canvas: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        bg_color: tuple[int, int, int] = (20, 22, 28),
        border_color: tuple[int, int, int] = (75, 85, 100),
    ) -> None:
        height, width = canvas.shape[:2]
        cx1 = max(0, min(width, x1))
        cy1 = max(0, min(height, y1))
        cx2 = max(0, min(width, x2))
        cy2 = max(0, min(height, y2))
        if cx2 <= cx1 or cy2 <= cy1:
            return

        roi = canvas[cy1:cy2, cx1:cx2]
        overlay = np.full_like(roi, bg_color, dtype=np.uint8)
        cv2.addWeighted(overlay, self._panel_alpha, roi, 1.0 - self._panel_alpha, 0.0, dst=roi)
        cv2.rectangle(canvas, (cx1, cy1), (cx2 - 1, cy2 - 1), border_color, 1, cv2.LINE_AA)

    def _draw_hand_skeleton(
        self,
        canvas: np.ndarray,
        landmarks_px: np.ndarray,
        *,
        show_indices: bool,
    ) -> None:
        pts = np.asarray(landmarks_px)
        if pts.shape[0] < 21:
            return

        height, width = canvas.shape[:2]
        coords = [
            (
                int(max(0, min(width - 1, round(float(pts[i, 0]))))),
                int(max(0, min(height - 1, round(float(pts[i, 1]))))),
            )
            for i in range(21)
        ]

        # Green bone connections
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(canvas, coords[start_idx], coords[end_idx], (0, 225, 75), 2, cv2.LINE_AA)

        # Red joint dots
        for idx, (px, py) in enumerate(coords):
            cv2.circle(canvas, (px, py), 5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), 4, (0, 0, 255), -1, cv2.LINE_AA)
            if show_indices:
                tx = min(width - 24, px + 6)
                ty = max(14, py - 6)
                label = str(idx)
                cv2.putText(
                    canvas,
                    label,
                    (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (0, 0, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    label,
                    (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (0, 240, 255),
                    1,
                    cv2.LINE_AA,
                )

    def _draw_progress_bar(
        self,
        canvas: np.ndarray,
        x: int,
        y: int,
        bar_w: int,
        bar_h: int,
        ratio: float,
        fill_color: tuple[int, int, int],
    ) -> None:
        clamped = float(min(1.0, max(0.0, ratio)))
        cv2.rectangle(canvas, (x, y), (x + bar_w, y + bar_h), (48, 52, 62), -1)
        fill_w = int(round(bar_w * clamped))
        if fill_w > 0:
            cv2.rectangle(canvas, (x, y), (x + fill_w, y + bar_h), fill_color, -1)
        cv2.rectangle(canvas, (x, y), (x + bar_w, y + bar_h), (90, 98, 112), 1)

    def _draw_top_left_panel(
        self,
        canvas: np.ndarray,
        width: int,
        height: int,
        hand_present: bool,
        state: StabilizerState,
    ) -> None:
        margin = 16
        panel_w = min(350, max(220, width // 3))
        panel_h = min(142, max(110, height - 2 * margin))
        self._draw_translucent_box(canvas, margin, margin, margin + panel_w, margin + panel_h)

        is_confirmed = state.confirmed_label != "neutral"
        display_label = (
            format_gesture_name(state.confirmed_label)
            if is_confirmed
            else (format_gesture_name(state.raw_label) if hand_present else "NO HAND")
        )
        title_color = (90, 245, 130) if is_confirmed else ((240, 240, 245) if hand_present else (160, 168, 180))
        badge = "CONFIRMED" if is_confirmed else ("HOLDING" if state.raw_label != "neutral" else "IDLE")

        x0 = margin + 14
        cv2.putText(
            canvas,
            f"GESTURE  [{badge}]",
            (x0, margin + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (170, 180, 195),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            display_label,
            (x0, margin + 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            title_color,
            2,
            cv2.LINE_AA,
        )

        bar_w = panel_w - 28
        conf_pct = int(round(state.confidence * 100))
        cv2.putText(
            canvas,
            f"Confidence: {conf_pct}%",
            (x0, margin + 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (215, 222, 232),
            1,
            cv2.LINE_AA,
        )
        self._draw_progress_bar(canvas, x0, margin + 82, bar_w, 10, state.confidence, (255, 185, 65))

        hold_pct = int(round(state.stability_progress * 100))
        cv2.putText(
            canvas,
            f"Hold-to-Confirm: {hold_pct}%",
            (x0, margin + 112),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (215, 222, 232),
            1,
            cv2.LINE_AA,
        )
        hold_color = (70, 235, 130) if state.stability_progress >= 0.99 else (0, 200, 255)
        self._draw_progress_bar(canvas, x0, margin + 118, bar_w, 10, state.stability_progress, hold_color)

    def _draw_top_right_panel(
        self,
        canvas: np.ndarray,
        width: int,
        height: int,
        *,
        stage_name: str,
        fps: float,
        handedness: str | None,
        muted: bool,
        currently_playing: str | None,
        mirror: bool,
        camera_index: int = 0,
    ) -> None:
        margin = 16
        panel_w = min(340, max(230, width // 3))
        panel_h = min(132, max(112, height - 2 * margin))
        x1 = max(margin, width - margin - panel_w)
        x2 = min(width - margin, x1 + panel_w)
        self._draw_translucent_box(canvas, x1, margin, x2, margin + panel_h)

        # Color-coded header pill highlighting the active classifier model
        if "[3]" in stage_name or "MLP" in stage_name:
            pill_bg = (30, 72, 40)
            pill_border = (85, 235, 130)
            stage_color = (120, 255, 160)
        elif "[2]" in stage_name or "Classical" in stage_name or "SVM" in stage_name:
            pill_bg = (72, 58, 22)
            pill_border = (255, 205, 80)
            stage_color = (255, 225, 110)
        else:
            pill_bg = (25, 52, 78)
            pill_border = (80, 185, 255)
            stage_color = (130, 215, 255)

        pill_h = 38
        self._draw_translucent_box(
            canvas,
            x1 + 8,
            margin + 6,
            x2 - 8,
            margin + 6 + pill_h,
            bg_color=pill_bg,
            border_color=pill_border,
        )

        tx = x1 + 16
        cv2.putText(
            canvas,
            "ACTIVE MODEL",
            (tx, margin + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (195, 210, 225),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            stage_name,
            (tx, margin + 39),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            stage_color,
            2,
            cv2.LINE_AA,
        )
        mirror_txt = "ON" if mirror else "OFF"
        cv2.putText(
            canvas,
            f"FPS: {fps:5.1f}   Mirror: {mirror_txt}",
            (tx, margin + 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (230, 235, 240),
            1,
            cv2.LINE_AA,
        )
        hand_txt = handedness if handedness else "None"
        cv2.putText(
            canvas,
            f"Hand: {hand_txt}   Cam: {camera_index}",
            (tx, margin + 92),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (230, 235, 240),
            1,
            cv2.LINE_AA,
        )

        if muted:
            audio_txt = "Audio: MUTED"
            audio_color = (90, 110, 255)
        elif currently_playing:
            audio_txt = f"Audio: PLAYING ({format_gesture_name(currently_playing)})"
            audio_color = (90, 245, 130)
        else:
            audio_txt = "Audio: READY"
            audio_color = (150, 235, 175)

        cv2.putText(
            canvas,
            audio_txt,
            (tx, margin + 116),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            audio_color,
            1,
            cv2.LINE_AA,
        )

    def _draw_bottom_legend(self, canvas: np.ndarray, width: int, height: int) -> None:
        bar_h = 34
        margin_x = 16
        margin_y = 12
        y1 = max(0, height - margin_y - bar_h)
        y2 = height - margin_y
        self._draw_translucent_box(canvas, margin_x, y1, width - margin_x, y2)

        (text_w, text_h), _ = cv2.getTextSize(
            _HOTKEY_LEGEND,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            1,
        )
        tx = max(margin_x + 10, (width - text_w) // 2)
        ty = y1 + (bar_h + text_h) // 2 - 2
        cv2.putText(
            canvas,
            _HOTKEY_LEGEND,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (225, 230, 238),
            1,
            cv2.LINE_AA,
        )

    def _draw_toast(self, canvas: np.ndarray, width: int, height: int, message: str) -> None:
        (text_w, text_h), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        box_w = min(width - 32, text_w + 28)
        box_h = 34
        x1 = max(16, (width - box_w) // 2)
        y1 = max(16, height - 92)
        self._draw_translucent_box(
            canvas,
            x1,
            y1,
            x1 + box_w,
            y1 + box_h,
            bg_color=(35, 28, 22),
            border_color=(80, 180, 255),
        )
        tx = x1 + max(10, (box_w - text_w) // 2)
        ty = y1 + (box_h + text_h) // 2 - 2
        cv2.putText(
            canvas,
            message,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (130, 220, 255),
            1,
            cv2.LINE_AA,
        )
