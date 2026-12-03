"""Temporal stabilization state machine for gesture predictions."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

from hand_gesture.config import (
    DEFAULT_CONSENSUS_RATIO,
    DEFAULT_COOLDOWN_SECONDS,
    DEFAULT_HOLD_SECONDS,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_RESET_SECONDS,
)


@dataclass(frozen=True)
class StabilizerState:
    """Snapshot of the temporal stabilizer after processing one frame."""

    raw_label: str
    confirmed_label: str
    triggered_gesture: str | None
    stability_progress: float
    confidence: float


class TemporalStabilizer:
    """Debounces frame-level predictions with hold, reset, and cooldown logic.

    A non-neutral gesture ``G`` confirms once a sliding ``window_sec`` window
    contains at least ``min_frames`` observations, ``G`` has been active for at
    least ``window_sec``, at least ``consensus_ratio`` of the window agrees on
    ``G``, and the mean confidence of ``G`` meets ``min_confidence``.

    A confirmed gesture triggers audio once on state entry. To re-trigger the
    same gesture, the user must first leave it continuously for ``reset_sec``
    and wait at least ``cooldown_sec`` since that gesture last triggered.
    """

    def __init__(
        self,
        window_sec: float = DEFAULT_HOLD_SECONDS,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        consensus_ratio: float = DEFAULT_CONSENSUS_RATIO,
        reset_sec: float = DEFAULT_RESET_SECONDS,
        cooldown_sec: float = DEFAULT_COOLDOWN_SECONDS,
        min_frames: int = 5,
    ) -> None:
        self.window_sec = float(window_sec)
        self.min_confidence = float(min_confidence)
        self.consensus_ratio = float(consensus_ratio)
        self.reset_sec = float(reset_sec)
        self.cooldown_sec = float(cooldown_sec)
        self.min_frames = max(1, int(min_frames))

        self._window: deque[tuple[float, str, float]] = deque()
        self._gesture_since: dict[str, float] = {}
        self._confirmed_label: str = "neutral"
        self._last_triggered_gesture: str | None = None
        self._last_trigger_times: dict[str, float] = {}
        self._away_since: float | None = None
        self._last_timestamp: float | None = None

    def reset(self) -> None:
        """Clear all sliding window and trigger state."""
        self._window.clear()
        self._gesture_since.clear()
        self._confirmed_label = "neutral"
        self._last_triggered_gesture = None
        self._last_trigger_times.clear()
        self._away_since = None
        self._last_timestamp = None

    def update(
        self,
        label: str | None,
        confidence: float,
        timestamp: float | None = None,
    ) -> StabilizerState:
        """Process one frame prediction and return the updated stabilizer state."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        if self._last_timestamp is not None and now < self._last_timestamp:
            now = self._last_timestamp
        self._last_timestamp = now

        if label is None or label == "":
            raw_label = "neutral"
            frame_conf = 0.0
        else:
            raw_label = label
            frame_conf = float(min(1.0, max(0.0, confidence)))

        self._window.append((now, raw_label, frame_conf))
        cutoff = now - self.window_sec - 1e-9
        while self._window and self._window[0][0] < cutoff:
            self._window.popleft()

        counts: dict[str, int] = {}
        conf_sums: dict[str, float] = {}
        for _, entry_label, entry_conf in self._window:
            counts[entry_label] = counts.get(entry_label, 0) + 1
            conf_sums[entry_label] = conf_sums.get(entry_label, 0.0) + entry_conf

        for tracked_label in list(self._gesture_since):
            if counts.get(tracked_label, 0) == 0:
                del self._gesture_since[tracked_label]

        if raw_label != "neutral" and raw_label not in self._gesture_since:
            self._gesture_since[raw_label] = now

        if self._confirmed_label != "neutral":
            if raw_label == self._confirmed_label:
                self._away_since = None
            else:
                if self._away_since is None:
                    self._away_since = now
                elif now - self._away_since >= self.reset_sec - 1e-9:
                    self._confirmed_label = "neutral"
                    self._last_triggered_gesture = None
                    self._away_since = None

        active_counts = {k: v for k, v in counts.items() if k != "neutral"}
        top_label: str | None = None
        top_count = 0
        if active_counts:
            top_label = max(active_counts, key=lambda k: active_counts[k])
            top_count = active_counts[top_label]

        total_frames = len(self._window)
        triggered_gesture: str | None = None
        stability_progress = 0.0

        if top_label is not None and total_frames > 0:
            ratio = top_count / total_frames
            mean_conf = conf_sums[top_label] / top_count
            hold_elapsed = now - self._gesture_since.get(top_label, now)

            is_confirmed = (
                total_frames >= self.min_frames
                and ratio >= self.consensus_ratio - 1e-9
                and mean_conf >= self.min_confidence - 1e-9
                and hold_elapsed >= self.window_sec - 1e-9
            )

            if is_confirmed:
                self._confirmed_label = top_label
                if raw_label == top_label:
                    self._away_since = None

                if top_label != self._last_triggered_gesture:
                    last_trigger = self._last_trigger_times.get(top_label)
                    cooldown_ok = (
                        last_trigger is None
                        or (now - last_trigger) >= self.cooldown_sec - 1e-9
                    )
                    if cooldown_ok:
                        triggered_gesture = top_label
                        self._last_triggered_gesture = top_label
                        self._last_trigger_times[top_label] = now

            if self._confirmed_label != "neutral" and raw_label == self._confirmed_label:
                stability_progress = 1.0
            else:
                ratio_prog = (
                    min(1.0, ratio / self.consensus_ratio)
                    if self.consensus_ratio > 0
                    else 1.0
                )
                frames_prog = (
                    min(1.0, total_frames / self.min_frames)
                    if self.min_frames > 0
                    else 1.0
                )
                time_prog = (
                    min(1.0, hold_elapsed / self.window_sec)
                    if self.window_sec > 0
                    else 1.0
                )
                stability_progress = min(ratio_prog, frames_prog, time_prog)
                if mean_conf < self.min_confidence - 1e-9:
                    conf_ratio = (
                        mean_conf / self.min_confidence
                        if self.min_confidence > 0
                        else 0.0
                    )
                    stability_progress = min(
                        stability_progress,
                        max(0.0, min(0.95, conf_ratio * 0.95)),
                    )
        elif self._confirmed_label != "neutral" and raw_label == self._confirmed_label:
            stability_progress = 1.0

        return StabilizerState(
            raw_label=raw_label,
            confirmed_label=self._confirmed_label,
            triggered_gesture=triggered_gesture,
            stability_progress=float(min(1.0, max(0.0, stability_progress))),
            confidence=frame_conf,
        )
