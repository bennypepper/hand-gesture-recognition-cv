"""Unit tests for the TemporalStabilizer state machine."""

from __future__ import annotations

import pytest

from hand_gesture.stabilizer import StabilizerState, TemporalStabilizer


def _feed_frames(
    stabilizer: TemporalStabilizer,
    label: str | None,
    confidence: float,
    timestamps: list[float],
) -> list[StabilizerState]:
    return [stabilizer.update(label, confidence, timestamp=ts) for ts in timestamps]


def test_confirms_and_triggers_after_hold_window() -> None:
    stab = TemporalStabilizer()
    # 6 frames spaced 0.07s apart: 0.00 -> 0.35s (6 >= 5 frames, span = 0.35s)
    states = _feed_frames(stab, "jempol", 0.90, [0.00, 0.07, 0.14, 0.21, 0.28, 0.35])

    for early in states[:-1]:
        assert early.confirmed_label == "neutral"
        assert early.triggered_gesture is None
        assert 0.0 <= early.stability_progress < 1.0

    final = states[-1]
    assert final.raw_label == "jempol"
    assert final.confirmed_label == "jempol"
    assert final.triggered_gesture == "jempol"
    assert final.stability_progress == pytest.approx(1.0)


def test_rejects_short_burst_under_hold_duration() -> None:
    stab = TemporalStabilizer()
    # 5 frames compressed into 0.12s (< 0.35s hold) must not confirm yet.
    states = _feed_frames(stab, "ok", 0.95, [0.00, 0.03, 0.06, 0.09, 0.12])
    assert all(s.confirmed_label == "neutral" for s in states)
    assert all(s.triggered_gesture is None for s in states)


def test_rejects_noisy_single_frame_blip() -> None:
    stab = TemporalStabilizer()
    _feed_frames(stab, "neutral", 0.80, [0.00, 0.07, 0.14, 0.21, 0.28])
    blip = stab.update("ok", 0.99, timestamp=0.35)
    after = stab.update("neutral", 0.85, timestamp=0.42)

    assert blip.confirmed_label == "neutral"
    assert blip.triggered_gesture is None
    assert after.confirmed_label == "neutral"
    assert after.triggered_gesture is None


def test_tolerates_single_dropout_at_80_percent_consensus() -> None:
    stab = TemporalStabilizer()
    # 9 frames over 0.35s: 8 "telapak_terbuka" + 1 "neutral" -> 8/9 = 88.9% >= 80%
    sequence = [
        ("telapak_terbuka", 0.90, 0.00),
        ("telapak_terbuka", 0.88, 0.05),
        ("neutral", 0.60, 0.10),
        ("telapak_terbuka", 0.92, 0.15),
        ("telapak_terbuka", 0.87, 0.20),
        ("telapak_terbuka", 0.91, 0.25),
        ("telapak_terbuka", 0.89, 0.30),
        ("telapak_terbuka", 0.90, 0.35),
    ]
    states = [stab.update(lbl, conf, timestamp=ts) for lbl, conf, ts in sequence]
    assert states[-1].confirmed_label == "telapak_terbuka"
    assert states[-1].triggered_gesture == "telapak_terbuka"


def test_rejects_low_mean_confidence() -> None:
    stab = TemporalStabilizer()
    states = _feed_frames(stab, "mengepal", 0.62, [0.00, 0.07, 0.14, 0.21, 0.28, 0.35])
    assert states[-1].confirmed_label == "neutral"
    assert states[-1].triggered_gesture is None
    assert states[-1].stability_progress < 1.0


def test_no_repeat_spam_while_gesture_held() -> None:
    stab = TemporalStabilizer()
    timestamps = [round(i * 0.07, 2) for i in range(60)]  # 0.00 -> 4.13s (> 2.5s cooldown)
    states = _feed_frames(stab, "jempol", 0.92, timestamps)

    triggers = [s.triggered_gesture for s in states if s.triggered_gesture is not None]
    assert triggers == ["jempol"]


def test_neutral_and_no_hand_reset_after_040s_and_cooldown_enforced() -> None:
    stab = TemporalStabilizer()
    # Confirm & trigger "ok" at t=0.35
    states = _feed_frames(stab, "ok", 0.90, [0.00, 0.07, 0.14, 0.21, 0.28, 0.35])
    assert states[-1].triggered_gesture == "ok"

    # Drop to no-hand (None) for 0.42s (>= 0.40s reset_sec)
    reset_states = _feed_frames(stab, None, 0.0, [0.42, 0.52, 0.62, 0.72, 0.84])
    assert reset_states[0].confirmed_label == "ok"  # not reset immediately
    assert reset_states[-1].confirmed_label == "neutral"

    # Re-show "ok" at t=0.90..1.30 (elapsed since trigger = 0.95s < 2.5s cooldown)
    blocked = _feed_frames(stab, "ok", 0.95, [0.90, 0.98, 1.06, 1.14, 1.22, 1.30])
    assert blocked[-1].confirmed_label == "ok"
    assert all(s.triggered_gesture is None for s in blocked)

    # Reset again then trigger after cooldown (>= 2.85s since t=0.35)
    _feed_frames(stab, "neutral", 0.80, [1.40, 1.55, 1.70, 1.85])
    retriggered = _feed_frames(stab, "ok", 0.95, [2.50, 2.58, 2.66, 2.74, 2.82, 2.90])
    assert retriggered[-1].triggered_gesture == "ok"


def test_switching_to_different_gesture_triggers_on_state_change() -> None:
    stab = TemporalStabilizer()
    s1 = _feed_frames(stab, "jempol", 0.90, [0.00, 0.07, 0.14, 0.21, 0.28, 0.35])
    assert s1[-1].triggered_gesture == "jempol"

    s2 = _feed_frames(stab, "mengepal", 0.90, [0.42, 0.49, 0.56, 0.63, 0.70, 0.77, 0.84])
    triggers = [s.triggered_gesture for s in s2 if s.triggered_gesture is not None]
    assert triggers == ["mengepal"]


def test_reset_method_clears_state() -> None:
    stab = TemporalStabilizer()
    _feed_frames(stab, "jempol", 0.90, [0.00, 0.07, 0.14, 0.21, 0.28, 0.35])
    stab.reset()
    state = stab.update("neutral", 0.8, timestamp=0.40)
    assert state.confirmed_label == "neutral"
    assert state.triggered_gesture is None
    assert state.stability_progress == 0.0
