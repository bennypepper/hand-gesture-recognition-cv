"""Unit tests for live camera opening and cycling in hand_gesture.app."""

from __future__ import annotations

import cv2
import numpy as np

from hand_gesture.app import compute_window_size, cycle_camera, fit_frame_to_bounds, open_camera


class _FakeCapture:
    def __init__(
        self,
        *,
        opened: bool = True,
        read_ok: bool = True,
        raise_on_read: bool = False,
        require_resolution_before_read: bool = False,
    ) -> None:
        self._opened = opened
        self._read_ok = read_ok
        self._raise_on_read = raise_on_read
        self._require_resolution_before_read = require_resolution_before_read
        self.released = False
        self.props: dict[int, float] = {}
        self.call_order: list[str] = []

    def isOpened(self) -> bool:  # noqa: N802 - matches OpenCV VideoCapture API
        return self._opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.call_order.append("read")
        if self._raise_on_read:
            raise cv2.error("simulated MSMF Mat step assertion failure")
        if self._require_resolution_before_read and (
            cv2.CAP_PROP_FRAME_WIDTH not in self.props
            or cv2.CAP_PROP_FRAME_HEIGHT not in self.props
        ):
            return False, None
        if not self._read_ok:
            return False, None
        return True, np.zeros((480, 640, 3), dtype=np.uint8)

    def set(self, prop_id: int, value: float) -> bool:
        self.call_order.append(f"set:{prop_id}")
        self.props[prop_id] = value
        return True

    def release(self) -> None:
        self.released = True


def test_open_camera_falls_back_to_first_working_index() -> None:
    cap0 = _FakeCapture(opened=False)
    cap1 = _FakeCapture(opened=True, read_ok=True, require_resolution_before_read=True)

    def factory(idx: int) -> _FakeCapture:
        if idx == 0:
            return cap0
        if idx == 1:
            return cap1
        return _FakeCapture(opened=False)

    cap, idx = open_camera(0, width=1280, height=720, max_index=3, capture_factory=factory)

    assert cap is cap1
    assert idx == 1
    assert cap0.released is True
    assert cap1.props[cv2.CAP_PROP_FRAME_WIDTH] == 1280
    assert cap1.props[cv2.CAP_PROP_FRAME_HEIGHT] == 720
    assert cap1.call_order.index("read") > cap1.call_order.index(f"set:{cv2.CAP_PROP_FRAME_HEIGHT}")


def test_cycle_camera_skips_cv2_error_and_switches_to_next_working_index() -> None:
    cap0 = _FakeCapture(opened=True, read_ok=True)
    cap1 = _FakeCapture(opened=True, raise_on_read=True)
    cap2 = _FakeCapture(opened=True, read_ok=True, require_resolution_before_read=True)
    created: dict[int, _FakeCapture] = {1: cap1, 2: cap2}

    def factory(idx: int) -> _FakeCapture:
        cap = created.get(idx)
        if cap is None:
            cap = _FakeCapture(opened=False, read_ok=False)
            created[idx] = cap
        return cap

    new_cap, new_idx, switched = cycle_camera(
        cap0,
        0,
        width=1280,
        height=720,
        max_index=3,
        capture_factory=factory,
    )

    assert switched is True
    assert new_idx == 2
    assert new_cap is cap2
    assert cap0.released is True
    assert cap1.released is True
    assert cap2.released is False


def test_cycle_camera_wraps_around_to_zero() -> None:
    cap2 = _FakeCapture(opened=True, read_ok=True)
    cap0 = _FakeCapture(opened=True, read_ok=True)

    def factory(idx: int) -> _FakeCapture:
        if idx == 0:
            return cap0
        return _FakeCapture(opened=True, read_ok=False)

    new_cap, new_idx, switched = cycle_camera(
        cap2,
        2,
        width=640,
        height=480,
        max_index=3,
        capture_factory=factory,
    )

    assert switched is True
    assert new_idx == 0
    assert new_cap is cap0
    assert cap2.released is True


def test_cycle_camera_keeps_current_when_no_other_camera_available() -> None:
    cap0 = _FakeCapture(opened=True, read_ok=True)
    probed: list[_FakeCapture] = []

    def factory(idx: int) -> _FakeCapture:
        cap = _FakeCapture(opened=False, read_ok=False)
        probed.append(cap)
        return cap

    new_cap, new_idx, switched = cycle_camera(
        cap0,
        0,
        width=1280,
        height=720,
        max_index=3,
        capture_factory=factory,
    )

    assert switched is False
    assert new_idx == 0
    assert new_cap is cap0
    assert cap0.released is False
    assert len(probed) == 3
    assert all(c.released for c in probed)


def test_fit_frame_to_bounds_downscales_oversized_and_preserves_small() -> None:
    hd_1080p = np.zeros((1080, 1920, 3), dtype=np.uint8)
    fitted = fit_frame_to_bounds(hd_1080p, max_width=1280, max_height=720)
    assert fitted.shape == (720, 1280, 3)

    vga = np.zeros((480, 640, 3), dtype=np.uint8)
    unchanged = fit_frame_to_bounds(vga, max_width=1280, max_height=720)
    assert unchanged is vga


def test_compute_window_size_fits_within_monitor_ratio_preserving_aspect() -> None:
    win_w, win_h = compute_window_size(1280, 720, screen_w=1366, screen_h=768, max_screen_ratio=0.82)
    assert win_w <= int(1366 * 0.82)
    assert win_h <= int(768 * 0.82)
    assert abs((win_w / win_h) - (1280 / 720)) < 0.02

    win_w_full, win_h_full = compute_window_size(1280, 720, screen_w=1920, screen_h=1080, max_screen_ratio=0.82)
    assert (win_w_full, win_h_full) == (1280, 720)
