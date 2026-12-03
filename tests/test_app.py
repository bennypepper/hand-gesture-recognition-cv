"""Unit tests for live camera cycling in hand_gesture.app."""

from __future__ import annotations

import numpy as np

from hand_gesture.app import cycle_camera


class _FakeCapture:
    def __init__(self, *, opened: bool = True, read_ok: bool = True) -> None:
        self._opened = opened
        self._read_ok = read_ok
        self.released = False
        self.props: dict[int, float] = {}

    def isOpened(self) -> bool:  # noqa: N802 - matches OpenCV VideoCapture API
        return self._opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._read_ok:
            return False, None
        return True, np.zeros((480, 640, 3), dtype=np.uint8)

    def set(self, prop_id: int, value: float) -> bool:
        self.props[prop_id] = value
        return True

    def release(self) -> None:
        self.released = True


def test_cycle_camera_switches_to_next_working_index_and_releases_old() -> None:
    cap0 = _FakeCapture(opened=True, read_ok=True)
    cap1 = _FakeCapture(opened=False, read_ok=False)
    cap2 = _FakeCapture(opened=True, read_ok=True)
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
