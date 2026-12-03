"""Unit tests for AsyncAudioPlayer using a headless mock backend."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from hand_gesture.audio import AsyncAudioPlayer
from hand_gesture.config import ACTIVE_LABELS, AUDIO_DIR


class MockAudioBackend:
    """Thread-safe fake playback backend simulating blocking wait + preemption."""

    def __init__(self, *, block_play: bool = False, fail_on_play: bool = False) -> None:
        self.block_play = block_play
        self.fail_on_play = fail_on_play
        self.played: list[tuple[int, int]] = []
        self.stop_calls = 0
        self.play_started = threading.Event()
        self._release_wait = threading.Event()
        self.play_finished = threading.Event()
        self._lock = threading.Lock()

    def play(self, data: np.ndarray, samplerate: int) -> None:
        if self.fail_on_play:
            raise OSError("No output audio device available")
        with self._lock:
            self.played.append((len(data), samplerate))
            self._release_wait.clear()
        self.play_started.set()

    def wait(self) -> None:
        if self.block_play:
            self._release_wait.wait(timeout=2.0)
        self.play_finished.set()

    def stop(self) -> None:
        with self._lock:
            self.stop_calls += 1
        self._release_wait.set()


def _create_temp_wavs(tmp_path: Path) -> Path:
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    sr = 44100
    tone = np.zeros(4410, dtype=np.float32)
    tone[100:200] = 0.25
    for label in ACTIVE_LABELS:
        sf.write(str(audio_dir / f"{label}.wav"), tone, sr)
    return audio_dir


def test_preloads_wavs_and_plays_asynchronously(tmp_path: Path) -> None:
    audio_dir = _create_temp_wavs(tmp_path)
    backend = MockAudioBackend()

    with AsyncAudioPlayer(audio_dir=audio_dir, backend=backend) as player:
        assert set(player.loaded_gestures) == set(ACTIVE_LABELS)
        player.play("jempol")
        assert backend.play_started.wait(timeout=1.0)
        assert backend.play_finished.wait(timeout=1.0)
        # Allow worker thread finally block to clear currently_playing
        deadline = time.monotonic() + 1.0
        while player.currently_playing is not None and time.monotonic() < deadline:
            time.sleep(0.01)

        assert len(backend.played) == 1
        assert backend.played[0][1] == 44100
        assert player.currently_playing is None


def test_latest_wins_preemption_stops_previous_clip(tmp_path: Path) -> None:
    audio_dir = _create_temp_wavs(tmp_path)
    backend = MockAudioBackend(block_play=True)

    with AsyncAudioPlayer(audio_dir=audio_dir, backend=backend) as player:
        player.play("jempol")
        assert backend.play_started.wait(timeout=1.0)
        assert player.currently_playing == "jempol"

        backend.play_started.clear()
        backend.block_play = False
        player.play("ok")

        assert backend.stop_calls >= 2  # once before jempol, once preempting jempol
        assert backend.play_started.wait(timeout=1.0)
        assert len(backend.played) == 2


def test_toggle_mute_blocks_and_stops_playback(tmp_path: Path) -> None:
    audio_dir = _create_temp_wavs(tmp_path)
    backend = MockAudioBackend(block_play=True)

    with AsyncAudioPlayer(audio_dir=audio_dir, backend=backend) as player:
        player.play("mengepal")
        assert backend.play_started.wait(timeout=1.0)

        assert player.toggle_mute() is True
        assert player.muted is True
        assert player.currently_playing is None

        backend.play_started.clear()
        player.play("telapak_terbuka")
        time.sleep(0.05)
        assert len(backend.played) == 1

        assert player.toggle_mute() is False
        backend.block_play = False
        player.play("telapak_terbuka")
        assert backend.play_started.wait(timeout=1.0)
        assert len(backend.played) == 2


def test_unknown_gesture_and_headless_device_error_are_safe(tmp_path: Path) -> None:
    audio_dir = _create_temp_wavs(tmp_path)
    backend = MockAudioBackend(fail_on_play=True)

    with AsyncAudioPlayer(audio_dir=audio_dir, backend=backend) as player:
        player.play("neutral")
        time.sleep(0.03)
        assert backend.played == []

        player.play("ok")
        deadline = time.monotonic() + 1.0
        while player.device_available and time.monotonic() < deadline:
            time.sleep(0.01)
        assert player.device_available is False
        assert player.currently_playing is None


def test_preloads_production_audio_assets() -> None:
    backend = MockAudioBackend()
    with AsyncAudioPlayer(audio_dir=AUDIO_DIR, backend=backend) as player:
        assert set(player.loaded_gestures) == set(ACTIVE_LABELS)
        player.play("ok")
        assert backend.play_started.wait(timeout=1.0)
        assert backend.played[0][1] == 44100
        assert backend.played[0][0] > 44100  # > 1 second at 44.1 kHz

