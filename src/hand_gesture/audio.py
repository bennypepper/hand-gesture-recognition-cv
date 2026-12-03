"""Asynchronous preloaded WAV audio playback with latest-wins preemption."""

from __future__ import annotations

import logging
import queue
import threading
from pathlib import Path
from typing import Protocol

import numpy as np
import sounddevice as sd
import soundfile as sf

from hand_gesture.config import ACTIVE_LABELS, AUDIO_DIR

logger = logging.getLogger(__name__)

_STOP_SENTINEL = object()


class AudioBackend(Protocol):
    """Minimal playback interface for sounddevice or headless test mocks."""

    def play(self, data: np.ndarray, samplerate: int) -> None: ...

    def wait(self) -> None: ...

    def stop(self) -> None: ...


class _SoundDeviceBackend:
    """Default playback backend backed by ``sounddevice``."""

    def play(self, data: np.ndarray, samplerate: int) -> None:
        sd.play(data, samplerate=samplerate)

    def wait(self) -> None:
        sd.wait()

    def stop(self) -> None:
        sd.stop()


class AsyncAudioPlayer:
    """Preloads gesture WAV clips and plays them on a background daemon thread.

    Uses a single-slot latest-wins queue and ``stop()`` preemption so rapid
    gesture changes never accumulate a backlog of delayed speech.
    """

    def __init__(
        self,
        audio_dir: Path = AUDIO_DIR,
        labels: tuple[str, ...] = ACTIVE_LABELS,
        backend: AudioBackend | None = None,
        muted: bool = False,
    ) -> None:
        self._audio_dir = Path(audio_dir)
        self._labels = tuple(labels)
        self._backend: AudioBackend = backend if backend is not None else _SoundDeviceBackend()
        self._muted = bool(muted)
        self._device_available = True
        self._closed = False
        self._currently_playing: str | None = None
        self._play_generation = 0
        self._lock = threading.Lock()
        self._queue: queue.Queue[object] = queue.Queue(maxsize=1)

        self._clips: dict[str, tuple[np.ndarray, int]] = {}
        self._preload_clips()

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="AsyncAudioPlayerWorker",
            daemon=True,
        )
        self._worker.start()

    def _preload_clips(self) -> None:
        for label in self._labels:
            wav_path = self._audio_dir / f"{label}.wav"
            if not wav_path.exists():
                logger.warning("Audio clip not found for gesture %r: %s", label, wav_path)
                continue
            data, samplerate = sf.read(str(wav_path), dtype="float32")
            self._clips[label] = (data, int(samplerate))

    @property
    def muted(self) -> bool:
        """Whether audio output is currently muted."""
        return self._muted

    @property
    def currently_playing(self) -> str | None:
        """Name of the gesture clip currently playing, or ``None`` if idle."""
        return self._currently_playing

    @property
    def loaded_gestures(self) -> tuple[str, ...]:
        """Tuple of gesture labels whose WAV buffers are loaded in memory."""
        return tuple(self._clips.keys())

    @property
    def device_available(self) -> bool:
        """False if the audio backend raised a device/PortAudio error."""
        return self._device_available

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _safe_stop(self) -> None:
        try:
            self._backend.stop()
        except Exception as exc:  # pragma: no cover - defensive for PortAudio errors
            self._device_available = False
            logger.debug("Audio stop failed (headless/no device): %s", exc)

    def play(self, gesture: str) -> None:
        """Queue ``gesture`` for immediate playback, preempting any active clip."""
        with self._lock:
            if self._closed or self._muted or gesture not in self._clips:
                return
            self._play_generation += 1
            gen = self._play_generation
            self._drain_queue()
            self._safe_stop()
            self._queue.put_nowait((gen, gesture))

    def toggle_mute(self) -> bool:
        """Toggle mute state, immediately halting active playback when muting."""
        with self._lock:
            self._muted = not self._muted
            if self._muted:
                self._play_generation += 1
                self._drain_queue()
                self._safe_stop()
                self._currently_playing = None
            return self._muted

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP_SENTINEL:
                break

            gen, gesture = item  # type: ignore[misc]
            with self._lock:
                if self._closed or self._muted or gen != self._play_generation:
                    continue
                clip = self._clips.get(gesture)
                if clip is None:
                    continue
                data, samplerate = clip
                self._currently_playing = gesture

            try:
                self._backend.play(data, samplerate)
                self._backend.wait()
            except Exception as exc:
                self._device_available = False
                logger.warning("Audio playback unavailable: %s", exc)
            finally:
                with self._lock:
                    if self._play_generation == gen or self._closed or self._muted:
                        self._currently_playing = None

    def close(self) -> None:
        """Stop playback and shut down the background audio thread."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._play_generation += 1
            self._drain_queue()
            self._safe_stop()
            self._currently_playing = None
            self._queue.put_nowait(_STOP_SENTINEL)

        if self._worker.is_alive():
            self._worker.join(timeout=1.0)

    def __enter__(self) -> AsyncAudioPlayer:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
