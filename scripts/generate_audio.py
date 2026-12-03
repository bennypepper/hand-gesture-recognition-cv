"""Generate pre-recorded Indonesian gesture voice clips using Supertonic 3."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hand_gesture.config import AUDIO_DIR, AUDIO_PHRASES

TARGET_SAMPLE_RATE = 44100


def postprocess_audio(
    wav: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    fade_ms: float = 10.0,
    pad_ms: float = 150.0,
) -> np.ndarray:
    """Apply edge fade-in/fade-out and symmetric silence padding to mono audio."""
    arr = np.asarray(wav, dtype=np.float32).squeeze()
    if arr.ndim != 1:
        arr = arr.reshape(-1)

    fade_samples = min(int(round((fade_ms / 1000.0) * sample_rate)), len(arr) // 2)
    if fade_samples > 0:
        fade = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        arr = arr.copy()
        arr[:fade_samples] *= fade
        arr[-fade_samples:] *= fade[::-1]

    pad_samples = int(round((pad_ms / 1000.0) * sample_rate))
    if pad_samples > 0:
        pad = np.zeros(pad_samples, dtype=np.float32)
        arr = np.concatenate([pad, arr, pad])

    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if peak > 1.0:
        arr = arr / peak

    return arr


def generate_clips(
    output_dir: Path = AUDIO_DIR,
    voice: str = "F1",
    lang: str = "id",
    total_steps: int = 8,
    speed: float = 1.0,
    fade_ms: float = 10.0,
    pad_ms: float = 150.0,
) -> list[Path]:
    """Synthesize all gesture WAV clips using Supertonic 3."""
    from supertonic import TTS as SupertonicTTS

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tts = SupertonicTTS(model="supertonic-3", auto_download=True)
    sample_rate = int(getattr(tts, "sample_rate", TARGET_SAMPLE_RATE))
    voice_style = tts.get_voice_style(voice_name=voice)

    generated: list[Path] = []
    for label, phrase in AUDIO_PHRASES.items():
        wav, _ = tts.synthesize(
            text=phrase,
            voice_style=voice_style,
            total_steps=total_steps,
            speed=speed,
            lang=lang,
        )
        processed = postprocess_audio(
            wav,
            sample_rate=sample_rate,
            fade_ms=fade_ms,
            pad_ms=pad_ms,
        )
        out_path = output_dir / f"{label}.wav"
        sf.write(str(out_path), processed, sample_rate, subtype="PCM_16")
        rms = float(np.sqrt(np.mean(np.square(processed)))) if len(processed) else 0.0
        duration_s = len(processed) / sample_rate
        print(
            f"Generated {out_path} | phrase={phrase!r} | sr={sample_rate}Hz | "
            f"duration={duration_s:.2f}s | rms={rms:.4f}"
        )
        generated.append(out_path)

    return generated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Indonesian gesture WAV clips via Supertonic 3.")
    parser.add_argument("--output-dir", type=Path, default=AUDIO_DIR, help="Output directory for WAV clips.")
    parser.add_argument("--voice", default="F1", help="Supertonic 3 voice style name (default: F1).")
    parser.add_argument("--lang", default="id", help="Language code (default: id).")
    parser.add_argument("--total-steps", type=int, default=8, help="Diffusion steps (default: 8).")
    parser.add_argument("--speed", type=float, default=1.0, help="Speech speed factor (default: 1.0).")
    parser.add_argument("--fade-ms", type=float, default=10.0, help="Edge fade-in/out duration in ms.")
    parser.add_argument("--pad-ms", type=float, default=150.0, help="Leading/trailing silence padding in ms.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_clips(
        output_dir=args.output_dir,
        voice=args.voice,
        lang=args.lang,
        total_steps=args.total_steps,
        speed=args.speed,
        fade_ms=args.fade_ms,
        pad_ms=args.pad_ms,
    )


if __name__ == "__main__":
    main()
