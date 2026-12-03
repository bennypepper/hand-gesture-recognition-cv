"""Download the official MediaPipe HandLandmarker model asset."""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hand_gesture.config import HAND_LANDMARKER_PATH

DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


def download_model(
    url: str = DEFAULT_MODEL_URL,
    output_path: Path = HAND_LANDMARKER_PATH,
    force: bool = False,
) -> Path:
    """Download the MediaPipe HandLandmarker task bundle if missing or forced."""
    output_path = Path(output_path)
    if output_path.exists() and output_path.stat().st_size > 0 and not force:
        print(f"Model already present at {output_path} ({output_path.stat().st_size:,} bytes).")
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".part")

    print(f"Downloading {url} -> {output_path} ...")
    try:
        urllib.request.urlretrieve(url, tmp_path)
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError("Downloaded model file is empty.")
        tmp_path.replace(output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    print(f"Saved {output_path} ({output_path.stat().st_size:,} bytes).")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download MediaPipe HandLandmarker model.")
    parser.add_argument("--url", default=DEFAULT_MODEL_URL, help="Model download URL.")
    parser.add_argument(
        "--output",
        type=Path,
        default=HAND_LANDMARKER_PATH,
        help="Destination path for hand_landmarker.task.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the destination file already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    download_model(url=args.url, output_path=args.output, force=args.force)


if __name__ == "__main__":
    main()
