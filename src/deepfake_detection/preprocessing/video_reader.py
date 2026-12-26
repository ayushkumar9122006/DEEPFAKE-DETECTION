"""Validated video decoding. Input videos are treated as untrusted files."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTENSIONS = frozenset({".mp4", ".mkv", ".avi", ".mov", ".webm"})
MAX_VIDEO_BYTES = 4 * 1024**3


class VideoError(RuntimeError):
    """Raised when a file cannot be used as a video."""


def list_videos(directory: str | Path) -> list[Path]:
    """Return the video files below ``directory`` in a deterministic order."""
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(root)
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS)


def validate_video(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_file():
        raise VideoError(f"Video not found: {path}")
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise VideoError(f"Unsupported video extension: {path.name}")
    size = path.stat().st_size
    if size == 0:
        raise VideoError(f"Video file is empty: {path.name}")
    if size > MAX_VIDEO_BYTES:
        raise VideoError(f"Video exceeds the {MAX_VIDEO_BYTES} byte limit: {path.name}")
    return path


def iter_frames(
    path: str | Path, max_frames: int | None = None
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(frame_index, RGB frame)``.

    With ``max_frames`` set, frames are sampled uniformly over the reported length. Decoding is
    sequential because seeking is unreliable for inter-coded video; frames that are not wanted
    are grabbed without being converted.
    """
    path = validate_video(path)
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise VideoError(f"Could not open video: {path.name}")
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        wanted: set[int] | None = None
        if max_frames is not None and total > max_frames:
            wanted = set(np.linspace(0, total - 1, max_frames).round().astype(int).tolist())
        index = yielded = 0
        while capture.grab():
            if wanted is None or index in wanted:
                ok, frame = capture.retrieve()
                if ok and frame is not None:
                    yielded += 1
                    yield index, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    # Containers with an unknown length report total <= 0.
                    if max_frames is not None and yielded >= max_frames:
                        break
            index += 1
        if yielded == 0:
            raise VideoError(f"No decodable frames in video: {path.name}")
    finally:
        capture.release()
