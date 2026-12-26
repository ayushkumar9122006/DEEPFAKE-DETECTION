"""Recover video identity from face-crop file names of the original experiments.

The original scripts used the first one or two ``_``-separated tokens as "the video". For names
like ``DF_033_097_0012_face_0.png`` the one-token rule turns a whole manipulation method into a
single video, so every one of its frames receives the same pseudo-label.
"""

from __future__ import annotations

import re
from pathlib import Path

from deepfake_detection.datasets.manifest import FaceRecord

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg"})


def parse_face_filename(name: str) -> tuple[str, int]:
    """Return ``(video_id, frame)``.

    Supported layouts: ``<video>_<frame>``, ``<video>_<frame>_face_<n>`` and
    ``<video>_face_<NNN>`` (three digits: the counter is the frame).
    """
    stem = Path(name).stem
    if match := re.fullmatch(r"(.+)_face_(\d{3,})", stem):
        return match[1], int(match[2])
    stem = re.sub(r"_face_\d{1,2}$", "", stem)
    if match := re.fullmatch(r"(.+)_(\d+)", stem):
        return match[1], int(match[2])
    raise ValueError(f"Cannot recover a video identifier from file name: {name}")


def index_flat_directory(directory: str | Path, dataset: str) -> list[FaceRecord]:
    """Build manifest records for a flat folder of crops named by the original convention."""
    records = []
    for path in sorted(Path(directory).iterdir()):
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            video_id, frame = parse_face_filename(path.name)
            records.append(FaceRecord(path.name, video_id, frame, dataset))
    return records


def source_identities(video_id: str) -> set[str]:
    """Source identities named in a video identifier.

    FaceForensics++ ``033_097`` mixes sources 033 and 097; Celeb-DF ``id4_id9_0006`` mixes id4
    and id9; UADFV ``0047_fake`` derives from 0047; DFD ``01_02__scene`` from actors 01 and 02.
    Falls back to the identifier itself.
    """
    for part in reversed(video_id.split("__")):
        if ids := re.findall(r"(?<![A-Za-z0-9])id\d+", part):
            return set(ids)
        if match := re.fullmatch(r"(?:[A-Za-z][A-Za-z0-9]*_)?(\d+)(?:_(\d+))?(?:_fake)?", part):
            return {number for number in match.groups() if number}
    return {video_id}
