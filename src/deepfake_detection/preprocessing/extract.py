"""Extract face crops from videos and record where each crop came from."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import cv2

from deepfake_detection.datasets.manifest import FaceRecord
from deepfake_detection.preprocessing.faces import FaceDetector, crop_face
from deepfake_detection.preprocessing.video_reader import VideoError, iter_frames, list_videos

logger = logging.getLogger(__name__)


@dataclass
class VideoStatus:
    """Processing outcome of one source video."""

    video_id: str
    source: str
    status: str
    frames_read: int = 0
    faces_saved: int = 0


def make_video_id(video: Path, root: Path) -> str:
    """Build a file-system-safe identifier that is unique within ``root``."""
    relative = video.relative_to(root).with_suffix("")
    return re.sub(r"[^A-Za-z0-9._-]+", "-", "__".join(relative.parts)).lstrip(".")


def extract_faces(
    video_dir: str | Path,
    output_dir: str | Path,
    dataset: str,
    detector: FaceDetector,
    frames_per_video: int = 32,
    face_size: int = 299,
    crop_scale: float = 1.3,
) -> tuple[list[FaceRecord], list[VideoStatus]]:
    """Save one crop per sampled frame. Unreadable videos are reported, not fatal.

    No label is derived or stored: directory names such as ``fake/`` only survive as part of
    the video identifier.
    """
    root, output = Path(video_dir).resolve(), Path(output_dir)
    records: list[FaceRecord] = []
    statuses: list[VideoStatus] = []
    seen: set[str] = set()
    for video in list_videos(root):
        video_id = make_video_id(video, root)
        if video_id in seen:
            raise ValueError(f"Two videos map to the same identifier: {video_id}")
        seen.add(video_id)
        status = VideoStatus(video_id, str(video.relative_to(root)), "ok")
        statuses.append(status)
        try:
            for frame_index, frame in iter_frames(video, frames_per_video):
                status.frames_read += 1
                face = crop_face(frame, detector, face_size, crop_scale)
                if face is None:
                    continue
                relative = Path(dataset) / video_id / f"{frame_index:06d}.png"
                target = output / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(target), cv2.cvtColor(face, cv2.COLOR_RGB2BGR)):
                    raise OSError(f"Could not write {target}")
                status.faces_saved += 1
                records.append(FaceRecord(relative.as_posix(), video_id, frame_index, dataset))
        except VideoError as error:
            logger.warning("%s", error)
            status.status = "unreadable"
            continue
        if status.faces_saved == 0:
            status.status = "no_face"
    return records, statuses
