"""Synthetic inputs. No dataset, GPU, dlib or MTCNN is needed."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from deepfake_detection.utils.config import Config

REPO = Path(__file__).resolve().parents[1]


def write_video(path: Path, frames: int = 12, size: int = 64, seed: int = 0) -> Path:
    """Write a red-dominant noisy video (red makes channel swaps detectable)."""
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (size, size))
    assert writer.isOpened()
    for _ in range(frames):
        frame = np.zeros((size, size, 3), np.uint8)
        frame[..., 2] = 200  # BGR: red
        frame[..., 1] = rng.integers(0, 60, (size, size))
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def video(tmp_path: Path) -> Path:
    return write_video(tmp_path / "clip.avi")


@pytest.fixture
def tiny_config() -> Config:
    return Config.from_dict(
        {
            "seed": 0,
            "model": {
                "image_size": 32,
                "patch_size": 16,
                "dim": 32,
                "depth": 1,
                "heads": 2,
                "mlp_dim": 32,
                "projection_dim": 8,
            },
            "training": {"batch_size": 4, "epochs": 2, "num_workers": 0, "checkpoint_interval": 0},
            "preprocessing": {"face_size": 32},
        }
    )


def centre_detector(image: np.ndarray) -> tuple[float, float, float, float]:
    height, width = image.shape[:2]
    return width * 0.25, height * 0.25, width * 0.75, height * 0.75


def no_face_detector(image: np.ndarray) -> None:
    return None
