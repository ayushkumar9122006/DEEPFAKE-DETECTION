"""Face detection and cropping. All images in this module are RGB."""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import cv2
import numpy as np

Box = tuple[float, float, float, float]
FaceDetector = Callable[[np.ndarray], "Box | None"]


def square_box(box: Box, width: int, height: int, scale: float = 1.3) -> tuple[int, int, int]:
    """Expand a detection to a square inside the image. Returns ``(x, y, side)``."""
    x1, y1, x2, y2 = box
    side = int(max(x2 - x1, y2 - y1) * scale)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    x = max(int(cx - side // 2), 0)
    y = max(int(cy - side // 2), 0)
    side = min(width - x, height - y, side)
    return x, y, side


def crop_face(
    image: np.ndarray, detector: FaceDetector, size: int = 299, scale: float = 1.3
) -> np.ndarray | None:
    """Return the resized RGB crop of the detector's face, or ``None`` when there is none.

    The original ``get_crop`` detected on RGB but cropped from the BGR frame, so the encoder
    saw swapped channels at test time while training on RGB. Here the crop stays RGB.
    """
    box = detector(image)
    if box is None:
        return None
    height, width = image.shape[:2]
    x, y, side = square_box(box, width, height, scale)
    if side < 2:
        return None
    return cv2.resize(image[y : y + side, x : x + side], (size, size))


@contextmanager
def _allow_packaged_pickles() -> Iterator[None]:
    """Let facenet-pytorch read the pre-1.6 weight files shipped inside its own package.

    Recent PyTorch refuses that format under ``weights_only=True``. The exception is limited to
    constructing the detector; checkpoints and other files are never loaded in this scope.
    """
    name = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    previous = os.environ.get(name)
    os.environ[name] = "1"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            yield
    finally:
        if previous is None:
            del os.environ[name]
        else:
            os.environ[name] = previous


class MTCNNDetector:
    """Largest-face detector backed by ``facenet-pytorch`` (optional dependency)."""

    def __init__(self, device: str = "cpu", min_confidence: float = 0.9) -> None:
        try:
            from facenet_pytorch import MTCNN
        except ImportError as error:
            raise ImportError(
                "MTCNN needs facenet-pytorch. See 'Installation' in README.md."
            ) from error
        # select_largest makes the choice explicit when a frame shows several people.
        with _allow_packaged_pickles():
            self._mtcnn = MTCNN(device=device, select_largest=True).eval()
        self._min_confidence = min_confidence

    def __call__(self, image: np.ndarray) -> Box | None:
        from PIL import Image

        boxes, scores = self._mtcnn.detect(Image.fromarray(image))
        if boxes is None:
            return None
        for box, score in zip(boxes, scores, strict=True):
            if score is not None and score >= self._min_confidence:
                return tuple(float(v) for v in box)  # type: ignore[return-value]
        return None
