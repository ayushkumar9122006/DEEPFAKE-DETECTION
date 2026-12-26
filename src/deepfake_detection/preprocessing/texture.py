"""Laws texture-energy features of the eyes and teeth (Stage 1).

The feature definition follows the bundled upstream implementation, itself derived from
Matern et al. (2019). ``arithmetic`` selects the numeric behaviour:

* ``float32`` evaluates the filters as defined.
* ``legacy_uint8`` reproduces the original scripts, where subtracting the local mean from a
  ``uint8`` image wraps negative values around to ~255 and later sums overflow.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# 68-point landmark indices.
_INNER_MOUTH = slice(60, 68)
_RIGHT_EYE = slice(36, 42)
_LEFT_EYE = slice(42, 48)

_LAWS_VECTORS = {
    "L5": (1, 4, 6, 4, 1),
    "E5": (-1, -2, 0, 2, 1),
    "S5": (-1, 0, 2, 0, -1),
    "R5": (1, -4, 6, -4, 1),
}
_ENERGY_PAIRS = (
    ("L5", "E5"),
    ("L5", "R5"),
    ("E5", "S5"),
    ("L5", "S5"),
    ("E5", "R5"),
    ("S5", "R5"),
    ("S5", "S5"),
    ("R5", "R5"),
    ("E5", "E5"),
)
FEATURE_NAMES = tuple(f"{region}_{a}{b}" for region in ("eyes", "teeth") for a, b in _ENERGY_PAIRS)


def _box(size: int) -> np.ndarray:
    return np.full((size, size), 1.0 / size**2, dtype=np.float32)


def laws_energy(image: np.ndarray, arithmetic: str = "float32") -> np.ndarray:
    """Return the nine rotation-paired Laws energy maps of an RGB image, shape ``(9, H, W)``."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if arithmetic == "float32":
        gray = gray.astype(np.float32)
    elif arithmetic != "legacy_uint8":
        raise ValueError(f"Unknown texture arithmetic: {arithmetic}")
    centred = gray - cv2.filter2D(gray, -1, _box(15))

    def energy(a: str, b: str) -> np.ndarray:
        kernel = np.outer(_LAWS_VECTORS[b], _LAWS_VECTORS[a]).astype(np.float32)
        return cv2.filter2D(np.abs(cv2.filter2D(centred, -1, kernel)), -1, _box(10))

    maps = []
    for a, b in _ENERGY_PAIRS:
        maps.append(energy(a, b) if a == b else (energy(a, b) + energy(b, a)) / 2.0)
    return np.stack(maps)


def _masked_energy(image: np.ndarray, mask: np.ndarray, arithmetic: str) -> np.ndarray:
    return laws_energy(image, arithmetic)[:, mask].mean(axis=1, dtype=np.float32)


def convex_mask(shape: tuple[int, int], points: np.ndarray) -> np.ndarray:
    """Boolean mask of the convex hull of ``points`` given as ``(x, y)``."""
    points = np.clip(points, 0, [shape[1] - 1, shape[0] - 1]).astype(np.int32)
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(points), 1)
    return mask.astype(bool)


def _openness(points: np.ndarray, corners: tuple[int, int], *lids: tuple[list, list]) -> float:
    width = np.linalg.norm(points[corners[1]] - points[corners[0]])
    if np.isclose(width, 0.0):
        return 0.0
    upper, lower = lids[0]
    return float(np.linalg.norm(points[upper].mean(0) - points[lower].mean(0)) / width)


def eyes_open(landmarks: np.ndarray, threshold: float = 0.25) -> bool:
    points = landmarks.astype(np.float64)
    right = _openness(points, (36, 39), ([37, 38], [40, 41]))
    left = _openness(points, (42, 45), ([43, 44], [46, 47]))
    return right > threshold and left > threshold


def mouth_open(landmarks: np.ndarray, threshold: float = 0.15) -> bool:
    return _openness(landmarks.astype(np.float64), (60, 64), ([62], [66])) > threshold


def _teeth_mask(face: np.ndarray, mouth: np.ndarray) -> np.ndarray | None:
    """Brighter of two intensity clusters inside the mouth."""
    from sklearn.cluster import KMeans

    values = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY)[mouth].reshape(-1, 1).astype(np.float64)
    if len(np.unique(values)) < 2:
        return None
    model = KMeans(n_clusters=2, n_init=1, random_state=0).fit(values)
    teeth = np.zeros_like(mouth)
    teeth[mouth] = model.labels_ == int(np.argmax(model.cluster_centers_))
    return teeth if teeth.sum() / mouth.sum() >= 0.01 else None


def texture_features(
    face: np.ndarray, landmarks: np.ndarray, arithmetic: str = "float32", mouth_scale: int = 256
) -> np.ndarray | None:
    """18-D eye and teeth descriptor, or ``None`` if eyes or mouth are closed or too small."""
    if landmarks.shape != (68, 2):
        raise ValueError(f"Expected 68 landmarks, got shape {landmarks.shape}")
    if not (eyes_open(landmarks) and mouth_open(landmarks)):
        return None
    shape = face.shape[:2]
    eyes = convex_mask(shape, landmarks[_LEFT_EYE]) | convex_mask(shape, landmarks[_RIGHT_EYE])
    if eyes.sum() < 10:
        return None

    ratio = mouth_scale / max(shape)
    size = (max(1, int(shape[1] * ratio)), max(1, int(shape[0] * ratio)))
    mouth = convex_mask(shape, landmarks[_INNER_MOUTH]).astype(np.uint8)
    mouth = cv2.resize(mouth, size, interpolation=cv2.INTER_NEAREST).astype(bool)
    resized = cv2.resize(face, size, interpolation=cv2.INTER_LINEAR)
    if not mouth.any():
        return None
    teeth = _teeth_mask(resized, mouth)
    if teeth is None:
        return None
    return np.concatenate(
        [_masked_energy(face, eyes, arithmetic), _masked_energy(resized, teeth, arithmetic)]
    )


class DlibTextureExtractor:
    """Texture features of the most confident dlib face in an image."""

    def __init__(self, predictor_path: str | Path, arithmetic: str = "float32") -> None:
        try:
            import dlib
        except ImportError as error:
            raise ImportError("Stage 1 needs dlib: pip install dlib") from error
        if not Path(predictor_path).is_file():
            raise FileNotFoundError(
                f"dlib landmark model not found: {predictor_path}. See docs/DATASETS.md."
            )
        self._dlib = dlib
        self._detector = dlib.get_frontal_face_detector()
        self._predictor = dlib.shape_predictor(str(predictor_path))
        self.arithmetic = arithmetic

    def __call__(self, image: np.ndarray) -> tuple[np.ndarray | None, str]:
        """Return ``(features, status)`` with status ``ok``, ``no_face`` or ``closed_or_small``."""
        detections, _, _ = self._detector.run(image, 0, 0)
        if not detections:
            return None, "no_face"
        box = detections[0]
        shape = self._predictor(image, box)
        points = np.array([(shape.part(i).x, shape.part(i).y) for i in range(shape.num_parts)])
        left, top = max(0, box.left()), max(0, box.top())
        face = image[top : max(0, box.bottom()), left : max(0, box.right())]
        if min(face.shape[:2]) < 2:
            return None, "no_face"
        features = texture_features(face, points - [left, top], self.arithmetic)
        return features, "ok" if features is not None else "closed_or_small"
