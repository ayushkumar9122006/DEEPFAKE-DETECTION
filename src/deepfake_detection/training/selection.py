"""Confidence-based selection and relabelling of training samples."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.cluster import KMeans


def select_confident_samples(
    features: np.ndarray, names: Sequence[str], fraction: float, seed: int = 0
) -> dict[str, int]:
    """Re-cluster learned features and keep the ``fraction`` closest to each centroid.

    Distance is cosine, as in the paper. The original fork ignored ``--k`` and always kept 20%.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if len(features) != len(names):
        raise ValueError("features and names must have the same length")
    features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    if len(np.unique(features.round(6), axis=0)) < 2:
        raise RuntimeError("Encoder features have collapsed to a single point")
    model = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(features)
    centres = model.cluster_centers_
    centres = centres / np.maximum(np.linalg.norm(centres, axis=1, keepdims=True), 1e-12)
    selected: dict[str, int] = {}
    for label in (0, 1):
        members = np.flatnonzero(model.labels_ == label)
        distance = 1.0 - features[members] @ centres[label]
        keep = members[np.argsort(distance, kind="stable")][: max(1, int(fraction * len(members)))]
        selected.update({names[i]: label for i in keep})
    return selected
