"""KMeans/GMM clustering of texture features and video-level pseudo-labels.

Cluster identifiers are arbitrary: label 0 or 1 says nothing about real or fake. Stage 2 only
uses whether two samples share a label, so no ground truth is needed here.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class BinaryClusterer:
    """Two-cluster KMeans (hard) or GMM (probabilistic) with optional standardisation."""

    def __init__(
        self,
        method: str = "kmeans",
        standardize: bool = True,
        covariance_type: str = "full",
        seed: int = 42,
    ) -> None:
        if method not in {"kmeans", "gmm"}:
            raise ValueError(f"Unknown clustering method: {method}")
        self.method = method
        self.scaler = StandardScaler() if standardize else None
        self.model = (
            KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=seed)
            if method == "kmeans"
            else GaussianMixture(
                n_components=2,
                covariance_type=covariance_type,
                n_init=5,
                reg_covar=1e-6,
                random_state=seed,
            )
        )

    @staticmethod
    def _check(features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2 or len(features) == 0:
            raise ValueError(f"Expected a non-empty 2-D feature matrix, got {features.shape}")
        if not np.isfinite(features).all():
            raise ValueError("Features contain NaN or infinite values")
        return features

    def fit(self, features: np.ndarray) -> BinaryClusterer:
        features = self._check(features)
        if len(np.unique(features, axis=0)) < 2:
            raise ValueError("Clustering needs at least two distinct samples")
        self.model.fit(self.scaler.fit_transform(features) if self.scaler else features)
        converged = (
            self.model.converged_
            if self.method == "gmm"
            else self.model.n_iter_ < self.model.max_iter
        )
        if not converged:
            logger.warning("%s did not converge", self.method)
        return self

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(labels, confidence)`` with confidence in [0, 1].

        GMM: ``2 * max posterior - 1``. KMeans: ``(d_far - d_near) / (d_far + d_near)``, a
        geometric margin rather than a probability. The two scales are not comparable.
        """
        features = self._check(features)
        if self.scaler:
            features = self.scaler.transform(features)
        if self.method == "gmm":
            posterior = self.model.predict_proba(features)
            return posterior.argmax(1), 2 * posterior.max(1) - 1
        distances = self.model.transform(features)
        total = distances.sum(1)
        margin = np.abs(distances[:, 0] - distances[:, 1])
        return distances.argmin(1), np.divide(margin, total, np.zeros_like(margin), where=total > 0)


@dataclass(frozen=True)
class VideoLabel:
    label: int
    agreement: float
    n_images: int


def vote_by_video(labels: Sequence[int], video_keys: Sequence[str]) -> dict[str, VideoLabel]:
    """Majority vote over the images of each video. Ties resolve to the smaller label."""
    if len(labels) != len(video_keys):
        raise ValueError("labels and video_keys must have the same length")
    counts: dict[str, np.ndarray] = {}
    for label, key in zip(labels, video_keys, strict=True):
        counts.setdefault(key, np.zeros(2, dtype=int))[int(label)] += 1
    return {
        key: VideoLabel(int(c.argmax()), float(c.max() / c.sum()), int(c.sum()))
        for key, c in counts.items()
    }


def check_grouping(video_keys: Sequence[str]) -> None:
    """Reject groupings that are too coarse to be videos.

    The original 26k, 32k and 126k runs grouped by the first file-name token and ended up with
    five "videos" (YT, DF, F2F, ...), i.e. one pseudo-label per manipulation method.
    """
    unique = len(set(video_keys))
    if unique < 2 or (len(video_keys) >= 1000 and len(video_keys) / unique > 1000):
        raise ValueError(
            f"{len(video_keys)} images fall into only {unique} videos. "
            "The video identifiers are probably wrong."
        )


def cluster_quality(
    features: np.ndarray, clusterer: BinaryClusterer, seeds: Sequence[int] = range(5)
) -> dict[str, float]:
    """Label-free diagnostics: balance, confidence, silhouette and stability across seeds."""
    labels, confidence = clusterer.predict(features)
    scaled = clusterer.scaler.transform(features) if clusterer.scaler else np.asarray(features)
    runs = [
        BinaryClusterer(
            clusterer.method,
            standardize=False,
            covariance_type=getattr(clusterer.model, "covariance_type", "full"),
            seed=seed,
        )
        .fit(scaled)
        .predict(scaled)[0]
        for seed in seeds
    ]
    return {
        "cluster_1_share": float(labels.mean()),
        "mean_confidence": float(confidence.mean()),
        "silhouette": float(
            silhouette_score(scaled, labels, sample_size=min(5000, len(scaled)), random_state=0)
        )
        if len(set(labels.tolist())) > 1 and len(scaled) > 2
        else float("nan"),
        "seed_stability_ari": float(np.mean([adjusted_rand_score(labels, run) for run in runs])),
    }
