"""Stage 3: cluster frame features and name the clusters by inter-frame correlation.

Two decisions are made without labels:

1. KMeans splits all frame features of a *cohort* of videos; each video joins the cluster that
   holds most of its frames.
2. The cluster whose videos have the higher mean Spearman correlation between adjacent frames
   is called FAKE. This is the rule of the paper (Section VI) and of the original scripts. It
   is an assumption about the data, not something the method can verify: if it is wrong, every
   prediction is inverted.

The cohort makes the original method transductive. Storing the centroids and the cluster naming
lets a fitted authenticator classify one further video.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, rankdata
from sklearn.cluster import KMeans

logger = logging.getLogger(__name__)


@dataclass
class VideoFeatures:
    video_id: str
    features: np.ndarray
    """Frame features in temporal order, shape ``(frames, dim)``."""


@dataclass
class VideoPrediction:
    video_id: str
    label: str
    score: float | None
    """Share of the video's frames in the FAKE cluster. Not a calibrated probability."""
    correlation: float | None
    faces: int


def adjacent_spearman(features: np.ndarray) -> np.ndarray:
    """Spearman correlation of each frame feature with the next, dropping undefined values."""
    if features.ndim != 2:
        raise ValueError("features must have shape (frames, dim)")
    if len(features) < 2:
        return np.empty(0)
    ranks = rankdata(features, axis=1)
    ranks -= ranks.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(ranks, axis=1)
    denominator = norms[:-1] * norms[1:]
    valid = denominator > 0
    return (ranks[:-1] * ranks[1:]).sum(1)[valid] / denominator[valid]


class Authenticator:
    def __init__(
        self,
        centres: np.ndarray,
        fake_cluster: int,
        cluster_correlation: np.ndarray,
        min_correlations: int = 3,
        encoder_id: str = "",
        feature: str = "encoder",
    ) -> None:
        self.centres = centres
        self.fake_cluster = int(fake_cluster)
        self.cluster_correlation = cluster_correlation
        self.min_correlations = int(min_correlations)
        self.encoder_id = encoder_id
        self.feature = feature

    @classmethod
    def fit(
        cls,
        videos: Sequence[VideoFeatures],
        min_correlations: int = 3,
        seed: int = 42,
        encoder_id: str = "",
        feature: str = "encoder",
    ) -> Authenticator:
        usable, correlations = [], []
        for video in videos:
            values = adjacent_spearman(video.features)
            if len(values) >= min_correlations:
                usable.append(video)
                correlations.append(values.mean())
        if len(usable) < 2:
            raise ValueError("Fitting needs at least two videos with enough detected faces")
        model = KMeans(n_clusters=2, n_init=10, random_state=seed)
        model.fit(np.concatenate([v.features for v in usable]).astype(np.float64))
        result = cls(model.cluster_centers_, 0, np.zeros(2), min_correlations, encoder_id, feature)
        members = np.array([result._share(v.features, 1) > 0.5 for v in usable], dtype=int)
        if len(set(members.tolist())) < 2:
            raise ValueError("All videos fall into one cluster, so real and fake are undefined")
        values = np.array(correlations)
        result.cluster_correlation = np.array([values[members == c].mean() for c in (0, 1)])
        result.fake_cluster = int(result.cluster_correlation.argmax())
        p_value = mannwhitneyu(values[members == 0], values[members == 1]).pvalue
        if p_value > 0.05:
            logger.warning(
                "Inter-frame correlation does not separate the clusters (p=%.2f). Which one is "
                "called FAKE is close to a coin flip.",
                p_value,
            )
        return result

    def _share(self, features: np.ndarray, cluster: int) -> float:
        distances = np.linalg.norm(features[:, None] - self.centres[None], axis=2)
        return float((distances.argmin(1) == cluster).mean())

    def predict(self, video: VideoFeatures) -> VideoPrediction:
        """Majority vote over frames. Videos with too few faces are UNDECIDED, not REAL."""
        correlations = adjacent_spearman(video.features)
        if len(correlations) < self.min_correlations:
            return VideoPrediction(video.video_id, "UNDECIDED", None, None, len(video.features))
        if video.features.shape[1] != self.centres.shape[1]:
            raise ValueError("Feature size differs from the fitted authenticator")
        score = self._share(video.features, self.fake_cluster)
        label = "FAKE" if score > 0.5 else "REAL"
        mean = float(correlations.mean())
        return VideoPrediction(video.video_id, label, score, mean, len(video.features))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            np.savez(
                handle,
                centres=self.centres,
                fake_cluster=self.fake_cluster,
                cluster_correlation=self.cluster_correlation,
                min_correlations=self.min_correlations,
                encoder_id=self.encoder_id,
                feature=self.feature,
            )

    @classmethod
    def load(cls, path: str | Path) -> Authenticator:
        with np.load(path, allow_pickle=False) as data:
            return cls(
                data["centres"],
                int(data["fake_cluster"]),
                data["cluster_correlation"],
                int(data["min_correlations"]),
                str(data["encoder_id"]),
                str(data["feature"]),
            )
