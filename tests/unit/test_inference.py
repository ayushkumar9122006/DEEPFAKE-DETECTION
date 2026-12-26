import itertools

import numpy as np
import pytest
from scipy.stats import spearmanr

from deepfake_detection.inference.authenticator import (
    Authenticator,
    VideoFeatures,
    adjacent_spearman,
)


def _cohort(n=6, frames=20, dim=32):
    """Cluster A drifts strongly between frames, cluster B barely moves."""
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 5, (2, dim))
    return [
        VideoFeatures(f"{name}{i}", centres[c] + rng.normal(0, noise, (frames, dim)))
        for c, (name, noise) in enumerate([("moving", 2.0), ("steady", 0.1)])
        for i in range(n)
    ]


def test_adjacent_spearman_matches_scipy():
    features = np.random.default_rng(0).normal(size=(6, 30))
    expected = [spearmanr(a, b).statistic for a, b in itertools.pairwise(features)]
    np.testing.assert_allclose(adjacent_spearman(features), expected)
    assert len(adjacent_spearman(np.ones((5, 8)))) == 0
    assert len(adjacent_spearman(np.empty((0, 0)))) == 0


def test_higher_correlation_cluster_is_fake():
    videos = _cohort()
    model = Authenticator.fit(videos)
    predictions = {v.video_id: model.predict(v) for v in videos}
    assert all(p.label == ("FAKE" if k.startswith("steady") else "REAL")
               for k, p in predictions.items())  # fmt: skip
    assert predictions["steady0"].score == 1.0


def test_vote_and_undecided():
    videos = _cohort()
    model = Authenticator.fit(videos)
    moving, steady = videos[0].features, videos[-1].features
    mixed = VideoFeatures("mixed", np.concatenate([moving[:4], steady[:12]]))
    assert model.predict(mixed).score == pytest.approx(0.75)
    tie = VideoFeatures("tie", np.concatenate([moving[:5], steady[:5]]))
    assert model.predict(tie).label == "REAL"
    short = model.predict(VideoFeatures("short", steady[:3]))
    assert short.label == "UNDECIDED" and short.score is None


def test_save_load(tmp_path):
    videos = _cohort()
    model = Authenticator.fit(videos, encoder_id="abc", feature="projection")
    model.save(tmp_path / "a.npz")
    loaded = Authenticator.load(tmp_path / "a.npz")
    assert (loaded.encoder_id, loaded.feature) == ("abc", "projection")
    assert [loaded.predict(v) for v in videos] == [model.predict(v) for v in videos]


def test_fit_needs_a_cohort():
    with pytest.raises(ValueError, match="at least two"):
        Authenticator.fit(_cohort()[:1])


def test_warns_when_correlation_cannot_name_the_clusters(caplog):
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 5, (2, 32))
    videos = [
        VideoFeatures(f"{c}{i}", centres[c] + rng.normal(0, 1.0, (20, 32)))
        for c in range(2)
        for i in range(6)
    ]
    # Same centre and same noise up to sign: identical correlations in both clusters.
    videos[6:] = [VideoFeatures(f"m{i}", -v.features) for i, v in enumerate(videos[:6])]
    Authenticator.fit(videos)
    assert "coin flip" in caplog.text
    caplog.clear()
    Authenticator.fit(_cohort())
    assert not caplog.text
