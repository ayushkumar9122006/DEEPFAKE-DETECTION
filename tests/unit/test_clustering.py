import numpy as np
import pytest

from deepfake_detection.clustering.pseudo_labels import (
    BinaryClusterer,
    check_grouping,
    cluster_quality,
    vote_by_video,
)


def _blobs(n=100, gap=8.0):
    rng = np.random.default_rng(0)
    features = np.concatenate([rng.normal(0, 1, (n, 4)), rng.normal(gap, 1, (n, 4))])
    return features, np.repeat([0, 1], n)


@pytest.mark.parametrize("method", ["kmeans", "gmm"])
def test_recovers_separated_clusters(method):
    features, truth = _blobs()
    clusterer = BinaryClusterer(method).fit(features)
    labels, confidence = clusterer.predict(features)
    assert max((labels == truth).mean(), (labels != truth).mean()) == 1.0
    assert ((confidence >= 0) & (confidence <= 1)).all()
    repeat, _ = BinaryClusterer(method).fit(features).predict(features)
    np.testing.assert_array_equal(labels, repeat)
    quality = cluster_quality(features, clusterer)
    assert quality["seed_stability_ari"] == 1.0 and quality["silhouette"] > 0.5


def test_standardisation_matters_when_scales_differ():
    features, truth = _blobs()
    noise = np.random.default_rng(1).normal(0, 1e4, (len(features), 1))
    features = np.hstack([features, noise])

    def agreement(standardize):
        labels, _ = BinaryClusterer(standardize=standardize).fit(features).predict(features)
        return max((labels == truth).mean(), (labels != truth).mean())

    assert agreement(True) > 0.95 > 0.7 > agreement(False)


@pytest.mark.parametrize(
    "features",
    [np.empty((0, 4)), np.ones(5), np.full((4, 2), np.nan), np.ones((10, 3))],
    ids=["empty", "1d", "nan", "identical"],
)
def test_invalid_features(features):
    with pytest.raises(ValueError):
        BinaryClusterer().fit(features)


def test_unknown_method():
    with pytest.raises(ValueError):
        BinaryClusterer("dbscan")


def test_vote_by_video():
    votes = vote_by_video([1, 1, 0, 0, 1], ["a", "a", "a", "b", "b"])
    assert votes["a"].label == 1 and votes["a"].agreement == pytest.approx(2 / 3)
    assert votes["b"].label == 0 and votes["b"].agreement == 0.5
    with pytest.raises(ValueError):
        vote_by_video([0], ["a", "b"])


def test_prefix_grouping_of_the_original_runs_is_rejected():
    with pytest.raises(ValueError, match="only 5 videos"):
        check_grouping(["YT", "DF", "F2F", "FS", "NT"] * 5000)
    check_grouping([f"video{i % 800}" for i in range(25000)])
