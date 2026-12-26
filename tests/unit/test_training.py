import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from deepfake_detection.training.losses import PseudoLabelContrastiveLoss
from deepfake_detection.training.selection import select_confident_samples
from deepfake_detection.training.trainer import one_cycle_lr


def _views(n=4, dim=8, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return (F.normalize(torch.randn(n, dim, generator=generator), dim=1) for _ in range(2))


def test_loss_without_shared_labels_is_simclr():
    first, second = _views(2)
    loss = PseudoLabelContrastiveLoss(0.5)(first, second, torch.tensor([0, 1]))
    z = torch.cat([first, second])
    similarity = (z @ z.T / 0.5).fill_diagonal_(float("-inf"))
    expected = F.cross_entropy(similarity, torch.tensor([2, 3, 0, 1]))
    torch.testing.assert_close(loss, expected)


def test_loss_prefers_label_consistent_embeddings():
    labels = torch.tensor([0, 0, 1, 1])
    good = F.one_hot(labels, 2).float()
    bad = F.one_hot(torch.tensor([0, 1, 0, 1]), 2).float()
    loss = PseudoLabelContrastiveLoss()
    assert loss(good, good, labels) < loss(bad, bad, labels)


def test_loss_rejects_bad_input():
    first, second = _views(4)
    with pytest.raises(ValueError):
        PseudoLabelContrastiveLoss()(first, second, torch.tensor([0, 1]))
    with pytest.raises(ValueError):
        PseudoLabelContrastiveLoss(temperature=0)


def test_learning_rate_matches_original_run_log():
    # (epoch, rate at the end of the epoch) from legacy/resultSHH/training.log
    logged = {1: 6.349863e-05, 5: 5.200932e-04, 10: 1e-3, 20: 9.698390e-04, 79: 1.284166e-04}
    for epoch, rate in logged.items():
        assert one_cycle_lr(epoch / 100, 1e-3) == pytest.approx(rate, rel=2e-3)
    assert one_cycle_lr(1.0, 1e-3) == pytest.approx(4e-9)
    assert not math.isnan(one_cycle_lr(0.0, 1e-3))


def test_selection_keeps_samples_nearest_to_their_centroid():
    angles = np.concatenate([np.linspace(0, 0.5, 11), np.pi / 2 + np.linspace(0, 0.5, 11)])
    features = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    names = [f"{i}" for i in range(22)]
    selected = select_confident_samples(features, names, 0.3)
    assert set(selected) == {"4", "5", "6", "15", "16", "17"}
    assert len({selected[n] for n in ("4", "5", "6")}) == 1
    assert selected["5"] != selected["16"]
    assert len(select_confident_samples(features, names, 1.0)) == 22


def test_selection_detects_collapse():
    with pytest.raises(RuntimeError, match="collapsed"):
        select_confident_samples(np.ones((10, 4)), [str(i) for i in range(10)], 0.5)
