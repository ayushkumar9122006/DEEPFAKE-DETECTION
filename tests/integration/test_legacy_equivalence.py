"""The refactored components must compute the same numbers as the original scripts."""

import argparse
import importlib.util

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from deepfake_detection.models import build_model
from deepfake_detection.preprocessing.texture import laws_energy
from deepfake_detection.training.checkpoints import load_model
from deepfake_detection.training.losses import PseudoLabelContrastiveLoss
from deepfake_detection.utils.config import Config, ModelConfig
from tests.conftest import REPO


def _load(relative: str):
    path = REPO / "legacy" / relative
    spec = importlib.util.spec_from_file_location(f"legacy_{abs(hash(relative))}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_original_checkpoint_gives_identical_features(tmp_path):
    pytest.importorskip("einops")
    torch.manual_seed(0)
    original = _load("2.Ours-Mod/model.py").M2TRECL(image_size=224).eval()
    original.init_weights()
    # Same container as the original save_model(), including the DataParallel prefix.
    state = {f"module.{k}": v for k, v in original.state_dict().items()}
    torch.save({"args": argparse.Namespace(epochs=1), "model": state, "epoch": 1}, tmp_path / "o")
    with pytest.raises(ValueError, match="--config"):
        load_model(tmp_path / "o")
    model, _ = load_model(tmp_path / "o", Config())
    images = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        expected, actual = original(images), model(images)
    torch.testing.assert_close(actual.projection, expected[0], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(actual.contrastive, expected[1], atol=1e-4, rtol=1e-4)


def test_upstream_xception_gives_identical_features():
    original = _load("1.Auther-Org/model.py").ECL().eval()
    model = build_model(ModelConfig(name="xception")).eval()
    model.load_state_dict(original.state_dict(), strict=True)
    images = torch.randn(1, 3, 128, 128)
    with torch.inference_mode():
        torch.testing.assert_close(model(images).projection, original(images)[0])


@pytest.mark.parametrize(("folder", "weight"), [("2.Ours-Mod", 0.5), ("1.Auther-Org", 1.0)])
def test_loss_matches_original(folder, weight):
    original = _load(f"{folder}/loss.py").ECLoss(temperature=0.07)
    first, second = (F.normalize(torch.randn(16, 32), dim=1) for _ in range(2))
    labels = torch.randint(0, 2, (16,))
    expected = original(torch.stack([first, second], dim=1), labels)
    actual = PseudoLabelContrastiveLoss(0.07, weight)(first, second, labels)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_legacy_texture_mode_matches_original():
    pytest.importorskip("dlib")
    pytest.importorskip("skimage")
    original = _load("2.Ours-Mod/lib/vaf_util.py")
    image = np.random.default_rng(0).integers(0, 256, (80, 80, 3), dtype=np.uint8)
    filtered = original.filter_image(
        original.preprocess_image(image), original.generate_law_filters()
    )
    expected = np.stack(list(original.compute_energy(filtered, 10).values()))
    np.testing.assert_array_equal(laws_energy(image, "legacy_uint8"), expected)
