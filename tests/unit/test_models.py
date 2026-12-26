import pytest
import torch

from deepfake_detection.models import build_model
from deepfake_detection.training.checkpoints import load_model, read_checkpoint, save_checkpoint
from deepfake_detection.utils.config import Config, ModelConfig


def test_output_shapes_and_gradients(tiny_config):
    model = build_model(tiny_config.model)
    output = model(torch.randn(3, 3, 32, 32))
    assert output.encoder.shape == (3, 32) and output.projection.shape == (3, 8)
    torch.testing.assert_close(output.contrastive.norm(dim=1), torch.ones(3))
    (output.contrastive * torch.randn(3, 8)).sum().backward()
    # The original model had 4.7 M parameters that never received a gradient.
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_wrong_input_size_is_rejected(tiny_config):
    with pytest.raises(ValueError, match="Expected"):
        build_model(tiny_config.model)(torch.randn(1, 3, 48, 48))


def test_xception_forward():
    output = build_model(ModelConfig(name="xception")).eval()(torch.randn(1, 3, 96, 96))
    assert output.encoder.shape == (1, 2048) and output.projection.shape == (1, 128)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_forward_matches_cpu(tiny_config):
    model, images = build_model(tiny_config.model).eval(), torch.randn(2, 3, 32, 32)
    cpu = model(images).encoder
    torch.testing.assert_close(model.cuda()(images.cuda()).encoder.cpu(), cpu, atol=1e-4, rtol=1e-4)


def test_checkpoint_round_trip(tiny_config, tmp_path):
    model = build_model(tiny_config.model).eval()
    save_checkpoint(tmp_path / "m.pth", model, tiny_config, 3, {"val_loss": 1.0}, "exp")
    loaded, config = load_model(tmp_path / "m.pth")
    images = torch.randn(2, 3, 32, 32)
    torch.testing.assert_close(loaded(images).encoder, model(images).encoder)
    assert config.model == tiny_config.model
    assert read_checkpoint(tmp_path / "m.pth")["epoch"] == 3


class _Payload:
    def __reduce__(self):
        return print, ("executed",)


def test_malicious_checkpoint_is_not_executed(tmp_path, capsys):
    torch.save({"model": _Payload()}, tmp_path / "evil.pth")
    with pytest.raises(Exception, match=r"[Ww]eights"):
        read_checkpoint(tmp_path / "evil.pth")
    assert "executed" not in capsys.readouterr().out


def test_config_rejects_unknown_keys_and_values(tmp_path):
    with pytest.raises(ValueError, match="Unknown keys"):
        Config.from_dict({"training": {"k": 0.5}})
    with pytest.raises(ValueError, match="Unknown config sections"):
        Config.from_dict({"optimiser": {}})
    with pytest.raises(ValueError, match="divisible"):
        Config.from_dict({"model": {"image_size": 225}})
    Config().save(tmp_path / "c.yaml")
    assert Config.load(tmp_path / "c.yaml") == Config()
