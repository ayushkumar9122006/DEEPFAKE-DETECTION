"""Checkpoint format and safe loading."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from deepfake_detection.models import build_model
from deepfake_detection.utils.config import Config

FORMAT_VERSION = 1


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    config: Config,
    epoch: int,
    metrics: dict[str, float],
    experiment_id: str,
    optimizer: torch.optim.Optimizer | None = None,
    labels: dict[str, int] | None = None,
) -> None:
    """Write atomically so that an interrupted save cannot destroy the previous checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "format_version": FORMAT_VERSION,
            "experiment_id": experiment_id,
            "epoch": epoch,
            "config": config.to_dict(),
            "metrics": metrics,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer else None,
            "labels": labels,
        },
        temporary,
    )
    os.replace(temporary, path)


def read_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    """Load with ``weights_only=True`` so that a crafted file cannot execute code.

    ``argparse.Namespace`` is allowed because the original scripts stored their options in it.
    """
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(f"{path} is not a checkpoint of this project")
    return checkpoint


def convert_legacy_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Drop the DataParallel prefix and the unused "multi-scale" branch."""
    state = {key.replace("module.", ""): value for key, value in state.items()}
    return {k: v for k, v in state.items() if not k.startswith("backbone.feature_extractor.")}


def load_model(
    path: str | Path, config: Config | None = None, device: str | torch.device = "cpu"
) -> tuple[nn.Module, Config]:
    """Build the model stored in ``path``. Original checkpoints need an explicit ``config``.

    Loading is strict: the original inference script fell back to ``strict=False``, which can
    silently leave the encoder randomly initialised.
    """
    checkpoint = read_checkpoint(path, device)
    state = checkpoint["model"]
    if "format_version" in checkpoint:
        config = Config.from_dict(checkpoint["config"])
    elif config is None:
        raise ValueError("This checkpoint predates embedded configurations: pass --config")
    else:
        state = convert_legacy_state(state)
    model = build_model(config.model)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), config
