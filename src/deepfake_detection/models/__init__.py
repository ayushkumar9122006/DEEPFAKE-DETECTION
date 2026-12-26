"""Encoders."""

from __future__ import annotations

from torch import nn

from deepfake_detection.models.m2tr_inspired import M2TRInspiredEncoder
from deepfake_detection.models.outputs import EncoderOutput
from deepfake_detection.models.xception import XceptionEncoder
from deepfake_detection.utils.config import ModelConfig


def build_model(config: ModelConfig) -> nn.Module:
    if config.name == "m2tr_inspired":
        return M2TRInspiredEncoder(
            image_size=config.image_size,
            patch_size=config.patch_size,
            dim=config.dim,
            depth=config.depth,
            heads=config.heads,
            mlp_dim=config.mlp_dim,
            projection_dim=config.projection_dim,
        )
    if config.name == "xception":
        return XceptionEncoder(config.projection_dim)
    raise ValueError(f"Unknown model: {config.name}")


__all__ = ["EncoderOutput", "M2TRInspiredEncoder", "XceptionEncoder", "build_model"]
