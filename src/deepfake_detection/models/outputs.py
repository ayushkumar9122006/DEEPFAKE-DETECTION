"""Common encoder output."""

from __future__ import annotations

from typing import NamedTuple

import torch


class EncoderOutput(NamedTuple):
    encoder: torch.Tensor
    """Backbone representation, before the projection head."""
    projection: torch.Tensor
    """Projection-head output, not normalised."""
    contrastive: torch.Tensor
    """L2-normalised projection used by the loss."""
