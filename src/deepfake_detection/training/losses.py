"""Pseudo-label contrastive loss."""

from __future__ import annotations

import torch
from torch import nn


class PseudoLabelContrastiveLoss(nn.Module):
    """Supervised-contrastive loss with a reduced weight for same-pseudo-label pairs.

    The other view of an image has weight 1; different images that share a pseudo-label have
    weight ``same_class_weight``. The project uses 0.5, which trusts noisy pseudo-labels less
    than augmentation pairs; 1.0 recovers SupCon (Khosla et al., 2020), as used upstream.
    """

    def __init__(self, temperature: float = 0.07, same_class_weight: float = 0.5) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature
        self.same_class_weight = same_class_weight

    def forward(
        self, first: torch.Tensor, second: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """``first`` and ``second`` are L2-normalised views of shape ``(N, D)``."""
        n = len(labels)
        if first.shape != second.shape or len(first) != n:
            raise ValueError("Views and labels must describe the same batch")
        # Full precision: exp(1 / 0.07) overflows float16.
        features = torch.cat([first, second]).float()
        labels = labels.repeat(2)
        weights = (labels[:, None] == labels[None, :]).float() * self.same_class_weight
        index = torch.arange(n, device=features.device)
        weights[index, index + n] = 1.0
        weights[index + n, index] = 1.0
        weights.fill_diagonal_(0.0)

        logits = features @ features.T / self.temperature
        self_mask = torch.eye(2 * n, dtype=torch.bool, device=features.device)
        log_prob = logits - torch.logsumexp(
            logits.masked_fill(self_mask, float("-inf")), dim=1, keepdim=True
        )
        return -((weights * log_prob).sum(1) / weights.sum(1)).mean()
