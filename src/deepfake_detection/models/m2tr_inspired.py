"""The project's transformer encoder.

The original scripts call this model "M2TR". It is not the architecture of Wang et al. (2022):
it has no multi-scale attention, no frequency branch and no cross-modality fusion. It is a
ViT-B/16-sized encoder with one residual 1-D convolution across patch tokens before the
transformer. The original also held a convolutional "multi-scale" branch whose output was
discarded; it never received gradients and is omitted here without changing any output.

Parameter names match the original so that its checkpoints load.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from deepfake_detection.models.outputs import EncoderOutput


class _PreNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(self.norm(x))


class _FeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.0), nn.Linear(hidden, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int = 64) -> None:
        super().__init__()
        inner = heads * dim_head
        self.heads = heads
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = (
            nn.Identity()
            if heads == 1 and dim_head == dim
            else nn.Sequential(nn.Linear(inner, dim))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = x.shape
        q, k, v = (
            t.view(batch, tokens, self.heads, -1).transpose(1, 2)
            for t in self.to_qkv(x).chunk(3, dim=-1)
        )
        out = F.scaled_dot_product_attention(q, k, v)
        return self.to_out(out.transpose(1, 2).reshape(batch, tokens, -1))


class _Transformer(nn.Module):
    def __init__(self, dim: int, depth: int, heads: int, mlp_dim: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            nn.ModuleList(
                [_PreNorm(dim, _Attention(dim, heads)), _PreNorm(dim, _FeedForward(dim, mlp_dim))]
            )
            for _ in range(depth)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for attention, feed_forward in self.layers:  # type: ignore[misc]
            x = x + attention(x)  # type: ignore[has-type]
            x = x + feed_forward(x)  # type: ignore[has-type]
        return x


class _TokenFusion(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fusion_conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1)
        self.fusion_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fusion_norm(self.fusion_conv(x.transpose(1, 2)).transpose(1, 2))


class _Backbone(nn.Module):
    def __init__(
        self,
        image_size: int,
        patch_size: int,
        dim: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        projection_dim: int,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.pos_embedding = nn.Parameter(torch.zeros(1, (image_size // patch_size) ** 2 + 1, dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.to_patch_embedding = nn.Sequential(
            nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        )
        self.token_fusion = _TokenFusion(dim)
        self.transformer = _Transformer(dim, depth, heads, mlp_dim)
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, projection_dim)
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.shape[1:] != (3, self.image_size, self.image_size):
            raise ValueError(
                f"Expected (N, 3, {self.image_size}, {self.image_size}), got {tuple(images.shape)}"
            )
        patches = self.to_patch_embedding(images).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(len(images), -1, -1), patches], dim=1)
        x = x + self.pos_embedding
        x = torch.cat([x[:, :1], self.token_fusion(x[:, 1:])], dim=1)
        return self.transformer(x)[:, 0]


class M2TRInspiredEncoder(nn.Module):
    """Token-fusion ViT with a contrastive projection head."""

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        dim: int = 768,
        depth: int = 12,
        heads: int = 12,
        mlp_dim: int = 3072,
        projection_dim: int = 128,
    ) -> None:
        super().__init__()
        self.backbone = _Backbone(
            image_size, patch_size, dim, depth, heads, mlp_dim, projection_dim
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialisation of the original training script."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm | nn.Conv1d):
                module.reset_parameters()
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.backbone.pos_embedding, std=0.02)
        nn.init.normal_(self.backbone.cls_token, std=0.02)

    def forward(self, images: torch.Tensor) -> EncoderOutput:
        features = self.backbone(images)
        projection = self.backbone.mlp_head(features)
        return EncoderOutput(features, projection, F.normalize(projection, dim=1))
