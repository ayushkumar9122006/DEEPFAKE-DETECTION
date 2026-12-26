"""Xception encoder of the upstream method (Qiao et al., 2024), kept as a baseline.

Parameter names match ``legacy/1.Auther-Org/model.py`` so that its checkpoints load.
"""

from __future__ import annotations

from itertools import pairwise

import torch
import torch.nn.functional as F
from torch import nn

from deepfake_detection.models.outputs import EncoderOutput


class _SeparableConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.conv1(x))


class _Block(nn.Module):
    def __init__(
        self,
        in_filters: int,
        out_filters: int,
        reps: int,
        stride: int = 1,
        start_with_relu: bool = True,
        grow_first: bool = True,
    ) -> None:
        super().__init__()
        self.skip: nn.Module | None = None
        if out_filters != in_filters or stride != 1:
            self.skip = nn.Conv2d(in_filters, out_filters, 1, stride=stride, bias=False)
            self.skipbn = nn.BatchNorm2d(out_filters)
        widths = (
            [in_filters] + [out_filters] * reps
            if grow_first
            else [in_filters] * reps + [out_filters]
        )
        layers: list[nn.Module] = []
        for index, (a, b) in enumerate(pairwise(widths)):
            if index or start_with_relu:
                layers.append(nn.ReLU())
            layers += [_SeparableConv(a, b), nn.BatchNorm2d(b)]
        if stride != 1:
            layers.append(nn.MaxPool2d(3, stride, 1))
        self.rep = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.skip is None else self.skipbn(self.skip(x))
        return self.rep(x) + residual


class _Xception(nn.Module):
    def __init__(self, projection_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, 2, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.block1 = _Block(64, 128, 2, 2, start_with_relu=False)
        self.block2 = _Block(128, 256, 2, 2)
        self.block3 = _Block(256, 728, 2, 2)
        for index in range(4, 12):
            setattr(self, f"block{index}", _Block(728, 728, 3))
        self.block12 = _Block(728, 1024, 2, 2, grow_first=False)
        self.conv3 = _SeparableConv(1024, 1536)
        self.bn3 = nn.BatchNorm2d(1536)
        self.conv4 = _SeparableConv(1536, 2048)
        self.bn4 = nn.BatchNorm2d(2048)
        self.fc = nn.Sequential(nn.Linear(2048, 2048), nn.ReLU(), nn.Linear(2048, projection_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        for index in range(1, 13):
            x = getattr(self, f"block{index}")(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        return F.adaptive_avg_pool2d(x, 1).flatten(1)


class XceptionEncoder(nn.Module):
    """Xception with the upstream two-layer projection head."""

    def __init__(self, projection_dim: int = 128) -> None:
        super().__init__()
        self.backbone = _Xception(projection_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d | nn.Linear):
                module.reset_parameters()

    def forward(self, images: torch.Tensor) -> EncoderOutput:
        features = self.backbone(images)
        projection = self.backbone.fc(features)
        return EncoderOutput(features, projection, F.normalize(projection, dim=1))
