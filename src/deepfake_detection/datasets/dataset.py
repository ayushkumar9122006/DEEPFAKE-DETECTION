"""PyTorch dataset of pseudo-labelled face crops."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(train: bool, image_size: int) -> Callable[[Image.Image], torch.Tensor]:
    """Augmentation and normalisation of the original Stage 2 script."""
    tail = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return transforms.Compose(
            [
                transforms.Resize(int(image_size * 1.1)),
                transforms.CenterCrop(image_size),
                *tail,
            ]
        )
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            *tail,
        ]
    )


class TwoViews:
    """Apply a random transform twice."""

    def __init__(self, transform: Callable[[Image.Image], torch.Tensor]) -> None:
        self.transform = transform

    def __call__(self, image: Image.Image) -> torch.Tensor:
        return torch.stack([self.transform(image), self.transform(image)])


class PseudoLabelDataset(Dataset[tuple[torch.Tensor, int, str]]):
    """Images with pseudo-labels.

    Missing files are rejected up front. The original dataset replaced unreadable images with
    black squares, which then took part in the contrastive loss under a real pseudo-label.
    """

    def __init__(
        self,
        labels: Mapping[str, int],
        root: str | Path,
        transform: Callable[[Image.Image], Any],
    ) -> None:
        self.root = Path(root)
        self.items = sorted((name, int(label)) for name, label in labels.items())
        self.transform = transform
        missing = [name for name, _ in self.items if not (self.root / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} labelled images are missing under {root}, e.g. {missing[0]}"
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        name, label = self.items[index]
        try:
            with Image.open(self.root / name) as handle:
                image = handle.convert("RGB")
        except OSError as error:
            raise OSError(f"Corrupted image: {self.root / name}") from error
        return self.transform(image), label, name
