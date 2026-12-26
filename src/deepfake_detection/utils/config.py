"""Typed experiment configuration loaded from YAML.

Unknown keys are rejected: in the original scripts, options such as ``--k`` were accepted
but silently ignored, which made runs impossible to interpret afterwards.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass
class PreprocessingConfig:
    frames_per_video: int = 32
    crop_scale: float = 1.3
    face_size: int = 299
    min_face_confidence: float = 0.9

    def __post_init__(self) -> None:
        _require(self.frames_per_video > 0, "preprocessing.frames_per_video must be positive")
        _require(self.crop_scale >= 1.0, "preprocessing.crop_scale must be >= 1")


@dataclass
class ClusteringConfig:
    method: str = "kmeans"
    standardize: bool = True
    texture_arithmetic: str = "float32"
    covariance_type: str = "full"
    min_video_confidence: float = 0.0

    def __post_init__(self) -> None:
        _require(self.method in {"kmeans", "gmm"}, "clustering.method must be kmeans or gmm")
        _require(
            self.texture_arithmetic in {"float32", "legacy_uint8"},
            "clustering.texture_arithmetic must be float32 or legacy_uint8",
        )
        _require(
            0.0 <= self.min_video_confidence <= 1.0,
            "clustering.min_video_confidence must be in [0, 1]",
        )


@dataclass
class ModelConfig:
    name: str = "m2tr_inspired"
    image_size: int = 224
    patch_size: int = 16
    dim: int = 768
    depth: int = 12
    heads: int = 12
    mlp_dim: int = 3072
    projection_dim: int = 128

    def __post_init__(self) -> None:
        _require(
            self.image_size % self.patch_size == 0,
            "model.image_size must be divisible by model.patch_size",
        )


@dataclass
class TrainingConfig:
    batch_size: int = 32
    epochs: int = 100
    learning_rate: float = 1e-3
    scheduler: str = "onecycle"
    weight_decay: float = 1e-4
    temperature: float = 0.07
    same_class_weight: float = 0.5
    selection_interval: int = 0
    selection_fraction: float = 0.2
    reinit_after_selection: bool = False
    early_stopping_patience: int = 0
    checkpoint_interval: int = 10
    num_workers: int = 4
    mixed_precision: bool = True

    def __post_init__(self) -> None:
        _require(self.batch_size > 1, "training.batch_size must be at least 2")
        _require(self.epochs > 0, "training.epochs must be positive")
        _require(self.temperature > 0, "training.temperature must be positive")
        _require(
            self.scheduler in {"onecycle", "constant"},
            "training.scheduler must be onecycle or constant",
        )
        _require(
            0.0 < self.selection_fraction <= 1.0, "training.selection_fraction must be in (0, 1]"
        )


@dataclass
class InferenceConfig:
    feature: str = "encoder"
    max_frames: int | None = None
    batch_size: int = 32
    min_correlations: int = 3

    def __post_init__(self) -> None:
        _require(
            self.feature in {"encoder", "projection"},
            "inference.feature must be encoder or projection",
        )
        _require(self.min_correlations >= 1, "inference.min_correlations must be >= 1")


@dataclass
class Config:
    seed: int = 42
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        data = dict(data)
        sections = {
            "preprocessing": PreprocessingConfig,
            "clustering": ClusteringConfig,
            "model": ModelConfig,
            "training": TrainingConfig,
            "inference": InferenceConfig,
        }
        kwargs: dict[str, Any] = {"seed": data.pop("seed", 42)}
        for name, section in sections.items():
            values = data.pop(name, None) or {}
            unknown = set(values) - {f.name for f in dataclasses.fields(section)}
            if unknown:
                raise ValueError(f"Unknown keys in config section '{name}': {sorted(unknown)}")
            kwargs[name] = section(**values)
        if data:
            raise ValueError(f"Unknown config sections: {sorted(data)}")
        return cls(**kwargs)

    @classmethod
    def load(cls, path: str | Path | None) -> Config:
        if path is None:
            return cls()
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(yaml.safe_load(handle) or {})

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(self.to_dict(), handle, sort_keys=False)
