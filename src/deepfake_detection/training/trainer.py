"""Stage 2: train an encoder with pseudo-labels."""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from deepfake_detection.datasets.dataset import PseudoLabelDataset, TwoViews, build_transform
from deepfake_detection.models import build_model
from deepfake_detection.training.checkpoints import read_checkpoint, save_checkpoint
from deepfake_detection.training.losses import PseudoLabelContrastiveLoss
from deepfake_detection.training.selection import select_confident_samples
from deepfake_detection.utils.config import Config
from deepfake_detection.utils.reproducibility import seed_everything, seed_worker

logger = logging.getLogger(__name__)


def one_cycle_lr(progress: float, max_lr: float, warmup: float = 0.1) -> float:
    """Cosine one-cycle learning rate at ``progress`` in [0, 1].

    Matches the rate of ``OneCycleLR(pct_start=0.1)`` in the original run log. Being a function
    of progress, it stays correct when sample selection changes the number of batches per epoch.
    Unlike ``OneCycleLR`` it does not cycle Adam's beta1.
    """

    def cosine(start: float, end: float, fraction: float) -> float:
        return end + (start - end) / 2 * (1 + math.cos(math.pi * fraction))

    initial = max_lr / 25
    if progress < warmup:
        return cosine(initial, max_lr, progress / warmup)
    return cosine(max_lr, initial / 1e4, min(1.0, (progress - warmup) / (1 - warmup)))


class Trainer:
    """Contrastive training. Never sees ground truth; model selection uses pseudo-label loss."""

    def __init__(
        self,
        config: Config,
        train_labels: Mapping[str, int],
        image_root: str | Path,
        output_dir: str | Path,
        val_labels: Mapping[str, int] | None = None,
        device: str | None = None,
        resume: str | Path | None = None,
    ) -> None:
        if overlap := set(train_labels) & set(val_labels or {}):
            raise ValueError(f"{len(overlap)} images are in both training and validation")
        if len(set(train_labels.values())) < 2:
            raise ValueError("Training needs samples from both pseudo-classes")
        seed_everything(config.seed)
        self.config = config
        self.root = image_root
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.all_labels = dict(train_labels)
        self.labels = dict(train_labels)
        self.val_labels = dict(val_labels or {})
        self.model = build_model(config.model).to(self.device)
        training = config.training
        self.criterion = PseudoLabelContrastiveLoss(
            training.temperature, training.same_class_weight
        )
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=training.learning_rate, weight_decay=training.weight_decay
        )
        self.amp = training.mixed_precision and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.start_epoch = 1
        self.experiment_id = time.strftime("%Y%m%d-%H%M%S")
        if resume:
            state = read_checkpoint(resume, self.device)
            if state.get("optimizer") is None or "format_version" not in state:
                raise ValueError(f"{resume} does not hold a resumable training state")
            self.model.load_state_dict(state["model"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.start_epoch = state["epoch"] + 1
            self.experiment_id = state["experiment_id"]
            self.labels = state["labels"] or self.labels
        config.save(self.output / "config.yaml")

    def _loader(self, labels: Mapping[str, int], train: bool, two_views: bool) -> DataLoader:
        training = self.config.training
        transform = build_transform(two_views, self.config.model.image_size)
        dataset = PseudoLabelDataset(
            labels, self.root, TwoViews(transform) if two_views else transform
        )
        generator = torch.Generator()
        generator.manual_seed(self.config.seed)
        return DataLoader(
            dataset,
            batch_size=training.batch_size,
            shuffle=train,
            drop_last=train and len(dataset) >= training.batch_size,
            num_workers=training.num_workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=train and training.num_workers > 0,
            worker_init_fn=seed_worker,
            generator=generator,
        )

    def _loss(self, views: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        views = views.to(self.device, non_blocking=True)
        labels = labels.to(self.device, non_blocking=True)
        with torch.autocast(self.device.type, enabled=self.amp):
            features = self.model(torch.cat([views[:, 0], views[:, 1]])).contrastive
        first, second = features.chunk(2)
        return self.criterion(first, second, labels)

    def _train_epoch(self, loader: DataLoader, epoch: int) -> float:
        self.model.train()
        training = self.config.training
        total = count = 0.0
        for step, (views, labels, _) in enumerate(loader):
            if training.scheduler == "onecycle":
                progress = (epoch - 1 + step / len(loader)) / training.epochs
                for group in self.optimizer.param_groups:
                    group["lr"] = one_cycle_lr(progress, training.learning_rate)
            loss = self._loss(views, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in epoch {epoch}, step {step}")
            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total += loss.item() * len(labels)
            count += len(labels)
        return total / count

    @torch.no_grad()
    def _validate(self) -> float:
        """Contrastive loss on validation pseudo-labels, with the same augmentations each time."""
        self.model.eval()
        total = count = 0.0
        with torch.random.fork_rng():
            torch.manual_seed(self.config.seed)
            for views, labels, _ in self._loader(self.val_labels, train=False, two_views=True):
                total += self._loss(views, labels).item() * len(labels)
                count += len(labels)
        return total / count

    @torch.no_grad()
    def _select(self) -> dict[str, int]:
        self.model.eval()
        features, names = [], []
        for images, _, batch in self._loader(self.all_labels, train=False, two_views=False):
            features.append(self.model(images.to(self.device)).contrastive.float().cpu().numpy())
            names.extend(batch)
        return select_confident_samples(
            np.concatenate(features),
            names,
            self.config.training.selection_fraction,
            self.config.seed,
        )

    def fit(self) -> list[dict[str, float]]:
        training = self.config.training
        loader = self._loader(self.labels, train=True, two_views=True)
        stale = 0
        history: list[dict[str, float]] = []
        best = math.inf
        if self.start_epoch > 1 and (self.output / "best.pth").is_file():
            best = read_checkpoint(self.output / "best.pth")["metrics"]["val_loss"]
        for epoch in range(self.start_epoch, training.epochs + 1):
            started = time.perf_counter()
            interval = training.selection_interval
            if interval and epoch > 1 and (epoch - 1) % interval == 0:
                self.labels = self._select()
                logger.info("Kept %d of %d samples", len(self.labels), len(self.all_labels))
                loader = self._loader(self.labels, train=True, two_views=True)
                if training.reinit_after_selection:
                    self.model.reset_parameters()  # type: ignore[operator]
                    self.optimizer.state.clear()
            row: dict[str, float] = {"epoch": epoch, "train_loss": self._train_epoch(loader, epoch)}
            if self.val_labels:
                row["val_loss"] = self._validate()
            row["lr"] = self.optimizer.param_groups[0]["lr"]
            row["train_samples"] = len(self.labels)
            row["seconds"] = time.perf_counter() - started
            history.append(row)
            with open(self.output / "history.jsonl", "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            logger.info("%s", row)

            self._save("last.pth", epoch, row)
            if training.checkpoint_interval and epoch % training.checkpoint_interval == 0:
                self._save(f"epoch_{epoch:04d}.pth", epoch, row)
            if "val_loss" in row:
                if row["val_loss"] < best:
                    best, stale = row["val_loss"], 0
                    self._save("best.pth", epoch, row)
                else:
                    stale += 1
                    if training.early_stopping_patience and (
                        stale >= training.early_stopping_patience
                    ):
                        logger.info("Early stopping after epoch %d", epoch)
                        break
        return history

    def _save(self, name: str, epoch: int, metrics: dict[str, float]) -> None:
        save_checkpoint(
            self.output / name,
            self.model,
            self.config,
            epoch,
            metrics,
            self.experiment_id,
            self.optimizer,
            self.labels,
        )
