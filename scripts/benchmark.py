"""Time the refactored loss and encoder against the original implementations.

    python scripts/benchmark.py [--device cuda]

Needs ``einops`` because the original model imports it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F

from deepfake_detection.models import build_model
from deepfake_detection.training.losses import PseudoLabelContrastiveLoss
from deepfake_detection.utils.config import ModelConfig

LEGACY = Path(__file__).resolve().parents[1] / "legacy" / "2.Ours-Mod"


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"legacy_{name}", LEGACY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def median_ms(function: Callable[[], object], repeats: int, device: str) -> float:
    function()
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - started) * 1000)
    return round(statistics.median(times), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    device = args.device

    labels = torch.randint(0, 2, (32,), device=device)
    first, second = (F.normalize(torch.randn(32, 128, device=device), dim=1) for _ in range(2))
    old_loss, new_loss = load("loss").ECLoss(), PseudoLabelContrastiveLoss()
    stacked = torch.stack([first, second], dim=1)

    images = torch.randn(4, 3, 224, 224, device=device)
    old_model = load("model").M2TRECL(image_size=224).to(device).eval()
    new_model = build_model(ModelConfig()).to(device).eval()

    def parameters(model: torch.nn.Module) -> int:
        return sum(p.numel() for p in model.parameters())

    with torch.inference_mode():
        result = {
            "hardware": platform.processor() or platform.machine(),
            "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
            "repeats": args.repeats,
            "loss_batch32_ms": {
                "original": median_ms(lambda: old_loss(stacked, labels), args.repeats, device),
                "refactored": median_ms(
                    lambda: new_loss(first, second, labels), args.repeats, device
                ),
            },
            "encoder_batch4_224px_ms": {
                "original": median_ms(lambda: old_model(images), args.repeats, device),
                "refactored": median_ms(lambda: new_model(images), args.repeats, device),
            },
            "encoder_parameters": {
                "original": parameters(old_model),
                "refactored": parameters(new_model),
            },
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
