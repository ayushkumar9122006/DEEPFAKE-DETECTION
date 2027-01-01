"""Ground truth for evaluation only.

Nothing under ``preprocessing``, ``datasets``, ``clustering``, ``training`` or ``inference`` may
import this package; ``tests/unit/test_isolation.py`` enforces it.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

REAL, FAKE = 0, 1

_RULES: dict[str, tuple[str, str]] = {
    # (pattern of real names, pattern of fake names)
    "ffpp": (r"\d+|(YT|Act)_.+", r"\d+_\d+|(DF|Df|F2F|FTF|FS|NT|DFD)_.+"),
    "celebdf": (r"\d+|id\d+_\d+", r"id\d+_id\d+_\d+"),
    "uadfv": (r"\d+", r"\d+_fake"),
}


def label_from_name(video_id: str, dataset: str) -> int:
    """Derive real (0) or fake (1) from the dataset's file naming.

    Identifiers from nested folders (``manipulated_sequences__...__033_097``) are judged by their
    last component.
    """
    if dataset not in _RULES:
        raise ValueError(f"No naming rule for dataset '{dataset}'. Known: {sorted(_RULES)}")
    real, fake = _RULES[dataset]
    for name in (video_id, video_id.split("__")[-1]):
        if re.fullmatch(real, name):
            return REAL
        if re.fullmatch(fake, name):
            return FAKE
    raise ValueError(f"'{video_id}' does not follow the {dataset} naming convention")


def read_labels(path: str | Path) -> dict[str, int]:
    """Read a CSV with columns ``video_id,label`` where label is ``real`` or ``fake``."""
    names = {"real": REAL, "fake": FAKE}
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    labels = {row["video_id"]: names[row["label"].strip().lower()] for row in rows}
    if len(labels) != len(rows):
        raise ValueError(f"Duplicate video_id in {path}")
    return labels
