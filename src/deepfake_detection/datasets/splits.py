"""Group-aware train/validation/test splits."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path

from deepfake_detection.datasets.manifest import FaceRecord
from deepfake_detection.datasets.naming import source_identities

SPLITS = ("train", "val", "test")


def _groups(records: Sequence[FaceRecord], group_by: str) -> dict[str, str]:
    """Map each video key to a group: connected components of shared identities."""
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    videos = {record.video_key: record for record in records}
    for key, record in sorted(videos.items()):
        find(key)
        if group_by == "identity":
            for identity in sorted(source_identities(record.video_id)):
                parent[find(f"id:{record.dataset}/{identity}")] = find(key)
    return {key: find(key) for key in videos}


def assign_splits(
    records: Sequence[FaceRecord],
    ratios: tuple[float, float, float] = (0.72, 0.14, 0.14),
    group_by: str = "identity",
    seed: int = 42,
) -> list[FaceRecord]:
    """Assign whole groups to splits so that no video (or source identity) crosses them.

    Identity grouping fails loudly when chained face swaps connect almost every video, as in
    Celeb-DF: use the dataset's official split or ``group_by="video"`` there and say so.
    """
    if group_by not in {"video", "identity"}:
        raise ValueError("group_by must be 'video' or 'identity'")
    if min(ratios) < 0 or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Split ratios must be non-negative and sum to 1")
    video_group = _groups(records, group_by)
    members: dict[str, list[str]] = defaultdict(list)
    for video, group in video_group.items():
        members[group].append(video)

    total = len(video_group)
    largest = max((len(v) for v in members.values()), default=0)
    if group_by == "identity" and total > 1 and largest > max(ratios) * total:
        raise ValueError(
            f"Shared identities connect {largest} of {total} videos, so an identity-disjoint "
            "split is impossible. Use the official split or group_by='video'."
        )

    # Sort before shuffling so that the result does not depend on manifest order.
    order = sorted(sorted(videos) for videos in members.values())
    random.Random(seed).shuffle(order)
    order.sort(key=len, reverse=True)
    counts = dict.fromkeys(SPLITS, 0)
    targets = {name: ratio * total for name, ratio in zip(SPLITS, ratios, strict=True)}
    assignment: dict[str, str] = {}
    for videos in order:
        name = max(SPLITS, key=lambda s: targets[s] - counts[s])
        counts[name] += len(videos)
        assignment.update(dict.fromkeys(videos, name))
    result = [replace(record, split=assignment[record.video_key]) for record in records]
    check_split_integrity(result, group_by)
    return result


def read_official_split(directory: str | Path) -> dict[str, str]:
    """Read FaceForensics++-style ``train/val/test.json`` files into ``{identity: split}``.

    Each file lists pairs of source identities, e.g. ``[["071", "054"], ...]``.
    """
    result: dict[str, str] = {}
    for name in SPLITS:
        pairs = json.loads((Path(directory) / f"{name}.json").read_text(encoding="utf-8"))
        for identity in (str(i) for pair in pairs for i in pair):
            if result.setdefault(identity, name) != name:
                raise ValueError(f"Identity {identity} is in both {result[identity]} and {name}")
    return result


def apply_official_split(
    records: Sequence[FaceRecord], official: dict[str, str]
) -> list[FaceRecord]:
    """Assign splits by source identity. Uncovered or mixed videos are an error."""
    result = []
    for record in records:
        splits = {official.get(i, "") for i in source_identities(record.video_id)}
        if len(splits) != 1 or "" in splits:
            raise ValueError(f"{record.video_key} is not covered by one official split")
        result.append(replace(record, split=splits.pop()))
    check_split_integrity(result, "identity")
    return result


def check_split_integrity(records: Iterable[FaceRecord], group_by: str = "video") -> None:
    """Raise if a video (or, optionally, a source identity) appears in several splits."""
    seen: dict[str, str] = {}
    for record in records:
        keys = [record.video_key]
        if group_by == "identity":
            keys += [f"id:{record.dataset}/{i}" for i in source_identities(record.video_id)]
        for key in keys:
            if seen.setdefault(key, record.split) != record.split:
                raise ValueError(f"Leakage: {key} is in both {seen[key]} and {record.split}")
