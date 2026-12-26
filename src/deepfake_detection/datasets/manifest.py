"""CSV manifest linking every face crop to its source video.

The manifest has no label column on purpose, so ground truth cannot leak into the
unsupervised stages through it.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class FaceRecord:
    image: str
    video_id: str
    frame: int
    dataset: str
    split: str = ""

    @property
    def video_key(self) -> str:
        """Identifier that is unique across datasets."""
        return f"{self.dataset}/{self.video_id}"


def write_manifest(records: Iterable[FaceRecord], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, [f.name for f in fields(FaceRecord)])
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)


def read_manifest(path: str | Path) -> list[FaceRecord]:
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        expected = {f.name for f in fields(FaceRecord)}
        if set(reader.fieldnames or ()) != expected:
            raise ValueError(f"Manifest {path} must have exactly the columns {sorted(expected)}")
        records = [
            FaceRecord(
                row["image"], row["video_id"], int(row["frame"]), row["dataset"], row["split"]
            )
            for row in reader
        ]
    if len({r.image for r in records}) != len(records):
        raise ValueError(f"Manifest {path} lists the same image twice")
    return records
