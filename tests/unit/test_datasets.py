import numpy as np
import pytest
import torch
from PIL import Image

from deepfake_detection.datasets.dataset import PseudoLabelDataset, TwoViews, build_transform
from deepfake_detection.datasets.manifest import FaceRecord, read_manifest, write_manifest
from deepfake_detection.datasets.naming import (
    index_flat_directory,
    parse_face_filename,
    source_identities,
)
from deepfake_detection.datasets.splits import (
    apply_official_split,
    assign_splits,
    check_split_integrity,
    read_official_split,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("FS_114_102_0047_face_0.png", ("FS_114_102", 47)),
        ("YT_218_0154_face_0.png", ("YT_218", 154)),
        ("YT_372_0179.png", ("YT_372", 179)),
        ("FS_829_808_face_013.jpg", ("FS_829_808", 13)),
        ("321_face_005.jpg", ("321", 5)),
        ("Act_12__podium_speech_happy_0931_face_0.png", ("Act_12__podium_speech_happy", 931)),
    ],
)
def test_parse_face_filename(name, expected):
    assert parse_face_filename(name) == expected


def test_parse_rejects_unknown_layout():
    with pytest.raises(ValueError, match="video identifier"):
        parse_face_filename("portrait.png")


@pytest.mark.parametrize(
    ("video_id", "expected"),
    [
        ("033_097", {"033", "097"}),
        ("DF_033_097", {"033", "097"}),
        ("YT_033", {"033"}),
        ("fake__033_097", {"033", "097"}),
        ("id4_id9_0006", {"id4", "id9"}),
        ("id4_0003", {"id4"}),
        ("0047_fake", {"0047"}),
        ("DFD_09_13__walking_down_street__3GQ49P2J", {"09", "13"}),
        ("holiday-clip", {"holiday-clip"}),
    ],
)
def test_source_identities(video_id, expected):
    assert source_identities(video_id) == expected


def _ffpp(pairs=50, frames=2):
    names = []
    for i in range(0, 2 * pairs, 2):
        a, b = f"{i:03d}", f"{i + 1:03d}"
        names += [a, b, f"{a}_{b}", f"{b}_{a}"]
    return [FaceRecord(f"{n}/{f}.png", n, f, "ffpp") for n in names for f in range(frames)]


def test_identity_split_has_no_leakage_and_is_order_independent():
    records = _ffpp()
    split = assign_splits(records, seed=1)
    check_split_integrity(split, "identity")
    videos = {r.video_id: r.split for r in split}
    assert {s: list(videos.values()).count(s) for s in set(videos.values())} == {
        "train": 144,
        "val": 28,
        "test": 28,
    }
    again = assign_splits(records[::-1], seed=1)
    assert {r.video_id: r.split for r in again} == videos


def test_official_split(tmp_path):
    for name, pairs in {"train": '[["000","001"]]', "val": '[["002","003"]]', "test": "[]"}.items():
        (tmp_path / f"{name}.json").write_text(pairs)
    official = read_official_split(tmp_path)
    split = {r.video_id: r.split for r in apply_official_split(_ffpp(2), official)}
    assert split["000"] == split["001_000"] == "train" and split["002_003"] == "val"
    with pytest.raises(ValueError, match="not covered"):
        apply_official_split(_ffpp(3), official)
    (tmp_path / "test.json").write_text('[["000","002"]]')
    with pytest.raises(ValueError, match="in both"):
        read_official_split(tmp_path)


def test_video_split_can_leak_identities_and_is_detected():
    split = assign_splits(_ffpp(), group_by="video")
    check_split_integrity(split, "video")
    with pytest.raises(ValueError, match="Leakage"):
        check_split_integrity(split, "identity")


def test_chained_identities_are_reported():
    chain = [FaceRecord(f"{i}.png", f"id{i}_id{i + 1}_0000", 0, "celebdf") for i in range(20)]
    with pytest.raises(ValueError, match="identity-disjoint"):
        assign_splits(chain)


def test_manifest_round_trip(tmp_path):
    records = _ffpp(2)
    write_manifest(records, tmp_path / "m.csv")
    assert read_manifest(tmp_path / "m.csv") == records
    (tmp_path / "bad.csv").write_text("image,label\na,1\n")
    with pytest.raises(ValueError, match="columns"):
        read_manifest(tmp_path / "bad.csv")


def test_dataset_loads_and_validates(tmp_path):
    Image.fromarray(np.full((40, 40, 3), 128, np.uint8)).save(tmp_path / "YT_1_0001.png")
    transform = build_transform(True, 32)
    dataset = PseudoLabelDataset({"YT_1_0001.png": 1}, tmp_path, TwoViews(transform))
    views, label, name = dataset[0]
    assert views.shape == (2, 3, 32, 32) and label == 1 and name == "YT_1_0001.png"
    assert len(index_flat_directory(tmp_path, "ffpp")) == 1

    with pytest.raises(FileNotFoundError):
        PseudoLabelDataset({"missing.png": 0}, tmp_path, transform)
    (tmp_path / "bad.png").write_bytes(b"nope")
    with pytest.raises(OSError, match="Corrupted"):
        PseudoLabelDataset({"bad.png": 0}, tmp_path, transform)[0]


def test_eval_transform_normalises():
    white = Image.fromarray(np.full((50, 50, 3), 255, np.uint8))
    output = build_transform(False, 32)(white)
    assert output.shape == (3, 32, 32)
    torch.testing.assert_close(output[0, 0, 0], torch.tensor((1 - 0.485) / 0.229))
