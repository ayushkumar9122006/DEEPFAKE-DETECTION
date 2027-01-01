"""End-to-end run on synthetic videos with a fake face detector."""

import json

import numpy as np
import pytest

from deepfake_detection import cli
from deepfake_detection.datasets.manifest import read_manifest
from deepfake_detection.preprocessing import faces
from deepfake_detection.training.checkpoints import read_checkpoint
from deepfake_detection.training.trainer import Trainer
from tests.conftest import centre_detector, write_video


@pytest.fixture
def workspace(tmp_path, tiny_config, monkeypatch):
    monkeypatch.setattr(faces, "MTCNNDetector", lambda *args, **kwargs: centre_detector)
    for i in range(12):
        write_video(tmp_path / "videos" / f"{i:03d}.avi", frames=6, seed=i)
    tiny_config.save(tmp_path / "config.yaml")
    return tmp_path


def _run(workspace, *args):
    return cli.main(["--config", str(workspace / "config.yaml"), *map(str, args)])


def _stage_one(workspace):
    videos, faces_dir = workspace / "videos", workspace / "faces"
    assert _run(workspace, "preprocess", "--video-dir", videos, "--dataset", "demo",
                "--output", faces_dir) == 0  # fmt: skip
    manifest = workspace / "split.csv"
    assert _run(workspace, "split", "--manifest", faces_dir / "manifest.csv", "--output", manifest,
                "--ratios", 0.5, 0.25, 0.25) == 0  # fmt: skip
    records = read_manifest(manifest)
    # Stand-in for `dfd texture`, which needs dlib's landmark model.
    rng = np.random.default_rng(0)
    features = np.stack([rng.normal(10 * (int(r.video_id) % 2), 1, 18) for r in records])
    np.savez(workspace / "f.npz", features=features, images=[r.image for r in records])
    assert _run(workspace, "pseudo-label", "--manifest", manifest, "--features",
                workspace / "f.npz", "--output", workspace / "labels") == 0  # fmt: skip
    return records


def test_all_stages(workspace, capsys):
    records = _stage_one(workspace)
    labels = json.loads((workspace / "labels/pseudo_labels_train.json").read_text())
    assert set(labels) == {r.image for r in records if r.split == "train"}
    report = json.loads((workspace / "labels/pseudo_label_report.json").read_text())
    assert set(report["splits"]) == {"train", "val"}  # test videos stay untouched

    run = workspace / "run"
    assert _run(workspace, "train", "--labels", workspace / "labels/pseudo_labels_train.json",
                "--val-labels", workspace / "labels/pseudo_labels_val.json",
                "--images", workspace / "faces", "--output", run) == 0  # fmt: skip
    checkpoint = read_checkpoint(run / "best.pth")
    assert {"experiment_id", "epoch", "config", "metrics", "optimizer"} <= set(checkpoint)
    assert len((run / "history.jsonl").read_text().splitlines()) == 2

    auth, out = workspace / "auth.npz", workspace / "predictions.json"
    assert _run(workspace, "fit-authenticator", "--video-dir", workspace / "videos",
                "--checkpoint", run / "best.pth", "--output", auth,
                "--predictions", out) == 0  # fmt: skip
    capsys.readouterr()
    assert _run(workspace, "predict", "--video", workspace / "videos/003.avi",
                "--checkpoint", run / "best.pth", "--authenticator", auth) == 0  # fmt: skip
    single = json.loads(capsys.readouterr().out)[0]
    cohort = {p["video_id"]: p for p in json.loads(out.read_text())}
    assert single["label"] == cohort["003"]["label"]
    assert single["score"] == pytest.approx(cohort["003"]["score"])

    # Restricting prediction to the test split.
    split = workspace / "split_predictions.json"
    assert _run(workspace, "predict", "--video-dir", workspace / "videos", "--manifest",
                workspace / "split.csv", "--split", "test", "--checkpoint", run / "best.pth",
                "--authenticator", auth, "--output", split) == 0  # fmt: skip
    expected = {r.video_id for r in records if r.split == "test"}
    assert {p["video_id"] for p in json.loads(split.read_text())} == expected

    # A different encoder invalidates the fitted centroids.
    assert _run(workspace, "predict", "--video", workspace / "videos/003.avi",
                "--checkpoint", run / "last.pth", "--authenticator", auth) == (
        0 if (run / "last.pth").read_bytes() == (run / "best.pth").read_bytes() else 1
    )  # fmt: skip

    truth = workspace / "truth.csv"
    truth.write_text(
        "video_id,label\n" + "".join(f"{i:03d},{'fake' if i % 2 else 'real'}\n" for i in range(12))
    )
    assert _run(workspace, "evaluate", "--predictions", out, "--labels", truth,
                "--output", workspace / "eval") == 0  # fmt: skip
    metrics = json.loads((workspace / "eval/metrics.json").read_text())
    assert metrics["n"] + metrics["n_undecided"] == 12
    assert (workspace / "eval/confusion_matrix.png").stat().st_size > 0


def test_selection_and_resume(workspace, tiny_config):
    _stage_one(workspace)
    labels = json.loads((workspace / "labels/pseudo_labels_train.json").read_text())
    labels = {name: int(label) for name, label in labels.items()}
    tiny_config.training.selection_interval = 1
    tiny_config.training.selection_fraction = 0.5
    run = workspace / "run"
    history = Trainer(tiny_config, labels, workspace / "faces", run, device="cpu").fit()
    assert history[1]["train_samples"] < history[0]["train_samples"] == len(labels)

    tiny_config.training.epochs = 3
    resumed = Trainer(
        tiny_config, labels, workspace / "faces", run, device="cpu", resume=run / "last.pth"
    ).fit()
    assert [row["epoch"] for row in resumed] == [3]


def test_training_is_reproducible(workspace, tiny_config):
    _stage_one(workspace)
    raw = json.loads((workspace / "labels/pseudo_labels_train.json").read_text())
    labels = {name: int(label) for name, label in raw.items()}
    runs = [
        Trainer(tiny_config, labels, workspace / "faces", workspace / f"r{i}", device="cpu").fit()
        for i in range(2)
    ]
    assert [r["train_loss"] for r in runs[0]] == [r["train_loss"] for r in runs[1]]


def test_trainer_rejects_leakage_and_collapsed_labels(workspace, tiny_config):
    args = (workspace, workspace / "run")
    with pytest.raises(ValueError, match="both training and validation"):
        Trainer(tiny_config, {"a": 0, "b": 1}, *args, val_labels={"a": 0})
    with pytest.raises(ValueError, match="both pseudo-classes"):
        Trainer(tiny_config, {"a": 0, "b": 0}, *args)


def test_errors_give_nonzero_exit(workspace):
    assert _run(workspace, "split", "--manifest", workspace / "nope.csv", "--output", "x") == 1
