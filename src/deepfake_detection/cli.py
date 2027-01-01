"""Command-line interface: ``dfd <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from deepfake_detection.utils.config import Config

logger = logging.getLogger("deepfake_detection")


def _write_json(path: str | Path, data: object) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _device(name: str | None) -> str:
    import torch

    return name or ("cuda" if torch.cuda.is_available() else "cpu")


def cmd_preprocess(args: argparse.Namespace, config: Config) -> None:
    from deepfake_detection.datasets.manifest import write_manifest
    from deepfake_detection.preprocessing.extract import extract_faces
    from deepfake_detection.preprocessing.faces import MTCNNDetector

    settings = config.preprocessing
    records, statuses = extract_faces(
        args.video_dir,
        args.output,
        args.dataset,
        MTCNNDetector(_device(args.device), settings.min_face_confidence),
        settings.frames_per_video,
        settings.face_size,
        settings.crop_scale,
    )
    output = Path(args.output)
    write_manifest(records, output / "manifest.csv")
    _write_json(output / "video_status.json", [asdict(s) for s in statuses])
    logger.info("%d faces; videos: %s", len(records), dict(Counter(s.status for s in statuses)))


def cmd_index(args: argparse.Namespace, config: Config) -> None:
    from deepfake_detection.datasets.manifest import write_manifest
    from deepfake_detection.datasets.naming import index_flat_directory

    records = index_flat_directory(args.images, args.dataset)
    write_manifest(records, args.output)
    logger.info("%d images from %d videos", len(records), len({r.video_id for r in records}))


def cmd_split(args: argparse.Namespace, config: Config) -> None:
    from deepfake_detection.datasets.manifest import read_manifest, write_manifest
    from deepfake_detection.datasets.splits import (
        apply_official_split,
        assign_splits,
        read_official_split,
    )

    records = [record for path in args.manifest for record in read_manifest(path)]
    if args.official_dir:
        records = apply_official_split(records, read_official_split(args.official_dir))
    else:
        records = assign_splits(records, tuple(args.ratios), args.group_by, config.seed)
    write_manifest(records, args.output)
    videos = {r.video_key: r.split for r in records}
    logger.info("Videos per split: %s", dict(Counter(videos.values())))


def cmd_texture(args: argparse.Namespace, config: Config) -> None:
    import cv2
    from tqdm import tqdm

    from deepfake_detection.datasets.manifest import read_manifest
    from deepfake_detection.preprocessing.texture import FEATURE_NAMES, DlibTextureExtractor

    extractor = DlibTextureExtractor(args.landmarks, config.clustering.texture_arithmetic)
    features: list[np.ndarray] = []
    images: list[str] = []
    statuses: Counter[str] = Counter()
    for record in tqdm(read_manifest(args.manifest), unit="image"):
        image = cv2.imread(str(Path(args.images) / record.image))
        if image is None:
            statuses["unreadable"] += 1
            continue
        vector, status = extractor(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        statuses[status] += 1
        if vector is not None:
            features.append(vector)
            images.append(record.image)
    logger.info("Texture extraction: %s", dict(statuses))
    if not features:
        raise ValueError("No image had a detectable face with open eyes and mouth")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as handle:
        np.savez_compressed(
            handle, features=np.stack(features), images=np.array(images), names=FEATURE_NAMES
        )


def cmd_pseudo_label(args: argparse.Namespace, config: Config) -> None:
    from deepfake_detection.clustering.pseudo_labels import (
        BinaryClusterer,
        check_grouping,
        cluster_quality,
        vote_by_video,
    )
    from deepfake_detection.datasets.manifest import read_manifest
    from deepfake_detection.datasets.splits import check_split_integrity

    settings = config.clustering
    records = {r.image: r for r in read_manifest(args.manifest)}
    if not any(r.split == "train" for r in records.values()):
        raise ValueError("The manifest has no training split. Run 'dfd split' first.")
    check_split_integrity(records.values())
    with np.load(args.features, allow_pickle=False) as data:
        images, features = data["images"].tolist(), data["features"]
    if unknown := set(images) - set(records):
        raise ValueError(f"{len(unknown)} feature rows are not in the manifest")
    splits = np.array([records[i].split for i in images])
    keys = np.array([records[i].video_key for i in images])
    train = splits == "train"
    check_grouping(keys[train].tolist())

    clusterer = BinaryClusterer(
        settings.method, settings.standardize, settings.covariance_type, config.seed
    ).fit(features[train])
    output, report = Path(args.output), {"config": asdict(settings), "splits": {}}
    # Test videos are never labelled here; Stage 3 handles them.
    for split in ("train", "val"):
        rows = splits == split
        if not rows.any():
            continue
        labels, confidence = clusterer.predict(features[rows])
        votes = vote_by_video(labels.tolist(), keys[rows].tolist())
        kept = {k: v for k, v in votes.items() if v.agreement >= settings.min_video_confidence}
        # A video's label also covers its frames without texture features.
        image_labels = {
            name: kept[r.video_key].label
            for name, r in records.items()
            if r.split == split and r.video_key in kept
        }
        _write_json(output / f"pseudo_labels_{split}.json", image_labels)
        in_split = [r for r in records.values() if r.split == split]
        report["splits"][split] = {
            "images": len(in_split),
            "images_with_features": int(rows.sum()),
            "videos": len({r.video_key for r in in_split}),
            "videos_labelled": len(kept),
            "images_labelled": len(image_labels),
            "videos_per_cluster": [sum(v.label == c for v in kept.values()) for c in (0, 1)],
            "mean_vote_agreement": float(np.mean([v.agreement for v in votes.values()])),
            "mean_confidence": float(confidence.mean()),
        }
    report["cluster_quality"] = cluster_quality(features[train], clusterer)
    _write_json(output / "pseudo_label_report.json", report)
    logger.info("%s", json.dumps(report["splits"]))


def cmd_train(args: argparse.Namespace, config: Config) -> None:
    from deepfake_detection.training.trainer import Trainer

    def read(path: str | None) -> dict[str, int]:
        if path is None:
            return {}
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return {name: int(label) for name, label in raw.items()}

    Trainer(
        config,
        read(args.labels),
        args.images,
        args.output,
        read(args.val_labels),
        args.device,
        args.resume,
    ).fit()


def _extractor(args: argparse.Namespace, config: Config):
    from deepfake_detection.inference.extractor import VideoFeatureExtractor, file_digest
    from deepfake_detection.preprocessing.faces import MTCNNDetector
    from deepfake_detection.training.checkpoints import load_model

    device = _device(args.device)
    model, stored = load_model(args.checkpoint, config, device)
    # Architecture comes from the checkpoint, inference options from the command line.
    config.model = stored.model
    if args.max_frames:
        config.inference.max_frames = args.max_frames
    detector = MTCNNDetector(device, config.preprocessing.min_face_confidence)
    return VideoFeatureExtractor(model, config, detector, device), file_digest(args.checkpoint)


def _collect(args: argparse.Namespace, extractor) -> list:
    """Extract features of the videos in a folder, optionally of one manifest split only."""
    from deepfake_detection.datasets.manifest import read_manifest
    from deepfake_detection.preprocessing.extract import make_video_id
    from deepfake_detection.preprocessing.video_reader import VideoError, list_videos

    if (args.manifest is None) != (args.split is None):
        raise ValueError("--manifest and --split must be given together")
    wanted, known = None, set()
    if args.manifest:
        records = read_manifest(args.manifest)
        known = {r.video_id for r in records}
        wanted = {r.video_id for r in records if r.split == args.split}
    root, videos, unlisted = Path(args.video_dir).resolve(), [], 0
    for path in list_videos(root):
        video_id = make_video_id(path, root)
        if wanted is not None and video_id not in wanted:
            unlisted += video_id not in known
            continue
        try:
            videos.append(extractor(path, video_id))
        except VideoError as error:
            logger.warning("%s", error)
    if unlisted:
        # Preprocessing found no face in them, so they belong to no split.
        logger.warning("%d videos are not in the manifest and were skipped", unlisted)
    if not videos:
        raise ValueError(f"No readable videos selected in {args.video_dir}")
    return videos


def cmd_fit_authenticator(args: argparse.Namespace, config: Config) -> None:
    from deepfake_detection.inference.authenticator import Authenticator

    extractor, digest = _extractor(args, config)
    videos = _collect(args, extractor)
    settings = config.inference
    authenticator = Authenticator.fit(
        videos, settings.min_correlations, config.seed, digest, settings.feature
    )
    authenticator.save(args.output)
    logger.info("Mean correlation per cluster: %s", authenticator.cluster_correlation.round(4))
    if args.predictions:
        _write_json(args.predictions, [asdict(authenticator.predict(v)) for v in videos])


def cmd_predict(args: argparse.Namespace, config: Config) -> None:
    from deepfake_detection.inference.authenticator import Authenticator

    authenticator = Authenticator.load(args.authenticator)
    config.inference.feature = authenticator.feature
    extractor, digest = _extractor(args, config)
    if authenticator.encoder_id != digest:
        raise ValueError("The authenticator was fitted with a different checkpoint")
    videos = [extractor(args.video)] if args.video else _collect(args, extractor)
    results = [asdict(authenticator.predict(video)) for video in videos]
    if args.output:
        _write_json(args.output, results)
    print(json.dumps(results, indent=2))


def cmd_evaluate(args: argparse.Namespace, config: Config) -> None:
    from deepfake_detection.evaluation.ground_truth import label_from_name, read_labels
    from deepfake_detection.evaluation.metrics import classification_metrics
    from deepfake_detection.evaluation.plots import plot_confusion, plot_curves

    predictions = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    table = read_labels(args.labels) if args.labels else None
    truth, predicted, scores, undecided = [], [], [], 0
    for row in predictions:
        # The original prediction files use "video_name" and "pred_label".
        name = row.get("video_id", row.get("video_name"))
        label = row.get("label", row.get("pred_label"))
        if label == "UNDECIDED":
            undecided += 1
            continue
        if label not in {"REAL", "FAKE"}:
            raise ValueError(f"Unknown prediction '{label}' for {name}")
        truth.append(table[name] if table is not None else label_from_name(name, args.dataset))
        predicted.append(int(label == "FAKE"))
        scores.append(row.get("score"))
    has_scores = bool(scores) and all(s is not None for s in scores)
    metrics = classification_metrics(truth, predicted, scores if has_scores else None)
    metrics["n_undecided"] = undecided
    output = Path(args.output)
    _write_json(output / "metrics.json", metrics)
    plot_confusion(metrics, output / "confusion_matrix.png", args.dataset or "Video level")
    if metrics["roc_auc"] is not None:
        plot_curves(truth, scores, output / "curves.png")
    print(json.dumps(metrics, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dfd", description="Unsupervised deepfake video detection."
    )
    parser.add_argument("--config", help="YAML configuration (default: built-in values)")
    parser.add_argument("--seed", type=int, help="Override the seed of the configuration")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler, help_text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help_text)
        command.set_defaults(handler=handler)
        return command

    def add_split_filter(command: argparse.ArgumentParser) -> None:
        command.add_argument("--manifest", help="Use only the videos of one split of this manifest")
        command.add_argument("--split", choices=("train", "val", "test"))

    p = add("preprocess", cmd_preprocess, "Extract face crops from videos")
    p.add_argument("--video-dir", required=True)
    p.add_argument("--dataset", required=True, help="Short dataset name, e.g. ffpp")
    p.add_argument("--output", required=True)
    p.add_argument("--device")

    p = add("index", cmd_index, "Build a manifest for an existing flat folder of face crops")
    p.add_argument("--images", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)

    p = add("split", cmd_split, "Assign leakage-safe train/val/test splits")
    p.add_argument("--manifest", required=True, nargs="+")
    p.add_argument("--output", required=True)
    p.add_argument("--ratios", type=float, nargs=3, default=(0.72, 0.14, 0.14))
    p.add_argument("--official-dir", help="Folder with FF++ train.json, val.json and test.json")
    p.add_argument("--group-by", choices=("identity", "video"), default="identity")

    p = add("texture", cmd_texture, "Stage 1a: Laws texture features of eyes and teeth")
    p.add_argument("--manifest", required=True)
    p.add_argument("--images", required=True, help="Root of the manifest's image paths")
    p.add_argument("--landmarks", required=True, help="shape_predictor_68_face_landmarks.dat")
    p.add_argument("--output", required=True)

    p = add("pseudo-label", cmd_pseudo_label, "Stage 1b: cluster features into pseudo-labels")
    p.add_argument("--manifest", required=True)
    p.add_argument("--features", required=True)
    p.add_argument("--output", required=True)

    p = add("train", cmd_train, "Stage 2: contrastive training on pseudo-labels")
    p.add_argument("--labels", required=True)
    p.add_argument("--val-labels")
    p.add_argument("--images", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--resume")
    p.add_argument("--device")

    p = add("fit-authenticator", cmd_fit_authenticator, "Stage 3: fit on unlabelled videos")
    p.add_argument("--video-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--predictions", help="Also write predictions for the fitted videos")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--device")

    add_split_filter(p)

    p = add("predict", cmd_predict, "Classify one video or a folder")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--video")
    source.add_argument("--video-dir")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--authenticator", required=True)
    p.add_argument("--output")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--device")

    add_split_filter(p)

    p = add("evaluate", cmd_evaluate, "Compare predictions with ground truth")
    p.add_argument("--predictions", required=True)
    truth = p.add_mutually_exclusive_group(required=True)
    truth.add_argument("--labels", help="CSV with columns video_id,label")
    truth.add_argument("--dataset", choices=("ffpp", "celebdf", "uadfv"))
    p.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        config = Config.load(args.config)
        if args.seed is not None:
            config.seed = args.seed
        args.handler(args, config)
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as error:
        logger.error("%s: %s", type(error).__name__, error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
