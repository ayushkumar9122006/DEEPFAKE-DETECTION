"""Recompute every number that the files committed under ``legacy/`` can support.

    python scripts/audit_legacy_results.py

Writes ``experiments/legacy_audit/`` and ``docs/images/legacy_*.png``. Ground truth comes from the
datasets' file naming and is used for evaluation only.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from deepfake_detection.datasets.naming import parse_face_filename, source_identities
from deepfake_detection.evaluation.ground_truth import label_from_name
from deepfake_detection.evaluation.metrics import classification_metrics, pseudo_label_metrics

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "legacy" / "3.Our-Result"
OUTPUT = REPO / "experiments" / "legacy_audit"
IMAGES = REPO / "docs" / "images"

# (file, dataset, encoder as named in the original comments, accuracy written there)
PREDICTIONS = [
    ("Res-FF/test_result_ff_org_df.json", "ffpp", "Original model", None),
    ("Res-FF/test_result_ff_org_f2f.json", "ffpp", "Original model", 0.515),
    ("Res-FF/test_result_ff_uadfv_df.json", "ffpp", "UADFV model", 0.535),
    ("Res-Celeb/test_result_org.json", "celebdf", "Original model", 0.5583),
    ("Res-Celeb/test_result.json", "celebdf", "UADFV model", 0.5667),
    ("Res-UADFV/test_result_org.json", "uadfv", "Original model (by file name)", None),
    ("Res-UADFV/test_result.json", "uadfv", "Not recorded", None),
]
PSEUDO_LABELS = {
    "FF++/DFD 26k": "3.Our-Result/26k/Pseudo-Label/image_pseudo_labels.json",
    "FF++/DFD 32k": "3.Our-Result/32k/Pseudo-Label/image_pseudo_labels.json",
    "FF++ 126k": "3.Our-Result/800k/Pseudo-Label/image_pseudo_labels.json",
    "FF++ 38k": "5.Help/Stage48k/image_pseudo_labels.json",
    "FF++ 26k resized": "ResizedVin/image_pseudo_labels.json",
}
BLUE, INK, MUTED, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#e1e0d9"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_predictions() -> list[dict]:
    rows = []
    for name, dataset, encoder, reported in PREDICTIONS:
        predictions = read_json(RESULTS / name)
        metrics = classification_metrics(
            [label_from_name(p["video_name"], dataset) for p in predictions],
            [int(p["pred_label"] == "FAKE") for p in predictions],
        )
        inverted = 1 - metrics["accuracy"]
        rows.append(
            {
                "file": name,
                "dataset": dataset,
                "encoder": encoder,
                **metrics,
                "originally_reported": reported,
                "reported_equals_inverted_accuracy": reported is not None
                and abs(reported - inverted) < 1e-3
                and abs(reported - metrics["accuracy"]) > 1e-3,
            }
        )
    return rows


def audit_pseudo_labels() -> list[dict]:
    rows = []
    for run, name in PSEUDO_LABELS.items():
        labels = {k: int(v) for k, v in read_json(REPO / "legacy" / name).items()}
        videos: dict[str, set[int]] = defaultdict(set)
        prefixes: dict[str, set[int]] = defaultdict(set)
        for image, label in labels.items():
            video, _ = parse_face_filename(image)
            videos[video].add(label)
            prefixes[video.split("_")[0] if video[0].isalpha() else "real"].add(label)
        names = sorted(videos)
        truth = [label_from_name(v, "ffpp") for v in names]
        rows.append(
            {
                "run": run,
                "images": len(labels),
                "videos": len(videos),
                "one_label_per_method": all(len(v) == 1 for v in prefixes.values()),
                **{
                    f"video_{k}": v
                    for k, v in pseudo_label_metrics(truth, [min(videos[v]) for v in names]).items()
                    if k != "n"
                },
            }
        )
    return rows


def audit_overlap() -> dict:
    images = read_json(REPO / "legacy" / PSEUDO_LABELS["FF++ 126k"])
    training = {parse_face_filename(name)[0] for name in images}
    identities = set().union(*(source_identities(v) for v in training))
    test = [p["video_name"] for p in read_json(RESULTS / PREDICTIONS[0][0])]
    return {
        "training_pool_videos": len(training),
        "training_pool_by_method": dict(Counter(v.split("_")[0] for v in sorted(training))),
        "ffpp_test_videos": len(test),
        "ffpp_test_videos_also_in_pool": sum(
            (f"YT_{v}" if v.isdigit() else f"DF_{v}") in training for v in test
        ),
        "ffpp_test_videos_with_all_identities_in_pool": sum(
            source_identities(v) <= identities for v in test
        ),
    }


def audit_stage1_logs() -> list[dict]:
    rows = []
    for path in sorted(RESULTS.glob("*/Pseudo-Label/*.log")):
        text = path.read_text(encoding="utf-8")
        used, skipped = map(int, re.search(r"Processed: (\d+), Skipped: (\d+)", text).groups())
        rows.append(
            {
                "run": path.parts[-3],
                "images": used + skipped,
                "images_with_features": used,
                "share_with_features": round(used / (used + skipped), 4),
                "no_face_detected": text.count("Could not find the face"),
                "videos_reported": int(re.search(r"labels for (\d+) videos", text)[1]),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _style(axis) -> None:
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(length=0, colors=MUTED)
    axis.set_axisbelow(True)


def plot_accuracy(rows: list[dict]) -> None:
    names = {"ffpp": "FF++", "celebdf": "Celeb-DF", "uadfv": "UADFV"}
    figure, axis = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for y, row in enumerate(reversed(rows)):
        interval = [row["accuracy_ci95_low"], row["accuracy_ci95_high"]]
        axis.plot(interval, [y, y], color=BLUE, linewidth=2, solid_capstyle="round")
        axis.plot(row["accuracy"], y, "o", color=BLUE, markersize=8)
        axis.text(0.7, y, f"{row['accuracy']:.1%}", va="center", color=INK, fontsize=9)
    axis.axvline(0.5, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    axis.text(0.504, len(rows) - 0.5, "chance", ha="left", color=MUTED, fontsize=9)
    axis.set_yticks(
        range(len(rows)),
        [f"{names[r['dataset']]} · {Path(r['file']).stem}" for r in reversed(rows)],
        fontsize=9,
    )
    axis.set(xlim=(0.25, 0.75), ylim=(-0.6, len(rows) - 0.1))
    axis.set_xlabel("Video-level accuracy with 95% Wilson interval", color=MUTED)
    axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    _style(axis)
    axis.set_title(
        "No committed prediction file is significantly above chance", loc="left", color=INK
    )
    figure.savefig(IMAGES / "legacy_accuracy.png", dpi=160)
    plt.close(figure)


def plot_pseudo_labels(rows: list[dict]) -> None:
    figure, axis = plt.subplots(figsize=(8, 3), layout="constrained")
    for y, row in enumerate(reversed(rows)):
        value = row["video_adjusted_rand_index"]
        colour = "#c3c2b7" if row["one_label_per_method"] else BLUE
        axis.barh(y, value, height=0.5, color=colour)
        axis.text(max(value, 0) + 0.008, y, f"{value:.3f}", va="center", color=INK, fontsize=9)
    axis.axvline(0, color=MUTED, linewidth=1)
    axis.set_yticks(
        range(len(rows)),
        [
            f"{r['run']}{' (invalid: label per method)' if r['one_label_per_method'] else ''}"
            for r in reversed(rows)
        ],
        fontsize=9,
    )
    axis.set_xlabel("Adjusted Rand index against real/fake, per video (0 = random)", color=MUTED)
    axis.margins(x=0.12)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    _style(axis)
    axis.set_title("Agreement of committed pseudo-labels with ground truth", loc="left", color=INK)
    figure.savefig(IMAGES / "legacy_pseudo_labels.png", dpi=160)
    plt.close(figure)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    predictions, pseudo_labels = audit_predictions(), audit_pseudo_labels()
    write_csv(OUTPUT / "predictions.csv", predictions)
    write_csv(OUTPUT / "pseudo_labels.csv", pseudo_labels)
    summary = {
        "evaluated_videos": sum(r["n"] for r in (predictions[0], predictions[3], predictions[5])),
        "ffpp_overlap": audit_overlap(),
        "stage1_logs": audit_stage1_logs(),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_accuracy(predictions)
    plot_pseudo_labels(pseudo_labels)
    for row in predictions:
        print(
            f"{row['file']:40} n={row['n']:<4} acc={row['accuracy']:.4f} "
            f"P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f} "
            f"p={row['p_value_vs_chance']:.3g} inverted={row['reported_equals_inverted_accuracy']}"
        )
    for row in pseudo_labels:
        print(row)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
