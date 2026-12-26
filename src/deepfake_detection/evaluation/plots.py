"""Evaluation figures."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve


def plot_confusion(metrics: dict, path: str | Path, title: str) -> None:
    matrix = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
    figure, axis = plt.subplots(figsize=(4, 3.6), layout="constrained")
    axis.imshow(matrix, cmap="Blues", vmin=0)
    limit = max(max(row) for row in matrix)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            colour = "white" if value > 0.6 * limit else "black"
            axis.text(j, i, str(value), ha="center", va="center", color=colour, fontsize=13)
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["REAL", "FAKE"],
        yticklabels=["REAL", "FAKE"],
        xlabel="Predicted",
        ylabel="Actual",
        title=title,
    )
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_curves(truth: Sequence[int], scores: Sequence[float], path: str | Path) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    fpr, tpr, _ = roc_curve(truth, scores)
    left.plot(fpr, tpr)
    left.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    left.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    precision, recall, _ = precision_recall_curve(truth, scores)
    right.step(recall, precision, where="post")
    right.set(xlabel="Recall", ylabel="Precision", title="Precision-recall", ylim=(0, 1.02))
    figure.savefig(path, dpi=150)
    plt.close(figure)
