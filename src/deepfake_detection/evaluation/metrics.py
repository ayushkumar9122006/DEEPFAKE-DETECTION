"""Video-level detection metrics and pseudo-label quality. FAKE is the positive class."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    normalized_mutual_info_score,
    roc_auc_score,
)


def _binary(values: Sequence[int], name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or len(array) == 0:
        raise ValueError(f"{name} must be a non-empty 1-D sequence")
    if not np.isin(array, (0, 1)).all():
        raise ValueError(f"{name} must only contain 0 and 1")
    return array.astype(int)


def _ratio(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def classification_metrics(
    truth: Sequence[int], predicted: Sequence[int], scores: Sequence[float] | None = None
) -> dict[str, float | int | None]:
    """Metrics of hard predictions, plus ranking metrics when scores exist.

    Undefined values are ``None``. ``p_value_vs_chance`` tests accuracy against 0.5 and is only
    informative for balanced sets.
    """
    y, p = _binary(truth, "truth"), _binary(predicted, "predicted")
    if len(y) != len(p):
        raise ValueError("truth and predicted must have the same length")
    tp, fn = int(((y == 1) & (p == 1)).sum()), int(((y == 1) & (p == 0)).sum())
    fp, tn = int(((y == 0) & (p == 1)).sum()), int(((y == 0) & (p == 0)).sum())
    test = binomtest(tp + tn, len(y), 0.5)
    interval = test.proportion_ci(method="wilson")
    recall, specificity = _ratio(tp, tp + fn), _ratio(tn, tn + fp)
    result: dict[str, float | int | None] = {
        "n": len(y),
        "n_real": fp + tn,
        "n_fake": tp + fn,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": (tp + tn) / len(y),
        "accuracy_ci95_low": float(interval.low),
        "accuracy_ci95_high": float(interval.high),
        "p_value_vs_chance": float(test.pvalue),
        "balanced_accuracy": (recall + specificity) / 2
        if recall is not None and specificity is not None
        else None,
        "precision": _ratio(tp, tp + fp),
        "recall": recall,
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": _ratio(fp, fp + tn),
        "false_negative_rate": _ratio(fn, fn + tp),
        "roc_auc": None,
        "pr_auc": None,
    }
    if scores is not None and len(set(y.tolist())) == 2:
        values = np.asarray(scores, dtype=float)
        if len(values) != len(y) or not np.isfinite(values).all():
            raise ValueError("scores must be finite and match truth")
        result["roc_auc"] = float(roc_auc_score(y, values))
        result["pr_auc"] = float(average_precision_score(y, values))
    return result


def pseudo_label_metrics(truth: Sequence[int], labels: Sequence[int]) -> dict[str, float]:
    """Agreement of anonymous clusters with ground truth.

    Purity assigns each cluster its majority class, so it uses ground truth and can never fall
    below ``majority_baseline``. ARI is 0 in expectation for random clusters.
    """
    y, c = _binary(truth, "truth"), _binary(labels, "labels")
    if len(y) != len(c):
        raise ValueError("truth and labels must have the same length")
    purity = sum(np.bincount(y[c == k], minlength=2).max() for k in np.unique(c)) / len(y)
    return {
        "n": len(y),
        "adjusted_rand_index": float(adjusted_rand_score(y, c)),
        "normalized_mutual_info": float(normalized_mutual_info_score(y, c)),
        "purity": float(purity),
        "majority_baseline": float(np.bincount(y).max() / len(y)),
    }
