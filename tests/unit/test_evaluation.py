import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from deepfake_detection.evaluation.ground_truth import FAKE, REAL, label_from_name, read_labels
from deepfake_detection.evaluation.metrics import classification_metrics, pseudo_label_metrics


def test_confusion_based_metrics():
    metrics = classification_metrics([1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 1, 0, 0, 0])
    assert (metrics["tp"], metrics["fn"], metrics["fp"], metrics["tn"]) == (3, 1, 1, 3)
    for key in ("accuracy", "precision", "recall", "f1", "balanced_accuracy"):
        assert metrics[key] == pytest.approx(0.75)
    assert metrics["false_positive_rate"] == metrics["false_negative_rate"] == 0.25
    assert metrics["accuracy_ci95_low"] < 0.75 < metrics["accuracy_ci95_high"]
    assert metrics["roc_auc"] is None


def test_ranking_metrics():
    truth, scores = [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]
    metrics = classification_metrics(truth, [0, 0, 0, 1], scores)
    assert metrics["roc_auc"] == pytest.approx(roc_auc_score(truth, scores)) == 0.75
    assert 0 < metrics["pr_auc"] <= 1


def test_single_class_and_invalid_input():
    metrics = classification_metrics([1, 1], [0, 0], [0.1, 0.2])
    assert metrics["false_positive_rate"] is None and metrics["precision"] is None
    assert metrics["roc_auc"] is None and metrics["balanced_accuracy"] is None
    for truth, predicted in (([], []), ([0, 2], [0, 1]), ([0], [0, 1])):
        with pytest.raises(ValueError):
            classification_metrics(truth, predicted)
    with pytest.raises(ValueError):
        classification_metrics([0, 1], [0, 1], [0.5, np.nan])


def test_pseudo_label_metrics_ignore_cluster_names():
    truth = [0, 0, 1, 1]
    for labels in ([0, 0, 1, 1], [1, 1, 0, 0]):
        metrics = pseudo_label_metrics(truth, labels)
        assert metrics["adjusted_rand_index"] == metrics["purity"] == 1.0
    assert pseudo_label_metrics([0, 0, 0, 1], [0, 1, 0, 1])["majority_baseline"] == 0.75


@pytest.mark.parametrize(
    ("dataset", "name", "expected"),
    [
        ("ffpp", "033", REAL),
        ("ffpp", "033_097", FAKE),
        ("ffpp", "DF_033_097", FAKE),
        ("ffpp", "original_sequences__youtube__c23__videos__033", REAL),
        ("ffpp", "manipulated_sequences__Deepfakes__c23__videos__033_097", FAKE),
        ("celebdf", "id4_0003", REAL),
        ("celebdf", "00248", REAL),
        ("celebdf", "id4_id9_0006", FAKE),
        ("uadfv", "0047", REAL),
        ("uadfv", "0047_fake", FAKE),
    ],
)
def test_label_from_name(dataset, name, expected):
    assert label_from_name(name, dataset) == expected


def test_unknown_names_are_not_guessed(tmp_path):
    with pytest.raises(ValueError):
        label_from_name("holiday", "ffpp")
    with pytest.raises(ValueError):
        label_from_name("033", "dfdc")
    (tmp_path / "l.csv").write_text("video_id,label\na,real\nb,FAKE\n")
    assert read_labels(tmp_path / "l.csv") == {"a": REAL, "b": FAKE}
