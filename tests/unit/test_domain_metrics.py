"""Unit tests for deterministic pure-Python binary metrics."""

import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from neuroforge.domain import compute_binary_metrics


def test_compute_binary_metrics_exact_counts_and_threshold_boundary() -> None:
    y_true = [1, 0, 1, 0, 1, 0]
    y_prob = [0.9, 0.2, 0.5, 0.6, 0.49, 0.1]
    # Threshold=0.5: predicted positives at indices 0 (0.9, y=1), 2 (0.5, y=1), 3 (0.6, y=0)
    # TP=2, FP=1, FN=1, TN=2
    report = compute_binary_metrics(
        y_true,
        y_prob,
        split="validation",
        positive_class="yes",
        threshold=0.5,
    )
    assert report.split == "validation"
    assert report.positive_class == "yes"
    assert report.threshold == 0.5
    assert report.confusion_matrix == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert report.metrics["accuracy"].value == pytest.approx(4 / 6)
    assert report.metrics["precision"].value == pytest.approx(2 / 3)
    assert report.metrics["recall"].value == pytest.approx(2 / 3)
    assert report.metrics["f1"].value == pytest.approx(2 / 3)
    assert report.metrics["roc_auc"].value == pytest.approx(roc_auc_score(y_true, y_prob))
    assert report.metrics["pr_auc"].value == pytest.approx(average_precision_score(y_true, y_prob))


@pytest.mark.parametrize(
    ("y_true", "y_prob"),
    [
        ([0, 1, 1, 0, 1, 0], [0.5, 0.5, 0.8, 0.5, 0.2, 0.2]),
        ([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]),
        ([0, 0, 0, 1], [0.9, 0.8, 0.7, 0.6]),
        ([1, 1, 0, 0, 1, 0, 1, 0], [0.95, 0.85, 0.85, 0.7, 0.4, 0.4, 0.1, 0.05]),
    ],
)
def test_tie_aware_roc_and_pr_auc_match_sklearn(
    y_true: list[int],
    y_prob: list[float],
) -> None:
    report = compute_binary_metrics(
        y_true,
        y_prob,
        split="validation",
        positive_class="1",
    )
    assert report.metrics["roc_auc"].value == pytest.approx(
        roc_auc_score(y_true, y_prob), abs=1e-12
    )
    assert report.metrics["pr_auc"].value == pytest.approx(
        average_precision_score(y_true, y_prob), abs=1e-12
    )


def test_empty_split_returns_null_for_all_metrics() -> None:
    report = compute_binary_metrics([], [], split="validation", positive_class="yes")
    assert report.confusion_matrix == {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
    for name in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
        mv = report.metrics[name]
        assert mv.value is None
        assert mv.reason is not None and "empty" in mv.reason.lower()


def test_zero_positive_predictions_sets_precision_and_f1_to_null() -> None:
    report = compute_binary_metrics(
        [1, 1, 0, 0],
        [0.4, 0.3, 0.2, 0.1],
        split="validation",
        positive_class="yes",
        threshold=0.5,
    )
    assert report.confusion_matrix == {"tn": 2, "fp": 0, "fn": 2, "tp": 0}
    assert report.metrics["accuracy"].value == pytest.approx(0.5)
    assert report.metrics["recall"].value == pytest.approx(0.0)
    assert report.metrics["precision"].value is None
    assert "no positive predictions" in (report.metrics["precision"].reason or "").lower()
    assert report.metrics["f1"].value is None
    assert report.metrics["f1"].reason is not None
    assert report.metrics["roc_auc"].value == pytest.approx(1.0)
    assert report.metrics["pr_auc"].value == pytest.approx(1.0)


def test_zero_actual_positives_sets_recall_f1_roc_pr_to_null() -> None:
    report = compute_binary_metrics(
        [0, 0, 0],
        [0.8, 0.2, 0.1],
        split="validation",
        positive_class="yes",
        threshold=0.5,
    )
    assert report.confusion_matrix == {"tn": 2, "fp": 1, "fn": 0, "tp": 0}
    assert report.metrics["accuracy"].value == pytest.approx(2 / 3)
    assert report.metrics["precision"].value == pytest.approx(0.0)
    assert report.metrics["recall"].value is None
    assert report.metrics["f1"].value is None
    assert report.metrics["roc_auc"].value is None
    assert report.metrics["pr_auc"].value is None
    assert "single class" in (report.metrics["roc_auc"].reason or "").lower()


def test_all_positives_split_sets_roc_and_pr_auc_to_null() -> None:
    report = compute_binary_metrics(
        [1, 1, 1],
        [0.9, 0.6, 0.2],
        split="test",
        positive_class="yes",
        threshold=0.5,
    )
    assert report.metrics["precision"].value == pytest.approx(1.0)
    assert report.metrics["recall"].value == pytest.approx(2 / 3)
    assert report.metrics["roc_auc"].value is None
    assert report.metrics["pr_auc"].value is None
    assert "single class" in (report.metrics["pr_auc"].reason or "").lower()


def test_zero_tp_with_fp_and_fn_sets_f1_to_null_not_zero() -> None:
    report = compute_binary_metrics(
        [1, 0],
        [0.1, 0.9],
        split="validation",
        positive_class="yes",
        threshold=0.5,
    )
    assert report.confusion_matrix == {"tn": 0, "fp": 1, "fn": 1, "tp": 0}
    assert report.metrics["precision"].value == pytest.approx(0.0)
    assert report.metrics["recall"].value == pytest.approx(0.0)
    assert report.metrics["f1"].value is None
    assert report.metrics["f1"].reason is not None


def test_missing_y_prob_pos_with_explicit_y_pred_bin() -> None:
    report = compute_binary_metrics(
        [1, 0, 1, 0],
        None,
        split="validation",
        positive_class="yes",
        y_pred_bin=[1, 0, 0, 0],
    )
    assert report.confusion_matrix == {"tn": 2, "fp": 0, "fn": 1, "tp": 1}
    assert report.metrics["precision"].value == pytest.approx(1.0)
    assert report.metrics["recall"].value == pytest.approx(0.5)
    assert report.metrics["roc_auc"].value is None
    assert report.metrics["pr_auc"].value is None
    assert "probabilities" in (report.metrics["roc_auc"].reason or "").lower()


@pytest.mark.parametrize(
    ("y_true", "y_prob", "y_pred", "threshold"),
    [
        ([0, 1], [0.5], None, 0.5),
        ([0, 1], None, [0], 0.5),
        ([0, 1], None, None, 0.5),
        ([0, 2], [0.2, 0.8], None, 0.5),
        ([True, False], [0.2, 0.8], None, 0.5),
        ([0, 1], [-0.1, 0.5], None, 0.5),
        ([0, 1], [0.1, 1.1], None, 0.5),
        ([0, 1], [float("nan"), 0.5], None, 0.5),
        ([0, 1], [True, False], None, 0.5),  # type: ignore[list-item]
        ([0, 1], [0.2, 0.8], None, -0.01),
        ([0, 1], [0.2, 0.8], None, 1.01),
        ([0, 1], [0.2, 0.8], None, float("inf")),
        ([0, 1], [0.2, 0.8], None, True),  # type: ignore[arg-type]
    ],
)
def test_invalid_inputs_raise_value_error(
    y_true: list,
    y_prob: list | None,
    y_pred: list | None,
    threshold: float,
) -> None:
    with pytest.raises(ValueError):
        compute_binary_metrics(
            y_true,
            y_prob,
            split="validation",
            positive_class="yes",
            threshold=threshold,
            y_pred_bin=y_pred,
        )
