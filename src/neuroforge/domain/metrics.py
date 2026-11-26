"""Pure-Python deterministic binary classification metrics."""

import math
import numbers
from collections.abc import Sequence
from typing import Any, Literal

from neuroforge.domain.experiment import EvaluationReport, MetricValue


def _validate_binary_sequence(values: Sequence[Any], name: str) -> list[int]:
    """Validate and convert a binary label sequence of 0/1 integers."""
    result: list[int] = []
    for idx, val in enumerate(values):
        if isinstance(val, bool) or not isinstance(val, numbers.Integral):
            raise ValueError(
                f"{name}[{idx}] must be integer 0 or 1; got {type(val).__name__} ({val!r})."
            )
        int_val = int(val)
        if int_val not in (0, 1):
            raise ValueError(f"{name}[{idx}] must be 0 or 1; got {int_val}.")
        result.append(int_val)
    return result


def _validate_probability_sequence(values: Sequence[Any], name: str) -> list[float]:
    """Validate and convert a sequence of finite probabilities in [0.0, 1.0]."""
    result: list[float] = []
    for idx, val in enumerate(values):
        if isinstance(val, bool) or not isinstance(val, numbers.Real):
            raise ValueError(
                f"{name}[{idx}] must be a real probability in [0.0, 1.0]; "
                f"got {type(val).__name__} ({val!r})."
            )
        float_val = float(val)
        if not math.isfinite(float_val) or not (0.0 <= float_val <= 1.0):
            raise ValueError(f"{name}[{idx}] must be finite and in [0.0, 1.0]; got {float_val!r}.")
        result.append(float_val)
    return result


def _compute_roc_auc(y_true: list[int], y_prob: list[float]) -> float:
    """Compute tie-aware ROC-AUC via Mann-Whitney U with exact integer average ranks."""
    n = len(y_true)
    n_pos = sum(y_true)
    n_neg = n - n_pos

    # Sort ascending by score; tie groups share the average 1-based rank.
    pairs = sorted(zip(y_prob, y_true, strict=True), key=lambda pair: pair[0])
    twice_pos_rank_sum = 0
    i = 0
    while i < n:
        j = i + 1
        score = pairs[i][0]
        while j < n and pairs[j][0] == score:
            j += 1
        group_size = j - i
        pos_in_group = sum(pairs[idx][1] for idx in range(i, j))
        # Twice the average 1-based rank for slice [i, j) is (i+1) + j = 2*i + group_size + 1.
        twice_avg_rank = 2 * i + group_size + 1
        twice_pos_rank_sum += pos_in_group * twice_avg_rank
        i = j

    twice_u = twice_pos_rank_sum - n_pos * (n_pos + 1)
    return twice_u / (2 * n_pos * n_neg)


def _compute_pr_auc(y_true: list[int], y_prob: list[float]) -> float:
    """Compute step-function Average Precision over unique descending thresholds."""
    n = len(y_true)
    total_pos = sum(y_true)

    # Group ties together at each unique descending score threshold to match sklearn AP.
    pairs = sorted(zip(y_prob, y_true, strict=True), key=lambda pair: pair[0], reverse=True)
    tp = 0
    fp = 0
    prev_recall = 0.0
    average_precision = 0.0
    i = 0
    while i < n:
        j = i + 1
        score = pairs[i][0]
        while j < n and pairs[j][0] == score:
            j += 1
        for idx in range(i, j):
            if pairs[idx][1] == 1:
                tp += 1
            else:
                fp += 1
        recall = tp / total_pos
        precision = tp / (tp + fp)
        average_precision += (recall - prev_recall) * precision
        prev_recall = recall
        i = j

    return average_precision


def compute_binary_metrics(
    y_true_bin: Sequence[int],
    y_prob_pos: Sequence[float] | None,
    *,
    split: Literal["validation", "test"],
    positive_class: str,
    threshold: float = 0.5,
    y_pred_bin: Sequence[int] | None = None,
) -> EvaluationReport:
    """Compute binary classification metrics with null+reason for undefined metrics."""
    if isinstance(threshold, bool) or not isinstance(threshold, numbers.Real):
        raise ValueError("threshold must be a real number in [0.0, 1.0].")
    threshold_f = float(threshold)
    if not math.isfinite(threshold_f) or not (0.0 <= threshold_f <= 1.0):
        raise ValueError("threshold must be finite and in [0.0, 1.0].")

    if y_prob_pos is None and y_pred_bin is None:
        raise ValueError("Either y_prob_pos or y_pred_bin must be provided.")

    y_true = _validate_binary_sequence(y_true_bin, "y_true_bin")
    n = len(y_true)

    y_prob: list[float] | None = None
    if y_prob_pos is not None:
        if len(y_prob_pos) != n:
            raise ValueError(
                f"Length mismatch: y_true_bin has {n} items, y_prob_pos has {len(y_prob_pos)}."
            )
        y_prob = _validate_probability_sequence(y_prob_pos, "y_prob_pos")

    if y_pred_bin is not None:
        if len(y_pred_bin) != n:
            raise ValueError(
                f"Length mismatch: y_true_bin has {n} items, y_pred_bin has {len(y_pred_bin)}."
            )
        y_pred = _validate_binary_sequence(y_pred_bin, "y_pred_bin")
    else:
        assert y_prob is not None
        y_pred = [1 if prob >= threshold_f else 0 for prob in y_prob]

    tn = fp = fn = tp = 0
    for yt, yp in zip(y_true, y_pred, strict=True):
        if yt == 1 and yp == 1:
            tp += 1
        elif yt == 0 and yp == 1:
            fp += 1
        elif yt == 1 and yp == 0:
            fn += 1
        else:
            tn += 1

    confusion_matrix = {"tn": tn, "fp": fp, "fn": fn, "tp": tp}

    if n == 0:
        empty_reason = "undefined: empty evaluation split"
        metrics = {
            name: MetricValue(name=name, value=None, reason=empty_reason)
            for name in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")
        }
        return EvaluationReport(
            split=split,
            positive_class=positive_class,
            threshold=threshold_f,
            metrics=metrics,
            confusion_matrix=confusion_matrix,
        )

    accuracy_mv = MetricValue(name="accuracy", value=(tp + tn) / n, reason=None)

    if tp + fp == 0:
        precision_mv = MetricValue(
            name="precision",
            value=None,
            reason="undefined: no positive predictions",
        )
    else:
        precision_mv = MetricValue(name="precision", value=tp / (tp + fp), reason=None)

    if tp + fn == 0:
        recall_mv = MetricValue(
            name="recall",
            value=None,
            reason="undefined: no actual positives in split",
        )
    else:
        recall_mv = MetricValue(name="recall", value=tp / (tp + fn), reason=None)

    if precision_mv.value is None and recall_mv.value is None:
        f1_mv = MetricValue(
            name="f1",
            value=None,
            reason="undefined: no actual positives and no positive predictions",
        )
    elif precision_mv.value is None:
        f1_mv = MetricValue(
            name="f1",
            value=None,
            reason="undefined: precision is undefined (no positive predictions)",
        )
    elif recall_mv.value is None:
        f1_mv = MetricValue(
            name="f1",
            value=None,
            reason="undefined: recall is undefined (no actual positives in split)",
        )
    elif (precision_mv.value + recall_mv.value) == 0.0:
        f1_mv = MetricValue(
            name="f1",
            value=None,
            reason="undefined: precision + recall is zero",
        )
    else:
        f1_val = 2.0 * precision_mv.value * recall_mv.value / (precision_mv.value + recall_mv.value)
        f1_mv = MetricValue(name="f1", value=f1_val, reason=None)

    n_pos = sum(y_true)
    n_neg = n - n_pos
    if y_prob is None:
        no_prob_reason = "undefined: predicted probabilities not provided"
        roc_auc_mv = MetricValue(name="roc_auc", value=None, reason=no_prob_reason)
        pr_auc_mv = MetricValue(name="pr_auc", value=None, reason=no_prob_reason)
    elif n_pos == 0 or n_neg == 0:
        single_class_reason = "undefined: single class in split"
        roc_auc_mv = MetricValue(name="roc_auc", value=None, reason=single_class_reason)
        pr_auc_mv = MetricValue(name="pr_auc", value=None, reason=single_class_reason)
    else:
        roc_auc_mv = MetricValue(
            name="roc_auc",
            value=_compute_roc_auc(y_true, y_prob),
            reason=None,
        )
        pr_auc_mv = MetricValue(
            name="pr_auc",
            value=_compute_pr_auc(y_true, y_prob),
            reason=None,
        )

    return EvaluationReport(
        split=split,
        positive_class=positive_class,
        threshold=threshold_f,
        metrics={
            "accuracy": accuracy_mv,
            "precision": precision_mv,
            "recall": recall_mv,
            "f1": f1_mv,
            "roc_auc": roc_auc_mv,
            "pr_auc": pr_auc_mv,
        },
        confusion_matrix=confusion_matrix,
    )
