"""Validation-only evaluation diagnostics, threshold tuning, calibration, and failure analysis."""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from typing import Any, Final, Literal

import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss as sklearn_log_loss
from sklearn.metrics import precision_recall_curve as sklearn_precision_recall_curve
from sklearn.metrics import roc_curve as sklearn_roc_curve
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from neuroforge.domain.config import ObjectiveConfig
from neuroforge.domain.diagnostics import (
    DIAGNOSTIC_LIMITATIONS,
    CalibrationBin,
    CurvePoint,
    EvaluationDiagnosticsReport,
    FeatureErrorPattern,
    FeatureImportanceEntry,
    SubgroupSliceMetric,
    ThresholdPoint,
)
from neuroforge.domain.errors import TrainingError
from neuroforge.domain.experiment import EvaluationReport
from neuroforge.domain.metrics import compute_binary_metrics
from neuroforge.domain.selection import evaluate_constraints
from neuroforge.ml.trainer import predict_positive_probabilities

_THRESHOLD_GRID: Final[tuple[float, ...]] = tuple(round(0.05 * i, 2) for i in range(1, 20))
_CALIBRATION_BIN_COUNT: Final[int] = 10
_MAX_CURVE_POINTS: Final[int] = 60
_INF_THRESHOLD_CAP: Final[float] = 1.0 + 1e-6
_PERMUTATION_REPEATS: Final[int] = 5
_SUBGROUP_MIN_UNIQUE: Final[int] = 2
_SUBGROUP_MAX_UNIQUE: Final[int] = 12
_SUBGROUP_MIN_COUNT: Final[int] = 5
_ERROR_PATTERN_MIN_GROUP_COUNT: Final[int] = 3
_MAX_CATEGORY_KEY_LEN: Final[int] = 64
_UNIT_INTERVAL_EPS: Final[float] = 1e-12


def _clamp_unit_interval(value: float, name: str) -> float:
    """Clamp tiny IEEE-754 rounding overshoot around [0.0, 1.0] and verify finiteness."""
    as_float = float(value)
    if not math.isfinite(as_float):
        raise TrainingError(f"{name} must be finite; got {as_float!r}.")
    if -_UNIT_INTERVAL_EPS <= as_float < 0.0:
        return 0.0
    if 1.0 < as_float <= 1.0 + _UNIT_INTERVAL_EPS:
        return 1.0
    if not (0.0 <= as_float <= 1.0):
        raise TrainingError(f"{name} out of [0.0, 1.0]: {as_float!r}.")
    return as_float


def _validate_non_empty_str(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TrainingError(f"{name} must be a non-empty string.")
    return value


def _validate_threshold_value(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TrainingError(f"{name} must be a finite real number in [0.0, 1.0].")
    as_float = float(value)
    if not math.isfinite(as_float) or not (0.0 <= as_float <= 1.0):
        raise TrainingError(f"{name} must be finite and in [0.0, 1.0]; got {as_float!r}.")
    return as_float


def _prepare_validation_target(y_val: pd.Series, expected_rows: int) -> list[int]:
    """Validate binary validation target Series (0/1 integers) into a positional list."""
    if not isinstance(y_val, pd.Series):
        raise TrainingError(f"y_val must be a pandas Series; got {type(y_val).__name__}.")
    if len(y_val) != expected_rows:
        raise TrainingError(
            f"Length mismatch: X_val has {expected_rows} rows, y_val has {len(y_val)}."
        )
    if len(y_val) == 0:
        raise TrainingError("y_val must not be empty.")
    if y_val.isna().any():
        raise TrainingError("y_val must not contain missing values.")

    values: list[int] = []
    for idx, val in enumerate(y_val.tolist()):
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, numbers.Integral):
            raise TrainingError(
                f"y_val[{idx}] must be integer 0 or 1; got {type(val).__name__} ({val!r})."
            )
        int_val = int(val)
        if int_val not in (0, 1):
            raise TrainingError(f"y_val[{idx}] must be 0 or 1; got {int_val}.")
        values.append(int_val)
    return values


def _sanitize_curve_threshold(value: float) -> float:
    """Convert curve threshold to finite float, capping +inf to 1.0 + 1e-6."""
    as_float = float(value)
    if math.isnan(as_float):
        raise TrainingError("Curve threshold cannot be NaN.")
    if math.isinf(as_float):
        return _INF_THRESHOLD_CAP if as_float > 0 else 0.0
    return as_float


def _downsample_curve(
    points: list[CurvePoint],
    max_points: int = _MAX_CURVE_POINTS,
) -> list[CurvePoint]:
    """Evenly downsample a curve to at most max_points while preserving both endpoints."""
    if len(points) <= max_points:
        return points
    indices = np.linspace(0, len(points) - 1, num=max_points, dtype=int)
    return [points[int(idx)] for idx in indices]


def _compute_calibration_summary(
    y_true_arr: np.ndarray,
    y_prob_arr: np.ndarray,
) -> tuple[float | None, float | None, float | None, list[CalibrationBin]]:
    """Compute Brier score, 10-bin reliability table, ECE, and binary log loss."""
    n = len(y_true_arr)
    if n == 0:
        empty_bins = [
            CalibrationBin(
                bin_lower=round(idx * 0.1, 1),
                bin_upper=round((idx + 1) * 0.1, 1),
                count=0,
                mean_predicted_prob=None,
                observed_positive_rate=None,
            )
            for idx in range(_CALIBRATION_BIN_COUNT)
        ]
        return None, None, None, empty_bins

    brier_score = _clamp_unit_interval(
        float(np.mean((y_prob_arr - y_true_arr.astype("float64")) ** 2)),
        "brier_score",
    )

    bins: list[CalibrationBin] = []
    ece_total = 0.0
    for idx in range(_CALIBRATION_BIN_COUNT):
        bin_lower = round(idx * 0.1, 1)
        bin_upper = round((idx + 1) * 0.1, 1)
        if idx < _CALIBRATION_BIN_COUNT - 1:
            mask = (y_prob_arr >= bin_lower) & (y_prob_arr < bin_upper)
        else:
            mask = (y_prob_arr >= bin_lower) & (y_prob_arr <= bin_upper)

        count = int(mask.sum())
        if count == 0:
            bins.append(
                CalibrationBin(
                    bin_lower=bin_lower,
                    bin_upper=bin_upper,
                    count=0,
                    mean_predicted_prob=None,
                    observed_positive_rate=None,
                )
            )
            continue

        mean_pred = _clamp_unit_interval(
            float(np.mean(y_prob_arr[mask])),
            "CalibrationBin.mean_predicted_prob",
        )
        obs_rate = _clamp_unit_interval(
            float(np.mean(y_true_arr[mask])),
            "CalibrationBin.observed_positive_rate",
        )
        ece_total += (count / n) * abs(obs_rate - mean_pred)
        bins.append(
            CalibrationBin(
                bin_lower=bin_lower,
                bin_upper=bin_upper,
                count=count,
                mean_predicted_prob=mean_pred,
                observed_positive_rate=obs_rate,
            )
        )

    ece = _clamp_unit_interval(ece_total, "ece")
    raw_log_loss = float(sklearn_log_loss(y_true_arr, y_prob_arr, labels=[0, 1]))
    if not math.isfinite(raw_log_loss):
        raise TrainingError(f"log_loss must be finite; got {raw_log_loss!r}.")
    if -_UNIT_INTERVAL_EPS <= raw_log_loss < 0.0:
        raw_log_loss = 0.0
    elif raw_log_loss < 0.0:
        raise TrainingError(f"log_loss must be >= 0.0; got {raw_log_loss!r}.")

    return brier_score, ece, raw_log_loss, bins


def _compute_curves(
    y_true_arr: np.ndarray,
    y_prob_arr: np.ndarray,
    *,
    has_both_classes: bool,
) -> tuple[list[CurvePoint], list[CurvePoint]]:
    """Compute ROC and PR curves on validation data, returning empty lists for single class."""
    if not has_both_classes:
        return [], []

    fpr, tpr, roc_thresholds = sklearn_roc_curve(y_true_arr, y_prob_arr)
    roc_points = [
        CurvePoint(
            x=_clamp_unit_interval(float(fpr_val), "roc.x"),
            y=_clamp_unit_interval(float(tpr_val), "roc.y"),
            threshold=_sanitize_curve_threshold(float(thr_val)),
        )
        for fpr_val, tpr_val, thr_val in zip(fpr, tpr, roc_thresholds, strict=True)
    ]

    precision, recall, pr_thresholds = sklearn_precision_recall_curve(y_true_arr, y_prob_arr)
    pr_thresholds_ext = [
        *(_sanitize_curve_threshold(float(thr_val)) for thr_val in pr_thresholds),
        _INF_THRESHOLD_CAP,
    ]
    pr_points = [
        CurvePoint(
            x=_clamp_unit_interval(float(rec_val), "pr.x"),
            y=_clamp_unit_interval(float(prec_val), "pr.y"),
            threshold=thr_val,
        )
        for prec_val, rec_val, thr_val in zip(precision, recall, pr_thresholds_ext, strict=True)
    ]

    return _downsample_curve(roc_points), _downsample_curve(pr_points)


def _compute_feature_importances(
    pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_true_arr: np.ndarray,
    *,
    has_both_classes: bool,
    seed: int,
    n_jobs: int,
) -> list[FeatureImportanceEntry]:
    """Compute validation permutation importance across all original X_val columns."""
    scoring = "roc_auc" if has_both_classes else "accuracy"
    try:
        # Force threading backend so FastAPI/background threads on Windows never spawn loky pools.
        with threadpool_limits(limits=n_jobs), parallel_config(backend="threading"):
            result = permutation_importance(
                pipeline,
                X_val,
                y_true_arr,
                scoring=scoring,
                n_repeats=_PERMUTATION_REPEATS,
                random_state=seed,
                n_jobs=n_jobs,
            )
    except Exception as exc:
        raise TrainingError(f"Failed to compute validation permutation importance: {exc}") from exc

    method_name = f"permutation_{scoring}"
    entries: list[FeatureImportanceEntry] = []
    for col, mean_val, std_val in zip(
        X_val.columns,
        result.importances_mean,
        result.importances_std,
        strict=True,
    ):
        mean_f = float(mean_val)
        std_f = float(std_val)
        if not math.isfinite(mean_f) or not math.isfinite(std_f):
            raise TrainingError(
                f"Non-finite permutation importance for feature '{col}': "
                f"mean={mean_f!r}, std={std_f!r}."
            )
        if -_UNIT_INTERVAL_EPS <= std_f < 0.0:
            std_f = 0.0
        entries.append(
            FeatureImportanceEntry(
                feature=str(col),
                importance_mean=mean_f,
                importance_std=std_f,
                method=method_name,
            )
        )

    entries.sort(key=lambda item: (-abs(item.importance_mean), item.feature))
    return entries


def _is_boolean_series(series: pd.Series) -> bool:
    """Return True for boolean dtypes or object columns holding only Python/NumPy bools."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return True
    if pd.api.types.is_object_dtype(series.dtype):
        non_null = series.dropna()
        if not non_null.empty:
            unique_vals = non_null.unique()
            return len(unique_vals) <= 2 and all(
                isinstance(item, (bool, np.bool_)) for item in unique_vals
            )
    return False


def _classify_column_type(series: pd.Series) -> Literal["numeric", "categorical", "boolean"]:
    """Classify a feature column consistently with preprocessing and profiling."""
    if _is_boolean_series(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series.dtype):
        return "numeric"
    return "categorical"


def _format_category_key(value: Any) -> str:
    """Format a non-null category/boolean value into a non-empty <= 64 char string key."""
    if isinstance(value, (bool, np.bool_)):
        text = "True" if bool(value) else "False"
    else:
        text = str(value)
    if text == "":
        text = "<EMPTY>"
    if len(text) <= _MAX_CATEGORY_KEY_LEN:
        return text
    return f"{text[: _MAX_CATEGORY_KEY_LEN - 3]}..."


def _group_non_null_indices(series: pd.Series) -> dict[str, list[int]]:
    """Map formatted non-null category keys to positional row indices (0..n-1)."""
    not_na_mask = ~pd.isna(series).to_numpy()
    raw_values = series.to_numpy(dtype=object)
    groups: dict[str, list[int]] = {}
    for row_idx in range(len(raw_values)):
        if not not_na_mask[row_idx]:
            continue
        key = _format_category_key(raw_values[row_idx])
        groups.setdefault(key, []).append(row_idx)
    return groups


def _compute_subgroup_metrics(
    X_val: pd.DataFrame,
    y_true_arr: np.ndarray,
    y_prob_arr: np.ndarray,
    *,
    positive_class: str,
    threshold_used: float,
) -> list[SubgroupSliceMetric]:
    """Compute aggregate metrics per categorical/boolean slice without exposing raw rows."""
    slices: list[SubgroupSliceMetric] = []
    for col in X_val.columns:
        series = X_val[col]
        col_type = _classify_column_type(series)
        if col_type not in ("categorical", "boolean"):
            continue

        unique_non_null = int(series.dropna().nunique())
        if not (_SUBGROUP_MIN_UNIQUE <= unique_non_null <= _SUBGROUP_MAX_UNIQUE):
            continue

        grouped_indices = _group_non_null_indices(series)
        for slice_value in sorted(grouped_indices):
            indices = grouped_indices[slice_value]
            count = len(indices)
            if count < _SUBGROUP_MIN_COUNT:
                continue

            idx_arr = np.asarray(indices, dtype=int)
            y_slice = y_true_arr[idx_arr]
            y_prob_slice = y_prob_arr[idx_arr]
            slice_report = compute_binary_metrics(
                y_slice.tolist(),
                y_prob_slice.tolist(),
                split="validation",
                positive_class=positive_class,
                threshold=threshold_used,
            )
            positive_rate = _clamp_unit_interval(
                float(np.mean(y_slice)),
                "SubgroupSliceMetric.positive_rate",
            )
            slices.append(
                SubgroupSliceMetric(
                    feature=str(col),
                    slice_value=slice_value,
                    count=count,
                    positive_rate=positive_rate,
                    accuracy=slice_report.metrics["accuracy"].value,
                    precision=slice_report.metrics["precision"].value,
                    recall=slice_report.metrics["recall"].value,
                    f1=slice_report.metrics["f1"].value,
                    fp_count=slice_report.confusion_matrix["fp"],
                    fn_count=slice_report.confusion_matrix["fn"],
                )
            )
    return slices


def _extract_numeric_float_array(series: pd.Series) -> np.ndarray:
    """Convert a numeric Series (including nullable extension dtypes) to float64 with NaN."""
    try:
        return series.to_numpy(dtype="float64", na_value=np.nan)
    except (TypeError, ValueError):
        return pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)


def _compute_error_patterns(
    X_val: pd.DataFrame,
    y_true_arr: np.ndarray,
    y_prob_arr: np.ndarray,
    *,
    threshold_used: float,
) -> list[FeatureErrorPattern]:
    """Compute per-feature aggregate FP/FN error patterns on the validation split."""
    y_pred_arr = (y_prob_arr >= threshold_used).astype("int64")
    error_mask = y_pred_arr != y_true_arr
    correct_mask = ~error_mask

    patterns: list[FeatureErrorPattern] = []
    for col in X_val.columns:
        col_name = str(col)
        series = X_val[col]
        col_type = _classify_column_type(series)

        if col_type == "numeric":
            values = _extract_numeric_float_array(series)
            err_vals = values[error_mask]
            corr_vals = values[correct_mask]
            err_finite = err_vals[np.isfinite(err_vals)]
            corr_finite = corr_vals[np.isfinite(corr_vals)]

            if len(err_finite) > 0 and len(corr_finite) > 0:
                err_mean = float(np.mean(err_finite))
                corr_mean = float(np.mean(corr_finite))
                summary = (
                    f"Mean on error rows={err_mean:.4g} (n={len(err_finite)}) "
                    f"vs correct rows={corr_mean:.4g} (n={len(corr_finite)})."
                )
            elif len(err_finite) == 0 and len(corr_finite) > 0:
                corr_mean = float(np.mean(corr_finite))
                summary = (
                    f"No finite values on error rows (error_rows={int(error_mask.sum())}); "
                    f"correct rows mean={corr_mean:.4g} (n={len(corr_finite)})."
                )
            elif len(corr_finite) == 0 and len(err_finite) > 0:
                err_mean = float(np.mean(err_finite))
                summary = (
                    f"Error rows mean={err_mean:.4g} (n={len(err_finite)}); "
                    f"no finite values on correct rows (correct_rows={int(correct_mask.sum())})."
                )
            else:
                summary = "No finite numeric values available on validation split."

            patterns.append(
                FeatureErrorPattern(
                    feature=col_name,
                    feature_type="numeric",
                    summary=summary,
                    highest_error_group=None,
                    highest_error_rate=None,
                    group_count=0,
                )
            )
            continue

        grouped_indices = _group_non_null_indices(series)
        eligible: list[tuple[str, float, int, int]] = []
        for group_key, indices in grouped_indices.items():
            group_n = len(indices)
            if group_n < _ERROR_PATTERN_MIN_GROUP_COUNT:
                continue
            idx_arr = np.asarray(indices, dtype=int)
            group_errors = int(error_mask[idx_arr].sum())
            err_rate = _clamp_unit_interval(
                group_errors / group_n,
                "FeatureErrorPattern.highest_error_rate",
            )
            eligible.append((group_key, err_rate, group_errors, group_n))

        if not eligible:
            patterns.append(
                FeatureErrorPattern(
                    feature=col_name,
                    feature_type=col_type,
                    summary=(
                        f"No {col_type} group reached count >= "
                        f"{_ERROR_PATTERN_MIN_GROUP_COUNT} on validation split."
                    ),
                    highest_error_group=None,
                    highest_error_rate=None,
                    group_count=0,
                )
            )
            continue

        eligible.sort(key=lambda item: (-item[1], -item[3], item[0]))
        worst_group, worst_rate, worst_errors, worst_count = eligible[0]
        group_count = len(eligible)
        summary = (
            f"Highest error rate in '{worst_group}' ({worst_rate:.1%}, "
            f"{worst_errors}/{worst_count}) across {group_count} group(s) with "
            f"count >= {_ERROR_PATTERN_MIN_GROUP_COUNT}."
        )
        patterns.append(
            FeatureErrorPattern(
                feature=col_name,
                feature_type=col_type,
                summary=summary,
                highest_error_group=worst_group,
                highest_error_rate=worst_rate,
                group_count=group_count,
            )
        )

    return patterns


def _build_observations_and_hypotheses(
    *,
    n_val: int,
    model_family: str,
    objective: ObjectiveConfig,
    threshold_used: float,
    recommended_threshold: float | None,
    confusion_matrix: dict[str, int],
    brier_score: float | None,
    ece: float | None,
    log_loss_val: float | None,
    feature_importances: list[FeatureImportanceEntry],
    subgroup_metrics: list[SubgroupSliceMetric],
) -> tuple[list[str], list[str]]:
    """Create strictly evidence-grounded observations and explicitly labeled hypotheses."""
    tp = confusion_matrix["tp"]
    fp = confusion_matrix["fp"]
    fn = confusion_matrix["fn"]
    tn = confusion_matrix["tn"]
    overall_error_rate = (fp + fn) / n_val if n_val > 0 else 0.0

    observations: list[str] = [
        (
            f"Evaluated {n_val} validation rows for '{model_family}' at "
            f"threshold={threshold_used:.4g}: TP={tp}, FP={fp}, FN={fn}, TN={tn} "
            f"(error_rate={overall_error_rate:.1%})."
        )
    ]
    if brier_score is not None and ece is not None:
        log_loss_str = f"{log_loss_val:.4f}" if log_loss_val is not None else "null"
        observations.append(
            f"Validation probability calibration: brier_score={brier_score:.4f}, "
            f"ece={ece:.4f}, log_loss={log_loss_str}."
        )

    if recommended_threshold is None:
        observations.append(
            "Validation threshold sweep found no candidate satisfying all objective "
            f"constraints; retained threshold_used={threshold_used:.4g}."
        )
    elif abs(recommended_threshold - threshold_used) > _UNIT_INTERVAL_EPS:
        observations.append(
            f"Validation threshold sweep identified recommended_validation_threshold="
            f"{recommended_threshold:.4g} for {objective.direction} '{objective.metric}' "
            f"(threshold_used={threshold_used:.4g})."
        )
    else:
        observations.append(
            f"Validation threshold sweep confirmed threshold={recommended_threshold:.4g} "
            f"is optimal among feasible sweep candidates for {objective.direction} "
            f"'{objective.metric}'."
        )

    if feature_importances:
        top_fi = feature_importances[0]
        observations.append(
            f"Top validation permutation importance feature ({top_fi.method}): "
            f"'{top_fi.feature}' (mean={top_fi.importance_mean:.4f}, "
            f"std={top_fi.importance_std:.4f})."
        )

    worst_slice: SubgroupSliceMetric | None = None
    worst_slice_error_rate = -1.0
    if subgroup_metrics:
        worst_slice = max(
            subgroup_metrics,
            key=lambda item: (
                (item.fp_count + item.fn_count) / item.count,
                item.count,
                item.feature,
                item.slice_value,
            ),
        )
        worst_slice_error_rate = (worst_slice.fp_count + worst_slice.fn_count) / worst_slice.count
        observations.append(
            f"Highest subgroup validation error rate observed in "
            f"{worst_slice.feature}='{worst_slice.slice_value}' "
            f"({worst_slice_error_rate:.1%}, count={worst_slice.count}, "
            f"FP={worst_slice.fp_count}, FN={worst_slice.fn_count})."
        )

    hypotheses: list[str] = []
    if (
        recommended_threshold is not None
        and abs(recommended_threshold - threshold_used) > _UNIT_INTERVAL_EPS
    ):
        hypotheses.append(
            f"Hypothesis: Adjusting the validation decision threshold toward "
            f"{recommended_threshold:.4g} may improve '{objective.metric}' while satisfying "
            "the configured constraints."
        )

    if ece is not None and ece >= 0.05:
        hypotheses.append(
            f"Hypothesis: Validation ECE ({ece:.4f}) indicates calibration drift; fitting "
            "a post-hoc calibrator strictly on training or cross-validation folds may improve "
            "probability reliability."
        )

    if (
        worst_slice is not None
        and (worst_slice.fp_count + worst_slice.fn_count) > 0
        and worst_slice_error_rate > overall_error_rate
    ):
        hypotheses.append(
            f"Hypothesis: Errors appear elevated in {worst_slice.feature}="
            f"'{worst_slice.slice_value}' ({worst_slice_error_rate:.1%} vs overall "
            f"{overall_error_rate:.1%}); inspecting training-fold representation or feature "
            "interactions for this slice may reduce errors."
        )

    if fp > fn and fp > 0:
        hypotheses.append(
            f"Hypothesis: False positives ({fp}) exceed false negatives ({fn}) at "
            f"threshold={threshold_used:.4g}; a higher decision threshold or stronger "
            "regularization may reduce false alarms."
        )
    elif fn > fp and fn > 0:
        hypotheses.append(
            f"Hypothesis: False negatives ({fn}) exceed false positives ({fp}) at "
            f"threshold={threshold_used:.4g}; a lower decision threshold or class weighting "
            "may improve sensitivity."
        )

    if not hypotheses:
        hypotheses.append(
            "Hypothesis: Low observed validation error on this split may reflect limited "
            "sample size; cross-validated evaluation on training folds could quantify "
            "performance variance."
        )

    return observations, hypotheses


def tune_validation_threshold(
    y_val_bin: Sequence[int],
    y_val_prob: Sequence[float],
    *,
    objective: ObjectiveConfig,
    positive_class: str,
) -> tuple[float, float | None, EvaluationReport, list[ThresholdPoint]]:
    """Sweep decision thresholds strictly on validation predictions and enforce constraints."""
    if not isinstance(objective, ObjectiveConfig):
        raise TrainingError("objective must be a validated ObjectiveConfig.")
    _validate_non_empty_str(positive_class, "positive_class")

    base_threshold = float(objective.threshold)
    candidate_thresholds = sorted({*_THRESHOLD_GRID, base_threshold})
    # Benchmark constraints (latency/size/memory) are threshold-invariant and evaluated later.
    validation_constraints = [
        spec for spec in objective.constraints if spec.evaluation_split == "validation"
    ]

    sweep_points: list[ThresholdPoint] = []
    reports_by_threshold: dict[float, EvaluationReport] = {}
    feasible_candidates: list[tuple[float, float, EvaluationReport]] = []

    for threshold in candidate_thresholds:
        report = compute_binary_metrics(
            y_val_bin,
            y_val_prob,
            split="validation",
            positive_class=positive_class,
            threshold=threshold,
        )
        constraint_evals = evaluate_constraints(report, validation_constraints)
        feasible = all(item.passed for item in constraint_evals)

        reports_by_threshold[threshold] = report
        sweep_points.append(
            ThresholdPoint(
                threshold=threshold,
                accuracy=report.metrics["accuracy"].value,
                precision=report.metrics["precision"].value,
                recall=report.metrics["recall"].value,
                f1=report.metrics["f1"].value,
                predicted_positives=(report.confusion_matrix["tp"] + report.confusion_matrix["fp"]),
                feasible=feasible,
            )
        )

        primary_mv = report.metrics.get(objective.metric)
        if (
            feasible
            and primary_mv is not None
            and primary_mv.value is not None
            and math.isfinite(primary_mv.value)
        ):
            feasible_candidates.append((threshold, primary_mv.value, report))

    if not feasible_candidates:
        return base_threshold, None, reports_by_threshold[base_threshold], sweep_points

    def _sort_key(item: tuple[float, float, EvaluationReport]) -> tuple[float, float, float]:
        threshold, metric_val, _ = item
        metric_key = -metric_val if objective.direction == "maximize" else metric_val
        distance_key = round(abs(threshold - base_threshold), 12)
        return (metric_key, distance_key, threshold)

    best_threshold, _, best_report = min(feasible_candidates, key=_sort_key)
    return best_threshold, best_threshold, best_report, sweep_points


def build_validation_diagnostics(
    pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    experiment_id: str,
    model_family: str,
    objective: ObjectiveConfig,
    positive_class: str,
    threshold_used: float,
    seed: int = 42,
    n_jobs: int = 1,
) -> EvaluationDiagnosticsReport:
    """Compute validation-only calibration, threshold, importance, and error diagnostics."""
    _validate_non_empty_str(experiment_id, "experiment_id")
    _validate_non_empty_str(model_family, "model_family")
    _validate_non_empty_str(positive_class, "positive_class")
    if not isinstance(objective, ObjectiveConfig):
        raise TrainingError("objective must be a validated ObjectiveConfig.")
    resolved_threshold = _validate_threshold_value(threshold_used, "threshold_used")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TrainingError(f"seed must be an integer; got {seed!r}.")
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs < 1:
        raise TrainingError(f"n_jobs must be an integer >= 1; got {n_jobs!r}.")
    if not isinstance(X_val, pd.DataFrame):
        raise TrainingError(f"X_val must be a pandas DataFrame; got {type(X_val).__name__}.")
    if len(X_val) == 0 or X_val.shape[1] == 0:
        raise TrainingError("X_val must contain at least one row and one feature column.")

    y_val_bin = _prepare_validation_target(y_val, expected_rows=len(X_val))
    y_prob = predict_positive_probabilities(pipeline, X_val)
    y_true_arr = np.asarray(y_val_bin, dtype="int64")
    y_prob_arr = np.asarray(y_prob, dtype="float64")

    report_at_used = compute_binary_metrics(
        y_val_bin,
        y_prob,
        split="validation",
        positive_class=positive_class,
        threshold=resolved_threshold,
    )
    confusion_matrix = dict(report_at_used.confusion_matrix)

    brier_score, ece, log_loss_val, calibration_bins = _compute_calibration_summary(
        y_true_arr,
        y_prob_arr,
    )
    n_pos = int(np.sum(y_true_arr == 1))
    n_neg = int(np.sum(y_true_arr == 0))
    has_both_classes = n_pos > 0 and n_neg > 0

    roc_curve, pr_curve = _compute_curves(
        y_true_arr,
        y_prob_arr,
        has_both_classes=has_both_classes,
    )

    _, recommended_threshold, _, threshold_sweep = tune_validation_threshold(
        y_val_bin,
        y_prob,
        objective=objective,
        positive_class=positive_class,
    )

    feature_importances = _compute_feature_importances(
        pipeline,
        X_val,
        y_true_arr,
        has_both_classes=has_both_classes,
        seed=seed,
        n_jobs=n_jobs,
    )
    subgroup_metrics = _compute_subgroup_metrics(
        X_val,
        y_true_arr,
        y_prob_arr,
        positive_class=positive_class,
        threshold_used=resolved_threshold,
    )
    error_patterns = _compute_error_patterns(
        X_val,
        y_true_arr,
        y_prob_arr,
        threshold_used=resolved_threshold,
    )

    observations, hypotheses = _build_observations_and_hypotheses(
        n_val=len(y_val_bin),
        model_family=model_family,
        objective=objective,
        threshold_used=resolved_threshold,
        recommended_threshold=recommended_threshold,
        confusion_matrix=confusion_matrix,
        brier_score=brier_score,
        ece=ece,
        log_loss_val=log_loss_val,
        feature_importances=feature_importances,
        subgroup_metrics=subgroup_metrics,
    )

    return EvaluationDiagnosticsReport(
        experiment_id=experiment_id,
        model_family=model_family,
        split="validation",
        positive_class=positive_class,
        threshold_used=resolved_threshold,
        recommended_validation_threshold=recommended_threshold,
        confusion_matrix=confusion_matrix,
        brier_score=brier_score,
        ece=ece,
        log_loss=log_loss_val,
        threshold_sweep=threshold_sweep,
        calibration_bins=calibration_bins,
        roc_curve=roc_curve,
        pr_curve=pr_curve,
        feature_importances=feature_importances,
        subgroup_metrics=subgroup_metrics,
        error_patterns=error_patterns,
        observations=observations,
        hypotheses=hypotheses,
        limitations=list(DIAGNOSTIC_LIMITATIONS),
    )
