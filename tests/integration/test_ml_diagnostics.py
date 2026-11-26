"""Integration tests for Phase 5 validation diagnostics and threshold tuning."""

import inspect
import json
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from neuroforge.domain import (
    DIAGNOSTIC_LIMITATIONS,
    SUPPORTED_MODEL_FAMILIES,
    ConstraintSpec,
    EvaluationDiagnosticsReport,
    ObjectiveConfig,
)
from neuroforge.ml import (
    build_validation_diagnostics,
    train_baseline_model,
    tune_validation_threshold,
)


def _make_diagnostics_dataset(
    n_rows: int = 160, *, seed: int = 11
) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    region = rng.choice(["north", "south", "east"], size=n_rows)
    long_category_name = "ultra_long_category_label_" + ("x" * 60)
    tier = rng.choice(["basic", "pro", long_category_name], size=n_rows)
    is_vip = rng.choice([True, False], size=n_rows)
    nullable_flag = pd.Series(rng.choice([True, False], size=n_rows), dtype="boolean")
    score = rng.normal(loc=50.0, scale=12.0, size=n_rows)
    tenure = pd.Series(rng.integers(1, 36, size=n_rows), dtype="Int64")

    # High-cardinality sentinel feature (> 12 unique values) that must never dump raw row IDs.
    row_token = pd.Series([f"RAW_SENTINEL_ROW_{i:04d}" for i in range(n_rows)], dtype="string")

    score[2] = np.nan
    tenure.iloc[4] = pd.NA
    nullable_flag.iloc[5] = pd.NA

    region_series = pd.Series(region, dtype="object")
    region_series.iloc[3] = None

    tier_cat = pd.Categorical(tier)

    logit = (
        0.10 * (np.nan_to_num(score, nan=50.0) - 50.0)
        + 0.7 * is_vip.astype(float)
        + 0.6 * (region == "north").astype(float)
        - 0.4 * (region == "east").astype(float)
        + rng.normal(0.0, 0.35, size=n_rows)
    )
    y = pd.Series((logit > np.median(logit)).astype(int), name="target")

    X = pd.DataFrame(
        {
            "score": score,
            "tenure": tenure,
            "is_vip": is_vip,
            "nullable_flag": nullable_flag,
            "region": region_series,
            "tier": tier_cat,
            "row_token": row_token,
        }
    )
    return X, y


def test_tune_validation_threshold_selects_feasible_optimum_and_tie_breaks() -> None:
    # At 0.50: pred [1,1,1,0,0,0] -> TP=2, FP=1, FN=1 -> prec=2/3, rec=2/3, f1=2/3
    # At 0.35: pred [1,1,1,1,0,0] -> TP=3, FP=1, FN=0 -> prec=0.75, rec=1.0, f1=6/7
    y_val_bin = [1, 1, 0, 1, 0, 0]
    y_val_prob = [0.90, 0.70, 0.60, 0.40, 0.25, 0.10]

    objective = ObjectiveConfig(
        metric="recall",
        direction="maximize",
        threshold=0.5,
        tune_threshold=True,
        constraints=[
            ConstraintSpec(
                metric="precision",
                operator=">=",
                threshold=0.75,
                evaluation_split="validation",
            )
        ],
    )

    selected_thr, recommended_thr, selected_report, sweep = tune_validation_threshold(
        y_val_bin,
        y_val_prob,
        objective=objective,
        positive_class="yes",
    )

    assert len(sweep) == 19
    assert [point.threshold for point in sweep] == sorted(point.threshold for point in sweep)
    # Thresholds <= 0.40 satisfy precision >= 0.75 and give recall=1.0; closest to 0.5 is 0.40.
    assert recommended_thr == pytest.approx(0.4)
    assert selected_thr == pytest.approx(0.4)
    assert selected_report.threshold == pytest.approx(0.4)
    assert selected_report.metrics["precision"].value == pytest.approx(0.75)
    assert selected_report.metrics["recall"].value == pytest.approx(1.0)

    # Equidistant tie-break: 0.50 and 0.60 both achieve max accuracy=0.75 around 0.55 (acc=0.50);
    # tie must break deterministically toward smaller threshold (0.50) despite float repr.
    tie_objective = ObjectiveConfig(
        metric="accuracy",
        direction="maximize",
        threshold=0.55,
        tune_threshold=True,
    )
    sel_tie, rec_tie, tie_report, tie_sweep = tune_validation_threshold(
        [1, 1, 0, 0],
        [0.9, 0.52, 0.58, 0.1],
        objective=tie_objective,
        positive_class="yes",
    )
    assert len(tie_sweep) == 19
    assert rec_tie == pytest.approx(0.5)
    assert sel_tie == pytest.approx(0.5)
    assert tie_report.metrics["accuracy"].value == pytest.approx(0.75)

    # Custom threshold not on 0.05 grid (e.g. 0.33) is evaluated in sorted sweep.
    custom_objective = ObjectiveConfig(
        metric="accuracy",
        direction="minimize",
        threshold=0.33,
        tune_threshold=True,
    )
    sel_min, rec_min, min_report, custom_sweep = tune_validation_threshold(
        y_val_bin,
        y_val_prob,
        objective=custom_objective,
        positive_class="yes",
    )
    assert len(custom_sweep) == 20
    assert any(math.isclose(point.threshold, 0.33, abs_tol=1e-12) for point in custom_sweep)
    assert rec_min is not None
    assert sel_min == pytest.approx(rec_min)
    assert min_report.metrics["accuracy"].value is not None


def test_tune_validation_threshold_returns_none_without_relaxing_constraints() -> None:
    y_val_bin = [1, 0, 1, 0, 1, 0]
    y_val_prob = [0.6, 0.7, 0.55, 0.65, 0.4, 0.3]

    objective = ObjectiveConfig(
        metric="f1",
        direction="maximize",
        threshold=0.42,
        tune_threshold=True,
        constraints=[
            ConstraintSpec(
                metric="precision",
                operator=">=",
                threshold=0.95,
                evaluation_split="validation",
            ),
            ConstraintSpec(
                metric="recall",
                operator=">=",
                threshold=0.95,
                evaluation_split="validation",
            ),
        ],
    )

    selected_thr, recommended_thr, selected_report, sweep = tune_validation_threshold(
        y_val_bin,
        y_val_prob,
        objective=objective,
        positive_class="yes",
    )

    assert recommended_thr is None
    assert selected_thr == pytest.approx(0.42)
    assert selected_report.threshold == pytest.approx(0.42)
    assert all(not point.feasible for point in sweep)


def test_build_validation_diagnostics_signature_has_no_test_arguments() -> None:
    params = set(inspect.signature(build_validation_diagnostics).parameters)
    assert "X_test" not in params
    assert "y_test" not in params


@pytest.mark.parametrize("model_family", SUPPORTED_MODEL_FAMILIES)
def test_build_validation_diagnostics_across_all_models(model_family: str) -> None:
    X, y = _make_diagnostics_dataset(n_rows=180, seed=19)
    X_train, y_train = X.iloc[:100].copy(), y.iloc[:100].copy()
    X_val, y_val = X.iloc[100:].copy(), y.iloc[100:].copy()

    trained = train_baseline_model(model_family, X_train, y_train, seed=42, n_jobs=2)
    objective = ObjectiveConfig(
        metric="f1", direction="maximize", threshold=0.5, tune_threshold=True
    )

    report = build_validation_diagnostics(
        trained.pipeline,
        X_val,
        y_val,
        experiment_id=f"exp_{model_family}",
        model_family=model_family,
        objective=objective,
        positive_class="yes",
        threshold_used=0.5,
        seed=42,
        n_jobs=1,
    )

    assert isinstance(report, EvaluationDiagnosticsReport)
    assert report.split == "validation"
    assert report.model_family == model_family
    assert report.threshold_used == pytest.approx(0.5)
    assert sum(report.confusion_matrix.values()) == len(X_val)

    assert report.brier_score is not None and math.isfinite(report.brier_score)
    assert 0.0 <= report.brier_score <= 1.0
    assert report.ece is not None and math.isfinite(report.ece)
    assert 0.0 <= report.ece <= 1.0
    assert report.log_loss is not None and math.isfinite(report.log_loss)
    assert report.log_loss >= 0.0

    assert len(report.calibration_bins) == 10
    assert sum(bin_item.count for bin_item in report.calibration_bins) == len(X_val)
    for idx, bin_item in enumerate(report.calibration_bins):
        assert bin_item.bin_lower == pytest.approx(idx * 0.1)
        assert bin_item.bin_upper == pytest.approx((idx + 1) * 0.1)
        if bin_item.count == 0:
            assert bin_item.mean_predicted_prob is None
            assert bin_item.observed_positive_rate is None

    assert len(report.roc_curve) >= 2
    assert len(report.roc_curve) <= 60
    assert len(report.pr_curve) >= 2
    assert len(report.pr_curve) <= 60
    assert all(math.isfinite(pt.threshold) for pt in report.roc_curve + report.pr_curve)

    assert len(report.threshold_sweep) == 19
    assert report.recommended_validation_threshold is not None

    # Permutation importance across all original feature columns, sorted descending by abs(mean).
    assert {entry.feature for entry in report.feature_importances} == set(X_val.columns)
    assert all(entry.method == "permutation_roc_auc" for entry in report.feature_importances)
    abs_means = [abs(entry.importance_mean) for entry in report.feature_importances]
    assert abs_means == sorted(abs_means, reverse=True)

    # Subgroup slices: categorical/boolean columns (2..12 unique values, count >= 5, keys <= 64).
    assert report.subgroup_metrics
    slice_features = {item.feature for item in report.subgroup_metrics}
    assert "score" not in slice_features
    assert "tenure" not in slice_features
    assert "row_token" not in slice_features
    assert {"region", "tier", "is_vip"}.issubset(slice_features)
    assert all(item.count >= 5 for item in report.subgroup_metrics)
    assert all(len(item.slice_value) <= 64 for item in report.subgroup_metrics)

    # Error patterns cover every original column.
    assert [pattern.feature for pattern in report.error_patterns] == list(X_val.columns)
    patterns_by_col = {pattern.feature: pattern for pattern in report.error_patterns}
    assert patterns_by_col["score"].feature_type == "numeric"
    assert patterns_by_col["score"].group_count == 0
    assert patterns_by_col["region"].feature_type == "categorical"
    assert patterns_by_col["region"].group_count >= 1
    assert patterns_by_col["is_vip"].feature_type == "boolean"
    assert patterns_by_col["row_token"].group_count == 0
    assert all(
        len(pattern.highest_error_group) <= 64
        for pattern in report.error_patterns
        if pattern.highest_error_group is not None
    )

    # Epistemic separation and zero raw row exposure.
    assert report.observations
    assert report.hypotheses
    assert all(item.startswith("Hypothesis: ") for item in report.hypotheses)
    assert not any(item.startswith("Hypothesis: ") for item in report.observations)
    assert report.limitations == list(DIAGNOSTIC_LIMITATIONS)

    serialized = report.model_dump_json()
    json.loads(serialized, parse_constant=lambda val: (_ for _ in ()).throw(ValueError(val)))
    assert "RAW_SENTINEL_ROW_" not in serialized


def test_build_validation_diagnostics_downsamples_large_curves_to_60_points() -> None:
    rng = np.random.default_rng(77)
    n_train, n_val = 120, 300
    X_train = pd.DataFrame({"x1": rng.normal(size=n_train), "x2": rng.uniform(-1, 1, size=n_train)})
    y_train = pd.Series(
        (X_train["x1"] + 0.5 * X_train["x2"] + rng.normal(0.0, 0.9, size=n_train) > 0.0).astype(int)
    )
    X_val = pd.DataFrame({"x1": rng.normal(size=n_val), "x2": rng.uniform(-1, 1, size=n_val)})
    y_val = pd.Series(
        (X_val["x1"] + 0.5 * X_val["x2"] + rng.normal(0.0, 0.9, size=n_val) > 0.0).astype(int)
    )

    trained = train_baseline_model("logistic_regression", X_train, y_train, seed=42, n_jobs=1)
    report = build_validation_diagnostics(
        trained.pipeline,
        X_val,
        y_val,
        experiment_id="exp_curve",
        model_family="logistic_regression",
        objective=ObjectiveConfig(metric="f1"),
        positive_class="1",
        threshold_used=0.5,
        seed=42,
        n_jobs=1,
    )

    assert len(report.roc_curve) == 60
    assert len(report.pr_curve) == 60
    assert report.roc_curve[0].x == pytest.approx(0.0)
    assert report.roc_curve[-1].x == pytest.approx(1.0)
    assert report.roc_curve[-1].y == pytest.approx(1.0)


def test_build_validation_diagnostics_single_class_y_val_edge_case() -> None:
    X, y = _make_diagnostics_dataset(n_rows=140, seed=31)
    X_train, y_train = X.iloc[:90].copy(), y.iloc[:90].copy()
    X_val = X.iloc[90:].copy()
    y_val_all_zero = pd.Series(np.zeros(len(X_val), dtype=int), index=X_val.index, name="target")

    trained = train_baseline_model("logistic_regression", X_train, y_train, seed=42, n_jobs=1)
    objective = ObjectiveConfig(metric="recall", direction="maximize", threshold=0.5)

    report = build_validation_diagnostics(
        trained.pipeline,
        X_val,
        y_val_all_zero,
        experiment_id="exp_single_class",
        model_family="logistic_regression",
        objective=objective,
        positive_class="yes",
        threshold_used=0.5,
        seed=42,
        n_jobs=1,
    )

    assert report.roc_curve == []
    assert report.pr_curve == []
    assert report.brier_score is not None and math.isfinite(report.brier_score)
    assert report.ece is not None and math.isfinite(report.ece)
    assert report.log_loss is not None and math.isfinite(report.log_loss)
    assert all(entry.method == "permutation_accuracy" for entry in report.feature_importances)
    assert {entry.feature for entry in report.feature_importances} == set(X_val.columns)

    # Recall and F1 are undefined when actual positives == 0; never fabricated as 0.0.
    assert report.recommended_validation_threshold is None
    assert all(point.recall is None and point.f1 is None for point in report.threshold_sweep)
    assert report.subgroup_metrics
    assert all(
        slice_item.recall is None and slice_item.f1 is None
        for slice_item in report.subgroup_metrics
    )


def test_threshold_tuning_ignores_operational_benchmark_constraints() -> None:
    """Validation threshold sweeps must ignore threshold-invariant benchmark constraints."""
    from neuroforge.domain.config import ConstraintSpec
    from neuroforge.ml.diagnostics import tune_validation_threshold

    y_val_bin = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    y_val_prob = [0.05, 0.12, 0.22, 0.35, 0.78, 0.18, 0.42, 0.61, 0.85, 0.92]
    objective = ObjectiveConfig(
        metric="recall",
        direction="maximize",
        threshold=0.5,
        tune_threshold=True,
        constraints=[
            ConstraintSpec(
                metric="precision",
                operator=">=",
                threshold=0.75,
                evaluation_split="validation",
            ),
            ConstraintSpec(
                metric="p95_inference_latency_ms",
                operator="<=",
                threshold=50.0,
                evaluation_split="benchmark",
            ),
        ],
    )
    selected_t, rec_t, best_rep, sweep = tune_validation_threshold(
        y_val_bin,
        y_val_prob,
        objective=objective,
        positive_class="yes",
    )
    assert rec_t is not None
    assert any(pt.feasible for pt in sweep)
    assert selected_t <= 0.45
    assert best_rep.metrics["recall"].value is not None
    assert best_rep.metrics["recall"].value >= 0.8


def test_diagnostics_permutation_importance_uses_threading_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Diagnostics with n_jobs > 1 must use joblib threading instead of spawning loky pools."""
    from joblib.parallel import get_active_backend

    from neuroforge.ml import diagnostics as diag_mod

    X, y = _make_diagnostics_dataset(n_rows=120, seed=42)
    X_train, X_val = X.iloc[:80].reset_index(drop=True), X.iloc[80:].reset_index(drop=True)
    y_train, y_val = y.iloc[:80].reset_index(drop=True), y.iloc[80:].reset_index(drop=True)
    trained = train_baseline_model("logistic_regression", X_train, y_train, seed=42, n_jobs=1)
    objective = ObjectiveConfig(metric="recall", direction="maximize", threshold=0.5)

    observed_backends: list[str] = []
    real_perm = diag_mod.permutation_importance

    def _spy_permutation_importance(*args: Any, **kwargs: Any) -> Any:
        backend, _ = get_active_backend()
        observed_backends.append(type(backend).__name__)
        return real_perm(*args, **kwargs)

    monkeypatch.setattr(diag_mod, "permutation_importance", _spy_permutation_importance)

    report = build_validation_diagnostics(
        trained.pipeline,
        X_val,
        y_val,
        experiment_id="exp_threading_check",
        model_family="logistic_regression",
        objective=objective,
        positive_class="yes",
        threshold_used=0.5,
        seed=42,
        n_jobs=2,
    )
    assert observed_backends == ["ThreadingBackend"]
    assert report.feature_importances
