"""Unit tests for Phase 5 evaluation diagnostics domain schemas and tune_threshold config."""

import math

import pytest
from pydantic import ValidationError

from neuroforge.domain import (
    DIAGNOSTIC_LIMITATIONS,
    CalibrationBin,
    ConfigValidationError,
    CurvePoint,
    EvaluationDiagnosticsReport,
    FeatureErrorPattern,
    FeatureImportanceEntry,
    ObjectiveConfig,
    SubgroupSliceMetric,
    ThresholdPoint,
    load_run_config_from_yaml,
)
from neuroforge.domain.experiment import RECORD_SCHEMA_VERSION


def _sample_diagnostics_report() -> EvaluationDiagnosticsReport:
    return EvaluationDiagnosticsReport(
        experiment_id="exp_001",
        model_family="logistic_regression",
        positive_class="yes",
        threshold_used=0.5,
        recommended_validation_threshold=0.45,
        confusion_matrix={"tn": 12, "fp": 3, "fn": 2, "tp": 13},
        brier_score=0.14,
        ece=0.06,
        log_loss=0.42,
        threshold_sweep=[
            ThresholdPoint(
                threshold=0.45,
                accuracy=0.84,
                precision=0.81,
                recall=0.87,
                f1=0.84,
                predicted_positives=16,
                feasible=True,
            ),
            ThresholdPoint(
                threshold=0.5,
                accuracy=0.83,
                precision=0.8125,
                recall=0.8667,
                f1=0.8387,
                predicted_positives=16,
                feasible=True,
            ),
        ],
        calibration_bins=[
            CalibrationBin(
                bin_lower=0.0,
                bin_upper=0.1,
                count=0,
                mean_predicted_prob=None,
                observed_positive_rate=None,
            ),
            CalibrationBin(
                bin_lower=0.9,
                bin_upper=1.0,
                count=5,
                mean_predicted_prob=0.94,
                observed_positive_rate=1.0,
            ),
        ],
        roc_curve=[
            CurvePoint(x=0.0, y=0.0, threshold=1.000001),
            CurvePoint(x=1.0, y=1.0, threshold=0.0),
        ],
        pr_curve=[
            CurvePoint(x=1.0, y=0.5, threshold=0.0),
            CurvePoint(x=0.0, y=1.0, threshold=1.000001),
        ],
        feature_importances=[
            FeatureImportanceEntry(
                feature="score",
                importance_mean=0.18,
                importance_std=0.03,
                method="permutation_roc_auc",
            )
        ],
        subgroup_metrics=[
            SubgroupSliceMetric(
                feature="region",
                slice_value="north",
                count=10,
                positive_rate=0.5,
                accuracy=0.8,
                precision=0.8,
                recall=0.8,
                f1=0.8,
                fp_count=1,
                fn_count=1,
            )
        ],
        error_patterns=[
            FeatureErrorPattern(
                feature="score",
                feature_type="numeric",
                summary="Mean on error rows=48.5 vs correct rows=62.1.",
            )
        ],
        observations=["Evaluated 30 validation rows at threshold=0.5."],
        hypotheses=["Hypothesis: Lowering threshold to 0.45 may improve validation recall."],
    )


def test_evaluation_diagnostics_report_defaults_and_round_trip() -> None:
    report = _sample_diagnostics_report()
    assert report.schema_version == RECORD_SCHEMA_VERSION
    assert report.split == "validation"
    assert report.limitations == list(DIAGNOSTIC_LIMITATIONS)

    payload = report.model_dump_json()
    restored = EvaluationDiagnosticsReport.model_validate_json(payload)
    assert restored == report


def test_diagnostic_limitations_cover_core_caveats() -> None:
    assert len(DIAGNOSTIC_LIMITATIONS) >= 3
    joined = " ".join(DIAGNOSTIC_LIMITATIONS).lower()
    assert "validation" in joined
    assert "d-017" in joined
    assert "correlated" in joined
    assert "causal" in joined


def test_threshold_point_validation_and_undefined_metrics() -> None:
    point = ThresholdPoint(
        threshold=0.95,
        accuracy=0.5,
        precision=None,
        recall=0.0,
        f1=None,
        predicted_positives=0,
        feasible=False,
    )
    assert point.precision is None
    assert point.f1 is None

    with pytest.raises(ValidationError):
        ThresholdPoint(threshold=-0.01, predicted_positives=0, feasible=True)
    with pytest.raises(ValidationError):
        ThresholdPoint(threshold=1.01, predicted_positives=0, feasible=True)
    with pytest.raises(ValidationError):
        ThresholdPoint(threshold=0.5, predicted_positives=-1, feasible=True)
    with pytest.raises(ValidationError):
        ThresholdPoint(threshold=0.5, predicted_positives=1, feasible=True, extra_field=1)  # type: ignore[call-arg]


@pytest.mark.parametrize("field_name", ["threshold", "accuracy", "precision", "recall", "f1"])
@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_threshold_point_rejects_non_finite_values(field_name: str, bad_value: float) -> None:
    kwargs: dict[str, object] = {
        "threshold": 0.5,
        "predicted_positives": 1,
        "feasible": True,
    }
    kwargs[field_name] = bad_value
    if field_name == "threshold":
        with pytest.raises(ValidationError):
            ThresholdPoint(**kwargs)  # type: ignore[arg-type]
    else:
        with pytest.raises(ValidationError, match="finite"):
            ThresholdPoint(**kwargs)  # type: ignore[arg-type]


def test_calibration_bin_validation_and_finite_checks() -> None:
    empty_bin = CalibrationBin(
        bin_lower=0.2,
        bin_upper=0.3,
        count=0,
        mean_predicted_prob=None,
        observed_positive_rate=None,
    )
    assert empty_bin.mean_predicted_prob is None
    assert empty_bin.observed_positive_rate is None

    with pytest.raises(ValidationError):
        CalibrationBin(bin_lower=-0.1, bin_upper=0.1, count=0)
    with pytest.raises(ValidationError):
        CalibrationBin(bin_lower=0.0, bin_upper=1.1, count=0)
    with pytest.raises(ValidationError):
        CalibrationBin(bin_lower=0.0, bin_upper=0.1, count=-1)
    with pytest.raises(ValidationError):
        CalibrationBin(bin_lower=0.0, bin_upper=0.1, count=1, unexpected=0.5)  # type: ignore[call-arg]


@pytest.mark.parametrize("field_name", ["mean_predicted_prob", "observed_positive_rate"])
@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_calibration_bin_rejects_non_finite_values(field_name: str, bad_value: float) -> None:
    kwargs: dict[str, object] = {"bin_lower": 0.0, "bin_upper": 0.1, "count": 1}
    kwargs[field_name] = bad_value
    with pytest.raises(ValidationError, match="finite"):
        CalibrationBin(**kwargs)  # type: ignore[arg-type]


def test_curve_point_validation_and_finite_checks() -> None:
    capped = CurvePoint(x=0.0, y=1.0, threshold=1.0 + 1e-6)
    assert capped.threshold > 1.0

    with pytest.raises(ValidationError):
        CurvePoint(x=-0.01, y=0.5, threshold=0.5)
    with pytest.raises(ValidationError):
        CurvePoint(x=0.5, y=1.01, threshold=0.5)
    with pytest.raises(ValidationError):
        CurvePoint(x=0.5, y=0.5, threshold=0.5, z=0.1)  # type: ignore[call-arg]


@pytest.mark.parametrize("field_name", ["x", "y", "threshold"])
@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_curve_point_rejects_non_finite_values(field_name: str, bad_value: float) -> None:
    kwargs = {"x": 0.2, "y": 0.8, "threshold": 0.5}
    kwargs[field_name] = bad_value
    if field_name == "threshold":
        with pytest.raises(ValidationError, match="finite"):
            CurvePoint(**kwargs)
    else:
        with pytest.raises(ValidationError):
            CurvePoint(**kwargs)


def test_feature_importance_subgroup_and_error_pattern_validation() -> None:
    with pytest.raises(ValidationError):
        FeatureImportanceEntry(
            feature="x",
            importance_mean=math.nan,
            importance_std=0.1,
            method="permutation_roc_auc",
        )
    with pytest.raises(ValidationError):
        FeatureImportanceEntry(
            feature="x",
            importance_mean=0.1,
            importance_std=-0.01,
            method="permutation_roc_auc",
        )
    with pytest.raises(ValidationError):
        SubgroupSliceMetric(
            feature="region",
            slice_value="",
            count=5,
            positive_rate=0.5,
            fp_count=0,
            fn_count=0,
        )
    with pytest.raises(ValidationError):
        FeatureErrorPattern(
            feature="region",
            feature_type="other",  # type: ignore[arg-type]
            summary="invalid",
        )


def test_evaluation_diagnostics_report_rejects_invalid_split_schema_and_non_finite() -> None:
    base = _sample_diagnostics_report().model_dump()

    with pytest.raises(ValidationError, match="schema_version"):
        EvaluationDiagnosticsReport.model_validate({**base, "schema_version": "2.0"})

    with pytest.raises(ValidationError):
        EvaluationDiagnosticsReport.model_validate({**base, "split": "test"})

    with pytest.raises(ValidationError, match="confusion_matrix"):
        EvaluationDiagnosticsReport.model_validate(
            {**base, "confusion_matrix": {"tn": 1, "fp": 1, "fn": 1}}
        )

    with pytest.raises(ValidationError):
        EvaluationDiagnosticsReport.model_validate({**base, "extra_key": 123})

    for field_name in ("brier_score", "ece", "log_loss", "recommended_validation_threshold"):
        for bad_value in (math.nan, math.inf, -math.inf):
            with pytest.raises(ValidationError):
                EvaluationDiagnosticsReport.model_validate({**base, field_name: bad_value})


def test_objective_config_tune_threshold_validation() -> None:
    default_obj = ObjectiveConfig(metric="f1")
    assert default_obj.tune_threshold is False

    enabled_obj = ObjectiveConfig(metric="f1", tune_threshold=True)
    assert enabled_obj.tune_threshold is True

    for invalid_flag in ("true", 1, 0, None):
        with pytest.raises(ValidationError):
            ObjectiveConfig(metric="f1", tune_threshold=invalid_flag)  # type: ignore[arg-type]

    yaml_text = """
schema_version: "1.0"
dataset:
  path: "data/churn.csv"
  target: "churn"
  positive_class: "yes"
split:
  strategy: "stratified_random"
  acknowledge_iid: true
objective:
  metric: "f1"
  direction: "maximize"
  threshold: 0.5
  tune_threshold: true
"""
    cfg = load_run_config_from_yaml(yaml_text)
    assert cfg.objective.tune_threshold is True

    with pytest.raises(ConfigValidationError):
        load_run_config_from_yaml(
            yaml_text.replace("tune_threshold: true", 'tune_threshold: "yes"')
        )
