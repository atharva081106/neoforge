"""Pure domain schemas for Phase 5 evaluation, calibration, and failure diagnostics."""

import math
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

from neuroforge.domain.experiment import CONFUSION_MATRIX_KEYS, RECORD_SCHEMA_VERSION

DIAGNOSTIC_LIMITATIONS: Final[tuple[str, ...]] = (
    "Diagnostics and threshold sweeps are computed strictly on the validation split (D-017); "
    "small validation splits yield high variance in subgroup and calibration estimates.",
    "Permutation feature importance measures marginal validation drop under feature shuffling "
    "and can underestimate importance when features are strongly correlated.",
    "Error patterns and subgroup slices are observational correlations, not causal proof.",
)


def _check_optional_finite(value: float | None, name: str) -> float | None:
    if value is not None and not math.isfinite(value):
        raise ValueError(f"{name} must be finite when not None.")
    return value


class ThresholdPoint(BaseModel):
    """Measured validation metrics at a single decision threshold."""

    model_config = ConfigDict(extra="forbid")

    threshold: float = Field(ge=0.0, le=1.0)
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    predicted_positives: int = Field(ge=0)
    feasible: bool

    @field_validator("threshold", "accuracy", "precision", "recall", "f1")
    @classmethod
    def _validate_finite(cls, value: float | None) -> float | None:
        return _check_optional_finite(value, "ThresholdPoint value")


class CalibrationBin(BaseModel):
    """Single probability calibration bin summary."""

    model_config = ConfigDict(extra="forbid")

    bin_lower: float = Field(ge=0.0, le=1.0)
    bin_upper: float = Field(ge=0.0, le=1.0)
    count: int = Field(ge=0)
    mean_predicted_prob: float | None = None
    observed_positive_rate: float | None = None

    @field_validator("mean_predicted_prob", "observed_positive_rate")
    @classmethod
    def _validate_finite(cls, value: float | None) -> float | None:
        return _check_optional_finite(value, "CalibrationBin value")


class CurvePoint(BaseModel):
    """Point on a ROC or Precision-Recall curve."""

    model_config = ConfigDict(extra="forbid")

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    threshold: float

    @field_validator("x", "y", "threshold")
    @classmethod
    def _validate_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("CurvePoint coordinates must be finite.")
        return value


class FeatureImportanceEntry(BaseModel):
    """Validation permutation feature importance estimate."""

    model_config = ConfigDict(extra="forbid")

    feature: str = Field(min_length=1)
    importance_mean: float
    importance_std: float = Field(ge=0.0)
    method: str = Field(min_length=1)

    @field_validator("importance_mean", "importance_std")
    @classmethod
    def _validate_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("FeatureImportanceEntry metrics must be finite.")
        return value


class SubgroupSliceMetric(BaseModel):
    """Aggregate predictive metrics for a single feature subgroup slice (no raw rows)."""

    model_config = ConfigDict(extra="forbid")

    feature: str = Field(min_length=1)
    slice_value: str = Field(min_length=1)
    count: int = Field(ge=1)
    positive_rate: float = Field(ge=0.0, le=1.0)
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    fp_count: int = Field(ge=0)
    fn_count: int = Field(ge=0)


class FeatureErrorPattern(BaseModel):
    """Aggregate FP/FN error summary for one feature."""

    model_config = ConfigDict(extra="forbid")

    feature: str = Field(min_length=1)
    feature_type: Literal["numeric", "categorical", "boolean"]
    summary: str = Field(min_length=1)
    highest_error_group: str | None = None
    highest_error_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    group_count: int = Field(default=0, ge=0)


class EvaluationDiagnosticsReport(BaseModel):
    """Prediction-grounded validation evaluation, calibration, and failure diagnostics."""

    model_config = ConfigDict(extra="forbid")

    schema_version: StrictStr = RECORD_SCHEMA_VERSION
    experiment_id: str = Field(min_length=1)
    model_family: str = Field(min_length=1)
    split: Literal["validation"] = "validation"
    positive_class: str = Field(min_length=1)
    threshold_used: float = Field(ge=0.0, le=1.0)
    recommended_validation_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    confusion_matrix: dict[str, int]
    brier_score: float | None = Field(default=None, ge=0.0, le=1.0)
    ece: float | None = Field(default=None, ge=0.0, le=1.0)
    log_loss: float | None = Field(default=None, ge=0.0)
    threshold_sweep: list[ThresholdPoint] = Field(default_factory=list)
    calibration_bins: list[CalibrationBin] = Field(default_factory=list)
    roc_curve: list[CurvePoint] = Field(default_factory=list)
    pr_curve: list[CurvePoint] = Field(default_factory=list)
    feature_importances: list[FeatureImportanceEntry] = Field(default_factory=list)
    subgroup_metrics: list[SubgroupSliceMetric] = Field(default_factory=list)
    error_patterns: list[FeatureErrorPattern] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)
    hypotheses: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=lambda: list(DIAGNOSTIC_LIMITATIONS))

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if value != RECORD_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version '{value}'. Expected '{RECORD_SCHEMA_VERSION}'."
            )
        return value

    @field_validator("confusion_matrix")
    @classmethod
    def _validate_confusion_matrix(cls, value: dict[str, int]) -> dict[str, int]:
        if set(value.keys()) != CONFUSION_MATRIX_KEYS:
            raise ValueError("confusion_matrix must contain exact keys {'tn', 'fp', 'fn', 'tp'}.")
        return value

    @field_validator("brier_score", "ece", "log_loss", "recommended_validation_threshold")
    @classmethod
    def _validate_finite_scalars(cls, value: float | None) -> float | None:
        return _check_optional_finite(value, "EvaluationDiagnosticsReport scalar")
