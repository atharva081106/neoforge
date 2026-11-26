"""Pure domain schemas for Phase 2 dataset intelligence, quality, and leakage reports."""

import math
from enum import StrEnum
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

from neuroforge.domain.experiment import RECORD_SCHEMA_VERSION, DatasetFingerprint

LEAKAGE_LIMITATIONS: Final[tuple[str, ...]] = (
    "Automated checks on a static CSV cannot prove a dataset is leakage-free.",
    "Undocumented collection timestamps, post-outcome feature updates, and upstream target "
    "encoding applied prior to export cannot be verified from column values alone.",
    "Entity or group identifiers not explicitly declared by the user cannot be verified "
    "against group-split leakage.",
    "Heuristic warnings (naming patterns, datetime parsing, high correlation) may flag valid "
    "domain features as false positives and require human engineering review.",
)


class FindingCategory(StrEnum):
    """Epistemic classification distinguishing verified issues from heuristics and unknowns."""

    VERIFIED_ISSUE = "VERIFIED_ISSUE"
    STATISTICAL_WARNING = "STATISTICAL_WARNING"
    HEURISTIC_SUSPICION = "HEURISTIC_SUSPICION"
    UNKNOWN = "UNKNOWN"


class FindingSeverity(StrEnum):
    """Actionability level of a dataset intelligence finding."""

    ERROR = "ERROR"
    WARNING = "WARNING"
    INFO = "INFO"


class QualityFinding(BaseModel):
    """Categorized data quality, leakage-risk, or limitation finding (no raw row dumps)."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1)
    category: FindingCategory
    severity: FindingSeverity
    column: str | None = None
    message: str = Field(min_length=1)
    evidence: dict[str, Any] = Field(default_factory=dict)
    recommendation: str = Field(min_length=1)


class NumericDistributionStats(BaseModel):
    """Summary distribution metrics for a numeric feature column."""

    model_config = ConfigDict(extra="forbid")

    count_non_null: int = Field(ge=0)
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    q25: float | None = None
    median: float | None = None
    q75: float | None = None
    max: float | None = None
    skewness: float | None = None
    outlier_iqr_count: int = Field(ge=0, default=0)

    @field_validator("mean", "std", "min", "q25", "median", "q75", "max", "skewness")
    @classmethod
    def _validate_finite_float(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("NumericDistributionStats values must be finite when not None.")
        return value


class CategoricalStats(BaseModel):
    """Aggregate cardinality and frequency summary for non-numeric features."""

    model_config = ConfigDict(extra="forbid")

    count_non_null: int = Field(ge=0)
    high_cardinality: bool
    top_frequencies: dict[str, int] = Field(default_factory=dict)


class ColumnProfile(BaseModel):
    """Per-feature profiling record without exposing raw dataset rows."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    inferred_role: Literal[
        "numeric",
        "boolean",
        "categorical",
        "datetime_like",
        "constant",
        "all_missing",
        "identifier_like",
    ]
    dtype: str = Field(min_length=1)
    missing_count: int = Field(ge=0)
    missing_ratio: float = Field(ge=0.0, le=1.0)
    unique_count: int = Field(ge=0)
    unique_ratio: float = Field(ge=0.0, le=1.0)
    is_constant: bool
    is_quasi_constant: bool
    top_frequency_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    numeric_stats: NumericDistributionStats | None = None
    categorical_stats: CategoricalStats | None = None


class TargetAnalysis(BaseModel):
    """Target class balance and imbalance severity summary."""

    model_config = ConfigDict(extra="forbid")

    target_column: str = Field(min_length=1)
    positive_class: str = Field(min_length=1)
    class_counts: dict[str, int]
    positive_ratio: float = Field(ge=0.0, le=1.0)
    imbalance_ratio: float = Field(ge=0.0, le=1.0)
    imbalance_severity: Literal["balanced", "moderate", "severe"]


class LeakageAssessment(BaseModel):
    """Categorized leakage assessment with explicit blind-spot disclosures."""

    model_config = ConfigDict(extra="forbid")

    scope: Literal["full_dataset_pre_split", "train_split_and_partition_overlap"]
    findings: list[QualityFinding] = Field(default_factory=list)
    checked_signals: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=lambda: list(LEAKAGE_LIMITATIONS))


class DatasetProfileReport(BaseModel):
    """Complete deterministic Phase 2 dataset intelligence and validation report."""

    model_config = ConfigDict(extra="forbid")

    schema_version: StrictStr = RECORD_SCHEMA_VERSION
    dataset_fingerprint: DatasetFingerprint
    duplicate_row_count: int = Field(ge=0)
    duplicate_row_ratio: float = Field(ge=0.0, le=1.0)
    cross_split_duplicate_count: int | None = Field(default=None, ge=0)
    column_profiles: list[ColumnProfile]
    target_analysis: TargetAnalysis
    findings: list[QualityFinding] = Field(default_factory=list)
    leakage_assessment: LeakageAssessment
    recommendations: list[str] = Field(default_factory=list)

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if value != RECORD_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version '{value}'. Expected '{RECORD_SCHEMA_VERSION}'."
            )
        return value
