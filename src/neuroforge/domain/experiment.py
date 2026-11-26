"""Experiment lifecycle states, immutable transitions, and persistent domain records."""

import math
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator, model_validator

from neuroforge.domain.config import ConstraintOperator
from neuroforge.domain.errors import InvalidStateTransitionError

RECORD_SCHEMA_VERSION: Final[str] = "1.0"
CONFUSION_MATRIX_KEYS: Final[frozenset[str]] = frozenset({"tn", "fp", "fn", "tp"})

DEFAULT_ARTIFACT_TRUST_NOTICE: Final[str] = (
    "SHA-256 verifies artifact byte integrity against corruption or tampering only; "
    "joblib/pickle files are only safe to load from trusted local runs (D-018)."
)


class ExperimentStatus(StrEnum):
    """Lifecycle states for a NeuroForge experiment record."""

    CREATED = "CREATED"
    VALIDATED = "VALIDATED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    EVALUATED = "EVALUATED"
    SELECTED = "SELECTED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMEOUT = "TIMEOUT"


ALLOWED_TRANSITIONS: Final[dict[ExperimentStatus, frozenset[ExperimentStatus]]] = {
    ExperimentStatus.CREATED: frozenset({ExperimentStatus.VALIDATED, ExperimentStatus.FAILED}),
    ExperimentStatus.VALIDATED: frozenset({ExperimentStatus.QUEUED, ExperimentStatus.FAILED}),
    ExperimentStatus.QUEUED: frozenset(
        {
            ExperimentStatus.RUNNING,
            ExperimentStatus.FAILED,
            ExperimentStatus.CANCELLED,
            ExperimentStatus.TIMEOUT,
        }
    ),
    ExperimentStatus.RUNNING: frozenset(
        {
            ExperimentStatus.COMPLETED,
            ExperimentStatus.FAILED,
            ExperimentStatus.CANCELLED,
            ExperimentStatus.TIMEOUT,
        }
    ),
    ExperimentStatus.COMPLETED: frozenset({ExperimentStatus.EVALUATED, ExperimentStatus.FAILED}),
    ExperimentStatus.EVALUATED: frozenset({ExperimentStatus.SELECTED, ExperimentStatus.REJECTED}),
    ExperimentStatus.SELECTED: frozenset(),
    ExperimentStatus.REJECTED: frozenset(),
    ExperimentStatus.FAILED: frozenset(),
    ExperimentStatus.CANCELLED: frozenset(),
    ExperimentStatus.TIMEOUT: frozenset(),
}


def _validate_schema_version_value(value: str) -> str:
    if value != RECORD_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version '{value}'. Expected '{RECORD_SCHEMA_VERSION}'."
        )
    return value


class StateTransition(BaseModel):
    """Timestamped record of a validated experiment status transition."""

    model_config = ConfigDict(extra="forbid")

    from_status: ExperimentStatus | None = None
    to_status: ExperimentStatus
    timestamp_utc: str
    reason: str | None = None


class DatasetFingerprint(BaseModel):
    """Deterministic identity and schema summary of the input dataset."""

    model_config = ConfigDict(extra="forbid")

    file_path: str
    file_size_bytes: int = Field(ge=0)
    sha256: str = Field(min_length=1)
    num_rows: int = Field(ge=0)
    num_columns: int = Field(ge=0)
    columns: list[str]
    dtypes: dict[str, str]
    warnings: list[str] = Field(default_factory=list)


class SplitMetadata(BaseModel):
    """Explicit record of dataset split strategy, seeds, sizes, and class balance."""

    model_config = ConfigDict(extra="forbid")

    strategy: Literal["stratified_random"]
    seed: int
    train_ratio: float = Field(gt=0.0)
    val_ratio: float = Field(gt=0.0)
    test_ratio: float = Field(gt=0.0)
    train_size: int = Field(ge=0)
    val_size: int = Field(ge=0)
    test_size: int = Field(ge=0)
    train_class_counts: dict[str, int]
    val_class_counts: dict[str, int]
    test_class_counts: dict[str, int]


class MetricValue(BaseModel):
    """Measured classification metric with explicit null-plus-reason handling (D-013)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    value: float | None = None
    reason: str | None = None

    @field_validator("value")
    @classmethod
    def _validate_finite_value(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("MetricValue.value must be finite when not None.")
        return value

    @model_validator(mode="after")
    def _validate_reason_when_undefined(self) -> "MetricValue":
        if self.value is None and (self.reason is None or not self.reason.strip()):
            raise ValueError(
                f"Metric '{self.name}' has value=None and must include a non-empty reason (D-013)."
            )
        return self


class EvaluationReport(BaseModel):
    """Deterministic evaluation metrics and confusion matrix on a specific split."""

    model_config = ConfigDict(extra="forbid")

    split: Literal["validation", "test"]
    positive_class: str = Field(min_length=1)
    threshold: float = Field(ge=0.0, le=1.0)
    metrics: dict[str, MetricValue]
    confusion_matrix: dict[str, int]

    @field_validator("threshold")
    @classmethod
    def _validate_threshold(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("EvaluationReport.threshold must be finite.")
        return value

    @field_validator("confusion_matrix")
    @classmethod
    def _validate_confusion_matrix(cls, value: dict[str, int]) -> dict[str, int]:
        if set(value.keys()) != CONFUSION_MATRIX_KEYS:
            raise ValueError("confusion_matrix must contain exact keys {'tn', 'fp', 'fn', 'tp'}.")
        for key, count in value.items():
            if count < 0:
                raise ValueError(f"confusion_matrix['{key}'] must be >= 0.")
        return value


class ConstraintEvaluation(BaseModel):
    """Result of evaluating a single constraint against measured validation metrics."""

    model_config = ConfigDict(extra="forbid")

    metric: str = Field(min_length=1)
    operator: ConstraintOperator
    threshold: float
    observed_value: float | None = None
    passed: bool
    reason: str | None = None

    @field_validator("threshold", "observed_value")
    @classmethod
    def _validate_finite_numbers(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("ConstraintEvaluation numeric fields must be finite.")
        return value

    @model_validator(mode="after")
    def _validate_undefined_cannot_pass(self) -> "ConstraintEvaluation":
        if self.observed_value is None and self.passed:
            raise ValueError(
                f"Constraint on '{self.metric}' cannot pass when observed_value is None."
            )
        return self


class ArtifactManifest(BaseModel):
    """Integrity and provenance manifest for a persisted model artifact (D-018)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: StrictStr = RECORD_SCHEMA_VERSION
    artifact_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    format: Literal["joblib"] = "joblib"
    relative_path: str = Field(min_length=1)
    sha256: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)
    created_at_utc: str = Field(min_length=1)
    python_version: str = Field(min_length=1)
    package_versions: dict[str, str]
    trust_notice: str = DEFAULT_ARTIFACT_TRUST_NOTICE

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        return _validate_schema_version_value(value)

    @field_validator("trust_notice")
    @classmethod
    def _validate_trust_notice(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("ArtifactManifest.trust_notice must not be empty.")
        return value


class ErrorRecord(BaseModel):
    """Structured error information retained on failed experiment records."""

    model_config = ConfigDict(extra="forbid")

    error_type: str = Field(min_length=1)
    message: str = Field(min_length=1)
    traceback_summary: str | None = None


class ExperimentRecord(BaseModel):
    """Complete immutable-config provenance and outcome record for one experiment."""

    model_config = ConfigDict(extra="forbid")

    schema_version: StrictStr = RECORD_SCHEMA_VERSION
    experiment_id: str = Field(min_length=1)
    suite_id: str = Field(min_length=1)
    status: ExperimentStatus = ExperimentStatus.CREATED
    status_history: list[StateTransition] = Field(default_factory=list)
    config_snapshot: dict[str, Any]
    dataset_fingerprint: DatasetFingerprint
    split_metadata: SplitMetadata
    environment: dict[str, str] = Field(default_factory=dict)
    validation_report: EvaluationReport | None = None
    constraint_results: list[ConstraintEvaluation] = Field(default_factory=list)
    feasible: bool | None = None
    artifact_manifest: ArtifactManifest | None = None
    error: ErrorRecord | None = None
    duration_seconds: float | None = Field(default=None, ge=0.0)
    preprocessing_summary: dict[str, Any] = Field(default_factory=dict)
    logs: list[str] = Field(default_factory=list)
    tracking_warnings: list[str] = Field(default_factory=list)
    benchmark_summary: dict[str, Any] | None = None

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        return _validate_schema_version_value(value)

    @property
    def model_family(self) -> str | None:
        """Extract the resolved model family from config_snapshot if present."""
        family = self.config_snapshot.get("model_family")
        return family if isinstance(family, str) and family.strip() else None


class ParetoEntry(BaseModel):
    """Multi-objective Pareto trade-off evaluation for one candidate."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(min_length=1)
    model_family: str | None = None
    feasible: bool
    metrics: dict[str, float | None] = Field(default_factory=dict)
    is_pareto_optimal: bool
    dominated_by: list[str] = Field(default_factory=list)
    tradeoff_summary: str = Field(min_length=1)


class SelectionResult(BaseModel):
    """Deterministic candidate selection outcome across an experiment suite."""

    model_config = ConfigDict(extra="forbid")

    selected_experiment_id: str | None = None
    selected_model_family: str | None = None
    policy: str = "filter_feasible_then_rank_by_primary_metric_and_tiebreakers"
    feasible_candidates: list[str] = Field(default_factory=list)
    rejected_candidates: dict[str, str] = Field(default_factory=dict)
    pareto_frontier: list[ParetoEntry] = Field(default_factory=list)
    reason: str = Field(min_length=1)


class SuiteSummary(BaseModel):
    """Top-level suite summary including selection and post-selection test report."""

    model_config = ConfigDict(extra="forbid")

    schema_version: StrictStr = RECORD_SCHEMA_VERSION
    suite_id: str = Field(min_length=1)
    created_at_utc: str = Field(min_length=1)
    selection: SelectionResult
    final_test_report: EvaluationReport | None = None

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        return _validate_schema_version_value(value)

    @model_validator(mode="after")
    def _validate_test_report_invariant(self) -> "SuiteSummary":
        if self.selection.selected_experiment_id is None and self.final_test_report is not None:
            raise ValueError(
                "final_test_report must be None when no candidate was selected (D-017)."
            )
        if self.final_test_report is not None and self.final_test_report.split != "test":
            raise ValueError("SuiteSummary.final_test_report must have split='test'.")
        return self


def transition_experiment(
    record: ExperimentRecord,
    to_status: ExperimentStatus,
    reason: str | None = None,
) -> ExperimentRecord:
    """Return a deep copy of record transitioned to to_status if allowed by ALLOWED_TRANSITIONS."""
    allowed = ALLOWED_TRANSITIONS.get(record.status, frozenset())
    if to_status not in allowed:
        raise InvalidStateTransitionError(
            f"Invalid experiment state transition: {record.status.value} -> {to_status.value}."
        )

    transition = StateTransition(
        from_status=record.status,
        to_status=to_status,
        timestamp_utc=datetime.now(UTC).isoformat(),
        reason=reason,
    )
    updated = record.model_copy(deep=True)
    updated.status = to_status
    updated.status_history.append(transition)
    return updated
