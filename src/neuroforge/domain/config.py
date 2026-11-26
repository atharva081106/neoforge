"""Strict Phase 1 configuration schemas and YAML parsing."""

import math
from collections.abc import Mapping
from typing import Annotated, Any, Final, Literal

import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

from neuroforge.domain.errors import ConfigValidationError

SCHEMA_VERSION: Final[str] = "1.0"

SUPPORTED_PREDICTIVE_METRICS: Final[tuple[str, ...]] = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
)

SUPPORTED_MODEL_FAMILIES: Final[tuple[str, ...]] = (
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting",
)

UNSUPPORTED_OPERATIONAL_METRICS: Final[frozenset[str]] = frozenset(
    {
        "p95_inference_latency_ms",
        "serialized_model_size_mb",
        "inference_latency_ms",
        "latency_ms",
        "model_size_mb",
    }
)

PositiveClassValue = StrictBool | StrictInt | StrictFloat | StrictStr
PredictiveMetric = Literal["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
ObjectiveDirection = Literal["maximize", "minimize"]
ConstraintOperator = Literal[">=", "<=", ">", "<"]


def _reject_bool_for_number(value: Any) -> Any:
    """Prevent YAML/Python booleans from silently coercing to int or float."""
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid for numeric configuration fields.")
    return value


def _require_non_empty_str(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be a non-empty string.")
    return stripped


def _require_finite_float(value: float, field_name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number.")
    return value


NonBoolInt = Annotated[int, BeforeValidator(_reject_bool_for_number)]
NonBoolFloat = Annotated[float, BeforeValidator(_reject_bool_for_number)]


class DatasetConfig(BaseModel):
    """Validated dataset input and guardrail configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: StrictStr
    target: StrictStr
    positive_class: PositiveClassValue
    max_file_size_mb: NonBoolFloat = 100.0
    max_rows: NonBoolInt = 200_000
    high_cardinality_threshold: NonBoolInt = 50

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        return _require_non_empty_str(value, "dataset.path")

    @field_validator("target")
    @classmethod
    def _validate_target(cls, value: str) -> str:
        return _require_non_empty_str(value, "dataset.target")

    @field_validator("positive_class")
    @classmethod
    def _validate_positive_class(
        cls,
        value: PositiveClassValue,
    ) -> PositiveClassValue:
        if isinstance(value, str) and not value.strip():
            raise ValueError("dataset.positive_class must not be an empty or whitespace string.")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("dataset.positive_class must be finite when numeric.")
        return value

    @field_validator("max_file_size_mb")
    @classmethod
    def _validate_max_file_size_mb(cls, value: float) -> float:
        _require_finite_float(value, "dataset.max_file_size_mb")
        if value <= 0.0:
            raise ValueError("dataset.max_file_size_mb must be > 0.0.")
        return value

    @field_validator("max_rows")
    @classmethod
    def _validate_max_rows(cls, value: int) -> int:
        if value < 1:
            raise ValueError("dataset.max_rows must be >= 1.")
        return value

    @field_validator("high_cardinality_threshold")
    @classmethod
    def _validate_high_cardinality_threshold(cls, value: int) -> int:
        if value < 1:
            raise ValueError("dataset.high_cardinality_threshold must be >= 1.")
        return value


class SplitConfig(BaseModel):
    """Explicit train/validation/test split configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    strategy: StrictStr = "stratified_random"
    train_ratio: NonBoolFloat = 0.70
    val_ratio: NonBoolFloat = 0.15
    test_ratio: NonBoolFloat = 0.15
    seed: NonBoolInt = 42
    acknowledge_iid: StrictBool = False

    @field_validator("strategy")
    @classmethod
    def _validate_strategy(cls, value: str) -> str:
        if value in {"temporal", "group"}:
            raise ValueError(
                f"Split strategy '{value}' is not supported in Phase 1. "
                "Phase 1 only supports 'stratified_random' and will not silently fall back "
                "to random splitting for structured data (D-019)."
            )
        if value != "stratified_random":
            raise ValueError(
                f"Unsupported split strategy '{value}'. "
                "Phase 1 only supports 'stratified_random' (D-019)."
            )
        return value

    @field_validator("train_ratio", "val_ratio", "test_ratio")
    @classmethod
    def _validate_ratio(cls, value: float) -> float:
        _require_finite_float(value, "split ratio")
        if value <= 0.0:
            raise ValueError("Each split ratio (train_ratio, val_ratio, test_ratio) must be > 0.0.")
        return value

    @model_validator(mode="after")
    def _validate_split_policy(self) -> "SplitConfig":
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0 within 1e-6; got {total:.9f}.")
        if self.strategy == "stratified_random" and not self.acknowledge_iid:
            raise ValueError(
                "split.acknowledge_iid must be True when using 'stratified_random' "
                "to confirm data does not require temporal or group splitting (D-019)."
            )
        return self


class ConstraintSpec(BaseModel):
    """Predictive-metric constraint specification (Phase 1)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: StrictStr
    operator: ConstraintOperator
    threshold: NonBoolFloat
    evaluation_split: StrictStr = "validation"

    @field_validator("metric")
    @classmethod
    def _validate_metric(cls, value: str) -> str:
        if value in UNSUPPORTED_OPERATIONAL_METRICS or "latency" in value or "size" in value:
            raise ValueError(
                f"Constraint metric '{value}' is not supported in Phase 1. "
                "Operational constraints such as p95_inference_latency_ms and "
                "serialized_model_size_mb are deferred to Phases 7-8 (D-016). "
                f"Supported Phase 1 metrics: {', '.join(SUPPORTED_PREDICTIVE_METRICS)}."
            )
        if value not in SUPPORTED_PREDICTIVE_METRICS:
            raise ValueError(
                f"Unsupported constraint metric '{value}'. "
                f"Supported Phase 1 predictive metrics: {', '.join(SUPPORTED_PREDICTIVE_METRICS)}."
            )
        return value

    @field_validator("threshold")
    @classmethod
    def _validate_threshold(cls, value: float) -> float:
        return _require_finite_float(value, "constraint.threshold")

    @field_validator("evaluation_split")
    @classmethod
    def _validate_evaluation_split(cls, value: str) -> str:
        if value == "test":
            raise ValueError(
                "Constraints on evaluation_split='test' are forbidden in Phase 1 (D-016, D-017). "
                "Only 'validation' constraints may be used for candidate selection."
            )
        if value != "validation":
            raise ValueError(
                f"Unsupported constraint evaluation_split '{value}'. "
                "Phase 1 only permits evaluation_split='validation' (D-016)."
            )
        return value


class ObjectiveConfig(BaseModel):
    """Optimization objective and feasibility constraint configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: StrictStr
    direction: ObjectiveDirection = "maximize"
    threshold: NonBoolFloat = 0.5
    constraints: list[ConstraintSpec] = Field(default_factory=list)

    @field_validator("metric")
    @classmethod
    def _validate_metric(cls, value: str) -> str:
        if value not in SUPPORTED_PREDICTIVE_METRICS:
            raise ValueError(
                f"Unsupported objective metric '{value}'. "
                f"Supported metrics: {', '.join(SUPPORTED_PREDICTIVE_METRICS)}."
            )
        return value

    @field_validator("threshold")
    @classmethod
    def _validate_threshold(cls, value: float) -> float:
        _require_finite_float(value, "objective.threshold")
        if not (0.0 <= value <= 1.0):
            raise ValueError("objective.threshold must be between 0.0 and 1.0 inclusive.")
        return value


class ExecutionConfig(BaseModel):
    """Serial execution, model selection, and resource guardrail configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    models: list[StrictStr] = Field(default_factory=lambda: list(SUPPORTED_MODEL_FAMILIES))
    seed: NonBoolInt = 42
    concurrency: NonBoolInt = 1
    n_jobs: NonBoolInt = 2
    output_dir: StrictStr = "runs"
    tracking_db_path: StrictStr | None = None
    mlflow_tracking_uri: StrictStr | None = None
    mlflow_strict: StrictBool = False

    @field_validator("models")
    @classmethod
    def _validate_models(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("execution.models must contain at least one model family.")
        seen: set[str] = set()
        for model_name in value:
            if model_name not in SUPPORTED_MODEL_FAMILIES:
                raise ValueError(
                    f"Unsupported model family '{model_name}'. "
                    f"Supported Phase 1 models: {', '.join(SUPPORTED_MODEL_FAMILIES)}."
                )
            if model_name in seen:
                raise ValueError(
                    f"Duplicate model family '{model_name}' in execution.models is not allowed."
                )
            seen.add(model_name)
        return value

    @field_validator("concurrency")
    @classmethod
    def _validate_concurrency(cls, value: int) -> int:
        if value != 1:
            raise ValueError(
                f"execution.concurrency must be 1 in Phase 1 (got {value}). "
                "Phase 1 enforces bounded serial local execution (D-009, D-020)."
            )
        return value

    @field_validator("n_jobs")
    @classmethod
    def _validate_n_jobs(cls, value: int) -> int:
        if value < 1:
            raise ValueError("execution.n_jobs must be >= 1.")
        return value

    @field_validator("output_dir")
    @classmethod
    def _validate_output_dir(cls, value: str) -> str:
        return _require_non_empty_str(value, "execution.output_dir")

    @field_validator("tracking_db_path", "mlflow_tracking_uri")
    @classmethod
    def _validate_optional_non_empty(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_empty_str(value, "execution tracking setting")


class RunConfig(BaseModel):
    """Top-level validated Phase 1 experiment suite configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: StrictStr = SCHEMA_VERSION
    dataset: DatasetConfig
    split: SplitConfig
    objective: ObjectiveConfig
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if value != SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema_version '{value}'. Expected '{SCHEMA_VERSION}'.")
        return value


def validate_run_config(data: Mapping[str, Any]) -> RunConfig:
    """Validate an in-memory mapping into a RunConfig, raising ConfigValidationError."""
    if not isinstance(data, Mapping):
        raise ConfigValidationError("Run configuration must be a mapping/dictionary.")
    try:
        return RunConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigValidationError(f"Invalid run configuration: {exc}") from exc


def load_run_config_from_yaml(yaml_text: str) -> RunConfig:
    """Parse a YAML configuration string into a strictly validated RunConfig."""
    if not isinstance(yaml_text, str):
        raise ConfigValidationError("YAML configuration input must be a string.")
    try:
        parsed = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        raise ConfigValidationError(f"Invalid YAML syntax: {exc}") from exc

    if not isinstance(parsed, Mapping):
        raise ConfigValidationError("YAML configuration must deserialize to a mapping/object.")
    return validate_run_config(parsed)
