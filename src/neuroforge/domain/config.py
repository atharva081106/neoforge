"""Strict Phase 1 configuration schemas and YAML parsing."""

import ipaddress
import math
from collections.abc import Mapping
from typing import Annotated, Any, Final, Literal
from urllib.parse import urlsplit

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

from neuroforge.domain.benchmark import BenchmarkProtocolConfig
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

SUPPORTED_OPERATIONAL_METRICS: Final[tuple[str, ...]] = (
    "p95_inference_latency_ms",
    "serialized_model_size_mb",
    "peak_memory_mb",
    "cold_start_ms",
)

SUPPORTED_SELECTION_METRICS: Final[tuple[str, ...]] = (
    SUPPORTED_PREDICTIVE_METRICS + SUPPORTED_OPERATIONAL_METRICS
)

SUPPORTED_MODEL_FAMILIES: Final[tuple[str, ...]] = (
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting",
)

SAFE_SEARCH_BOUNDS: Final[dict[str, dict[str, dict[str, Any]]]] = {
    "logistic_regression": {
        "C": {"type": "float", "min": 1e-4, "max": 100.0},
        "class_weight": {"type": "categorical", "choices": (None, "balanced")},
    },
    "random_forest": {
        "n_estimators": {"type": "int", "min": 10, "max": 400},
        "max_depth": {"type": "int", "min": 2, "max": 32},
        "min_samples_split": {"type": "int", "min": 2, "max": 50},
        "min_samples_leaf": {"type": "int", "min": 1, "max": 50},
        "class_weight": {"type": "categorical", "choices": (None, "balanced")},
    },
    "hist_gradient_boosting": {
        "learning_rate": {"type": "float", "min": 1e-3, "max": 1.0},
        "max_iter": {"type": "int", "min": 10, "max": 400},
        "max_leaf_nodes": {"type": "int", "min": 7, "max": 127},
        "min_samples_leaf": {"type": "int", "min": 1, "max": 100},
        "max_depth": {"type": "int", "min": 2, "max": 20},
        "l2_regularization": {"type": "float", "min": 0.0, "max": 20.0},
    },
}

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


def validate_llm_base_url(value: str) -> str:
    """Validate an external LLM endpoint URL against unsafe schemes, creds, and SSRF targets."""
    cleaned = _require_non_empty_str(value, "agent.llm_base_url")
    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(
            f"Unsupported LLM base URL scheme '{parsed.scheme}'. Only 'https' or loopback "
            "'http' URLs are allowed."
        )
    if parsed.username or parsed.password:
        raise ValueError("LLM base URL must not contain embedded credentials.")
    if parsed.query or parsed.fragment:
        raise ValueError("LLM base URL must not contain query parameters or URL fragments.")

    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("LLM base URL must include a valid hostname.")

    is_loopback = host == "localhost"
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        is_loopback = ip_obj.is_loopback
        if ip_obj.is_link_local or ip_obj.is_unspecified or ip_obj.is_multicast:
            raise ValueError(
                f"LLM base URL host '{host}' targets a disallowed link-local/unspecified address."
            )

    if scheme == "http" and not is_loopback:
        raise ValueError(
            "Plaintext 'http://' LLM base URLs are only permitted for loopback hosts "
            "(localhost, 127.0.0.1, ::1); use 'https://' for remote endpoints."
        )

    return cleaned.rstrip("/")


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
    """Predictive or operational constraint specification (Phase 7)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: StrictStr
    operator: ConstraintOperator
    threshold: NonBoolFloat
    evaluation_split: StrictStr = "validation"
    measurement_profile: BenchmarkProtocolConfig | None = None

    @field_validator("metric")
    @classmethod
    def _validate_metric(cls, value: str) -> str:
        if value not in SUPPORTED_SELECTION_METRICS:
            raise ValueError(
                f"Unsupported constraint metric '{value}'. "
                f"Supported metrics: {', '.join(SUPPORTED_SELECTION_METRICS)}."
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
                "Constraints on evaluation_split='test' are forbidden (D-017). "
                "Only 'validation' or 'benchmark' constraints may be used for selection."
            )
        if value not in {"validation", "benchmark"}:
            raise ValueError(
                f"Unsupported constraint evaluation_split '{value}'. "
                "Only 'validation' or 'benchmark' evaluation splits are permitted."
            )
        return value


class ParetoObjectiveSpec(BaseModel):
    """Multi-objective trade-off axis for Phase 7 Pareto frontier computation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: StrictStr
    direction: ObjectiveDirection

    @field_validator("metric")
    @classmethod
    def _validate_metric(cls, value: str) -> str:
        if value not in SUPPORTED_SELECTION_METRICS:
            raise ValueError(
                f"Unsupported Pareto metric '{value}'. "
                f"Supported metrics: {', '.join(SUPPORTED_SELECTION_METRICS)}."
            )
        return value


class ObjectiveConfig(BaseModel):
    """Optimization objective, constraints, and Pareto trade-off configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: StrictStr
    direction: ObjectiveDirection = "maximize"
    threshold: NonBoolFloat = 0.5
    tune_threshold: StrictBool = False
    constraints: list[ConstraintSpec] = Field(default_factory=list)
    pareto_objectives: list[ParetoObjectiveSpec] = Field(default_factory=list)

    @field_validator("metric")
    @classmethod
    def _validate_metric(cls, value: str) -> str:
        if value not in SUPPORTED_SELECTION_METRICS:
            raise ValueError(
                f"Unsupported objective metric '{value}'. "
                f"Supported metrics: {', '.join(SUPPORTED_SELECTION_METRICS)}."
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
    benchmark_enabled: StrictBool = False
    benchmark_protocol: BenchmarkProtocolConfig = Field(default_factory=BenchmarkProtocolConfig)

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


class SearchParamSpec(BaseModel):
    """Bounded hyperparameter search specification for Phase 4 Optuna HPO."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    param_type: Literal["int", "float", "categorical"]
    low: NonBoolFloat | None = None
    high: NonBoolFloat | None = None
    step: NonBoolFloat | None = None
    log: StrictBool = False
    choices: list[Any] | None = None

    @field_validator("low", "high", "step")
    @classmethod
    def _validate_finite_bounds(cls, value: float | None) -> float | None:
        if value is not None:
            _require_finite_float(value, "hpo search bound")
        return value

    @model_validator(mode="after")
    def _validate_param_spec(self) -> "SearchParamSpec":
        if self.param_type in {"int", "float"}:
            if self.low is None or self.high is None:
                raise ValueError(f"SearchParamSpec('{self.param_type}') requires low and high.")
            if self.low > self.high:
                raise ValueError(
                    f"SearchParamSpec requires low <= high; got {self.low} > {self.high}."
                )
            if self.choices is not None:
                raise ValueError("choices is only valid for param_type='categorical'.")
            if self.log and self.low <= 0.0:
                raise ValueError("SearchParamSpec with log=True requires low > 0.0.")
            if self.step is not None and self.step <= 0.0:
                raise ValueError("SearchParamSpec step must be > 0.0.")
            if self.log and self.step is not None:
                raise ValueError("SearchParamSpec cannot combine log=True with step.")
            if self.param_type == "int":
                if int(self.low) != self.low or int(self.high) != self.high:
                    raise ValueError("SearchParamSpec('int') requires integer low and high.")
                if self.step is not None and int(self.step) != self.step:
                    raise ValueError("SearchParamSpec('int') requires an integer step.")
        else:
            if not self.choices:
                raise ValueError("SearchParamSpec('categorical') requires non-empty choices.")
            if any(v is not None for v in (self.low, self.high, self.step)) or self.log:
                raise ValueError("Categorical SearchParamSpec must not define low/high/step/log.")
        return self


class HpoConfig(BaseModel):
    """Bounded Phase 4 hyperparameter optimization configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: StrictBool = False
    max_trials_per_model: NonBoolInt = 10
    timeout_seconds_per_model: NonBoolFloat | None = 120.0
    max_total_experiments: NonBoolInt = 50
    seed: NonBoolInt = 42
    custom_search_spaces: dict[StrictStr, dict[StrictStr, SearchParamSpec]] = Field(
        default_factory=dict
    )

    @field_validator("max_trials_per_model")
    @classmethod
    def _validate_max_trials(cls, value: int) -> int:
        if not (1 <= value <= 100):
            raise ValueError("hpo.max_trials_per_model must be between 1 and 100.")
        return value

    @field_validator("timeout_seconds_per_model")
    @classmethod
    def _validate_timeout(cls, value: float | None) -> float | None:
        if value is not None:
            _require_finite_float(value, "hpo.timeout_seconds_per_model")
            if value <= 0.0:
                raise ValueError("hpo.timeout_seconds_per_model must be > 0.0.")
        return value

    @field_validator("max_total_experiments")
    @classmethod
    def _validate_max_total(cls, value: int) -> int:
        if not (1 <= value <= 300):
            raise ValueError("hpo.max_total_experiments must be between 1 and 300.")
        return value

    @model_validator(mode="after")
    def _validate_custom_search_spaces(self) -> "HpoConfig":
        for family, space in self.custom_search_spaces.items():
            if family not in SUPPORTED_MODEL_FAMILIES:
                raise ValueError(
                    f"Unsupported model family '{family}' in hpo.custom_search_spaces."
                )
            allowed = SAFE_SEARCH_BOUNDS[family]
            for param_name, spec in space.items():
                if param_name not in allowed:
                    raise ValueError(
                        f"Parameter '{param_name}' is not allowed for '{family}'. "
                        f"Allowed: {', '.join(sorted(allowed))}."
                    )
                rule = allowed[param_name]
                if spec.param_type != rule["type"]:
                    raise ValueError(
                        f"Parameter '{family}.{param_name}' requires param_type='{rule['type']}'."
                    )
                if spec.param_type in {"int", "float"}:
                    assert spec.low is not None and spec.high is not None
                    if spec.low < rule["min"] or spec.high > rule["max"]:
                        raise ValueError(
                            f"Bounds [{spec.low}, {spec.high}] for '{family}.{param_name}' "
                            f"exceed safe limits [{rule['min']}, {rule['max']}]."
                        )
                else:
                    assert spec.choices is not None
                    allowed_choices = set(rule["choices"])
                    for choice in spec.choices:
                        if choice not in allowed_choices or (
                            isinstance(choice, bool)
                            and not any(isinstance(a, bool) for a in allowed_choices)
                        ):
                            raise ValueError(
                                f"Choice {choice!r} is not allowed for '{family}.{param_name}'. "
                                f"Allowed choices: {list(rule['choices'])!r}."
                            )
        return self


class AgentConfig(BaseModel):
    """Bounded Phase 8 agentic experimentation configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: StrictBool = False
    backend: Literal["heuristic", "openai_compatible"] = "heuristic"
    max_iterations: NonBoolInt = 6
    max_total_experiments: NonBoolInt = 15
    max_consecutive_invalid_proposals: NonBoolInt = 2
    llm_model: StrictStr = "gpt-4o-mini"
    llm_base_url: StrictStr | None = None

    @field_validator("max_iterations")
    @classmethod
    def _validate_max_iterations(cls, value: int) -> int:
        if not (1 <= value <= 30):
            raise ValueError("agent.max_iterations must be between 1 and 30.")
        return value

    @field_validator("max_total_experiments")
    @classmethod
    def _validate_max_total_experiments(cls, value: int) -> int:
        if not (1 <= value <= 100):
            raise ValueError("agent.max_total_experiments must be between 1 and 100.")
        return value

    @field_validator("max_consecutive_invalid_proposals")
    @classmethod
    def _validate_max_invalid(cls, value: int) -> int:
        if not (1 <= value <= 5):
            raise ValueError("agent.max_consecutive_invalid_proposals must be between 1 and 5.")
        return value

    @field_validator("llm_base_url")
    @classmethod
    def _validate_llm_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_llm_base_url(value)


class RunConfig(BaseModel):
    """Top-level validated NeuroForge experiment suite configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: StrictStr = SCHEMA_VERSION
    dataset: DatasetConfig
    split: SplitConfig
    objective: ObjectiveConfig
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    hpo: HpoConfig = Field(default_factory=HpoConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)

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
