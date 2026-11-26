"""Pure domain contracts for Phase 9 versioned artifact registry and deployment inference."""

import math
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

from neuroforge.domain.experiment import DEFAULT_ARTIFACT_TRUST_NOTICE, RECORD_SCHEMA_VERSION


class RegistryStage(StrEnum):
    """Lifecycle stage for a registered NeuroForge model version."""

    STAGING = "STAGING"
    PRODUCTION = "PRODUCTION"
    ARCHIVED = "ARCHIVED"


class FeatureFieldSpec(BaseModel):
    """Input feature contract recorded at model registration time."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    dtype: str = Field(min_length=1)
    role: Literal["numeric", "boolean", "categorical"]
    nullable: bool = True


class RegisteredModelVersion(BaseModel):
    """Immutable metadata and SHA-256 manifest for one registered model version."""

    model_config = ConfigDict(extra="forbid")

    schema_version: StrictStr = RECORD_SCHEMA_VERSION
    model_name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    stage: RegistryStage = RegistryStage.STAGING
    suite_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    model_family: str = Field(min_length=1)
    positive_class: str = Field(min_length=1)
    threshold: float = Field(ge=0.0, le=1.0)
    runtime_backend: Literal["joblib", "onnx_runtime"] = "joblib"
    artifact_files: dict[str, str] = Field(min_length=1)
    feature_schema: list[FeatureFieldSpec] = Field(min_length=1)
    python_version: str = Field(min_length=1)
    package_versions: dict[str, str] = Field(default_factory=dict)
    validation_metrics: dict[str, float | None] = Field(default_factory=dict)
    benchmark_summary: dict[str, Any] | None = None
    created_at_utc: str = Field(min_length=1)
    promoted_at_utc: str | None = None
    trust_notice: str = DEFAULT_ARTIFACT_TRUST_NOTICE

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if value != RECORD_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version '{value}'. Expected '{RECORD_SCHEMA_VERSION}'."
            )
        return value

    @field_validator("threshold")
    @classmethod
    def _validate_threshold(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("RegisteredModelVersion.threshold must be finite.")
        return value


class RegistryCatalog(BaseModel):
    """Persistent atomic catalog mapping model names to versioned entries."""

    model_config = ConfigDict(extra="forbid")

    schema_version: StrictStr = RECORD_SCHEMA_VERSION
    models: dict[str, list[RegisteredModelVersion]] = Field(default_factory=dict)

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if value != RECORD_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version '{value}'. Expected '{RECORD_SCHEMA_VERSION}'."
            )
        return value


class PredictionResult(BaseModel):
    """Structured inference response from a verified registered or packaged model."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    stage: RegistryStage
    runtime_used: Literal["joblib", "onnx_runtime"]
    positive_class: str = Field(min_length=1)
    threshold_used: float = Field(ge=0.0, le=1.0)
    probabilities: list[float]
    predicted_binary: list[int]
    predicted_labels: list[str]


class DeploymentPackageManifest(BaseModel):
    """Self-contained deployment bundle manifest with schema and SHA-256 verification."""

    model_config = ConfigDict(extra="forbid")

    schema_version: StrictStr = RECORD_SCHEMA_VERSION
    model_name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    stage: RegistryStage
    runtime_backend: Literal["joblib", "onnx_runtime"]
    positive_class: str = Field(min_length=1)
    threshold: float = Field(ge=0.0, le=1.0)
    feature_schema: list[FeatureFieldSpec] = Field(min_length=1)
    artifact_files: dict[str, str] = Field(min_length=1)
    python_version: str = Field(min_length=1)
    package_versions: dict[str, str] = Field(default_factory=dict)
    trust_notice: str = DEFAULT_ARTIFACT_TRUST_NOTICE
    created_at_utc: str = Field(min_length=1)

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if value != RECORD_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version '{value}'. Expected '{RECORD_SCHEMA_VERSION}'."
            )
        return value
