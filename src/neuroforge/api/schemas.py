"""Pydantic request and response contracts for the NeuroForge FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from neuroforge.domain.agent import AgentDecisionTrace
from neuroforge.domain.benchmark import BenchmarkComparisonReport
from neuroforge.domain.config import (
    ConstraintSpec,
    ParetoObjectiveSpec,
    PositiveClassValue,
)
from neuroforge.domain.dataset_profile import DatasetProfileReport
from neuroforge.domain.diagnostics import EvaluationDiagnosticsReport
from neuroforge.domain.experiment import ExperimentRecord, SuiteSummary
from neuroforge.domain.registry_models import RegistryStage


class HardwareStatus(BaseModel):
    """Runtime hardware and accelerator check report."""

    model_config = ConfigDict(extra="forbid")

    os_platform: str
    cpu_logical_cores: int
    total_ram_gb: float
    available_ram_gb: float
    gpu_status: str
    onnx_providers: list[str]


class HealthResponse(BaseModel):
    """Health, version, and local workspace status response."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    version: str
    python_version: str
    hardware: HardwareStatus
    workspace_dir: str
    output_dir: str
    registry_dir: str
    active_jobs: int
    queued_jobs: int
    llm_configured: bool = False
    llm_model: str | None = None


class DatasetDiscoveryItem(BaseModel):
    """Discovered local CSV dataset entry inside safe workspace roots."""

    model_config = ConfigDict(extra="forbid")

    name: str
    relative_path: str
    size_bytes: int


class DatasetSchemaColumn(BaseModel):
    """Lightweight column metadata for guiding UI target and label selection."""

    model_config = ConfigDict(extra="forbid")

    name: str
    dtype: str
    inferred_binary: bool
    sample_values: list[str] = Field(default_factory=list)


class DatasetSchemaPreview(BaseModel):
    """Detected column schema and binary target hints for a workspace CSV dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_path: str
    row_preview_count: int
    columns: list[DatasetSchemaColumn]
    suggested_target: str | None = None
    suggested_positive_class: str | None = None


class UploadDatasetRequest(BaseModel):
    """Validated JSON request to upload a small UTF-8 CSV dataset into workspace uploads/."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1, max_length=120)
    csv_content: str = Field(min_length=1, max_length=1_800_000)


class ProfileDatasetRequest(BaseModel):
    """Request to validate and profile a CSV dataset inside workspace roots."""

    model_config = ConfigDict(extra="forbid")

    dataset_path: str = Field(min_length=1)
    target: str = Field(min_length=1)
    positive_class: PositiveClassValue
    max_file_size_mb: float = Field(default=100.0, gt=0.0, le=2048.0)
    max_rows: int = Field(default=200_000, ge=1, le=2_000_000)
    high_cardinality_threshold: int = Field(default=50, ge=2, le=10_000)


class InterpretObjectiveRequest(BaseModel):
    """Request to translate a natural-language ML engineering goal into structured constraints."""

    model_config = ConfigDict(extra="forbid")

    objective_text: str = Field(min_length=1, max_length=4000)
    dataset_path: str | None = None


class SuiteLaunchRequest(BaseModel):
    """Validated API request to enqueue a bounded NeuroForge experiment suite."""

    model_config = ConfigDict(extra="forbid")

    dataset_path: str = Field(min_length=1)
    target: str = Field(min_length=1)
    positive_class: PositiveClassValue
    split_strategy: str = "stratified_random"
    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    acknowledge_iid: bool = False
    split_seed: int = 42
    metric: str = "recall"
    direction: Literal["maximize", "minimize"] = "maximize"
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    tune_threshold: bool = False
    constraints: list[ConstraintSpec] = Field(default_factory=list)
    pareto_objectives: list[ParetoObjectiveSpec] = Field(default_factory=list)
    models: list[str] = Field(
        default_factory=lambda: [
            "logistic_regression",
            "random_forest",
            "hist_gradient_boosting",
        ]
    )
    seed: int = 42
    n_jobs: int = Field(default=2, ge=1, le=32)
    benchmark_enabled: bool = True
    hpo_enabled: bool = False
    hpo_max_trials_per_model: int = Field(default=5, ge=1, le=100)
    hpo_max_total_experiments: int = Field(default=20, ge=1, le=300)
    agent_enabled: bool = False
    agent_backend: Literal["heuristic", "openai_compatible"] = "heuristic"
    agent_max_iterations: int = Field(default=5, ge=1, le=30)
    agent_max_total_experiments: int = Field(default=12, ge=1, le=100)


class JobStatusRecord(BaseModel):
    """Status snapshot for a serial background NeuroForge suite execution job."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    status: Literal["QUEUED", "RUNNING", "SUCCEEDED", "FAILED"]
    created_at_utc: str
    started_at_utc: str | None = None
    finished_at_utc: str | None = None
    suite_id: str | None = None
    selected_experiment_id: str | None = None
    selected_model_family: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    request_summary: dict[str, Any] = Field(default_factory=dict)


class SuiteListItem(BaseModel):
    """Summary entry for an executed NeuroForge experiment suite."""

    model_config = ConfigDict(extra="forbid")

    suite_id: str
    created_at_utc: str
    dataset_path: str
    dataset_sha256: str
    dataset_num_rows: int
    dataset_num_columns: int
    objective_metric: str
    objective_direction: str
    selected_experiment_id: str | None = None
    selected_model_family: str | None = None
    selection_policy: str
    selection_reason: str
    test_primary_metric: float | None = None
    experiment_count: int


class SuiteDetailResponse(BaseModel):
    """Complete evidence payload for one suite (profile, experiments, diagnostics, trace)."""

    model_config = ConfigDict(extra="forbid")

    suite_id: str
    created_at_utc: str
    objective_metric: str
    objective_direction: str
    config_snapshot_yaml: str
    summary: SuiteSummary
    dataset_profile: DatasetProfileReport | None = None
    experiments: list[ExperimentRecord] = Field(default_factory=list)
    diagnostics: dict[str, EvaluationDiagnosticsReport] = Field(default_factory=dict)
    benchmarks: dict[str, BenchmarkComparisonReport] = Field(default_factory=dict)
    decision_trace: AgentDecisionTrace | None = None


class RegisterExperimentRequest(BaseModel):
    """Request to register a verified experiment artifact into ModelRegistry."""

    model_config = ConfigDict(extra="forbid")

    suite_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    version: str | None = None
    runtime_preference: Literal["auto", "joblib", "onnx_runtime"] = "auto"
    promote: bool = False


class PredictRecordsRequest(BaseModel):
    """Request to execute SHA-256 verified batch inference against a registered model."""

    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, Any]] = Field(min_length=1, max_length=1000)
    version: str | None = None
    stage: RegistryStage | None = None


class DeleteSuiteResponse(BaseModel):
    """Confirmation payload after removing a tracked experiment suite."""

    model_config = ConfigDict(extra="forbid")

    deleted: bool = True
    suite_id: str
