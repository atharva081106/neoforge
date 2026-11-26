"""Pure domain schemas for Phase 6 benchmarking and model optimization."""

import math
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

RECORD_SCHEMA_VERSION: Final[str] = "1.0"


def _check_finite(value: float | None, name: str) -> float | None:
    if value is not None and not math.isfinite(value):
        raise ValueError(f"{name} must be finite when not None.")
    return value


class BenchmarkProtocolConfig(BaseModel):
    """Explicit repeatable latency, size, and memory measurement protocol."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    batch_size: int = Field(default=1, ge=1, le=4096)
    warmup_runs: int = Field(default=20, ge=0, le=1000)
    measurement_runs: int = Field(default=100, ge=5, le=5000)
    thread_count: int = Field(default=1, ge=1, le=32)


class RuntimeBenchmarkResult(BaseModel):
    """Measured inference runtime, size, and memory profile for one artifact variant."""

    model_config = ConfigDict(extra="forbid")

    variant_name: str = Field(min_length=1)
    runtime_backend: str = Field(min_length=1)
    protocol: BenchmarkProtocolConfig
    hardware_summary: str = Field(min_length=1)
    serialized_size_bytes: int = Field(ge=0)
    serialized_model_size_mb: float = Field(ge=0.0)
    cold_start_ms: float = Field(ge=0.0)
    warm_mean_ms: float = Field(ge=0.0)
    warm_p50_ms: float = Field(ge=0.0)
    warm_p95_ms: float = Field(ge=0.0)
    warm_p99_ms: float = Field(ge=0.0)
    throughput_rows_per_sec: float = Field(ge=0.0)
    peak_tracemalloc_mb: float = Field(ge=0.0)
    process_rss_mb: float = Field(ge=0.0)
    input_shape: str = Field(min_length=1)

    @field_validator(
        "serialized_model_size_mb",
        "cold_start_ms",
        "warm_mean_ms",
        "warm_p50_ms",
        "warm_p95_ms",
        "warm_p99_ms",
        "throughput_rows_per_sec",
        "peak_tracemalloc_mb",
        "process_rss_mb",
    )
    @classmethod
    def _validate_finite(cls, value: float) -> float:
        res = _check_finite(value, "RuntimeBenchmarkResult metric")
        assert res is not None
        return res


class OptimizationOutcome(BaseModel):
    """Measured comparison of one optimization strategy against the baseline artifact."""

    model_config = ConfigDict(extra="forbid")

    strategy: str = Field(min_length=1)
    status: Literal["APPLIED", "UNSUPPORTED", "FAILED", "REJECTED"]
    accepted: bool
    artifact_paths: list[str] = Field(default_factory=list)
    artifact_sha256s: dict[str, str] = Field(default_factory=dict)
    max_abs_prob_diff: float | None = Field(default=None, ge=0.0)
    validation_primary_metric: float | None = None
    size_reduction_pct: float | None = None
    p95_speedup_ratio: float | None = None
    benchmark: RuntimeBenchmarkResult | None = None
    reason: str = Field(min_length=1)

    @field_validator(
        "max_abs_prob_diff",
        "validation_primary_metric",
        "size_reduction_pct",
        "p95_speedup_ratio",
    )
    @classmethod
    def _validate_opt_floats(cls, value: float | None) -> float | None:
        return _check_finite(value, "OptimizationOutcome metric")


class BenchmarkComparisonReport(BaseModel):
    """Complete Phase 6 optimization and benchmark comparison report for one experiment."""

    model_config = ConfigDict(extra="forbid")

    schema_version: StrictStr = RECORD_SCHEMA_VERSION
    experiment_id: str = Field(min_length=1)
    model_family: str = Field(min_length=1)
    primary_metric_name: str = Field(min_length=1)
    baseline_benchmark: RuntimeBenchmarkResult
    optimizations: list[OptimizationOutcome] = Field(default_factory=list)
    best_accepted_variant: str = Field(min_length=1)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if value != RECORD_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version '{value}'. Expected '{RECORD_SCHEMA_VERSION}'."
            )
        return value
