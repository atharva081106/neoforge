"""Unit tests for Phase 6 benchmarking and optimization domain schemas."""

import math

import pytest
from pydantic import ValidationError

from neuroforge.domain import (
    BenchmarkComparisonReport,
    BenchmarkProtocolConfig,
    OptimizationOutcome,
    RuntimeBenchmarkResult,
)
from neuroforge.domain.experiment import RECORD_SCHEMA_VERSION


def _sample_runtime_benchmark() -> RuntimeBenchmarkResult:
    return RuntimeBenchmarkResult(
        variant_name="baseline_joblib",
        runtime_backend="joblib_sklearn",
        protocol=BenchmarkProtocolConfig(),
        hardware_summary="Windows AMD64 | cpu_count=8 | ram_gb=16.0 | python=3.11.15",
        serialized_size_bytes=2048,
        serialized_model_size_mb=2048 / (1024 * 1024),
        cold_start_ms=12.5,
        warm_mean_ms=1.8,
        warm_p50_ms=1.7,
        warm_p95_ms=2.4,
        warm_p99_ms=2.9,
        throughput_rows_per_sec=555.5,
        peak_tracemalloc_mb=0.05,
        process_rss_mb=120.0,
        input_shape="(1, 6)",
    )


def test_benchmark_protocol_config_defaults_bounds_and_immutability() -> None:
    cfg = BenchmarkProtocolConfig()
    assert cfg.batch_size == 1
    assert cfg.warmup_runs == 20
    assert cfg.measurement_runs == 100
    assert cfg.thread_count == 1

    with pytest.raises(ValidationError):
        cfg.batch_size = 4  # type: ignore[misc]

    with pytest.raises(ValidationError):
        BenchmarkProtocolConfig(extra_field=1)  # type: ignore[call-arg]

    for kwargs in (
        {"batch_size": 0},
        {"batch_size": 4097},
        {"warmup_runs": -1},
        {"warmup_runs": 1001},
        {"measurement_runs": 4},
        {"measurement_runs": 5001},
        {"thread_count": 0},
        {"thread_count": 33},
    ):
        with pytest.raises(ValidationError):
            BenchmarkProtocolConfig(**kwargs)


def test_runtime_benchmark_result_round_trip_and_constraints() -> None:
    bench = _sample_runtime_benchmark()
    restored = RuntimeBenchmarkResult.model_validate_json(bench.model_dump_json())
    assert restored == bench

    with pytest.raises(ValidationError):
        RuntimeBenchmarkResult.model_validate({**bench.model_dump(), "serialized_size_bytes": -1})

    for empty_field in ("variant_name", "runtime_backend", "hardware_summary", "input_shape"):
        with pytest.raises(ValidationError):
            RuntimeBenchmarkResult.model_validate({**bench.model_dump(), empty_field: ""})

    with pytest.raises(ValidationError):
        RuntimeBenchmarkResult.model_validate({**bench.model_dump(), "unexpected": 1})


@pytest.mark.parametrize(
    "field_name",
    [
        "serialized_model_size_mb",
        "cold_start_ms",
        "warm_mean_ms",
        "warm_p50_ms",
        "warm_p95_ms",
        "warm_p99_ms",
        "throughput_rows_per_sec",
        "peak_tracemalloc_mb",
        "process_rss_mb",
    ],
)
@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_runtime_benchmark_result_rejects_non_finite_metrics(
    field_name: str,
    bad_value: float,
) -> None:
    payload = _sample_runtime_benchmark().model_dump()
    payload[field_name] = bad_value
    if math.isinf(bad_value) and bad_value > 0:
        with pytest.raises(ValidationError, match="finite"):
            RuntimeBenchmarkResult.model_validate(payload)
    else:
        with pytest.raises(ValidationError):
            RuntimeBenchmarkResult.model_validate(payload)


def test_optimization_outcome_statuses_and_finite_validation() -> None:
    bench = _sample_runtime_benchmark()
    for status in ("APPLIED", "UNSUPPORTED", "FAILED", "REJECTED"):
        outcome = OptimizationOutcome(
            strategy="onnx_runtime",
            status=status,
            accepted=(status == "APPLIED"),
            artifact_paths=["optimized/model.onnx"] if status == "APPLIED" else [],
            artifact_sha256s={"optimized/model.onnx": "abc123"} if status == "APPLIED" else {},
            max_abs_prob_diff=1e-7 if status == "APPLIED" else None,
            validation_primary_metric=0.82 if status == "APPLIED" else None,
            size_reduction_pct=-12.5 if status == "REJECTED" else 40.0,
            p95_speedup_ratio=1.5 if status == "APPLIED" else None,
            benchmark=bench if status == "APPLIED" else None,
            reason=f"Outcome for {status}",
        )
        assert outcome.status == status

    with pytest.raises(ValidationError):
        OptimizationOutcome(
            strategy="onnx_runtime",
            status="UNKNOWN",  # type: ignore[arg-type]
            accepted=False,
            reason="Bad status",
        )

    with pytest.raises(ValidationError):
        OptimizationOutcome(
            strategy="joblib_zlib",
            status="APPLIED",
            accepted=False,
            max_abs_prob_diff=-1e-6,
            reason="Negative diff",
        )

    with pytest.raises(ValidationError):
        OptimizationOutcome(
            strategy="",
            status="FAILED",
            accepted=False,
            reason="Empty strategy",
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "max_abs_prob_diff",
        "validation_primary_metric",
        "size_reduction_pct",
        "p95_speedup_ratio",
    ],
)
@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_optimization_outcome_rejects_non_finite_metrics(
    field_name: str,
    bad_value: float,
) -> None:
    kwargs: dict[str, object] = {
        "strategy": "onnx_runtime",
        "status": "APPLIED",
        "accepted": True,
        "reason": "Applied",
    }
    kwargs[field_name] = bad_value
    if field_name == "max_abs_prob_diff" and not (math.isinf(bad_value) and bad_value > 0):
        with pytest.raises(ValidationError):
            OptimizationOutcome(**kwargs)  # type: ignore[arg-type]
    else:
        with pytest.raises(ValidationError, match="finite"):
            OptimizationOutcome(**kwargs)  # type: ignore[arg-type]


def test_benchmark_comparison_report_schema_version_and_round_trip() -> None:
    baseline = _sample_runtime_benchmark()
    outcome = OptimizationOutcome(
        strategy="joblib_zlib",
        status="APPLIED",
        accepted=True,
        artifact_paths=["optimized/model_zlib.joblib"],
        artifact_sha256s={"optimized/model_zlib.joblib": "deadbeef"},
        max_abs_prob_diff=0.0,
        validation_primary_metric=0.85,
        size_reduction_pct=50.0,
        p95_speedup_ratio=1.05,
        benchmark=baseline.model_copy(update={"variant_name": "joblib_zlib"}),
        reason="Accepted joblib_zlib.",
    )
    report = BenchmarkComparisonReport(
        experiment_id="exp_001_random_forest",
        model_family="random_forest",
        primary_metric_name="roc_auc",
        baseline_benchmark=baseline,
        optimizations=[outcome],
        best_accepted_variant="joblib_zlib",
        limitations=["Local single-machine CPU benchmark."],
    )
    assert report.schema_version == RECORD_SCHEMA_VERSION
    restored = BenchmarkComparisonReport.model_validate_json(report.model_dump_json())
    assert restored == report

    for bad_version in ("2.0", "0.9", "", 1.0):
        with pytest.raises(ValidationError):
            BenchmarkComparisonReport.model_validate(
                {**report.model_dump(), "schema_version": bad_version}
            )

    with pytest.raises(ValidationError):
        BenchmarkComparisonReport.model_validate({**report.model_dump(), "extra_field": True})
