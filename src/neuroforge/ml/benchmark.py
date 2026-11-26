"""Deterministic inference benchmarking for joblib pipelines and ONNX runtime bundles."""

from __future__ import annotations

import os
import platform
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits

from neuroforge.domain.benchmark import BenchmarkProtocolConfig, RuntimeBenchmarkResult
from neuroforge.domain.errors import ArtifactIntegrityError, TrainingError
from neuroforge.domain.experiment import ArtifactManifest
from neuroforge.storage.artifacts import load_verified_model_artifact


def _validate_protocol(protocol: BenchmarkProtocolConfig | None) -> BenchmarkProtocolConfig:
    if protocol is None:
        return BenchmarkProtocolConfig()
    if not isinstance(protocol, BenchmarkProtocolConfig):
        raise TrainingError(
            f"protocol must be a BenchmarkProtocolConfig; got {type(protocol).__name__}."
        )
    return protocol


def _validate_variant_name(variant_name: str) -> str:
    if not isinstance(variant_name, str) or not variant_name.strip():
        raise TrainingError("variant_name must be a non-empty string.")
    return variant_name.strip()


def _prepare_batch_frame(X_sample: pd.DataFrame, batch_size: int) -> pd.DataFrame:
    """Slice or cleanly tile X_sample to exact batch_size rows while preserving dtypes."""
    if not isinstance(X_sample, pd.DataFrame):
        raise TrainingError(f"X_sample must be a pandas DataFrame; got {type(X_sample).__name__}.")
    if len(X_sample) == 0:
        raise TrainingError("X_sample must contain at least one row for benchmarking.")
    if X_sample.shape[1] == 0:
        raise TrainingError("X_sample must contain at least one feature column for benchmarking.")

    if len(X_sample) >= batch_size:
        return X_sample.iloc[:batch_size].reset_index(drop=True)

    indices = [idx % len(X_sample) for idx in range(batch_size)]
    return X_sample.iloc[indices].reset_index(drop=True)


def _collect_hardware_summary() -> str:
    """Capture concise local CPU, RAM, OS, and Python context for benchmark provenance."""
    cpu_count = os.cpu_count() or 0
    total_ram_gb = psutil.virtual_memory().total / (1024**3)
    arch = platform.machine() or "unknown"
    system = platform.system() or "unknown"
    return (
        f"{system} {arch} | cpu_count={cpu_count} | "
        f"ram_gb={total_ram_gb:.1f} | python={platform.python_version()}"
    )


def _to_float32_dense(transformed: Any) -> np.ndarray:
    """Convert transformed preprocessor output into a dense float32 numpy array for ORT."""
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    arr = np.asarray(transformed, dtype=np.float32)
    if arr.ndim != 2:
        raise TrainingError(f"Expected 2D transformed feature array for ONNX; got {arr.shape!r}.")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _measure_peak_tracemalloc_mb(infer_once: Callable[[], Any]) -> float:
    """Measure peak Python allocation delta (MB) outside the timed latency loop.

    Running tracemalloc during perf_counter_ns timing slows Python allocations ~3.5x,
    so memory tracking runs in a separate pass after timed measurements complete.
    """
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        baseline_current, _ = tracemalloc.get_traced_memory()
        if was_tracing:
            tracemalloc.reset_peak()
        infer_once()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    delta_bytes = max(0, peak_bytes - baseline_current)
    return float(delta_bytes / (1024 * 1024))


def _compute_latency_stats(
    latencies_ms: list[float],
    batch_size: int,
) -> tuple[float, float, float, float, float]:
    """Compute mean, p50, p95, p99 latencies (ms) and throughput (rows/sec)."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    p99_ms = float(np.percentile(arr, 99))
    throughput = (batch_size * 1000.0) / mean_ms if mean_ms > 0.0 else 0.0
    return mean_ms, p50_ms, p95_ms, p99_ms, throughput


def _measure_runtime_profile(
    *,
    load_and_first_infer: Callable[[], Callable[[], Any]],
    variant_name: str,
    runtime_backend: str,
    protocol: BenchmarkProtocolConfig,
    serialized_size_bytes: int,
    input_shape: str,
) -> RuntimeBenchmarkResult:
    """Execute cold-start, warmup, timed inference, and memory measurement under thread limits."""
    with threadpool_limits(limits=protocol.thread_count):
        cold_start_ns = time.perf_counter_ns()
        infer_once = load_and_first_infer()
        cold_end_ns = time.perf_counter_ns()
        cold_start_ms = max(0.0, (cold_end_ns - cold_start_ns) / 1_000_000.0)

        for _ in range(protocol.warmup_runs):
            infer_once()

        latencies_ms: list[float] = []
        for _ in range(protocol.measurement_runs):
            start_ns = time.perf_counter_ns()
            infer_once()
            end_ns = time.perf_counter_ns()
            latencies_ms.append(max(0.0, (end_ns - start_ns) / 1_000_000.0))

        peak_tracemalloc_mb = _measure_peak_tracemalloc_mb(infer_once)

    process_rss_mb = float(psutil.Process().memory_info().rss / (1024 * 1024))
    mean_ms, p50_ms, p95_ms, p99_ms, throughput = _compute_latency_stats(
        latencies_ms,
        protocol.batch_size,
    )
    return RuntimeBenchmarkResult(
        variant_name=variant_name,
        runtime_backend=runtime_backend,
        protocol=protocol,
        hardware_summary=_collect_hardware_summary(),
        serialized_size_bytes=serialized_size_bytes,
        serialized_model_size_mb=serialized_size_bytes / (1024 * 1024),
        cold_start_ms=cold_start_ms,
        warm_mean_ms=mean_ms,
        warm_p50_ms=p50_ms,
        warm_p95_ms=p95_ms,
        warm_p99_ms=p99_ms,
        throughput_rows_per_sec=throughput,
        peak_tracemalloc_mb=peak_tracemalloc_mb,
        process_rss_mb=process_rss_mb,
        input_shape=input_shape,
    )


def benchmark_joblib_pipeline(
    artifact_path: Path,
    X_sample: pd.DataFrame,
    *,
    manifest: ArtifactManifest | None = None,
    experiment_dir: Path | None = None,
    variant_name: str = "baseline_joblib",
    protocol: BenchmarkProtocolConfig | None = None,
) -> RuntimeBenchmarkResult:
    """Benchmark serialized scikit-learn pipeline load + predict_proba inference path."""
    active_protocol = _validate_protocol(protocol)
    resolved_variant = _validate_variant_name(variant_name)
    batch_df = _prepare_batch_frame(X_sample, active_protocol.batch_size)

    if (manifest is None) != (experiment_dir is None):
        raise TrainingError(
            "Both manifest and experiment_dir must be provided together for verified loading."
        )

    artifact_file = Path(artifact_path)
    if manifest is not None and experiment_dir is not None:
        exp_dir = Path(experiment_dir)
        expected_path = (exp_dir.resolve() / manifest.relative_path).resolve()
        if artifact_file.resolve() != expected_path:
            raise ArtifactIntegrityError(
                f"artifact_path '{artifact_file}' does not match manifest path '{expected_path}'."
            )
        serialized_size_bytes = manifest.size_bytes
    else:
        if not artifact_file.is_file():
            raise TrainingError(f"Joblib artifact file not found: '{artifact_file}'.")
        serialized_size_bytes = artifact_file.stat().st_size

    def _load_and_first_infer() -> Callable[[], Any]:
        if manifest is not None and experiment_dir is not None:
            pipeline = load_verified_model_artifact(experiment_dir, manifest)
        else:
            pipeline = joblib.load(artifact_file)
        if not hasattr(pipeline, "predict_proba"):
            raise TrainingError("Loaded joblib artifact must expose predict_proba().")
        pipeline.predict_proba(batch_df)
        return lambda: pipeline.predict_proba(batch_df)

    return _measure_runtime_profile(
        load_and_first_infer=_load_and_first_infer,
        variant_name=resolved_variant,
        runtime_backend="joblib_sklearn",
        protocol=active_protocol,
        serialized_size_bytes=serialized_size_bytes,
        input_shape=f"({active_protocol.batch_size}, {batch_df.shape[1]})",
    )


def benchmark_onnx_bundle(
    preprocessor_path: Path,
    onnx_path: Path,
    X_sample: pd.DataFrame,
    *,
    variant_name: str = "onnx_runtime",
    protocol: BenchmarkProtocolConfig | None = None,
) -> RuntimeBenchmarkResult:
    """Benchmark full preprocessor.transform + ORT InferenceSession.run inference path."""
    active_protocol = _validate_protocol(protocol)
    resolved_variant = _validate_variant_name(variant_name)
    batch_df = _prepare_batch_frame(X_sample, active_protocol.batch_size)

    pre_file = Path(preprocessor_path)
    onnx_file = Path(onnx_path)
    if not pre_file.is_file():
        raise TrainingError(f"Preprocessor artifact file not found: '{pre_file}'.")
    if not onnx_file.is_file():
        raise TrainingError(f"ONNX model artifact file not found: '{onnx_file}'.")

    serialized_size_bytes = pre_file.stat().st_size + onnx_file.stat().st_size

    def _load_and_first_infer() -> Callable[[], Any]:
        preprocessor = joblib.load(pre_file)
        if not hasattr(preprocessor, "transform"):
            raise TrainingError("Loaded preprocessor artifact must expose transform().")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = active_protocol.thread_count
        sess_options.inter_op_num_threads = 1

        session = ort.InferenceSession(
            str(onnx_file),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        inputs = session.get_inputs()
        if not inputs:
            raise TrainingError(f"ONNX model '{onnx_file}' exposes no input tensors.")
        input_name = inputs[0].name

        def _run_end_to_end() -> Any:
            features = _to_float32_dense(preprocessor.transform(batch_df))
            return session.run(None, {input_name: features})

        _run_end_to_end()
        return _run_end_to_end

    return _measure_runtime_profile(
        load_and_first_infer=_load_and_first_infer,
        variant_name=resolved_variant,
        runtime_backend="onnx_runtime",
        protocol=active_protocol,
        serialized_size_bytes=serialized_size_bytes,
        input_shape=f"({active_protocol.batch_size}, {batch_df.shape[1]})",
    )
