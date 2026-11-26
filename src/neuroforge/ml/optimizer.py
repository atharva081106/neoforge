"""Validation-only model optimization, parity checks, and acceptance evaluation (Phase 6)."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import io
import math
import numbers
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from onnxruntime.quantization import QuantType, quantize_dynamic
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from neuroforge.domain.benchmark import (
    BenchmarkComparisonReport,
    BenchmarkProtocolConfig,
    OptimizationOutcome,
    RuntimeBenchmarkResult,
)
from neuroforge.domain.config import ObjectiveConfig
from neuroforge.domain.errors import ArtifactIntegrityError, TrainingError
from neuroforge.domain.experiment import ArtifactManifest, EvaluationReport
from neuroforge.domain.metrics import compute_binary_metrics
from neuroforge.domain.selection import evaluate_constraints
from neuroforge.ml.benchmark import benchmark_joblib_pipeline, benchmark_onnx_bundle
from neuroforge.ml.trainer import predict_positive_probabilities
from neuroforge.storage.artifacts import load_verified_model_artifact
from neuroforge.storage.experiment_store import atomic_write_json

_HASH_CHUNK_BYTES = 65536
_UNIT_INTERVAL_EPS = 1e-12
_QUANTIZABLE_OPS = frozenset({"MatMul", "Conv"})

_BENCHMARK_LIMITATIONS: tuple[str, ...] = (
    "Benchmark measurements reflect local single-machine CPU runtime conditions and may vary "
    "with background load, thermal throttling, and OS scheduling.",
    "ONNX export covers the fitted estimator paired with preprocessor.joblib; preprocessing steps "
    "including FunctionTransformer remain executed in Python/scikit-learn (D-025).",
    "Optimization parity, quality, and constraint checks evaluate strictly on validation split "
    "(X_val, y_val); the held-out test split remains protected (D-017).",
    "SHA-256 digests verify artifact integrity against corruption or tampering only; joblib "
    "artifacts are only safe to load from trusted local runs (D-018).",
)


def _validate_positive_finite(value: float, name: str, *, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TrainingError(f"{name} must be a finite real number.")
    as_float = float(value)
    if not math.isfinite(as_float):
        raise TrainingError(f"{name} must be finite; got {as_float!r}.")
    if allow_zero and as_float < 0.0:
        raise TrainingError(f"{name} must be >= 0.0; got {as_float!r}.")
    if not allow_zero and as_float <= 0.0:
        raise TrainingError(f"{name} must be > 0.0; got {as_float!r}.")
    return as_float


def _prepare_validation_target(y_val: pd.Series, expected_rows: int) -> list[int]:
    """Validate binary validation target series (0/1 ints) into a positional list."""
    if not isinstance(y_val, pd.Series):
        raise TrainingError(f"y_val must be a pandas Series; got {type(y_val).__name__}.")
    if len(y_val) != expected_rows:
        raise TrainingError(
            f"Length mismatch: X_val has {expected_rows} rows, y_val has {len(y_val)}."
        )
    if len(y_val) == 0:
        raise TrainingError("y_val must not be empty.")
    if y_val.isna().any():
        raise TrainingError("y_val must not contain missing values.")

    values: list[int] = []
    for idx, val in enumerate(y_val.tolist()):
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, numbers.Integral):
            raise TrainingError(
                f"y_val[{idx}] must be integer 0 or 1; got {type(val).__name__} ({val!r})."
            )
        int_val = int(val)
        if int_val not in (0, 1):
            raise TrainingError(f"y_val[{idx}] must be 0 or 1; got {int_val}.")
        values.append(int_val)
    return values


def _summarize_exception(exc: BaseException, max_len: int = 300) -> str:
    """Return a concise single-line exception summary without dumping giant attributes."""
    raw = " ".join(str(exc).split())
    if not raw:
        return type(exc).__name__
    if len(raw) <= max_len:
        return raw
    return raw[: max_len - 3] + "..."


def _compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_bytes(data: bytes, target_path: Path) -> str:
    """Atomically write raw bytes to target_path and return SHA-256 hex digest."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(data)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise
    return hashlib.sha256(data).hexdigest()


def _atomic_write_joblib(obj: Any, target_path: Path, *, compress: Any = 0) -> str:
    """Atomically serialize obj with joblib to target_path and return SHA-256 hex digest."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            joblib.dump(obj, tmp_file, compress=compress)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise
    return _compute_file_sha256(target)


def _load_verified_joblib(target_path: Path, expected_sha256: str) -> Any:
    """Verify SHA-256 digest of a locally written joblib file before deserializing."""
    raw_bytes = target_path.read_bytes()
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if not hmac.compare_digest(actual_sha256.lower(), expected_sha256.lower()):
        raise ArtifactIntegrityError(
            f"Optimized joblib SHA-256 mismatch for '{target_path}': "
            f"expected {expected_sha256}, found {actual_sha256}."
        )
    return joblib.load(io.BytesIO(raw_bytes))


def _relative_posix(path: Path, base_dir: Path) -> str:
    return path.resolve().relative_to(base_dir.resolve()).as_posix()


def _to_float32_dense(transformed: Any) -> np.ndarray:
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    arr = np.asarray(transformed, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise TrainingError(f"Expected non-empty 2D transformed feature array; got {arr.shape!r}.")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _resolve_positive_class_index(pipeline: Pipeline) -> int:
    classes = list(getattr(pipeline, "classes_", []))
    matching = [
        idx for idx, cls in enumerate(classes) if cls == 1 and not isinstance(cls, (bool, np.bool_))
    ]
    if not matching:
        raise TrainingError(f"Positive label 1 not found in fitted pipeline classes {classes!r}.")
    return matching[0]


def _predict_ort_probabilities(
    onnx_path: Path,
    X_transformed_f32: np.ndarray,
    *,
    positive_col_idx: int,
    thread_count: int,
) -> list[float]:
    """Run ONNX Runtime session on preprocessed float32 features and return class-1 probs."""
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.intra_op_num_threads = thread_count
    sess_options.inter_op_num_threads = 1

    with threadpool_limits(limits=thread_count):
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        inputs = session.get_inputs()
        if not inputs:
            raise TrainingError(f"ONNX model '{onnx_path}' exposes no inputs.")
        input_name = inputs[0].name
        outputs = session.run(None, {input_name: X_transformed_f32})

    output_names = [out.name for out in session.get_outputs()]
    if "probabilities" in output_names:
        prob_output_idx = output_names.index("probabilities")
    elif len(outputs) > 1:
        prob_output_idx = 1
    elif len(outputs) == 1:
        prob_output_idx = 0
    else:
        raise TrainingError(f"ONNX model '{onnx_path}' produced no outputs.")

    prob_matrix = np.asarray(outputs[prob_output_idx], dtype=np.float64)
    if prob_matrix.ndim != 2 or positive_col_idx >= prob_matrix.shape[1]:
        raise TrainingError(
            f"Unexpected ONNX probability output shape {prob_matrix.shape!r} "
            f"for positive_col_idx={positive_col_idx}."
        )

    probabilities: list[float] = []
    for idx, raw_prob in enumerate(prob_matrix[:, positive_col_idx]):
        prob = float(raw_prob)
        if not math.isfinite(prob):
            raise TrainingError(f"Non-finite ONNX probability at row {idx}: {prob!r}.")
        if -_UNIT_INTERVAL_EPS <= prob < 0.0:
            prob = 0.0
        elif 1.0 < prob <= 1.0 + _UNIT_INTERVAL_EPS:
            prob = 1.0
        elif not (0.0 <= prob <= 1.0):
            raise TrainingError(f"ONNX probability out of [0.0, 1.0] at row {idx}: {prob!r}.")
        probabilities.append(prob)
    return probabilities


def _compute_max_abs_diff(ref_probs: Sequence[float], cand_probs: Sequence[float]) -> float:
    ref_arr = np.asarray(ref_probs, dtype=np.float64)
    cand_arr = np.asarray(cand_probs, dtype=np.float64)
    if ref_arr.shape != cand_arr.shape:
        raise TrainingError(
            f"Probability vector shape mismatch: baseline {ref_arr.shape} vs {cand_arr.shape}."
        )
    return float(np.max(np.abs(ref_arr - cand_arr)))


def _evaluate_acceptance_outcome(
    *,
    strategy: str,
    status: Literal["APPLIED", "UNSUPPORTED", "FAILED", "REJECTED"],
    artifact_paths: list[str],
    artifact_sha256s: dict[str, str],
    max_abs_prob_diff: float,
    candidate_report: EvaluationReport,
    candidate_benchmark: RuntimeBenchmarkResult,
    baseline_benchmark: RuntimeBenchmarkResult,
    baseline_primary_val: float | None,
    objective: ObjectiveConfig,
    max_prob_diff_tolerance: float,
    max_quality_drop: float,
    max_regression_ratio: float,
) -> OptimizationOutcome:
    """Apply deterministic Phase 6 parity, quality, constraint, and tradeoff acceptance rules."""
    base_bytes = baseline_benchmark.serialized_size_bytes
    cand_bytes = candidate_benchmark.serialized_size_bytes
    if base_bytes > 0:
        size_reduction_pct: float | None = ((base_bytes - cand_bytes) / base_bytes) * 100.0
    elif cand_bytes == 0:
        size_reduction_pct = 0.0
    else:
        size_reduction_pct = None

    p95_speedup_ratio: float | None = (
        baseline_benchmark.warm_p95_ms / candidate_benchmark.warm_p95_ms
        if candidate_benchmark.warm_p95_ms > 0.0
        else None
    )

    cand_primary_mv = candidate_report.metrics.get(objective.metric)
    cand_primary_val = cand_primary_mv.value if cand_primary_mv is not None else None

    rejection_reasons: list[str] = []
    if status != "APPLIED":
        rejection_reasons.append(f"status='{status}' != 'APPLIED'")

    if max_abs_prob_diff > max_prob_diff_tolerance:
        rejection_reasons.append(
            f"max_abs_prob_diff={max_abs_prob_diff:.3e} exceeds tolerance "
            f"{max_prob_diff_tolerance:.3e}"
        )

    constraint_evals = evaluate_constraints(candidate_report, objective.constraints)
    failed_constraints = [item for item in constraint_evals if not item.passed]
    if failed_constraints:
        details = "; ".join(
            item.reason or f"{item.metric} {item.operator} {item.threshold}"
            for item in failed_constraints
        )
        rejection_reasons.append(f"failed constraint(s): {details}")

    if baseline_primary_val is None or cand_primary_val is None:
        rejection_reasons.append(
            f"primary metric '{objective.metric}' is undefined on validation split"
        )
    else:
        quality_drop = (
            baseline_primary_val - cand_primary_val
            if objective.direction == "maximize"
            else cand_primary_val - baseline_primary_val
        )
        if quality_drop > max_quality_drop:
            rejection_reasons.append(
                f"{objective.metric} degraded by {quality_drop:.6g} > "
                f"max_quality_drop={max_quality_drop:.6g}"
            )

    faster_p95 = candidate_benchmark.warm_p95_ms < baseline_benchmark.warm_p95_ms
    smaller_size = (
        candidate_benchmark.serialized_model_size_mb < baseline_benchmark.serialized_model_size_mb
    )
    if not (faster_p95 or smaller_size):
        rejection_reasons.append(
            "neither warm_p95_ms nor serialized_model_size_mb improved over baseline"
        )

    if baseline_benchmark.warm_p95_ms > 0.0:
        latency_ratio = candidate_benchmark.warm_p95_ms / baseline_benchmark.warm_p95_ms
    elif candidate_benchmark.warm_p95_ms == 0.0:
        latency_ratio = 1.0
    else:
        latency_ratio = float("inf")

    if baseline_benchmark.serialized_model_size_mb > 0.0:
        size_ratio = (
            candidate_benchmark.serialized_model_size_mb
            / baseline_benchmark.serialized_model_size_mb
        )
    elif candidate_benchmark.serialized_model_size_mb == 0.0:
        size_ratio = 1.0
    else:
        size_ratio = float("inf")

    if latency_ratio > max_regression_ratio:
        rejection_reasons.append(
            f"warm_p95_ms regression ratio {latency_ratio:.3f}x > "
            f"max_regression_ratio={max_regression_ratio:.3f}x"
        )
    if size_ratio > max_regression_ratio:
        rejection_reasons.append(
            f"serialized_model_size_mb regression ratio {size_ratio:.3f}x > "
            f"max_regression_ratio={max_regression_ratio:.3f}x"
        )

    accepted = len(rejection_reasons) == 0
    if accepted:
        speedup_str = f"{p95_speedup_ratio:.2f}x" if p95_speedup_ratio is not None else "n/a"
        size_str = f"{size_reduction_pct:.1f}%" if size_reduction_pct is not None else "n/a"
        reason = (
            f"Accepted '{strategy}': max_abs_prob_diff={max_abs_prob_diff:.3e}, "
            f"{objective.metric}={cand_primary_val:.6g}, "
            f"size_reduction={size_str}, p95_speedup={speedup_str}."
        )
    else:
        reason = f"Rejected '{strategy}': {'; '.join(rejection_reasons)}."

    return OptimizationOutcome(
        strategy=strategy,
        status=status,
        accepted=accepted,
        artifact_paths=artifact_paths,
        artifact_sha256s=artifact_sha256s,
        max_abs_prob_diff=max_abs_prob_diff,
        validation_primary_metric=cand_primary_val,
        size_reduction_pct=size_reduction_pct,
        p95_speedup_ratio=p95_speedup_ratio,
        benchmark=candidate_benchmark,
        reason=reason,
    )


def _evaluate_joblib_zlib(
    *,
    exp_dir: Path,
    optimized_dir: Path,
    baseline_pipeline: Pipeline,
    baseline_benchmark: RuntimeBenchmarkResult,
    baseline_primary_val: float | None,
    sk_probs: list[float],
    X_val: pd.DataFrame,
    y_val_bin: list[int],
    objective: ObjectiveConfig,
    positive_class: str,
    threshold: float,
    protocol: BenchmarkProtocolConfig,
    max_prob_diff_tolerance: float,
    max_quality_drop: float,
    max_regression_ratio: float,
) -> OptimizationOutcome:
    zlib_path = optimized_dir / "model_zlib.joblib"
    rel_path = _relative_posix(zlib_path, exp_dir)
    try:
        sha256_hex = _atomic_write_joblib(baseline_pipeline, zlib_path, compress=("zlib", 3))
        loaded_zlib = _load_verified_joblib(zlib_path, sha256_hex)
        zlib_probs = predict_positive_probabilities(loaded_zlib, X_val, positive_label=1)
        max_diff = _compute_max_abs_diff(sk_probs, zlib_probs)
        cand_report = compute_binary_metrics(
            y_val_bin,
            zlib_probs,
            split="validation",
            positive_class=positive_class,
            threshold=threshold,
        )
        cand_bench = benchmark_joblib_pipeline(
            zlib_path,
            X_val,
            variant_name="joblib_zlib",
            protocol=protocol,
        )
    except Exception as exc:
        return OptimizationOutcome(
            strategy="joblib_zlib",
            status="FAILED",
            accepted=False,
            reason=(
                f"joblib_zlib optimization failed: {type(exc).__name__}: "
                f"{_summarize_exception(exc)}"
            ),
        )

    return _evaluate_acceptance_outcome(
        strategy="joblib_zlib",
        status="APPLIED",
        artifact_paths=[rel_path],
        artifact_sha256s={rel_path: sha256_hex},
        max_abs_prob_diff=max_diff,
        candidate_report=cand_report,
        candidate_benchmark=cand_bench,
        baseline_benchmark=baseline_benchmark,
        baseline_primary_val=baseline_primary_val,
        objective=objective,
        max_prob_diff_tolerance=max_prob_diff_tolerance,
        max_quality_drop=max_quality_drop,
        max_regression_ratio=max_regression_ratio,
    )


def _evaluate_onnx_runtime(
    *,
    exp_dir: Path,
    optimized_dir: Path,
    baseline_pipeline: Pipeline,
    baseline_benchmark: RuntimeBenchmarkResult,
    baseline_primary_val: float | None,
    sk_probs: list[float],
    X_val: pd.DataFrame,
    y_val_bin: list[int],
    model_family: str,
    objective: ObjectiveConfig,
    positive_class: str,
    threshold: float,
    protocol: BenchmarkProtocolConfig,
    max_prob_diff_tolerance: float,
    max_quality_drop: float,
    max_regression_ratio: float,
) -> tuple[
    OptimizationOutcome,
    Path | None,
    Path | None,
    str | None,
    np.ndarray | None,
    int | None,
]:
    if (
        not isinstance(baseline_pipeline, Pipeline)
        or "preprocessor" not in baseline_pipeline.named_steps
        or "model" not in baseline_pipeline.named_steps
    ):
        return (
            OptimizationOutcome(
                strategy="onnx_runtime",
                status="FAILED",
                accepted=False,
                reason=(
                    "ONNX export failed: baseline artifact must be an sklearn Pipeline with "
                    "'preprocessor' and 'model' steps."
                ),
            ),
            None,
            None,
            None,
            None,
            None,
        )

    preprocessor = baseline_pipeline.named_steps["preprocessor"]
    estimator = baseline_pipeline.named_steps["model"]
    try:
        positive_col_idx = _resolve_positive_class_index(baseline_pipeline)
        X_val_f32 = _to_float32_dense(preprocessor.transform(X_val))
    except Exception as exc:
        return (
            OptimizationOutcome(
                strategy="onnx_runtime",
                status="FAILED",
                accepted=False,
                reason=(
                    f"ONNX preprocessing failed for '{model_family}': "
                    f"{type(exc).__name__}: {_summarize_exception(exc)}"
                ),
            ),
            None,
            None,
            None,
            None,
            None,
        )

    try:
        onnx_model = convert_sklearn(
            estimator,
            initial_types=[("X", FloatTensorType([None, X_val_f32.shape[1]]))],
            options={id(estimator): {"zipmap": False}},
        )
    except Exception as exc:
        return (
            OptimizationOutcome(
                strategy="onnx_runtime",
                status="UNSUPPORTED",
                accepted=False,
                reason=(
                    f"ONNX export unsupported for '{model_family}': "
                    f"{type(exc).__name__}: {_summarize_exception(exc)}"
                ),
            ),
            None,
            None,
            None,
            None,
            None,
        )

    preprocessor_path = optimized_dir / "preprocessor.joblib"
    onnx_path = optimized_dir / "model.onnx"
    pre_rel = _relative_posix(preprocessor_path, exp_dir)
    onnx_rel = _relative_posix(onnx_path, exp_dir)

    try:
        pre_sha256 = _atomic_write_joblib(preprocessor, preprocessor_path, compress=("zlib", 3))
        onnx_sha256 = _atomic_write_bytes(onnx_model.SerializeToString(), onnx_path)
        ort_probs = _predict_ort_probabilities(
            onnx_path,
            X_val_f32,
            positive_col_idx=positive_col_idx,
            thread_count=protocol.thread_count,
        )
        max_diff = _compute_max_abs_diff(sk_probs, ort_probs)
        cand_report = compute_binary_metrics(
            y_val_bin,
            ort_probs,
            split="validation",
            positive_class=positive_class,
            threshold=threshold,
        )
        cand_bench = benchmark_onnx_bundle(
            preprocessor_path,
            onnx_path,
            X_val,
            variant_name="onnx_runtime",
            protocol=protocol,
        )
    except Exception as exc:
        return (
            OptimizationOutcome(
                strategy="onnx_runtime",
                status="FAILED",
                accepted=False,
                reason=(
                    f"ONNX runtime verification/benchmark failed for '{model_family}': "
                    f"{type(exc).__name__}: {_summarize_exception(exc)}"
                ),
            ),
            None,
            None,
            None,
            None,
            None,
        )

    outcome = _evaluate_acceptance_outcome(
        strategy="onnx_runtime",
        status="APPLIED",
        artifact_paths=[pre_rel, onnx_rel],
        artifact_sha256s={pre_rel: pre_sha256, onnx_rel: onnx_sha256},
        max_abs_prob_diff=max_diff,
        candidate_report=cand_report,
        candidate_benchmark=cand_bench,
        baseline_benchmark=baseline_benchmark,
        baseline_primary_val=baseline_primary_val,
        objective=objective,
        max_prob_diff_tolerance=max_prob_diff_tolerance,
        max_quality_drop=max_quality_drop,
        max_regression_ratio=max_regression_ratio,
    )
    return outcome, preprocessor_path, onnx_path, pre_sha256, X_val_f32, positive_col_idx


def _evaluate_onnx_dynamic_quantization(
    *,
    exp_dir: Path,
    optimized_dir: Path,
    onnx_outcome: OptimizationOutcome,
    preprocessor_path: Path | None,
    onnx_path: Path | None,
    pre_sha256: str | None,
    X_val_f32: np.ndarray | None,
    positive_col_idx: int | None,
    baseline_benchmark: RuntimeBenchmarkResult,
    baseline_primary_val: float | None,
    sk_probs: list[float],
    X_val: pd.DataFrame,
    y_val_bin: list[int],
    model_family: str,
    objective: ObjectiveConfig,
    positive_class: str,
    threshold: float,
    protocol: BenchmarkProtocolConfig,
    max_prob_diff_tolerance: float,
    max_quality_drop: float,
    max_regression_ratio: float,
) -> OptimizationOutcome:
    if (
        onnx_path is None
        or not onnx_path.is_file()
        or preprocessor_path is None
        or pre_sha256 is None
        or X_val_f32 is None
        or positive_col_idx is None
    ):
        return OptimizationOutcome(
            strategy="onnx_dynamic_quantization",
            status="UNSUPPORTED",
            accepted=False,
            reason=(
                f"Dynamic quantization is unsupported for '{model_family}': no base model.onnx "
                f"graph was exported (onnx_runtime status={onnx_outcome.status})."
            ),
        )

    try:
        onnx_graph = onnx.load(str(onnx_path))
        ops = sorted({node.op_type for node in onnx_graph.graph.node})
    except Exception as exc:
        return OptimizationOutcome(
            strategy="onnx_dynamic_quantization",
            status="FAILED",
            accepted=False,
            reason=(
                f"Failed to inspect ONNX graph for dynamic quantization: "
                f"{type(exc).__name__}: {_summarize_exception(exc)}"
            ),
        )

    if not any(op in _QUANTIZABLE_OPS for op in ops):
        return OptimizationOutcome(
            strategy="onnx_dynamic_quantization",
            status="UNSUPPORTED",
            accepted=False,
            reason=(
                f"Dynamic quantization is unsupported for '{model_family}': ONNX graph "
                f"operators {ops} contain no MatMul/Conv nodes required by "
                "onnxruntime.quantization.quantize_dynamic (D-025)."
            ),
        )

    quant_path = optimized_dir / "model_quantized.onnx"
    pre_rel = _relative_posix(preprocessor_path, exp_dir)
    quant_rel = _relative_posix(quant_path, exp_dir)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=optimized_dir,
            prefix=f".{quant_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
        quantize_dynamic(
            model_input=str(onnx_path),
            model_output=str(tmp_path),
            weight_type=QuantType.QInt8,
        )
        os.replace(tmp_path, quant_path)
        quant_sha256 = _compute_file_sha256(quant_path)

        quant_probs = _predict_ort_probabilities(
            quant_path,
            X_val_f32,
            positive_col_idx=positive_col_idx,
            thread_count=protocol.thread_count,
        )
        max_diff = _compute_max_abs_diff(sk_probs, quant_probs)
        cand_report = compute_binary_metrics(
            y_val_bin,
            quant_probs,
            split="validation",
            positive_class=positive_class,
            threshold=threshold,
        )
        cand_bench = benchmark_onnx_bundle(
            preprocessor_path,
            quant_path,
            X_val,
            variant_name="onnx_dynamic_quantization",
            protocol=protocol,
        )
    except Exception as exc:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        return OptimizationOutcome(
            strategy="onnx_dynamic_quantization",
            status="FAILED",
            accepted=False,
            reason=(
                f"ONNX dynamic quantization failed: "
                f"{type(exc).__name__}: {_summarize_exception(exc)}"
            ),
        )

    return _evaluate_acceptance_outcome(
        strategy="onnx_dynamic_quantization",
        status="APPLIED",
        artifact_paths=[pre_rel, quant_rel],
        artifact_sha256s={pre_rel: pre_sha256, quant_rel: quant_sha256},
        max_abs_prob_diff=max_diff,
        candidate_report=cand_report,
        candidate_benchmark=cand_bench,
        baseline_benchmark=baseline_benchmark,
        baseline_primary_val=baseline_primary_val,
        objective=objective,
        max_prob_diff_tolerance=max_prob_diff_tolerance,
        max_quality_drop=max_quality_drop,
        max_regression_ratio=max_regression_ratio,
    )


def optimize_and_benchmark_experiment(
    experiment_dir: Path,
    *,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    model_family: str,
    objective: ObjectiveConfig,
    positive_class: str,
    threshold: float,
    manifest: ArtifactManifest,
    protocol: BenchmarkProtocolConfig | None = None,
    max_prob_diff_tolerance: float = 1e-4,
    max_quality_drop: float = 0.005,
    max_regression_ratio: float = 1.25,
) -> BenchmarkComparisonReport:
    """Optimize, parity-check, benchmark, and select variants strictly on (X_val, y_val)."""
    exp_dir = Path(experiment_dir)
    if not exp_dir.is_dir():
        raise TrainingError(f"experiment_dir does not exist or is not a directory: '{exp_dir}'.")
    if not isinstance(model_family, str) or not model_family.strip():
        raise TrainingError("model_family must be a non-empty string.")
    if not isinstance(objective, ObjectiveConfig):
        raise TrainingError(
            f"objective must be an ObjectiveConfig; got {type(objective).__name__}."
        )
    if not isinstance(positive_class, str) or not positive_class.strip():
        raise TrainingError("positive_class must be a non-empty string.")
    if not isinstance(manifest, ArtifactManifest):
        raise TrainingError(f"manifest must be an ArtifactManifest; got {type(manifest).__name__}.")

    threshold_f = _validate_positive_finite(threshold, "threshold", allow_zero=True)
    if not (0.0 <= threshold_f <= 1.0):
        raise TrainingError(f"threshold must be in [0.0, 1.0]; got {threshold_f!r}.")
    prob_tol = _validate_positive_finite(
        max_prob_diff_tolerance,
        "max_prob_diff_tolerance",
        allow_zero=True,
    )
    quality_drop_tol = _validate_positive_finite(
        max_quality_drop,
        "max_quality_drop",
        allow_zero=True,
    )
    regression_ratio_tol = _validate_positive_finite(
        max_regression_ratio,
        "max_regression_ratio",
        allow_zero=False,
    )

    if not isinstance(X_val, pd.DataFrame) or len(X_val) == 0:
        raise TrainingError("X_val must be a non-empty pandas DataFrame.")
    y_val_bin = _prepare_validation_target(y_val, expected_rows=len(X_val))

    active_protocol = protocol if protocol is not None else BenchmarkProtocolConfig()
    if not isinstance(active_protocol, BenchmarkProtocolConfig):
        raise TrainingError(
            f"protocol must be a BenchmarkProtocolConfig; got {type(active_protocol).__name__}."
        )

    baseline_pipeline = load_verified_model_artifact(exp_dir, manifest)
    baseline_artifact_path = exp_dir / manifest.relative_path
    baseline_benchmark = benchmark_joblib_pipeline(
        baseline_artifact_path,
        X_val,
        manifest=manifest,
        experiment_dir=exp_dir,
        variant_name="baseline_joblib",
        protocol=active_protocol,
    )

    sk_probs = predict_positive_probabilities(baseline_pipeline, X_val, positive_label=1)
    baseline_report = compute_binary_metrics(
        y_val_bin,
        sk_probs,
        split="validation",
        positive_class=positive_class,
        threshold=threshold_f,
    )
    baseline_primary_mv = baseline_report.metrics.get(objective.metric)
    baseline_primary_val = baseline_primary_mv.value if baseline_primary_mv is not None else None

    optimized_dir = exp_dir / "optimized"
    optimized_dir.mkdir(parents=True, exist_ok=True)

    zlib_outcome = _evaluate_joblib_zlib(
        exp_dir=exp_dir,
        optimized_dir=optimized_dir,
        baseline_pipeline=baseline_pipeline,
        baseline_benchmark=baseline_benchmark,
        baseline_primary_val=baseline_primary_val,
        sk_probs=sk_probs,
        X_val=X_val,
        y_val_bin=y_val_bin,
        objective=objective,
        positive_class=positive_class,
        threshold=threshold_f,
        protocol=active_protocol,
        max_prob_diff_tolerance=prob_tol,
        max_quality_drop=quality_drop_tol,
        max_regression_ratio=regression_ratio_tol,
    )

    onnx_outcome, pre_path, onnx_path, pre_sha256, X_val_f32, pos_col_idx = _evaluate_onnx_runtime(
        exp_dir=exp_dir,
        optimized_dir=optimized_dir,
        baseline_pipeline=baseline_pipeline,
        baseline_benchmark=baseline_benchmark,
        baseline_primary_val=baseline_primary_val,
        sk_probs=sk_probs,
        X_val=X_val,
        y_val_bin=y_val_bin,
        model_family=model_family,
        objective=objective,
        positive_class=positive_class,
        threshold=threshold_f,
        protocol=active_protocol,
        max_prob_diff_tolerance=prob_tol,
        max_quality_drop=quality_drop_tol,
        max_regression_ratio=regression_ratio_tol,
    )

    quant_outcome = _evaluate_onnx_dynamic_quantization(
        exp_dir=exp_dir,
        optimized_dir=optimized_dir,
        onnx_outcome=onnx_outcome,
        preprocessor_path=pre_path,
        onnx_path=onnx_path,
        pre_sha256=pre_sha256,
        X_val_f32=X_val_f32,
        positive_col_idx=pos_col_idx,
        baseline_benchmark=baseline_benchmark,
        baseline_primary_val=baseline_primary_val,
        sk_probs=sk_probs,
        X_val=X_val,
        y_val_bin=y_val_bin,
        model_family=model_family,
        objective=objective,
        positive_class=positive_class,
        threshold=threshold_f,
        protocol=active_protocol,
        max_prob_diff_tolerance=prob_tol,
        max_quality_drop=quality_drop_tol,
        max_regression_ratio=regression_ratio_tol,
    )

    optimizations = [zlib_outcome, onnx_outcome, quant_outcome]
    accepted_variants = [
        item for item in optimizations if item.accepted and item.benchmark is not None
    ]
    if accepted_variants:
        best_outcome = min(
            accepted_variants,
            key=lambda item: (
                item.benchmark.warm_p95_ms if item.benchmark is not None else float("inf"),
                item.benchmark.serialized_size_bytes if item.benchmark is not None else 0,
                item.strategy,
            ),
        )
        best_accepted_variant = best_outcome.strategy
    else:
        best_accepted_variant = "baseline_joblib"

    report = BenchmarkComparisonReport(
        experiment_id=manifest.experiment_id,
        model_family=model_family,
        primary_metric_name=objective.metric,
        baseline_benchmark=baseline_benchmark,
        optimizations=optimizations,
        best_accepted_variant=best_accepted_variant,
        limitations=list(_BENCHMARK_LIMITATIONS),
    )
    atomic_write_json(exp_dir / "benchmark_report.json", report)
    return report
