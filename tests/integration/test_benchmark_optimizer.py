"""Integration tests for Phase 6 benchmarking and validation-only model optimization."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neuroforge.data.loader import load_and_validate_dataset
from neuroforge.data.splitter import DatasetSplit, create_dataset_split
from neuroforge.domain import (
    ArtifactIntegrityError,
    BenchmarkComparisonReport,
    BenchmarkProtocolConfig,
    ConstraintSpec,
    DatasetConfig,
    ObjectiveConfig,
    SplitConfig,
)
from neuroforge.domain.experiment import ArtifactManifest
from neuroforge.ml import (
    benchmark_joblib_pipeline,
    benchmark_onnx_bundle,
    optimize_and_benchmark_experiment,
    train_baseline_model,
)
from neuroforge.storage.artifacts import save_model_artifact

_FIXTURE_CSV = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_churn.csv"


def _load_churn_split() -> DatasetSplit:
    loaded = load_and_validate_dataset(
        DatasetConfig(path=str(_FIXTURE_CSV), target="churn", positive_class="yes")
    )
    return create_dataset_split(loaded, SplitConfig(acknowledge_iid=True, seed=42))


def _train_and_persist(
    tmp_path: Path,
    *,
    model_family: str,
    split: DatasetSplit,
    exp_id: str,
) -> tuple[Path, ArtifactManifest]:
    exp_dir = tmp_path / exp_id
    trained = train_baseline_model(
        model_family,
        split.X_train,
        split.y_train,
        seed=42,
        n_jobs=1,
    )
    manifest = save_model_artifact(
        trained.pipeline,
        exp_dir,
        experiment_id=exp_id,
        artifact_id=f"art_{exp_id}",
    )
    return exp_dir, manifest


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_valid_benchmark_metrics(bench, *, expected_batch_size: int, n_features: int) -> None:
    assert bench.cold_start_ms > 0.0
    assert 0.0 <= bench.warm_p50_ms <= bench.warm_p95_ms <= bench.warm_p99_ms
    assert bench.warm_mean_ms >= 0.0
    assert bench.throughput_rows_per_sec > 0.0
    assert bench.serialized_size_bytes > 0
    assert bench.serialized_model_size_mb > 0.0
    assert bench.peak_tracemalloc_mb >= 0.0
    assert bench.process_rss_mb > 0.0
    assert bench.hardware_summary.strip()
    assert bench.input_shape == f"({expected_batch_size}, {n_features})"


@pytest.mark.parametrize(
    ("model_family", "expected_op"),
    [
        ("logistic_regression", "LinearClassifier"),
        ("random_forest", "TreeEnsembleClassifier"),
    ],
)
def test_optimize_and_benchmark_lr_and_rf_on_synthetic_churn(
    tmp_path: Path,
    model_family: str,
    expected_op: str,
) -> None:
    split = _load_churn_split()
    exp_dir, manifest = _train_and_persist(
        tmp_path,
        model_family=model_family,
        split=split,
        exp_id=f"exp_{model_family}",
    )
    protocol = BenchmarkProtocolConfig(batch_size=1, warmup_runs=5, measurement_runs=25)
    objective = ObjectiveConfig(metric="roc_auc", direction="maximize", threshold=0.5)

    report = optimize_and_benchmark_experiment(
        exp_dir,
        X_val=split.X_val,
        y_val=split.y_val,
        model_family=model_family,
        objective=objective,
        positive_class="yes",
        threshold=0.5,
        manifest=manifest,
        protocol=protocol,
    )

    assert isinstance(report, BenchmarkComparisonReport)
    assert report.experiment_id == manifest.experiment_id
    assert report.model_family == model_family
    assert report.primary_metric_name == "roc_auc"
    _assert_valid_benchmark_metrics(
        report.baseline_benchmark,
        expected_batch_size=1,
        n_features=split.X_val.shape[1],
    )

    by_strategy = {item.strategy: item for item in report.optimizations}
    assert set(by_strategy) == {"joblib_zlib", "onnx_runtime", "onnx_dynamic_quantization"}

    zlib_out = by_strategy["joblib_zlib"]
    assert zlib_out.status == "APPLIED"
    assert zlib_out.max_abs_prob_diff is not None
    assert zlib_out.max_abs_prob_diff <= 1e-12
    assert zlib_out.benchmark is not None
    assert (
        zlib_out.benchmark.serialized_size_bytes < report.baseline_benchmark.serialized_size_bytes
    )
    _assert_valid_benchmark_metrics(
        zlib_out.benchmark,
        expected_batch_size=1,
        n_features=split.X_val.shape[1],
    )
    for rel_path, expected_sha in zlib_out.artifact_sha256s.items():
        assert _sha256_file(exp_dir / rel_path) == expected_sha

    onnx_out = by_strategy["onnx_runtime"]
    assert onnx_out.status == "APPLIED"
    assert onnx_out.max_abs_prob_diff is not None
    assert onnx_out.max_abs_prob_diff <= 1e-4
    assert onnx_out.benchmark is not None
    _assert_valid_benchmark_metrics(
        onnx_out.benchmark,
        expected_batch_size=1,
        n_features=split.X_val.shape[1],
    )
    assert set(onnx_out.artifact_paths) == {"optimized/preprocessor.joblib", "optimized/model.onnx"}
    for rel_path, expected_sha in onnx_out.artifact_sha256s.items():
        assert _sha256_file(exp_dir / rel_path) == expected_sha

    quant_out = by_strategy["onnx_dynamic_quantization"]
    assert quant_out.status == "UNSUPPORTED"
    assert quant_out.accepted is False
    assert expected_op in quant_out.reason
    assert "MatMul/Conv" in quant_out.reason

    accepted_names = {item.strategy for item in report.optimizations if item.accepted}
    if accepted_names:
        assert report.best_accepted_variant in accepted_names
    else:
        assert report.best_accepted_variant == "baseline_joblib"

    report_path = exp_dir / "benchmark_report.json"
    assert report_path.is_file()
    restored = BenchmarkComparisonReport.model_validate_json(
        report_path.read_text(encoding="utf-8")
    )
    assert restored == report


def test_optimize_and_benchmark_hist_gradient_boosting_handles_onnx_cleanly(
    tmp_path: Path,
) -> None:
    split = _load_churn_split()
    exp_dir, manifest = _train_and_persist(
        tmp_path,
        model_family="hist_gradient_boosting",
        split=split,
        exp_id="exp_hgb",
    )
    protocol = BenchmarkProtocolConfig(batch_size=1, warmup_runs=5, measurement_runs=25)
    objective = ObjectiveConfig(metric="f1", direction="maximize", threshold=0.5)

    report = optimize_and_benchmark_experiment(
        exp_dir,
        X_val=split.X_val,
        y_val=split.y_val,
        model_family="hist_gradient_boosting",
        objective=objective,
        positive_class="yes",
        threshold=0.5,
        manifest=manifest,
        protocol=protocol,
    )

    by_strategy = {item.strategy: item for item in report.optimizations}
    zlib_out = by_strategy["joblib_zlib"]
    assert zlib_out.status == "APPLIED"
    assert zlib_out.max_abs_prob_diff is not None
    assert zlib_out.max_abs_prob_diff <= 1e-12
    assert zlib_out.benchmark is not None
    _assert_valid_benchmark_metrics(
        zlib_out.benchmark,
        expected_batch_size=1,
        n_features=split.X_val.shape[1],
    )

    onnx_out = by_strategy["onnx_runtime"]
    assert onnx_out.status in {"UNSUPPORTED", "APPLIED"}
    if onnx_out.status == "UNSUPPORTED":
        assert onnx_out.accepted is False
        assert not (exp_dir / "optimized" / "model.onnx").exists()
        assert by_strategy["onnx_dynamic_quantization"].status == "UNSUPPORTED"
        assert by_strategy["onnx_dynamic_quantization"].accepted is False

    report_path = exp_dir / "benchmark_report.json"
    assert report_path.is_file()
    restored = BenchmarkComparisonReport.model_validate_json(
        report_path.read_text(encoding="utf-8")
    )
    assert restored == report


def test_benchmark_direct_helpers_integrity_tiling_and_bundle_size(tmp_path: Path) -> None:
    split = _load_churn_split()
    exp_dir, manifest = _train_and_persist(
        tmp_path,
        model_family="logistic_regression",
        split=split,
        exp_id="exp_direct",
    )

    # Tiny sample (< batch_size) should tile cleanly while preserving column dtypes.
    tiny_sample = split.X_val.iloc[:3].copy()
    protocol = BenchmarkProtocolConfig(batch_size=8, warmup_runs=2, measurement_runs=10)

    verified_bench = benchmark_joblib_pipeline(
        exp_dir / manifest.relative_path,
        tiny_sample,
        manifest=manifest,
        experiment_dir=exp_dir,
        protocol=protocol,
    )
    _assert_valid_benchmark_metrics(
        verified_bench,
        expected_batch_size=8,
        n_features=tiny_sample.shape[1],
    )

    unverified_bench = benchmark_joblib_pipeline(
        exp_dir / manifest.relative_path,
        tiny_sample,
        variant_name="unverified_joblib",
        protocol=protocol,
    )
    assert unverified_bench.serialized_size_bytes == verified_bench.serialized_size_bytes

    # Generate ONNX bundle via optimizer and benchmark directly.
    objective = ObjectiveConfig(metric="roc_auc", direction="maximize", threshold=0.5)
    optimize_and_benchmark_experiment(
        exp_dir,
        X_val=split.X_val,
        y_val=split.y_val,
        model_family="logistic_regression",
        objective=objective,
        positive_class="yes",
        threshold=0.5,
        manifest=manifest,
        protocol=protocol,
    )
    pre_path = exp_dir / "optimized" / "preprocessor.joblib"
    onnx_path = exp_dir / "optimized" / "model.onnx"
    onnx_bench = benchmark_onnx_bundle(
        pre_path,
        onnx_path,
        tiny_sample,
        protocol=protocol,
    )
    assert onnx_bench.serialized_size_bytes == pre_path.stat().st_size + onnx_path.stat().st_size
    _assert_valid_benchmark_metrics(
        onnx_bench,
        expected_batch_size=8,
        n_features=tiny_sample.shape[1],
    )

    # Tampered baseline artifact must fail SHA-256 verification before benchmarking.
    model_path = exp_dir / manifest.relative_path
    model_path.write_bytes(b"corrupted-bytes")
    with pytest.raises(ArtifactIntegrityError):
        benchmark_joblib_pipeline(
            model_path,
            tiny_sample,
            manifest=manifest,
            experiment_dir=exp_dir,
            protocol=protocol,
        )


def test_acceptance_rejection_on_prob_diff_constraint_and_quality_drop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split = _load_churn_split()
    protocol = BenchmarkProtocolConfig(batch_size=1, warmup_runs=3, measurement_runs=10)

    # 1. Strict probability tolerance rejects float32 ONNX while zlib exact copy remains eligible.
    exp_prob_dir, manifest_prob = _train_and_persist(
        tmp_path,
        model_family="random_forest",
        split=split,
        exp_id="exp_reject_prob",
    )
    report_prob = optimize_and_benchmark_experiment(
        exp_prob_dir,
        X_val=split.X_val,
        y_val=split.y_val,
        model_family="random_forest",
        objective=ObjectiveConfig(metric="roc_auc", direction="maximize", threshold=0.5),
        positive_class="yes",
        threshold=0.5,
        manifest=manifest_prob,
        protocol=protocol,
        max_prob_diff_tolerance=1e-12,
    )
    by_strat_prob = {item.strategy: item for item in report_prob.optimizations}
    onnx_prob = by_strat_prob["onnx_runtime"]
    assert onnx_prob.status == "APPLIED"
    assert onnx_prob.max_abs_prob_diff is not None
    assert onnx_prob.max_abs_prob_diff > 1e-12
    assert onnx_prob.accepted is False
    assert "max_abs_prob_diff" in onnx_prob.reason
    assert report_prob.best_accepted_variant != "onnx_runtime"

    # 2. Unsatisfied constraint rejects all applied optimizations -> falls back to baseline.
    exp_constr_dir, manifest_constr = _train_and_persist(
        tmp_path,
        model_family="logistic_regression",
        split=split,
        exp_id="exp_reject_constraint",
    )
    impossible_obj = ObjectiveConfig(
        metric="roc_auc",
        direction="maximize",
        threshold=0.5,
        constraints=[ConstraintSpec(metric="precision", operator=">=", threshold=0.9999)],
    )
    report_constr = optimize_and_benchmark_experiment(
        exp_constr_dir,
        X_val=split.X_val,
        y_val=split.y_val,
        model_family="logistic_regression",
        objective=impossible_obj,
        positive_class="yes",
        threshold=0.5,
        manifest=manifest_constr,
        protocol=protocol,
    )
    for item in report_constr.optimizations:
        assert item.accepted is False
        if item.status == "APPLIED":
            assert "constraint" in item.reason.lower()
    assert report_constr.best_accepted_variant == "baseline_joblib"

    # 3. Quality drop beyond max_quality_drop rejects ONNX cleanly.
    import neuroforge.ml.optimizer as optimizer_mod

    orig_ort_predict = optimizer_mod._predict_ort_probabilities

    def _degraded_ort_probs(*args, **kwargs):
        probs = orig_ort_predict(*args, **kwargs)
        # Invert probabilities enough to drop roc_auc without changing shape/bounds.
        return [float(np.clip(1.0 - p, 0.0, 1.0)) for p in probs]

    monkeypatch.setattr(optimizer_mod, "_predict_ort_probabilities", _degraded_ort_probs)
    exp_qual_dir, manifest_qual = _train_and_persist(
        tmp_path,
        model_family="logistic_regression",
        split=split,
        exp_id="exp_reject_quality",
    )
    report_qual = optimize_and_benchmark_experiment(
        exp_qual_dir,
        X_val=split.X_val,
        y_val=split.y_val,
        model_family="logistic_regression",
        objective=ObjectiveConfig(metric="roc_auc", direction="maximize", threshold=0.5),
        positive_class="yes",
        threshold=0.5,
        manifest=manifest_qual,
        protocol=protocol,
        max_prob_diff_tolerance=1.0,
        max_quality_drop=0.005,
    )
    onnx_qual = next(item for item in report_qual.optimizations if item.strategy == "onnx_runtime")
    assert onnx_qual.status == "APPLIED"
    assert onnx_qual.accepted is False
    assert "degraded" in onnx_qual.reason
    assert report_qual.best_accepted_variant != "onnx_runtime"


def test_optimize_validates_inputs_exports_and_regression_ratio(tmp_path: Path) -> None:
    """Verify input validation guards, ml.__init__ exports, and regression ratio rejection."""
    import neuroforge.ml as ml_pkg

    for symbol in (
        "benchmark_joblib_pipeline",
        "benchmark_onnx_bundle",
        "optimize_and_benchmark_experiment",
    ):
        assert symbol in ml_pkg.__all__
        assert hasattr(ml_pkg, symbol)

    split = _load_churn_split()
    exp_dir, manifest = _train_and_persist(
        tmp_path,
        model_family="random_forest",
        split=split,
        exp_id="exp_validation_checks",
    )
    objective = ObjectiveConfig(metric="roc_auc", direction="maximize", threshold=0.5)

    with pytest.raises(Exception, match="X_val"):
        optimize_and_benchmark_experiment(
            exp_dir,
            X_val=pd.DataFrame(),
            y_val=split.y_val,
            model_family="random_forest",
            objective=objective,
            positive_class="yes",
            threshold=0.5,
            manifest=manifest,
        )

    with pytest.raises(Exception, match="Length mismatch"):
        optimize_and_benchmark_experiment(
            exp_dir,
            X_val=split.X_val,
            y_val=split.y_val.iloc[:-1],
            model_family="random_forest",
            objective=objective,
            positive_class="yes",
            threshold=0.5,
            manifest=manifest,
        )

    # Tight max_regression_ratio rejects when compression/runtime ratio exceeds threshold.
    protocol = BenchmarkProtocolConfig(batch_size=1, warmup_runs=3, measurement_runs=10)
    report_tight = optimize_and_benchmark_experiment(
        exp_dir,
        X_val=split.X_val,
        y_val=split.y_val,
        model_family="random_forest",
        objective=objective,
        positive_class="yes",
        threshold=0.5,
        manifest=manifest,
        protocol=protocol,
        max_regression_ratio=0.05,
    )
    zlib_tight = next(item for item in report_tight.optimizations if item.strategy == "joblib_zlib")
    assert zlib_tight.status == "APPLIED"
    assert zlib_tight.accepted is False
    assert "max_regression_ratio" in zlib_tight.reason
