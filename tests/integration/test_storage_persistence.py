"""Integration tests for atomic JSON persistence and verified joblib artifact loading."""

import os
from pathlib import Path, PureWindowsPath

import joblib
import numpy as np
import pandas as pd
import pytest

from neuroforge.domain import (
    ArtifactIntegrityError,
    ArtifactManifest,
    ConstraintEvaluation,
    DatasetFingerprint,
    ErrorRecord,
    EvaluationReport,
    ExperimentRecord,
    ExperimentStatus,
    MetricValue,
    PersistenceError,
    SelectionResult,
    SplitMetadata,
    SuiteSummary,
    transition_experiment,
)
from neuroforge.domain.experiment import DEFAULT_ARTIFACT_TRUST_NOTICE
from neuroforge.ml import predict_positive_probabilities, train_baseline_model
from neuroforge.storage import (
    atomic_write_json,
    atomic_write_text,
    collect_package_versions,
    load_experiment_record,
    load_suite_summary,
    load_verified_model_artifact,
    save_experiment_record,
    save_model_artifact,
    save_suite_summary,
)


def _sample_report(*, split: str = "validation") -> EvaluationReport:
    return EvaluationReport(
        split=split,  # type: ignore[arg-type]
        positive_class="yes",
        threshold=0.5,
        metrics={
            "accuracy": MetricValue(name="accuracy", value=0.85, reason=None),
            "precision": MetricValue(
                name="precision",
                value=None,
                reason="undefined: no positive predictions",
            ),
            "recall": MetricValue(name="recall", value=0.0, reason=None),
            "f1": MetricValue(
                name="f1",
                value=None,
                reason="undefined: precision is undefined (no positive predictions)",
            ),
            "roc_auc": MetricValue(name="roc_auc", value=0.78, reason=None),
            "pr_auc": MetricValue(name="pr_auc", value=0.62, reason=None),
        },
        confusion_matrix={"tn": 17, "fp": 0, "fn": 3, "tp": 0},
    )


def _sample_experiment_record(*, failed: bool = False) -> ExperimentRecord:
    base = ExperimentRecord(
        experiment_id="exp-lr-001",
        suite_id="suite-20261126-001",
        config_snapshot={
            "schema_version": "1.0",
            "model_family": "logistic_regression",
            "seed": 42,
            "resolved_params": {"C": 1.0, "max_iter": 1000},
        },
        dataset_fingerprint=DatasetFingerprint(
            file_path="data/churn.csv",
            file_size_bytes=2048,
            sha256="b" * 64,
            num_rows=100,
            num_columns=4,
            columns=["age", "plan", "active", "churn"],
            dtypes={"age": "float64", "plan": "object", "active": "bool", "churn": "object"},
            warnings=["High-cardinality check passed."],
        ),
        split_metadata=SplitMetadata(
            strategy="stratified_random",
            seed=42,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            train_size=70,
            val_size=15,
            test_size=15,
            train_class_counts={"no": 50, "yes": 20},
            val_class_counts={"no": 11, "yes": 4},
            test_class_counts={"no": 11, "yes": 4},
        ),
        environment={"python_version": "3.11.15", "os": "Windows"},
    )
    record = transition_experiment(base, ExperimentStatus.VALIDATED, reason="Data validated")
    record = transition_experiment(record, ExperimentStatus.QUEUED, reason="Queued")
    record = transition_experiment(record, ExperimentStatus.RUNNING, reason="Started")
    if failed:
        record = transition_experiment(record, ExperimentStatus.FAILED, reason="Training error")
        record.error = ErrorRecord(
            error_type="TrainingError",
            message="Simulated training error",
            traceback_summary="traceback line",
        )
        record.duration_seconds = 0.05
        return record

    record = transition_experiment(record, ExperimentStatus.COMPLETED, reason="Trained")
    record.validation_report = _sample_report(split="validation")
    record.constraint_results = [
        ConstraintEvaluation(
            metric="precision",
            operator=">=",
            threshold=0.75,
            observed_value=None,
            passed=False,
            reason="undefined: no positive predictions",
        )
    ]
    record.feasible = False
    record.duration_seconds = 0.123
    return transition_experiment(record, ExperimentStatus.EVALUATED, reason="Evaluated")


def test_atomic_experiment_record_and_suite_summary_round_trip(tmp_path: Path) -> None:
    exp_dir = tmp_path / "runs" / "suite-1" / "experiments" / "exp-lr-001"
    record = _sample_experiment_record(failed=False)
    written_path = save_experiment_record(exp_dir, record)

    assert written_path == exp_dir / "experiment.json"
    assert written_path.is_file()
    assert not list(exp_dir.glob("*.tmp"))

    loaded = load_experiment_record(written_path)
    assert loaded == record
    assert loaded.validation_report is not None
    assert loaded.validation_report.metrics["precision"].value is None

    failed_dir = tmp_path / "runs" / "suite-1" / "experiments" / "exp-failed"
    failed_record = _sample_experiment_record(failed=True)
    failed_path = save_experiment_record(failed_dir, failed_record)
    assert load_experiment_record(failed_path) == failed_record

    suite_dir = tmp_path / "runs" / "suite-1"
    summary_with_winner = SuiteSummary(
        suite_id="suite-1",
        created_at_utc="2026-11-26T00:00:00+00:00",
        selection=SelectionResult(
            selected_experiment_id="exp-lr-001",
            selected_model_family="logistic_regression",
            feasible_candidates=["exp-lr-001"],
            rejected_candidates={},
            reason="Selected winner.",
        ),
        final_test_report=_sample_report(split="test"),
    )
    summary_path = save_suite_summary(suite_dir, summary_with_winner)
    assert summary_path == suite_dir / "suite_summary.json"
    assert not list(suite_dir.glob("*.tmp"))
    assert load_suite_summary(summary_path) == summary_with_winner

    summary_none = SuiteSummary(
        suite_id="suite-1",
        created_at_utc="2026-11-26T00:00:00+00:00",
        selection=SelectionResult(
            selected_experiment_id=None,
            selected_model_family=None,
            feasible_candidates=[],
            rejected_candidates={"exp-lr-001": "Failed constraint."},
            reason="No feasible candidate.",
        ),
        final_test_report=None,
    )
    save_suite_summary(suite_dir, summary_none)
    assert load_suite_summary(summary_path) == summary_none


def test_atomic_write_cleans_up_temp_files_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "nested" / "data.json"
    atomic_write_text(target, '{"ok": true}\n')

    with pytest.raises(PersistenceError, match="serialize JSON"):
        atomic_write_json(target, {"bad": float("nan")})
    assert target.read_text(encoding="utf-8") == '{"ok": true}\n'
    assert not list(target.parent.glob("*.tmp"))

    def _boom(src: Path, dst: Path) -> None:
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(PersistenceError, match="atomically write"):
        atomic_write_text(target, '{"ok": false}\n')

    assert target.read_text(encoding="utf-8") == '{"ok": true}\n'
    assert not list(target.parent.glob("*.tmp"))

    with pytest.raises(PersistenceError, match="not found"):
        load_experiment_record(tmp_path / "missing.json")
    with pytest.raises(PersistenceError, match="not found"):
        load_suite_summary(tmp_path / "missing_suite.json")


def test_artifact_save_and_verified_load_round_trip(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    X_train = pd.DataFrame(
        {
            "num": rng.normal(size=40),
            "flag": rng.choice([True, False], size=40),
            "cat": rng.choice(["a", "b"], size=40),
        }
    )
    y_train = pd.Series(((X_train["num"] > 0) | X_train["flag"]).astype(int))
    trained = train_baseline_model("logistic_regression", X_train, y_train, seed=42, n_jobs=1)

    exp_dir = tmp_path / "exp-001"
    versions = collect_package_versions()
    assert "scikit-learn" in versions
    assert versions["scikit-learn"] != "not-installed"

    manifest = save_model_artifact(
        trained.pipeline,
        exp_dir,
        experiment_id="exp-001",
        artifact_id="art-001",
        package_versions=versions,
    )
    assert manifest.format == "joblib"
    assert manifest.relative_path == "model.joblib"
    assert manifest.size_bytes == (exp_dir / "model.joblib").stat().st_size
    assert manifest.trust_notice == DEFAULT_ARTIFACT_TRUST_NOTICE
    assert (exp_dir / "artifact_manifest.json").is_file()
    assert not list(exp_dir.glob("*.tmp"))

    loaded_pipeline = load_verified_model_artifact(exp_dir, manifest)
    expected_probs = predict_positive_probabilities(trained.pipeline, X_train.iloc[:10])
    loaded_probs = predict_positive_probabilities(loaded_pipeline, X_train.iloc[:10])
    assert loaded_probs == pytest.approx(expected_probs, abs=1e-12)


def test_tampered_missing_and_size_mismatch_artifacts_raise_integrity_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X_train = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    y_train = pd.Series([0, 0, 0, 1, 1, 1])
    trained = train_baseline_model("logistic_regression", X_train, y_train, seed=42, n_jobs=1)

    exp_dir = tmp_path / "exp-002"
    manifest = save_model_artifact(
        trained.pipeline,
        exp_dir,
        experiment_id="exp-002",
        artifact_id="art-002",
    )
    model_path = exp_dir / "model.joblib"

    def _forbid_joblib_load(*args: object, **kwargs: object) -> object:
        raise AssertionError("joblib.load must not be called when verification fails")

    # 1-byte tampering preserving identical file size.
    raw = bytearray(model_path.read_bytes())
    raw[0] ^= 0x01
    model_path.write_bytes(bytes(raw))

    monkeypatch.setattr(joblib, "load", _forbid_joblib_load)
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        load_verified_model_artifact(exp_dir, manifest)

    # Size mismatch check.
    model_path.write_bytes(bytes(raw) + b"\x00")
    with pytest.raises(ArtifactIntegrityError, match="size mismatch"):
        load_verified_model_artifact(exp_dir, manifest)

    # Missing file check.
    model_path.unlink()
    with pytest.raises(ArtifactIntegrityError, match="does not exist"):
        load_verified_model_artifact(exp_dir, manifest)


@pytest.mark.parametrize(
    "bad_relative_path",
    [
        "../evil.joblib",
        "..\\evil.joblib",
        "subdir/../../evil.joblib",
        "/tmp/evil.joblib",
        "C:\\evil.joblib",
        "C:evil.joblib",
        ".",
    ],
)
def test_path_traversal_is_rejected_before_joblib_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_relative_path: str,
) -> None:
    exp_dir = tmp_path / "runs" / "exp-safe"
    exp_dir.mkdir(parents=True, exist_ok=True)
    outside_target = tmp_path / "runs" / "evil.joblib"
    joblib.dump({"not": "trusted"}, outside_target)

    manifest = ArtifactManifest(
        artifact_id="art-bad",
        experiment_id="exp-safe",
        format="joblib",
        relative_path=bad_relative_path,
        sha256="a" * 64,
        size_bytes=outside_target.stat().st_size,
        created_at_utc="2026-11-26T00:00:00+00:00",
        python_version="3.11.15",
        package_versions={"joblib": "1.6.0"},
    )

    def _forbid_joblib_load(*args: object, **kwargs: object) -> object:
        raise AssertionError("joblib.load must never execute on unsafe artifact paths")

    monkeypatch.setattr(joblib, "load", _forbid_joblib_load)

    # Confirm PureWindowsPath detects drive-relative paths like 'C:evil.joblib'.
    assert PureWindowsPath("C:evil.joblib").drive == "C:"
    with pytest.raises(ArtifactIntegrityError):
        load_verified_model_artifact(exp_dir, manifest)
