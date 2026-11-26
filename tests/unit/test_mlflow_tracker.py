"""Unit tests for the optional MLflow tracking mirror adapter (D-022)."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any

import pytest

from neuroforge.domain import (
    ArtifactManifest,
    DatasetFingerprint,
    ErrorRecord,
    EvaluationReport,
    ExperimentRecord,
    ExperimentStatus,
    MetricValue,
    PersistenceError,
    SplitMetadata,
    StateTransition,
    transition_experiment,
)
from neuroforge.storage import MLflowTrackingAdapter, normalize_windows_tracking_uri


@dataclass(frozen=True)
class _FakeRunInfo:
    run_id: str


@dataclass(frozen=True)
class _FakeActiveRun:
    info: _FakeRunInfo


class _FakeRunContext:
    def __init__(self, run_id: str) -> None:
        self._active_run = _FakeActiveRun(info=_FakeRunInfo(run_id=run_id))

    def __enter__(self) -> _FakeActiveRun:
        return self._active_run

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None


@dataclass
class _FakeMLflowModule:
    """In-memory fake implementing the subset of mlflow used by MLflowTrackingAdapter."""

    run_id_to_return: str = "mlflow-run-001"
    fail_on: str | None = None
    tracking_uri: str | None = None
    experiment_name: str | None = None
    run_names: list[str | None] = field(default_factory=list)
    tags: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    logged_artifacts: list[tuple[str, str | None]] = field(default_factory=list)

    def _maybe_fail(self, stage: str) -> None:
        if self.fail_on == stage:
            raise RuntimeError(f"Simulated MLflow failure at {stage}")

    def set_tracking_uri(self, uri: str) -> None:
        self._maybe_fail("set_tracking_uri")
        self.tracking_uri = uri

    def set_experiment(self, experiment_name: str) -> None:
        self._maybe_fail("set_experiment")
        self.experiment_name = experiment_name

    def start_run(self, run_name: str | None = None) -> _FakeRunContext:
        self._maybe_fail("start_run")
        self.run_names.append(run_name)
        return _FakeRunContext(self.run_id_to_return)

    def set_tags(self, tags: dict[str, Any]) -> None:
        self._maybe_fail("set_tags")
        self.tags.update(tags)

    def log_params(self, params: dict[str, Any]) -> None:
        self._maybe_fail("log_params")
        self.params.update(params)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        self._maybe_fail("log_metrics")
        self.metrics.update(metrics)

    def log_artifact(self, local_path: str, artifact_path: str | None = None) -> None:
        self._maybe_fail("log_artifact")
        self.logged_artifacts.append((local_path, artifact_path))


def _sample_record(*, failed: bool = False) -> ExperimentRecord:
    base = ExperimentRecord(
        experiment_id="exp_001_logistic_regression",
        suite_id="suite_20261126_001",
        status=ExperimentStatus.CREATED,
        status_history=[
            StateTransition(
                from_status=None,
                to_status=ExperimentStatus.CREATED,
                timestamp_utc="2026-11-26T01:00:00+00:00",
                reason="Created",
            )
        ],
        config_snapshot={
            "schema_version": "1.0",
            "model_family": "logistic_regression",
            "run_config": {
                "execution": {"seed": 42},
                "objective": {"metric": "f1"},
            },
            "resolved_params": {"C": 1.0, "max_iter": 1000},
        },
        dataset_fingerprint=DatasetFingerprint(
            file_path="data/churn.csv",
            file_size_bytes=1024,
            sha256="d" * 64,
            num_rows=100,
            num_columns=4,
            columns=["age", "plan", "active", "churn"],
            dtypes={"age": "float64", "plan": "object", "active": "bool", "churn": "object"},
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
        preprocessing_summary={
            "model_family": "logistic_regression",
            "numeric_columns": ["age"],
            "categorical_columns": ["plan"],
        },
    )
    rec = transition_experiment(base, ExperimentStatus.VALIDATED)
    rec = transition_experiment(rec, ExperimentStatus.QUEUED)
    rec = transition_experiment(rec, ExperimentStatus.RUNNING)

    if failed:
        rec = transition_experiment(rec, ExperimentStatus.FAILED, reason="Training crashed")
        rec.error = ErrorRecord(error_type="TrainingError", message="NaN encountered")
        rec.duration_seconds = 0.04
        return rec

    rec = transition_experiment(rec, ExperimentStatus.COMPLETED)
    rec.duration_seconds = 0.25
    rec.feasible = True
    rec.artifact_manifest = ArtifactManifest(
        artifact_id="art_001",
        experiment_id=rec.experiment_id,
        format="joblib",
        relative_path="model.joblib",
        sha256="e" * 64,
        size_bytes=512,
        created_at_utc="2026-11-26T01:00:02+00:00",
        python_version="3.11.15",
        package_versions={"scikit-learn": "1.7.0"},
    )
    rec.validation_report = EvaluationReport(
        split="validation",
        positive_class="yes",
        threshold=0.5,
        metrics={
            "accuracy": MetricValue(name="accuracy", value=0.88),
            "precision": MetricValue(
                name="precision",
                value=None,
                reason="undefined: no positive predictions",
            ),
            "recall": MetricValue(name="recall", value=0.0),
            "f1": MetricValue(
                name="f1",
                value=None,
                reason="undefined: precision is undefined",
            ),
            "roc_auc": MetricValue(name="roc_auc", value=0.79),
        },
        confusion_matrix={"tn": 11, "fp": 0, "fn": 4, "tp": 0},
    )
    rec = transition_experiment(rec, ExperimentStatus.EVALUATED)
    return transition_experiment(rec, ExperimentStatus.SELECTED, reason="Winner")


@pytest.mark.parametrize(
    ("raw_uri", "expected"),
    [
        (r"sqlite:///C:\a\b.db", "sqlite:///C:/a/b.db"),
        (r"sqlite://C:\a\b.db", "sqlite:///C:/a/b.db"),
        (r"SQLITE:///runs\mlflow.db", "sqlite:///runs/mlflow.db"),
        ("sqlite:////tmp/mlflow.db", "sqlite:////tmp/mlflow.db"),
        ("sqlite:///:memory:", "sqlite:///:memory:"),
        ("http://127.0.0.1:5000", "http://127.0.0.1:5000"),
        ("https://mlflow.example.com/api", "https://mlflow.example.com/api"),
        ("databricks", "databricks"),
        ("databricks://workspace-profile", "databricks://workspace-profile"),
        (r"C:\Users\dev\mlruns", "file:///C:/Users/dev/mlruns"),
        ("C:/Users/dev/mlruns", "file:///C:/Users/dev/mlruns"),
        (r"file:///C:\Users\dev\mlruns", "file:///C:/Users/dev/mlruns"),
        (r"file://C:\Users\dev\mlruns", "file:///C:/Users/dev/mlruns"),
        (r"runs\mlruns", "runs/mlruns"),
    ],
)
def test_normalize_windows_tracking_uri(raw_uri: str, expected: str) -> None:
    assert normalize_windows_tracking_uri(raw_uri) == expected


def test_normalize_windows_tracking_uri_rejects_blank() -> None:
    with pytest.raises(PersistenceError, match="non-empty"):
        normalize_windows_tracking_uri("   ")


def test_missing_mlflow_package_raises_actionable_persistence_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _missing_mlflow(name: str, package: str | None = None) -> object:
        if name == "mlflow":
            raise ImportError("No module named 'mlflow'")
        return importlib.import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", _missing_mlflow)

    with pytest.raises(PersistenceError, match=r"neuroforge\[tracking\]") as exc_info:
        MLflowTrackingAdapter(r"sqlite:///C:\runs\mlflow.db")
    assert "mlflow-skinny" in str(exc_info.value)


def test_log_experiment_mirrors_tags_params_null_metrics_and_artifacts(tmp_path: Path) -> None:
    suite_dir = tmp_path / "runs" / "suite_20261126_001"
    exp_dir = suite_dir / "experiments" / "exp_001_logistic_regression"
    suite_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    (suite_dir / "config_snapshot.yaml").write_text("schema_version: '1.0'\n", encoding="utf-8")
    (suite_dir / "dataset_profile.json").write_text("{}\n", encoding="utf-8")
    (exp_dir / "experiment.json").write_text("{}\n", encoding="utf-8")
    (exp_dir / "execution.log").write_text("started\n", encoding="utf-8")
    (exp_dir / "artifact_manifest.json").write_text("{}\n", encoding="utf-8")
    (exp_dir / "model.joblib").write_bytes(b"fake-model-bytes")

    fake = _FakeMLflowModule(run_id_to_return="run-abc-123")
    adapter = MLflowTrackingAdapter(
        r"sqlite:///C:\runs\mlflow.db",
        experiment_name="NeuroForge-Test",
        client_module=fake,
    )
    assert adapter.tracking_uri == "sqlite:///C:/runs/mlflow.db"
    assert adapter.experiment_name == "NeuroForge-Test"

    record = _sample_record(failed=False)
    run_id = adapter.log_experiment(record, experiment_dir=exp_dir, suite_dir=suite_dir)

    assert run_id == "run-abc-123"
    assert fake.tracking_uri == "sqlite:///C:/runs/mlflow.db"
    assert fake.experiment_name == "NeuroForge-Test"
    assert fake.run_names == ["suite_20261126_001/exp_001_logistic_regression"]

    assert fake.tags["suite_id"] == "suite_20261126_001"
    assert fake.tags["experiment_id"] == "exp_001_logistic_regression"
    assert fake.tags["status"] == "SELECTED"
    assert fake.tags["model_family"] == "logistic_regression"
    assert fake.tags["dataset_sha256"] == "d" * 64
    assert fake.tags["split_strategy"] == "stratified_random"
    assert fake.tags["feasible"] == "true"

    # Undefined metrics must be omitted from metrics and explicitly tagged instead of 0.0.
    assert fake.tags["metric_undefined_precision"] == "undefined: no positive predictions"
    assert fake.tags["metric_undefined_f1"] == "undefined: precision is undefined"
    assert "val_precision" not in fake.metrics
    assert "val_f1" not in fake.metrics

    # Real measured 0.0 (recall) and non-null metrics must be logged numerically.
    assert fake.metrics["val_accuracy"] == pytest.approx(0.88)
    assert fake.metrics["val_recall"] == 0.0
    assert fake.metrics["val_roc_auc"] == pytest.approx(0.79)
    assert fake.metrics["duration_seconds"] == pytest.approx(0.25)

    assert fake.params["seed"] == "42"
    assert fake.params["resolved_params.C"] == "1.0"
    assert fake.params["resolved_params.max_iter"] == "1000"
    assert fake.params["preprocessing_summary.model_family"] == "logistic_regression"
    assert fake.params["preprocessing_summary.numeric_columns"] == '["age"]'

    logged_paths = {Path(local).name for local, _ in fake.logged_artifacts}
    assert logged_paths == {
        "experiment.json",
        "execution.log",
        "artifact_manifest.json",
        "model.joblib",
        "config_snapshot.yaml",
        "dataset_profile.json",
    }


def test_log_experiment_handles_failed_run_unsafe_path_and_backend_errors(
    tmp_path: Path,
) -> None:
    suite_dir = tmp_path / "runs" / "suite_fail"
    exp_dir = suite_dir / "experiments" / "exp_001"
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Failed experiment without artifacts logs error_type and no artifacts.
    fake = _FakeMLflowModule(run_id_to_return="run-failed-1")
    adapter = MLflowTrackingAdapter(
        "http://127.0.0.1:5000",
        client_module=fake,
    )
    failed_record = _sample_record(failed=True)
    run_id = adapter.log_experiment(failed_record, experiment_dir=exp_dir, suite_dir=suite_dir)
    assert run_id == "run-failed-1"
    assert fake.tags["status"] == "FAILED"
    assert fake.tags["feasible"] == "unknown"
    assert fake.tags["error_type"] == "TrainingError"
    assert fake.logged_artifacts == []

    # Path traversal in ArtifactManifest.relative_path must raise PersistenceError.
    traversal_record = _sample_record(failed=False)
    assert traversal_record.artifact_manifest is not None
    traversal_record.artifact_manifest = traversal_record.artifact_manifest.model_copy(
        update={"relative_path": "../escape.joblib"}
    )
    with pytest.raises(PersistenceError, match="traversal"):
        adapter.log_experiment(traversal_record, experiment_dir=exp_dir, suite_dir=suite_dir)

    # MLflow backend errors at any stage are wrapped in PersistenceError.
    for stage in ("set_tracking_uri", "set_experiment", "start_run", "log_metrics"):
        failing_fake = _FakeMLflowModule(fail_on=stage)
        failing_adapter = MLflowTrackingAdapter("http://127.0.0.1:5000", client_module=failing_fake)
        with pytest.raises(PersistenceError, match="Failed to mirror experiment"):
            failing_adapter.log_experiment(
                _sample_record(failed=False),
                experiment_dir=exp_dir,
                suite_dir=suite_dir,
            )
