"""Integration tests for Phase 3 experiment reconstruction and reproducibility verification."""

import json
import shutil
from pathlib import Path
from typing import Any

import joblib
import pytest
import yaml

from neuroforge.app import ReproduceResult, reproduce_experiment, run_experiment_suite
from neuroforge.app import runner as app_runner
from neuroforge.domain import (
    ArtifactIntegrityError,
    ConstraintSpec,
    DatasetConfig,
    ExecutionConfig,
    ExperimentStatus,
    ObjectiveConfig,
    PersistenceError,
    RunConfig,
    SplitConfig,
    TrainingError,
)
from neuroforge.ml import train_baseline_model as real_train_baseline_model
from neuroforge.storage import load_experiment_record, save_experiment_record

FIXTURE_CSV = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_churn.csv"


def _build_run_config(
    output_dir: Path,
    *,
    models: list[str] | None = None,
    seed: int = 42,
) -> RunConfig:
    return RunConfig(
        dataset=DatasetConfig(
            path=str(FIXTURE_CSV),
            target="churn",
            positive_class="yes",
        ),
        split=SplitConfig(
            strategy="stratified_random",
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=seed,
            acknowledge_iid=True,
        ),
        objective=ObjectiveConfig(
            metric="recall",
            direction="maximize",
            threshold=0.5,
            constraints=[
                ConstraintSpec(
                    metric="precision",
                    operator=">=",
                    threshold=0.70,
                    evaluation_split="validation",
                )
            ],
        ),
        execution=ExecutionConfig(
            models=models or ["logistic_regression", "random_forest", "hist_gradient_boosting"],
            seed=seed,
            concurrency=1,
            n_jobs=1,
            output_dir=str(output_dir),
        ),
    )


def test_reproduce_experiment_full_retrain_and_no_retrain(tmp_path: Path) -> None:
    config = _build_run_config(tmp_path / "runs", seed=42)
    output = run_experiment_suite(config, data_path=FIXTURE_CSV)

    assert len(output.experiments) == 3
    for exp in output.experiments:
        result = reproduce_experiment(output.suite_dir, exp.experiment_id, retrain=True)
        assert isinstance(result, ReproduceResult)
        assert result.suite_id == output.summary.suite_id
        assert result.experiment_id == exp.experiment_id
        assert result.model_family == exp.model_family
        assert result.dataset_sha256_matched is True
        assert result.split_matched is True
        assert result.artifact_verified is True
        assert result.validation_metrics_matched is True
        assert result.max_metric_diff is not None
        assert result.max_metric_diff <= 1e-12
        assert result.retrained_metrics_matched is True
        assert result.retrained_max_metric_diff is not None
        assert result.retrained_max_metric_diff <= 1e-12
        assert result.reproducible is True
        assert result.details

    first_id = output.experiments[0].experiment_id
    no_retrain = reproduce_experiment(output.suite_dir, first_id, retrain=False)
    assert no_retrain.reproducible is True
    assert no_retrain.dataset_sha256_matched is True
    assert no_retrain.split_matched is True
    assert no_retrain.artifact_verified is True
    assert no_retrain.validation_metrics_matched is True
    assert no_retrain.max_metric_diff is not None
    assert no_retrain.max_metric_diff <= 1e-12
    assert no_retrain.retrained_metrics_matched is None
    assert no_retrain.retrained_max_metric_diff is None


def test_reproduce_detects_dataset_drift_value_and_row_change(tmp_path: Path) -> None:
    config = _build_run_config(
        tmp_path / "runs",
        models=["logistic_regression"],
        seed=42,
    )
    output = run_experiment_suite(config, data_path=FIXTURE_CSV)
    exp_id = output.experiments[0].experiment_id

    original_lines = FIXTURE_CSV.read_text(encoding="utf-8").splitlines()

    # 1-byte/value modification in first data row preserves row counts/split shape but drifts SHA.
    value_modified_csv = tmp_path / "modified_value.csv"
    mutated_lines = list(original_lines)
    assert mutated_lines[1].startswith("6,")
    mutated_lines[1] = "7," + mutated_lines[1][2:]
    value_modified_csv.write_text("\n".join(mutated_lines) + "\n", encoding="utf-8")

    value_drift = reproduce_experiment(
        output.suite_dir,
        exp_id,
        retrain=True,
        data_override=value_modified_csv,
    )
    assert value_drift.dataset_sha256_matched is False
    assert value_drift.artifact_verified is True
    assert value_drift.reproducible is False
    assert any("SHA-256 mismatch" in line for line in value_drift.details)

    # Removing 1 row drifts both SHA-256 and SplitMetadata.
    row_dropped_csv = tmp_path / "modified_rows.csv"
    row_dropped_csv.write_text("\n".join(original_lines[:-1]) + "\n", encoding="utf-8")

    row_drift = reproduce_experiment(
        output.suite_dir,
        exp_id,
        retrain=False,
        data_override=row_dropped_csv,
    )
    assert row_drift.dataset_sha256_matched is False
    assert row_drift.split_matched is False
    assert row_drift.artifact_verified is True
    assert row_drift.reproducible is False

    # Column-schema drift still verifies artifact integrity and returns reproducible=False.
    schema_drift_csv = tmp_path / "modified_schema.csv"
    schema_lines = list(original_lines)
    schema_lines[0] = schema_lines[0].replace("tenure_months", "tenure_renamed")
    schema_drift_csv.write_text("\n".join(schema_lines) + "\n", encoding="utf-8")

    schema_drift = reproduce_experiment(
        output.suite_dir,
        exp_id,
        retrain=True,
        data_override=schema_drift_csv,
    )
    assert schema_drift.dataset_sha256_matched is False
    assert schema_drift.split_matched is False
    assert schema_drift.artifact_verified is True
    assert schema_drift.validation_metrics_matched is False
    assert schema_drift.retrained_metrics_matched is False
    assert schema_drift.reproducible is False
    assert any("columns changed" in line for line in schema_drift.details)


def test_reproduce_rejects_tampered_model_artifact_and_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _build_run_config(
        tmp_path / "runs",
        models=["logistic_regression"],
        seed=42,
    )
    output = run_experiment_suite(config, data_path=FIXTURE_CSV)
    exp = output.experiments[0]
    assert exp.artifact_manifest is not None

    tampered_suite = tmp_path / "tampered_suite"
    shutil.copytree(output.suite_dir, tampered_suite)
    model_path = tampered_suite / "experiments" / exp.experiment_id / "model.joblib"
    raw = bytearray(model_path.read_bytes())
    raw[0] ^= 0xFF
    model_path.write_bytes(bytes(raw))

    def _forbid_joblib_load(*args: object, **kwargs: object) -> object:
        raise AssertionError("joblib.load must not be invoked on tampered artifact bytes")

    monkeypatch.setattr(joblib, "load", _forbid_joblib_load)

    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        reproduce_experiment(tampered_suite, exp.experiment_id, retrain=False)

    # Also reject tampering of artifact_manifest.json relative to experiment.json.
    manifest_tampered_suite = tmp_path / "tampered_manifest_suite"
    shutil.copytree(output.suite_dir, manifest_tampered_suite)
    manifest_path = (
        manifest_tampered_suite / "experiments" / exp.experiment_id / "artifact_manifest.json"
    )
    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_payload["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="does not match ExperimentRecord"):
        reproduce_experiment(manifest_tampered_suite, exp.experiment_id, retrain=False)


def test_reproduce_failed_experiment_returns_non_reproducible_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _build_run_config(
        tmp_path / "runs",
        models=["logistic_regression", "random_forest"],
        seed=42,
    )

    def _failing_rf(model_family: str, *args: Any, **kwargs: Any) -> Any:
        if model_family == "random_forest":
            raise TrainingError("Injected random_forest failure for reproduction check.")
        return real_train_baseline_model(model_family, *args, **kwargs)

    monkeypatch.setattr(app_runner, "train_baseline_model", _failing_rf)
    output = run_experiment_suite(config, data_path=FIXTURE_CSV)

    rf_record = next(exp for exp in output.experiments if exp.model_family == "random_forest")
    assert rf_record.status == ExperimentStatus.FAILED

    result = reproduce_experiment(output.suite_dir, rf_record.experiment_id, retrain=True)
    assert result.suite_id == output.summary.suite_id
    assert result.experiment_id == rf_record.experiment_id
    assert result.model_family == "random_forest"
    assert result.dataset_sha256_matched is False
    assert result.split_matched is False
    assert result.artifact_verified is False
    assert result.validation_metrics_matched is False
    assert result.max_metric_diff is None
    assert result.retrained_metrics_matched is None
    assert result.retrained_max_metric_diff is None
    assert result.reproducible is False
    assert "Experiment failed during original run; nothing to reproduce." in result.details


def test_reproduce_detects_validation_metric_drift_and_resolves_relative_dataset(
    tmp_path: Path,
) -> None:
    config = _build_run_config(
        tmp_path / "runs",
        models=["logistic_regression"],
        seed=42,
    )
    output = run_experiment_suite(config, data_path=FIXTURE_CSV)
    exp = output.experiments[0]
    exp_dir = output.suite_dir / "experiments" / exp.experiment_id

    # Verify relative dataset.path inside config_snapshot.yaml resolves against suite_dir.
    bundle_dir = tmp_path / "portable_bundle"
    shutil.copytree(output.suite_dir, bundle_dir)
    shutil.copy2(FIXTURE_CSV, bundle_dir / "churn_data.csv")
    cfg_data = yaml.safe_load((bundle_dir / "config_snapshot.yaml").read_text(encoding="utf-8"))
    cfg_data["dataset"]["path"] = "churn_data.csv"
    (bundle_dir / "config_snapshot.yaml").write_text(
        yaml.safe_dump(cfg_data, sort_keys=False),
        encoding="utf-8",
    )
    bundle_result = reproduce_experiment(bundle_dir, exp.experiment_id, retrain=False)
    assert bundle_result.reproducible is True
    assert bundle_result.dataset_sha256_matched is True

    # Perturb stored validation accuracy in experiment.json -> mismatch detected.
    record = load_experiment_record(exp_dir / "experiment.json")
    assert record.validation_report is not None
    orig_acc = record.validation_report.metrics["accuracy"].value
    assert orig_acc is not None
    perturbed_acc = max(0.0, orig_acc - 0.05) if orig_acc >= 0.05 else orig_acc + 0.05
    record.validation_report.metrics["accuracy"].value = perturbed_acc
    save_experiment_record(exp_dir, record)

    drift_result = reproduce_experiment(output.suite_dir, exp.experiment_id, retrain=True)
    assert drift_result.dataset_sha256_matched is True
    assert drift_result.split_matched is True
    assert drift_result.artifact_verified is True
    assert drift_result.validation_metrics_matched is False
    assert drift_result.retrained_metrics_matched is False
    assert drift_result.max_metric_diff == pytest.approx(abs(orig_acc - perturbed_acc), abs=1e-12)
    assert drift_result.retrained_max_metric_diff == pytest.approx(
        abs(orig_acc - perturbed_acc),
        abs=1e-12,
    )
    assert drift_result.reproducible is False


def test_reproduce_raises_persistence_error_for_missing_or_mismatched_files(
    tmp_path: Path,
) -> None:
    with pytest.raises(PersistenceError, match="Suite directory not found"):
        reproduce_experiment(tmp_path / "missing_suite", "exp_001_logistic_regression")

    config = _build_run_config(
        tmp_path / "runs",
        models=["logistic_regression"],
        seed=42,
    )
    output = run_experiment_suite(config, data_path=FIXTURE_CSV)
    exp_id = output.experiments[0].experiment_id

    with pytest.raises(PersistenceError, match="not found"):
        reproduce_experiment(output.suite_dir, "exp_999_missing")

    with pytest.raises(PersistenceError, match="path tokens forbidden"):
        reproduce_experiment(output.suite_dir, "../escape")

    missing_cfg_suite = tmp_path / "missing_cfg"
    shutil.copytree(output.suite_dir, missing_cfg_suite)
    (missing_cfg_suite / "config_snapshot.yaml").unlink()
    with pytest.raises(PersistenceError, match="config snapshot not found"):
        reproduce_experiment(missing_cfg_suite, exp_id)

    mismatched_id_suite = tmp_path / "mismatched_id"
    shutil.copytree(output.suite_dir, mismatched_id_suite)
    exp_dir = mismatched_id_suite / "experiments" / exp_id
    record = load_experiment_record(exp_dir / "experiment.json")
    bad_id_record = record.model_copy(update={"experiment_id": "exp_other"})
    save_experiment_record(exp_dir, bad_id_record)
    with pytest.raises(PersistenceError, match="Experiment ID mismatch"):
        reproduce_experiment(mismatched_id_suite, exp_id)

    missing_manifest_record = record.model_copy(update={"artifact_manifest": None})
    save_experiment_record(exp_dir, missing_manifest_record)
    with pytest.raises(PersistenceError, match="missing artifact_manifest"):
        reproduce_experiment(mismatched_id_suite, exp_id)

    with pytest.raises(ValueError, match="tolerance"):
        reproduce_experiment(output.suite_dir, exp_id, tolerance=-1e-3)
