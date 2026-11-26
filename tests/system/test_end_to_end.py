"""End-to-end Phase 1 system verification tests on synthetic churn fixture."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from neuroforge.app import diagnose_experiment, reproduce_experiment, run_experiment_suite
from neuroforge.app import runner as app_runner
from neuroforge.cli import app
from neuroforge.domain import (
    AgentConfig,
    AgentDecisionTrace,
    ArtifactIntegrityError,
    ConstraintSpec,
    DatasetConfig,
    DatasetProfileReport,
    EvaluationDiagnosticsReport,
    ExecutionConfig,
    ExperimentStatus,
    ObjectiveConfig,
    PersistenceError,
    RunConfig,
    SplitConfig,
    TrainingError,
    load_run_config_from_yaml,
)
from neuroforge.ml import train_baseline_model as real_train_baseline_model
from neuroforge.storage import (
    TrackingDatabase,
    load_artifact_manifest,
    load_experiment_record,
    load_suite_summary,
    load_verified_model_artifact,
)

FIXTURE_CSV = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_churn.csv"


def _build_run_config(
    output_dir: Path,
    *,
    dataset_path: str = "placeholder.csv",
    precision_threshold: float = 0.75,
    seed: int = 42,
    models: list[str] | None = None,
) -> RunConfig:
    return RunConfig(
        dataset=DatasetConfig(
            path=dataset_path,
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
                    threshold=precision_threshold,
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


def test_end_to_end_suite_artifacts_lifecycle_and_test_evaluation(tmp_path: Path) -> None:
    out_dir = tmp_path / "runs"
    config = _build_run_config(out_dir, precision_threshold=0.75, seed=42)
    original_dataset_path = config.dataset.path

    output = run_experiment_suite(config, data_path=FIXTURE_CSV)

    # Frozen RunConfig was not mutated by data_path override.
    assert config.dataset.path == original_dataset_path

    suite_dir = output.suite_dir
    assert suite_dir.is_dir()
    assert (suite_dir / "suite_summary.json").is_file()
    assert (suite_dir / "config_snapshot.yaml").is_file()
    assert (suite_dir / "dataset_profile.json").is_file()

    persisted_profile = DatasetProfileReport.model_validate(
        json.loads((suite_dir / "dataset_profile.json").read_text(encoding="utf-8"))
    )
    assert persisted_profile == output.dataset_profile
    assert persisted_profile.leakage_assessment.scope == "train_split_and_partition_overlap"
    assert persisted_profile.cross_split_duplicate_count == 0

    snapshot_cfg = load_run_config_from_yaml(
        (suite_dir / "config_snapshot.yaml").read_text(encoding="utf-8")
    )
    assert snapshot_cfg.dataset.path == str(FIXTURE_CSV)

    loaded_summary = load_suite_summary(suite_dir / "suite_summary.json")
    assert loaded_summary == output.summary
    assert loaded_summary.selection.selected_experiment_id is not None
    assert loaded_summary.final_test_report is not None
    assert loaded_summary.final_test_report.split == "test"

    assert len(output.experiments) == 3
    selected_count = 0
    rejected_count = 0
    expected_prefix = [
        ExperimentStatus.CREATED,
        ExperimentStatus.VALIDATED,
        ExperimentStatus.QUEUED,
        ExperimentStatus.RUNNING,
        ExperimentStatus.COMPLETED,
        ExperimentStatus.EVALUATED,
    ]

    for exp in output.experiments:
        exp_dir = suite_dir / "experiments" / exp.experiment_id
        assert (exp_dir / "experiment.json").is_file()
        assert (exp_dir / "artifact_manifest.json").is_file()
        assert (exp_dir / "model.joblib").is_file()

        persisted = load_experiment_record(exp_dir / "experiment.json")
        assert persisted == exp
        assert persisted.environment["python_version"]
        assert persisted.environment["os"]
        assert persisted.environment["cpu_count"]
        assert "git_commit" in persisted.environment
        assert persisted.environment["package_scikit-learn"] != "not-installed"
        assert persisted.config_snapshot["resolved_params"] is not None
        assert persisted.validation_report is not None
        assert persisted.validation_report.split == "validation"

        statuses = [item.to_status for item in persisted.status_history]
        assert statuses[:-1] == expected_prefix
        if persisted.experiment_id == loaded_summary.selection.selected_experiment_id:
            assert persisted.status == ExperimentStatus.SELECTED
            assert statuses[-1] == ExperimentStatus.SELECTED
            selected_count += 1
        else:
            assert persisted.status == ExperimentStatus.REJECTED
            assert statuses[-1] == ExperimentStatus.REJECTED
            rejected_count += 1

    assert selected_count == 1
    assert rejected_count == 2


def test_end_to_end_cli_runner_on_synthetic_churn(tmp_path: Path) -> None:
    cfg_path = tmp_path / "suite.yaml"
    out_dir = tmp_path / "cli_runs"
    cfg_model = _build_run_config(out_dir, dataset_path=str(FIXTURE_CSV), precision_threshold=0.75)
    cfg_path.write_text(
        yaml.safe_dump(cfg_model.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )

    cli_runner = CliRunner()
    result = cli_runner.invoke(
        app,
        ["run", "--data", str(FIXTURE_CSV), "--config", str(cfg_path)],
    )
    assert result.exit_code == 0, result.output
    assert "logistic_regression" in result.output
    assert "random_forest" in result.output
    assert "hist_gradient_boosting" in result.output
    assert "Final Test Evaluation (split=test" in result.output
    assert "D-018" in result.output

    suites = list(out_dir.glob("suite_*"))
    assert len(suites) == 1
    summary = load_suite_summary(suites[0] / "suite_summary.json")
    assert summary.selection.selected_experiment_id is not None
    assert summary.final_test_report is not None


def test_end_to_end_no_feasible_candidate_leaves_test_untouched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "infeasible_runs"
    config = _build_run_config(out_dir, precision_threshold=0.999, seed=42)

    verify_calls = 0

    def _spy_load_verified(*args: Any, **kwargs: Any) -> Any:
        nonlocal verify_calls
        verify_calls += 1
        return load_verified_model_artifact(*args, **kwargs)

    monkeypatch.setattr(app_runner, "load_verified_model_artifact", _spy_load_verified)

    output = run_experiment_suite(config, data_path=FIXTURE_CSV)

    assert verify_calls == 0
    assert output.summary.selection.selected_experiment_id is None
    assert output.summary.selection.selected_model_family is None
    assert output.summary.selection.feasible_candidates == []
    assert output.summary.final_test_report is None
    assert "No feasible candidate" in output.summary.selection.reason

    for exp in output.experiments:
        assert exp.status == ExperimentStatus.REJECTED
        assert exp.feasible is False
        persisted = load_experiment_record(
            output.suite_dir / "experiments" / exp.experiment_id / "experiment.json"
        )
        assert persisted.status == ExperimentStatus.REJECTED


def test_end_to_end_reproducibility_identical_metrics_for_same_seed(tmp_path: Path) -> None:
    config_a = _build_run_config(tmp_path / "run_a", precision_threshold=0.75, seed=42)
    config_b = _build_run_config(tmp_path / "run_b", precision_threshold=0.75, seed=42)

    out_a = run_experiment_suite(config_a, data_path=FIXTURE_CSV)
    out_b = run_experiment_suite(config_b, data_path=FIXTURE_CSV)

    assert len(out_a.experiments) == len(out_b.experiments) == 3
    for exp_a, exp_b in zip(out_a.experiments, out_b.experiments, strict=True):
        assert exp_a.dataset_fingerprint.sha256 == exp_b.dataset_fingerprint.sha256
        assert exp_a.split_metadata == exp_b.split_metadata
        assert exp_a.validation_report == exp_b.validation_report
        assert exp_a.feasible == exp_b.feasible
        assert exp_a.status == exp_b.status

    assert out_a.summary.selection.selected_model_family == (
        out_b.summary.selection.selected_model_family
    )
    assert out_a.summary.final_test_report == out_b.summary.final_test_report


def test_end_to_end_failure_retention_preserves_failed_experiment_and_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "failure_runs"
    config = _build_run_config(out_dir, precision_threshold=0.75, seed=42)

    def _failing_random_forest(
        model_family: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if model_family == "random_forest":
            raise TrainingError("Injected random_forest failure for verification.")
        return real_train_baseline_model(model_family, *args, **kwargs)

    monkeypatch.setattr(app_runner, "train_baseline_model", _failing_random_forest)

    output = run_experiment_suite(config, data_path=FIXTURE_CSV)

    by_family = {exp.model_family: exp for exp in output.experiments}
    rf_record = by_family["random_forest"]
    assert rf_record.status == ExperimentStatus.FAILED
    assert rf_record.error is not None
    assert rf_record.error.error_type == "TrainingError"
    assert "Injected random_forest failure" in rf_record.error.message
    assert rf_record.error.traceback_summary is not None
    assert rf_record.artifact_manifest is None
    assert rf_record.validation_report is None

    persisted_rf = load_experiment_record(
        output.suite_dir / "experiments" / rf_record.experiment_id / "experiment.json"
    )
    assert persisted_rf.status == ExperimentStatus.FAILED
    assert persisted_rf.error == rf_record.error

    assert by_family["logistic_regression"].status in {
        ExperimentStatus.SELECTED,
        ExperimentStatus.REJECTED,
    }
    assert by_family["hist_gradient_boosting"].status in {
        ExperimentStatus.SELECTED,
        ExperimentStatus.REJECTED,
    }
    assert rf_record.experiment_id in output.summary.selection.rejected_candidates
    assert output.summary.selection.selected_experiment_id is not None
    assert output.summary.final_test_report is not None


def test_end_to_end_artifact_verification_and_tamper_rejection(tmp_path: Path) -> None:
    out_dir = tmp_path / "tamper_runs"
    config = _build_run_config(out_dir, precision_threshold=0.75, seed=42)

    output = run_experiment_suite(config, data_path=FIXTURE_CSV)
    winner_id = output.summary.selection.selected_experiment_id
    assert winner_id is not None

    winner = next(exp for exp in output.experiments if exp.experiment_id == winner_id)
    assert winner.artifact_manifest is not None
    winner_dir = output.suite_dir / "experiments" / winner_id

    # Clean verification succeeds.
    loaded_pipeline = load_verified_model_artifact(winner_dir, winner.artifact_manifest)
    assert hasattr(loaded_pipeline, "predict_proba")

    # 1-byte tampering in a copied artifact directory must fail SHA-256 verification.
    tampered_dir = tmp_path / "tampered_exp"
    shutil.copytree(winner_dir, tampered_dir)
    model_file = tampered_dir / winner.artifact_manifest.relative_path
    original_bytes = bytearray(model_file.read_bytes())
    original_bytes[0] ^= 0xFF
    model_file.write_bytes(bytes(original_bytes))

    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        load_verified_model_artifact(tampered_dir, winner.artifact_manifest)

    manifest_from_disk = load_artifact_manifest(winner_dir)
    assert manifest_from_disk == winner.artifact_manifest


def test_end_to_end_winner_evaluates_test_once_and_subprocess_cli_works(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "spy_runs"
    config = _build_run_config(out_dir, precision_threshold=0.75, seed=42)

    verified_exp_ids: list[str] = []

    def _spy_load_verified(exp_dir: Path, manifest: Any) -> Any:
        verified_exp_ids.append(manifest.experiment_id)
        return load_verified_model_artifact(exp_dir, manifest)

    monkeypatch.setattr(app_runner, "load_verified_model_artifact", _spy_load_verified)
    output = run_experiment_suite(config, data_path=FIXTURE_CSV)

    assert output.summary.selection.selected_experiment_id is not None
    assert verified_exp_ids == [output.summary.selection.selected_experiment_id]

    # Verify real installed CLI console script via subprocess and config_snapshot.yaml replay.
    cli_exe = Path(sys.executable).with_name("neuroforge.exe")
    cmd_prefix = [str(cli_exe)] if cli_exe.is_file() else [sys.executable, "-m", "neuroforge.cli"]
    snapshot_cfg = output.suite_dir / "config_snapshot.yaml"
    replay_dir = tmp_path / "replay_runs"
    proc = subprocess.run(
        [*cmd_prefix, "run", "--config", str(snapshot_cfg), "--output-dir", str(replay_dir)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Final Test Evaluation (split=test" in proc.stdout
    assert len(list(replay_dir.glob("suite_*"))) == 1


def test_end_to_end_sqlite_tracking_logs_and_mlflow_failure_handling(tmp_path: Path) -> None:
    out_dir = tmp_path / "tracked"
    db_path = tmp_path / "custom_tracking.db"
    config = RunConfig(
        dataset=DatasetConfig(path=str(FIXTURE_CSV), target="churn", positive_class="yes"),
        split=SplitConfig(
            strategy="stratified_random",
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=42,
            acknowledge_iid=True,
        ),
        objective=ObjectiveConfig(metric="recall", direction="maximize", threshold=0.5),
        execution=ExecutionConfig(
            models=["logistic_regression"],
            seed=42,
            concurrency=1,
            n_jobs=1,
            output_dir=str(out_dir),
            tracking_db_path=str(db_path),
            mlflow_tracking_uri="sqlite:///unused_by_failing_adapter.db",
            mlflow_strict=False,
        ),
    )

    class _FailingAdapter:
        def log_experiment(self, *args: Any, **kwargs: Any) -> str:
            raise PersistenceError("Simulated MLflow backend offline.")

    output = run_experiment_suite(config, mlflow_adapter=_FailingAdapter())  # type: ignore[arg-type]
    assert db_path.is_file()
    assert any("MLflow tracking failed" in w for w in output.warnings)

    exp = output.experiments[0]
    exp_dir = output.suite_dir / "experiments" / exp.experiment_id
    assert (exp_dir / "execution.log").is_file()
    assert exp.preprocessing_summary["model_family"] == "logistic_regression"
    assert len(exp.logs) >= 5
    assert any("Simulated MLflow backend offline" in w for w in exp.tracking_warnings)

    db = TrackingDatabase(db_path)
    reconstructed_summary = db.reconstruct_suite_summary(output.summary.suite_id)
    assert reconstructed_summary == output.summary
    reconstructed_exp = db.get_experiment(output.summary.suite_id, exp.experiment_id)
    assert reconstructed_exp == exp

    strict_cfg = config.model_copy(
        update={
            "execution": config.execution.model_copy(update={"mlflow_strict": True}),
        }
    )
    with pytest.raises(PersistenceError, match="MLflow tracking failed"):
        run_experiment_suite(strict_cfg, mlflow_adapter=_FailingAdapter())  # type: ignore[arg-type]


def test_end_to_end_diagnostics_and_validation_threshold_tuning(tmp_path: Path) -> None:
    out_dir = tmp_path / "diag_runs"
    config = RunConfig(
        dataset=DatasetConfig(path=str(FIXTURE_CSV), target="churn", positive_class="yes"),
        split=SplitConfig(
            strategy="stratified_random",
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=42,
            acknowledge_iid=True,
        ),
        objective=ObjectiveConfig(
            metric="recall",
            direction="maximize",
            threshold=0.5,
            tune_threshold=True,
            constraints=[
                ConstraintSpec(
                    metric="precision",
                    operator=">=",
                    threshold=0.75,
                    evaluation_split="validation",
                )
            ],
        ),
        execution=ExecutionConfig(
            models=["logistic_regression", "random_forest"],
            seed=42,
            concurrency=1,
            n_jobs=1,
            output_dir=str(out_dir),
        ),
    )

    output = run_experiment_suite(config)
    winner_id = output.summary.selection.selected_experiment_id
    assert winner_id is not None
    winner = next(exp for exp in output.experiments if exp.experiment_id == winner_id)
    assert winner.validation_report is not None
    assert output.summary.final_test_report is not None
    # Final test evaluation must reuse the validation-tuned threshold (D-017).
    assert output.summary.final_test_report.threshold == winner.validation_report.threshold

    assert output.selected_diagnostics is not None
    diag_path = output.suite_dir / "experiments" / winner_id / "diagnostics.json"
    assert diag_path.is_file()
    loaded_diag = EvaluationDiagnosticsReport.model_validate(
        json.loads(diag_path.read_text(encoding="utf-8"))
    )
    assert loaded_diag == output.selected_diagnostics

    manual_diag = diagnose_experiment(output.suite_dir, "exp_001_logistic_regression")
    assert manual_diag.split == "validation"
    assert len(manual_diag.observations) >= 1
    assert len(manual_diag.hypotheses) >= 1

    repro = reproduce_experiment(output.suite_dir, winner_id, retrain=True)
    assert repro.reproducible is True
    assert repro.retrained_metrics_matched is True


def test_end_to_end_benchmark_enabled_suite_populates_metrics(tmp_path: Path) -> None:
    from neuroforge.domain import BenchmarkProtocolConfig

    out_dir = tmp_path / "bench_runs"
    config = RunConfig(
        dataset=DatasetConfig(path=str(FIXTURE_CSV), target="churn", positive_class="yes"),
        split=SplitConfig(
            strategy="stratified_random",
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=42,
            acknowledge_iid=True,
        ),
        objective=ObjectiveConfig(metric="recall", direction="maximize", threshold=0.5),
        execution=ExecutionConfig(
            models=["logistic_regression", "random_forest"],
            seed=42,
            concurrency=1,
            n_jobs=1,
            output_dir=str(out_dir),
            benchmark_enabled=True,
            benchmark_protocol=BenchmarkProtocolConfig(
                batch_size=1,
                warmup_runs=2,
                measurement_runs=10,
                thread_count=1,
            ),
        ),
    )

    output = run_experiment_suite(config)
    assert len(output.benchmark_reports) == 2
    for exp in output.experiments:
        assert exp.benchmark_summary is not None
        assert exp.benchmark_summary["baseline_p95_ms"] >= 0.0
        assert exp.benchmark_summary["best_size_mb"] > 0.0
        assert (
            output.suite_dir / "experiments" / exp.experiment_id / "benchmark_report.json"
        ).is_file()


def test_end_to_end_agentic_suite_and_decision_trace(tmp_path: Path) -> None:
    out_dir = tmp_path / "agent_e2e_runs"
    config = RunConfig(
        dataset=DatasetConfig(path=str(FIXTURE_CSV), target="churn", positive_class="yes"),
        split=SplitConfig(acknowledge_iid=True),
        objective=ObjectiveConfig(
            metric="recall",
            direction="maximize",
            threshold=0.5,
            constraints=[
                ConstraintSpec(metric="precision", operator=">=", threshold=0.75),
            ],
        ),
        execution=ExecutionConfig(
            models=["logistic_regression", "random_forest"],
            seed=42,
            concurrency=1,
            n_jobs=1,
            output_dir=str(out_dir),
        ),
        agent=AgentConfig(
            enabled=True,
            backend="heuristic",
            max_iterations=3,
            max_total_experiments=6,
            max_consecutive_invalid_proposals=2,
        ),
    )

    output = run_experiment_suite(config)
    assert output.decision_trace is not None
    assert (output.suite_dir / "decision_trace.json").is_file()
    persisted_trace = AgentDecisionTrace.model_validate(
        json.loads((output.suite_dir / "decision_trace.json").read_text(encoding="utf-8"))
    )
    assert persisted_trace == output.decision_trace
    assert len(persisted_trace.steps) >= 1
    assert len(output.experiments) <= 6
    assert output.summary.selection.selected_experiment_id is not None
    assert output.summary.final_test_report is not None
