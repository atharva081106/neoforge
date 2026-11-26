"""Integration tests for Phase 4 Optuna HPO, budget enforcement, and reproducibility."""

import json
from pathlib import Path
from typing import Any

import pytest

from neuroforge.app import reproduce_experiment, run_experiment_suite
from neuroforge.app import runner as app_runner
from neuroforge.domain import (
    ConstraintSpec,
    DatasetConfig,
    ExecutionConfig,
    ExperimentStatus,
    HpoConfig,
    ObjectiveConfig,
    RunConfig,
    SearchParamSpec,
    SplitConfig,
    TrainingError,
)
from neuroforge.ml import train_baseline_model as real_train_baseline_model

FIXTURE_CSV = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_churn.csv"


def _make_hpo_config(
    output_dir: Path,
    *,
    models: list[str] | None = None,
    max_trials_per_model: int = 3,
    max_total_experiments: int = 20,
    seed: int = 42,
    precision_threshold: float = 0.75,
) -> RunConfig:
    return RunConfig(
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
            models=models or ["logistic_regression", "random_forest"],
            seed=seed,
            concurrency=1,
            n_jobs=1,
            output_dir=str(output_dir),
        ),
        hpo=HpoConfig(
            enabled=True,
            max_trials_per_model=max_trials_per_model,
            timeout_seconds_per_model=60.0,
            max_total_experiments=max_total_experiments,
            seed=seed,
            custom_search_spaces={
                "logistic_regression": {
                    "C": SearchParamSpec(param_type="float", low=0.05, high=5.0, log=True),
                    "class_weight": SearchParamSpec(
                        param_type="categorical",
                        choices=[None, "balanced"],
                    ),
                },
                "random_forest": {
                    "n_estimators": SearchParamSpec(param_type="int", low=20, high=60, step=20),
                    "max_depth": SearchParamSpec(param_type="int", low=3, high=8, step=1),
                },
            },
        ),
    )


def test_hpo_end_to_end_determinism_reproduction_and_test_protection(tmp_path: Path) -> None:
    cfg_a = _make_hpo_config(tmp_path / "runs_a", max_trials_per_model=3, seed=42)
    cfg_b = _make_hpo_config(tmp_path / "runs_b", max_trials_per_model=3, seed=42)

    out_a = run_experiment_suite(cfg_a)
    out_b = run_experiment_suite(cfg_b)

    # 2 baselines + (2 * 3) HPO trials = 8 total experiments.
    assert len(out_a.experiments) == len(out_b.experiments) == 8
    assert (out_a.suite_dir / "hpo_summary.json").is_file()
    hpo_payload = json.loads((out_a.suite_dir / "hpo_summary.json").read_text(encoding="utf-8"))
    assert len(hpo_payload["studies"]) == 2
    assert hpo_payload["studies"][0]["executed_trials"] == 3

    for exp_a, exp_b in zip(out_a.experiments, out_b.experiments, strict=True):
        assert (
            exp_a.config_snapshot["requested_params"] == exp_b.config_snapshot["requested_params"]
        )
        assert exp_a.validation_report == exp_b.validation_report
        assert exp_a.status == exp_b.status

    assert out_a.summary.selection.selected_experiment_id is not None
    assert out_a.summary.final_test_report is not None
    assert out_a.summary.final_test_report.split == "test"

    # Reproducing an HPO trial must retrain with the exact trial requested_params and seed.
    hpo_trial = next(exp for exp in out_a.experiments if "_hpo_" in exp.experiment_id)
    repro = reproduce_experiment(out_a.suite_dir, hpo_trial.experiment_id, retrain=True)
    assert repro.reproducible is True
    assert repro.retrained_metrics_matched is True
    assert repro.retrained_max_metric_diff is not None
    assert repro.retrained_max_metric_diff <= 1e-12


def test_hpo_enforces_max_total_experiments_budget(tmp_path: Path) -> None:
    # 2 baselines + max_total_experiments=4 -> at most 2 HPO trials executed total.
    cfg = _make_hpo_config(
        tmp_path / "budget_runs",
        models=["logistic_regression", "random_forest"],
        max_trials_per_model=5,
        max_total_experiments=4,
    )
    out = run_experiment_suite(cfg)
    assert len(out.experiments) == 4
    assert sum(s["executed_trials"] for s in out.hpo_summaries) == 2


def test_hpo_retains_failed_trials_and_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_hpo_config(
        tmp_path / "failed_hpo",
        models=["logistic_regression"],
        max_trials_per_model=3,
        max_total_experiments=10,
    )

    call_count = 0

    def _fail_first_hpo_trial(model_family: str, *args: Any, **kwargs: Any) -> Any:
        nonlocal call_count
        call_count += 1
        # Call 1 = baseline; Call 2 = first HPO trial (inject failure); Calls 3,4 succeed.
        if call_count == 2:
            raise TrainingError("Injected HPO trial failure.")
        return real_train_baseline_model(model_family, *args, **kwargs)

    monkeypatch.setattr(app_runner, "train_baseline_model", _fail_first_hpo_trial)

    out = run_experiment_suite(cfg)
    assert len(out.experiments) == 4
    failed = [exp for exp in out.experiments if exp.status == ExperimentStatus.FAILED]
    assert len(failed) == 1
    assert "_hpo_000" in failed[0].experiment_id
    assert failed[0].error is not None
    assert "Injected HPO trial failure" in failed[0].error.message
    assert out.hpo_summaries[0]["failed_trials"] == 1
    assert out.hpo_summaries[0]["completed_trials"] == 2
    assert out.summary.selection.selected_experiment_id is not None
