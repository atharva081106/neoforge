"""Unit and integration tests for Phase 7 operational constraints and Pareto selection."""

import json
from pathlib import Path

from neuroforge.app import run_experiment_suite
from neuroforge.domain import (
    BenchmarkProtocolConfig,
    ConstraintSpec,
    DatasetConfig,
    DatasetFingerprint,
    EvaluationReport,
    ExecutionConfig,
    ExperimentRecord,
    ExperimentStatus,
    MetricValue,
    ObjectiveConfig,
    ParetoObjectiveSpec,
    RunConfig,
    SplitConfig,
    SplitMetadata,
    compute_pareto_frontier,
    evaluate_constraints,
    load_run_config_from_yaml,
    select_candidate,
)

FIXTURE_CSV = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_churn.csv"


def _make_record(
    exp_id: str,
    model_family: str,
    *,
    recall: float,
    precision: float,
    p95_ms: float | None,
    size_mb: float | None,
) -> ExperimentRecord:
    report = EvaluationReport(
        split="validation",
        positive_class="yes",
        threshold=0.5,
        metrics={
            "recall": MetricValue(name="recall", value=recall),
            "precision": MetricValue(name="precision", value=precision),
            "pr_auc": MetricValue(name="pr_auc", value=0.80),
        },
        confusion_matrix={"tn": 10, "fp": 2, "fn": 2, "tp": 10},
    )
    bench = (
        {"best_p95_ms": p95_ms, "best_size_mb": size_mb}
        if p95_ms is not None and size_mb is not None
        else None
    )
    return ExperimentRecord(
        experiment_id=exp_id,
        suite_id="suite_test",
        status=ExperimentStatus.EVALUATED,
        config_snapshot={"model_family": model_family},
        dataset_fingerprint=DatasetFingerprint(
            file_path="dummy.csv",
            file_size_bytes=100,
            sha256="abc",
            num_rows=100,
            num_columns=5,
            columns=["a", "churn"],
            dtypes={"a": "float64", "churn": "object"},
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
            train_class_counts={"0": 35, "1": 35},
            val_class_counts={"0": 8, "1": 7},
            test_class_counts={"0": 8, "1": 7},
        ),
        validation_report=report,
        benchmark_summary=bench,
    )


def test_operational_constraint_evaluation_and_missing_benchmark_failure() -> None:
    rec_fast = _make_record(
        "exp_fast",
        "logistic_regression",
        recall=0.85,
        precision=0.80,
        p95_ms=2.0,
        size_mb=0.1,
    )
    rec_slow = _make_record(
        "exp_slow",
        "random_forest",
        recall=0.92,
        precision=0.82,
        p95_ms=150.0,
        size_mb=5.0,
    )
    rec_unbench = _make_record(
        "exp_unbench",
        "hist_gradient_boosting",
        recall=0.95,
        precision=0.85,
        p95_ms=None,
        size_mb=None,
    )

    objective = ObjectiveConfig(
        metric="recall",
        direction="maximize",
        constraints=[
            ConstraintSpec(metric="precision", operator=">=", threshold=0.75),
            ConstraintSpec(metric="p95_inference_latency_ms", operator="<=", threshold=100.0),
            ConstraintSpec(metric="serialized_model_size_mb", operator="<=", threshold=100.0),
        ],
    )
    missing_eval = evaluate_constraints(
        rec_unbench.validation_report,  # type: ignore[arg-type]
        objective.constraints,
        benchmark_summary=None,
    )
    assert missing_eval[0].passed is True
    assert missing_eval[1].passed is False
    assert missing_eval[1].observed_value is None

    selection = select_candidate([rec_fast, rec_slow, rec_unbench], objective)
    assert selection.selected_experiment_id == "exp_fast"
    assert selection.feasible_candidates == ["exp_fast"]
    assert "exp_slow" in selection.rejected_candidates
    assert "exp_unbench" in selection.rejected_candidates


def test_pareto_frontier_dominance_and_tradeoffs() -> None:
    # A: recall 0.90, p95 10ms (Pareto-optimal)
    # B: recall 0.85, p95 2ms  (Pareto-optimal: faster than A)
    # C: recall 0.85, p95 15ms (Dominated by A AND B)
    # D: recall 0.99, p95 1ms  (Infeasible precision=0.50 -> excluded from frontier)
    rec_a = _make_record(
        "exp_a", "random_forest", recall=0.90, precision=0.80, p95_ms=10.0, size_mb=1.0
    )
    rec_b = _make_record(
        "exp_b", "logistic_regression", recall=0.85, precision=0.80, p95_ms=2.0, size_mb=0.1
    )
    rec_c = _make_record(
        "exp_c", "hist_gradient_boosting", recall=0.85, precision=0.80, p95_ms=15.0, size_mb=2.0
    )
    rec_d = _make_record(
        "exp_d", "random_forest", recall=0.99, precision=0.50, p95_ms=1.0, size_mb=0.1
    )

    axes = [
        ParetoObjectiveSpec(metric="recall", direction="maximize"),
        ParetoObjectiveSpec(metric="p95_inference_latency_ms", direction="minimize"),
    ]
    objective = ObjectiveConfig(
        metric="recall",
        direction="maximize",
        constraints=[ConstraintSpec(metric="precision", operator=">=", threshold=0.75)],
        pareto_objectives=axes,
    )
    sel = select_candidate([rec_a, rec_b, rec_c, rec_d], objective)
    assert sel.selected_experiment_id == "exp_a"
    by_id = {e.experiment_id: e for e in sel.pareto_frontier}
    assert by_id["exp_a"].is_pareto_optimal is True
    assert by_id["exp_b"].is_pareto_optimal is True
    assert by_id["exp_c"].is_pareto_optimal is False
    assert sorted(by_id["exp_c"].dominated_by) == ["exp_a", "exp_b"]
    assert by_id["exp_d"].feasible is False
    assert by_id["exp_d"].is_pareto_optimal is False

    # Direct compute_pareto_frontier check
    direct = compute_pareto_frontier(
        [rec_a, rec_b, rec_c], axes, feasible_ids={"exp_a", "exp_b", "exp_c"}
    )
    assert [e.experiment_id for e in direct if e.is_pareto_optimal] == ["exp_a", "exp_b"]


def test_end_to_end_churn_operational_constraints_auto_benchmark_and_pareto(
    tmp_path: Path,
) -> None:
    # Exact headline objective from PROJECT_MASTER_SPEC.md section 4.
    yaml_cfg = f"""
schema_version: "1.0"
dataset:
  path: "{FIXTURE_CSV.as_posix()}"
  target: "churn"
  positive_class: "yes"
split:
  strategy: "stratified_random"
  train_ratio: 0.70
  val_ratio: 0.15
  test_ratio: 0.15
  seed: 42
  acknowledge_iid: true
objective:
  metric: "recall"
  direction: "maximize"
  threshold: 0.5
  constraints:
    - metric: "precision"
      operator: ">="
      threshold: 0.75
      evaluation_split: "validation"
    - metric: "p95_inference_latency_ms"
      operator: "<="
      threshold: 100.0
      measurement_profile:
        batch_size: 1
        warmup_runs: 2
        measurement_runs: 10
        thread_count: 1
    - metric: "serialized_model_size_mb"
      operator: "<="
      threshold: 100.0
  pareto_objectives:
    - metric: "recall"
      direction: "maximize"
    - metric: "p95_inference_latency_ms"
      direction: "minimize"
    - metric: "serialized_model_size_mb"
      direction: "minimize"
execution:
  models: ["logistic_regression", "random_forest", "hist_gradient_boosting"]
  seed: 42
  concurrency: 1
  n_jobs: 1
  output_dir: "{(tmp_path / "runs").as_posix()}"
"""
    cfg = load_run_config_from_yaml(yaml_cfg)
    output = run_experiment_suite(cfg)

    assert output.summary.selection.selected_experiment_id is not None
    assert len(output.benchmark_reports) == 3
    assert len(output.summary.selection.pareto_frontier) == 3
    assert any(e.is_pareto_optimal for e in output.summary.selection.pareto_frontier)
    assert (output.suite_dir / "selection_report.json").is_file()
    sel_report = json.loads(
        (output.suite_dir / "selection_report.json").read_text(encoding="utf-8")
    )
    assert len(sel_report["candidates"]) == 3
    assert output.summary.final_test_report is not None

    # Impossible size constraint rejects all candidates cleanly without relaxing constraints.
    tight_cfg = RunConfig(
        dataset=DatasetConfig(path=str(FIXTURE_CSV), target="churn", positive_class="yes"),
        split=SplitConfig(acknowledge_iid=True),
        objective=ObjectiveConfig(
            metric="recall",
            direction="maximize",
            constraints=[
                ConstraintSpec(
                    metric="serialized_model_size_mb",
                    operator="<=",
                    threshold=0.00001,
                    measurement_profile=BenchmarkProtocolConfig(
                        batch_size=1,
                        warmup_runs=1,
                        measurement_runs=5,
                        thread_count=1,
                    ),
                )
            ],
        ),
        execution=ExecutionConfig(
            models=["logistic_regression"],
            n_jobs=1,
            output_dir=str(tmp_path / "tight_runs"),
        ),
    )
    tight_out = run_experiment_suite(tight_cfg)
    assert tight_out.summary.selection.selected_experiment_id is None
    assert tight_out.summary.final_test_report is None
