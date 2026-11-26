"""Reproducible equal-budget comparison: Baseline vs Optuna HPO vs NeuroForge Agentic Planner."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

from neuroforge.app.runner import SuiteExecutionOutput, run_experiment_suite
from neuroforge.domain.config import (
    AgentConfig,
    ConstraintSpec,
    DatasetConfig,
    ExecutionConfig,
    HpoConfig,
    ObjectiveConfig,
    ParetoObjectiveSpec,
    RunConfig,
    SplitConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "tests" / "fixtures" / "synthetic_churn.csv"
MODELS = ["logistic_regression", "random_forest", "hist_gradient_boosting"]


def _build_config(
    mode: str,
    *,
    output_dir: Path,
) -> RunConfig:
    objective = ObjectiveConfig(
        metric="recall",
        direction="maximize",
        threshold=0.5,
        constraints=[
            ConstraintSpec(
                metric="precision",
                operator=">=",
                threshold=0.65,
                evaluation_split="validation",
            ),
            ConstraintSpec(
                metric="p95_inference_latency_ms",
                operator="<=",
                threshold=25.0,
                evaluation_split="benchmark",
            ),
        ],
        pareto_objectives=[
            ParetoObjectiveSpec(metric="recall", direction="maximize"),
            ParetoObjectiveSpec(metric="p95_inference_latency_ms", direction="minimize"),
            ParetoObjectiveSpec(metric="serialized_model_size_mb", direction="minimize"),
        ],
    )
    hpo = HpoConfig(
        enabled=(mode == "hpo"),
        max_trials_per_model=2,
        max_total_experiments=9,
        seed=42,
    )
    agent = AgentConfig(
        enabled=(mode == "agent"),
        backend="heuristic",
        max_iterations=6,
        max_total_experiments=9,
    )
    return RunConfig(
        dataset=DatasetConfig(
            path=str(DATASET_PATH),
            target="churn",
            positive_class="yes",
        ),
        split=SplitConfig(strategy="stratified_random", acknowledge_iid=True, seed=42),
        objective=objective,
        execution=ExecutionConfig(
            models=MODELS,
            seed=42,
            concurrency=1,
            n_jobs=2,
            output_dir=str(output_dir),
            benchmark_enabled=True,
        ),
        hpo=hpo,
        agent=agent,
    )


def _summarize_run(mode: str, out: SuiteExecutionOutput, wall_sec: float) -> dict[str, Any]:
    sel = out.summary.selection
    sel_rec = next(
        (e for e in out.experiments if e.experiment_id == sel.selected_experiment_id), None
    )
    val_metrics = (
        {k: v.value for k, v in sel_rec.validation_report.metrics.items()}
        if sel_rec and sel_rec.validation_report
        else {}
    )
    test_metrics = (
        {k: v.value for k, v in out.summary.final_test_report.metrics.items()}
        if out.summary.final_test_report
        else {}
    )
    bm = sel_rec.benchmark_summary if sel_rec and sel_rec.benchmark_summary else {}
    return {
        "mode": mode,
        "suite_id": out.summary.suite_id,
        "total_experiments": len(out.experiments),
        "feasible_count": len(sel.feasible_candidates),
        "pareto_optimal_count": sum(1 for p in sel.pareto_frontier if p.is_pareto_optimal),
        "selected_experiment_id": sel.selected_experiment_id,
        "selected_model_family": sel.selected_model_family,
        "val_recall": val_metrics.get("recall"),
        "val_precision": val_metrics.get("precision"),
        "val_f1": val_metrics.get("f1"),
        "test_recall": test_metrics.get("recall"),
        "test_precision": test_metrics.get("precision"),
        "test_f1": test_metrics.get("f1"),
        "best_variant": bm.get("best_variant"),
        "best_p95_ms": bm.get("best_p95_ms"),
        "best_size_mb": bm.get("best_size_mb"),
        "wall_clock_seconds": round(wall_sec, 3),
        "agent_stop_reason": out.decision_trace.stop_reason if out.decision_trace else None,
        "agent_steps": len(out.decision_trace.steps) if out.decision_trace else 0,
    }


def main() -> None:
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="nf_bench_") as tmp_dir:
        base_out = Path(tmp_dir)
        for mode in ("baseline", "hpo", "agent"):
            cfg = _build_config(mode, output_dir=base_out / mode)
            t0 = time.perf_counter()
            out = run_experiment_suite(cfg)
            elapsed = time.perf_counter() - t0
            results.append(_summarize_run(mode, out, elapsed))

    dest_json = REPO_ROOT / "docs" / "benchmarks" / "planner_comparison.json"
    dest_json.parent.mkdir(parents=True, exist_ok=True)
    dest_json.write_text(
        json.dumps(
            {
                "dataset": DATASET_PATH.relative_to(REPO_ROOT).as_posix(),
                "objective": (
                    "maximize recall subject to precision >= 0.65 (validation) "
                    "& p95 <= 25.0 ms (benchmark)"
                ),
                "models": MODELS,
                "equal_experiment_budget": 9,
                "runs": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
