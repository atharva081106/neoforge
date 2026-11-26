# NeuroForge Equal-Budget Planner Comparison

This report documents an actual measured comparison executed via [`scripts/benchmark_planners.py`](../../scripts/benchmark_planners.py) on [`tests/fixtures/synthetic_churn.csv`](../../tests/fixtures/synthetic_churn.csv), recorded verbatim in [`planner_comparison.json`](planner_comparison.json).

## Experimental Protocol

- **Dataset:** `tests/fixtures/synthetic_churn.csv` (240 rows, 7 columns, target `churn`, positive class `yes`; 168 train / 36 validation / 36 test rows)
- **Split Policy:** `stratified_random` (`70/15/15`, `seed=42`, `acknowledge_iid=True`)
- **Objective:** `maximize recall`
- **Hard Constraints:**
  - `precision >= 0.65` (`validation` split)
  - `p95_inference_latency_ms <= 25.0` (`benchmark` protocol: `batch_size=1`, `warmup_runs=20`, `measurement_runs=100`, `thread_count=1`)
- **Pareto Axes:** `recall` (maximize), `p95_inference_latency_ms` (minimize), `serialized_model_size_mb` (minimize)
- **Model Families:** `logistic_regression`, `random_forest`, `hist_gradient_boosting`
- **Experiment Budget Cap:** `9` total experiments across Baseline, Optuna HPO, and Bounded Agentic Planner (`EvidenceHeuristicPlanner`).

## Measured Results

| Mode | Total Runs | Feasible | Selected Candidate | Val Recall | Val Precision | Test Recall (Protected) | Test Precision (Protected) | Test F1 (Protected) | Best Runtime p95 (ms) | Best Size (MB) | Wall Clock (s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** | 3 | 2 | `exp_003_hist_gradient_boosting` | 0.9167 | 0.8462 | 0.8696 | 0.8000 | 0.8333 | 14.418 | 0.0993 | 24.222 |
| **Optuna HPO** | 9 | 6 | `exp_004_logistic_regression_hpo_000` | 1.0000 | 0.7500 | 0.9565 | 0.7857 | 0.8627 | 6.681 | 0.0049 | 45.816 |
| **Agentic (Bounded)** | 6 | 4 | `exp_004_logistic_regression_agent` | 0.9583 | 0.7931 | 0.9565 | 0.8462 | 0.8980 | 6.874 | 0.0049 | 25.900 |

## Key Engineering Takeaways & Limitations

1. **Early Convergence Without Overfitting Validation:** Optuna HPO exhausted all 9 trials (45.816 s) and found a configuration scoring `1.0000` validation recall (`0.7500` validation precision), whereas the bounded LangGraph agent converged after 6 total experiments (25.900 s, stopping cleanly on diminishing returns) with higher held-out test F1 (`0.8980` vs `0.8627`).
2. **Operational + Predictive Joint Selection:** Both HPO and Agentic planners shifted candidate selection from `hist_gradient_boosting` (`14.418 ms`, `0.0993 MB`) to regularized `logistic_regression` (`~6.7–6.9 ms`, `0.0049 MB`), delivering >2x lower p95 latency and ~20x smaller serialized artifact size while surpassing baseline recall.
3. **Dataset Size Caveat:** `synthetic_churn.csv` is a 240-row benchmark fixture (36 validation rows and 36 test rows under 70/15/15 stratified splitting). Exact rankings and small-split differences on compact fixtures carry higher statistical variance and should not be generalized as universal dominance claims across all tabular datasets.
