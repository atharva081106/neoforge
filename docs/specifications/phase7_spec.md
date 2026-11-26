# NeuroForge — Phase 7 Specification: Constraint-Based Selection and Pareto Analysis

**Status:** Active Phase 7 Specification  
**Applies Decisions:** `D-001` through `D-025`

## 1. Generalized Constraints (`domain/config.py`, `domain/selection.py`)

`ConstraintSpec` supports both predictive validation metrics (`accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `pr_auc`) and Phase 6 measured operational metrics (`p95_inference_latency_ms`, `serialized_model_size_mb`, `peak_memory_mb`, `cold_start_ms`).
- `evaluation_split="test"` remains strictly forbidden (`D-017`).
- Operational constraints support optional `measurement_profile: BenchmarkProtocolConfig | None`.
- When any operational constraint or `pareto_objectives` metric is configured, `run_experiment_suite` automatically runs Phase 6 benchmarking (`benchmark_enabled` inferred `True`).

## 2. Pareto Frontier & Deterministic Ranking

- `ObjectiveConfig.pareto_objectives: list[ParetoObjectiveSpec]` defines multi-objective trade-off axes (`maximize` / `minimize`).
- Candidate A dominates candidate B iff A is at least as good as B on every Pareto objective and strictly better on at least one (`math.isclose(..., rel_tol=1e-12, abs_tol=1e-12)` for equality handling).
- Candidates are filtered by hard constraint feasibility first; infeasible candidates are rejected without relaxing constraints (`D-008`) and marked `feasible=False`.
- Feasible candidates are ranked deterministically by primary metric, constraint count, `pr_auc`, `p95_inference_latency_ms`, `serialized_model_size_mb`, `model_family`, and `experiment_id`.
- `suite_dir / "selection_report.json"` persists full constraint evaluations, Pareto frontier, selection decision, and limitations.
