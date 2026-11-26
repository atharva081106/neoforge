# NeuroForge — Phase 4 Specification: Hyperparameter Optimization

**Status:** Active Phase 4 Specification  
**Applies Decisions:** `D-001` through `D-023`

## 1. Objective

Provide deterministic, budget-bounded, constraint-aware Hyperparameter Optimization (HPO) using Optuna on validation data only (`D-017`), recording every trial as an immutable `ExperimentRecord` and retaining failed trials.

## 2. Configuration (`HpoConfig` in `RunConfig`)

- `enabled: bool = False` (default `False` preserves baseline-only suites)
- `max_trials_per_model: int = 10` (`1 <= max_trials_per_model <= 100`)
- `timeout_seconds_per_model: float | None = 120.0` (`> 0.0` if set)
- `max_total_experiments: int = 50` (hard suite cap across baselines + HPO trials)
- `seed: int = 42` (passed to `optuna.samplers.TPESampler`)
- `custom_search_spaces: dict[str, dict[str, SearchParamSpec]] = {}` (validated strictly against model-specific safe parameter allowlists and hardware bounds)

## 3. Search Spaces & Hardware Safety (`D-014`)

Bounded default search spaces (`src/neuroforge/ml/hpo.py`) keep memory and CPU runtime predictable on a 16 GB RAM laptop:
- `logistic_regression`: `C` (`1e-3..10.0`, log), `class_weight` (`None | "balanced"`)
- `random_forest`: `n_estimators` (`50..250`), `max_depth` (`3..20`), `min_samples_split` (`2..20`), `min_samples_leaf` (`1..10`), `class_weight` (`None | "balanced"`)
- `hist_gradient_boosting`: `learning_rate` (`0.01..0.3`, log), `max_iter` (`50..250`), `max_leaf_nodes` (`15..63`), `min_samples_leaf` (`10..50`), `l2_regularization` (`0.0..5.0`)

## 4. Constraint-Aware Optuna Policy & Test Protection

- `TPESampler(seed=seed, constraints_func=...)` uses Optuna's documented `<= 0` feasible / `> 0` violated convention.
- Objective function accepts `(X_train, y_train, X_val, y_val)` only; `(X_test, y_test)` are structurally unreachable from HPO (`D-017`).
- Every HPO trial saves `experiment.json`, `execution.log`, `model.joblib`, `artifact_manifest.json`, and updates SQLite. Failed trials are persisted as `FAILED` and never dropped.
- `CandidateSelector` selects the final winner across baselines + HPO trials using deterministic policy; `final_test_report` runs once on the winner only.
