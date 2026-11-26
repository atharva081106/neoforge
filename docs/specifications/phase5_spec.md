# NeuroForge — Phase 5 Specification: Evaluation and Failure Analysis

**Status:** Active Phase 5 Specification  
**Applies Decisions:** `D-001` through `D-023`

## 1. Objective

Provide prediction-grounded validation evaluation diagnostics, calibration measurement, validation-only threshold analysis/tuning (`D-017`), error pattern and subgroup slice reporting (aggregate, no raw row dumps), and permutation feature importance while separating verified observations from tentative hypotheses and limitations.

## 2. Core Contracts (`domain/diagnostics.py`)

- `ThresholdPoint`: `threshold`, `precision`, `recall`, `f1`, `accuracy`, `predicted_positives`, `feasible`
- `CalibrationBin` & `CalibrationReport`: `brier_score`, `ece`, `log_loss`, `bins` (`bin_lower`, `bin_upper`, `count`, `mean_predicted_prob`, `observed_positive_rate`)
- `CurvePoint` (`x`, `y`, `threshold`): used for ROC (`fpr`, `tpr`) and PR (`recall`, `precision`) curves
- `FeatureImportanceEntry`: `feature`, `importance_mean`, `importance_std`, `method`
- `SubgroupSliceMetric`: `feature`, `slice_value`, `count`, `positive_rate`, `accuracy`, `precision`, `recall`, `f1`, `fp_count`, `fn_count`
- `FeatureErrorPattern`: `feature`, `feature_type`, `summary`, `highest_error_group`, `highest_error_rate`, `group_count`
- `EvaluationDiagnosticsReport`:
  - `schema_version = "1.0"`
  - `experiment_id`, `model_family`, `split = "validation"`, `positive_class`, `threshold_used`, `recommended_validation_threshold`
  - `confusion_matrix`, `brier_score`, `ece`, `log_loss`
  - `threshold_sweep`, `calibration_bins`, `roc_curve`, `pr_curve`
  - `feature_importances`, `subgroup_metrics`, `error_patterns`
  - `observations: list[str]` (measured facts only)
  - `hypotheses: list[str]` (explicitly tentative engineering hypotheses)
  - `limitations: list[str]`

## 3. Data & Evaluation Integrity

- All threshold sweeps, threshold tuning (`objective.tune_threshold`), calibration, error slicing, and permutation importance run strictly on `(X_val, y_val)` (`D-017`). `X_test`/`y_test` are NEVER inspected by diagnostics or threshold tuning.
- Aggregate error summaries only; raw dataset rows are never serialized.
- `neuroforge diagnose <suite_dir> <experiment_id> [--output <json>]` runs/displays validation diagnostics on demand; `run_experiment_suite` writes `diagnostics.json` inside `experiments/<selected_exp_id>/diagnostics.json` (or for the best evaluated candidate when selected).
