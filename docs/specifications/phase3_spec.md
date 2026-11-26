# NeuroForge — Phase 3 Specification: Experiment Tracking and Reproducibility

**Status:** Active Phase 3 Specification  
**Applies Decisions:** `D-001` through `D-022`

## 1. Authoritative Local Tracking Architecture (`D-022`)

- **Authoritative store:** Atomic JSON files (`experiment.json`, `artifact_manifest.json`, `suite_summary.json`, `dataset_profile.json`, `execution.log`) + local `sqlite3` relational index (`<output_dir>/neuroforge.db` by default or `execution.tracking_db_path`).
- **Optional mirror:** `MLflowTrackingAdapter` (`mlflow-skinny` optional dependency) mirrors params, metrics, tags, and artifacts when `execution.mlflow_tracking_uri` is configured. Authoritative SQLite/JSON writes never depend on MLflow availability; tracking failures are recorded explicitly in `tracking_warnings` (or fail cleanly if `mlflow_strict: true`).

## 2. Reproducibility & Provenance Extensions

- `ExperimentRecord` records `preprocessing_summary: dict[str, Any]`, `logs: list[str]`, and `tracking_warnings: list[str]` (backwards-compatible defaults).
- Each experiment writes `<exp_dir>/execution.log` atomically.
- `RunConfig.execution` accepts optional `tracking_db_path`, `mlflow_tracking_uri`, and `mlflow_strict: bool = False`.

## 3. Experiment Reconstruction & CLI Commands

- `neuroforge history [--output-dir runs] [--db <path>] [--limit 20]`
- `neuroforge show <suite_id> [--output-dir runs] [--db <path>]`
- `neuroforge reproduce <suite_dir> <experiment_id> [--no-retrain] [--data <csv>]`
  - Verifies dataset SHA-256 against `dataset_fingerprint.sha256`
  - Reconstructs split and verifies `SplitMetadata`
  - Verifies and evaluates `model.joblib` via SHA-256 manifest
  - Optionally retrains from `config_snapshot` and reports `max_metric_diff`
