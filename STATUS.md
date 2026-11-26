# NeuroForge — Current Project Status

**Status:** Phase 4 Complete & Verified — Starting Phase 5 (Evaluation and Failure Analysis)  
**Implementation:** Phases 1, 2, 3, and 4 complete and verified  
**Current gate:** Phase 5 — Evaluation and Failure Analysis  
**Last verified commit:** `e37111f` (Phase 4 commit immediately following)

## Current Vision

Build an evidence-grounded autonomous ML experimentation and engineering platform. Deterministic components execute, measure, validate, and select. AI agents propose experiments and explain verified evidence.

## Completed

### Phase 0 (`2ede8b2`)
- Governance/spec baseline at repository root, Git (`main`), Python 3.11.15 `.venv` via `uv`, `D-001`–`D-020`.

### Phase 1 (`ff206d4`..`4d707c4`)
- Pure domain layer, CSV ingestion/fingerprinting/validation, 3-way stratified split, model-specific pipelines, atomic JSON + SHA-256 `joblib` store, serial runner (`D-017`), CLI `run`, 169 tests.

### Phase 2 (`c408355`)
- `D-021`: Pandas + Pydantic profiler (`dataset_profile.json`), categorized findings, `LEAKAGE_LIMITATIONS`, `neuroforge profile` CLI, 208 tests.

### Phase 3 (`e37111f`)
- `D-022`: Authoritative local SQLite index (`neuroforge.db`), optional `mlflow-skinny` mirror adapter, `execution.log`, `preprocessing_summary`, `neuroforge history`/`show`/`reproduce` CLI, 238 tests.

### Phase 4 — Hyperparameter Optimization (Verified)
- `D-023`: Added `optuna==4.9.0` (`TPESampler(seed=..., constraints_func=...)`) in `.venv` and `pyproject.toml`.
- Added `SearchParamSpec`, `HpoConfig`, and `SAFE_SEARCH_BOUNDS` in `domain/config.py`; parameter allowlist/bounds validator `validate_model_params` in `ml/registry.py`.
- Implemented validation-only constrained Optuna search (`src/neuroforge/ml/hpo.py`), integrated into `runner.py` (`hpo_summary.json`, `max_total_experiments`, trial-level `ExperimentRecord` + SQLite + artifact persistence, failed trial retention) and `reproduce.py`.
- **Verification Evidence:** `252 passed, 6 warnings in 36.78s` (`pytest`), `ruff check .` passed, `ruff format --check .` clean.

## Next Task (Phase 5)

Implement **Phase 5 — Evaluation and Failure Analysis**:
- Pure domain diagnostic schemas (`domain/diagnostics.py`) strictly separating measured `observations` from `hypotheses` and `limitations`.
- Threshold sweep & optional validation-only threshold tuning, Brier score + Expected Calibration Error (ECE) + calibration reliability bins, ROC/PR curves, FP/FN feature-level error patterns, subgroup slice metrics, and validation permutation feature importance (`ml/diagnostics.py`).
- Persist `diagnostics.json` on validation split and expose `neuroforge diagnose <suite_dir> <experiment_id>`.
