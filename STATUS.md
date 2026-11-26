# NeuroForge — Current Project Status

**Status:** Phase 5 Complete & Verified — Starting Phase 6 (Model Optimization and Benchmarking)  
**Implementation:** Phases 1–5 complete and verified  
**Current gate:** Phase 6 — Model Optimization and Benchmarking  
**Last verified commit:** `faa66b0` (Phase 5 commit immediately following)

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

### Phase 4 (`faa66b0`)
- `D-023`: Bounded constraint-aware Optuna TPE HPO (`ml/hpo.py`), `hpo_summary.json`, trial-level persistence & reproduction, 252 tests.

### Phase 5 — Evaluation and Failure Analysis (Verified)
- `D-024`: Aligned Phases 6–8 sequence (`Optimization -> Selection/Pareto -> Agentic`).
- Pure domain diagnostic schemas (`domain/diagnostics.py`), validation-only threshold sweep/tuning (`ObjectiveConfig.tune_threshold`), calibration (`brier_score`, `ece`, `log_loss`, 10 reliability bins), ROC/PR curves, validation permutation feature importances, subgroup slice metrics, aggregate FP/FN error patterns, strictly separated `observations` vs `hypotheses` vs `DIAGNOSTIC_LIMITATIONS`.
- Integrated single-verify winner evaluation + `diagnostics.json` generation into `runner.py`, `reproduce.py`, and `neuroforge diagnose` CLI.
- **Verification Evidence:** `299 passed, 6 warnings in 45.01s` (`pytest`), `ruff check .` passed, `ruff format --check .` clean.

## Next Task (Phase 6)

Implement **Phase 6 — Model Optimization and Benchmarking**:
- Evaluate and install `skl2onnx` + `onnxruntime` (and `psutil` for peak RSS measurement) inside `.venv`.
- Implement repeatable benchmarking protocol (`cold_start_ms`, `warm p50/p95/p99`, throughput, serialized artifact size MB, peak RSS memory MB, thread count, hardware context).
- Implement ONNX export (+ dynamic quantization where supported) for trained scikit-learn `Pipeline`s, verify numerical prediction parity vs original `joblib` pipeline, measure actual speed/size/quality trade-offs, and enforce optimization acceptance policy.
