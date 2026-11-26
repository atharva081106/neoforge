# NeuroForge — Current Project Status

**Status:** Phase 9 Complete & Verified — Starting Phase 10 (API and User Interface)  
**Implementation:** Phases 1–9 complete and verified  
**Current gate:** Phase 10 — FastAPI Backend and React + TypeScript Dashboard  
**Last verified commit:** `4fb1158` (Phase 9 commit immediately following)

## Current Vision

Build an evidence-grounded autonomous ML experimentation and engineering platform. Deterministic components execute, measure, validate, and select. AI agents propose experiments and explain verified evidence.

## Completed

### Phases 0–8 (`2ede8b2`..`4fb1158`)
- Core deterministic ML execution engine, Dataset Intelligence profiler, SQLite + optional MLflow tracking & reproducibility verification, constrained Optuna HPO, validation-only diagnostics & threshold tuning, latency/size/memory benchmarking & ONNX/zlib optimization, generalized constraint-based selection + Pareto frontier, and bounded LangGraph agentic planning.

### Phase 9 — Artifact Registry and Deployment (Verified)
- Pure domain contracts (`domain/registry_models.py`): `RegistryStage` (`STAGING`, `PRODUCTION`, `ARCHIVED`), `FeatureFieldSpec`, `RegisteredModelVersion`, `RegistryCatalog`, `PredictionResult`, `DeploymentPackageManifest`.
- Versioned atomic local registry (`storage/registry.py`): pre-registration and pre-promotion SHA-256 verification via `hmac.compare_digest`, path traversal prevention on `model_name`/`version`, zero-retraining promotion and rollback, and runtime variant selection (`auto`, `joblib`, `onnx_runtime`).
- Verified inference & deployment packaging (`ml/inference.py`): `validate_inference_records` enforcing strict column, type, and nullability contracts; unified verified inference for both `joblib` and `onnx_runtime` (`BytesIO` / in-memory `InferenceSession`); self-contained bundle export (`deployment_manifest.json`, standalone `serve_predict.py`, `README.md`).
- CLI commands (`cli.py`): `register`, `models`, `promote`, `rollback`, `predict`, `export-bundle`.
- **Verification Evidence:** `380 passed, 6 warnings in 82.49s` (`pytest -v`), `ruff check .` passed, `ruff format --check .` clean (90 files). Verified `joblib` vs `onnx_runtime` parity (`<1e-4`), tamper rejection, and standalone `serve_predict.py` subprocess execution.

## Next Task (Phase 10)

Implement **Phase 10 — API and User Interface**:
- Document `D-027` (`FastAPI` + `Uvicorn`) and `D-028` (`React` + `TypeScript` + `Vite`), add FastAPI/Uvicorn to `pyproject.toml` and `.venv`.
- Implement FastAPI application (`src/neuroforge/api/`) exposing real read/run/diagnostics/benchmark/pareto/agent-trace/registry/predict endpoints plus `neuroforge serve`.
- Build React + TypeScript + Vite dashboard (`frontend/`) consuming live API endpoints without fabricated metrics.
