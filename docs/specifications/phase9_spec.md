# NeuroForge — Phase 9 Specification: Artifact Registry and Deployment

**Status:** Active Phase 9 Specification  
**Applies Decisions:** `D-001` through `D-026`

## 1. Versioned Local Artifact Registry (`storage/registry.py`)

- Persisted at `<registry_dir>/registry.json` (atomic JSON writes) with versioned directories `<registry_dir>/<model_name>/<version>/`.
- Stages: `STAGING`, `PRODUCTION`, `ARCHIVED`.
- **Pre-registration integrity verification:** Every source artifact (`model.joblib`, `artifact_manifest.json`, and accepted ONNX/compressed artifacts if present) MUST pass SHA-256 verification against its manifest BEFORE copying into the registry.
- **Promotion & Rollback:** Promoting a version to `PRODUCTION` verifies all `artifact_files` SHA-256 digests in the registered directory and archives the prior `PRODUCTION` version. Rollback restores a verified prior version (`ARCHIVED` or explicit `--to-version`) back to `PRODUCTION` without re-training.
- **Path Safety:** `model_name` and `version` reject path traversal (`..`, `/`, `\`, `:`, null bytes).

## 2. Inference Contracts & Deployment Packaging (`ml/inference.py`)

- `validate_inference_records(records, feature_schema)` enforces exact expected columns, rejects missing required columns, rejects unknown columns (`extra` mismatch), and converts records into a typed `pd.DataFrame` matching training column order and roles.
- Supports BOTH verified `joblib` pipeline execution and verified `onnx_runtime` bundle execution (`preprocessor.joblib` + `model.onnx`) after constant-time `hmac.compare_digest` SHA-256 verification on EVERY load (`D-018`).
- `export_deployment_package(...)` exports a self-contained bundle with `deployment_manifest.json`, verified model artifact(s), and a runnable standalone `serve_predict.py` entrypoint + `README.md`.
