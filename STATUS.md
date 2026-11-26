# NeuroForge — Current Project Status

**Status:** Phases 0–11 Complete, Independently Audited & Accepted  
**Implementation:** Phases 1–11 complete, independently audited, and verified  
**Current gate:** Final Acceptance Audit complete (D-001 through D-028 satisfied)  
**Last verified commit:** `d9223e7` (final acceptance-audit fix commit immediately following)

## Current Vision

Build an evidence-grounded autonomous ML experimentation and engineering platform. Deterministic components execute, measure, validate, and select. AI agents propose experiments and explain verified evidence.

## Completed (Phases 0–11)

- **Phase 0 (`2ede8b2`):** Governance, specifications, architecture, hardware baseline (`D-001`–`D-020`), isolated `.venv` Python 3.11.15.
- **Phase 1 (`ff206d4`..`4d707c4`):** Core deterministic ML execution engine, leakage-safe preprocessing pipelines (`D-015`), stratified splitting (`D-012`, `D-019`), test protection (`D-017`), atomic JSON + SHA-256 verification (`D-018`).
- **Phase 2 (`c408355`):** Dataset intelligence profiler (`data/profiler.py`), cardinality/imbalance/leakage heuristics with explicit blind-spot disclosures.
- **Phase 3 (`e37111f`):** Local WAL SQLite tracking (`TrackingDatabase`), optional `mlflow-skinny` mirror (`D-022`), reproducible reconstruction (`reproduce`), `history`/`show` CLI.
- **Phase 4 (`faa66b0`):** Constrained Optuna TPE optimization (`D-023`) with allowlisted bounds (`SAFE_SEARCH_BOUNDS`) and full trial persistence.
- **Phase 5 (`9f4fd26`):** Validation-only probability calibration, ROC/PR curves, threshold tuning, permutation importances, aggregate subgroup slices, and observations vs hypotheses (`D-024`).
- **Phase 6 (`fa8f865`):** CPU latency/memory/size benchmarking (`psutil`, `tracemalloc`, `perf_counter_ns`), `joblib` zlib compression, and `skl2onnx` + `onnxruntime` verification with honest `UNSUPPORTED`/`REJECTED` gating (`D-025`).
- **Phase 7 (`bc1cdb8`):** Generalized operational constraint evaluation (`p95_inference_latency_ms`, `serialized_model_size_mb`, `peak_memory_mb`, `cold_start_ms`) and multi-objective Pareto frontier (`selection_report.json`).
- **Phase 8 (`4fb1158`):** Bounded LangGraph stateful planner (`D-026`), read-only validation tool sandbox, deterministic proposal validator, NL objective interpreter, zero-API heuristic planner, and optional OpenAI-compatible backend.
- **Phase 9 (`d30b4a2`):** Versioned local model registry (`STAGING`/`PRODUCTION`/`ARCHIVED`), constant-time SHA-256 pre-registration/pre-promotion checks, zero-retrain rollback, strict `FeatureFieldSpec` validation, unified `joblib`/`onnx_runtime` inference, and standalone `serve_predict.py` bundle export.
- **Phase 10 (`d72d002`):** Local FastAPI + OpenAPI service (`D-027`), single-worker bounded job queue, React + TypeScript + Vite 5-panel telemetry dashboard (`D-028`), and `neuroforge serve`.
- **Phase 11 (Verified):**
  - Equal-budget planner benchmark (`scripts/benchmark_planners.py`, `docs/benchmarks/planner_comparison.md`): Bounded agent converged in `6` runs (`25.900s`) vs Optuna HPO `9` runs (`45.816s`) vs Baseline `3` runs (`24.222s`), achieving `0.8980` held-out test F1 (`6.874 ms` p95 latency, `0.0049 MB`).
  - Portfolio `README.md`, `.env.example`, direct dependency completeness in `pyproject.toml`.
  - Clean-install verification in isolated temporary Python 3.11 `.venv` (`nf_clean_install_test` exited `0`).
  - Live HTTP + static React SPA end-to-end verification (`LIVE_HTTP_OK: 0.1.0`).
  - Independent `neuroforge_auditor` review executed; all discovered Major and Minor issues resolved (`tune_validation_threshold` validation-only constraint filtering, strict `.csv` + hidden-file rejection in API, `experiment_id` traversal guards, `README.md` / `planner_comparison.md` exactness fixes, frontend live-predict version binding & on-demand diagnostics/benchmark controls).
  - Independent acceptance audit (Stages 1–14) resolved `loky` multiprocessing deadlock/leak in `diagnostics._compute_feature_importances` (`joblib.parallel_config(backend="threading")`) and `_wait_for_job` timeout headroom in `tests/integration/test_api.py`, re-verified clean-install temp `.venv` (`run`/`register`/`predict`), live HTTP all-endpoints check, 2-run bitwise reproducibility (`0.0` metric delta), and equal-budget benchmark parity.
  - **Final Verification Evidence:** Complete test suite (`pytest -v`), `ruff format --check .`, `ruff check .`, and `npm run build` (`tsc --noEmit && vite build`) verified cleanly against the final repository state.
