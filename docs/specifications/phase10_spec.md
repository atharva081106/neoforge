# NeuroForge — Phase 10 Specification: API and User Interface

**Status:** Active Phase 10 Specification  
**Applies Decisions:** `D-001` through `D-028`

## 1. FastAPI Backend (`src/neuroforge/api/`)

- Exposed cleanly via `create_app(workspace_dir: Path | None = None, output_dir: Path | None = None, registry_dir: Path | None = None)` and `neuroforge serve`.
- Strictly binds to localhost (`127.0.0.1`) by default (`D-014`), serves static built dashboard files (`frontend/dist`) if present without breaking API routes, and restricts filesystem paths inside approved workspace roots (no arbitrary path traversal).
- Endpoints (zero fabricated metrics; every field reads real files/SQLite/registry or invokes real deterministic/agentic services):
  - `GET /api/health` — environment summary (Python version, CPU count, RAM, CUDA status checked at runtime, versions).
  - `GET /api/datasets` — lists CSV files discovered cleanly inside safe project/fixture dataset roots, plus `POST /api/datasets/profile` to run `profile_dataset` on a safe path.
  - `POST /api/objectives/interpret` — invokes `interpret_objective_text` on natural language prompt + optional dataset CSV.
  - `GET /api/suites` & `GET /api/suites/{suite_id}` — returns real `SuiteIndexEntry` records, `SuiteSummary` (including selection, Pareto frontier, post-selection test report), `DatasetProfileReport`, `AgentDecisionTrace`, and per-experiment `ExperimentRecord`, `DiagnosticsReport`, and `BenchmarkComparisonReport`.
  - `POST /api/runs` & `GET /api/jobs` / `GET /api/jobs/{job_id}` — bounded single-worker serial job runner (`ThreadPoolExecutor(max_workers=1)`) executing real `run_experiment_suite` runs (baseline, Optuna HPO, or LangGraph agentic mode) with live status tracking.
  - `GET /api/registry` / `POST /api/registry/register` / `POST /api/registry/{name}/{version}/promote` / `POST /api/registry/{name}/rollback` — exposes real SHA-256 verified `ModelRegistry` actions.
  - `POST /api/registry/{name}/predict` — validates input records against stored `FeatureFieldSpec` and runs SHA-256 verified `joblib` or `onnx_runtime` inference via `predict_with_registered_model`.

## 2. React + TypeScript Dashboard (`frontend/`)

- Clean engineering workbench built with React + TypeScript + Vite, consuming real FastAPI endpoints:
  - **System & Launchpad:** Hardware/runtime status, natural-language objective interpreter -> structured constraints preview -> launch real baseline/HPO/agentic suite runs, poll real job completion.
  - **Suites & Pareto Explorer:** List executed suites, candidate table with validation vs protected test separation badge, constraint pass/fail pills, interactive SVG Pareto trade-off scatter chart (predictive vs latency/size).
  - **Dataset Intelligence & Diagnostics:** Missingness/cardinality/warnings/leakage cues, validation calibration curve (reliability plot), ROC & PR SVG curves, threshold sweep metrics, subgroup slice metrics, permutation feature importances.
  - **Optimization, Benchmarks & Agent Trace:** Variant benchmark bars (joblib vs compressed vs ORT), `UNSUPPORTED`/`REJECTED` honest reasons, full chronological `evidence -> hypothesis -> proposal -> validation gate -> result` agent decision timeline.
  - **Model Registry & Live Inference Tester:** Version stage controls (`STAGING` / `PRODUCTION` / `ARCHIVED`), one-click promote/rollback, SHA-256 artifact digests & trust notice, dynamic feature form generated strictly from `feature_schema` calling `/api/registry/{name}/predict`.
