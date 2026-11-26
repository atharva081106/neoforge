# NeuroForge

**Autonomous AI Model Engineering, Experimentation & Optimization Platform**

NeuroForge translates user-defined ML engineering objectives and operational constraints into reproducible, deterministic experimentation pipelines, evaluates predictive and runtime trade-offs (latency, model size, memory), audits failure modes, and packages SHA-256 verified models for local deployment.

> **Core Architecture Principle:**  
> **Agentic intelligence proposes and reasons. Deterministic engineering systems execute, measure, validate, enforce constraints, and select.**  
> All reported metrics, latency numbers, confusion matrices, and artifact hashes originate from actual measured execution — never fabricated, simulated, or bypassed.

---

## Architecture Overview

```mermaid
flowchart TD
    UI["CLI (Typer) & React/TypeScript Dashboard"] --> API["FastAPI Local Service (neuroforge serve)"]
    UI --> RUNNER["Deterministic Suite Orchestrator (app/runner.py)"]
    API --> RUNNER

    RUNNER --> DATA["Data Validation, Leakage Profiler & Fingerprinting (data/)"]
    RUNNER --> AGENT["LangGraph Bounded Planner & Proposal Gate (agent/)"]
    RUNNER --> ML["Preprocessing, Training, Optuna HPO, Diagnostics & ONNX Optimizer (ml/)"]

    ML --> SEL["Constraint & Pareto Selection Engine (domain/selection.py)"]
    SEL --> TEST["Protected Single-Use Test Evaluation (D-017)"]
    ML --> STORE["Atomic JSON + SQLite + Optional MLflow Mirror (storage/)"]
    STORE --> REG["Versioned Model Registry & Standalone Bundles (storage/registry.py, ml/inference.py)"]
```

### What NeuroForge Is & Is Not

| NeuroForge **Is** | NeuroForge **Is Not** |
|---|---|
| A deterministic ML experimentation substrate paired with evidence-grounded proposal planning | A chatbot with arbitrary code execution bolted on |
| Constraint-aware across **predictive** (`recall`, `precision`, `f1`, `roc_auc`, `pr_auc`, `accuracy`) and **operational** (`p95_inference_latency_ms`, `serialized_model_size_mb`, `peak_memory_mb`, `cold_start_ms`) objectives | A conventional AutoML leaderboard ignoring deployment cost or constraints |
| Single-evaluation test-split protected (`D-017`) with immutable experiment provenance and SHA-256 artifact digests (`D-018`) | A dashboard displaying synthetic or invented metrics |
| Local-first modular monolith bounded for laptop hardware (`concurrency=1`, explicit memory/row/trial budgets, `D-004`, `D-014`) | Unnecessary distributed microservices or silent cloud lock-in |

---

## Key Capabilities (Phases 1–10)

1. **Deterministic Core Execution Engine (`domain/`, `ml/`, `app/`):** Model-specific tabular preprocessing pipelines (`numeric`, `boolean`, `categorical`, `ColumnTransformer` fit strictly on `X_train`), seeded training (`logistic_regression`, `random_forest`, `hist_gradient_boosting`), explicit `null` + reason handling for undefined metrics (`D-013`).
2. **Dataset Intelligence & Leakage Profiling (`data/profiler.py`):** Missingness, high cardinality, duplicate rows, cross-split duplicates, target imbalance severity, categorized findings (`VERIFIED_ISSUE`, `STATISTICAL_WARNING`, `HEURISTIC_SUSPICION`), and explicit blind-spot disclosures.
3. **Experiment Tracking & Exact Reconstruction (`storage/sqlite_store.py`, `app/reproduce.py`, `storage/mlflow_tracker.py`):** Atomic JSON persistence + schema versioning (`D-011`), local WAL SQLite tracking index, optional `mlflow-skinny` mirror (`D-022`), SHA-256 verified pipeline reload and reproduction verification.
4. **Constrained Hyperparameter Optimization (`ml/hpo.py`):** `Optuna` `TPESampler` with `constraints_func` (`D-023`), model-specific `SAFE_SEARCH_BOUNDS`, trial-level persistence, failed-trial retention, and strict trial/time caps.
5. **Evaluation & Failure Diagnostics (`ml/diagnostics.py`):** Validation-only probability calibration (`Brier`, `ECE`, `log_loss`, reliability bins), ROC/PR curves, threshold sweep and validation-only threshold tuning, permutation feature importances, aggregate subgroup slice metrics, observations vs hypotheses.
6. **Runtime Optimization & Benchmarking (`ml/optimizer.py`, `ml/benchmark.py`):** Protocol-driven CPU latency (`cold_start_ms`, warm `mean`/`p50`/`p95`/`p99`), artifact size, separate-pass `tracemalloc` & RSS measurement, `joblib` zlib compression, `skl2onnx` + `onnxruntime` probability parity checks (`< 1e-4`), and honest `UNSUPPORTED`/`REJECTED` reporting (`D-025`).
7. **Multi-Objective Selection & Pareto Frontier (`domain/selection.py`):** Hard constraint gating (infeasible candidates never selected), primary metric maximization/minimization, tiebreakers, and non-dominated Pareto frontier trade-off analysis.
8. **Bounded LangGraph Agentic Experimentation (`agent/`):** Natural-language objective parser (`interpret_objective_text`), read-only validation/profile tool sandbox (`AgentToolBox`), deterministic proposal validation gate (`validator.py`), `EvidenceHeuristicPlanner` (zero external API keys) and optional `OpenAICompatiblePlanner` (`D-026`).
9. **Versioned Artifact Registry & Deployment Packaging (`storage/registry.py`, `ml/inference.py`):** `STAGING` / `PRODUCTION` / `ARCHIVED` registry stages, pre-registration & pre-promotion `hmac.compare_digest` SHA-256 verification loaded into memory (`BytesIO` / in-memory ORT session), zero-retrain rollback, strict `FeatureFieldSpec` schema validation, and standalone runnable bundle export (`deployment_manifest.json` + `serve_predict.py`).
10. **FastAPI Service & React/TypeScript Workbench (`api/`, `frontend/`):** Localhost HTTP/OpenAPI service, single-worker background suite queue, and 4-step scroll-free React + TypeScript cockpit (`1 Run`, `2 Results`, `3 Analysis`, `4 Deploy`) with CSV upload, schema auto-detection, live elapsed job timers, suite deletion, and runtime planner selection (`Local heuristic` / OpenAI-compatible & NVIDIA NIM `.env` integration).
11. **Cloud Deployment (`Dockerfile`, `render.yaml`, `worker/index.js`):** Multi-stage Python 3.11 + Node 22 Docker image (`render.yaml` Blueprint for Render Free) plus a Cloudflare Worker + Workers Static Assets proxy (`worker/index.js`) serving the UI at the edge and streaming `/api/*` to `BACKEND_ORIGIN`.

---

## Verified Equal-Budget Planner Benchmark

Measured directly via [`scripts/benchmark_planners.py`](scripts/benchmark_planners.py) on [`tests/fixtures/synthetic_churn.csv`](tests/fixtures/synthetic_churn.csv) (`seed=42`, constraints `precision >= 0.65` & `p95 <= 25.0 ms`, budget cap `9` experiments). Full output in [`docs/benchmarks/planner_comparison.md`](docs/benchmarks/planner_comparison.md).

| Mode | Total Runs | Feasible | Selected Candidate | Val Recall | Val Precision | Protected Test F1 | Best p95 (ms) | Wall Clock (s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **Baseline** | 3 | 2 | `exp_003_hist_gradient_boosting` | 0.9167 | 0.8462 | 0.8333 | 14.418 | 24.222 |
| **Optuna HPO** | 9 | 6 | `exp_004_logistic_regression_hpo_000` | 1.0000 | 0.7500 | 0.8627 | 6.681 | 45.816 |
| **Agentic (Bounded)** | 6 | 4 | `exp_004_logistic_regression_agent` | 0.9583 | 0.7931 | **0.8980** | 6.874 | 25.900 |

---

## Setup & Installation

**Baseline Environment Verified:** Python `3.11.15` (isolated `.venv` via `uv`), Windows 11, CPU-first local execution (`D-004`, `D-010`), Node `v22.16.0` / `npm 10.9.2`.

```powershell
# 1. Create and activate an isolated Python 3.11 virtual environment
uv venv --python 3.11 .venv
.\.venv\Scripts\Activate.ps1

# 2. Install NeuroForge (editable + dev tools)
uv pip install -e ".[dev]"

# Optional: install optional MLflow tracking mirror support
uv pip install -e ".[dev,tracking]"

# 3. Optional: copy .env.example to .env only if using OpenAI-compatible planner mode
copy .env.example .env

# 4. Build the React + TypeScript dashboard bundle (served automatically by `neuroforge serve`)
Push-Location frontend
npm install
npm run build
Pop-Location
```

---

## Quickstart (CLI & Workbench UI)

```powershell
# Inspect environment & version
.\.venv\Scripts\neuroforge.exe version

# Profile dataset quality, class balance, and leakage signals
.\.venv\Scripts\neuroforge.exe profile --data tests/fixtures/synthetic_churn.csv --target churn --positive-class yes

# Translate natural-language engineering goal into structured draft constraints
.\.venv\Scripts\neuroforge.exe interpret "Build a customer churn classifier. Maximize recall while maintaining precision >= 70% and p95 latency <= 50 ms." --data tests/fixtures/synthetic_churn.csv

# Run a YAML configuration (or bounded LangGraph agent-run)
.\.venv\Scripts\neuroforge.exe agent-run --config path/to/config.yaml --max-iterations 4

# Inspect tracked history, verify reproduction, diagnostics, and ONNX benchmarks
.\.venv\Scripts\neuroforge.exe history --output-dir runs
.\.venv\Scripts\neuroforge.exe reproduce runs/<suite_id> <experiment_id>
.\.venv\Scripts\neuroforge.exe diagnose runs/<suite_id> <experiment_id>
.\.venv\Scripts\neuroforge.exe benchmark runs/<suite_id> <experiment_id>

# Register verified artifact, promote, rollback, predict, or export standalone bundle
.\.venv\Scripts\neuroforge.exe register runs/<suite_id>/experiments/<exp_id> --name churn-prod --promote
.\.venv\Scripts\neuroforge.exe models
.\.venv\Scripts\neuroforge.exe predict --name churn-prod --input sample_records.json
.\.venv\Scripts\neuroforge.exe export-bundle churn-prod dist_bundle/
.\.venv\Scripts\neuroforge.exe rollback churn-prod

# Launch the FastAPI backend + React Workbench at http://127.0.0.1:8000
.\.venv\Scripts\neuroforge.exe serve
```

---

## Development & Verification

```powershell
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\pytest.exe -v
Push-Location frontend; npm run build; Pop-Location
```

---

## Free Cloud Deployment (Cloudflare Workers + Render)

- **Edge UI + Proxy (`worker/index.js`):** Deployed to Cloudflare Workers (`neuroforge.atharvawani.workers.dev`) using Workers Static Assets for `frontend/dist` and an `/api/*` streaming proxy to `BACKEND_ORIGIN`.
- **Python Backend (`Dockerfile`, `.dockerignore`, `render.yaml`):** Connect this repository on [Render](https://dashboard.render.com) as a **Free Web Service (Blueprint / Docker)**, set `NEUROFORGE_LLM_API_KEY`, then set `BACKEND_ORIGIN` on the Cloudflare Worker to your `https://<service>.onrender.com` URL.

---

## Governance, Architecture Decisions & Known Limitations

- **Governing Docs:** [`AGENTS.md`](AGENTS.md), [`PROJECT_MASTER_SPEC.md`](PROJECT_MASTER_SPEC.md), [`ARCHITECTURE.md`](ARCHITECTURE.md), [`ROADMAP.md`](ROADMAP.md), [`ENGINEERING_STANDARDS.md`](ENGINEERING_STANDARDS.md), [`AI_AGENT_PROTOCOL.md`](AI_AGENT_PROTOCOL.md), [`DECISIONS.md`](DECISIONS.md) (`D-001`–`D-028`), [`STATUS.md`](STATUS.md).
- **Split Integrity (`D-019`):** Phase 1–10 stratified splitting supports IID binary classification tabular data only and refuses silent fallback when `temporal` or `group` splitting is required (`acknowledge_iid=True` guard).
- **Leakage Checks (`D-017`):** Static CSV checks cannot prove a dataset is leakage-free; blind spots (upstream target encoding, collection timestamps) are disclosed explicitly in `dataset_profile.json`.
- **ONNX & Quantization Boundaries (`D-025`):** `skl2onnx` exports fitted estimators for `logistic_regression` and `random_forest` paired with `preprocessor.joblib` (`FunctionTransformer` remains in Python/scikit-learn); `hist_gradient_boosting` and `onnxruntime.quantization.quantize_dynamic` (MatMul/Conv only) are reported honestly as `UNSUPPORTED` when inapplicable.
- **Artifact Trust (`D-018`):** SHA-256 digests verify byte integrity against corruption or tampering before deserialization; `joblib`/pickle deserialization must only load artifacts from trusted local runs.
