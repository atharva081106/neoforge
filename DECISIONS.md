# NeuroForge — Decision Log

This file tracks significant architectural and engineering decisions. Proposed decisions are not final until the owner approves them.

## D-001 — Evidence-grounded deterministic core

**Status:** Accepted (Phase 0)

**Decision:** Deterministic code is authoritative for data validation, training, metrics, benchmarking, constraints, lifecycle, artifact integrity, and model selection. LLMs propose and explain but cannot fabricate or override results.

**Rationale:** Reliability, reproducibility, auditability, and interview defensibility.

## D-002 — Modular monolith first

**Status:** Accepted (Phase 0)

**Decision:** Begin as a modular monolith. Defer microservices, distributed workers, Kubernetes, and event-driven infrastructure.

**Rationale:** Lower operational complexity; easier local development, testing, debugging, and explanation. Split only when a concrete need is demonstrated.

## D-003 — Narrow initial ML scope

**Status:** Accepted (Phase 0)

**Decision:** Begin with tabular binary classification and a limited model registry.

**Rationale:** Enables a complete verified vertical slice without expanding across vision, NLP, time series, and deep learning.

## D-004 — Local-first, CPU-capable

**Status:** Accepted (Phase 0)

**Decision:** Initial core must function locally and on CPU. GPU use is optional and runtime-detected.

**Rationale:** User hardware/environment constraints (16 GB RAM Windows laptop; no verified CUDA runtime detected in Phase 0) and reduced dependence on paid cloud services.

## D-005 — CLI before UI

**Status:** Accepted (Phase 0)

**Decision:** Build and verify the ML engine before API/dashboard development.

**Rationale:** A dashboard should visualize working capabilities, not substitute for them.

## D-006 — Agent framework deferred

**Status:** Accepted (Phase 0)

**Decision:** Implement deterministic workflow first. Introduce LangGraph when stateful branching, retries, and human checkpoints justify it.

**Rationale:** Avoid framework-driven architecture and preserve testability.

## D-007 — Protected final test set

**Status:** Accepted (Phase 0)

**Decision:** Test data is not used for tuning, threshold optimization, agent planning, or repeated selection.

**Rationale:** Avoid optimistic evaluation and data contamination.

## D-008 — Constraint-based selection

**Status:** Accepted (Phase 0)

**Decision:** Candidate feasibility is determined deterministically from measured results. No-feasible-candidate is a valid outcome; constraints are never silently relaxed.

**Rationale:** Engineering objectives require explicit trade-offs and trustworthy selection.

## D-009 — Serial execution initially

**Status:** Accepted (Phase 0)

**Decision:** Initial experiment execution concurrency is one.

**Rationale:** Resource safety and reproducibility on a 16 GB RAM laptop.

## D-010 — Python 3.11.x isolated `uv` environment

**Status:** Accepted (Phase 0)

**Decision:** Use Python 3.11.x in an isolated `.venv` managed by `uv`. Do not use or modify the global Python installation.

**Rationale:** Satisfies the Python 3.11+ baseline, avoids global Python 3.10.11 site-package conflicts, and ensures clean dependency isolation.

## D-011 — Phase 1 JSON + filesystem persistence

**Status:** Accepted (Phase 0)

**Decision:** Phase 1 uses local structured JSON experiment records, local model artifacts, manifests, and SHA-256 integrity verification. Defer SQLite and MLflow to Phase 3. Ensure JSON writes are atomic and records include schema versions.

**Rationale:** Keeps Phase 1 focused on the deterministic ML core while preserving immutability, inspectability, and crash-safe persistence.

## D-012 — Configurable stratified 70/15/15 split with structural guardrails

**Status:** Accepted (Phase 0)

**Decision:** Use 70/15/15 stratified random splitting as the default for suitable binary-classification datasets, with configurable ratios, strategy, and seed. Do not assume random splitting is appropriate for temporal or grouped datasets. Validate minimum class counts and fail clearly when splitting is invalid.

**Rationale:** Ensures reproducible train/val/test partitions while preventing silent misapplication of random splits or crashing on tiny/imbalanced classes.

## D-013 — Explicit target, positive class, threshold, and null-metric policy

**Status:** Accepted (Phase 0)

**Decision:** Require explicit `target` and `positive_class` definition. Use threshold `0.5` as the initial default. Undefined metrics must be represented as `null` (`None`) with an explanation, never fabricated as `0.0`. Record metric definitions, thresholds, and evaluation partition.

**Rationale:** Prevents silent positive-class inversion, metric misinterpretation, or falsified zero values on edge-case inputs.

## D-014 — Conservative local resource guardrails

**Status:** Accepted (Phase 0)

**Decision:** Begin conservatively for the 16 GB RAM Windows system. Initial concurrency is `1`. CPU thread limits (`n_jobs`) are configurable and default conservatively (e.g., `2`). Dataset size/row limits are configurable (do not treat 250 MB CSV as automatically safe). Warn on high-cardinality categorical features and memory-intensive transformations.

**Rationale:** Prevents OOM/CPU thrashing during local CSV ingestion and one-hot encoding.

## D-015 — Standardized model interface with model-specific preprocessing

**Status:** Accepted (Phase 0)

**Decision:** Use a standardized model interface (`Pipeline` contract) while allowing model-specific preprocessing pipelines. Do not force all models through a universal preprocessing pipeline when input requirements differ (e.g., `LogisticRegression` scaling/encoding vs. `HistGradientBoostingClassifier` native missing-value/categorical handling).

**Rationale:** Avoids degrading tree/boosting models with unnecessary scaling or blowing up dimensionality with universal one-hot encoding.

## D-016 — Phase 1 predictive-only constraint selection boundary

**Status:** Accepted (Phase 0)

**Decision:** Phase 1 supports basic deterministic constraint-aware selection using predictive metrics only (filtering infeasible candidates and ranking feasible candidates by a documented policy). Advanced multi-objective optimization, Pareto frontiers, deployment latency constraints, model size constraints, and generalized engineering trade-offs remain in Phases 7–8.

**Rationale:** Resolves the spec-vs-roadmap scope contradiction and delivers an end-to-end constraint-aware vertical slice in Phase 1 without premature benchmarking complexity.

## D-017 — Test-set protection and post-selection final evaluation

**Status:** Accepted (Phase 0)

**Decision:** Training data is used for fitting; validation data is used for candidate comparison and selection. The test partition remains protected from iterative optimization. Only after the experiment suite and selection policy are finalized is the single selected candidate evaluated on the test set for final reporting. In future agentic phases, test-set results must not be exposed as feedback to the experiment-planning agent.

**Rationale:** Preserves an unbiased final evaluation estimate and prevents test-set leakage across candidates or agent iterations.

## D-018 — Trusted local `joblib` artifacts with integrity verification

**Status:** Accepted (Phase 0)

**Decision:** Phase 1 uses `joblib` for trusted locally generated artifacts, with SHA-256 hash verification and experiment-manifest checks before loading. Explicitly document that SHA-256 hashes verify integrity (detecting tampering/corruption) but do not make arbitrary untrusted `pickle`/`joblib` files safe to load.

**Rationale:** Balances Phase 1 simplicity and scikit-learn compatibility with honest security boundaries; `skops` or portable formats will be evaluated in Phase 9.

## D-019 — Explicit split strategy declaration

**Status:** Accepted (Phase 0)

**Decision:** The user must be able to explicitly specify the split strategy. The platform must not silently assume random splitting is valid for temporal, group-dependent, spatial, or otherwise structured datasets.

**Rationale:** Prevents silent data leakage on structured datasets.

## D-020 — Bounded serial local execution model

**Status:** Accepted (Phase 0)

**Decision:** Phase 1 is a bounded, serial, local execution system. No distributed workers, Celery, Redis, or concurrent orchestration.

**Rationale:** Matches local hardware, simplifies debugging/reproducibility, and prevents premature infrastructure complexity.

## D-021 — Defer Pandera; use deterministic Pandas + Pydantic profiling in Phase 2

**Status:** Accepted (Phase 2)

**Decision:** Implement Phase 2 dataset profiling, statistical analysis, and categorized leakage reporting directly using existing `pandas`, `numpy`, and `pydantic` models rather than adding `pandera` as a dependency.

**Rationale:** Phase 2 profiles arbitrary user-supplied CSV datasets dynamically rather than enforcing a single static compile-time DataFrame schema. Existing `pandas` vectorized operations + strict `pydantic` domain schemas satisfy all Phase 2 requirements with zero new dependencies (`AGENTS.md` §12, `ENGINEERING_STANDARDS.md` §11).

**Revisit trigger:** If a future phase introduces fixed multi-table relational pipeline contracts where declarative `pandera.DataFrameSchema` reuse across modules reduces code.

## D-022 — Authoritative SQLite + JSON tracking with optional MLflow mirror

**Status:** Accepted (Phase 3)

**Decision:** Use Python's standard-library `sqlite3` (WAL mode) alongside atomic JSON/manifest files as NeuroForge's authoritative local experiment tracking index, and implement MLflow integration as an optional mirror adapter (`mlflow-skinny`, normalizing Windows `sqlite:///C:/...` paths) controlled via `execution.mlflow_tracking_uri`.

**Rationale:** Avoids forcing a heavy tracking server/database dependency stack (`flask`, `alembic`, `pyarrow`) on local CPU users just for branding, ensures experiments remain 100% queryable and reconstructable offline with zero external services, and handles MLflow tracking failures explicitly without corrupting or losing authoritative records.

**Revisit trigger:** Multi-user remote tracking server deployment in later phases.

## D-023 — Optuna TPE with bounded search spaces and trial-level persistence

**Status:** Accepted (Phase 4)

**Decision:** Adopt `optuna>=4.0,<5.0` (MIT license) using `TPESampler(seed=..., constraints_func=...)` for Phase 4 validation-only hyperparameter optimization, restricting every tunable parameter to model-specific allowlists and conservative hardware bounds, and persisting every trial as a full `ExperimentRecord`.

**Rationale:** `optuna` natively supports constrained TPE optimization (`c <= 0` feasible), deterministic seeding, time/trial budgets, and clean Python 3.11 support without heavy server infrastructure. Persisting each trial as a full `ExperimentRecord` guarantees reproducibility (`reproduce`) and failure retention (`ROADMAP.md` Phase 4).

**Revisit trigger:** If future distributed HPO requires a shared Optuna RDB backend beyond local serial execution.

## D-024 — Align Phases 6–8 order: Optimization -> Selection/Pareto -> Agentic

**Status:** Accepted (Phase 5 Closure)

**Decision:** Execute Phase 6 (Model Optimization and Benchmarking), Phase 7 (Constraint-Based Model Selection and Pareto Analysis), and Phase 8 (Agentic Experimentation) in that order, aligning `ROADMAP.md` with the prompt's execution sequence.

**Rationale:** Implementing benchmarking (latency, model size, memory) and generalized multi-objective constraint/Pareto selection *before* the Phase 8 agentic planner allows the agent to reason over predictive *and* operational engineering trade-offs (e.g., `p95_inference_latency_ms`, `serialized_model_size_mb`, ONNX export) rather than building an agent blind to Phases 6–7 capabilities.

**Revisit trigger:** None (all three phases remain required before Phase 9).

## D-025 — Measured ONNX estimator export, joblib compression, and explicit quantization boundaries

**Status:** Accepted (Phase 6)

**Decision:** Support `onnxruntime` inference optimization by exporting fitted estimators via `skl2onnx` paired with the deterministic preprocessing transform (`preprocessor.joblib` + `model.onnx` with `ORT_ENABLE_ALL`), plus `joblib` zlib-compressed artifact optimization, while rejecting unsupported conversions/quantization honestly with measured evidence.

**Rationale:** Empirical testing against `scikit-learn==1.7.2`, `skl2onnx==1.20.0`, and `onnx==1.23.2` verified that: (1) `FunctionTransformer` inside preprocessing pipelines is unsupported by `skl2onnx`; (2) exporting the fitted estimator directly succeeds with `<1e-6` probability parity for `logistic_regression` and `random_forest`, whereas `hist_gradient_boosting` currently fails converter node creation (`uint32` `TreeEnsembleClassifier` attribute); and (3) `onnxruntime.quantization.quantize_dynamic` only targets `MatMul`/`Conv` nodes and does not apply to `LinearClassifier`/`TreeEnsembleClassifier` graphs. Every optimization is accepted only after verified prediction parity and measured latency/size comparison.

**Revisit trigger:** Upgrading `skl2onnx` / `onnx` if future releases fix `HistGradientBoostingClassifier` conversion.

## D-026 — LangGraph bounded stateful planner with deterministic validation gate

**Status:** Accepted (Phase 8)

**Decision:** Implement Phase 8 agentic experimentation using `langgraph.graph.StateGraph` over a strictly read-only validation/profile tool layer (`AgentToolBox`), with every proposal validated deterministically before execution and supporting both a zero-API `EvidenceHeuristicPlanner` and an optional `OpenAICompatiblePlanner` (mocked in CI).

**Rationale:** `LangGraph` (`MIT` license) provides clean stateful looping, conditional routing for invalid-proposal retries and stop conditions, and clear separation between agent proposal generation and deterministic validator/executor nodes (`D-001`, `D-006`, `D-017`). Including an offline evidence-heuristic planner keeps local execution reproducible without paid cloud APIs (`PROJECT_MASTER_SPEC.md` NFR-01).

**Revisit trigger:** Multi-turn human-in-the-loop checkpoints in UI workflows (Phase 10).

## D-027 — FastAPI + Uvicorn local service layer over existing application/storage APIs

**Status:** Accepted (Phase 10)

**Decision:** Adopt `fastapi>=0.115,<1.0` (`MIT`) and `uvicorn>=0.32,<1.0` (`BSD-3-Clause`) for NeuroForge's local HTTP/OpenAPI service layer (`src/neuroforge/api/`) served via `neuroforge serve`, backed by a bounded single-worker in-process job runner (`max_workers=1`) so experiment suites never violate Phase 1/hardware serial execution limits (`D-009`, `D-014`).

**Rationale:** `FastAPI` natively reuses NeuroForge's existing strict `Pydantic v2` domain models without duplicating serialization layers, exposes interactive OpenAPI docs, and integrates cleanly with Starlette `TestClient` (`httpx`) for zero-server-startup integration tests. Keeping execution single-worker inside the process preserves our modular monolith discipline (`AGENTS.md` §10) without Celery or Redis.

**Revisit trigger:** Multi-tenant concurrent job scheduling beyond a local single-workstation environment.

## D-028 — React + TypeScript + Vite dashboard wired strictly to live API endpoints

**Status:** Accepted (Phase 10)

**Decision:** Implement the NeuroForge web UI (`frontend/`) using React, TypeScript, and Vite with zero fabricated fallback datasets in live mode, custom deterministic SVG/HTML visualizations (Pareto scatter, calibration bins, ROC/PR curves, latency comparison bars, agent decision timeline), and explicit build-time/runtime static serving support from FastAPI when `frontend/dist` is built.

**Rationale:** Using minimal React + TypeScript + Vite (`node v22.16.0` / `npm 10.9.2`) keeps frontend supply-chain footprint small, avoids heavy charting framework bloat, preserves strict type parity with FastAPI response contracts, and clearly labels empty/error states when no experiment suites exist yet (`AGENTS.md` §6).

**Revisit trigger:** Complex multi-user authentication or dedicated SSR requirements.

## Decision Template

### ID / Title
### Status
Proposed / Accepted / Superseded

### Context
### Options considered
### Decision
### Rationale
### Consequences
### Revisit trigger
