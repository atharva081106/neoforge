# NeuroForge — Roadmap and Phase Gates

## Governance

No phase starts automatically. The project owner approves scope and phase transition. `STATUS.md` records current state.

## Phase 0 — Specification and Design

**Goal:** Remove architectural ambiguity before implementation.

Deliverables:
- Master specification
- Architecture baseline
- Functional/non-functional requirements
- Domain model
- Interface contracts
- Lifecycle specification
- Data/leakage/evaluation policy
- Repository plan
- Engineering standards
- Testing strategy
- Risk register
- ADRs
- Approved Phase 1 implementation plan

Exit:
- Owner approves documents and Phase 1 scope.

## Phase 1 — Deterministic Core ML Execution

Scope (reconciled with `D-010` through `D-020`):
- CSV loader, SHA-256 file fingerprinting, and configurable resource guardrails
- Basic dataset/target/positive-class validation
- Explicit configurable split creation (default 70/15/15 stratified random; explicit strategy declaration)
- Baseline model registry (Logistic Regression, Random Forest, HistGradientBoostingClassifier)
- Model-specific leak-free preprocessing pipelines (`ColumnTransformer` fitted on train only)
- Serial training executor with conservative thread defaults
- Deterministic validation metric calculator (`null` + explanation for undefined metrics)
- Basic predictive-metric constraint evaluator and deterministic feasible-candidate selector
- Final test-set evaluation of the single selected candidate only (test set protected during optimization/selection)
- Atomic local JSON experiment persistence (schema-versioned) and `joblib` artifact persistence with SHA-256 manifest verification
- CLI execution
- Unit, integration, and end-to-end tests

Explicitly excluded from Phase 1: Optuna/HPO, LangGraph/LLM agents, MLflow, SQLite, Pandera, advanced leakage detection, latency/size optimization, quantization/pruning/distillation, Pareto optimization, FastAPI, React frontend, PostgreSQL, Redis, Docker.

Exit criteria:
- supported CSV dataset can be loaded, fingerprinted, and validated against resource/target guardrails;
- split is explicit, recorded, reproducible, and prevents train/val/test leakage;
- all three baseline families train through model-specific leak-free pipelines;
- validation metrics and predictive-metric constraints are computed deterministically;
- deterministic selector filters infeasible candidates and selects the best feasible candidate (or reports no feasible candidate);
- final test-set evaluation runs only on the selected candidate;
- experiment records persist atomically as schema-versioned JSON;
- model artifacts save/load with SHA-256 manifest verification (tampering rejected);
- unit, integration, and end-to-end tests pass.

## Phase 2 — Dataset Intelligence

Scope:
- schema profile;
- missingness;
- duplicates;
- constant features;
- target distribution;
- class imbalance;
- suspicious correlations;
- leakage checks;
- structured report.

Exit:
- report is reproducible;
- findings are categorized;
- limitations are stated;
- tests cover known patterns and false-positive scenarios.

## Phase 3 — Tracking and Reproducibility

Scope:
- experiment lifecycle;
- repository/storage;
- metadata;
- artifact hashes;
- environment/version manifest;
- optional MLflow integration;
- failure records.

Exit:
- experiments reconstruct from metadata;
- transitions validated;
- artifacts integrity checked;
- tracking failures handled.

## Phase 4 — Hyperparameter Optimization

Scope:
- Optuna integration;
- validated search spaces;
- trial budgets;
- pruning/early stopping when supported;
- trial tracking;
- deterministic seeds where supported.

Exit:
- HPO respects objective and budget;
- every trial recorded;
- failed trials retained;
- validation-only optimization;
- test set protected.

## Phase 5 — Evaluation and Failure Analysis

Scope:
- metrics expansion;
- threshold tuning;
- confusion matrix;
- FP/FN analysis;
- feature importance;
- calibration;
- error slices where feasible.

Exit:
- diagnostics trace to actual predictions;
- thresholds chosen on validation;
- reports clearly separate observations from hypotheses.

## Phase 6 — Optimization and Benchmarking

Scope:
- model size;
- latency benchmarking protocol;
- memory;
- supported model optimizations (ONNX export, dynamic quantization when applicable);
- artifact comparison;
- optimization acceptance policy.

Exit:
- benchmark protocol documented;
- repeatable measurement runs (cold vs warm, p50/p95/p99, batch size, threads, hardware);
- optimized model compared to original;
- no optimization accepted without verified quality/resource trade-offs.

## Phase 7 — Constraint-Based Selection and Pareto

Scope:
- operational + predictive constraints (`p95_inference_latency_ms`, `serialized_model_size_mb`, memory, predictive metrics);
- feasible candidate filtering;
- deterministic ranking;
- tie-breakers;
- no-feasible-result behavior;
- Pareto frontier for multi-objective use.

Exit:
- selector matches independently tested policy;
- constraints are machine-evaluated;
- selection report includes evidence and limitations.

## Phase 8 — Agentic Experimentation

Scope:
- objective interpretation;
- evidence retrieval;
- hypothesis generation;
- structured proposals;
- proposal validator;
- experiment planning;
- bounded LangGraph workflow;
- stopping policy;
- decision trace.

Exit:
- agent cannot bypass validators;
- proposals are structured;
- invalid proposals rejected;
- agent references actual experiment evidence;
- budget is enforced;
- tests use deterministic/mocked agent responses;
- agent loop has a maximum iteration limit.

## Phase 9 — Artifact Registry and Packaging

Scope:
- versioned artifacts;
- manifest;
- integrity checks;
- environment metadata;
- packaging;
- inference interface;
- model loading verification.

Exit:
- packaged model can be loaded in a clean supported environment;
- metadata and hash verified;
- inference behavior tested.

## Phase 10 — API and Dashboard

Scope:
- FastAPI;
- job status;
- datasets/objectives/experiments;
- reports;
- comparison UI;
- decision trace;
- candidate selection;
- artifacts.

Exit:
- UI uses backend contracts;
- no fake data in real-mode interface;
- end-to-end workflows tested;
- errors and statuses represented correctly.

## Phase 11 — Portfolio Validation

Scope:
- end-to-end demo;
- reproducible benchmark;
- comparisons against baseline search/HPO;
- docs;
- architecture diagrams;
- limitations;
- installation guide;
- deployment where justified;
- demo video.

Exit:
- all public claims backed by evidence;
- clean install tested;
- demo can be reproduced;
- benchmark protocol published;
- known limitations disclosed.

## Phase Change Template

Before a phase:
1. Define goal.
2. Define in-scope/out-of-scope.
3. Inspect prior phase.
4. Design the smallest vertical slice.
5. Define tests.
6. Owner approves.

After:
1. Run acceptance tests.
2. Audit implementation and diff.
3. Record evidence.
4. Document defects/limitations.
5. Update STATUS.
6. Owner decides closure.
