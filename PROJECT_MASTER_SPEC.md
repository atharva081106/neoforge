# NeuroForge — Project Master Specification

**Version:** 1.1 (Phase 0 reconciled)  
**Status:** Phase 0 baseline approved (D-001 through D-020); Phase 1 specification finalized  
**Project:** Autonomous AI Model Engineering, Experimentation & Optimization Platform

## 1. Vision

NeuroForge accepts a dataset and a machine-learning engineering objective. It builds a validated, reproducible experimentation workflow; runs real experiments; measures predictive and operational performance; analyzes failures; proposes evidence-grounded next experiments; and selects/package models according to verified engineering constraints.

The platform aims to bridge automated ML experimentation and practical model engineering.

## 2. Product Definition

NeuroForge is an evidence-grounded ML engineering system with:
- a deterministic ML execution substrate;
- reproducible experiment management;
- dataset intelligence and validation;
- objective/constraint representation;
- bounded optimization and resource management;
- an intelligent planning layer that proposes experiments based on verified evidence;
- transparent model selection and trade-off reporting;
- model packaging and deployment capabilities in later phases.

It is not a general-purpose AutoML clone, a chatbot, a fake dashboard, or an autonomous unrestricted coding system.

## 3. Core User Problem

ML experimentation is often fragmented across notebooks, scripts, tracking tools, manual model comparisons, and ad hoc deployment benchmarks. Engineers must repeatedly answer:
- Is the data valid?
- Is leakage likely?
- What baseline should be established?
- Which experiment is worth running next?
- What is the actual result?
- Did the change improve the target metric?
- Does the model satisfy deployment constraints?
- Can this result be reproduced?
- Why was a model selected?

NeuroForge should make these steps structured, traceable, and evidence-based.

## 4. Primary User and Use Case

Initial user: an ML engineer/developer working locally on tabular classification.

Example objective:
> Build a customer churn model. Maximize recall while maintaining precision ≥ 0.75, p95 inference latency ≤ 100 ms, and serialized model size ≤ 100 MB.

The platform must translate this into structured configuration and deterministic validation. The natural-language interpretation is a proposal and must be confirmed/validated before execution.

## 5. Product Principles

1. **Evidence over claims:** measured outputs are authoritative.
2. **Determinism wherever possible:** core execution is code-driven and testable.
3. **Agent as planner, not source of truth:** LLMs propose and explain; validators and engines decide.
4. **Reproducibility by design:** experiments carry provenance.
5. **Constraint-aware engineering:** optimize only within the declared requirements.
6. **Test-set protection:** final test data is not an optimization oracle.
7. **Local-first:** basic functionality should work without paid cloud services.
8. **Resource-aware:** support realistic execution on a 16 GB RAM, RTX 3050 laptop; CPU fallback.
9. **Incremental delivery:** build a working vertical slice before expansive UI.
10. **Interview defensibility:** every subsystem and decision should be explainable.
11. **Honest limitations:** leakage detection, reproducibility, explainability, and agent autonomy have explicit limits.
12. **No feature theater:** no fake metrics, simulated integrations presented as real, or UI-first implementation.

## 6. Differentiation

The project must not claim novelty merely because it combines common frameworks.

Target differentiation:
- engineering objectives represented as machine-readable constraints;
- experiment proposals grounded in actual experiment history and diagnostics;
- deterministic proposal validation and budget enforcement;
- verified metrics and artifact provenance;
- model selection among feasible candidates;
- predictive and deployment trade-offs considered together;
- explicit agent decision trace showing evidence → hypothesis → proposed experiment → validation → measured outcome;
- benchmarking the agent's effectiveness against fixed search and conventional HPO under comparable budgets.

Research/competitive claims must be checked against current primary sources before publication. Avoid claims such as “first autonomous ML platform.”

## 7. MVP Definition

### MVP question
Can NeuroForge autonomously run a controlled, reproducible experimentation loop and choose a candidate according to actual measurements and engineering constraints?

### Initial scope
- Local tabular binary classification
- CSV ingestion
- Dataset identity/fingerprinting
- Basic schema/data quality profiling
- Basic leakage checks with explicit limitations
- Train/validation/test split with recorded configuration
- Scikit-learn baseline models
- Optional gradient-boosting model after compatibility validation
- Pipeline-safe preprocessing
- Deterministic metrics
- Basic experiment persistence
- Constraint evaluator
- Candidate ranking/selection
- CLI-first interface
- Local artifact storage (atomic JSON experiment records + SHA-256 verified `joblib` artifacts in Phase 1; SQLite/MLflow in Phase 3)
- Basic predictive-metric constraint evaluation and deterministic feasible-candidate selection in Phase 1 (latency/size/Pareto in Phases 7–8)
- Final test-set evaluation of the single selected candidate after selection policy completion (D-017)
- Unit, integration, and end-to-end tests

### MVP exclusions
- Deep learning as a default
- Computer vision/NLP/multimodal
- Distributed execution
- Kubernetes
- Multi-user auth
- Cloud deployment
- Agent swarm
- Autonomous arbitrary code generation/execution
- Advanced pruning/distillation
- Full React dashboard
- Enterprise governance
- Automated exhaustive leakage detection
- Production-grade model serving
- Real-time data drift

## 8. Initial Task Scope

Task types:
- Binary classification first.
- Multiclass classification can be added after binary acceptance criteria pass.

Initial model families:
- Logistic Regression
- Random Forest
- HistGradientBoostingClassifier
- Optional XGBoost/LightGBM, only after dependency/compatibility and resource review.

Do not support arbitrary models at first. A narrow validated model registry is preferred.

## 9. Functional Requirements

### FR-01 Dataset Ingestion
Accept a local CSV path in initial release. Validate readable file, size, encoding, headers, and basic shape. Do not silently modify source data.

### FR-02 Dataset Identity
Calculate a stable file fingerprint (SHA-256 for immutable file bytes) and retain schema/metadata fingerprint. Clearly define whether identity is file-level or canonical data-level.

### FR-03 Dataset Profiling
Report rows, columns, dtypes, missingness, duplicates, constant columns, target distribution, class imbalance, basic numeric summary, high-cardinality signals, and warnings.

### FR-04 Validation
Validate target presence, target cardinality/type, invalid columns, empty data, and task consistency. Findings must distinguish errors from warnings.

### FR-05 Leakage Checks
Initial checks include:
- target accidentally included as feature;
- exact duplicate rows or duplicate identities across partitions;
- split overlap;
- suspicious feature-target relationships;
- group/temporal leakage warnings when metadata or user settings indicate these risks;
- preprocessing fit outside train partition.

No claim of exhaustive leakage detection.

### FR-06 Splitting
Support explicit train/validation/test split policy, seed, stratification where applicable, and recorded partition identities. The final test partition is protected.

### FR-07 Baselines
Train approved baseline models using controlled pipelines. Store configuration and actual execution outputs.

### FR-08 Experiment Execution
Create experiment record before execution. Track lifecycle. Record failure details. Enforce timeout and resource budget.

### FR-09 Metrics
Calculate classification metrics deterministically. Initial metrics include accuracy, precision, recall, F1, ROC-AUC when valid, PR-AUC/average precision when valid, confusion matrix, per-class metrics, and threshold. Metric definitions and positive class must be explicit.

### FR-10 Objective
Represent objective metric, direction, constraints, budget, task, and evaluation policy in validated structured form.

### FR-11 Constraint Evaluation
Evaluate numerical constraints deterministically. Store observed value, operator, threshold, pass/fail, and measurement method.

### FR-12 Experiment Tracking
Persist dataset ID/fingerprint, objective, model, config, split, seeds, versions, timestamps, metrics, resource measurements, status, logs, and artifacts.

### FR-13 Candidate Selection
Select the best candidate only among candidates satisfying required constraints, according to explicit deterministic policy. If no candidate is feasible, report no feasible candidate and constraint violations; do not relax constraints silently.

### FR-14 Agent Planning (later phase)
The planner receives verified evidence and proposes structured experiments. Proposals are validated before scheduling.

### FR-15 Artifact Integrity
Store artifacts with hashes and manifests. Verify artifact integrity on read/use.

## 10. Non-Functional Requirements

- NFR-01: Local operation is possible without paid APIs for core ML execution.
- NFR-02: The system is testable and modular.
- NFR-03: No unbounded experiment loop.
- NFR-04: Explicit runtime, trial, memory, and concurrency budgets.
- NFR-05: Avoid leaking secrets or private data in logs.
- NFR-06: Core objective/constraint evaluation is deterministic.
- NFR-07: Experiment metadata is sufficient for reasonable reproduction.
- NFR-08: User can inspect why an experiment or candidate was accepted/rejected.
- NFR-09: CPU fallback exists.
- NFR-10: Failure states are observable and persisted.
- NFR-11: Agent actions are auditable and bounded.
- NFR-12: No unnecessary service decomposition.

## 11. Objective and Constraint Schema

Proposed logical structure:

```yaml
task:
  type: classification
  subtype: binary
  target: churn
  positive_class: "yes"

objective:
  metric: recall
  direction: maximize

constraints:
  - metric: precision
    operator: ">="
    threshold: 0.75
    evaluation_split: validation

  - metric: p95_inference_latency_ms
    operator: "<="
    threshold: 100
    measurement_profile:
      batch_size: 1
      warmup_runs: 50
      measurement_runs: 500

  - metric: serialized_model_size_mb
    operator: "<="
    threshold: 100

budget:
  max_experiments: 20
  max_runtime_minutes: 60
  max_trials_per_search: 20
  max_memory_mb: null
  concurrency: 1
```

This is illustrative. Exact schema must be validated and finalized during Phase 0.

## 12. Metric Policy

- Metrics are computed by deterministic code from predictions and labels.
- The positive class must be explicit for binary classification.
- Threshold-based metrics must record threshold.
- AUC metrics require valid inputs and must fail or be omitted with a reason when undefined.
- Metric names must be standardized and versioned where definitions can change.
- Do not compare metrics from incompatible splits/protocols as if equivalent.
- Constraint metrics must define measurement protocol.
- Latency defaults should be defined explicitly (recommended p95, batch size 1 for interactive inference, but policy needs formal approval).
- Model size must define whether it means serialized artifact bytes or another measure.

## 13. Leakage and Split Policy

- Split before fitting any data-dependent preprocessing.
- All preprocessing is fitted only on the training split.
- Validation is used for model/threshold/HPO decisions.
- Test is held for final evaluation under a controlled policy.
- Structured data may require group/time-based splitting; the system must not assume random splitting is correct.
- Duplicate/near-duplicate checks must be scoped and reported.
- Leakage findings are categorized: confirmed, suspicious, or not assessed.
- A clean report does not guarantee absence of leakage.

## 14. Experiment Lifecycle

Proposed states:
CREATED → VALIDATED → QUEUED → RUNNING → COMPLETED → EVALUATED → SELECTED or REJECTED.

Terminal/error states include:
FAILED, CANCELLED, TIMEOUT.

Transitions must be explicit and validated. A completed training process is not automatically a valid evaluated candidate. Artifact verification, metric computation, and constraint evaluation are separate stages.

## 15. Agent Governance

Agent is advisory/planning:
- Interpret objective into a draft.
- Gather evidence through approved tools.
- Propose a hypothesis.
- Produce structured experiment proposal.
- Summarize trade-offs and uncertainty.

Deterministic validator must verify:
- proposal schema;
- model availability;
- parameter validity;
- objective immutability;
- budget;
- resource limits;
- data access policy;
- experiment redundancy;
- allowed actions.

Agent does not author measured results or alter authoritative state.

## 16. Evaluation and Diagnostics Roadmap

Initial:
- confusion matrix;
- per-class metrics;
- false positive/false negative summaries;
- threshold analysis;
- class imbalance;
- basic feature importance for supported models.

Later:
- calibration;
- SHAP or other explainability;
- error slicing;
- subgroup metrics;
- drift;
- robustness tests.

Diagnostic conclusions should be evidence-supported and should distinguish observation from hypothesis.

## 17. Optimization Roadmap

Initial:
- HPO;
- threshold optimization;
- limited feature selection where validated;
- baseline artifact serialization.

Later:
- ONNX export;
- quantization;
- pruning;
- distillation;
- model-specific optimization strategies.

An optimization is accepted only after comparing quality, size, latency, and resource metrics using actual measurements.

## 18. Model Selection

Initial:
1. Filter invalid/unverified candidates.
2. Evaluate constraints.
3. Reject infeasible candidates from feasible selection.
4. Rank feasible candidates by primary metric and deterministic tie-breakers.
5. Report if no feasible candidate exists.
6. Preserve candidate measurements and selection policy.

Later, support Pareto frontier for multi-objective selection.

## 19. Technology Baseline

Proposed, reconciled with Phase 0 decisions (`D-010`–`D-020`):
- Python 3.11.x in an isolated `uv` `.venv` (Phase 1)
- Scikit-learn, Pandas, NumPy, Pydantic, PyYAML, Joblib, Typer (Phase 1)
- Pytest, Ruff (Phase 1)
- Pandera (deferred to Phase 2 unless specifically justified)
- SQLite and MLflow (deferred to Phase 3)
- Optuna (Phase 4)
- XGBoost/LightGBM after review (later phase)
- FastAPI, LangGraph, React + TypeScript, PostgreSQL, ONNX Runtime, Redis/worker queue (Phases 6–10 as justified)

Dependencies should be introduced phase-by-phase, not all at project start.

## 20. Hardware Constraints

Development machine: Windows, 16 GB RAM, NVIDIA RTX 3050.

Implications:
- CPU-first baseline;
- optional GPU detection;
- modest datasets and trial budgets;
- serial execution initially;
- memory-aware model choices;
- avoid large deep-learning workloads as default;
- document hardware-specific benchmarks;
- verify CUDA environment rather than assuming it.

## 21. Phase Acceptance Philosophy

A phase is complete only when:
- scope implemented;
- acceptance criteria tested;
- relevant tests pass;
- evidence is recorded;
- limitations documented;
- no known critical issue is concealed;
- status is updated;
- owner accepts closure.

## 22. Portfolio and Public Claims

Any resume, README, video, or portfolio claim must be backed by repository evidence, benchmark artifacts, tests, or a reproducible demo.

Do not claim:
- “autonomous” if decisions are manually hard-coded;
- “real-time” without measured latency;
- “production-ready” without production evidence;
- “leakage-free”;
- “optimal model” unless the search scope and limitations are clearly defined;
- performance improvements without baseline comparison and protocol.

## 23. Open Questions (Phase 0 Resolution Status)

Resolved for Phase 1 via `DECISIONS.md` (`D-010`–`D-020`) and `docs/specifications/phase1_spec.md`:
- Python environment: Python 3.11.x isolated `uv` `.venv` (`D-010`)
- Persistence: atomic JSON records + SHA-256 manifests (`D-011`)
- Split policy & strategy: configurable 70/15/15 stratified default + explicit strategy declaration (`D-012`, `D-019`)
- Positive class & metrics: explicit `target`/`positive_class`, threshold `0.5`, `null` + reason for undefined metrics (`D-013`)
- Resource guardrails: configurable dataset/thread limits, serial concurrency=1 (`D-014`, `D-020`)
- Phase 1 selection boundary: predictive-metric constraints only; test set evaluated only on final selected candidate (`D-016`, `D-017`)
- Artifact format: trusted local `joblib` with SHA-256 verification (`D-018`)

Deferred to their respective phases:
- Latency benchmark protocol & model size optimization (Phase 7)
- Pareto frontier & multi-objective selection (Phase 8)
- SQLite & MLflow adoption (Phase 3)
- Optuna adoption (Phase 4)
- Agent provider, local-model support, and agent budget/cost limits (Phase 6)
- API/UI contracts (Phase 10)
