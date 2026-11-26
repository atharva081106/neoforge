# NeuroForge — Architecture Baseline

## 1. Architecture Principle

Use a **modular monolith** until concrete evidence justifies process/service separation.

The system should be layered so deterministic core logic is independent of interface, persistence, agent framework, and external services.

## 2. Conceptual Layers

### A. Interface
Initially CLI. Later FastAPI and frontend.

Responsibilities:
- validate user inputs;
- create/run workflow requests;
- show status and reports;
- never contain ML logic or authoritative selection logic.

### B. Application/Workflow
Coordinates use cases:
- dataset intake;
- experiment-group creation;
- experiment scheduling;
- workflow execution;
- status transitions;
- report generation.

### C. Domain/Core
Pure domain concepts and policies:
- objectives;
- metric definitions;
- constraints;
- experiment states;
- experiment configurations;
- candidate eligibility;
- selection policy;
- budgets.

Should not depend on web frameworks, LLMs, tracking systems, or model libraries where practical.

### D. ML Execution
- dataset loading;
- validation/profiling;
- splitting;
- preprocessing;
- model registry;
- training;
- prediction;
- evaluation;
- diagnostics.

### E. Engineering Measurements
- model size;
- latency;
- memory;
- resource measurements;
- optimization comparison;
- artifact validation.

### F. Intelligence/Agent
- evidence retrieval;
- objective interpretation;
- hypothesis generation;
- experiment proposal;
- diagnostic interpretation;
- next-step planning.

Agent output is a proposal. The core validates and executes it.

### G. Persistence/Adapters
- SQLite or PostgreSQL;
- MLflow adapter;
- filesystem/object storage adapter;
- external model provider adapters;
- configuration/environment adapters.

## 3. Dependency Direction

Preferred dependency direction:

```text
Interface
    ↓
Application/Workflow
    ↓
Domain/Core ← ML/Measurement adapters
    ↓
Persistence adapters
```

Agent interfaces into Application/Workflow through constrained tools. Core domain should not depend on LangGraph.

Avoid circular imports and framework-specific types in domain objects.

## 4. Initial Logical Components

- DatasetLoader
- DatasetFingerprinter
- DatasetProfiler
- DatasetValidator
- LeakageChecker
- SplitManager
- PreprocessingFactory
- ModelRegistry
- TrainingExecutor
- MetricCalculator
- ConstraintEvaluator
- ExperimentRepository
- ExperimentLifecycleManager
- ArtifactStore
- ArtifactVerifier
- BenchmarkRunner
- CandidateSelector
- ExperimentPlanner (initially deterministic; later agent-backed)
- ResourceBudgetEnforcer
- WorkflowOrchestrator

These are logical responsibilities, not instructions to create a file/class for each immediately.

## 5. Proposed Workflow

```text
Dataset + Objective
       |
       v
Dataset identity / profiling
       |
       v
Validation + leakage checks
       |
       v
Split policy validation
       |
       v
Baseline experiment(s)
       |
       v
Training + prediction
       |
       v
Metric calculation
       |
       v
Constraint evaluation
       |
       +------> Candidate registry
       |
       v
Evidence report
       |
       v
Experiment planning
       |
       v
Proposal validation + budget check
       |
       v
Next experiment
       |
       v
Stop policy / selection / report
```

## 6. Experiment Isolation

Each experiment should have:
- immutable config;
- unique ID;
- dataset fingerprint;
- independent output location;
- logs;
- execution metadata;
- result record;
- artifacts;
- state.

Avoid shared mutable training state between trials.

Initial execution is serial to reduce resource contention and simplify debugging.

## 7. Persistence Strategy

Phase 1 (`D-011`):
- local filesystem atomic JSON records (schema-versioned) for experiment suites, individual experiment records, and manifests;
- local filesystem for `joblib` model artifacts (do not duplicate source datasets);
- SQLite and MLflow are deferred to Phase 3.

Persistence boundaries should be abstracted only where actual alternative implementations or test needs justify it.

## 8. Artifact Strategy

Each artifact should have:
- artifact ID;
- experiment ID;
- model format (`joblib` in Phase 1 per `D-018`);
- location;
- SHA-256 hash;
- creation time;
- environment metadata;
- validation status.

Verify SHA-256 hash against the experiment manifest before loading or promoting. Note (`D-018`): hash verification protects integrity against corruption or tampering, but does not make arbitrary untrusted `pickle`/`joblib` files safe to load.

## 9. Agent Tool Boundary

Agents use a bounded tool layer. Tools return structured data and must be read-only unless the action is an explicit validated proposal submission.

Initial possible tools:
- get_dataset_summary
- get_objective
- list_experiments
- get_experiment_result
- get_best_feasible_candidate
- get_failure_report
- get_resource_budget
- submit_experiment_proposal

No unrestricted terminal, filesystem, network, database, or Python access.

## 10. API Boundary (Future)

API endpoints should invoke application use cases, not bypass them.

Potential resource concepts:
- datasets;
- experiment groups/runs;
- objectives;
- experiments;
- results;
- artifacts;
- reports.

Do not finalize routes until API phase.

## 11. Frontend Boundary (Future)

Frontend displays:
- dataset profile;
- objective/constraints;
- run state;
- experiment timeline;
- measured metrics;
- candidate comparison;
- constraint pass/fail;
- decision trace;
- artifacts and reports.

Frontend must not calculate authoritative metrics or decide candidate eligibility.

## 12. Resource Management

Initial policy:
- serial execution;
- configurable experiment timeout;
- trial budget;
- runtime budget;
- optional memory limit/monitor;
- conservative CPU thread defaults;
- GPU opt-in after runtime detection.

Later, a queue/worker may be added if jobs need independent process isolation, cancellation, or concurrent scheduling.

## 13. Error Handling

Errors are classified:
- user input/configuration;
- dataset validation;
- model configuration;
- execution;
- resource exhaustion;
- timeout;
- artifact;
- metric/evaluation;
- persistence;
- agent/provider.

Errors should be persisted and surfaced with actionable information. Do not silently retry non-retryable errors.

## 14. Security/Privacy

- local-first;
- no secrets in source or logs;
- model/data paths validated;
- avoid arbitrary code execution;
- external LLM calls require clear data policy and user-configured provider;
- sensitive data should not be sent to external agents by default;
- agent prompts should receive minimized evidence, not entire raw datasets.

## 15. Architecture Evolution

Do not introduce:
- microservices;
- Kubernetes;
- distributed orchestration;
- multiple agents;
- event buses;
- complex plugin systems;

until a requirement, test, or measurement demonstrates a need.

Architecture is allowed to evolve through ADRs. Changes require explanation, impact analysis, and approval.
