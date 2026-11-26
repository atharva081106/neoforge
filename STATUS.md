# NeuroForge — Current Project Status

**Status:** Phase 7 Complete & Verified — Starting Phase 8 (Agentic Experimentation)  
**Implementation:** Phases 1–7 complete and verified  
**Current gate:** Phase 8 — Agentic Experimentation  
**Last verified commit:** `fa8f865` (Phase 7 commit immediately following)

## Current Vision

Build an evidence-grounded autonomous ML experimentation and engineering platform. Deterministic components execute, measure, validate, and select. AI agents propose experiments and explain verified evidence.

## Completed

### Phases 0–6 (`2ede8b2`..`fa8f865`)
- Core deterministic ML execution engine, Dataset Intelligence profiler, SQLite + optional MLflow tracking & reproducibility verification, constrained Optuna HPO, validation-only evaluation/calibration/threshold/failure diagnostics, latency/size/memory benchmarking & ONNX/zlib optimization.

### Phase 7 — Constraint-Based Selection and Pareto Analysis (Verified)
- Unlocked operational constraints (`p95_inference_latency_ms`, `serialized_model_size_mb`, `peak_memory_mb`, `cold_start_ms`) and `ParetoObjectiveSpec` in `domain/config.py`, keeping `evaluation_split="test"` strictly forbidden (`D-017`).
- Extended `evaluate_constraints`, `compute_pareto_frontier`, and `select_candidate` (`domain/selection.py`) to filter infeasible candidates on combined predictive + operational constraints, compute non-dominated Pareto frontiers (`ParetoEntry`), and tie-break deterministically by latency and model size.
- Auto-enabled Phase 6 benchmarking in `runner.py` when operational constraints/Pareto axes are configured, updated `ml/hpo.py` constraint violations to consume `benchmark_summary`, persisted `selection_report.json`, and displayed Pareto frontiers in CLI.
- **Verification Evidence:** `354 passed, 6 warnings in 58.83s` (`pytest`), `ruff check .` passed, `ruff format --check .` clean.

## Next Task (Phase 8)

Implement **Phase 8 — Agentic Experimentation**:
- Justify and install `langgraph` in `.venv` (`pyproject.toml`).
- Pure domain agent contracts (`domain/agent.py`): `AgentExperimentProposal`, `ProposalValidationResult`, `DecisionTraceStep`, `AgentDecisionTrace`, `ObjectiveDraftProposal`.
- Bounded read-only evidence tool layer (`agent/tools.py`) structurally isolated from `test` data (`D-017`).
- Deterministic proposal validator (`agent/validator.py`) enforcing schema, evidence reference checks, parameter allowlists/bounds, budget/iteration caps, non-redundancy, and objective immutability.
- Bounded `LangGraph` experimentation workflow (`agent/planner.py`) supporting deterministic local evidence-heuristic planning, optional LLM API backend (minimized aggregate evidence only), and mockable planner protocol for CI tests, plus `neuroforge agent-run` CLI command and `decision_trace.json`.
