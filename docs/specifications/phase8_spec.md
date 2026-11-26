# NeuroForge — Phase 8 Specification: Agentic Experimentation

**Status:** Active Phase 8 Specification  
**Applies Decisions:** `D-001` through `D-026`

## 1. Deterministic / Agent Boundary (`AGENTS.md` §7, `ARCHITECTURE.md` §9)

- Agents NEVER compute metrics, mutate completed records, relax constraints, bypass budgets, execute arbitrary Python/shell, or touch `X_test`/`y_test`/`final_test_report`.
- Read-only `AgentToolBox` exposes only: `get_dataset_summary`, `get_objective`, `list_experiments`, `get_experiment_result`, `get_best_feasible_candidate`, `get_failure_report`, `get_resource_budget`.
- Every agent proposal (`AgentExperimentProposal`) is validated by deterministic `validate_experiment_proposal(...)` checking schema, valid `evidence_references`, model availability, `SAFE_SEARCH_BOUNDS`, non-redundancy, budget limits, and test-set isolation.

## 2. Bounded LangGraph Workflow

`StateGraph` nodes: `gather_evidence -> propose -> validate -> (execute | handle_invalid | finalize)`:
- Hard caps: `agent.max_iterations`, `agent.max_total_experiments`, and `agent.max_consecutive_invalid_proposals`.
- Persists `suite_dir / "decision_trace.json"` (`AgentDecisionTrace`) tracing `evidence_summary -> hypothesis -> proposal -> validation -> measured_outcome` and `stop_reason`.
- Supports `backend="heuristic"` (zero-API evidence-driven local planner) and `backend="openai_compatible"` (minimized aggregate evidence only; mocked in CI tests).
