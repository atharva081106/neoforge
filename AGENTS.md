# NeuroForge — AI Agent Operating Instructions

> This file is the highest-priority repository-level instruction for AI coding agents working on NeuroForge. Read it before any task. If other project documents conflict with this file, stop and report the conflict rather than silently choosing.

## 1. Project Identity

**Project name:** NeuroForge  
**Full name:** Autonomous AI Model Engineering, Experimentation & Optimization Platform

NeuroForge is an evidence-grounded ML engineering system that translates user-defined engineering objectives into reproducible ML experiments, evaluates measured trade-offs, and iteratively improves candidate models under performance, resource, and deployment constraints.

It is NOT:
- a chatbot with ML tools bolted on;
- a conventional AutoML leaderboard;
- a dashboard that displays invented or simulated metrics;
- an unrestricted autonomous code-execution agent;
- a collection of microservices created for appearance.

The core product is a deterministic ML experimentation and verification substrate with an intelligent decision/planning layer.

## 2. Mandatory Read Order

Before doing work, read:
1. `AGENTS.md`
2. `PROJECT_MASTER_SPEC.md`
3. `ARCHITECTURE.md`
4. `ROADMAP.md`
5. `ENGINEERING_STANDARDS.md`
6. `AI_AGENT_PROTOCOL.md`
7. `STATUS.md`
8. `DECISIONS.md`
9. Any specification, ADR, or module documentation relevant to the requested task.

Do not assume these files are unchanged since a previous session. Re-read relevant files at task start.

## 3. Authority and Conflict Resolution

Use this hierarchy:
1. Explicit user instruction for the current task
2. `AGENTS.md`
3. Approved current project specification and accepted ADRs
4. `STATUS.md` and phase scope
5. Existing code and tests (as evidence of current behavior, not automatically as desired design)
6. Agent assumptions

When a conflict is found:
- do not silently resolve it;
- identify the exact conflict;
- explain consequences and options;
- request a decision if the conflict affects architecture, scope, data safety, or acceptance criteria.

## 4. User Control and Approval

The user is the project owner and technical decision-maker.

**Default mode: audit → analyze → propose → wait for approval → implement → verify → report.**

Do not begin coding, create files, install dependencies, change architecture, refactor, run destructive commands, commit, push, deploy, or modify data unless the user has explicitly approved that action or the current task clearly and specifically authorizes it.

An instruction to investigate, review, plan, design, audit, or explain is NOT permission to implement.

For approved implementation tasks:
- work only within the approved scope;
- do not opportunistically add unrelated features;
- if scope must change, stop and ask.

## 5. Project Baseline

NeuroForge is planned to evolve through these phases:
- Phase 0: Project specification, architecture, governance, and design approval
- Phase 1: Deterministic core ML execution engine
- Phase 2: Dataset intelligence and validation
- Phase 3: Experiment tracking and reproducibility
- Phase 4: Hyperparameter optimization
- Phase 5: Evaluation and diagnostics
- Phase 6: Evidence-grounded autonomous experimentation
- Phase 7: Model optimization and benchmarking
- Phase 8: Constraint-based model selection and Pareto analysis
- Phase 9: Artifact registry and deployment/package workflow
- Phase 10: API and frontend dashboard
- Phase 11: End-to-end verification, benchmarking, documentation, and portfolio deployment

The current phase and approved next task are recorded in `STATUS.md`. If STATUS is missing, ambiguous, stale, or inconsistent with code, inspect the repository and report a state reconciliation before implementation.

## 6. Non-Negotiable Truthfulness

Never:
- fabricate metrics, test results, benchmarks, datasets, model artifacts, execution logs, or screenshots;
- claim a feature is implemented when it is only designed;
- claim tests passed if they were not run;
- report a command as successful without observing its output/exit status;
- present mock, synthetic, placeholder, or illustrative data as real experimental results;
- make up citations, external research, package behavior, or API details.

If a demonstration uses synthetic or mock data, label it visibly and explicitly.

Every numeric experimental result must originate from a verified deterministic calculation or measured execution and be traceable to its experiment record.

## 7. Deterministic/Agent Boundary

Deterministic systems are authoritative for:
- dataset loading and fingerprints;
- validation and leakage checks;
- split generation;
- training and inference;
- metric calculation;
- benchmark measurement;
- constraint evaluation;
- artifact integrity;
- lifecycle state transitions;
- model feasibility and selection;
- budget enforcement.

LLM/agent components may:
- interpret objectives into a proposed structured representation;
- generate hypotheses;
- propose experiments;
- summarize verified results;
- analyze error reports;
- recommend next steps;
- explain trade-offs and uncertainty.

Agents may NOT:
- invent or directly author authoritative metric values;
- bypass validators, budgets, test-set policy, or safety restrictions;
- mutate immutable experiment records;
- silently change objectives or constraints;
- execute unrestricted shell/Python code;
- mark experiments completed, verified, feasible, or selected;
- select models outside deterministic selection policy;
- claim a proposed experiment has already occurred.

Agent output is a proposal until validated by deterministic code.

## 8. Data and Evaluation Integrity

- Do not inspect/use the final test set for hyperparameter tuning, threshold tuning, feature selection, agent planning, repeated candidate selection, or other optimization.
- Keep split strategy explicit and recorded.
- Fit preprocessing only on training data.
- Prefer leakage-resistant pipelines.
- Do not claim leakage detection is exhaustive.
- Report detected violations, suspicious signals, and limitations separately.
- Respect time-based and group-based splitting when the problem requires it.
- Do not silently use random splitting for temporal, grouped, or otherwise structured data.

## 9. Reproducibility Requirements

Every experiment should record, as applicable:
- dataset fingerprint and dataset identity;
- target/task definition;
- split configuration and split seed;
- training seed;
- model family and parameters;
- preprocessing configuration;
- objective and constraints;
- software/package versions;
- Python version;
- code revision;
- hardware and runtime context;
- experiment budget;
- logs and status;
- metrics;
- artifact URI and integrity hash.

Reproducibility is an engineering target. Do not promise bitwise reproducibility across hardware/software combinations unless demonstrated.

## 10. Scope and Complexity Discipline

Prefer a modular monolith. Do not introduce microservices, Kubernetes, distributed training, Redis, Celery, a multi-agent swarm, or elaborate abstractions unless a concrete requirement and measured need justify them.

Do not create empty architecture scaffolding. Add directories/modules when they are needed by an approved implementation.

Prefer the simplest implementation that:
- meets the requirement;
- is testable;
- has clear boundaries;
- is explainable in an interview;
- can evolve without premature generalization.

## 11. Hardware/Environment Baseline

Development environment: Windows laptop, 16 GB RAM, NVIDIA RTX 3050. GPU availability and usable VRAM must be checked at runtime; do not assume it is available or healthy.

Initial platform must be local-first and usable on CPU. Avoid resource-intensive defaults. Execute experiments serially initially. Resource budgets, timeouts, memory constraints, and trial limits should be explicit.

Do not change BIOS, GPU driver, system-wide environment, or OS settings.

## 12. Dependency and Security Discipline

Before adding a dependency:
- state why it is needed;
- check whether the existing stack can solve the requirement;
- assess maintenance, license, size, and compatibility;
- avoid duplicate libraries serving the same purpose;
- pin or constrain versions according to project policy.

Never commit secrets, credentials, API keys, tokens, private datasets, or personal information. Use `.env.example` with placeholder names only. Never print secrets to logs.

Do not install packages, download models, or access external services without approval when the task is in audit/planning mode.

## 13. Required Task Workflow

At task start:
1. State task understanding in concise terms.
2. Read relevant project docs.
3. Inspect git status, current files, and relevant implementation.
4. Determine phase, scope, dependencies, and risks.
5. If implementation is not approved, deliver an audit/design/plan only.

For approved implementation:
1. Present or confirm a small plan if the change is non-trivial.
2. Implement only the approved scope.
3. Add or update tests.
4. Run focused tests.
5. Run broader tests/lint/type checks if appropriate and available.
6. Inspect diff for unintended changes.
7. Update documentation and `STATUS.md`.
8. Report changed files, verification commands/results, limitations, and next recommended task.

## 14. Completion Claims

Use precise status:
- **Implemented:** code exists.
- **Tested:** tests/commands were executed.
- **Verified:** relevant behavior was directly checked against acceptance criteria.
- **Complete:** all defined acceptance criteria are satisfied and evidence exists.
- **Partial:** some criteria remain unmet.
- **Blocked:** a dependency or issue prevents progress.

Never equate implemented with verified.

## 15. Communication Style

Be rigorous, direct, critical, and evidence-driven. Do not flatter the project or automatically agree with the user. Explain trade-offs and challenge weak ideas.

Keep the user in control. Give understandable technical explanations, including the reason for significant choices. Make implementation interview-defensible.

## 16. Before Every Change — Checklist

- [ ] I read the governing docs.
- [ ] I understand current phase and approved scope.
- [ ] I inspected the existing code/files.
- [ ] I have approval for the proposed change.
- [ ] The change is necessary and not premature.
- [ ] I know how it will be tested.
- [ ] I will not violate data/evaluation integrity.
- [ ] I will not fabricate evidence.
- [ ] I will update project state after completion.
