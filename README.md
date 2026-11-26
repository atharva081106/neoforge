# NeuroForge — Project Instruction Pack

This pack establishes persistent project context and operating rules for Antigravity or another AI coding agent.

## Files

- `AGENTS.md` — mandatory agent rules and authority hierarchy.
- `ANTIGRAVITY_BOOTSTRAP_PROMPT.md` — initial master prompt to paste into Antigravity.
- `PROJECT_MASTER_SPEC.md` — vision, scope, requirements, policies, and MVP.
- `ARCHITECTURE.md` — layers, responsibilities, dependency boundaries, and workflow.
- `ROADMAP.md` — phase plan and acceptance gates.
- `ENGINEERING_STANDARDS.md` — code, tests, data, benchmarking, dependencies, and Definition of Done.
- `AI_AGENT_PROTOCOL.md` — session, audit, planning, implementation, and verification protocols.
- `STATUS.md` — current phase and project state.
- `DECISIONS.md` — proposed baseline decisions and rationale.

## Installation into a project repository

Copy these files into the NeuroForge repository root. Keep the docs in version control.

Suggested initial layout:

```text
NeuroForge/
├── AGENTS.md
├── ANTIGRAVITY_BOOTSTRAP_PROMPT.md
├── PROJECT_MASTER_SPEC.md
├── ARCHITECTURE.md
├── ROADMAP.md
├── ENGINEERING_STANDARDS.md
├── AI_AGENT_PROTOCOL.md
├── STATUS.md
├── DECISIONS.md
└── docs/
    ├── architecture/
    ├── specifications/
    └── decisions/
```

## First Antigravity session

1. Open the NeuroForge repository in Antigravity.
2. Paste `ANTIGRAVITY_BOOTSTRAP_PROMPT.md` into the initial instruction/chat.
3. Ensure `AGENTS.md` is available in the repository root.
4. Ask the agent to perform **Phase 0 documentation and repository audit only**.
5. Review its findings.
6. Do not authorize implementation until the Phase 0 design and Phase 1 scope are approved.

This pack describes a proposed baseline. The owner must review and approve technical decisions before they are treated as final.
