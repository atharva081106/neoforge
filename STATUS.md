# NeuroForge — Current Project Status

**Status:** Phase 1 In Progress (Step 1 Complete; moving to Step 2)  
**Implementation:** Phase 1 Step 1 (package foundation & CLI skeleton) complete and verified  
**Current gate:** Phase 1 — Core ML Execution Engine  
**Last verified commit:** `2ede8b2` (Phase 0 milestone; Step 1 commit pending immediately)

## Current Vision

Build an evidence-grounded autonomous ML experimentation and engineering platform. Deterministic components execute, measure, validate, and select. AI agents propose experiments and explain verified evidence.

## Baseline Scope

Initial task: local tabular binary classification (`D-003`).

Approved Phase 1 stack (`D-010`, `D-011`, `D-018`):
- Python 3.11.15 in isolated `uv` `.venv`
- `scikit-learn==1.7.2`, `pandas==2.3.3`, `numpy==2.4.6`, `pydantic==2.14.4`, `pyyaml==6.0.4`, `joblib==1.6.0`, `typer==0.29.2`
- `pytest==9.2.0`, `ruff==0.17.6`
- Atomic local JSON experiment records + `joblib` artifacts with SHA-256 manifests

## Completed

### Phase 0 (Committed at `2ede8b2`)
- Governance and specification documents at repository root; Git initialized (`main`).
- Isolated Python 3.11.15 `.venv` created via `uv`.
- Decisions `D-001` through `D-020` accepted in `DECISIONS.md`.
- Phase 1 spec, architecture, and implementation plan authored under `docs/`.

### Phase 1 — Step 1 (Verified)
- `pyproject.toml` created (`requires-python = ">=3.11,<3.12"`, `hatchling`, `pytest`, `ruff`).
- Editable package + dev dependencies installed into `.venv` via `uv`.
- `src/neuroforge/__init__.py` and `src/neuroforge/cli.py` (`version`, `run` stub) implemented.
- `tests/unit/test_cli.py` implemented; `pytest` (3 passed), `ruff check .`, and `ruff format --check .` passed.

## Pending (Phase 1)

- Step 2: Domain layer (`domain/errors.py`, `config.py`, `experiment.py`, `metrics.py`, `selection.py`) + unit tests
- Step 3: Data layer (`data/fingerprint.py`, `loader.py`, `splitter.py`) + unit/integration tests
- Step 4: ML & Storage layers (`ml/preprocessing.py`, `registry.py`, `trainer.py`, `storage/artifacts.py`, `experiment_store.py`) + integration tests
- Step 5: Application orchestrator (`app/runner.py`), full `cli.py` `run` command, synthetic CSV fixture, end-to-end system tests

## Known Risks

- No verified NVIDIA/CUDA runtime detected (`nvidia-smi` unavailable; CPU-first baseline enforced per `D-004`).
- 16 GB RAM requires conservative dataset/cardinality/thread guardrails (`D-014`).
- `joblib` artifacts require SHA-256 integrity verification and explicit trust boundary (`D-018`).

## Next Task

Phase 1 Step 2: Implement and verify the pure domain layer (`src/neuroforge/domain/*`) and comprehensive unit tests.
