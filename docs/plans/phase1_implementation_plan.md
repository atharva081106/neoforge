# NeuroForge — Phase 1 Implementation Plan

**Status:** Ready for Owner Authorization (do not begin coding until Phase 0 closure is accepted and Phase 1 is authorized).

## 1. Target Repository Structure

```text
d:\ai eng project\
├── AGENTS.md
├── AI_AGENT_PROTOCOL.md
├── ANTIGRAVITY_BOOTSTRAP_PROMPT.md
├── ARCHITECTURE.md
├── DECISIONS.md
├── ENGINEERING_STANDARDS.md
├── PROJECT_MASTER_SPEC.md
├── README.md
├── ROADMAP.md
├── STATUS.md
├── .gitignore
├── pyproject.toml                  # Created at Phase 1 start
├── docs/
│   ├── architecture/
│   │   └── phase1_architecture.md
│   ├── specifications/
│   │   └── phase1_spec.md
│   └── plans/
│       └── phase1_implementation_plan.md
├── src/
│   └── neuroforge/
│       ├── __init__.py
│       ├── cli.py
│       ├── app/
│       │   ├── __init__.py
│       │   └── runner.py
│       ├── domain/
│       │   ├── __init__.py
│       │   ├── config.py
│       │   ├── errors.py
│       │   ├── experiment.py
│       │   ├── metrics.py
│       │   └── selection.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── fingerprint.py
│       │   ├── loader.py
│       │   └── splitter.py
│       ├── ml/
│       │   ├── __init__.py
│       │   ├── preprocessing.py
│       │   ├── registry.py
│       │   └── trainer.py
│       └── storage/
│           ├── __init__.py
│           ├── artifacts.py
│           └── experiment_store.py
└── tests/
    ├── fixtures/
    │   └── synthetic_churn.csv
    ├── unit/
    ├── integration/
    └── system/
```

---

## 2. Environment Setup Instructions (`D-010`)

The isolated `.venv` using **Python 3.11.15** is already created at `.venv\`. When Phase 1 is authorized, activate and install Phase 1 dependencies with `uv`:

```powershell
# Activate virtual environment (PowerShell)
.\.venv\Scripts\Activate.ps1

# Install editable package + Phase 1 runtime & dev dependencies via uv
uv pip install -e ".[dev]"
```

### Approved Phase 1 Dependencies (`pyproject.toml`)
- **Runtime:** `scikit-learn>=1.5,<1.8`, `pandas>=2.2,<3.0`, `numpy>=1.26,<3.0`, `pydantic>=2.7,<3.0`, `pyyaml>=6.0,<7.0`, `joblib>=1.4,<2.0`, `typer>=0.12,<1.0`
- **Dev/Test:** `pytest>=8.0`, `ruff>=0.6`

Explicitly **not** installed in Phase 1: `pandera`, `optuna`, `mlflow`, `langgraph`, `fastapi`, `xgboost`, `lightgbm`, `torch`, `celery`, `redis`.

---

## 3. Ordered Phase 1 Implementation Steps

1. **Project Packaging:** Create `pyproject.toml` (`requires-python = ">=3.11,<3.12"`, src-layout, ruff & pytest config) and install dependencies into `.venv` via `uv`.
2. **Domain Layer (`domain/`):**
   - `errors.py`: typed error hierarchy (`ConfigValidationError`, `DatasetValidationError`, `SplitError`, `ArtifactIntegrityError`, `InvalidStateTransitionError`).
   - `config.py`: `RunConfig` Pydantic schema + ratio/strategy/constraint validators.
   - `experiment.py`: `ExperimentStatus`, `ALLOWED_TRANSITIONS`, `ExperimentRecord`, `ArtifactManifest`, `SuiteSummary`.
   - `metrics.py`: deterministic `compute_binary_metrics(...)` with `null` + reason handling for undefined metrics.
   - `selection.py`: `evaluate_constraints(...)` and `select_candidate(...)` with deterministic tie-breakers and no-feasible-candidate reporting.
3. **Data Layer (`data/`):**
   - `fingerprint.py`: raw-byte SHA-256 + schema/cardinality summary.
   - `loader.py`: CSV reader with file size / row guardrails and binary target / `positive_class` validation.
   - `splitter.py`: configurable 70/15/15 stratified random split with minimum class-count validation and explicit strategy rejection for unimplemented strategies (`temporal`/`group`).
4. **ML & Storage Layers (`ml/`, `storage/`):**
   - `preprocessing.py`: model-specific `ColumnTransformer` builders (`logistic_regression`, `random_forest`, `hist_gradient_boosting`).
   - `registry.py`: bounded baseline model registry with `n_jobs` and `random_state` propagation.
   - `trainer.py`: serial `Pipeline` trainer.
   - `artifacts.py`: `joblib` save/load with SHA-256 manifest verification.
   - `experiment_store.py`: atomic JSON persistence (`temp` + `os.replace`).
5. **Application & CLI (`app/`, `cli.py`):**
   - `runner.py`: end-to-end suite orchestrator enforcing test-set isolation (`D-017`).
   - `cli.py`: `neuroforge run --data <csv> --config <yaml>`.
6. **Tests & Verification:**
   - Checked-in synthetic fixture (`tests/fixtures/synthetic_churn.csv`, clearly synthetic).
   - Unit, integration, and end-to-end system tests covering AC-1 through AC-11.
   - Run `pytest` and `ruff check .` + `ruff format --check .`.
