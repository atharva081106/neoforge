# NeuroForge — Phase 1 Architecture

**Status:** Approved Phase 0 Baseline for Phase 1 Implementation  
**Applies Decisions:** `D-002`, `D-004`, `D-005`, `D-009`, `D-011`, `D-015`, `D-017`, `D-018`, `D-020`

## 1. Modular Monolith Layering

```text
CLI (typer)                       [src/neuroforge/cli.py]
    │
    ▼
Application / Orchestration       [src/neuroforge/app/runner.py]
    │
    ├──► Domain / Core            [src/neuroforge/domain/*]
    │    (Pure policies, schemas, lifecycle, metrics, constraints, selection)
    │
    ├──► Data & Splitting         [src/neuroforge/data/*]
    │    (CSV ingestion, SHA-256 fingerprint, validation, stratified split)
    │
    ├──► ML Execution             [src/neuroforge/ml/*]
    │    (Model registry, model-specific preprocessing, serial trainer)
    │
    └──► Storage / Persistence    [src/neuroforge/storage/*]
         (Atomic JSON store, joblib artifact store + SHA-256 verifier)
```

### Dependency Rules
- `domain/` must **not** import `scikit-learn`, `pandas`, `joblib`, `typer`, or filesystem IO (except standard library `math`, `enum`, `datetime`, `pydantic`).
- `data/` and `ml/` depend on `domain/` models and `pandas`/`scikit-learn`, never on `cli.py`.
- `storage/` handles atomic filesystem writes and SHA-256 verification; it never computes metrics or selection logic.
- `app/runner.py` owns the workflow sequence and enforces `D-017` (test-set isolation).

---

## 2. Model-Specific Preprocessing (`D-015`)

Phase 1 supports three baseline model families, each paired with a preprocessing pipeline tailored to its algorithmic requirements:

| Model Family | Numeric Features | Categorical Features | Rationale |
| :--- | :--- | :--- | :--- |
| `logistic_regression` | `SimpleImputer(strategy="median")` + `StandardScaler()` | `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(max_categories=50, handle_unknown="infrequent_if_exist")` | Linear models require finite, scaled inputs and one-hot encoded categories; `max_categories=50` prevents 16 GB RAM blowup. |
| `random_forest` | `SimpleImputer(strategy="median")` (no scaling) | `SimpleImputer(strategy="most_frequent")` + `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2)` | Trees are scale-invariant; ordinal encoding avoids high-dimensional sparse/dense blowup on 16 GB RAM. |
| `hist_gradient_boosting` | Passthrough (`np.nan` native handling) | Cast to pandas `category` / `OrdinalEncoder` within `max_bins=255` (`categorical_features="from_dtype"` or explicit mask) | Leverages `HistGradientBoostingClassifier` native missing-value and categorical split support. |

All preprocessing is encapsulated inside an `sklearn.pipeline.Pipeline` and fitted **exclusively** on `(X_train, y_train)`.

---

## 3. Execution & Test-Set Protection Flow (`D-017`, `D-020`)

1. **Ingest & Validate:** Load CSV with size/row guardrails, compute raw-byte SHA-256, validate binary target & `positive_class`, emit high-cardinality warnings.
2. **Split Once:** Create `train / val / test` indices via `SplitManager`. Lock `(X_test, y_test)` away from the candidate loop.
3. **Serial Candidate Loop (`concurrency = 1`):** For each configured model family:
   - Create `ExperimentRecord` (`CREATED` -> `VALIDATED` -> `QUEUED`).
   - Transition to `RUNNING`; fit `Pipeline` on `(X_train, y_train)`.
   - Save `joblib` artifact + compute SHA-256 `ArtifactManifest` -> `COMPLETED`.
   - Predict probabilities/classes on `(X_val, y_val)`; compute deterministic `EvaluationReport` and `ConstraintEvaluation` -> `EVALUATED`.
   - On any exception, record `ErrorRecord` -> `FAILED`, persist atomically, and continue to next candidate.
4. **Deterministic Selection:** `CandidateSelector` filters `EVALUATED` records where `feasible == True`, ranks by primary metric + deterministic tie-breakers, and updates records to `SELECTED` or `REJECTED`.
5. **Final Test Evaluation:** Only if `selected_experiment_id is not None`, load the selected artifact after verifying its SHA-256 hash against `ArtifactManifest`, evaluate once on `(X_test, y_test)`, and attach `final_test_report` to `SuiteSummary`.

---

## 4. Local Filesystem Run Layout (`D-011`)

```text
runs/
└── <suite_id>/
    ├── suite_summary.json
    ├── config_snapshot.yaml
    └── experiments/
        └── <experiment_id>/
            ├── experiment.json
            ├── artifact_manifest.json
            └── model.joblib
```

Every `.json` file is written via temp-file + `os.replace()` for crash-safe atomic writes.
