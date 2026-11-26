# NeuroForge — Phase 1 Specification

**Status:** Approved Phase 0 Baseline for Phase 1 Implementation  
**Applies Decisions:** `D-001` through `D-020`

## 1. Phase 1 Configuration Schema (`RunConfig`)

Phase 1 accepts a YAML configuration file (validated strictly via Pydantic v2 with `extra="forbid"`):

```yaml
schema_version: "1.0"

dataset:
  path: "data/churn.csv"
  target: "churn"
  positive_class: "yes"           # Required; str | int | float | bool
  max_file_size_mb: 100.0         # Configurable guardrail (default 100.0 MB; not blindly 250 MB)
  max_rows: 200000                # Configurable guardrail (default 200,000 rows)
  high_cardinality_threshold: 50  # Warn when categorical column unique values > threshold

split:
  strategy: "stratified_random"   # Explicit: "stratified_random" (only active strategy in Phase 1; temporal/group rejected with clear error)
  train_ratio: 0.70
  val_ratio: 0.15
  test_ratio: 0.15                # Must sum to 1.0 (tolerance 1e-6)
  seed: 42
  acknowledge_iid: true           # Must be true for stratified_random; prevents silent random split on structured data

objective:
  metric: "recall"                # Supported: accuracy | precision | recall | f1 | roc_auc | pr_auc
  direction: "maximize"           # maximize | minimize
  threshold: 0.5                  # Default 0.5 (D-013)
  constraints:
    - metric: "precision"         # Predictive metrics only in Phase 1 (D-016)
      operator: ">="              # >= | <= | > | <
      threshold: 0.75
      evaluation_split: "validation"

execution:
  models:
    - "logistic_regression"
    - "random_forest"
    - "hist_gradient_boosting"
  seed: 42
  concurrency: 1                  # Fixed to 1 in Phase 1 (D-009, D-020)
  n_jobs: 2                       # Conservative default for 16 GB RAM / 12-thread CPU (D-014)
  output_dir: "runs"
```

### Configuration Validation Rules
- `train_ratio + val_ratio + test_ratio` must equal `1.0` within `1e-6`; each ratio must be `> 0.0`.
- `split.strategy`: Phase 1 implements `stratified_random` (requiring `acknowledge_iid: true`). If `strategy` is `temporal` or `group`, fail explicitly with an actionable unsupported-in-Phase-1 error rather than silently falling back to random splitting (`D-019`).
- `objective.constraints`: Only predictive metrics (`accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `pr_auc`) on `evaluation_split: "validation"` are permitted in Phase 1 (`D-016`). Latency/size constraints are rejected as Phase 7/8 features.
- `execution.concurrency` must be `1` (`D-020`).

---

## 2. Core Data Models & Interfaces

All persisted JSON records include `schema_version: "1.0"` and are written atomically (write to temp file in same directory + `os.replace`).

### 2.1 `DatasetFingerprint`
- `file_path: str` (normalized relative/absolute path)
- `file_size_bytes: int`
- `sha256: str` (hex digest of raw file bytes)
- `num_rows: int`
- `num_columns: int`
- `columns: list[str]`
- `dtypes: dict[str, str]`
- `warnings: list[str]` (e.g., high-cardinality columns, class imbalance)

### 2.2 `SplitMetadata`
- `strategy: Literal["stratified_random"]`
- `seed: int`
- `train_ratio: float`, `val_ratio: float`, `test_ratio: float`
- `train_size: int`, `val_size: int`, `test_size: int`
- `train_class_counts: dict[str, int]`
- `val_class_counts: dict[str, int]`
- `test_class_counts: dict[str, int]`

### 2.3 `MetricValue` & `EvaluationReport`
- `MetricValue`:
  - `name: str`
  - `value: float | None` (`None` serialized as `null` when undefined, never `0.0`, per `D-013`)
  - `reason: str | None` (required when `value is None`, e.g., `"undefined: zero predicted positives"`)
- `EvaluationReport`:
  - `split: Literal["validation", "test"]`
  - `positive_class: str`
  - `threshold: float`
  - `metrics: dict[str, MetricValue]` (`accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `pr_auc`)
  - `confusion_matrix: dict[str, int]` (`tn`, `fp`, `fn`, `tp`)

### 2.4 `ConstraintEvaluation`
- `metric: str`
- `operator: Literal[">=", "<=", ">", "<"]`
- `threshold: float`
- `observed_value: float | None`
- `passed: bool` (`False` if `observed_value is None`)
- `reason: str | None`

### 2.5 `ArtifactManifest`
- `schema_version: str = "1.0"`
- `artifact_id: str`
- `experiment_id: str`
- `format: Literal["joblib"]`
- `relative_path: str`
- `sha256: str`
- `size_bytes: int`
- `created_at_utc: str`
- `python_version: str`
- `package_versions: dict[str, str]`
- `trust_notice: str` (explicitly states SHA-256 verifies integrity only, not safety of untrusted pickle/joblib files per `D-018`)

### 2.6 `ExperimentRecord`
- `schema_version: str = "1.0"`
- `experiment_id: str`
- `suite_id: str`
- `status: ExperimentStatus`
- `status_history: list[StateTransition]` (timestamped transitions)
- `config_snapshot: dict` (immutable copy of `RunConfig` + model family + resolved params)
- `dataset_fingerprint: DatasetFingerprint`
- `split_metadata: SplitMetadata`
- `environment: dict[str, str]` (Python version, OS, CPU count, package versions, git commit if available)
- `validation_report: EvaluationReport | None`
- `constraint_results: list[ConstraintEvaluation]`
- `feasible: bool | None`
- `artifact_manifest: ArtifactManifest | None`
- `error: ErrorRecord | None` (`error_type`, `message`, `traceback_summary`)
- `duration_seconds: float | None`

### 2.7 `SelectionResult` & `SuiteSummary`
- `SelectionResult`:
  - `selected_experiment_id: str | None`
  - `selected_model_family: str | None`
  - `policy: str` (`"filter_feasible_then_rank_by_primary_metric_and_tiebreakers"`)
  - `feasible_candidates: list[str]`
  - `rejected_candidates: dict[str, str]` (experiment_id -> rejection reason)
  - `reason: str`
- `SuiteSummary`:
  - `schema_version: str = "1.0"`
  - `suite_id: str`
  - `created_at_utc: str`
  - `selection: SelectionResult`
  - `final_test_report: EvaluationReport | None` (populated **only** for `selected_experiment_id` after selection is finalized, per `D-017`)

---

## 3. Experiment Lifecycle & State Transitions

```text
CREATED ──► VALIDATED ──► QUEUED ──► RUNNING ──► COMPLETED ──► EVALUATED ──► SELECTED
   │            │           │          │            │             │             
   ▼            ▼           ▼          ▼            ▼             ▼             
FAILED       FAILED      FAILED     FAILED       FAILED       REJECTED          
```

Also allowed from `QUEUED` or `RUNNING`: `CANCELLED`, `TIMEOUT` (future-safe terminal states defined in domain enum).

### Transition Rules
- Every state transition is validated against an explicit `ALLOWED_TRANSITIONS` map in `domain/experiment.py`. Invalid transitions raise `InvalidStateTransitionError`.
- `COMPLETED` means training finished and the model artifact was saved + hashed.
- `EVALUATED` means validation metrics and constraint evaluations were computed deterministically.
- `SELECTED` / `REJECTED` are assigned only after the deterministic `CandidateSelector` runs across all `EVALUATED` experiments in the suite.
- Terminal states (`SELECTED`, `REJECTED`, `FAILED`, `CANCELLED`, `TIMEOUT`) have no outgoing transitions.
- Failed experiments are never deleted; their `ExperimentRecord` and `ErrorRecord` are persisted atomically.

---

## 4. Metric & Selection Semantics (`D-013`, `D-016`, `D-017`)

- **Binary target mapping:** `y_true_bin = (y_series == positive_class)`. Target column must contain exact matches for `positive_class` and exactly 2 unique non-null values.
- **Undefined metrics:**
  - `precision`: if `TP + FP == 0`, `value = None`, `reason = "undefined: no positive predictions"`.
  - `recall`: if `TP + FN == 0`, `value = None`, `reason = "undefined: no actual positives in split"`.
  - `f1`: if `precision is None` or `recall is None` or `(precision + recall == 0)`, `value = None`, `reason = ...`.
  - `roc_auc` / `pr_auc`: if `y_true_bin` has fewer than 2 unique classes, `value = None`, `reason = "undefined: single class in split"`.
- **Constraint evaluation:** If a constrained metric has `value is None`, the constraint evaluates to `passed = False`.
- **Deterministic tie-breakers when ranking feasible candidates:**
  1. Primary objective metric (`validation` split, `maximize` or `minimize`; candidates with `None` primary metric are ineligible).
  2. Number of satisfied constraints (descending, though all feasible candidates satisfy all constraints).
  3. `pr_auc` (descending, treating `None` as `-inf`) if not primary.
  4. Alphabetical `model_family` name (deterministic final tie-breaker).
- **No feasible candidate:** `selected_experiment_id = None`, `final_test_report = None`, `reason` lists each candidate's failed constraints. Constraints are never relaxed.
- **Test-set protection (`D-017`):** `X_test`, `y_test` are never passed to `Trainer`, `MetricCalculator` (during candidate evaluation), or `CandidateSelector`. Only after `SelectionResult` chooses `selected_experiment_id` is the verified artifact loaded and evaluated once on `(X_test, y_test)`.

---

## 5. Phase 1 Acceptance Criteria & Test Cases

| ID | Acceptance Criterion | Verification Test(s) |
| :--- | :--- | :--- |
| **AC-1** | CSV loads, fingerprints deterministically (SHA-256), and enforces configurable file-size/row guardrails. | Unit + integration tests for SHA-256 determinism, oversized file rejection, missing file, empty CSV, missing target column. |
| **AC-2** | Target validation requires binary target and explicit `positive_class`; non-binary or missing `positive_class` fails clearly. | Integration tests with 3-class target, 1-class target, and mismatched `positive_class`. |
| **AC-3** | Split is 70/15/15 stratified by default, reproducible by seed, validates minimum class counts, and rejects unacknowledged or unsupported (`temporal`/`group`) strategies. | Unit + integration tests for ratio sum check, seed reproducibility, small-class count failure, `temporal` strategy rejection. |
| **AC-4** | Model-specific preprocessing fits **only** on `train` split; `val`/`test` statistics never leak into scalers/imputers/encoders. | Integration test verifying `StandardScaler.mean_` / `SimpleImputer.statistics_` match `X_train` only, even when `X_val`/`X_test` contain extreme outliers. |
| **AC-5** | All 3 baseline families (`logistic_regression`, `random_forest`, `hist_gradient_boosting`) train serially with `n_jobs` guardrail and produce real predictions. | Integration test running all 3 models on synthetic tabular data with numeric + categorical + missing values. |
| **AC-6** | Metrics are deterministic; undefined metrics return `null` + reason (never `0.0`). | Unit tests for zero predicted positives, single-class splits, and exact confusion matrix counts. |
| **AC-7** | Constraint evaluator + selector filter infeasible candidates, rank feasible candidates deterministically, and handle no-feasible-candidate cleanly. | Unit tests for constraint pass/fail, tie-breaking, `null` metric failing constraint, and no-feasible-candidate result. |
| **AC-8** | Test set is evaluated **only** on the single selected candidate after selection; never used for rejected candidates or when no candidate is feasible. | System/integration test asserting `final_test_report` is `None` when no candidate is feasible and present only for the winner otherwise. |
| **AC-9** | Experiment JSON records are written atomically with `schema_version`; lifecycle transitions are validated; failed runs are retained. | Unit + integration tests for invalid state transition error, atomic JSON write, and failed experiment persistence. |
| **AC-10** | Model artifacts save as `joblib` with SHA-256 manifest; tampered artifacts fail verification on load. | Integration test modifying 1 byte of `.joblib` and asserting `ArtifactIntegrityError`. |
| **AC-11** | End-to-end CLI run (`neuroforge run --data ... --config ...`) succeeds on synthetic fixture CSV and outputs verifiable run directory. | System test invoking CLI via `CliRunner` / subprocess on checked-in synthetic CSV fixture. |
