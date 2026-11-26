# NeuroForge Test Fixtures

## `synthetic_churn.csv` — Explicitly Synthetic Data Notice

> **SYNTHETIC DATA ONLY (`ENGINEERING_STANDARDS.md` §4):**  
> `synthetic_churn.csv` is **100% synthetic** tabular test data generated from a seeded logistic-noise formula (`numpy.random.default_rng(20261126)`). It does **not** represent real customers, real business records, or production benchmark results.

### Purpose
Created solely for deterministic Phase 1 integration and end-to-end system verification:
- **Rows:** 240
- **Target:** `churn` (`yes` / `no`, binary classification, `positive_class: "yes"`, zero missing targets)
- **Features:**
  - Numeric: `tenure_months` (with occasional missing `""`), `monthly_charges` (with occasional missing `""`), `support_calls`
  - Boolean: `auto_pay` (`True` / `False`)
  - Categorical: `contract_type` (`month_to_month`, `one_year`, `two_year`, with occasional missing `""`), `region` (`north`, `south`, `east`, `west`, with occasional missing `""`)
- **Signal:** Learnable synthetic signal with Gaussian logit noise so all three Phase 1 baselines (`logistic_regression`, `random_forest`, `hist_gradient_boosting`) achieve realistic validation metrics (> 0.70 precision/recall) while unattainable thresholds (such as `precision >= 0.999`) cleanly exercise the no-feasible-candidate path (`D-008`, `D-017`).
