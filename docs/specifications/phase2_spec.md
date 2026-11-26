# NeuroForge — Phase 2 Specification: Dataset Intelligence and Validation

**Status:** Active Phase 2 Specification  
**Applies Decisions:** `D-001` through `D-021`

## 1. Objective

Provide deterministic, reproducible dataset profiling, data quality analysis, and explicit leakage-risk reporting without modifying source datasets or claiming exhaustive leakage detection.

## 2. Finding Epistemology (Required Categories)

Every finding MUST be explicitly categorized into one of four categories:
1. `VERIFIED_ISSUE`: Mathematically/deterministically observed defect in the data or partition (e.g., exact feature-copy of target, cross-split duplicate rows, 100%-missing column, constant feature).
2. `STATISTICAL_WARNING`: Quantitative anomaly that warrants inspection but is not proof of leakage or defect (e.g., Pearson `|r| >= 0.95` or categorical purity `>= 0.98`, high missingness, severe class imbalance, high skewness, dataset-level duplicate rows, quasi-constant column).
3. `HEURISTIC_SUSPICION`: Pattern-based signal that may indicate structural risk or false positive (e.g., datetime-like column suggesting temporal ordering, unique ID-like column, leakage-suggestive column naming).
4. `UNKNOWN`: Explicitly documented blind spots (e.g., undocumented causal/collection timestamps, entity/group boundaries not declared in config, upstream target encoding prior to CSV export).

## 3. Data Privacy & Test-Set Protection

- Profiling outputs MUST NEVER dump raw sample rows (`ENGINEERING_STANDARDS.md` §7). Only aggregate counts, summary statistics, truncated top-k frequency distributions (or lengths/counts), and column names are recorded.
- When profiling runs inside `run_experiment_suite`, feature-target correlation/purity checks MUST use `(X_train, y_train)` ONLY (`D-017`). Cross-split duplicate checks inspect feature-row hashes across partitions without exposing `y_test` or test predictions.

## 4. Interfaces

- Domain models: `src/neuroforge/domain/dataset_profile.py` (`DatasetProfileReport`, `ColumnProfile`, `TargetAnalysis`, `LeakageAssessment`, `QualityFinding`, `FindingCategory`, `FindingSeverity`)
- Data profiler: `src/neuroforge/data/profiler.py` (`profile_dataset(...)`)
- CLI command: `neuroforge profile --data <csv> --target <col> --positive-class <val> [--output <json_path>]`
- Suite persistence: `suite_dir / "dataset_profile.json"` written atomically during `run_experiment_suite`.
