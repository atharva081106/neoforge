# NeuroForge — Current Project Status

**Status:** Phase 6 Complete & Verified — Starting Phase 7 (Constraint-Based Model Selection & Pareto)  
**Implementation:** Phases 1–6 complete and verified  
**Current gate:** Phase 7 — Constraint-Based Model Selection and Pareto Analysis  
**Last verified commit:** `9f4fd26` (Phase 6 commit immediately following)

## Current Vision

Build an evidence-grounded autonomous ML experimentation and engineering platform. Deterministic components execute, measure, validate, and select. AI agents propose experiments and explain verified evidence.

## Completed

### Phases 0–5 (`2ede8b2`..`9f4fd26`)
- Core deterministic ML execution engine, Dataset Intelligence profiler, SQLite + optional MLflow tracking & reproducibility verification, constrained Optuna HPO, validation-only evaluation/calibration/threshold/failure diagnostics.

### Phase 6 — Model Optimization and Benchmarking (Verified)
- `D-025`: Installed `skl2onnx==1.20.0`, `onnxruntime==1.32.0`, `psutil==7.2.2` in `.venv`.
- Implemented repeatable inference benchmark runner (`src/neuroforge/ml/benchmark.py`): cold-start ms (verified artifact load + first inference), warm `p50`/`p95`/`p99`/mean ms, throughput, serialized size MB, dedicated-pass `tracemalloc` peak memory MB, process RSS MB, hardware & protocol metadata.
- Implemented optimization engine (`src/neuroforge/ml/optimizer.py`): `joblib_zlib`, `onnx_runtime` (`preprocessor.joblib` + `model.onnx` with `ORT_ENABLE_ALL`), honest `UNSUPPORTED` reporting for `HistGradientBoostingClassifier` (`skl2onnx` issue) and `onnx_dynamic_quantization` on non-`MatMul`/`Conv` graphs, validation probability parity checks, and acceptance policy.
- Integrated `benchmark_enabled` into `runner.py` (`benchmark_report.json` + `ExperimentRecord.benchmark_summary`) and added `neuroforge benchmark` CLI command.
- **Verification Evidence:** `349 passed, 6 warnings in 57.86s` (`pytest`), `ruff check .` passed, `ruff format --check .` clean.

## Next Task (Phase 7)

Implement **Phase 7 — Constraint-Based Model Selection and Pareto Analysis**:
- Unlock operational constraints (`p95_inference_latency_ms`, `serialized_model_size_mb`, `peak_memory_mb`, `cold_start_ms`) in `ConstraintSpec` (`D-016` Phase 7 transition).
- Extend `evaluate_constraints` & `select_candidate` (`domain/selection.py`) to evaluate predictive + measured operational constraints together, auto-trigger benchmarking when operational constraints/Pareto objectives exist, compute multi-objective Pareto frontier (`ParetoEntry`), and persist `selection_report.json`.
- Update `ml/hpo.py` constraint violation evaluation to incorporate `benchmark_summary` when available.
