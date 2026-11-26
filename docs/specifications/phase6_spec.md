# NeuroForge — Phase 6 Specification: Model Optimization and Benchmarking

**Status:** Active Phase 6 Specification  
**Applies Decisions:** `D-001` through `D-025`

## 1. Benchmark Protocol (`BenchmarkProtocolConfig`)

All measurements run on the intended inference path (`pipeline.predict_proba` or `preprocessor.transform` + `ort.InferenceSession.run`) with explicit protocol metadata:
- `batch_size: int = 1` (single-row interactive latency default per `PROJECT_MASTER_SPEC.md` §12, configurable)
- `warmup_runs: int = 20` (discarded before timing)
- `measurement_runs: int = 100` (timed via `time.perf_counter_ns()`)
- `thread_count: int = 1` (enforced via `threadpoolctl` / ORT `SessionOptions.intra_op_num_threads`)
- Distinguishes: `cold_start_ms` (SHA-256-verified artifact load + first single-batch inference), `warm_mean_ms`, `warm_p50_ms`, `warm_p95_ms`, `warm_p99_ms`, `throughput_rows_per_sec`, `serialized_model_size_mb`, `peak_tracemalloc_mb`, `process_rss_mb`, hardware CPU/RAM/OS context.

## 2. Supported Optimizations & Acceptance Policy

- `baseline_joblib`: Reference unoptimized SHA-256-verified pipeline artifact.
- `joblib_zlib`: `joblib.dump(..., compress=("zlib", 3))` with SHA-256 verification and parity check.
- `onnx_runtime`: Fitted estimator exported via `skl2onnx` (`zipmap=False`) + `preprocessor.joblib` executed via `onnxruntime.InferenceSession` (`ORT_ENABLE_ALL`) with strict validation probability parity check (`max_abs_prob_diff <= 1e-4`).
- `onnx_dynamic_quantization`: Evaluated explicitly; reported honestly as `UNSUPPORTED` when graph lacks `MatMul`/`Conv` nodes (standard for `LinearClassifier`/`TreeEnsembleClassifier`).

**Acceptance rule:** An optimization candidate is accepted ONLY if:
1. Artifact/export succeeded without error;
2. Numerical parity holds (`max_abs_prob_diff <= max_prob_diff_tolerance`, default `1e-4`) and validation primary metric does not degrade beyond `max_quality_drop` (default `0.005`) and all predictive constraints still pass;
3. Either `warm_p95_ms < baseline_p95_ms` OR `serialized_model_size_mb < baseline_size_mb` without degrading the other beyond `max_regression_ratio` (default `1.25`).

## 3. Protection of Test Data (`D-017`)

Parity and quality checks for optimization acceptance run strictly on validation split `(X_val, y_val)`.
