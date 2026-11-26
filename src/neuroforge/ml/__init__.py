"""Preprocessing, estimator registry, training, Optuna HPO, diagnostics, and optimization."""

from neuroforge.ml.benchmark import benchmark_joblib_pipeline, benchmark_onnx_bundle
from neuroforge.ml.diagnostics import build_validation_diagnostics, tune_validation_threshold
from neuroforge.ml.hpo import (
    DEFAULT_SEARCH_SPACES,
    HpoSearchResult,
    ModelHpoSummary,
    compute_optuna_constraint_violations,
    resolve_search_space,
    run_optuna_search,
)
from neuroforge.ml.inference import (
    export_deployment_package,
    predict_with_bundle_dir,
    predict_with_registered_model,
    validate_inference_records,
)
from neuroforge.ml.optimizer import optimize_and_benchmark_experiment
from neuroforge.ml.preprocessing import PreprocessorSpec, build_preprocessor
from neuroforge.ml.registry import build_estimator, validate_model_params
from neuroforge.ml.trainer import (
    TrainedModelResult,
    predict_positive_probabilities,
    train_baseline_model,
)

__all__ = [
    "DEFAULT_SEARCH_SPACES",
    "HpoSearchResult",
    "ModelHpoSummary",
    "PreprocessorSpec",
    "TrainedModelResult",
    "benchmark_joblib_pipeline",
    "benchmark_onnx_bundle",
    "build_estimator",
    "build_preprocessor",
    "build_validation_diagnostics",
    "compute_optuna_constraint_violations",
    "export_deployment_package",
    "optimize_and_benchmark_experiment",
    "predict_positive_probabilities",
    "predict_with_bundle_dir",
    "predict_with_registered_model",
    "resolve_search_space",
    "run_optuna_search",
    "train_baseline_model",
    "tune_validation_threshold",
    "validate_inference_records",
    "validate_model_params",
]
