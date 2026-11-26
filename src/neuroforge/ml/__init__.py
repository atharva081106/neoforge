"""Model preprocessing, estimator registry, training execution, and Optuna HPO."""

from neuroforge.ml.hpo import (
    DEFAULT_SEARCH_SPACES,
    HpoSearchResult,
    ModelHpoSummary,
    compute_optuna_constraint_violations,
    resolve_search_space,
    run_optuna_search,
)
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
    "build_estimator",
    "build_preprocessor",
    "compute_optuna_constraint_violations",
    "predict_positive_probabilities",
    "resolve_search_space",
    "run_optuna_search",
    "train_baseline_model",
    "validate_model_params",
]
