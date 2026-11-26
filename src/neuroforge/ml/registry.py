"""Phase 1 baseline estimator registry."""

from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from neuroforge.domain.config import SUPPORTED_MODEL_FAMILIES
from neuroforge.domain.errors import TrainingError


def build_estimator(
    model_family: str,
    *,
    seed: int,
    n_jobs: int,
    categorical_feature_indices: list[int] | None = None,
) -> BaseEstimator:
    """Instantiate an unfitted scikit-learn classifier for a supported Phase 1 model family."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TrainingError(f"seed must be an integer; got {type(seed).__name__}.")
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs < 1:
        raise TrainingError(f"n_jobs must be an integer >= 1; got {n_jobs!r}.")

    if model_family == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=seed)

    if model_family == "random_forest":
        return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=n_jobs)

    if model_family == "hist_gradient_boosting":
        cat_features = list(categorical_feature_indices) if categorical_feature_indices else None
        return HistGradientBoostingClassifier(
            random_state=seed,
            categorical_features=cat_features,
        )

    raise TrainingError(
        f"Unsupported model family '{model_family}'. "
        f"Supported families: {', '.join(SUPPORTED_MODEL_FAMILIES)}."
    )
