"""Validated baseline and tuned estimator registry."""

import math
from collections.abc import Mapping
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from neuroforge.domain.config import SAFE_SEARCH_BOUNDS, SUPPORTED_MODEL_FAMILIES
from neuroforge.domain.errors import TrainingError


def validate_model_params(
    model_family: str,
    model_params: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Validate optional hyperparameters against SAFE_SEARCH_BOUNDS for model_family."""
    if model_family not in SUPPORTED_MODEL_FAMILIES:
        raise TrainingError(
            f"Unsupported model family '{model_family}'. "
            f"Supported families: {', '.join(SUPPORTED_MODEL_FAMILIES)}."
        )
    if model_params is None:
        return {}
    if not isinstance(model_params, Mapping):
        raise TrainingError(f"model_params must be a mapping; got {type(model_params).__name__}.")

    rules = SAFE_SEARCH_BOUNDS[model_family]
    validated: dict[str, Any] = {}
    for raw_key, value in model_params.items():
        key = str(raw_key)
        if key not in rules:
            raise TrainingError(
                f"Parameter '{key}' is not allowlisted for model '{model_family}'. "
                f"Allowed: {', '.join(sorted(rules))}."
            )
        rule = rules[key]
        expected_type = rule["type"]
        if expected_type == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                raise TrainingError(f"Parameter '{model_family}.{key}' must be an int.")
            if not (rule["min"] <= value <= rule["max"]):
                raise TrainingError(
                    f"Parameter '{model_family}.{key}'={value} outside "
                    f"[{rule['min']}, {rule['max']}]."
                )
            validated[key] = int(value)
        elif expected_type == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TrainingError(f"Parameter '{model_family}.{key}' must be a float.")
            fval = float(value)
            if not math.isfinite(fval) or not (rule["min"] <= fval <= rule["max"]):
                raise TrainingError(
                    f"Parameter '{model_family}.{key}'={fval} outside "
                    f"[{rule['min']}, {rule['max']}]."
                )
            validated[key] = fval
        else:
            choices = rule["choices"]
            if value not in choices or (
                isinstance(value, bool) and not any(isinstance(c, bool) for c in choices)
            ):
                raise TrainingError(
                    f"Parameter '{model_family}.{key}'={value!r} not in allowed {list(choices)!r}."
                )
            validated[key] = value
    return validated


def build_estimator(
    model_family: str,
    *,
    seed: int,
    n_jobs: int,
    categorical_feature_indices: list[int] | None = None,
    model_params: Mapping[str, Any] | None = None,
) -> BaseEstimator:
    """Instantiate an unfitted scikit-learn classifier with validated parameters."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TrainingError(f"seed must be an integer; got {type(seed).__name__}.")
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs < 1:
        raise TrainingError(f"n_jobs must be an integer >= 1; got {n_jobs!r}.")

    validated_params = validate_model_params(model_family, model_params)

    if model_family == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=seed, **validated_params)

    if model_family == "random_forest":
        params = {"n_estimators": 100, **validated_params}
        return RandomForestClassifier(random_state=seed, n_jobs=n_jobs, **params)

    if model_family == "hist_gradient_boosting":
        cat_features = list(categorical_feature_indices) if categorical_feature_indices else None
        return HistGradientBoostingClassifier(
            random_state=seed,
            categorical_features=cat_features,
            **validated_params,
        )

    raise TrainingError(
        f"Unsupported model family '{model_family}'. "
        f"Supported families: {', '.join(SUPPORTED_MODEL_FAMILIES)}."
    )
