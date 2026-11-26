"""Deterministic serial baseline training and probability prediction."""

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from neuroforge.domain.config import SUPPORTED_MODEL_FAMILIES
from neuroforge.domain.errors import TrainingError
from neuroforge.ml.preprocessing import build_preprocessor
from neuroforge.ml.registry import build_estimator


@dataclass(frozen=True)
class TrainedModelResult:
    """Result of training a single baseline pipeline on X_train/y_train."""

    pipeline: Pipeline
    model_family: str
    resolved_params: dict[str, Any]
    duration_seconds: float
    preprocessing_summary: dict[str, Any] = field(default_factory=dict)


def _is_bool_like(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def _to_json_safe(value: Any) -> Any:
    """Convert estimator hyperparameters recursively into JSON-serializable primitives."""
    if value is None:
        return None
    if _is_bool_like(value):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        float_val = float(value)
        return float_val if math.isfinite(float_val) else str(value)
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray):
        return [_to_json_safe(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [_to_json_safe(item) for item in value]
    return str(value)


def _prepare_training_target(y_train: pd.Series, expected_rows: int) -> np.ndarray:
    """Validate binary training target series and return a positional numpy array."""
    if not isinstance(y_train, pd.Series):
        raise TrainingError(f"y_train must be a pandas Series; got {type(y_train).__name__}.")
    if len(y_train) != expected_rows:
        raise TrainingError(
            f"Length mismatch: X_train has {expected_rows} rows, y_train has {len(y_train)}."
        )
    if len(y_train) == 0:
        raise TrainingError("y_train must not be empty.")
    if y_train.isna().any():
        raise TrainingError("y_train must not contain missing values.")

    unique_count = int(y_train.nunique(dropna=True))
    if unique_count != 2:
        raise TrainingError(
            f"y_train must contain exactly 2 target classes for binary classification; "
            f"got {unique_count}."
        )

    if pd.api.types.is_bool_dtype(y_train.dtype):
        return y_train.astype(bool).to_numpy()
    if pd.api.types.is_extension_array_dtype(y_train.dtype):
        if pd.api.types.is_integer_dtype(y_train.dtype):
            return y_train.astype("int64").to_numpy()
        if pd.api.types.is_float_dtype(y_train.dtype):
            return y_train.astype("float64").to_numpy()
        return y_train.astype(object).to_numpy()
    return y_train.to_numpy()


def train_baseline_model(
    model_family: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    seed: int,
    n_jobs: int,
    model_params: Mapping[str, Any] | None = None,
) -> TrainedModelResult:
    """Build model-specific pipeline and fit strictly on (X_train, y_train)."""
    if model_family not in SUPPORTED_MODEL_FAMILIES:
        raise TrainingError(
            f"Unsupported model family '{model_family}'. "
            f"Supported families: {', '.join(SUPPORTED_MODEL_FAMILIES)}."
        )
    if not isinstance(X_train, pd.DataFrame):
        raise TrainingError(f"X_train must be a pandas DataFrame; got {type(X_train).__name__}.")
    if len(X_train) == 0:
        raise TrainingError("X_train must contain at least one row.")

    try:
        y_values = _prepare_training_target(y_train, expected_rows=len(X_train))
        spec = build_preprocessor(model_family, X_train)
        estimator = build_estimator(
            model_family,
            seed=seed,
            n_jobs=n_jobs,
            categorical_feature_indices=spec.categorical_output_indices,
            model_params=model_params,
        )
        pipeline = Pipeline(steps=[("preprocessor", spec.transformer), ("model", estimator)])

        start_time = time.perf_counter()
        with threadpool_limits(limits=n_jobs):
            pipeline.fit(X_train, y_values)
        duration_seconds = max(0.0, time.perf_counter() - start_time)

        raw_params = estimator.get_params(deep=False)
        resolved_params = {str(key): _to_json_safe(val) for key, val in raw_params.items()}
        preprocessing_summary = {
            "model_family": model_family,
            "numeric_columns": list(spec.numeric_columns),
            "boolean_columns": list(spec.boolean_columns),
            "categorical_columns": list(spec.categorical_columns),
            "categorical_output_indices": list(spec.categorical_output_indices),
            "transformers": [name for name, _, _ in spec.transformer.transformers],
        }

        return TrainedModelResult(
            pipeline=pipeline,
            model_family=model_family,
            resolved_params=resolved_params,
            duration_seconds=duration_seconds,
            preprocessing_summary=preprocessing_summary,
        )
    except TrainingError:
        raise
    except Exception as exc:
        raise TrainingError(f"Failed to train baseline model '{model_family}': {exc}") from exc


def predict_positive_probabilities(
    pipeline: Pipeline,
    X: pd.DataFrame,
    *,
    positive_label: int = 1,
) -> list[float]:
    """Predict positive-class probabilities from a fitted sklearn Pipeline."""
    if not isinstance(X, pd.DataFrame):
        raise TrainingError(f"X must be a pandas DataFrame; got {type(X).__name__}.")
    if len(X) == 0:
        raise TrainingError("X must contain at least one row for prediction.")
    if not hasattr(pipeline, "predict_proba") or not hasattr(pipeline, "classes_"):
        raise TrainingError("Fitted pipeline must expose predict_proba() and classes_.")

    classes = list(pipeline.classes_)
    matching_indices = [
        idx
        for idx, cls in enumerate(classes)
        if cls == positive_label and _is_bool_like(cls) == _is_bool_like(positive_label)
    ]
    if not matching_indices:
        raise TrainingError(
            f"Positive label {positive_label!r} not found in fitted pipeline classes {classes!r}."
        )
    positive_col_idx = matching_indices[0]

    try:
        proba_matrix = np.asarray(pipeline.predict_proba(X), dtype=float)
    except Exception as exc:
        raise TrainingError(f"Failed to predict probabilities: {exc}") from exc

    if proba_matrix.ndim != 2 or positive_col_idx >= proba_matrix.shape[1]:
        raise TrainingError(
            f"Unexpected predict_proba shape {proba_matrix.shape!r} for positive index "
            f"{positive_col_idx}."
        )

    probabilities: list[float] = []
    for idx, raw_prob in enumerate(proba_matrix[:, positive_col_idx]):
        prob = float(raw_prob)
        if not math.isfinite(prob):
            raise TrainingError(f"Non-finite probability predicted at row {idx}: {prob!r}.")
        # Clamp tiny IEEE-754 boundary rounding noise without hiding genuine range bugs.
        if -1e-12 <= prob < 0.0:
            prob = 0.0
        elif 1.0 < prob <= 1.0 + 1e-12:
            prob = 1.0
        elif not (0.0 <= prob <= 1.0):
            raise TrainingError(f"Predicted probability out of [0.0, 1.0] at row {idx}: {prob!r}.")
        probabilities.append(prob)

    return probabilities
