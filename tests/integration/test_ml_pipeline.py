"""Integration tests for model-specific preprocessing, registry, and baseline training."""

import json

import numpy as np
import pandas as pd
import pytest

from neuroforge.domain import SUPPORTED_MODEL_FAMILIES, TrainingError
from neuroforge.ml import (
    build_estimator,
    build_preprocessor,
    predict_positive_probabilities,
    train_baseline_model,
)


def _make_mixed_dataset(n_rows: int = 80, *, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    region = rng.choice(["north", "south", "east"], size=n_rows)
    tier = rng.choice(["basic", "pro", "enterprise"], size=n_rows)
    segment = rng.choice(["retail", "smb"], size=n_rows)
    score = rng.normal(loc=50.0, scale=10.0, size=n_rows)
    count = rng.integers(1, 20, size=n_rows)
    is_active = rng.choice([True, False], size=n_rows)
    nullable_flag = pd.Series(rng.choice([True, False], size=n_rows), dtype="boolean")
    nullable_count = pd.Series(rng.integers(0, 10, size=n_rows), dtype="Int64")

    # Inject diverse missing-value representations across columns.
    score[0] = np.nan
    score[15] = np.nan
    nullable_count.iloc[3] = pd.NA
    nullable_flag.iloc[4] = pd.NA
    region_obj = pd.Series(region, dtype="object")
    region_obj.iloc[2] = None
    region_obj.iloc[7] = np.nan
    tier_str = pd.Series(tier, dtype="string")
    tier_str.iloc[5] = pd.NA
    segment_cat = pd.Categorical(segment)

    signal = (
        0.08 * np.nan_to_num(score, nan=50.0)
        + 0.4 * is_active.astype(float)
        + 0.7 * (region == "north").astype(float)
        + rng.normal(0.0, 0.3, size=n_rows)
    )
    y = pd.Series((signal > np.median(signal)).astype(int), name="target")

    X = pd.DataFrame(
        {
            "score": score,
            "count": count,
            "nullable_count": nullable_count,
            "is_active": is_active,
            "nullable_flag": nullable_flag,
            "region": region_obj,
            "tier": tier_str,
            "segment": segment_cat,
        }
    )
    return X, y


@pytest.mark.parametrize("model_family", SUPPORTED_MODEL_FAMILIES)
def test_all_baseline_models_train_and_predict_on_mixed_data(model_family: str) -> None:
    X, y = _make_mixed_dataset(n_rows=90, seed=7)
    X_train, y_train = X.iloc[:60].copy(), y.iloc[:60].copy()
    X_val = X.iloc[60:].copy()

    # Inject unseen categories and missing values into validation rows.
    X_val.iloc[0, X_val.columns.get_loc("region")] = "unseen_region"
    X_val.iloc[1, X_val.columns.get_loc("tier")] = "unseen_tier"
    X_val.iloc[2, X_val.columns.get_loc("segment")] = np.nan
    X_val.iloc[3, X_val.columns.get_loc("score")] = np.nan
    X_val.iloc[4, X_val.columns.get_loc("nullable_flag")] = pd.NA

    result = train_baseline_model(
        model_family,
        X_train,
        y_train,
        seed=42,
        n_jobs=2,
    )
    assert result.model_family == model_family
    assert result.duration_seconds >= 0.0
    # Hyperparameters must be strictly JSON-serializable.
    json.dumps(result.resolved_params, allow_nan=False)

    probs = predict_positive_probabilities(result.pipeline, X_val, positive_label=1)
    assert len(probs) == len(X_val)
    assert all(isinstance(p, float) and np.isfinite(p) and 0.0 <= p <= 1.0 for p in probs)

    # Same seed produces deterministic predictions.
    result_repeat = train_baseline_model(
        model_family,
        X_train,
        y_train,
        seed=42,
        n_jobs=2,
    )
    probs_repeat = predict_positive_probabilities(result_repeat.pipeline, X_val, positive_label=1)
    assert probs == pytest.approx(probs_repeat, abs=1e-12)


def test_hgb_records_exact_categorical_output_indices_and_preserves_nan() -> None:
    X = pd.DataFrame(
        {
            "num_a": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "flag": [True, False, True, False, True, False, True, False],
            "cat_a": ["x", None, "y", "x", "z", "y", "x", "z"],
            "num_b": [10, 20, 30, 40, 50, 60, 70, 80],
            "cat_b": pd.Series(["m", pd.NA, "n", "m", "n", "m", "n", "m"], dtype="string"),
        }
    )
    y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])

    spec = build_preprocessor("hist_gradient_boosting", X)
    assert spec.numeric_columns == ["num_a", "num_b"]
    assert spec.boolean_columns == ["flag"]
    assert spec.categorical_columns == ["cat_a", "cat_b"]
    # Output order: 2 numeric + 1 boolean -> categoricals start at index 3.
    assert spec.categorical_output_indices == [3, 4]
    assert spec.transformer.transformers[0][1] == "passthrough"

    transformed = spec.transformer.fit_transform(X)
    assert transformed.shape == (8, 5)
    assert np.isnan(transformed[1, 0])  # Native NaN preserved in numeric passthrough.
    assert np.isnan(
        transformed[1, 3]
    )  # Missing categorical preserved as np.nan for HGB native bin.

    result = train_baseline_model("hist_gradient_boosting", X, y, seed=42, n_jobs=1)
    model = result.pipeline.named_steps["model"]
    assert list(model.is_categorical_) == [False, False, False, True, True]


@pytest.mark.parametrize("model_family", SUPPORTED_MODEL_FAMILIES)
def test_all_numeric_edge_case(model_family: str) -> None:
    rng = np.random.default_rng(123)
    X = pd.DataFrame(
        {
            "f1": rng.normal(size=50),
            "f2": rng.uniform(0.0, 10.0, size=50),
            "flag": rng.choice([True, False], size=50),
        }
    )
    X.iloc[0, 0] = np.nan
    y = pd.Series((X["f1"].fillna(0.0) + X["flag"].astype(float) > 0.5).astype(int))

    spec = build_preprocessor(model_family, X)
    assert spec.categorical_columns == []
    assert spec.categorical_output_indices == []

    result = train_baseline_model(model_family, X.iloc[:35], y.iloc[:35], seed=42, n_jobs=1)
    probs = predict_positive_probabilities(result.pipeline, X.iloc[35:])
    assert len(probs) == 15


@pytest.mark.parametrize("model_family", SUPPORTED_MODEL_FAMILIES)
def test_all_categorical_edge_case(model_family: str) -> None:
    rng = np.random.default_rng(456)
    X = pd.DataFrame(
        {
            "c1": pd.Series(rng.choice(["red", "green", "blue"], size=60), dtype="object"),
            "c2": pd.Series(rng.choice(["small", "large"], size=60), dtype="string"),
        }
    )
    X.iloc[1, 0] = None
    X.iloc[2, 1] = pd.NA
    y = pd.Series(
        ((X["c1"] == "red").fillna(False) | (X["c2"] == "large").fillna(False)).astype(int)
    )

    spec = build_preprocessor(model_family, X)
    assert spec.numeric_columns == []
    assert spec.boolean_columns == []
    if model_family == "hist_gradient_boosting":
        assert spec.categorical_output_indices == [0, 1]

    result = train_baseline_model(model_family, X.iloc[:40], y.iloc[:40], seed=42, n_jobs=1)
    X_test = X.iloc[40:].copy()
    X_test.iloc[0, 0] = "purple_unseen"
    probs = predict_positive_probabilities(result.pipeline, X_test)
    assert len(probs) == 20


@pytest.mark.parametrize("model_family", SUPPORTED_MODEL_FAMILIES)
def test_all_boolean_edge_case(model_family: str) -> None:
    X = pd.DataFrame(
        {
            "b1": [True, False, True, False, True, False, True, False],
            "b2": pd.Series([True, True, pd.NA, False, False, True, False, True], dtype="boolean"),
        }
    )
    y = pd.Series([1, 0, 1, 0, 0, 1, 0, 1])

    result = train_baseline_model(model_family, X, y, seed=42, n_jobs=1)
    probs = predict_positive_probabilities(result.pipeline, X)
    assert len(probs) == 8


def test_high_cardinality_categoricals_are_bounded_cleanly() -> None:
    n_rows = 320
    cats = [f"cat_{i}" for i in range(300)] + [f"cat_{i % 10}" for i in range(20)]
    X = pd.DataFrame(
        {
            "num": np.linspace(0.0, 1.0, n_rows),
            "high_card": cats,
        }
    )
    y = pd.Series([i % 2 for i in range(n_rows)])

    lr_result = train_baseline_model("logistic_regression", X, y, seed=42, n_jobs=1)
    lr_ohe = (
        lr_result.pipeline.named_steps["preprocessor"]
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )
    assert lr_ohe.transform(np.array([["cat_0"]], dtype=object)).shape[1] == 50

    hgb_result = train_baseline_model("hist_gradient_boosting", X, y, seed=42, n_jobs=1)
    probs = predict_positive_probabilities(hgb_result.pipeline, X.iloc[:10])
    assert len(probs) == 10


def test_hgb_high_cardinality_with_missing_and_unseen_values_succeeds() -> None:
    # Regression test for MAJOR-1: >= 254 distinct categories PLUS missing values in X_train
    # and unseen categories at inference time must not exceed HGB max_bins=255.
    n_rows = 320
    cats = pd.Series(
        [f"cat_{i}" for i in range(280)] + [None, np.nan] + [f"cat_{i}" for i in range(38)],
        dtype=object,
    )
    X_train = pd.DataFrame({"num": np.linspace(0.0, 1.0, n_rows), "high_card": cats})
    y_train = pd.Series([i % 2 for i in range(n_rows)])

    result = train_baseline_model("hist_gradient_boosting", X_train, y_train, seed=42, n_jobs=1)
    X_val = pd.DataFrame(
        {"num": [0.1, np.nan, 0.9], "high_card": ["cat_0", np.nan, "brand_new_unseen"]}
    )
    probs = predict_positive_probabilities(result.pipeline, X_val)
    assert len(probs) == 3
    assert all(0.0 <= p <= 1.0 for p in probs)


@pytest.mark.parametrize("model_family", SUPPORTED_MODEL_FAMILIES)
def test_all_missing_feature_column_raises_training_error(model_family: str) -> None:
    X = pd.DataFrame({"valid": [1.0, 2.0, 3.0, 4.0], "all_nan": [np.nan, np.nan, np.nan, np.nan]})
    with pytest.raises(TrainingError, match="only missing values"):
        build_preprocessor(model_family, X)


def test_split_before_fit_isolation_excludes_validation_outliers() -> None:
    # X_train numeric values: [1, 2, NaN, 4, 5, 1, 2, 4, 5, 3]
    # Observed non-NaN values: [1, 2, 4, 5, 1, 2, 4, 5, 3] -> sorted [1,1,2,2,3,4,4,5,5], median=3.0
    # After imputing NaN -> 3.0, all 10 values have mean = 3.0.
    X_train = pd.DataFrame(
        {
            "x": [1.0, 2.0, np.nan, 4.0, 5.0, 1.0, 2.0, 4.0, 5.0, 3.0],
            "cat": ["a", "a", "a", "b", None, "a", "b", "a", "a", "b"],
        }
    )
    y_train = pd.Series([0, 0, 0, 1, 1, 0, 0, 1, 1, 0])

    # X_val has massive outliers and a dominant unseen category that MUST NOT leak into fit.
    X_val = pd.DataFrame(
        {
            "x": [1e9, -1e9, 1e12, 5e8, 9e9],
            "cat": ["extreme_val_only"] * 5,
        }
    )

    lr_result = train_baseline_model("logistic_regression", X_train, y_train, seed=42, n_jobs=1)
    lr_ct = lr_result.pipeline.named_steps["preprocessor"]
    lr_num_pipe = lr_ct.named_transformers_["numeric"]
    lr_cat_pipe = lr_ct.named_transformers_["categorical"]

    assert lr_num_pipe.named_steps["imputer"].statistics_ == pytest.approx([3.0])
    assert lr_num_pipe.named_steps["scaler"].mean_ == pytest.approx([3.0])
    assert list(lr_cat_pipe.named_steps["imputer"].statistics_) == ["a"]

    rf_result = train_baseline_model("random_forest", X_train, y_train, seed=42, n_jobs=1)
    rf_ct = rf_result.pipeline.named_steps["preprocessor"]
    assert rf_ct.named_transformers_["numeric"].named_steps["imputer"].statistics_ == pytest.approx(
        [3.0]
    )
    assert list(rf_ct.named_transformers_["categorical"].named_steps["imputer"].statistics_) == [
        "a"
    ]

    # Predicting on extreme X_val after fit must succeed and leave fitted stats untouched.
    _ = predict_positive_probabilities(lr_result.pipeline, X_val)
    _ = predict_positive_probabilities(rf_result.pipeline, X_val)
    assert lr_num_pipe.named_steps["imputer"].statistics_ == pytest.approx([3.0])
    assert lr_num_pipe.named_steps["scaler"].mean_ == pytest.approx([3.0])


def test_invalid_inputs_and_unsupported_types_raise_training_error() -> None:
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([0, 1, 0, 1])

    with pytest.raises(TrainingError, match="Unsupported model family"):
        build_preprocessor("xgboost", X)

    with pytest.raises(TrainingError, match="Unsupported model family"):
        build_estimator("xgboost", seed=42, n_jobs=1)

    with pytest.raises(TrainingError, match="Unsupported model family"):
        train_baseline_model("xgboost", X, y, seed=42, n_jobs=1)

    X_dt = pd.DataFrame({"ts": pd.to_datetime(["2024-01-01", "2024-01-02"])})
    with pytest.raises(TrainingError, match="Unsupported feature dtype"):
        build_preprocessor("logistic_regression", X_dt)

    X_td = pd.DataFrame({"td": pd.to_timedelta(["1 days", "2 days"])})
    with pytest.raises(TrainingError, match="Unsupported feature dtype"):
        build_preprocessor("random_forest", X_td)

    with pytest.raises(TrainingError, match="exactly 2 target classes"):
        train_baseline_model("logistic_regression", X, pd.Series([1, 1, 1, 1]), seed=42, n_jobs=1)

    with pytest.raises(TrainingError, match="missing values"):
        train_baseline_model(
            "logistic_regression", X, pd.Series([0.0, 1.0, np.nan, 0.0]), seed=42, n_jobs=1
        )

    trained = train_baseline_model("logistic_regression", X, y, seed=42, n_jobs=1)
    with pytest.raises(TrainingError, match="Positive label"):
        predict_positive_probabilities(trained.pipeline, X, positive_label=2)
    with pytest.raises(TrainingError, match="Positive label"):
        predict_positive_probabilities(trained.pipeline, X, positive_label=True)  # type: ignore[arg-type]
