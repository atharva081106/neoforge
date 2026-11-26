"""Model-specific tabular preprocessing pipelines (D-015)."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from neuroforge.domain.config import SUPPORTED_MODEL_FAMILIES
from neuroforge.domain.errors import TrainingError

HGB_MAX_CATEGORIES = 254  # Reserve 1 of HistGradientBoosting's 255 bins for missing values.
LR_OHE_MAX_CATEGORIES = 50


def _cast_numeric_to_float64(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Cast numeric and boolean features to float64 with missing entries as np.nan."""
    frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    return frame.to_numpy(dtype="float64", na_value=np.nan)


def _normalize_categorical_to_object(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Normalize categorical features to uniform string objects and np.nan for missingness."""
    frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    result = np.empty(frame.shape, dtype=object)
    for col_idx in range(frame.shape[1]):
        series = frame.iloc[:, col_idx]
        missing_mask = series.isna().to_numpy()
        as_strings = series.astype(object).astype(str).to_numpy(dtype=object)
        result[:, col_idx] = np.where(missing_mask, np.nan, as_strings)
    return result


@dataclass(frozen=True)
class PreprocessorSpec:
    """Compiled preprocessing transformer and column metadata derived from X_train."""

    transformer: ColumnTransformer
    numeric_columns: list[str]
    categorical_columns: list[str]
    boolean_columns: list[str]
    categorical_output_indices: list[int]


def _classify_feature_columns(
    X_train: pd.DataFrame,
) -> tuple[list[str], list[str], list[str]]:
    """Classify training DataFrame columns into numeric, boolean, and categorical lists."""
    numeric_columns: list[str] = []
    boolean_columns: list[str] = []
    categorical_columns: list[str] = []

    for col in X_train.columns:
        col_name = str(col)
        dtype = X_train[col].dtype

        if (
            pd.api.types.is_datetime64_any_dtype(dtype)
            or pd.api.types.is_timedelta64_dtype(dtype)
            or isinstance(dtype, (pd.PeriodDtype, pd.IntervalDtype))
            or pd.api.types.is_complex_dtype(dtype)
        ):
            raise TrainingError(
                f"Unsupported feature dtype '{dtype}' for column '{col_name}'. "
                "Phase 1 tabular preprocessing supports numeric, boolean, and categorical "
                "features only."
            )

        if pd.api.types.is_bool_dtype(dtype):
            boolean_columns.append(col_name)
        elif pd.api.types.is_numeric_dtype(dtype):
            numeric_columns.append(col_name)
        elif (
            isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(dtype)
            or pd.api.types.is_object_dtype(dtype)
        ):
            categorical_columns.append(col_name)
        else:
            raise TrainingError(
                f"Unsupported feature dtype '{dtype}' for column '{col_name}'. "
                "Phase 1 tabular preprocessing supports numeric, boolean, and categorical "
                "features only."
            )

    return numeric_columns, boolean_columns, categorical_columns


def _has_extension_dtype(frame: pd.DataFrame, columns: list[str]) -> bool:
    return any(pd.api.types.is_extension_array_dtype(frame[col].dtype) for col in columns)


def build_preprocessor(model_family: str, X_train: pd.DataFrame) -> PreprocessorSpec:
    """Build an unfitted model-specific ColumnTransformer inspecting only X_train dtypes."""
    if model_family not in SUPPORTED_MODEL_FAMILIES:
        raise TrainingError(
            f"Unsupported model family '{model_family}'. "
            f"Supported families: {', '.join(SUPPORTED_MODEL_FAMILIES)}."
        )
    if not isinstance(X_train, pd.DataFrame):
        raise TrainingError(f"X_train must be a pandas DataFrame; got {type(X_train).__name__}.")
    if X_train.shape[1] == 0:
        raise TrainingError("X_train must contain at least one feature column.")
    if X_train.columns.has_duplicates:
        raise TrainingError("X_train contains duplicate column names.")
    if any(not isinstance(col, str) for col in X_train.columns):
        raise TrainingError("All feature column names in X_train must be strings.")

    all_missing_cols = [col for col in X_train.columns if bool(X_train[col].isna().all())]
    if all_missing_cols:
        raise TrainingError(
            f"Feature column(s) {all_missing_cols} contain only missing values in X_train; "
            "NeuroForge refuses to silently drop columns during preprocessing."
        )

    numeric_columns, boolean_columns, categorical_columns = _classify_feature_columns(X_train)
    numeric_and_bool_columns = numeric_columns + boolean_columns

    transformers: list[tuple[str, Any, list[str]]] = []
    categorical_output_indices: list[int] = []

    if model_family == "logistic_regression":
        if numeric_and_bool_columns:
            numeric_pipeline = Pipeline(
                steps=[
                    ("to_float", FunctionTransformer(_cast_numeric_to_float64)),
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )
            transformers.append(("numeric", numeric_pipeline, numeric_and_bool_columns))

        if categorical_columns:
            categorical_pipeline = Pipeline(
                steps=[
                    ("normalize", FunctionTransformer(_normalize_categorical_to_object)),
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "encoder",
                        OneHotEncoder(
                            max_categories=LR_OHE_MAX_CATEGORIES,
                            handle_unknown="infrequent_if_exist",
                            sparse_output=False,
                        ),
                    ),
                ]
            )
            transformers.append(("categorical", categorical_pipeline, categorical_columns))

    elif model_family == "random_forest":
        if numeric_and_bool_columns:
            numeric_pipeline = Pipeline(
                steps=[
                    ("to_float", FunctionTransformer(_cast_numeric_to_float64)),
                    ("imputer", SimpleImputer(strategy="median")),
                ]
            )
            transformers.append(("numeric", numeric_pipeline, numeric_and_bool_columns))

        if categorical_columns:
            categorical_pipeline = Pipeline(
                steps=[
                    ("normalize", FunctionTransformer(_normalize_categorical_to_object)),
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "encoder",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value",
                            unknown_value=-1,
                            encoded_missing_value=-2,
                        ),
                    ),
                ]
            )
            transformers.append(("categorical", categorical_pipeline, categorical_columns))

    elif model_family == "hist_gradient_boosting":
        if numeric_columns:
            if _has_extension_dtype(X_train, numeric_columns):
                # Extension numeric dtypes (e.g., Int64 with pd.NA) must cast to float64/np.nan.
                numeric_step: Any = FunctionTransformer(_cast_numeric_to_float64)
            else:
                numeric_step = "passthrough"
            transformers.append(("numeric", numeric_step, numeric_columns))

        if boolean_columns:
            transformers.append(
                ("boolean", FunctionTransformer(_cast_numeric_to_float64), boolean_columns)
            )

        if categorical_columns:
            categorical_pipeline = Pipeline(
                steps=[
                    ("normalize", FunctionTransformer(_normalize_categorical_to_object)),
                    (
                        "encoder",
                        OrdinalEncoder(
                            max_categories=HGB_MAX_CATEGORIES,
                            handle_unknown="use_encoded_value",
                            unknown_value=-1,
                            # Preserve missing values as np.nan so HGB routes them to its native
                            # missing bin without exceeding max_bins=255 on 254-category columns.
                            encoded_missing_value=np.nan,
                        ),
                    ),
                ]
            )
            transformers.append(("categorical", categorical_pipeline, categorical_columns))
            offset = len(numeric_columns) + len(boolean_columns)
            categorical_output_indices = list(range(offset, offset + len(categorical_columns)))

    column_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
    )

    return PreprocessorSpec(
        transformer=column_transformer,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        boolean_columns=boolean_columns,
        categorical_output_indices=categorical_output_indices,
    )
