"""Deterministic Phase 2 dataset profiling, data quality analysis, and leakage reporting."""

import math
import re
from typing import Any, Literal

import numpy as np
import pandas as pd

from neuroforge.data.loader import (
    LoadedDataset,
    _is_categorical_or_text_series,
    _looks_like_datetime_series,
)
from neuroforge.data.splitter import DatasetSplit
from neuroforge.domain.dataset_profile import (
    LEAKAGE_LIMITATIONS,
    CategoricalStats,
    ColumnProfile,
    DatasetProfileReport,
    FindingCategory,
    FindingSeverity,
    LeakageAssessment,
    NumericDistributionStats,
    QualityFinding,
    TargetAnalysis,
)
from neuroforge.domain.errors import DatasetValidationError

_HIGH_MISSINGNESS_THRESHOLD = 0.30
_HIGH_SKEWNESS_THRESHOLD = 2.0
_SEVERE_IMBALANCE_THRESHOLD = 0.10
_MODERATE_IMBALANCE_THRESHOLD = 0.25
_MIN_ROWS_FOR_IDENTIFIER = 20
_MIN_ROWS_FOR_EXACT_COPY = 20
_MIN_ROWS_FOR_CORRELATION = 5
_MIN_ROWS_FOR_CATEGORICAL_PURITY = 30
_MIN_MEAN_SUPPORT_PER_CATEGORY = 2.0
_CATEGORICAL_PURITY_THRESHOLD = 0.98
_TOP_CATEGORIES_LIMIT = 5
_MAX_CATEGORY_KEY_LEN = 64

_SUSPICIOUS_NAME_PATTERN = re.compile(
    r"(^|_)(leak|target|label|outcome|post|after|future|closed_at|churned_at)(_|$)"
)

_LEAKAGE_FINDING_CODES = frozenset(
    {
        "EXACT_TARGET_COPY",
        "CROSS_SPLIT_DUPLICATE_ROWS",
        "HIGH_FEATURE_TARGET_CORRELATION",
        "HIGH_CATEGORICAL_TARGET_PURITY",
        "SUSPICIOUS_COLUMN_NAME",
        "IDENTIFIER_LIKE_FEATURE",
        "DATETIME_LIKE_FEATURE",
        "UNOBSERVABLE_LEAKAGE_BLIND_SPOTS",
    }
)


def _validate_profiler_inputs(
    loaded: LoadedDataset,
    *,
    positive_class_label: str,
    high_cardinality_threshold: int,
    quasi_constant_threshold: float,
    suspicious_corr_threshold: float,
    split: DatasetSplit | None,
) -> str:
    """Validate profiler arguments and structural consistency before analysis."""
    if not isinstance(positive_class_label, str) or not positive_class_label.strip():
        raise DatasetValidationError("positive_class_label must be a non-empty string.")
    stripped_positive = positive_class_label.strip()

    if isinstance(high_cardinality_threshold, bool) or high_cardinality_threshold < 1:
        raise DatasetValidationError(
            "high_cardinality_threshold must be an integer >= 1; "
            f"got {high_cardinality_threshold!r}."
        )
    for name, value in (
        ("quasi_constant_threshold", quasi_constant_threshold),
        ("suspicious_corr_threshold", suspicious_corr_threshold),
    ):
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0 or value > 1.0:
            raise DatasetValidationError(f"{name} must be finite and in (0.0, 1.0]; got {value!r}.")

    num_rows = len(loaded.X)
    if num_rows == 0 or loaded.X.shape[1] == 0:
        raise DatasetValidationError(
            "Cannot profile an empty dataset or dataset with zero features."
        )
    if len(loaded.y_binary) != num_rows or len(loaded.y_raw) != num_rows:
        raise DatasetValidationError(
            "LoadedDataset features and target lengths do not match for profiling."
        )

    if split is not None:
        feature_cols = list(loaded.X.columns)
        if (
            list(split.X_train.columns) != feature_cols
            or list(split.X_val.columns) != feature_cols
            or list(split.X_test.columns) != feature_cols
        ):
            raise DatasetValidationError(
                "DatasetSplit feature columns do not match LoadedDataset.X columns."
            )
        if len(split.X_train) != len(split.y_train):
            raise DatasetValidationError(
                "DatasetSplit X_train and y_train row counts do not match."
            )

    return stripped_positive


def _safe_finite_float(value: float) -> float | None:
    """Return a standard Python float if finite, otherwise None."""
    as_float = float(value)
    return as_float if math.isfinite(as_float) else None


def _truncate_category_key(value: Any) -> str:
    """Truncate a categorical key representation to at most 64 characters."""
    text = str(value)
    if len(text) <= _MAX_CATEGORY_KEY_LEN:
        return text
    return f"{text[: _MAX_CATEGORY_KEY_LEN - 3]}..."


def _is_boolean_series(series: pd.Series, non_null: pd.Series) -> bool:
    """Return True for boolean dtypes or object columns holding only Python booleans."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return True
    if pd.api.types.is_object_dtype(series.dtype) and not non_null.empty:
        unique_values = non_null.unique()
        if len(unique_values) <= 2 and all(
            isinstance(item, (bool, np.bool_)) for item in unique_values
        ):
            return True
    return False


def _compute_numeric_stats(non_null: pd.Series) -> tuple[NumericDistributionStats, int]:
    """Compute distribution summary statistics for finite values of a numeric series."""
    count_non_null = int(len(non_null))
    raw_array = non_null.to_numpy(dtype="float64")
    finite_mask = np.isfinite(raw_array)
    non_finite_count = int(count_non_null - int(finite_mask.sum()))
    finite_array = raw_array[finite_mask]

    if len(finite_array) == 0:
        return NumericDistributionStats(count_non_null=count_non_null), non_finite_count

    finite_series = pd.Series(finite_array, dtype="float64")
    q25_raw, median_raw, q75_raw = np.quantile(finite_array, [0.25, 0.5, 0.75])

    mean_val = _safe_finite_float(float(finite_array.mean()))
    std_val = (
        _safe_finite_float(float(finite_series.std(ddof=1))) if len(finite_array) >= 2 else None
    )
    min_val = _safe_finite_float(float(finite_array.min()))
    q25_val = _safe_finite_float(float(q25_raw))
    median_val = _safe_finite_float(float(median_raw))
    q75_val = _safe_finite_float(float(q75_raw))
    max_val = _safe_finite_float(float(finite_array.max()))

    skew_val: float | None = None
    if len(finite_array) >= 3 and std_val is not None and std_val > 0.0:
        skew_val = _safe_finite_float(float(finite_series.skew()))

    outlier_iqr_count = 0
    if q25_val is not None and q75_val is not None:
        iqr = q75_val - q25_val
        if math.isfinite(iqr):
            lower_fence = q25_val - 1.5 * iqr
            upper_fence = q75_val + 1.5 * iqr
            outlier_iqr_count = int(
                ((finite_array < lower_fence) | (finite_array > upper_fence)).sum()
            )

    stats = NumericDistributionStats(
        count_non_null=count_non_null,
        mean=mean_val,
        std=std_val,
        min=min_val,
        q25=q25_val,
        median=median_val,
        q75=q75_val,
        max=max_val,
        skewness=skew_val,
        outlier_iqr_count=outlier_iqr_count,
    )
    return stats, non_finite_count


def _compute_categorical_stats(
    non_null: pd.Series,
    *,
    unique_count: int,
    high_cardinality_threshold: int,
    suppress_top_frequencies: bool,
) -> CategoricalStats:
    """Compute aggregate cardinality and truncated top-k frequency distribution."""
    count_non_null = int(len(non_null))
    high_cardinality = unique_count > high_cardinality_threshold

    if suppress_top_frequencies or count_non_null == 0:
        return CategoricalStats(
            count_non_null=count_non_null,
            high_cardinality=high_cardinality,
            top_frequencies={},
        )

    counts = non_null.value_counts(dropna=True)
    # Sort deterministically on ties so repeated runs always emit identical JSON.
    sorted_items = sorted(
        ((str(key), int(cnt)) for key, cnt in counts.items()),
        key=lambda item: (-item[1], item[0]),
    )[:_TOP_CATEGORIES_LIMIT]

    top_frequencies: dict[str, int] = {}
    for raw_key, cnt in sorted_items:
        truncated_key = _truncate_category_key(raw_key)
        top_frequencies[truncated_key] = top_frequencies.get(truncated_key, 0) + cnt

    return CategoricalStats(
        count_non_null=count_non_null,
        high_cardinality=high_cardinality,
        top_frequencies=top_frequencies,
    )


def _profile_single_column(
    col_name: str,
    series: pd.Series,
    *,
    high_cardinality_threshold: int,
    quasi_constant_threshold: float,
) -> tuple[ColumnProfile, list[QualityFinding]]:
    """Profile one feature column and emit per-column quality/heuristic findings."""
    findings: list[QualityFinding] = []
    total_rows = int(len(series))
    missing_count = int(series.isna().sum())
    missing_ratio = missing_count / total_rows
    non_null = series.dropna()
    count_non_null = int(len(non_null))

    is_all_missing = count_non_null == 0
    if is_all_missing:
        profile = ColumnProfile(
            name=col_name,
            inferred_role="all_missing",
            dtype=str(series.dtype),
            missing_count=missing_count,
            missing_ratio=missing_ratio,
            unique_count=0,
            unique_ratio=0.0,
            is_constant=False,
            is_quasi_constant=False,
            top_frequency_ratio=None,
            numeric_stats=None,
            categorical_stats=None,
        )
        findings.append(
            QualityFinding(
                code="ALL_MISSING_COLUMN",
                category=FindingCategory.VERIFIED_ISSUE,
                severity=FindingSeverity.ERROR,
                column=col_name,
                message=(
                    f"Feature '{col_name}' is 100% missing ({missing_count}/{total_rows} rows)."
                ),
                evidence={
                    "missing_count": missing_count,
                    "total_rows": total_rows,
                    "missing_ratio": 1.0,
                },
                recommendation=(
                    f"Drop 100%-missing feature '{col_name}' or fix upstream extraction."
                ),
            )
        )
        return profile, findings

    unique_count = int(non_null.nunique(dropna=True))
    unique_ratio = unique_count / count_non_null
    value_counts = non_null.value_counts(dropna=True)
    top_count = int(value_counts.iloc[0])
    top_frequency_ratio = top_count / count_non_null

    is_constant = unique_count == 1
    is_quasi_constant = not is_constant and top_frequency_ratio >= quasi_constant_threshold
    is_bool = _is_boolean_series(series, non_null)
    is_numeric = not is_bool and pd.api.types.is_numeric_dtype(series.dtype)
    is_datetime_like = not is_constant and _looks_like_datetime_series(series)
    is_identifier_like = (
        not is_constant
        and not is_bool
        and not is_datetime_like
        and not pd.api.types.is_float_dtype(series.dtype)
        and unique_count == count_non_null >= _MIN_ROWS_FOR_IDENTIFIER
    )

    inferred_role: Literal[
        "numeric",
        "boolean",
        "categorical",
        "datetime_like",
        "constant",
        "all_missing",
        "identifier_like",
    ]
    if is_constant:
        inferred_role = "constant"
    elif is_datetime_like:
        inferred_role = "datetime_like"
    elif is_bool:
        inferred_role = "boolean"
    elif is_identifier_like:
        inferred_role = "identifier_like"
    elif is_numeric:
        inferred_role = "numeric"
    else:
        inferred_role = "categorical"

    numeric_stats: NumericDistributionStats | None = None
    categorical_stats: CategoricalStats | None = None

    if is_numeric:
        numeric_stats, non_finite_count = _compute_numeric_stats(non_null)
        if non_finite_count > 0:
            findings.append(
                QualityFinding(
                    code="NON_FINITE_NUMERIC_VALUES",
                    category=FindingCategory.VERIFIED_ISSUE,
                    severity=FindingSeverity.ERROR,
                    column=col_name,
                    message=(
                        f"Numeric feature '{col_name}' contains {non_finite_count} non-finite "
                        "(inf/-inf) value(s)."
                    ),
                    evidence={
                        "non_finite_count": non_finite_count,
                        "count_non_null": count_non_null,
                    },
                    recommendation=(
                        f"Replace or bound infinite values in feature '{col_name}' "
                        "prior to modeling."
                    ),
                )
            )
    elif not is_datetime_like:
        # Omit top_frequencies for identifier_like columns to avoid exposing sample IDs.
        categorical_stats = _compute_categorical_stats(
            non_null,
            unique_count=unique_count,
            high_cardinality_threshold=high_cardinality_threshold,
            suppress_top_frequencies=is_identifier_like,
        )

    if is_constant:
        findings.append(
            QualityFinding(
                code="CONSTANT_COLUMN",
                category=FindingCategory.VERIFIED_ISSUE,
                severity=FindingSeverity.WARNING,
                column=col_name,
                message=(
                    f"Feature '{col_name}' has a single unique non-null value across "
                    f"{count_non_null} rows and carries zero predictive variance."
                ),
                evidence={"unique_count": unique_count, "count_non_null": count_non_null},
                recommendation=f"Consider removing constant feature '{col_name}'.",
            )
        )
    elif is_quasi_constant:
        findings.append(
            QualityFinding(
                code="QUASI_CONSTANT_COLUMN",
                category=FindingCategory.STATISTICAL_WARNING,
                severity=FindingSeverity.WARNING,
                column=col_name,
                message=(
                    f"Feature '{col_name}' is quasi-constant: dominant value accounts for "
                    f"{top_frequency_ratio:.4f} of non-null rows "
                    f"(>= {quasi_constant_threshold:.2f})."
                ),
                evidence={
                    "top_frequency_ratio": round(top_frequency_ratio, 6),
                    "threshold": quasi_constant_threshold,
                },
                recommendation=(
                    f"Inspect quasi-constant feature '{col_name}' for near-zero variance utility."
                ),
            )
        )

    if missing_ratio >= _HIGH_MISSINGNESS_THRESHOLD:
        findings.append(
            QualityFinding(
                code="HIGH_MISSINGNESS",
                category=FindingCategory.STATISTICAL_WARNING,
                severity=FindingSeverity.WARNING,
                column=col_name,
                message=(
                    f"Feature '{col_name}' has high missingness: {missing_count}/{total_rows} "
                    f"rows missing ({missing_ratio:.2%})."
                ),
                evidence={
                    "missing_count": missing_count,
                    "total_rows": total_rows,
                    "missing_ratio": round(missing_ratio, 6),
                },
                recommendation=(
                    f"Review missing-data mechanism and imputation strategy for '{col_name}'."
                ),
            )
        )

    if (
        numeric_stats is not None
        and numeric_stats.skewness is not None
        and abs(numeric_stats.skewness) > _HIGH_SKEWNESS_THRESHOLD
    ):
        findings.append(
            QualityFinding(
                code="HIGH_SKEWNESS",
                category=FindingCategory.STATISTICAL_WARNING,
                severity=FindingSeverity.WARNING,
                column=col_name,
                message=(
                    f"Numeric feature '{col_name}' has high skewness "
                    f"({numeric_stats.skewness:.3f}, |skewness| > {_HIGH_SKEWNESS_THRESHOLD:.1f})."
                ),
                evidence={
                    "skewness": round(numeric_stats.skewness, 6),
                    "threshold": _HIGH_SKEWNESS_THRESHOLD,
                },
                recommendation=(
                    "Evaluate non-linear transforms or tree-based models for skewed feature "
                    f"'{col_name}'."
                ),
            )
        )

    if not is_bool and categorical_stats is not None and categorical_stats.high_cardinality:
        findings.append(
            QualityFinding(
                code="HIGH_CARDINALITY_FEATURE",
                category=FindingCategory.STATISTICAL_WARNING,
                severity=FindingSeverity.WARNING,
                column=col_name,
                message=(
                    f"Feature '{col_name}' has high cardinality ({unique_count} unique values "
                    f"> threshold {high_cardinality_threshold})."
                ),
                evidence={
                    "unique_count": unique_count,
                    "threshold": high_cardinality_threshold,
                },
                recommendation=(
                    f"Inspect high-cardinality feature '{col_name}' to avoid encoding blow-up or "
                    "memorization."
                ),
            )
        )

    if is_datetime_like:
        findings.append(
            QualityFinding(
                code="DATETIME_LIKE_FEATURE",
                category=FindingCategory.HEURISTIC_SUSPICION,
                severity=FindingSeverity.WARNING,
                column=col_name,
                message=(
                    f"Feature '{col_name}' appears to contain datetime values; check whether "
                    "temporal ordering invalidates random splitting (D-019)."
                ),
                evidence={"dtype": str(series.dtype), "unique_count": unique_count},
                recommendation=(
                    f"Verify whether datetime-like feature '{col_name}' indicates temporal data "
                    "requiring time-based splitting or explicit exclusion."
                ),
            )
        )

    if is_identifier_like:
        findings.append(
            QualityFinding(
                code="IDENTIFIER_LIKE_FEATURE",
                category=FindingCategory.HEURISTIC_SUSPICION,
                severity=FindingSeverity.WARNING,
                column=col_name,
                message=(
                    f"Feature '{col_name}' has unique values across all {count_non_null} non-null "
                    "rows and may be a row/entity identifier."
                ),
                evidence={
                    "unique_count": unique_count,
                    "count_non_null": count_non_null,
                    "dtype": str(series.dtype),
                },
                recommendation=(
                    f"Verify whether '{col_name}' is an identifier and exclude it from training "
                    "to prevent memorization or group leakage."
                ),
            )
        )

    profile = ColumnProfile(
        name=col_name,
        inferred_role=inferred_role,
        dtype=str(series.dtype),
        missing_count=missing_count,
        missing_ratio=missing_ratio,
        unique_count=unique_count,
        unique_ratio=unique_ratio,
        is_constant=is_constant,
        is_quasi_constant=is_quasi_constant,
        top_frequency_ratio=top_frequency_ratio,
        numeric_stats=numeric_stats,
        categorical_stats=categorical_stats,
    )
    return profile, findings


def _build_target_analysis(
    loaded: LoadedDataset,
    *,
    positive_class_label: str,
) -> tuple[TargetAnalysis, QualityFinding | None]:
    """Summarize target class balance and emit statistical imbalance warnings if needed."""
    target_column = str(loaded.y_raw.name) if loaded.y_raw.name is not None else "target"
    pos_mask = loaded.y_binary == 1
    neg_mask = loaded.y_binary == 0
    pos_count = int(pos_mask.sum())
    neg_count = int(neg_mask.sum())
    total_rows = int(len(loaded.y_binary))

    neg_label = "0"
    if bool(neg_mask.any()):
        candidate_neg = str(loaded.y_raw[neg_mask].iloc[0])
        neg_label = candidate_neg if candidate_neg != positive_class_label else "0"

    if neg_label == positive_class_label:
        raw_counts = {"0": neg_count, "1": pos_count}
    else:
        raw_counts = {neg_label: neg_count, positive_class_label: pos_count}
    class_counts = dict(sorted(raw_counts.items()))

    positive_ratio = pos_count / total_rows
    imbalance_ratio = min(pos_count, neg_count) / total_rows

    imbalance_severity: Literal["balanced", "moderate", "severe"]
    if imbalance_ratio < _SEVERE_IMBALANCE_THRESHOLD:
        imbalance_severity = "severe"
    elif imbalance_ratio < _MODERATE_IMBALANCE_THRESHOLD:
        imbalance_severity = "moderate"
    else:
        imbalance_severity = "balanced"

    analysis = TargetAnalysis(
        target_column=target_column,
        positive_class=positive_class_label,
        class_counts=class_counts,
        positive_ratio=positive_ratio,
        imbalance_ratio=imbalance_ratio,
        imbalance_severity=imbalance_severity,
    )

    finding: QualityFinding | None = None
    if imbalance_severity in {"severe", "moderate"}:
        code = (
            "SEVERE_CLASS_IMBALANCE"
            if imbalance_severity == "severe"
            else "MODERATE_CLASS_IMBALANCE"
        )
        finding = QualityFinding(
            code=code,
            category=FindingCategory.STATISTICAL_WARNING,
            severity=FindingSeverity.WARNING,
            column=target_column,
            message=(
                f"Target '{target_column}' exhibits {imbalance_severity} class imbalance: "
                f"minority class ratio is {imbalance_ratio:.4f} "
                f"(positive_ratio={positive_ratio:.4f})."
            ),
            evidence={
                "imbalance_severity": imbalance_severity,
                "imbalance_ratio": round(imbalance_ratio, 6),
                "positive_ratio": round(positive_ratio, 6),
                "class_counts": class_counts,
            },
            recommendation=(
                "Use PR-AUC, precision, recall, or threshold tuning on validation (never test) "
                "when evaluating imbalanced classification."
            ),
        )

    return analysis, finding


def _normalize_cell_for_tuple(value: Any) -> tuple[Any, ...]:
    """Convert a scalar cell value into a hashable, NaN-safe and type-safe tuple."""
    if value is None:
        return ("__NA__",)
    try:
        if bool(pd.isna(value)):
            return ("__NA__",)
    except (TypeError, ValueError):
        pass

    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, (int, np.integer)):
        return ("num", int(value))
    if isinstance(value, (float, np.floating)):
        return ("num", float(value))
    if isinstance(value, str):
        return ("str", value)
    return (type(value).__qualname__, value)


def _normalize_row_tuple(row: tuple[Any, ...]) -> tuple[tuple[Any, ...], ...]:
    return tuple(_normalize_cell_for_tuple(cell) for cell in row)


def _count_cross_split_duplicates(split: DatasetSplit) -> tuple[int, int, int]:
    """Count exact feature-row duplicates between X_train and X_val/X_test without y_test."""
    if split.X_train.empty or (split.X_val.empty and split.X_test.empty):
        return 0, 0, 0

    train_hashes = pd.util.hash_pandas_object(split.X_train, index=False)
    val_hashes = pd.util.hash_pandas_object(split.X_val, index=False)
    test_hashes = pd.util.hash_pandas_object(split.X_test, index=False)

    train_hash_set = set(train_hashes.tolist())
    candidate_hashes = (set(val_hashes.tolist()) | set(test_hashes.tolist())) & train_hash_set
    if not candidate_hashes:
        return 0, 0, 0

    train_tuples_by_hash: dict[int, set[tuple[tuple[Any, ...], ...]]] = {}
    train_mask = train_hashes.isin(candidate_hashes).to_numpy()
    for row_hash, row in zip(
        train_hashes.iloc[np.flatnonzero(train_mask)].tolist(),
        split.X_train.iloc[np.flatnonzero(train_mask)].itertuples(index=False, name=None),
        strict=True,
    ):
        train_tuples_by_hash.setdefault(int(row_hash), set()).add(_normalize_row_tuple(row))

    val_overlap = _count_partition_overlap(split.X_val, val_hashes, train_tuples_by_hash)
    test_overlap = _count_partition_overlap(split.X_test, test_hashes, train_tuples_by_hash)
    return val_overlap + test_overlap, val_overlap, test_overlap


def _count_partition_overlap(
    partition: pd.DataFrame,
    partition_hashes: pd.Series,
    train_tuples_by_hash: dict[int, set[tuple[tuple[Any, ...], ...]]],
) -> int:
    """Confirm hash collisions via exact normalized tuple comparison against X_train."""
    if partition.empty:
        return 0

    candidate_set = set(train_tuples_by_hash.keys())
    mask = partition_hashes.isin(candidate_set).to_numpy()
    if not bool(mask.any()):
        return 0

    matched = 0
    indices = np.flatnonzero(mask)
    for row_hash, row in zip(
        partition_hashes.iloc[indices].tolist(),
        partition.iloc[indices].itertuples(index=False, name=None),
        strict=True,
    ):
        if _normalize_row_tuple(row) in train_tuples_by_hash[int(row_hash)]:
            matched += 1
    return matched


def _check_feature_target_leakage(
    X_analysis: pd.DataFrame,
    y_analysis: pd.Series,
    *,
    role_by_column: dict[str, str],
    suspicious_corr_threshold: float,
) -> list[QualityFinding]:
    """Run deterministic feature-target leakage checks solely on the permitted analysis split."""
    findings: list[QualityFinding] = []
    y_series = y_analysis.astype("int64")

    for col in X_analysis.columns:
        col_name = str(col)
        series = X_analysis[col]

        if _SUSPICIOUS_NAME_PATTERN.search(col_name.lower()) is not None:
            findings.append(
                QualityFinding(
                    code="SUSPICIOUS_COLUMN_NAME",
                    category=FindingCategory.HEURISTIC_SUSPICION,
                    severity=FindingSeverity.WARNING,
                    column=col_name,
                    message=(
                        f"Feature name '{col_name}' matches a leakage-prone naming pattern "
                        "(e.g., leak/target/label/outcome/post/after/future)."
                    ),
                    evidence={"column": col_name},
                    recommendation=(
                        f"Audit provenance of feature '{col_name}' to confirm values are known at "
                        "prediction time."
                    ),
                )
            )

        non_null_mask = series.notna()
        non_null_count = int(non_null_mask.sum())
        if non_null_count == 0:
            continue

        non_null = series[non_null_mask]
        is_bool = _is_boolean_series(series, non_null)
        is_numeric_like = is_bool or pd.api.types.is_numeric_dtype(series.dtype)

        if is_numeric_like:
            x_raw = non_null.to_numpy(dtype="float64")
            finite_mask = np.isfinite(x_raw)
            x_finite = x_raw[finite_mask]
            y_finite = y_series[non_null_mask].to_numpy(dtype="int64")[finite_mask]
            finite_count = int(len(x_finite))

            exact_copy_detected = False
            if finite_count >= _MIN_ROWS_FOR_EXACT_COPY:
                unique_vals = set(x_finite.tolist())
                if unique_vals == {0.0, 1.0} and (
                    bool((x_finite == y_finite).all()) or bool((x_finite == (1 - y_finite)).all())
                ):
                    exact_copy_detected = True
                    match_type = (
                        "direct_0_1" if bool((x_finite == y_finite).all()) else "inverted_1_0"
                    )
                    findings.append(
                        QualityFinding(
                            code="EXACT_TARGET_COPY",
                            category=FindingCategory.VERIFIED_ISSUE,
                            severity=FindingSeverity.ERROR,
                            column=col_name,
                            message=(
                                f"Feature '{col_name}' is an exact binary copy ({match_type}) of "
                                f"the target across all {finite_count} non-null analysis rows."
                            ),
                            evidence={
                                "match_type": match_type,
                                "rows_checked": finite_count,
                            },
                            recommendation=(
                                f"Remove target-copy feature '{col_name}' before training."
                            ),
                        )
                    )

            if not exact_copy_detected and finite_count >= _MIN_ROWS_FOR_CORRELATION:
                x_centered = x_finite - float(x_finite.mean())
                y_float = y_finite.astype("float64")
                y_centered = y_float - float(y_float.mean())
                denom_sq = float((x_centered**2).sum()) * float((y_centered**2).sum())
                if denom_sq > 0.0 and math.isfinite(denom_sq):
                    corr = float((x_centered * y_centered).sum()) / math.sqrt(denom_sq)
                    if math.isfinite(corr):
                        corr = max(-1.0, min(1.0, corr))
                        if abs(corr) >= suspicious_corr_threshold:
                            findings.append(
                                QualityFinding(
                                    code="HIGH_FEATURE_TARGET_CORRELATION",
                                    category=FindingCategory.STATISTICAL_WARNING,
                                    severity=FindingSeverity.WARNING,
                                    column=col_name,
                                    message=(
                                        f"Numeric feature '{col_name}' has extreme linear "
                                        f"correlation with the target (r={corr:.4f}, "
                                        f"|r| >= {suspicious_corr_threshold:.2f})."
                                    ),
                                    evidence={
                                        "pearson_r": round(corr, 6),
                                        "abs_pearson_r": round(abs(corr), 6),
                                        "threshold": suspicious_corr_threshold,
                                        "rows_checked": finite_count,
                                    },
                                    recommendation=(
                                        f"Inspect '{col_name}' for post-outcome target leakage."
                                    ),
                                )
                            )
            continue

        col_role = role_by_column.get(col_name, "")
        if (
            _is_categorical_or_text_series(series)
            and col_role not in {"datetime_like", "identifier_like"}
            and non_null_count >= _MIN_ROWS_FOR_CATEGORICAL_PURITY
        ):
            unique_cats = int(non_null.nunique(dropna=True))
            if (
                unique_cats >= 2
                and (non_null_count / unique_cats) >= _MIN_MEAN_SUPPORT_PER_CATEGORY
            ):
                y_sub = y_series[non_null_mask].to_numpy(dtype="int64")
                grouped = pd.DataFrame(
                    {"feat": non_null.astype(str).to_numpy(), "y": y_sub}
                ).groupby("feat", observed=True)["y"]
                pos_counts = grouped.sum().to_numpy(dtype="int64")
                totals = grouped.count().to_numpy(dtype="int64")
                majority_sum = int(np.maximum(pos_counts, totals - pos_counts).sum())
                weighted_purity = majority_sum / non_null_count
                if weighted_purity >= _CATEGORICAL_PURITY_THRESHOLD:
                    findings.append(
                        QualityFinding(
                            code="HIGH_CATEGORICAL_TARGET_PURITY",
                            category=FindingCategory.STATISTICAL_WARNING,
                            severity=FindingSeverity.WARNING,
                            column=col_name,
                            message=(
                                f"Categorical feature '{col_name}' has suspiciously high "
                                f"conditional target purity ({weighted_purity:.4f} across "
                                f"{unique_cats} categories)."
                            ),
                            evidence={
                                "weighted_purity": round(weighted_purity, 6),
                                "unique_categories": unique_cats,
                                "rows_checked": non_null_count,
                                "threshold": _CATEGORICAL_PURITY_THRESHOLD,
                            },
                            recommendation=(
                                f"Audit categorical feature '{col_name}' to verify categories "
                                "do not encode post-outcome status."
                            ),
                        )
                    )

    return findings


def _build_unknown_blind_spot_finding() -> QualityFinding:
    """Explicitly record unobservable leakage blind spots per Phase 2 epistemology."""
    return QualityFinding(
        code="UNOBSERVABLE_LEAKAGE_BLIND_SPOTS",
        category=FindingCategory.UNKNOWN,
        severity=FindingSeverity.INFO,
        column=None,
        message=(
            "Static CSV profiling cannot prove absence of temporal, group, or upstream "
            "preprocessing leakage."
        ),
        evidence={"limitations_count": len(LEAKAGE_LIMITATIONS)},
        recommendation=(
            "Verify data collection timestamps, entity/group boundaries, and upstream feature "
            "pipelines before trusting validation metrics."
        ),
    )


def _deduplicate_recommendations(findings: list[QualityFinding]) -> list[str]:
    """Collect unique actionable recommendations in deterministic order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for finding in findings:
        rec = finding.recommendation
        if rec not in seen:
            seen.add(rec)
            ordered.append(rec)
    return ordered


def profile_dataset(
    loaded: LoadedDataset,
    *,
    positive_class_label: str,
    high_cardinality_threshold: int = 50,
    quasi_constant_threshold: float = 0.99,
    suspicious_corr_threshold: float = 0.95,
    split: DatasetSplit | None = None,
) -> DatasetProfileReport:
    """Generate a reproducible, privacy-safe Phase 2 profile and leakage assessment report."""
    clean_positive_label = _validate_profiler_inputs(
        loaded,
        positive_class_label=positive_class_label,
        high_cardinality_threshold=high_cardinality_threshold,
        quasi_constant_threshold=quasi_constant_threshold,
        suspicious_corr_threshold=suspicious_corr_threshold,
        split=split,
    )

    total_rows = int(len(loaded.dataframe))
    duplicate_row_count = int(loaded.dataframe.duplicated(keep="first").sum())
    duplicate_row_ratio = duplicate_row_count / total_rows

    all_findings: list[QualityFinding] = []

    if duplicate_row_count > 0:
        all_findings.append(
            QualityFinding(
                code="DUPLICATE_ROWS",
                category=FindingCategory.STATISTICAL_WARNING,
                severity=FindingSeverity.WARNING,
                column=None,
                message=(
                    f"Dataset contains {duplicate_row_count} exact duplicate row(s) "
                    f"({duplicate_row_ratio:.2%} of {total_rows} rows)."
                ),
                evidence={
                    "duplicate_row_count": duplicate_row_count,
                    "duplicate_row_ratio": round(duplicate_row_ratio, 6),
                    "total_rows": total_rows,
                },
                recommendation=(
                    "Inspect duplicate rows to verify whether they are repeated entities or "
                    "legitimate identical records before splitting."
                ),
            )
        )

    target_analysis, imbalance_finding = _build_target_analysis(
        loaded,
        positive_class_label=clean_positive_label,
    )
    if imbalance_finding is not None:
        all_findings.append(imbalance_finding)

    column_profiles: list[ColumnProfile] = []
    role_by_column: dict[str, str] = {}
    for col in loaded.X.columns:
        col_name = str(col)
        col_profile, col_findings = _profile_single_column(
            col_name,
            loaded.X[col],
            high_cardinality_threshold=high_cardinality_threshold,
            quasi_constant_threshold=quasi_constant_threshold,
        )
        column_profiles.append(col_profile)
        role_by_column[col_name] = col_profile.inferred_role
        all_findings.extend(col_findings)

    # D-017: never inspect X_test/y_test for feature-target relationships when split is provided.
    if split is not None:
        scope: Literal["full_dataset_pre_split", "train_split_and_partition_overlap"] = (
            "train_split_and_partition_overlap"
        )
        X_analysis = split.X_train
        y_analysis = split.y_train
        cross_split_duplicate_count, val_overlap, test_overlap = _count_cross_split_duplicates(
            split
        )
        checked_signals = [
            "exact_numeric_target_copy",
            "numeric_pearson_correlation",
            "categorical_conditional_target_purity",
            "leakage_prone_column_naming",
            "identifier_like_feature_check",
            "datetime_like_feature_check",
            "cross_split_feature_row_overlap",
        ]
        if cross_split_duplicate_count > 0:
            all_findings.append(
                QualityFinding(
                    code="CROSS_SPLIT_DUPLICATE_ROWS",
                    category=FindingCategory.VERIFIED_ISSUE,
                    severity=FindingSeverity.ERROR,
                    column=None,
                    message=(
                        f"Detected {cross_split_duplicate_count} evaluation feature row(s) "
                        "matching training feature rows across splits."
                    ),
                    evidence={
                        "cross_split_duplicate_count": cross_split_duplicate_count,
                        "train_val_duplicate_rows": val_overlap,
                        "train_test_duplicate_rows": test_overlap,
                    },
                    recommendation=(
                        "Deduplicate or group-split records so identical feature rows do not "
                        "cross train/validation/test boundaries."
                    ),
                )
            )
    else:
        scope = "full_dataset_pre_split"
        X_analysis = loaded.X
        y_analysis = loaded.y_binary
        cross_split_duplicate_count = None
        checked_signals = [
            "exact_numeric_target_copy",
            "numeric_pearson_correlation",
            "categorical_conditional_target_purity",
            "leakage_prone_column_naming",
            "identifier_like_feature_check",
            "datetime_like_feature_check",
        ]

    leakage_target_findings = _check_feature_target_leakage(
        X_analysis,
        y_analysis,
        role_by_column=role_by_column,
        suspicious_corr_threshold=suspicious_corr_threshold,
    )
    all_findings.extend(leakage_target_findings)

    unknown_finding = _build_unknown_blind_spot_finding()
    all_findings.append(unknown_finding)

    leakage_findings = [
        finding for finding in all_findings if finding.code in _LEAKAGE_FINDING_CODES
    ]
    leakage_assessment = LeakageAssessment(
        scope=scope,
        findings=leakage_findings,
        checked_signals=checked_signals,
        limitations=list(LEAKAGE_LIMITATIONS),
    )

    recommendations = _deduplicate_recommendations(all_findings)

    return DatasetProfileReport(
        dataset_fingerprint=loaded.fingerprint,
        duplicate_row_count=duplicate_row_count,
        duplicate_row_ratio=duplicate_row_ratio,
        cross_split_duplicate_count=cross_split_duplicate_count,
        column_profiles=column_profiles,
        target_analysis=target_analysis,
        findings=all_findings,
        leakage_assessment=leakage_assessment,
        recommendations=recommendations,
    )
