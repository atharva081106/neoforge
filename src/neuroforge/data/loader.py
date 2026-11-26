"""CSV dataset loading, guardrail enforcement, target validation, and warnings."""

import csv
import datetime as dt
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neuroforge.data.fingerprint import build_dataset_fingerprint, compute_file_sha256
from neuroforge.domain.config import DatasetConfig
from neuroforge.domain.errors import DatasetValidationError
from neuroforge.domain.experiment import DatasetFingerprint

_SEVERE_IMBALANCE_THRESHOLD = 0.10
_MIN_ROWS_FOR_ID_WARNING = 20
_DATETIME_SAMPLE_LIMIT = 100
_DATETIME_MIN_MATCH_RATIO = 0.80

_DATETIME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}"
        r"(?:[T\s]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:\s*(?:Z|[+-]\d{2}:?\d{2}))?)?$"
    ),
    re.compile(r"^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}(?:[T\s]\d{1,2}:\d{2}(?::\d{2})?)?$"),
    re.compile(
        r"^(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s,-]+\d{1,2}[\s,]+\d{2,4}"
        r"(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\d{1,2}[\s-]+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s,-]+\d{2,4}"
        r"(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?$",
        re.IGNORECASE,
    ),
)


@dataclass(frozen=True)
class LoadedDataset:
    """Validated dataset dataframe, split-ready features/targets, and provenance."""

    dataframe: pd.DataFrame
    X: pd.DataFrame
    y_raw: pd.Series
    y_binary: pd.Series
    fingerprint: DatasetFingerprint
    warnings: list[str]


def _resolve_dataset_path(path_str: str, base_dir: Path | None) -> Path:
    """Resolve and verify that the dataset path points to an existing regular file."""
    try:
        raw_path = Path(path_str)
        candidate = raw_path if raw_path.is_absolute() or base_dir is None else base_dir / raw_path
        resolved = candidate.resolve()
        exists = resolved.exists()
        is_file = resolved.is_file()
    except (OSError, ValueError) as exc:
        raise DatasetValidationError(f"Invalid dataset path '{path_str}': {exc}") from exc

    if not exists:
        raise DatasetValidationError(f"Dataset file not found: '{resolved}'.")
    if not is_file:
        raise DatasetValidationError(f"Dataset path is not a regular file: '{resolved}'.")
    return resolved


def _validate_raw_csv_header(path: Path) -> None:
    """Verify raw CSV header exists and contains no duplicate column names."""
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header: list[str] | None = None
            for row in reader:
                if row:
                    header = row
                    break
    except (UnicodeDecodeError, UnicodeError, csv.Error, OSError) as exc:
        raise DatasetValidationError(f"Failed to read CSV header from '{path}': {exc}") from exc

    if header is None:
        raise DatasetValidationError(f"Dataset CSV file '{path}' is empty (no header row found).")

    seen: set[str] = set()
    duplicates: list[str] = []
    for column in header:
        if column in seen and column not in duplicates:
            duplicates.append(column)
        seen.add(column)

    if duplicates:
        formatted = ", ".join(repr(col) for col in duplicates)
        raise DatasetValidationError(f"CSV header contains duplicate column name(s): {formatted}.")


def _type_safe_key(value: Any) -> tuple[str, Any]:
    """Produce a hashable comparison key keeping bool distinct from int/float and str."""
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, (int, np.integer)):
        return ("num", int(value))
    if isinstance(value, (float, np.floating)):
        return ("num", float(value))
    return (type(value).__qualname__, value)


def _format_typed_value(value: Any) -> str:
    """Format a scalar value together with its Python/NumPy type name for errors."""
    return f"{value!r} ({type(value).__name__})"


def _is_categorical_or_text_series(series: pd.Series) -> bool:
    """Return True for categorical, object, or string feature columns."""
    return (
        isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    )


def _looks_like_datetime_series(series: pd.Series) -> bool:
    """Heuristically detect datetime or datetime-like string columns without noisy warnings."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if not _is_categorical_or_text_series(series):
        return False

    non_null = series.dropna()
    if non_null.empty:
        return False

    sample = non_null.iloc[:_DATETIME_SAMPLE_LIMIT].tolist()
    if all(isinstance(item, (dt.date, dt.datetime, pd.Timestamp)) for item in sample):
        return True

    str_samples = [str(item).strip() for item in sample if str(item).strip()]
    if not str_samples:
        return False

    pattern_matches = sum(
        1
        for text in str_samples
        if any(pattern.match(text) is not None for pattern in _DATETIME_PATTERNS)
    )
    if pattern_matches / len(str_samples) < _DATETIME_MIN_MATCH_RATIO:
        return False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = pd.to_datetime(
            pd.Series(str_samples, dtype="object"),
            errors="coerce",
            format="mixed",
        )
    return float(parsed.notna().mean()) >= _DATETIME_MIN_MATCH_RATIO


def _collect_dataset_warnings(
    X: pd.DataFrame,
    y_binary: pd.Series,
    dataset_config: DatasetConfig,
) -> list[str]:
    """Collect non-fatal data-quality and splitting-assumption warnings (D-014, D-019)."""
    collected: list[str] = []
    num_rows = len(y_binary)

    for col in X.columns:
        series = X[col]
        col_name = str(col)

        if _is_categorical_or_text_series(series):
            nunique = int(series.nunique(dropna=True))
            if nunique > dataset_config.high_cardinality_threshold:
                collected.append(
                    f"High-cardinality categorical/text feature '{col_name}' has {nunique} unique "
                    f"values (threshold={dataset_config.high_cardinality_threshold}); encoding may "
                    "increase dimensionality or trigger category truncation (D-014)."
                )

        if (
            num_rows >= _MIN_ROWS_FOR_ID_WARNING
            and not pd.api.types.is_float_dtype(series)
            and int(series.nunique(dropna=True)) == num_rows
        ):
            collected.append(
                f"Potential ID-like feature '{col_name}' has {num_rows} unique non-null values "
                f"across {num_rows} rows; inspect whether it should be excluded to avoid leakage."
            )

        if _looks_like_datetime_series(series):
            collected.append(
                f"Feature '{col_name}' contains datetime-like values; temporal splitting is "
                "deferred past Phase 1, so verify stratified_random splitting is valid (D-019)."
            )

    pos_count = int((y_binary == 1).sum())
    neg_count = int((y_binary == 0).sum())
    min_class_count = min(pos_count, neg_count)
    min_class_ratio = min_class_count / num_rows
    if min_class_ratio < _SEVERE_IMBALANCE_THRESHOLD:
        collected.append(
            f"Severe class imbalance in target '{dataset_config.target}': minority class ratio "
            f"is {min_class_ratio:.4f} ({min_class_count}/{num_rows} samples, "
            f"< {_SEVERE_IMBALANCE_THRESHOLD:.2f})."
        )

    return collected


def load_and_validate_dataset(
    dataset_config: DatasetConfig,
    *,
    base_dir: Path | None = None,
) -> LoadedDataset:
    """Load a CSV dataset, enforce guardrails, validate binary target, and fingerprint it."""
    resolved_path = _resolve_dataset_path(dataset_config.path, base_dir)

    try:
        file_size_bytes = resolved_path.stat().st_size
    except OSError as exc:
        raise DatasetValidationError(
            f"Failed to inspect file size for '{resolved_path}': {exc}"
        ) from exc

    max_bytes = dataset_config.max_file_size_mb * 1024 * 1024
    if file_size_bytes > max_bytes:
        size_mb = file_size_bytes / (1024 * 1024)
        raise DatasetValidationError(
            f"Dataset file '{resolved_path}' size ({file_size_bytes} bytes, {size_mb:.2f} MB) "
            f"exceeds configured max_file_size_mb ({dataset_config.max_file_size_mb} MB) (D-014)."
        )

    _validate_raw_csv_header(resolved_path)

    try:
        df = pd.read_csv(
            resolved_path,
            encoding="utf-8",
            low_memory=False,
            nrows=dataset_config.max_rows + 1,
        )
    except (
        UnicodeDecodeError,
        UnicodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        OSError,
    ) as exc:
        raise DatasetValidationError(
            f"Failed to parse CSV dataset '{resolved_path}': {exc}"
        ) from exc

    if df.shape[0] == 0 or df.shape[1] == 0:
        raise DatasetValidationError(
            f"Dataset '{resolved_path}' is empty (rows={df.shape[0]}, columns={df.shape[1]})."
        )

    if len(df) > dataset_config.max_rows:
        raise DatasetValidationError(
            f"Dataset '{resolved_path}' exceeds configured max_rows ({dataset_config.max_rows}) "
            "(D-014)."
        )

    if dataset_config.target not in df.columns:
        raise DatasetValidationError(
            f"Target column '{dataset_config.target}' not found in dataset columns: "
            f"{[str(col) for col in df.columns]}."
        )

    if len(df.columns) < 2:
        raise DatasetValidationError(
            f"Dataset '{resolved_path}' must have at least 1 feature column in addition to "
            f"target '{dataset_config.target}'."
        )

    y_raw = df[dataset_config.target]
    if bool(y_raw.isna().any()):
        missing_count = int(y_raw.isna().sum())
        raise DatasetValidationError(
            f"Target column '{dataset_config.target}' contains {missing_count} missing value(s); "
            "missing target values are rejected and rows are never silently dropped."
        )

    raw_values = y_raw.tolist()
    distinct_classes: dict[tuple[str, Any], Any] = {}
    for value in raw_values:
        key = _type_safe_key(value)
        if key not in distinct_classes:
            distinct_classes[key] = value

    positive_key = _type_safe_key(dataset_config.positive_class)
    if len(distinct_classes) != 2 or positive_key not in distinct_classes:
        formatted_classes = ", ".join(_format_typed_value(val) for val in distinct_classes.values())
        if len(distinct_classes) != 2:
            raise DatasetValidationError(
                f"Target column '{dataset_config.target}' must contain exactly 2 distinct "
                f"non-null classes for binary classification; found {len(distinct_classes)}: "
                f"[{formatted_classes}]."
            )
        raise DatasetValidationError(
            f"Configured positive_class {_format_typed_value(dataset_config.positive_class)} "
            f"does not match either class in target '{dataset_config.target}': "
            f"[{formatted_classes}]."
        )

    binary_values = [1 if _type_safe_key(value) == positive_key else 0 for value in raw_values]
    y_binary = pd.Series(binary_values, index=df.index, dtype="int64", name=dataset_config.target)
    X = df.drop(columns=[dataset_config.target])

    dataset_warnings = _collect_dataset_warnings(X, y_binary, dataset_config)
    sha256 = compute_file_sha256(resolved_path)
    fingerprint = build_dataset_fingerprint(
        path=resolved_path,
        df=df,
        file_size_bytes=file_size_bytes,
        sha256=sha256,
        warnings=dataset_warnings,
    )

    return LoadedDataset(
        dataframe=df,
        X=X,
        y_raw=y_raw,
        y_binary=y_binary,
        fingerprint=fingerprint,
        warnings=list(dataset_warnings),
    )
