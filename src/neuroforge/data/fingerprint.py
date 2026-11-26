"""Dataset raw-byte hashing and deterministic metadata fingerprinting."""

import hashlib
from pathlib import Path

import pandas as pd

from neuroforge.domain.errors import DatasetValidationError
from neuroforge.domain.experiment import DatasetFingerprint


def compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the lowercase hex SHA-256 digest of a file using streaming reads."""
    if isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer; got {chunk_size!r}.")

    if not path.exists():
        raise DatasetValidationError(f"Dataset file not found for hashing: '{path}'.")
    if not path.is_file():
        raise DatasetValidationError(f"Dataset path is not a regular file: '{path}'.")

    hasher = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(chunk_size):
                hasher.update(chunk)
    except OSError as exc:
        raise DatasetValidationError(
            f"Failed to read dataset file '{path}' for SHA-256 computation: {exc}"
        ) from exc

    return hasher.hexdigest()


def build_dataset_fingerprint(
    path: Path,
    df: pd.DataFrame,
    file_size_bytes: int,
    sha256: str,
    warnings: list[str] | None = None,
) -> DatasetFingerprint:
    """Build an immutable DatasetFingerprint from a loaded DataFrame and file metadata."""
    columns = [str(col) for col in df.columns]
    dtypes = {str(col): str(dtype) for col, dtype in df.dtypes.items()}
    return DatasetFingerprint(
        file_path=path.as_posix(),
        file_size_bytes=file_size_bytes,
        sha256=sha256,
        num_rows=int(df.shape[0]),
        num_columns=int(df.shape[1]),
        columns=columns,
        dtypes=dtypes,
        warnings=list(warnings) if warnings is not None else [],
    )
