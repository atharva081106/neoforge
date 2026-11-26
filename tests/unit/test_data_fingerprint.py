"""Unit tests for dataset raw-byte SHA-256 hashing and fingerprint construction."""

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from neuroforge.data.fingerprint import build_dataset_fingerprint, compute_file_sha256
from neuroforge.domain import DatasetFingerprint, DatasetValidationError


def test_compute_file_sha256_is_deterministic_and_chunk_size_invariant(tmp_path: Path) -> None:
    payload = b"feature_a,feature_b,churn\n1.5,alpha,yes\n2.5,beta,no\n"
    csv_path = tmp_path / "sample.csv"
    csv_path.write_bytes(payload)

    expected = hashlib.sha256(payload).hexdigest()
    assert compute_file_sha256(csv_path) == expected
    assert compute_file_sha256(csv_path, chunk_size=1) == expected
    assert compute_file_sha256(csv_path, chunk_size=7) == expected
    assert len(expected) == 64


def test_compute_file_sha256_empty_file(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.csv"
    empty_path.write_bytes(b"")

    assert compute_file_sha256(empty_path) == hashlib.sha256(b"").hexdigest()


@pytest.mark.parametrize("bad_chunk_size", [0, -16, True, False])
def test_compute_file_sha256_rejects_invalid_chunk_size(
    tmp_path: Path, bad_chunk_size: int | bool
) -> None:
    csv_path = tmp_path / "sample.csv"
    csv_path.write_bytes(b"a,b\n1,2\n")

    with pytest.raises(ValueError, match="chunk_size"):
        compute_file_sha256(csv_path, chunk_size=bad_chunk_size)


def test_compute_file_sha256_rejects_missing_or_directory(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(DatasetValidationError, match="not found"):
        compute_file_sha256(missing)

    with pytest.raises(DatasetValidationError, match="not a regular file"):
        compute_file_sha256(tmp_path)


def test_build_dataset_fingerprint_metadata_and_defensive_warnings_copy() -> None:
    df = pd.DataFrame(
        {
            "tenure": [1, 12, 24],
            "monthly_charge": [29.5, 59.0, 89.5],
            "churn": ["no", "yes", "no"],
        }
    )
    warnings_input = ["warning_1"]
    fp = build_dataset_fingerprint(
        path=Path("data/nested/churn.csv"),
        df=df,
        file_size_bytes=512,
        sha256="a" * 64,
        warnings=warnings_input,
    )

    warnings_input.append("mutated_after_call")

    assert isinstance(fp, DatasetFingerprint)
    assert fp.file_path == "data/nested/churn.csv"
    assert fp.file_size_bytes == 512
    assert fp.sha256 == "a" * 64
    assert fp.num_rows == 3
    assert fp.num_columns == 3
    assert fp.columns == ["tenure", "monthly_charge", "churn"]
    assert set(fp.dtypes.keys()) == {"tenure", "monthly_charge", "churn"}
    assert fp.warnings == ["warning_1"]


def test_build_dataset_fingerprint_defaults_empty_warnings() -> None:
    df = pd.DataFrame({0: [10, 20], 1: ["a", "b"]})
    fp = build_dataset_fingerprint(
        path=Path("sample.csv"),
        df=df,
        file_size_bytes=42,
        sha256="b" * 64,
    )
    assert fp.columns == ["0", "1"]
    assert fp.warnings == []
