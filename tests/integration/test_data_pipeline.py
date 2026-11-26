"""Integration tests for Phase 1 CSV ingestion, validation, fingerprinting, and splitting."""

import warnings as py_warnings
from pathlib import Path

import pandas as pd
import pytest

from neuroforge.data import (
    DatasetSplit,
    LoadedDataset,
    create_dataset_split,
    load_and_validate_dataset,
)
from neuroforge.domain import DatasetConfig, DatasetValidationError, SplitConfig, SplitError


def _write_csv(path: Path, df: pd.DataFrame) -> Path:
    df.to_csv(path, index=False)
    return path


def _make_balanced_dataframe(n_rows: int = 40) -> pd.DataFrame:
    rows = []
    for idx in range(n_rows):
        rows.append(
            {
                "tenure": float((idx % 12) + 1),
                "plan": ["basic", "standard", "pro"][idx % 3],
                "churn": "yes" if idx % 2 == 0 else "no",
            }
        )
    return pd.DataFrame(rows)


def test_valid_load_and_stratified_split_end_to_end(tmp_path: Path) -> None:
    df = _make_balanced_dataframe(n_rows=40)
    csv_path = _write_csv(tmp_path / "churn.csv", df)
    raw_bytes_before = csv_path.read_bytes()

    dataset_cfg = DatasetConfig(path="churn.csv", target="churn", positive_class="yes")
    split_cfg = SplitConfig(
        strategy="stratified_random",
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
        acknowledge_iid=True,
    )

    loaded = load_and_validate_dataset(dataset_cfg, base_dir=tmp_path)
    assert isinstance(loaded, LoadedDataset)
    assert csv_path.read_bytes() == raw_bytes_before
    assert loaded.fingerprint.num_rows == 40
    assert loaded.fingerprint.num_columns == 3
    assert loaded.fingerprint.columns == ["tenure", "plan", "churn"]
    assert list(loaded.X.columns) == ["tenure", "plan"]
    assert loaded.y_binary.dtype == "int64"
    assert set(loaded.y_binary.unique()) == {0, 1}
    assert loaded.warnings == []
    assert loaded.fingerprint.warnings == []

    split = create_dataset_split(loaded, split_cfg)
    assert isinstance(split, DatasetSplit)

    train_idx = set(split.X_train.index)
    val_idx = set(split.X_val.index)
    test_idx = set(split.X_test.index)

    assert train_idx.isdisjoint(val_idx)
    assert train_idx.isdisjoint(test_idx)
    assert val_idx.isdisjoint(test_idx)
    assert train_idx | val_idx | test_idx == set(loaded.X.index)

    assert split.X_train.index.equals(split.y_train.index)
    assert split.X_val.index.equals(split.y_val.index)
    assert split.X_test.index.equals(split.y_test.index)

    assert len(split.X_train) + len(split.X_val) + len(split.X_test) == 40
    assert split.metadata.train_size == len(split.X_train)
    assert split.metadata.val_size == len(split.X_val)
    assert split.metadata.test_size == len(split.X_test)
    assert split.metadata.strategy == "stratified_random"
    assert split.metadata.seed == 42

    for counts in (
        split.metadata.train_class_counts,
        split.metadata.val_class_counts,
        split.metadata.test_class_counts,
    ):
        assert set(counts.keys()) == {"0", "1"}
        assert counts["0"] >= 1
        assert counts["1"] >= 1


def test_sha256_determinism_and_byte_sensitivity(tmp_path: Path) -> None:
    df = _make_balanced_dataframe(n_rows=20)
    csv_path = _write_csv(tmp_path / "data.csv", df)
    cfg = DatasetConfig(path=str(csv_path), target="churn", positive_class="yes")

    first = load_and_validate_dataset(cfg)
    second = load_and_validate_dataset(cfg)
    assert first.fingerprint.sha256 == second.fingerprint.sha256

    content = bytearray(csv_path.read_bytes())
    # Modify a single feature value byte without breaking CSV validity
    idx = content.index(b"basic")
    content[idx : idx + 5] = b"basiX"
    csv_path.write_bytes(bytes(content))

    modified = load_and_validate_dataset(cfg)
    assert modified.fingerprint.sha256 != first.fingerprint.sha256


def test_oversized_file_rejected_before_pd_read_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    df = _make_balanced_dataframe(n_rows=40)
    csv_path = _write_csv(tmp_path / "large.csv", df)
    assert csv_path.stat().st_size > 200

    def _forbid_read_csv(*args: object, **kwargs: object) -> pd.DataFrame:
        raise AssertionError("pd.read_csv must not be invoked when file size exceeds limit")

    monkeypatch.setattr(pd, "read_csv", _forbid_read_csv)

    cfg = DatasetConfig(
        path=str(csv_path),
        target="churn",
        positive_class="yes",
        max_file_size_mb=0.0001,
    )
    with pytest.raises(DatasetValidationError, match="max_file_size_mb"):
        load_and_validate_dataset(cfg)


def test_max_rows_guardrail_enforced(tmp_path: Path) -> None:
    df = _make_balanced_dataframe(n_rows=12)
    csv_path = _write_csv(tmp_path / "rows.csv", df)

    exact_cfg = DatasetConfig(path=str(csv_path), target="churn", positive_class="yes", max_rows=12)
    loaded = load_and_validate_dataset(exact_cfg)
    assert loaded.fingerprint.num_rows == 12

    over_cfg = DatasetConfig(path=str(csv_path), target="churn", positive_class="yes", max_rows=10)
    with pytest.raises(DatasetValidationError, match="max_rows"):
        load_and_validate_dataset(over_cfg)


def test_missing_file_and_directory_rejected(tmp_path: Path) -> None:
    missing_cfg = DatasetConfig(
        path=str(tmp_path / "missing.csv"),
        target="churn",
        positive_class="yes",
    )
    with pytest.raises(DatasetValidationError, match="not found"):
        load_and_validate_dataset(missing_cfg)

    dir_cfg = DatasetConfig(path=str(tmp_path), target="churn", positive_class="yes")
    with pytest.raises(DatasetValidationError, match="not a regular file"):
        load_and_validate_dataset(dir_cfg)


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"",
        b"\n\n   \n",
        b"feature,churn\n",
        b"\xff\xfe\x00\x01",
        b'feature,churn\n1,"unclosed_quote\n2,yes\n',
        b"feature,churn,feature\n1,yes,2\n2,no,3\n",
    ],
)
def test_invalid_empty_malformed_and_duplicate_header_csvs_rejected(
    tmp_path: Path, raw_bytes: bytes
) -> None:
    csv_path = tmp_path / "bad.csv"
    csv_path.write_bytes(raw_bytes)
    cfg = DatasetConfig(path=str(csv_path), target="churn", positive_class="yes")

    with pytest.raises(DatasetValidationError):
        load_and_validate_dataset(cfg)


def test_missing_target_and_zero_feature_columns_rejected(tmp_path: Path) -> None:
    no_target_path = _write_csv(
        tmp_path / "no_target.csv",
        pd.DataFrame({"f1": [1, 2, 3], "f2": ["a", "b", "c"]}),
    )
    with pytest.raises(DatasetValidationError, match="Target column 'churn' not found"):
        load_and_validate_dataset(
            DatasetConfig(path=str(no_target_path), target="churn", positive_class="yes")
        )

    target_only_path = _write_csv(
        tmp_path / "target_only.csv",
        pd.DataFrame({"churn": ["yes", "no", "yes", "no"]}),
    )
    with pytest.raises(DatasetValidationError, match="at least 1 feature column"):
        load_and_validate_dataset(
            DatasetConfig(path=str(target_only_path), target="churn", positive_class="yes")
        )


def test_missing_target_values_rejected_without_dropping_rows(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "f1": [1.0, 2.0, 3.0, 4.0],
            "churn": ["yes", None, "no", "yes"],
        }
    )
    csv_path = _write_csv(tmp_path / "missing_target.csv", df)
    cfg = DatasetConfig(path=str(csv_path), target="churn", positive_class="yes")

    with pytest.raises(DatasetValidationError, match="missing value"):
        load_and_validate_dataset(cfg)


def test_non_binary_targets_rejected(tmp_path: Path) -> None:
    single_class_path = _write_csv(
        tmp_path / "one_class.csv",
        pd.DataFrame({"f1": [1, 2, 3, 4], "churn": ["yes", "yes", "yes", "yes"]}),
    )
    with pytest.raises(DatasetValidationError, match="exactly 2 distinct"):
        load_and_validate_dataset(
            DatasetConfig(path=str(single_class_path), target="churn", positive_class="yes")
        )

    three_class_path = _write_csv(
        tmp_path / "three_class.csv",
        pd.DataFrame({"f1": [1, 2, 3, 4], "churn": ["yes", "no", "maybe", "yes"]}),
    )
    with pytest.raises(DatasetValidationError, match="exactly 2 distinct"):
        load_and_validate_dataset(
            DatasetConfig(path=str(three_class_path), target="churn", positive_class="yes")
        )


def test_positive_class_mismatch_and_bool_int_type_safety(tmp_path: Path) -> None:
    str_path = _write_csv(
        tmp_path / "str_target.csv",
        pd.DataFrame({"f1": [1, 2, 3, 4], "churn": ["yes", "no", "yes", "no"]}),
    )
    with pytest.raises(DatasetValidationError, match="positive_class"):
        load_and_validate_dataset(
            DatasetConfig(path=str(str_path), target="churn", positive_class="unknown")
        )

    int_path = _write_csv(
        tmp_path / "int_target.csv",
        pd.DataFrame({"f1": [10, 20, 30, 40], "churn": [0, 1, 0, 1]}),
    )
    for bad_pos in (True, False, "1"):
        with pytest.raises(DatasetValidationError, match="positive_class"):
            load_and_validate_dataset(
                DatasetConfig(path=str(int_path), target="churn", positive_class=bad_pos)
            )

    loaded_int = load_and_validate_dataset(
        DatasetConfig(path=str(int_path), target="churn", positive_class=1)
    )
    assert loaded_int.y_binary.tolist() == [0, 1, 0, 1]

    bool_path = _write_csv(
        tmp_path / "bool_target.csv",
        pd.DataFrame({"f1": [10, 20, 30, 40], "churn": [False, True, False, True]}),
    )
    for bad_pos in (1, 0, "True"):
        with pytest.raises(DatasetValidationError, match="positive_class"):
            load_and_validate_dataset(
                DatasetConfig(path=str(bool_path), target="churn", positive_class=bad_pos)
            )

    loaded_bool_true = load_and_validate_dataset(
        DatasetConfig(path=str(bool_path), target="churn", positive_class=True)
    )
    assert loaded_bool_true.y_binary.tolist() == [0, 1, 0, 1]

    loaded_bool_false = load_and_validate_dataset(
        DatasetConfig(path=str(bool_path), target="churn", positive_class=False)
    )
    assert loaded_bool_false.y_binary.tolist() == [1, 0, 1, 0]

    float_path = _write_csv(
        tmp_path / "float_target.csv",
        pd.DataFrame({"f1": [10, 20, 30, 40], "churn": [0.0, 1.0, 0.0, 1.0]}),
    )
    loaded_float = load_and_validate_dataset(
        DatasetConfig(path=str(float_path), target="churn", positive_class=1.0)
    )
    assert loaded_float.y_binary.tolist() == [0, 1, 0, 1]


def test_dataset_warnings_high_cardinality_imbalance_id_and_datetime(tmp_path: Path) -> None:
    n_rows = 25
    df = pd.DataFrame(
        {
            "customer_id": [f"cust_{i:03d}" for i in range(n_rows)],
            "signup_date": [f"2025-01-{(i % 28) + 1:02d}" for i in range(n_rows)],
            "continuous_score": [float(i) * 0.37 for i in range(n_rows)],
            "category": [f"cat_{i % 7}" for i in range(n_rows)],
            "churn": ["yes" if i < 2 else "no" for i in range(n_rows)],
        }
    )
    csv_path = _write_csv(tmp_path / "warnings.csv", df)
    cfg = DatasetConfig(
        path=str(csv_path),
        target="churn",
        positive_class="yes",
        high_cardinality_threshold=5,
    )

    with py_warnings.catch_warnings(record=True) as captured_runtime_warnings:
        py_warnings.simplefilter("always")
        loaded = load_and_validate_dataset(cfg)

    assert not [w for w in captured_runtime_warnings if issubclass(w.category, UserWarning)]
    joined = "\n".join(loaded.warnings)
    assert loaded.warnings == loaded.fingerprint.warnings
    assert "High-cardinality categorical/text feature 'customer_id'" in joined
    assert "High-cardinality categorical/text feature 'category'" in joined
    assert "Potential ID-like feature 'customer_id'" in joined
    assert "continuous_score" not in joined
    assert "category" in joined
    assert "signup_date" in joined
    assert "temporal splitting is deferred past Phase 1" in joined
    assert "Severe class imbalance" in joined
    # Ensure non-datetime categorical 'category' did not trigger datetime warning
    assert "Feature 'category' contains datetime-like values" not in joined


def test_no_id_warning_below_20_rows_or_for_non_datetime_strings(tmp_path: Path) -> None:
    n_rows = 12
    df = pd.DataFrame(
        {
            "small_id": [f"id_{i}" for i in range(n_rows)],
            "ssn_like": [f"{100 + i}-99-{1000 + i}" for i in range(n_rows)],
            "churn": ["yes" if i % 2 == 0 else "no" for i in range(n_rows)],
        }
    )
    loaded = load_and_validate_dataset(
        DatasetConfig(
            path=str(_write_csv(tmp_path / "small_clean.csv", df)),
            target="churn",
            positive_class="yes",
            high_cardinality_threshold=50,
        )
    )
    assert loaded.warnings == []


def test_split_seed_reproducibility_and_variation(tmp_path: Path) -> None:
    df = _make_balanced_dataframe(n_rows=40)
    csv_path = _write_csv(tmp_path / "repro.csv", df)
    loaded = load_and_validate_dataset(
        DatasetConfig(path=str(csv_path), target="churn", positive_class="yes")
    )

    split_a = create_dataset_split(loaded, SplitConfig(seed=42, acknowledge_iid=True))
    split_b = create_dataset_split(loaded, SplitConfig(seed=42, acknowledge_iid=True))
    split_c = create_dataset_split(loaded, SplitConfig(seed=99, acknowledge_iid=True))

    assert list(split_a.X_train.index) == list(split_b.X_train.index)
    assert list(split_a.X_val.index) == list(split_b.X_val.index)
    assert list(split_a.X_test.index) == list(split_b.X_test.index)
    assert list(split_a.X_train.index) != list(split_c.X_train.index)


def test_split_fails_cleanly_on_small_class_counts(tmp_path: Path) -> None:
    # Minority class has only 2 samples: cannot populate train, val, and test
    df_two = pd.DataFrame(
        {
            "f1": list(range(20)),
            "churn": ["yes"] * 2 + ["no"] * 18,
        }
    )
    loaded_two = load_and_validate_dataset(
        DatasetConfig(
            path=str(_write_csv(tmp_path / "small2.csv", df_two)),
            target="churn",
            positive_class="yes",
        )
    )
    with pytest.raises(SplitError, match="at least 3 samples"):
        create_dataset_split(loaded_two, SplitConfig(acknowledge_iid=True))

    # Minority class has 4 samples across 20 rows: Stage 1 puts only 1 into holdout pool
    df_four = pd.DataFrame(
        {
            "f1": list(range(20)),
            "churn": ["yes"] * 4 + ["no"] * 16,
        }
    )
    loaded_four = load_and_validate_dataset(
        DatasetConfig(
            path=str(_write_csv(tmp_path / "small4.csv", df_four)),
            target="churn",
            positive_class="yes",
        )
    )
    with pytest.raises(SplitError, match="Holdout pool"):
        create_dataset_split(loaded_four, SplitConfig(acknowledge_iid=True))


def test_split_rejects_unacknowledged_or_unsupported_strategy_at_runtime(tmp_path: Path) -> None:
    df = _make_balanced_dataframe(n_rows=30)
    loaded = load_and_validate_dataset(
        DatasetConfig(
            path=str(_write_csv(tmp_path / "policy.csv", df)),
            target="churn",
            positive_class="yes",
        )
    )

    unacknowledged = SplitConfig.model_construct(
        strategy="stratified_random",
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
        acknowledge_iid=False,
    )
    with pytest.raises(SplitError, match="acknowledge_iid"):
        create_dataset_split(loaded, unacknowledged)

    temporal = SplitConfig.model_construct(
        strategy="temporal",
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
        acknowledge_iid=True,
    )
    with pytest.raises(SplitError, match="temporal"):
        create_dataset_split(loaded, temporal)
