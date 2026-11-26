"""Explicit, reproducible stratified train/validation/test dataset splitting."""

import math
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from neuroforge.data.loader import LoadedDataset
from neuroforge.domain.config import SplitConfig
from neuroforge.domain.errors import SplitError
from neuroforge.domain.experiment import SplitMetadata


@dataclass(frozen=True)
class DatasetSplit:
    """Isolated train, validation, and test partitions with split provenance."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    metadata: SplitMetadata


def _class_counts(y_binary: pd.Series) -> dict[str, int]:
    """Return binary class counts keyed deterministically as {'0': ..., '1': ...}."""
    count_0 = int((y_binary == 0).sum())
    count_1 = int((y_binary == 1).sum())
    return {"0": count_0, "1": count_1}


def _validate_split_config_policy(split_config: SplitConfig) -> None:
    """Enforce explicit strategy declaration and ratio invariants (D-012, D-019)."""
    if split_config.strategy != "stratified_random":
        raise SplitError(
            f"Unsupported split strategy '{split_config.strategy}'. "
            "Phase 1 only implements 'stratified_random' and rejects implicit random fallback "
            "for structured splits (D-019)."
        )
    if split_config.acknowledge_iid is not True:
        raise SplitError(
            "split.acknowledge_iid must be True when using 'stratified_random' to confirm "
            "the dataset does not require temporal or group splitting (D-019)."
        )

    ratios = (split_config.train_ratio, split_config.val_ratio, split_config.test_ratio)
    if any(not math.isfinite(r) or r <= 0.0 for r in ratios):
        raise SplitError(
            "All split ratios (train_ratio, val_ratio, test_ratio) must be finite and > 0.0."
        )
    total_ratio = sum(ratios)
    if abs(total_ratio - 1.0) > 1e-6:
        raise SplitError(f"Split ratios must sum to 1.0 within 1e-6; got {total_ratio:.9f}.")


def create_dataset_split(loaded: LoadedDataset, split_config: SplitConfig) -> DatasetSplit:
    """Create a reproducible 3-way stratified split with pre- and post-split guardrails."""
    _validate_split_config_policy(split_config)

    X = loaded.X
    y = loaded.y_binary
    total_rows = len(y)
    if len(X) != total_rows or total_rows == 0:
        raise SplitError(
            f"Cannot split empty or misaligned dataset (X rows={len(X)}, y rows={total_rows})."
        )
    if not X.index.equals(y.index):
        raise SplitError("Features X and target y_binary indices must match before splitting.")
    if not X.index.is_unique:
        raise SplitError("Dataset row index must be unique to guarantee zero split overlap.")

    overall_counts = _class_counts(y)
    if overall_counts["0"] + overall_counts["1"] != total_rows:
        raise SplitError("y_binary must contain only binary integer values 0 and 1.")

    if overall_counts["0"] < 3 or overall_counts["1"] < 3:
        raise SplitError(
            "Stratified 3-way split (train/val/test) requires at least 3 samples of each "
            f"class so every split can include both classes; got counts {overall_counts} "
            f"across {total_rows} rows (D-012)."
        )

    temp_ratio = split_config.val_ratio + split_config.test_ratio
    expected_temp = math.ceil(temp_ratio * total_rows)
    expected_train = total_rows - expected_temp
    relative_test_ratio = split_config.test_ratio / temp_ratio
    expected_test = math.ceil(relative_test_ratio * expected_temp)
    expected_val = expected_temp - expected_test

    if expected_train < 2 or expected_val < 2 or expected_test < 2:
        raise SplitError(
            "Split ratios yield partitions too small to contain both binary classes: "
            f"total_rows={total_rows}, counts={overall_counts}, "
            f"expected sizes train={expected_train}, val={expected_val}, test={expected_test} "
            "(each split requires >= 2 rows) (D-012)."
        )

    try:
        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y,
            test_size=temp_ratio,
            stratify=y,
            random_state=split_config.seed,
        )
    except ValueError as exc:
        raise SplitError(
            "Stratified train/(val+test) split failed for "
            f"total_rows={total_rows}, class_counts={overall_counts}, "
            f"ratios=({split_config.train_ratio}, {split_config.val_ratio}, "
            f"{split_config.test_ratio}): {exc}"
        ) from exc

    temp_counts = _class_counts(y_temp)
    if temp_counts["0"] < 2 or temp_counts["1"] < 2:
        raise SplitError(
            "Holdout pool (val+test) has insufficient minority samples after initial "
            f"stratified split to populate both validation and test splits: "
            f"overall_counts={overall_counts}, holdout_counts={temp_counts}, "
            f"holdout_rows={len(y_temp)}, ratios=({split_config.train_ratio}, "
            f"{split_config.val_ratio}, {split_config.test_ratio}) (D-012)."
        )

    try:
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=relative_test_ratio,
            stratify=y_temp,
            random_state=split_config.seed,
        )
    except ValueError as exc:
        raise SplitError(
            "Stratified val/test split failed for "
            f"overall_counts={overall_counts}, holdout_counts={temp_counts}, "
            f"holdout_rows={len(y_temp)}, relative_test_ratio={relative_test_ratio:.4f}: {exc}"
        ) from exc

    if not (
        X_train.index.equals(y_train.index)
        and X_val.index.equals(y_val.index)
        and X_test.index.equals(y_test.index)
    ):
        raise SplitError("Post-split X and y indices do not align across partitions.")

    train_idx = set(X_train.index)
    val_idx = set(X_val.index)
    test_idx = set(X_test.index)
    if not (
        train_idx.isdisjoint(val_idx)
        and train_idx.isdisjoint(test_idx)
        and val_idx.isdisjoint(test_idx)
    ):
        raise SplitError("Post-split verification failed: overlapping indices detected.")

    if len(X_train) + len(X_val) + len(X_test) != total_rows:
        raise SplitError(
            "Post-split verification failed: partition sizes "
            f"({len(X_train)}, {len(X_val)}, {len(X_test)}) do not sum to {total_rows}."
        )

    train_counts = _class_counts(y_train)
    val_counts = _class_counts(y_val)
    test_counts = _class_counts(y_test)
    for split_name, counts in (
        ("train", train_counts),
        ("validation", val_counts),
        ("test", test_counts),
    ):
        if counts["0"] < 1 or counts["1"] < 1:
            raise SplitError(
                f"Post-split verification failed: '{split_name}' split is missing a class "
                f"(counts={counts}, overall_counts={overall_counts}) (D-012)."
            )

    metadata = SplitMetadata(
        strategy="stratified_random",
        seed=split_config.seed,
        train_ratio=split_config.train_ratio,
        val_ratio=split_config.val_ratio,
        test_ratio=split_config.test_ratio,
        train_size=len(X_train),
        val_size=len(X_val),
        test_size=len(X_test),
        train_class_counts=train_counts,
        val_class_counts=val_counts,
        test_class_counts=test_counts,
    )

    return DatasetSplit(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        metadata=metadata,
    )
