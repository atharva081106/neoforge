"""Integration tests for Phase 2 dataset profiling, leakage, privacy, and split isolation."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neuroforge.data import (
    DatasetSplit,
    LoadedDataset,
    create_dataset_split,
    load_and_validate_dataset,
    profile_dataset,
)
from neuroforge.domain import (
    LEAKAGE_LIMITATIONS,
    DatasetConfig,
    DatasetFingerprint,
    DatasetProfileReport,
    FindingCategory,
    FindingSeverity,
    SplitConfig,
    SplitMetadata,
)


def _write_csv(path: Path, df: pd.DataFrame) -> Path:
    df.to_csv(path, index=False)
    return path


def test_profile_dataset_reproducible_json_and_non_mutating(tmp_path: Path) -> None:
    n_rows = 40
    df = pd.DataFrame(
        {
            "customer_age": [20.0 + float(i % 25) for i in range(n_rows)],
            "monthly_charges": [30.0 + float(i) * 1.25 for i in range(n_rows)],
            "plan": ["basic", "standard", "pro", "basic"][:4] * (n_rows // 4),
            "churn": ["yes" if i % 2 == 0 else "no" for i in range(n_rows)],
        }
    )
    csv_path = _write_csv(tmp_path / "repro.csv", df)
    raw_bytes_before = csv_path.read_bytes()

    loaded = load_and_validate_dataset(
        DatasetConfig(path=str(csv_path), target="churn", positive_class="yes")
    )
    df_snapshot = loaded.dataframe.copy(deep=True)
    x_snapshot = loaded.X.copy(deep=True)

    report_a = profile_dataset(loaded, positive_class_label="yes")
    report_b = profile_dataset(loaded, positive_class_label="yes")

    assert isinstance(report_a, DatasetProfileReport)
    assert report_a.model_dump_json() == report_b.model_dump_json()
    assert loaded.dataframe.equals(df_snapshot)
    assert loaded.X.equals(x_snapshot)
    assert csv_path.read_bytes() == raw_bytes_before
    assert report_a.leakage_assessment.scope == "full_dataset_pre_split"
    assert report_a.cross_split_duplicate_count is None
    assert [col.name for col in report_a.column_profiles] == [
        "customer_age",
        "monthly_charges",
        "plan",
    ]


def test_profile_detects_known_leakage_and_quality_patterns(tmp_path: Path) -> None:
    n_rows = 100
    # Severe imbalance: 6 positives out of 100 rows (0.06 < 0.10)
    y_int = [1 if i < 6 else 0 for i in range(n_rows)]
    # Make rows 98 and 99 exact duplicates of row 97 (all negative class)
    copy_direct = list(y_int)
    copy_inverted = [1 - val for val in y_int]
    # Extreme Pearson correlation >= 0.96 (1 mismatch in 100 binary values -> r ~ 0.92,
    # so use continuous signal = y_int + small noise giving r >= 0.97)
    rng = np.random.default_rng(42)
    near_leak_score = [float(y_int[i]) + float(rng.normal(0.0, 0.04)) for i in range(n_rows)]
    post_outcome_bucket = ["closed_churn" if val == 1 else "open_active" for val in y_int]
    churn_after_event = [float(i % 5) for i in range(n_rows)]
    all_missing_col = [np.nan] * n_rows
    constant_col = ["same_value"] * n_rows
    quasi_const_col = ["dominant"] * 99 + ["rare"]
    mostly_missing_col = [np.nan if i < 40 else float(i) for i in range(n_rows)]
    skewed_col = [1.0] * 95 + [1000.0, 2000.0, 4000.0, 8000.0, 16000.0]
    signup_date = [f"2025-01-{(i % 28) + 1:02d}" for i in range(n_rows)]
    account_num_id = list(range(1000, 1000 + n_rows))
    # High cardinality (> 50) but not all-unique so it is categorical rather than identifier_like
    high_card_cat = [f"seg_{i % 60}" for i in range(n_rows)]

    df = pd.DataFrame(
        {
            "copy_direct": copy_direct,
            "copy_inverted": copy_inverted,
            "near_leak_score": near_leak_score,
            "post_outcome_bucket": post_outcome_bucket,
            "churn_after_event": churn_after_event,
            "all_missing_col": all_missing_col,
            "constant_col": constant_col,
            "quasi_const_col": quasi_const_col,
            "mostly_missing_col": mostly_missing_col,
            "skewed_col": skewed_col,
            "signup_date": signup_date,
            "account_num_id": account_num_id,
            "high_card_cat": high_card_cat,
            "churn": ["yes" if val == 1 else "no" for val in y_int],
        }
    )
    # Append 2 exact duplicate rows (of index 50)
    df = pd.concat([df, df.iloc[[50, 50]]], ignore_index=True)

    # Append 2 exact duplicate rows while testing account_num_id uniqueness separately below.
    df_with_dups = df.drop(columns=["account_num_id"])
    loaded = load_and_validate_dataset(
        DatasetConfig(
            path=str(_write_csv(tmp_path / "leaky.csv", df_with_dups)),
            target="churn",
            positive_class="yes",
        )
    )
    report = profile_dataset(loaded, positive_class_label="yes")

    assert report.duplicate_row_count == 2
    assert report.duplicate_row_ratio == pytest.approx(2 / 102)
    assert report.target_analysis.imbalance_severity == "severe"
    assert report.target_analysis.imbalance_ratio == pytest.approx(6 / 102)
    assert report.target_analysis.class_counts == {"no": 96, "yes": 6}

    findings_by_key = {(f.code, f.column): f for f in report.findings}

    # VERIFIED_ISSUE checks
    for col in ("copy_direct", "copy_inverted"):
        f = findings_by_key[("EXACT_TARGET_COPY", col)]
        assert f.category == FindingCategory.VERIFIED_ISSUE
        assert f.severity == FindingSeverity.ERROR

    f_missing_all = findings_by_key[("ALL_MISSING_COLUMN", "all_missing_col")]
    assert f_missing_all.category == FindingCategory.VERIFIED_ISSUE
    assert f_missing_all.severity == FindingSeverity.ERROR

    f_const = findings_by_key[("CONSTANT_COLUMN", "constant_col")]
    assert f_const.category == FindingCategory.VERIFIED_ISSUE
    assert f_const.severity == FindingSeverity.WARNING

    # STATISTICAL_WARNING checks
    f_corr = findings_by_key[("HIGH_FEATURE_TARGET_CORRELATION", "near_leak_score")]
    assert f_corr.category == FindingCategory.STATISTICAL_WARNING
    assert f_corr.severity == FindingSeverity.WARNING
    assert abs(f_corr.evidence["pearson_r"]) >= 0.95

    f_purity = findings_by_key[("HIGH_CATEGORICAL_TARGET_PURITY", "post_outcome_bucket")]
    assert f_purity.category == FindingCategory.STATISTICAL_WARNING
    assert f_purity.evidence["weighted_purity"] == pytest.approx(1.0)

    assert findings_by_key[("QUASI_CONSTANT_COLUMN", "quasi_const_col")].category == (
        FindingCategory.STATISTICAL_WARNING
    )
    assert findings_by_key[("HIGH_MISSINGNESS", "mostly_missing_col")].category == (
        FindingCategory.STATISTICAL_WARNING
    )
    assert findings_by_key[("HIGH_SKEWNESS", "skewed_col")].category == (
        FindingCategory.STATISTICAL_WARNING
    )
    assert findings_by_key[("HIGH_CARDINALITY_FEATURE", "high_card_cat")].category == (
        FindingCategory.STATISTICAL_WARNING
    )
    assert findings_by_key[("DUPLICATE_ROWS", None)].category == FindingCategory.STATISTICAL_WARNING
    assert findings_by_key[("SEVERE_CLASS_IMBALANCE", "churn")].category == (
        FindingCategory.STATISTICAL_WARNING
    )

    # HEURISTIC_SUSPICION checks
    assert findings_by_key[("SUSPICIOUS_COLUMN_NAME", "churn_after_event")].category == (
        FindingCategory.HEURISTIC_SUSPICION
    )
    assert findings_by_key[("SUSPICIOUS_COLUMN_NAME", "post_outcome_bucket")].category == (
        FindingCategory.HEURISTIC_SUSPICION
    )
    assert findings_by_key[("DATETIME_LIKE_FEATURE", "signup_date")].category == (
        FindingCategory.HEURISTIC_SUSPICION
    )

    # UNKNOWN + limitations
    f_unknown = findings_by_key[("UNOBSERVABLE_LEAKAGE_BLIND_SPOTS", None)]
    assert f_unknown.category == FindingCategory.UNKNOWN
    assert f_unknown.severity == FindingSeverity.INFO
    assert report.leakage_assessment.limitations == list(LEAKAGE_LIMITATIONS)
    assert len(report.recommendations) == len(set(report.recommendations))
    assert len(report.recommendations) >= 1

    # Also verify integer identifier_like feature detection on unique non-float column
    df_id = pd.DataFrame(
        {
            "account_num_id": account_num_id,
            "score": [float(i % 10) for i in range(n_rows)],
            "churn": ["yes" if i % 2 == 0 else "no" for i in range(n_rows)],
        }
    )
    loaded_id = load_and_validate_dataset(
        DatasetConfig(
            path=str(_write_csv(tmp_path / "id_check.csv", df_id)),
            target="churn",
            positive_class="yes",
        )
    )
    report_id = profile_dataset(loaded_id, positive_class_label="yes")
    id_profile = next(c for c in report_id.column_profiles if c.name == "account_num_id")
    assert id_profile.inferred_role == "identifier_like"
    assert id_profile.numeric_stats is not None
    assert any(
        f.code == "IDENTIFIER_LIKE_FEATURE"
        and f.category == FindingCategory.HEURISTIC_SUSPICION
        and f.column == "account_num_id"
        for f in report_id.findings
    )


def test_profile_moderate_imbalance_boolean_and_non_finite_numeric(tmp_path: Path) -> None:
    n_rows = 40
    # 7 positives / 40 = 0.175 -> moderate imbalance (0.10 <= ratio < 0.25)
    df = pd.DataFrame(
        {
            "is_vip": [i % 3 == 0 for i in range(n_rows)],
            "single_val_numeric": [42.0] + [np.nan] * (n_rows - 1),
            "inf_numeric": [math.inf] + [float(i % 5) for i in range(1, n_rows)],
            "churn": ["yes" if i < 7 else "no" for i in range(n_rows)],
        }
    )
    loaded = load_and_validate_dataset(
        DatasetConfig(
            path=str(_write_csv(tmp_path / "edge.csv", df)),
            target="churn",
            positive_class="yes",
        )
    )
    report = profile_dataset(loaded, positive_class_label="yes")

    assert report.target_analysis.imbalance_severity == "moderate"
    assert any(
        f.code == "MODERATE_CLASS_IMBALANCE" and f.category == FindingCategory.STATISTICAL_WARNING
        for f in report.findings
    )

    vip_profile = next(c for c in report.column_profiles if c.name == "is_vip")
    assert vip_profile.inferred_role == "boolean"
    assert vip_profile.numeric_stats is None
    assert vip_profile.categorical_stats is not None

    single_profile = next(c for c in report.column_profiles if c.name == "single_val_numeric")
    assert single_profile.numeric_stats is not None
    assert single_profile.numeric_stats.std is None
    assert single_profile.numeric_stats.skewness is None

    inf_profile = next(c for c in report.column_profiles if c.name == "inf_numeric")
    assert inf_profile.numeric_stats is not None
    assert inf_profile.numeric_stats.mean is not None
    assert math.isfinite(inf_profile.numeric_stats.mean)
    assert any(
        f.code == "NON_FINITE_NUMERIC_VALUES"
        and f.category == FindingCategory.VERIFIED_ISSUE
        and f.column == "inf_numeric"
        for f in report.findings
    )


def test_profile_cross_split_duplicates_and_hash_collision_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build dataset with repeated identical feature rows (including NaNs) so split puts matches
    # into both val and test.
    rows = []
    for idx in range(40):
        rows.append(
            {
                "f1": float(idx % 4),
                "f2": np.nan if idx % 4 == 0 else f"cat_{idx % 4}",
                "churn": "yes" if idx % 2 == 0 else "no",
            }
        )
    df = pd.DataFrame(rows)
    loaded = load_and_validate_dataset(
        DatasetConfig(
            path=str(_write_csv(tmp_path / "dup_split.csv", df)),
            target="churn",
            positive_class="yes",
        )
    )
    split = create_dataset_split(loaded, SplitConfig(seed=42, acknowledge_iid=True))

    report = profile_dataset(loaded, positive_class_label="yes", split=split)
    assert report.leakage_assessment.scope == "train_split_and_partition_overlap"
    assert report.cross_split_duplicate_count is not None
    assert report.cross_split_duplicate_count > 0
    assert any(
        f.code == "CROSS_SPLIT_DUPLICATE_ROWS"
        and f.category == FindingCategory.VERIFIED_ISSUE
        and f.severity == FindingSeverity.ERROR
        for f in report.findings
    )

    # Simulate total hash collision: every row hashes to 0!
    monkeypatch.setattr(
        pd.util,
        "hash_pandas_object",
        lambda frame, index=False: pd.Series(0, index=frame.index, dtype="uint64"),
    )

    # Overlapping split must still match exact count under 100% hash collision
    report_collision_overlap = profile_dataset(loaded, positive_class_label="yes", split=split)
    assert (
        report_collision_overlap.cross_split_duplicate_count == report.cross_split_duplicate_count
    )

    # Disjoint split (all unique float rows) must report 0 even under 100% hash collision
    disjoint_df = pd.DataFrame(
        {
            "f1": [float(i) * 1.13 for i in range(40)],
            "f2": [f"unique_{i}" for i in range(40)],
            "churn": ["yes" if i % 2 == 0 else "no" for i in range(40)],
        }
    )
    loaded_disjoint = load_and_validate_dataset(
        DatasetConfig(
            path=str(_write_csv(tmp_path / "disjoint.csv", disjoint_df)),
            target="churn",
            positive_class="yes",
        )
    )
    split_disjoint = create_dataset_split(
        loaded_disjoint, SplitConfig(seed=42, acknowledge_iid=True)
    )
    report_collision_disjoint = profile_dataset(
        loaded_disjoint, positive_class_label="yes", split=split_disjoint
    )
    assert report_collision_disjoint.cross_split_duplicate_count == 0
    assert not any(
        f.code == "CROSS_SPLIT_DUPLICATE_ROWS" for f in report_collision_disjoint.findings
    )


def test_profile_false_positive_guards(tmp_path: Path) -> None:
    n_rows = 60
    # Construct genuinely predictive feature with r ~ 0.65 (well below 0.95)
    y_vals = np.array([1 if i % 2 == 0 else 0 for i in range(n_rows)], dtype=float)
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.58, size=n_rows)
    customer_age = 35.0 + 10.0 * (y_vals - 0.5) + 10.0 * noise
    corr = float(np.corrcoef(customer_age, y_vals)[0, 1])
    assert 0.50 <= corr <= 0.80

    df = pd.DataFrame(
        {
            "customer_age": customer_age,
            "monthly_charges": [20.0 + float(i) * 1.37 for i in range(n_rows)],
            "tenure_months": [(i % 15) + 1 for i in range(n_rows)],
            "postal_code": [f"zip_{i % 5}" for i in range(n_rows)],
            "churn": ["yes" if v == 1.0 else "no" for v in y_vals],
        }
    )
    loaded = load_and_validate_dataset(
        DatasetConfig(
            path=str(_write_csv(tmp_path / "clean.csv", df)),
            target="churn",
            positive_class="yes",
        )
    )
    report = profile_dataset(loaded, positive_class_label="yes")

    assert report.target_analysis.imbalance_severity == "balanced"
    assert report.duplicate_row_count == 0

    non_unknown = [f for f in report.findings if f.category != FindingCategory.UNKNOWN]
    assert non_unknown == [], f"Unexpected false-positive findings: {non_unknown}"

    charges_profile = next(c for c in report.column_profiles if c.name == "monthly_charges")
    assert charges_profile.inferred_role == "numeric"


def test_profile_privacy_no_raw_rows_or_sample_customer_ids(tmp_path: Path) -> None:
    n_rows = 80
    # 10 distinct long categories (> 70 chars each): top 5 appear 13x each, ranks 6..10 3x each
    long_cats: list[str] = []
    for idx in range(n_rows):
        cat_idx = idx % 5 if idx < 65 else 5 + (idx % 5)
        long_cats.append(f"segment_{cat_idx:02d}_" + ("x" * 70) + f"_secret_tail_{cat_idx:02d}")

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST_PII_{i:04d}" for i in range(n_rows)],
            "long_segment": long_cats,
            "salary": [50000.0 + float(i) * 123.4567 for i in range(n_rows)],
            "churn": ["yes" if i % 2 == 0 else "no" for i in range(n_rows)],
        }
    )
    loaded = load_and_validate_dataset(
        DatasetConfig(
            path=str(_write_csv(tmp_path / "privacy.csv", df)),
            target="churn",
            positive_class="yes",
        )
    )
    report = profile_dataset(loaded, positive_class_label="yes")
    serialized = report.model_dump_json()

    # Sample customer IDs from identifier_like column must NOT appear anywhere in report JSON
    for i in range(n_rows):
        assert f"CUST_PII_{i:04d}" not in serialized

    # Top-5 truncated category keys <= 64 chars; ranks 6..10 and untruncated secret tails excluded
    seg_profile = next(c for c in report.column_profiles if c.name == "long_segment")
    assert seg_profile.categorical_stats is not None
    assert len(seg_profile.categorical_stats.top_frequencies) <= 5
    for key in seg_profile.categorical_stats.top_frequencies:
        assert len(key) <= 64
    for cat_idx in range(10):
        assert f"secret_tail_{cat_idx:02d}" not in serialized
    for cat_idx in range(5, 10):
        assert f"segment_{cat_idx:02d}_" not in serialized

    # Specific raw interior numeric row values must not be dumped
    assert "50123.4567" not in serialized
    assert "50246.9134" not in serialized
    assert "51111.1103" not in serialized


def test_profile_split_isolation_ignores_y_test_leakage(tmp_path: Path) -> None:
    # Build split manually on a valid LoadedDataset where:
    # - train has moderate correlation (~0.45) between `signal` and `y_train`
    # - test has exact 1.0 correlation between `signal` and `y_test`
    n_train = 40
    n_val = 10
    n_test = 20

    # Train: moderate correlation (y alternates every row, signal matches only first 28 rows)
    y_train_vals = [1 if i % 2 == 0 else 0 for i in range(n_train)]
    x_train_signal = [
        float(y_train_vals[i]) if i < 28 else float(1 - y_train_vals[i]) for i in range(n_train)
    ]
    # Val: moderate correlation
    y_val_vals = [1 if i % 2 == 0 else 0 for i in range(n_val)]
    x_val_signal = [0.5 if i % 2 == 0 else 0.4 for i in range(n_val)]
    # Test: exact target copy in test ONLY!
    y_test_vals = [1 if i % 2 == 0 else 0 for i in range(n_test)]
    x_test_signal = [float(v) for v in y_test_vals]

    full_signal = x_train_signal + x_val_signal + x_test_signal
    full_y = y_train_vals + y_val_vals + y_test_vals
    df = pd.DataFrame(
        {
            "signal": full_signal,
            "age": [25.0 + float(i) for i in range(len(full_y))],
            "churn": ["yes" if v == 1 else "no" for v in full_y],
        }
    )
    csv_path = _write_csv(tmp_path / "split_iso.csv", df)
    loaded = load_and_validate_dataset(
        DatasetConfig(path=str(csv_path), target="churn", positive_class="yes")
    )

    X = loaded.X
    y = loaded.y_binary
    train_end = n_train
    val_end = n_train + n_val

    split = DatasetSplit(
        X_train=X.iloc[:train_end],
        X_val=X.iloc[train_end:val_end],
        X_test=X.iloc[val_end:],
        y_train=y.iloc[:train_end],
        y_val=y.iloc[train_end:val_end],
        y_test=y.iloc[val_end:],
        metadata=SplitMetadata(
            strategy="stratified_random",
            seed=42,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            train_size=n_train,
            val_size=n_val,
            test_size=n_test,
            train_class_counts={"0": 20, "1": 20},
            val_class_counts={"0": 5, "1": 5},
            test_class_counts={"0": 10, "1": 10},
        ),
    )

    # Confirm test partition really DOES have r == 1.0 if someone inspected it directly
    assert float(split.X_test["signal"].corr(split.y_test)) == pytest.approx(1.0)
    # Confirm train partition only has moderate correlation
    train_corr = float(split.X_train["signal"].corr(split.y_train))
    assert abs(train_corr) < 0.70

    # Replace y_test with a poison object that fails if any code tries to read y_test!
    class _ForbiddenTestTarget:
        def __getattr__(self, name: str) -> object:
            raise AssertionError(f"D-017 violation: accessed y_test.{name} during profiling!")

    isolated_split = DatasetSplit(
        X_train=split.X_train,
        X_val=split.X_val,
        X_test=split.X_test,
        y_train=split.y_train,
        y_val=split.y_val,
        y_test=_ForbiddenTestTarget(),  # type: ignore[arg-type]
        metadata=split.metadata,
    )

    report = profile_dataset(loaded, positive_class_label="yes", split=isolated_split)
    assert report.leakage_assessment.scope == "train_split_and_partition_overlap"
    assert not any(
        f.code in {"HIGH_FEATURE_TARGET_CORRELATION", "EXACT_TARGET_COPY"} for f in report.findings
    )


def test_profile_rejects_invalid_inputs() -> None:
    df = pd.DataFrame({"f1": [1.0, 2.0], "churn": ["yes", "no"]})
    fp = DatasetFingerprint(
        file_path="mem.csv",
        file_size_bytes=10,
        sha256="a" * 64,
        num_rows=2,
        num_columns=2,
        columns=["f1", "churn"],
        dtypes={"f1": "float64", "churn": "object"},
    )
    loaded = LoadedDataset(
        dataframe=df,
        X=df[["f1"]],
        y_raw=df["churn"],
        y_binary=pd.Series([1, 0], name="churn"),
        fingerprint=fp,
        warnings=[],
    )

    with pytest.raises(Exception, match="positive_class_label"):
        profile_dataset(loaded, positive_class_label="  ")

    with pytest.raises(Exception, match="suspicious_corr_threshold"):
        profile_dataset(loaded, positive_class_label="yes", suspicious_corr_threshold=1.5)
