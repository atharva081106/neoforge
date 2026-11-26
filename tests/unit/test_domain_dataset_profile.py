"""Unit tests for Phase 2 dataset intelligence and validation domain schemas."""

import math

import pytest
from pydantic import ValidationError

from neuroforge.domain import (
    LEAKAGE_LIMITATIONS,
    SCHEMA_VERSION,
    CategoricalStats,
    ColumnProfile,
    DatasetFingerprint,
    DatasetProfileReport,
    FindingCategory,
    FindingSeverity,
    LeakageAssessment,
    NumericDistributionStats,
    QualityFinding,
    TargetAnalysis,
)


def _sample_fingerprint() -> DatasetFingerprint:
    return DatasetFingerprint(
        file_path="data/synthetic.csv",
        file_size_bytes=512,
        sha256="b" * 64,
        num_rows=100,
        num_columns=3,
        columns=["age", "plan", "churn"],
        dtypes={"age": "float64", "plan": "object", "churn": "object"},
        warnings=[],
    )


def _sample_report() -> DatasetProfileReport:
    return DatasetProfileReport(
        dataset_fingerprint=_sample_fingerprint(),
        duplicate_row_count=0,
        duplicate_row_ratio=0.0,
        cross_split_duplicate_count=None,
        column_profiles=[
            ColumnProfile(
                name="age",
                inferred_role="numeric",
                dtype="float64",
                missing_count=0,
                missing_ratio=0.0,
                unique_count=40,
                unique_ratio=0.4,
                is_constant=False,
                is_quasi_constant=False,
                top_frequency_ratio=0.05,
                numeric_stats=NumericDistributionStats(
                    count_non_null=100,
                    mean=39.5,
                    std=11.2,
                    min=18.0,
                    q25=30.0,
                    median=39.0,
                    q75=48.0,
                    max=72.0,
                    skewness=0.25,
                    outlier_iqr_count=0,
                ),
            ),
            ColumnProfile(
                name="plan",
                inferred_role="categorical",
                dtype="object",
                missing_count=0,
                missing_ratio=0.0,
                unique_count=3,
                unique_ratio=0.03,
                is_constant=False,
                is_quasi_constant=False,
                top_frequency_ratio=0.4,
                categorical_stats=CategoricalStats(
                    count_non_null=100,
                    high_cardinality=False,
                    top_frequencies={"basic": 40, "standard": 35, "pro": 25},
                ),
            ),
        ],
        target_analysis=TargetAnalysis(
            target_column="churn",
            positive_class="yes",
            class_counts={"no": 50, "yes": 50},
            positive_ratio=0.5,
            imbalance_ratio=0.5,
            imbalance_severity="balanced",
        ),
        findings=[
            QualityFinding(
                code="UNOBSERVABLE_LEAKAGE_BLIND_SPOTS",
                category=FindingCategory.UNKNOWN,
                severity=FindingSeverity.INFO,
                column=None,
                message="Static CSV profiling cannot prove absence of upstream leakage.",
                evidence={"limitations_count": len(LEAKAGE_LIMITATIONS)},
                recommendation="Verify collection timestamps and entity boundaries.",
            )
        ],
        leakage_assessment=LeakageAssessment(
            scope="full_dataset_pre_split",
            findings=[],
            checked_signals=["exact_numeric_target_copy"],
        ),
        recommendations=["Verify collection timestamps and entity boundaries."],
    )


def test_finding_epistemology_enums() -> None:
    assert [c.value for c in FindingCategory] == [
        "VERIFIED_ISSUE",
        "STATISTICAL_WARNING",
        "HEURISTIC_SUSPICION",
        "UNKNOWN",
    ]
    assert [s.value for s in FindingSeverity] == ["ERROR", "WARNING", "INFO"]


@pytest.mark.parametrize(
    "field_name",
    ["mean", "std", "min", "q25", "median", "q75", "max", "skewness"],
)
@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_numeric_distribution_stats_rejects_non_finite_values(
    field_name: str, bad_value: float
) -> None:
    kwargs = {"count_non_null": 10, field_name: bad_value}
    with pytest.raises(ValidationError, match="finite"):
        NumericDistributionStats(**kwargs)


def test_numeric_distribution_stats_accepts_none_and_finite_values() -> None:
    empty_stats = NumericDistributionStats(count_non_null=0)
    assert empty_stats.mean is None
    assert empty_stats.skewness is None
    assert empty_stats.outlier_iqr_count == 0

    with pytest.raises(ValidationError):
        NumericDistributionStats(count_non_null=-1)

    with pytest.raises(ValidationError):
        NumericDistributionStats(count_non_null=1, unexpected_field=1.0)


def test_leakage_assessment_limitations_and_scope_validation() -> None:
    assessment = LeakageAssessment(scope="full_dataset_pre_split")
    assert assessment.limitations == list(LEAKAGE_LIMITATIONS)
    assert len(assessment.limitations) >= 4

    split_assessment = LeakageAssessment(scope="train_split_and_partition_overlap")
    assert split_assessment.scope == "train_split_and_partition_overlap"

    with pytest.raises(ValidationError):
        LeakageAssessment(scope="test_split_tuning")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        LeakageAssessment(scope="full_dataset_pre_split", extra_key="nope")  # type: ignore[call-arg]


def test_dataset_profile_report_schema_version_extra_forbid_and_round_trip() -> None:
    report = _sample_report()
    assert report.schema_version == SCHEMA_VERSION

    serialized = report.model_dump_json()
    restored = DatasetProfileReport.model_validate_json(serialized)
    assert restored == report

    with pytest.raises(ValidationError, match="schema_version"):
        DatasetProfileReport(
            **{
                **report.model_dump(),
                "schema_version": "2.0",
            }
        )

    with pytest.raises(ValidationError):
        DatasetProfileReport(
            **{
                **report.model_dump(),
                "extra_field": 123,
            }
        )


def test_column_profile_and_target_analysis_bounds() -> None:
    with pytest.raises(ValidationError):
        ColumnProfile(
            name="f1",
            inferred_role="numeric",
            dtype="float64",
            missing_count=0,
            missing_ratio=1.5,
            unique_count=1,
            unique_ratio=0.1,
            is_constant=False,
            is_quasi_constant=False,
        )

    with pytest.raises(ValidationError):
        TargetAnalysis(
            target_column="churn",
            positive_class="yes",
            class_counts={"no": 50, "yes": 50},
            positive_ratio=0.5,
            imbalance_ratio=1.2,
            imbalance_severity="balanced",
        )
