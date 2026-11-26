"""Unit tests for Phase 9 domain registry models and strict schema validation."""

import pytest
from pydantic import ValidationError

from neuroforge.domain.registry_models import (
    DeploymentPackageManifest,
    FeatureFieldSpec,
    PredictionResult,
    RegisteredModelVersion,
    RegistryCatalog,
    RegistryStage,
)


def _sample_feature_schema() -> list[FeatureFieldSpec]:
    return [
        FeatureFieldSpec(name="tenure_months", dtype="int64", role="numeric", nullable=True),
        FeatureFieldSpec(name="is_autopay", dtype="bool", role="boolean", nullable=False),
        FeatureFieldSpec(name="plan_tier", dtype="object", role="categorical", nullable=True),
    ]


def test_registered_model_version_roundtrip_and_defaults() -> None:
    entry = RegisteredModelVersion(
        model_name="churn-classifier",
        version="v1",
        suite_id="suite_001",
        experiment_id="exp_001",
        model_family="logistic_regression",
        positive_class="Yes",
        threshold=0.5,
        runtime_backend="onnx_runtime",
        artifact_files={
            "optimized/preprocessor.joblib": "a" * 64,
            "optimized/model.onnx": "b" * 64,
        },
        feature_schema=_sample_feature_schema(),
        python_version="3.11.15",
        package_versions={"scikit-learn": "1.7.2"},
        validation_metrics={"recall": 0.82},
        created_at_utc="2026-11-26T00:00:00+00:00",
    )
    assert entry.stage == RegistryStage.STAGING
    catalog = RegistryCatalog(models={"churn-classifier": [entry]})
    loaded = RegistryCatalog.model_validate_json(catalog.model_dump_json())
    assert loaded.models["churn-classifier"][0].version == "v1"


@pytest.mark.parametrize("bad_threshold", [-0.1, 1.1, float("nan"), float("inf")])
def test_registered_model_version_rejects_invalid_threshold(bad_threshold: float) -> None:
    with pytest.raises(ValidationError):
        RegisteredModelVersion(
            model_name="churn",
            version="v1",
            suite_id="s1",
            experiment_id="e1",
            model_family="logistic_regression",
            positive_class="Yes",
            threshold=bad_threshold,
            artifact_files={"model.joblib": "a" * 64},
            feature_schema=_sample_feature_schema(),
            python_version="3.11.15",
            created_at_utc="2026-11-26T00:00:00+00:00",
        )


def test_registered_model_version_rejects_bad_schema_version_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        RegisteredModelVersion(
            schema_version="2.0",
            model_name="churn",
            version="v1",
            suite_id="s1",
            experiment_id="e1",
            model_family="logistic_regression",
            positive_class="Yes",
            threshold=0.5,
            artifact_files={"model.joblib": "a" * 64},
            feature_schema=_sample_feature_schema(),
            python_version="3.11.15",
            created_at_utc="2026-11-26T00:00:00+00:00",
        )

    with pytest.raises(ValidationError):
        DeploymentPackageManifest(
            model_name="churn",
            version="v1",
            stage=RegistryStage.PRODUCTION,
            runtime_backend="joblib",
            positive_class="Yes",
            threshold=0.5,
            feature_schema=_sample_feature_schema(),
            artifact_files={"model.joblib": "a" * 64},
            python_version="3.11.15",
            created_at_utc="2026-11-26T00:00:00+00:00",
            unexpected="forbid",  # type: ignore[call-arg]
        )


def test_prediction_result_validates_fields() -> None:
    res = PredictionResult(
        model_name="churn",
        model_version="v1",
        stage=RegistryStage.PRODUCTION,
        runtime_used="joblib",
        positive_class="Yes",
        threshold_used=0.5,
        probabilities=[0.8, 0.2],
        predicted_binary=[1, 0],
        predicted_labels=["Yes", "not_Yes"],
    )
    assert res.predicted_binary == [1, 0]
