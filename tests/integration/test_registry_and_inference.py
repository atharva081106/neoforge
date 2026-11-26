"""Integration tests for Phase 9 registry lifecycle, tamper checks, inference, and packaging."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from neuroforge.app.runner import run_experiment_suite
from neuroforge.domain.config import (
    DatasetConfig,
    ExecutionConfig,
    ObjectiveConfig,
    RunConfig,
    SplitConfig,
)
from neuroforge.domain.errors import (
    ArtifactIntegrityError,
    DatasetValidationError,
    PersistenceError,
)
from neuroforge.domain.registry_models import RegistryStage
from neuroforge.ml.inference import (
    export_deployment_package,
    predict_with_bundle_dir,
    predict_with_registered_model,
)
from neuroforge.storage.registry import ModelRegistry

FIXTURE_CSV = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_churn.csv"


def _make_config(
    tmp_path: Path,
    *,
    models: list[str],
    run_benchmarks: bool = True,
) -> RunConfig:
    return RunConfig(
        dataset=DatasetConfig(
            path=str(FIXTURE_CSV),
            target="churn",
            positive_class="yes",
            max_file_size_mb=50.0,
        ),
        split=SplitConfig(strategy="stratified_random", seed=42, acknowledge_iid=True),
        objective=ObjectiveConfig(
            metric="recall",
            direction="maximize",
            threshold=0.5,
            constraints=[],
        ),
        execution=ExecutionConfig(
            models=models,
            seed=42,
            n_jobs=1,
            output_dir=str(tmp_path / "artifacts"),
            benchmark_enabled=run_benchmarks,
        ),
    )


def _sample_records_from_csv(n: int = 3) -> list[dict[str, object]]:
    df = pd.read_csv(FIXTURE_CSV).drop(columns=["churn"]).head(n)
    return df.to_dict(orient="records")


def test_registry_register_promote_rollback_and_tamper_rejection(tmp_path: Path) -> None:
    config = _make_config(tmp_path, models=["logistic_regression"], run_benchmarks=True)
    output = run_experiment_suite(config)
    selected_id = output.summary.selection.selected_experiment_id
    assert selected_id is not None
    exp_dir = output.suite_dir / "experiments" / selected_id

    registry = ModelRegistry(tmp_path / "registry")
    v1 = registry.register_experiment(
        exp_dir,
        model_name="churn-lr",
        runtime_preference="joblib",
        promote=False,
    )
    assert v1.version == "v1"
    assert v1.stage == RegistryStage.STAGING

    v2 = registry.register_experiment(
        exp_dir,
        model_name="churn-lr",
        runtime_preference="joblib",
        promote=True,
    )
    assert v2.version == "v2"
    assert v2.stage == RegistryStage.PRODUCTION

    # Promoting v1 archives v2 cleanly without retraining.
    promoted_v1 = registry.promote_version("churn-lr", "v1")
    assert promoted_v1.stage == RegistryStage.PRODUCTION
    assert registry.get_model_version("churn-lr", "v2").stage == RegistryStage.ARCHIVED

    # Rollback without explicit version restores v2 back to PRODUCTION and archives v1.
    rolled = registry.rollback_model("churn-lr")
    assert rolled.version == "v2"
    assert rolled.stage == RegistryStage.PRODUCTION
    assert registry.get_model_version("churn-lr", "v1").stage == RegistryStage.ARCHIVED

    # Tampering with v1 artifact blocks promote and prediction via SHA-256 mismatch.
    v1_dir = registry.version_dir("churn-lr", "v1")
    tamper_rel = next(iter(promoted_v1.artifact_files))
    (v1_dir / tamper_rel).write_bytes(b"corrupted-model-bytes")
    with pytest.raises(ArtifactIntegrityError, match="SHA-256"):
        registry.promote_version("churn-lr", "v1")
    with pytest.raises(ArtifactIntegrityError, match="SHA-256"):
        predict_with_registered_model(
            registry,
            "churn-lr",
            _sample_records_from_csv(),
            version="v1",
        )


def test_registry_rejects_path_traversal_and_pre_registration_tampering(tmp_path: Path) -> None:
    config = _make_config(tmp_path, models=["logistic_regression"], run_benchmarks=False)
    output = run_experiment_suite(config)
    selected_id = output.summary.selection.selected_experiment_id
    assert selected_id is not None
    exp_dir = output.suite_dir / "experiments" / selected_id

    registry = ModelRegistry(tmp_path / "registry")
    with pytest.raises(PersistenceError, match="traversal"):
        registry.register_experiment(exp_dir, model_name="../escape")
    with pytest.raises(PersistenceError, match="traversal"):
        registry.register_experiment(exp_dir, model_name="safe", version="v1/../../bad")

    # Corrupt source model artifact before registration -> pre-registration check rejects it.
    (exp_dir / "model.joblib").write_bytes(b"tampered-source-artifact")
    with pytest.raises(ArtifactIntegrityError, match="mismatch"):
        registry.register_experiment(exp_dir, model_name="safe")


def test_inference_schema_enforcement_and_joblib_vs_onnx_parity(tmp_path: Path) -> None:
    config = _make_config(tmp_path, models=["logistic_regression"], run_benchmarks=True)
    output = run_experiment_suite(config)
    selected_id = output.summary.selection.selected_experiment_id
    assert selected_id is not None
    exp_dir = output.suite_dir / "experiments" / selected_id

    registry = ModelRegistry(tmp_path / "registry")
    reg_joblib = registry.register_experiment(
        exp_dir,
        model_name="churn-parity",
        version="v-joblib",
        runtime_preference="joblib",
        promote=False,
    )
    reg_onnx = registry.register_experiment(
        exp_dir,
        model_name="churn-parity",
        version="v-onnx",
        runtime_preference="onnx_runtime",
        promote=True,
    )
    assert reg_joblib.runtime_backend == "joblib"
    assert reg_onnx.runtime_backend == "onnx_runtime"

    records = _sample_records_from_csv(4)
    res_joblib = predict_with_registered_model(
        registry, "churn-parity", records, version="v-joblib"
    )
    res_onnx = predict_with_registered_model(
        registry, "churn-parity", records, stage=RegistryStage.PRODUCTION
    )
    assert res_joblib.runtime_used == "joblib"
    assert res_onnx.runtime_used == "onnx_runtime"
    assert len(res_joblib.probabilities) == 4
    for p_jb, p_ox in zip(res_joblib.probabilities, res_onnx.probabilities, strict=True):
        assert abs(p_jb - p_ox) < 1e-4

    # Strict schema validation errors: missing column, extra unknown column, bool passed as numeric
    missing_rec = dict(records[0])
    first_col = reg_onnx.feature_schema[0].name
    del missing_rec[first_col]
    with pytest.raises(DatasetValidationError, match="missing"):
        predict_with_registered_model(registry, "churn-parity", [missing_rec])

    extra_rec = dict(records[0])
    extra_rec["rogue_column"] = 123
    with pytest.raises(DatasetValidationError, match="extra"):
        predict_with_registered_model(registry, "churn-parity", [extra_rec])

    numeric_col = next(f.name for f in reg_onnx.feature_schema if f.role == "numeric")
    bad_type_rec = dict(records[0])
    bad_type_rec[numeric_col] = True
    with pytest.raises(DatasetValidationError, match="bool"):
        predict_with_registered_model(registry, "churn-parity", [bad_type_rec])


def test_export_deployment_package_and_standalone_execution(tmp_path: Path) -> None:
    config = _make_config(tmp_path, models=["logistic_regression"], run_benchmarks=True)
    output = run_experiment_suite(config)
    selected_id = output.summary.selection.selected_experiment_id
    assert selected_id is not None
    exp_dir = output.suite_dir / "experiments" / selected_id

    registry = ModelRegistry(tmp_path / "registry")
    registry.register_experiment(
        exp_dir,
        model_name="churn-prod",
        runtime_preference="auto",
        promote=True,
    )

    bundle_dir, manifest = export_deployment_package(
        registry,
        "churn-prod",
        tmp_path / "deploy_bundle",
    )
    assert (bundle_dir / "deployment_manifest.json").is_file()
    assert (bundle_dir / "serve_predict.py").is_file()
    assert (bundle_dir / "README.md").is_file()

    records = _sample_records_from_csv(3)
    in_proc = predict_with_bundle_dir(bundle_dir, records)
    assert len(in_proc.probabilities) == 3

    sample_input = tmp_path / "sample.json"
    sample_input.write_text(json.dumps(records), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(bundle_dir / "serve_predict.py"), "--input", str(sample_input)],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_payload = json.loads(proc.stdout)
    assert cli_payload["model_name"] == manifest.model_name
    assert cli_payload["model_version"] == manifest.version
    assert cli_payload["predicted_binary"] == in_proc.predicted_binary
    for p1, p2 in zip(cli_payload["probabilities"], in_proc.probabilities, strict=True):
        assert abs(p1 - p2) < 1e-9
