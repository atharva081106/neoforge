"""Verified inference execution, schema checks, and standalone deployment packaging (Phase 9)."""

from __future__ import annotations

import io
import math
import numbers
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from pydantic import ValidationError
from threadpoolctl import threadpool_limits

from neuroforge.domain.errors import ArtifactIntegrityError, DatasetValidationError, TrainingError
from neuroforge.domain.registry_models import (
    DeploymentPackageManifest,
    FeatureFieldSpec,
    PredictionResult,
    RegisteredModelVersion,
    RegistryStage,
)
from neuroforge.ml.trainer import predict_positive_probabilities
from neuroforge.storage.artifacts import _resolve_safe_artifact_path
from neuroforge.storage.experiment_store import atomic_write_json, atomic_write_text
from neuroforge.storage.registry import ModelRegistry, _atomic_write_bytes, _verify_and_read_file

_UNIT_INTERVAL_EPS = 1e-12


def _is_missing_scalar(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    try:
        res = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return isinstance(res, (bool, np.bool_)) and bool(res)


def _coerce_numeric_value(val: Any, col: str, row_idx: int) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise DatasetValidationError(
            f"Inference record[{row_idx}]['{col}'] expects numeric value; got bool ({val!r})."
        )
    if isinstance(val, numbers.Real):
        num = float(val)
    elif isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            raise DatasetValidationError(
                f"Inference record[{row_idx}]['{col}'] expects numeric value; got empty string."
            )
        try:
            num = float(stripped)
        except ValueError as exc:
            raise DatasetValidationError(
                f"Inference record[{row_idx}]['{col}'] expects numeric value; got {val!r}."
            ) from exc
    else:
        raise DatasetValidationError(
            f"Inference record[{row_idx}]['{col}'] expects numeric value; got {type(val).__name__}."
        )
    if not math.isfinite(num):
        raise DatasetValidationError(
            f"Inference record[{row_idx}]['{col}'] must be finite; got {num!r}."
        )
    return num


def _coerce_boolean_value(val: Any, col: str, row_idx: int) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, numbers.Integral) and int(val) in (0, 1):
        return bool(int(val))
    if isinstance(val, str):
        lowered = val.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    raise DatasetValidationError(
        f"Inference record[{row_idx}]['{col}'] expects boolean value; got {val!r}."
    )


def _coerce_categorical_value(val: Any, col: str, row_idx: int) -> str:
    if isinstance(val, (dict, list, tuple, set)):
        raise DatasetValidationError(
            f"Inference record[{row_idx}]['{col}'] expects scalar categorical value; "
            f"got {type(val).__name__}."
        )
    return str(val)


def validate_inference_records(
    records: Sequence[Mapping[str, Any]],
    feature_schema: Sequence[FeatureFieldSpec],
) -> pd.DataFrame:
    """Strictly validate inference records against feature_schema and return ordered DataFrame."""
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
        raise DatasetValidationError("records must be a non-empty list/sequence of JSON objects.")
    if not feature_schema:
        raise DatasetValidationError("feature_schema must contain at least one FeatureFieldSpec.")

    expected_cols = [field.name for field in feature_schema]
    expected_set = set(expected_cols)
    columns_data: dict[str, list[Any]] = {col: [] for col in expected_cols}

    for row_idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise DatasetValidationError(
                f"Inference record[{row_idx}] must be an object/mapping; got {type(rec).__name__}."
            )
        keys = {str(k) for k in rec}
        missing = [col for col in expected_cols if col not in rec]
        if missing:
            raise DatasetValidationError(
                f"Inference record[{row_idx}] is missing required feature(s): {missing}."
            )
        extra = sorted(k for k in keys if k not in expected_set)
        if extra:
            raise DatasetValidationError(
                f"Inference record[{row_idx}] contains unexpected extra feature(s): {extra}."
            )

        for field in feature_schema:
            raw_val = rec[field.name]
            if _is_missing_scalar(raw_val):
                if not field.nullable:
                    raise DatasetValidationError(
                        f"Inference record[{row_idx}]['{field.name}'] cannot be null/missing."
                    )
                columns_data[field.name].append(np.nan)
                continue

            if field.role == "numeric":
                columns_data[field.name].append(_coerce_numeric_value(raw_val, field.name, row_idx))
            elif field.role == "boolean":
                columns_data[field.name].append(_coerce_boolean_value(raw_val, field.name, row_idx))
            else:
                columns_data[field.name].append(
                    _coerce_categorical_value(raw_val, field.name, row_idx)
                )

    frame_dict: dict[str, pd.Series] = {}
    for field in feature_schema:
        values = columns_data[field.name]
        if field.role == "numeric":
            frame_dict[field.name] = pd.Series(values, dtype="float64")
        else:
            # Keep object dtype for categorical strings/NaN and nullable boolean scalar inputs.
            frame_dict[field.name] = pd.Series(values, dtype="object")
    return pd.DataFrame(frame_dict, columns=expected_cols)


def _predict_onnx_from_bytes(
    *,
    preprocessor_bytes: bytes,
    onnx_bytes: bytes,
    X_df: pd.DataFrame,
    thread_count: int,
) -> list[float]:
    try:
        preprocessor = joblib.load(io.BytesIO(preprocessor_bytes))
    except Exception as exc:
        raise ArtifactIntegrityError(
            f"Failed to deserialize verified ONNX preprocessor: {exc}"
        ) from exc

    if not hasattr(preprocessor, "transform"):
        raise TrainingError("Loaded ONNX preprocessor artifact must expose transform().")

    with threadpool_limits(limits=thread_count):
        transformed = preprocessor.transform(X_df)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        X_f32 = np.ascontiguousarray(np.asarray(transformed, dtype=np.float32), dtype=np.float32)

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = thread_count
        sess_options.inter_op_num_threads = 1

        session = ort.InferenceSession(
            onnx_bytes,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        inputs = session.get_inputs()
        if not inputs:
            raise TrainingError("ONNX model exposes no input tensors.")
        outputs = session.run(None, {inputs[0].name: X_f32})

    output_names = [out.name for out in session.get_outputs()]
    if "probabilities" in output_names:
        prob_idx = output_names.index("probabilities")
    elif len(outputs) > 1:
        prob_idx = 1
    elif len(outputs) == 1:
        prob_idx = 0
    else:
        raise TrainingError("ONNX model produced no outputs.")

    prob_matrix = np.asarray(outputs[prob_idx], dtype=np.float64)
    if prob_matrix.ndim != 2 or prob_matrix.shape[1] < 2:
        raise TrainingError(
            f"Unexpected ONNX probability output shape {prob_matrix.shape!r}; expected (N, >=2)."
        )

    probs: list[float] = []
    for idx, raw_prob in enumerate(prob_matrix[:, 1]):
        prob = float(raw_prob)
        if not math.isfinite(prob):
            raise TrainingError(f"Non-finite ONNX probability at row {idx}: {prob!r}.")
        if -_UNIT_INTERVAL_EPS <= prob < 0.0:
            prob = 0.0
        elif 1.0 < prob <= 1.0 + _UNIT_INTERVAL_EPS:
            prob = 1.0
        elif not (0.0 <= prob <= 1.0):
            raise TrainingError(f"ONNX probability out of [0.0, 1.0] at row {idx}: {prob!r}.")
        probs.append(prob)
    return probs


def _predict_from_verified_artifacts(
    *,
    base_dir: Path,
    model_name: str,
    model_version: str,
    stage: RegistryStage,
    runtime_backend: Literal["joblib", "onnx_runtime"],
    positive_class: str,
    threshold: float,
    feature_schema: Sequence[FeatureFieldSpec],
    artifact_files: Mapping[str, str],
    records: Sequence[Mapping[str, Any]],
    thread_count: int,
) -> PredictionResult:
    if thread_count < 1 or thread_count > 32:
        raise DatasetValidationError("thread_count must be between 1 and 32.")

    X_df = validate_inference_records(records, feature_schema)
    verified_bytes: dict[str, bytes] = {
        rel_path: _verify_and_read_file(base_dir, rel_path, expected_sha)
        for rel_path, expected_sha in artifact_files.items()
    }

    if runtime_backend == "joblib":
        joblib_keys = [key for key in verified_bytes if key.endswith(".joblib")]
        if len(joblib_keys) != 1:
            raise ArtifactIntegrityError(
                f"Expected exactly 1 joblib artifact for joblib runtime; found {joblib_keys}."
            )
        try:
            pipeline = joblib.load(io.BytesIO(verified_bytes[joblib_keys[0]]))
        except Exception as exc:
            raise ArtifactIntegrityError(
                f"Failed to deserialize verified joblib pipeline '{joblib_keys[0]}': {exc}"
            ) from exc
        with threadpool_limits(limits=thread_count):
            probabilities = predict_positive_probabilities(pipeline, X_df, positive_label=1)
    else:
        pre_key = next(
            (key for key in verified_bytes if key.endswith("preprocessor.joblib")),
            None,
        )
        onnx_key = next((key for key in verified_bytes if key.endswith(".onnx")), None)
        if pre_key is None or onnx_key is None:
            raise ArtifactIntegrityError(
                "onnx_runtime backend requires both preprocessor.joblib and a .onnx model file."
            )
        probabilities = _predict_onnx_from_bytes(
            preprocessor_bytes=verified_bytes[pre_key],
            onnx_bytes=verified_bytes[onnx_key],
            X_df=X_df,
            thread_count=thread_count,
        )

    predicted_binary = [1 if prob >= threshold else 0 for prob in probabilities]
    predicted_labels = [
        positive_class if label == 1 else f"not_{positive_class}" for label in predicted_binary
    ]
    return PredictionResult(
        model_name=model_name,
        model_version=model_version,
        stage=stage,
        runtime_used=runtime_backend,
        positive_class=positive_class,
        threshold_used=threshold,
        probabilities=probabilities,
        predicted_binary=predicted_binary,
        predicted_labels=predicted_labels,
    )


def predict_with_registered_model(
    registry: ModelRegistry,
    model_name: str,
    records: Sequence[Mapping[str, Any]],
    *,
    version: str | None = None,
    stage: RegistryStage | None = None,
    thread_count: int = 1,
) -> PredictionResult:
    """Verify SHA-256 digests and run strict schema-checked inference on a registered model."""
    if version is not None:
        entry: RegisteredModelVersion = registry.get_model_version(model_name, version)
    else:
        entry = registry.get_stage_version(model_name, stage or RegistryStage.PRODUCTION)

    v_dir = registry.version_dir(entry.model_name, entry.version)
    return _predict_from_verified_artifacts(
        base_dir=v_dir,
        model_name=entry.model_name,
        model_version=entry.version,
        stage=entry.stage,
        runtime_backend=entry.runtime_backend,
        positive_class=entry.positive_class,
        threshold=entry.threshold,
        feature_schema=entry.feature_schema,
        artifact_files=entry.artifact_files,
        records=records,
        thread_count=thread_count,
    )


def predict_with_bundle_dir(
    bundle_dir: Path,
    records: Sequence[Mapping[str, Any]],
    *,
    thread_count: int = 1,
) -> PredictionResult:
    """Load deployment_manifest.json, verify SHA-256 artifacts, and run inference."""
    root = Path(bundle_dir)
    manifest_path = root / "deployment_manifest.json"
    if not manifest_path.is_file():
        raise ArtifactIntegrityError(f"deployment_manifest.json not found in '{root}'.")
    try:
        manifest = DeploymentPackageManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeDecodeError, ValidationError) as exc:
        raise ArtifactIntegrityError(
            f"Failed to validate deployment_manifest.json in '{root}': {exc}"
        ) from exc

    return _predict_from_verified_artifacts(
        base_dir=root,
        model_name=manifest.model_name,
        model_version=manifest.version,
        stage=manifest.stage,
        runtime_backend=manifest.runtime_backend,
        positive_class=manifest.positive_class,
        threshold=manifest.threshold,
        feature_schema=manifest.feature_schema,
        artifact_files=manifest.artifact_files,
        records=records,
        thread_count=thread_count,
    )


def _render_standalone_serve_script() -> str:
    return '''"""Standalone NeuroForge deployment package inference entrypoint."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import json
import math
import numbers
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

_BUNDLE_DIR = Path(__file__).resolve().parent


def _resolve_safe_path(base_dir: Path, relative_path: str) -> Path:
    if not relative_path or relative_path.startswith(("/", "\\\\")) or ":" in relative_path:
        raise ValueError(f"Unsafe artifact path: {relative_path!r}")
    candidate = (base_dir.resolve() / relative_path).resolve()
    if candidate == base_dir.resolve() or not candidate.is_relative_to(base_dir.resolve()):
        raise ValueError(f"Artifact path escapes bundle directory: {relative_path!r}")
    return candidate


def _verify_and_read(base_dir: Path, rel_path: str, expected_sha256: str) -> bytes:
    path = _resolve_safe_path(base_dir, rel_path)
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if not hmac.compare_digest(actual.lower(), expected_sha256.lower()):
        raise RuntimeError(
            f"SHA-256 verification failed for '{path}': expected {expected_sha256}, found {actual}."
        )
    return raw


def _validate_records(
    records: list[dict[str, Any]],
    feature_schema: list[dict[str, Any]],
) -> pd.DataFrame:
    if not isinstance(records, list) or not records:
        raise ValueError("Input must be a non-empty JSON list of feature records.")
    expected_cols = [item["name"] for item in feature_schema]
    expected_set = set(expected_cols)
    cols_data: dict[str, list[Any]] = {name: [] for name in expected_cols}

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"Record {idx} must be a JSON object.")
        missing = [c for c in expected_cols if c not in rec]
        extra = sorted(str(k) for k in rec if k not in expected_set)
        if missing or extra:
            raise ValueError(f"Record {idx} schema mismatch: missing={missing}, extra={extra}.")
        for field in feature_schema:
            name = field["name"]
            role = field["role"]
            val = rec[name]
            if val is None or (isinstance(val, float) and math.isnan(val)):
                if not field.get("nullable", True):
                    raise ValueError(f"Record {idx}['{name}'] cannot be null.")
                cols_data[name].append(np.nan)
            elif role == "numeric":
                if isinstance(val, bool) or not isinstance(val, numbers.Real):
                    raise ValueError(f"Record {idx}['{name}'] requires finite numeric value.")
                fval = float(val)
                if not math.isfinite(fval):
                    raise ValueError(f"Record {idx}['{name}'] requires finite numeric value.")
                cols_data[name].append(fval)
            elif role == "boolean":
                if isinstance(val, bool):
                    cols_data[name].append(val)
                elif isinstance(val, int) and val in (0, 1):
                    cols_data[name].append(bool(val))
                else:
                    raise ValueError(f"Record {idx}['{name}'] requires boolean value.")
            else:
                cols_data[name].append(str(val))

    frame_dict: dict[str, pd.Series] = {}
    for field in feature_schema:
        name = field["name"]
        dtype = "float64" if field["role"] == "numeric" else "object"
        frame_dict[name] = pd.Series(cols_data[name], dtype=dtype)
    return pd.DataFrame(frame_dict, columns=expected_cols)


def predict_records(
    records: list[dict[str, Any]],
    bundle_dir: Path = _BUNDLE_DIR,
) -> dict[str, Any]:
    manifest = json.loads((bundle_dir / "deployment_manifest.json").read_text(encoding="utf-8"))
    verified = {
        rel_path: _verify_and_read(bundle_dir, rel_path, sha)
        for rel_path, sha in manifest["artifact_files"].items()
    }
    X_df = _validate_records(records, manifest["feature_schema"])
    backend = manifest["runtime_backend"]
    if backend == "joblib":
        key = next(k for k in verified if k.endswith(".joblib"))
        pipeline = joblib.load(io.BytesIO(verified[key]))
        classes = list(getattr(pipeline, "classes_", []))
        pos_idx = classes.index(1)
        probs = [float(p) for p in pipeline.predict_proba(X_df)[:, pos_idx]]
    else:
        import onnxruntime as ort

        pre_key = next(k for k in verified if k.endswith("preprocessor.joblib"))
        onnx_key = next(k for k in verified if k.endswith(".onnx"))
        preprocessor = joblib.load(io.BytesIO(verified[pre_key]))
        transformed = preprocessor.transform(X_df)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        X_f32 = np.ascontiguousarray(np.asarray(transformed, dtype=np.float32), dtype=np.float32)
        sess = ort.InferenceSession(verified[onnx_key], providers=["CPUExecutionProvider"])
        outputs = sess.run(None, {sess.get_inputs()[0].name: X_f32})
        out_names = [o.name for o in sess.get_outputs()]
        if "probabilities" in out_names:
            p_idx = out_names.index("probabilities")
        elif len(outputs) > 1:
            p_idx = 1
        else:
            raise RuntimeError("ONNX model produced no probabilities output tensor.")
        probs = [float(p) for p in np.asarray(outputs[p_idx], dtype=np.float64)[:, 1]]

    threshold = float(manifest["threshold"])
    pos_class = str(manifest["positive_class"])
    pred_bin = [1 if p >= threshold else 0 for p in probs]
    pred_labels = [pos_class if b == 1 else f"not_{pos_class}" for b in pred_bin]
    return {
        "model_name": manifest["model_name"],
        "model_version": manifest["version"],
        "stage": manifest["stage"],
        "runtime_used": backend,
        "positive_class": pos_class,
        "threshold_used": threshold,
        "probabilities": probs,
        "predicted_binary": pred_bin,
        "predicted_labels": pred_labels,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run SHA-256 verified NeuroForge bundle inference."
    )
    parser.add_argument("--input", type=Path, help="Path to JSON input file (list of objects).")
    parser.add_argument("--records-json", type=str, help="Inline JSON list of feature objects.")
    args = parser.parse_args(argv)

    if args.input is not None:
        records = json.loads(args.input.read_text(encoding="utf-8"))
    elif args.records_json is not None:
        records = json.loads(args.records_json)
    else:
        records = json.load(sys.stdin)

    if isinstance(records, dict):
        records = [records]
    result = predict_records(records)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _render_bundle_readme(manifest: DeploymentPackageManifest) -> str:
    artifact_lines = "\n".join(
        f"- `{path}` (sha256: `{sha}`)" for path, sha in manifest.artifact_files.items()
    )
    feature_lines = "\n".join(
        f"- `{field.name}`: role=`{field.role}`, dtype=`{field.dtype}`, nullable=`{field.nullable}`"
        for field in manifest.feature_schema
    )
    return (
        f"# NeuroForge Deployment Bundle: {manifest.model_name} ({manifest.version})\n\n"
        f"- **Stage:** `{manifest.stage.value}`\n"
        f"- **Runtime Backend:** `{manifest.runtime_backend}`\n"
        f"- **Positive Class:** `{manifest.positive_class}` "
        f"(decision threshold `{manifest.threshold:.4f}`)\n"
        f"- **Python Version:** `{manifest.python_version}`\n\n"
        f"## Integrity Notice\n\n{manifest.trust_notice}\n\n"
        f"## Verified Artifacts\n\n{artifact_lines}\n\n"
        f"## Expected Feature Schema\n\n{feature_lines}\n\n"
        f"## Run Standalone Prediction\n\n"
        f"```powershell\npython serve_predict.py --input sample_records.json\n```\n"
    )


def export_deployment_package(
    registry: ModelRegistry,
    model_name: str,
    output_dir: Path,
    *,
    version: str | None = None,
    stage: RegistryStage | None = None,
) -> tuple[Path, DeploymentPackageManifest]:
    """Export a self-contained, SHA-256 verified deployment bundle to output_dir."""
    if version is not None:
        entry = registry.get_model_version(model_name, version)
    else:
        entry = registry.get_stage_version(model_name, stage or RegistryStage.PRODUCTION)

    verified_bytes = registry.verify_registered_version(entry)
    bundle_dir = Path(output_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    for rel_path, payload in verified_bytes.items():
        dest_path = _resolve_safe_artifact_path(bundle_dir, rel_path)
        _atomic_write_bytes(dest_path, payload)

    manifest = DeploymentPackageManifest(
        model_name=entry.model_name,
        version=entry.version,
        stage=entry.stage,
        runtime_backend=entry.runtime_backend,
        positive_class=entry.positive_class,
        threshold=entry.threshold,
        feature_schema=list(entry.feature_schema),
        artifact_files=dict(entry.artifact_files),
        python_version=entry.python_version,
        package_versions=dict(entry.package_versions),
        trust_notice=entry.trust_notice,
        created_at_utc=datetime.now(UTC).isoformat(),
    )
    atomic_write_json(bundle_dir / "deployment_manifest.json", manifest)
    atomic_write_text(bundle_dir / "serve_predict.py", _render_standalone_serve_script())
    atomic_write_text(bundle_dir / "README.md", _render_bundle_readme(manifest))
    return bundle_dir, manifest
