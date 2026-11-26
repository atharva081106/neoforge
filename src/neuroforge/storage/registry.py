"""Versioned local artifact registry with SHA-256 verification and atomic catalog (Phase 9)."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from neuroforge.domain.benchmark import BenchmarkComparisonReport
from neuroforge.domain.errors import ArtifactIntegrityError, PersistenceError
from neuroforge.domain.experiment import ExperimentRecord, ExperimentStatus
from neuroforge.domain.registry_models import (
    FeatureFieldSpec,
    RegisteredModelVersion,
    RegistryCatalog,
    RegistryStage,
)
from neuroforge.storage.artifacts import (
    _resolve_safe_artifact_path,
    load_artifact_manifest,
    load_verified_model_artifact,
)
from neuroforge.storage.experiment_store import atomic_write_json, load_experiment_record

_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_REGISTERABLE_STATUSES: frozenset[ExperimentStatus] = frozenset(
    {
        ExperimentStatus.COMPLETED,
        ExperimentStatus.EVALUATED,
        ExperimentStatus.SELECTED,
        ExperimentStatus.REJECTED,
    }
)


def validate_registry_identifier(value: str, field_name: str) -> str:
    """Validate model_name or version identifier strictly against path traversal."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise PersistenceError(
            f"{field_name} must be a non-empty string without leading/trailing whitespace."
        )
    if (
        "\x00" in value
        or "/" in value
        or "\\" in value
        or ":" in value
        or ".." in value
        or value in {".", ".."}
    ):
        raise PersistenceError(
            f"Invalid {field_name} '{value}': path separators, drive letters, "
            "and traversal are forbidden."
        )
    if not _IDENTIFIER_PATTERN.fullmatch(value):
        raise PersistenceError(
            f"Invalid {field_name} '{value}': must start with alphanumeric and contain only "
            "alphanumeric, '.', '_', or '-' characters (max 128)."
        )
    return value


def _compute_bytes_sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    """Atomically write raw bytes via temp file + fsync + os.replace."""
    target_path = Path(target)
    tmp_path: Path | None = None
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(payload)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target_path)
    except Exception as exc:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise PersistenceError(
            f"Failed to atomically write artifact '{target_path}': {exc}"
        ) from exc


def _verify_and_read_file(base_dir: Path, relative_path: str, expected_sha256: str) -> bytes:
    """Verify relative_path safety, regular file presence, and SHA-256 digest in memory."""
    safe_path = _resolve_safe_artifact_path(base_dir, relative_path)
    if not safe_path.exists() or not safe_path.is_file():
        raise ArtifactIntegrityError(
            f"Expected artifact file does not exist or is not a regular file: '{safe_path}'."
        )
    try:
        raw_bytes = safe_path.read_bytes()
    except OSError as exc:
        raise ArtifactIntegrityError(
            f"Failed to read artifact '{safe_path}' for SHA-256 verification: {exc}"
        ) from exc

    actual_sha256 = _compute_bytes_sha256(raw_bytes)
    if not hmac.compare_digest(actual_sha256.lower(), expected_sha256.lower()):
        raise ArtifactIntegrityError(
            f"Artifact SHA-256 mismatch for '{safe_path}': "
            f"expected {expected_sha256}, found {actual_sha256}."
        )
    return raw_bytes


def _extract_target_column(record: ExperimentRecord) -> str | None:
    run_cfg = record.config_snapshot.get("run_config")
    if isinstance(run_cfg, dict):
        dataset_cfg = run_cfg.get("dataset")
        if isinstance(dataset_cfg, dict):
            target = dataset_cfg.get("target") or dataset_cfg.get("target_column")
            if isinstance(target, str) and target.strip():
                return target
    return None


def _build_feature_schema(record: ExperimentRecord) -> list[FeatureFieldSpec]:
    """Build ordered input FeatureFieldSpec contract from preprocessing_summary and fingerprint."""
    pre = record.preprocessing_summary or {}
    numeric_cols = set(str(c) for c in pre.get("numeric_columns", []))
    boolean_cols = set(str(c) for c in pre.get("boolean_columns", []))
    categorical_cols = set(str(c) for c in pre.get("categorical_columns", []))
    target_col = _extract_target_column(record)
    dtypes = record.dataset_fingerprint.dtypes

    schema: list[FeatureFieldSpec] = []
    known_role_cols = numeric_cols | boolean_cols | categorical_cols
    for col in record.dataset_fingerprint.columns:
        if target_col is not None and col == target_col:
            continue
        if known_role_cols and col not in known_role_cols:
            continue
        if col in boolean_cols:
            role: Literal["numeric", "boolean", "categorical"] = "boolean"
        elif col in numeric_cols:
            role = "numeric"
        elif col in categorical_cols:
            role = "categorical"
        else:
            dtype_str = str(dtypes.get(col, "object")).lower()
            if "bool" in dtype_str:
                role = "boolean"
            elif any(tok in dtype_str for tok in ("int", "float", "uint")):
                role = "numeric"
            else:
                role = "categorical"
        schema.append(
            FeatureFieldSpec(
                name=col,
                dtype=str(dtypes.get(col, "object")),
                role=role,
                nullable=True,
            )
        )

    if not schema:
        raise PersistenceError(
            f"Cannot build non-empty feature_schema for experiment '{record.experiment_id}'."
        )
    return schema


def _next_auto_version(existing_versions: list[RegisteredModelVersion]) -> str:
    max_num = 0
    existing_ids = {item.version for item in existing_versions}
    for item in existing_versions:
        match = re.fullmatch(r"v(\d+)", item.version)
        if match:
            max_num = max(max_num, int(match.group(1)))
    candidate_num = max_num + 1
    while f"v{candidate_num}" in existing_ids:
        candidate_num += 1
    return f"v{candidate_num}"


def _resolve_source_artifacts(
    exp_dir: Path,
    record: ExperimentRecord,
    *,
    runtime_preference: Literal["auto", "joblib", "onnx_runtime"],
) -> tuple[Literal["joblib", "onnx_runtime"], dict[str, bytes], dict[str, str]]:
    """Verify source artifacts against experiment/benchmark manifests before registration."""
    artifact_manifest = load_artifact_manifest(exp_dir)
    if record.artifact_manifest is None:
        raise PersistenceError(
            f"Experiment '{record.experiment_id}' has no recorded artifact_manifest."
        )
    if artifact_manifest.experiment_id != record.experiment_id:
        raise ArtifactIntegrityError(
            f"ArtifactManifest experiment_id '{artifact_manifest.experiment_id}' does not match "
            f"ExperimentRecord '{record.experiment_id}'."
        )
    if not hmac.compare_digest(
        artifact_manifest.sha256.lower(), record.artifact_manifest.sha256.lower()
    ):
        raise ArtifactIntegrityError(
            f"ArtifactManifest SHA-256 mismatch against ExperimentRecord "
            f"for '{record.experiment_id}'."
        )

    # Full deserialization + SHA-256 verification of the baseline artifact before copying anything.
    load_verified_model_artifact(exp_dir, artifact_manifest)
    baseline_bytes = _verify_and_read_file(
        exp_dir, artifact_manifest.relative_path, artifact_manifest.sha256
    )

    benchmark_report: BenchmarkComparisonReport | None = None
    bench_path = exp_dir / "benchmark_report.json"
    if bench_path.is_file():
        try:
            benchmark_report = BenchmarkComparisonReport.model_validate_json(
                bench_path.read_text(encoding="utf-8")
            )
        except (OSError, ValidationError) as exc:
            raise ArtifactIntegrityError(
                f"Failed to parse benchmark_report.json in '{exp_dir}': {exc}"
            ) from exc

    selected_backend: Literal["joblib", "onnx_runtime"] = "joblib"
    selected_artifacts_bytes: dict[str, bytes] = {artifact_manifest.relative_path: baseline_bytes}
    selected_hashes: dict[str, str] = {artifact_manifest.relative_path: artifact_manifest.sha256}

    if runtime_preference == "joblib":
        return selected_backend, selected_artifacts_bytes, selected_hashes

    onnx_outcome = None
    zlib_outcome = None
    if benchmark_report is not None:
        by_strategy = {item.strategy: item for item in benchmark_report.optimizations}
        if benchmark_report.best_accepted_variant in ("onnx_runtime", "onnx_dynamic_quantization"):
            candidate = by_strategy.get(benchmark_report.best_accepted_variant)
            if candidate is not None and candidate.accepted:
                onnx_outcome = candidate
        if onnx_outcome is None:
            candidate = by_strategy.get("onnx_runtime")
            if candidate is not None and candidate.accepted:
                onnx_outcome = candidate
        cand_zlib = by_strategy.get("joblib_zlib")
        if cand_zlib is not None and cand_zlib.accepted:
            zlib_outcome = cand_zlib

    if runtime_preference == "onnx_runtime":
        if onnx_outcome is None:
            raise ArtifactIntegrityError(
                f"Experiment '{record.experiment_id}' does not have an accepted ONNX Runtime "
                "optimization artifact in benchmark_report.json."
            )
        verified_bytes: dict[str, bytes] = {}
        verified_hashes: dict[str, str] = {}
        for rel_path, expected_sha in onnx_outcome.artifact_sha256s.items():
            verified_bytes[rel_path] = _verify_and_read_file(exp_dir, rel_path, expected_sha)
            verified_hashes[rel_path] = expected_sha
        if not verified_hashes:
            raise ArtifactIntegrityError("Accepted ONNX optimization reported no artifact_sha256s.")
        return "onnx_runtime", verified_bytes, verified_hashes

    # runtime_preference == "auto"
    if (
        benchmark_report is not None
        and benchmark_report.best_accepted_variant in ("onnx_runtime", "onnx_dynamic_quantization")
        and onnx_outcome is not None
        and onnx_outcome.artifact_sha256s
    ):
        verified_bytes = {}
        verified_hashes = {}
        for rel_path, expected_sha in onnx_outcome.artifact_sha256s.items():
            verified_bytes[rel_path] = _verify_and_read_file(exp_dir, rel_path, expected_sha)
            verified_hashes[rel_path] = expected_sha
        return "onnx_runtime", verified_bytes, verified_hashes

    if (
        benchmark_report is not None
        and benchmark_report.best_accepted_variant == "joblib_zlib"
        and zlib_outcome is not None
        and zlib_outcome.artifact_sha256s
    ):
        verified_bytes = {}
        verified_hashes = {}
        for rel_path, expected_sha in zlib_outcome.artifact_sha256s.items():
            verified_bytes[rel_path] = _verify_and_read_file(exp_dir, rel_path, expected_sha)
            verified_hashes[rel_path] = expected_sha
        return "joblib", verified_bytes, verified_hashes

    return selected_backend, selected_artifacts_bytes, selected_hashes


class ModelRegistry:
    """Local atomic model registry managing staged/production/archived SHA-256 verified bundles."""

    def __init__(self, registry_dir: Path) -> None:
        self.registry_dir = Path(registry_dir)
        self.catalog_path = self.registry_dir / "registry.json"

    def load_catalog(self) -> RegistryCatalog:
        """Load the registry catalog or return an empty catalog if none exists yet."""
        if not self.catalog_path.exists():
            return RegistryCatalog()
        try:
            raw_text = self.catalog_path.read_text(encoding="utf-8")
            return RegistryCatalog.model_validate_json(raw_text)
        except (OSError, UnicodeDecodeError, ValidationError) as exc:
            raise PersistenceError(
                f"Failed to load registry catalog '{self.catalog_path}': {exc}"
            ) from exc

    def _save_catalog(self, catalog: RegistryCatalog) -> None:
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.catalog_path, catalog)

    def version_dir(self, model_name: str, version: str) -> Path:
        """Return safe resolved directory path for a specific registered version."""
        safe_name = validate_registry_identifier(model_name, "model_name")
        safe_ver = validate_registry_identifier(version, "version")
        return self.registry_dir / safe_name / safe_ver

    def verify_registered_version(self, entry: RegisteredModelVersion) -> dict[str, bytes]:
        """Verify all artifact files belonging to a registered version via SHA-256."""
        v_dir = self.version_dir(entry.model_name, entry.version)
        if not v_dir.is_dir():
            raise ArtifactIntegrityError(f"Registered model version directory missing: '{v_dir}'.")
        verified: dict[str, bytes] = {}
        for rel_path, expected_sha in entry.artifact_files.items():
            verified[rel_path] = _verify_and_read_file(v_dir, rel_path, expected_sha)
        return verified

    def register_experiment(
        self,
        experiment_dir: Path,
        *,
        model_name: str,
        version: str | None = None,
        runtime_preference: Literal["auto", "joblib", "onnx_runtime"] = "auto",
        promote: bool = False,
    ) -> RegisteredModelVersion:
        """Verify source experiment artifacts, copy safely into registry, and optionally promote."""
        safe_name = validate_registry_identifier(model_name, "model_name")
        exp_dir = Path(experiment_dir)
        record = load_experiment_record(exp_dir / "experiment.json")
        if record.status not in _REGISTERABLE_STATUSES:
            raise PersistenceError(
                f"Experiment '{record.experiment_id}' has status '{record.status.value}' "
                "and cannot be registered."
            )
        if record.validation_report is None:
            raise PersistenceError(
                f"Experiment '{record.experiment_id}' has no validation_report "
                "and cannot be registered."
            )
        if record.model_family is None:
            raise PersistenceError(
                f"Experiment '{record.experiment_id}' has no model_family metadata."
            )

        catalog = self.load_catalog()
        existing_versions = list(catalog.models.get(safe_name, []))
        resolved_version = (
            validate_registry_identifier(version, "version")
            if version is not None
            else _next_auto_version(existing_versions)
        )
        if any(item.version == resolved_version for item in existing_versions):
            raise PersistenceError(
                f"Model '{safe_name}' version '{resolved_version}' already exists in registry."
            )

        runtime_backend, verified_bytes, artifact_hashes = _resolve_source_artifacts(
            exp_dir,
            record,
            runtime_preference=runtime_preference,
        )
        feature_schema = _build_feature_schema(record)
        artifact_manifest = load_artifact_manifest(exp_dir)

        v_dir = self.version_dir(safe_name, resolved_version)
        for rel_path, payload in verified_bytes.items():
            dest_path = _resolve_safe_artifact_path(v_dir, rel_path)
            _atomic_write_bytes(dest_path, payload)

        now_utc = datetime.now(UTC).isoformat()
        validation_metrics = {
            name: metric.value for name, metric in record.validation_report.metrics.items()
        }
        entry = RegisteredModelVersion(
            model_name=safe_name,
            version=resolved_version,
            stage=RegistryStage.STAGING,
            suite_id=record.suite_id,
            experiment_id=record.experiment_id,
            model_family=record.model_family,
            positive_class=record.validation_report.positive_class,
            threshold=record.validation_report.threshold,
            runtime_backend=runtime_backend,
            artifact_files=artifact_hashes,
            feature_schema=feature_schema,
            python_version=artifact_manifest.python_version,
            package_versions=dict(artifact_manifest.package_versions),
            validation_metrics=validation_metrics,
            benchmark_summary=(
                dict(record.benchmark_summary) if record.benchmark_summary is not None else None
            ),
            created_at_utc=now_utc,
            promoted_at_utc=None,
            trust_notice=artifact_manifest.trust_notice,
        )
        # Re-verify written artifacts inside registry directory before recording catalog entry.
        self.verify_registered_version(entry)

        existing_versions.append(entry)
        catalog.models[safe_name] = existing_versions
        self._save_catalog(catalog)

        if promote:
            return self.promote_version(safe_name, resolved_version)
        return entry

    def list_models(self, model_name: str | None = None) -> list[RegisteredModelVersion]:
        """List registered model versions, optionally filtered to one model_name."""
        catalog = self.load_catalog()
        if model_name is not None:
            safe_name = validate_registry_identifier(model_name, "model_name")
            return list(catalog.models.get(safe_name, []))
        results: list[RegisteredModelVersion] = []
        for name in sorted(catalog.models):
            results.extend(catalog.models[name])
        return results

    def get_model_version(self, model_name: str, version: str) -> RegisteredModelVersion:
        """Retrieve a specific registered version by exact model_name and version."""
        safe_name = validate_registry_identifier(model_name, "model_name")
        safe_ver = validate_registry_identifier(version, "version")
        catalog = self.load_catalog()
        for entry in catalog.models.get(safe_name, []):
            if entry.version == safe_ver:
                return entry
        raise PersistenceError(
            f"Registered model '{safe_name}' version '{safe_ver}' not found in registry."
        )

    def get_stage_version(
        self,
        model_name: str,
        stage: RegistryStage = RegistryStage.PRODUCTION,
    ) -> RegisteredModelVersion:
        """Retrieve the active version at the requested lifecycle stage."""
        safe_name = validate_registry_identifier(model_name, "model_name")
        catalog = self.load_catalog()
        matches = [entry for entry in catalog.models.get(safe_name, []) if entry.stage == stage]
        if not matches:
            raise PersistenceError(
                f"No registered version found for model '{safe_name}' at stage '{stage.value}'."
            )
        return matches[-1]

    def promote_version(self, model_name: str, version: str) -> RegisteredModelVersion:
        """Verify target version SHA-256 digests, archive prior PRODUCTION, and promote target."""
        safe_name = validate_registry_identifier(model_name, "model_name")
        safe_ver = validate_registry_identifier(version, "version")
        catalog = self.load_catalog()
        versions = list(catalog.models.get(safe_name, []))
        target_idx = next(
            (idx for idx, item in enumerate(versions) if item.version == safe_ver), None
        )
        if target_idx is None:
            raise PersistenceError(
                f"Cannot promote '{safe_name}:{safe_ver}': model version not found in registry."
            )

        target_entry = versions[target_idx]
        self.verify_registered_version(target_entry)

        now_utc = datetime.now(UTC).isoformat()
        updated: list[RegisteredModelVersion] = []
        for item in versions:
            if item.version == safe_ver:
                updated.append(
                    item.model_copy(
                        update={
                            "stage": RegistryStage.PRODUCTION,
                            "promoted_at_utc": now_utc,
                        }
                    )
                )
            elif item.stage == RegistryStage.PRODUCTION:
                updated.append(item.model_copy(update={"stage": RegistryStage.ARCHIVED}))
            else:
                updated.append(item)

        catalog.models[safe_name] = updated
        self._save_catalog(catalog)
        return updated[target_idx]

    def rollback_model(
        self,
        model_name: str,
        *,
        to_version: str | None = None,
    ) -> RegisteredModelVersion:
        """Restore a verified archived/previous version back to PRODUCTION without retraining."""
        safe_name = validate_registry_identifier(model_name, "model_name")
        catalog = self.load_catalog()
        versions = list(catalog.models.get(safe_name, []))
        if not versions:
            raise PersistenceError(f"Model '{safe_name}' has no registered versions.")

        if to_version is not None:
            safe_ver = validate_registry_identifier(to_version, "version")
            if not any(item.version == safe_ver for item in versions):
                raise PersistenceError(
                    f"Rollback target '{safe_name}:{safe_ver}' not found in registry."
                )
            return self.promote_version(safe_name, safe_ver)

        archived = [item for item in versions if item.stage == RegistryStage.ARCHIVED]
        if not archived:
            raise PersistenceError(
                f"Model '{safe_name}' has no ARCHIVED version available for rollback."
            )
        # Prefer most recently promoted archived version, then latest registered.
        archived.sort(key=lambda item: (item.promoted_at_utc or "", item.created_at_utc))
        target = archived[-1]
        return self.promote_version(safe_name, target.version)
