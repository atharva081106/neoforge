"""Model artifact serialization and SHA-256 integrity verification (D-018)."""

import contextlib
import hashlib
import hmac
import importlib.metadata
import io
import json
import os
import platform
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import joblib
from pydantic import ValidationError

from neuroforge.domain.errors import ArtifactIntegrityError, PersistenceError
from neuroforge.domain.experiment import DEFAULT_ARTIFACT_TRUST_NOTICE, ArtifactManifest
from neuroforge.storage.experiment_store import atomic_write_json

DEFAULT_TRACKED_PACKAGES: tuple[str, ...] = (
    "scikit-learn",
    "pandas",
    "numpy",
    "pydantic",
    "joblib",
    "pyyaml",
    "typer",
)
_HASH_CHUNK_BYTES = 65536


def collect_package_versions(
    packages: Sequence[str] = DEFAULT_TRACKED_PACKAGES,
) -> dict[str, str]:
    """Collect installed distribution versions for reproducibility provenance."""
    versions: dict[str, str] = {}
    for package_name in packages:
        try:
            versions[package_name] = importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            versions[package_name] = "not-installed"
    return versions


def _compute_file_sha256_and_size(path: Path) -> tuple[str, int]:
    """Stream file bytes to compute SHA-256 hex digest and total byte size."""
    digest = hashlib.sha256()
    total_bytes = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            total_bytes += len(chunk)
    return digest.hexdigest(), total_bytes


def _resolve_safe_artifact_path(experiment_dir: Path, relative_path: str) -> Path:
    """Resolve manifest.relative_path strictly inside experiment_dir, rejecting traversal."""
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ArtifactIntegrityError("ArtifactManifest.relative_path must be a non-empty string.")
    if "\x00" in relative_path:
        raise ArtifactIntegrityError("ArtifactManifest.relative_path contains invalid null byte.")
    if relative_path.startswith(("/", "\\")):
        raise ArtifactIntegrityError(
            f"Artifact path '{relative_path}' must be relative, not absolute."
        )

    win_path = PureWindowsPath(relative_path)
    posix_path = PurePosixPath(relative_path)
    if win_path.is_absolute() or posix_path.is_absolute() or win_path.drive or ":" in relative_path:
        raise ArtifactIntegrityError(
            f"Artifact path '{relative_path}' must be relative without drive or root."
        )
    if ".." in win_path.parts or ".." in posix_path.parts:
        raise ArtifactIntegrityError(
            f"Artifact path '{relative_path}' rejected: parent directory traversal is forbidden."
        )

    base_dir = Path(experiment_dir).resolve()
    candidate = (base_dir / Path(*win_path.parts)).resolve()
    if candidate == base_dir or not candidate.is_relative_to(base_dir):
        raise ArtifactIntegrityError(
            f"Artifact path '{relative_path}' escapes experiment directory '{base_dir}'."
        )
    return candidate


def save_model_artifact(
    pipeline: Any,
    experiment_dir: Path,
    *,
    experiment_id: str,
    artifact_id: str,
    package_versions: dict[str, str] | None = None,
) -> ArtifactManifest:
    """Atomically save pipeline as model.joblib, hash it, and write artifact_manifest.json."""
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise PersistenceError("experiment_id must be a non-empty string.")
    if not isinstance(artifact_id, str) or not artifact_id.strip():
        raise PersistenceError("artifact_id must be a non-empty string.")

    exp_dir = Path(experiment_dir)
    model_filename = "model.joblib"
    model_path = exp_dir / model_filename
    tmp_path: Path | None = None

    try:
        exp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=exp_dir,
            prefix=f".{model_filename}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            joblib.dump(pipeline, tmp_file)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, model_path)
    except Exception as exc:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise PersistenceError(f"Failed to save model artifact to '{model_path}': {exc}") from exc

    try:
        sha256_hex, size_bytes = _compute_file_sha256_and_size(model_path)
        manifest = ArtifactManifest(
            artifact_id=artifact_id,
            experiment_id=experiment_id,
            format="joblib",
            relative_path=model_filename,
            sha256=sha256_hex,
            size_bytes=size_bytes,
            created_at_utc=datetime.now(UTC).isoformat(),
            python_version=platform.python_version(),
            package_versions=(
                dict(package_versions)
                if package_versions is not None
                else collect_package_versions()
            ),
            trust_notice=DEFAULT_ARTIFACT_TRUST_NOTICE,
        )
    except (OSError, ValidationError, ValueError) as exc:
        raise PersistenceError(
            f"Failed to build ArtifactManifest for '{model_path}': {exc}"
        ) from exc

    manifest_path = exp_dir / "artifact_manifest.json"
    atomic_write_json(manifest_path, manifest)
    return manifest


def load_verified_model_artifact(experiment_dir: Path, manifest: ArtifactManifest) -> Any:
    """Verify artifact path, size, and SHA-256 digest before calling joblib.load."""
    if not isinstance(manifest, ArtifactManifest):
        raise ArtifactIntegrityError(f"Expected ArtifactManifest; got {type(manifest).__name__}.")
    if manifest.format != "joblib":
        raise ArtifactIntegrityError(
            f"Unsupported artifact format '{manifest.format}'; expected 'joblib'."
        )

    artifact_path = _resolve_safe_artifact_path(experiment_dir, manifest.relative_path)
    if not artifact_path.exists() or not artifact_path.is_file():
        raise ArtifactIntegrityError(
            f"Model artifact file does not exist or is not a regular file: '{artifact_path}'."
        )

    try:
        actual_size = artifact_path.stat().st_size
    except OSError as exc:
        raise ArtifactIntegrityError(
            f"Failed to stat model artifact '{artifact_path}' for verification: {exc}"
        ) from exc

    if actual_size != manifest.size_bytes:
        raise ArtifactIntegrityError(
            f"Artifact size mismatch for '{artifact_path}': "
            f"expected {manifest.size_bytes} bytes, found {actual_size} bytes."
        )

    try:
        artifact_bytes = artifact_path.read_bytes()
    except OSError as exc:
        raise ArtifactIntegrityError(
            f"Failed to read model artifact '{artifact_path}' for verification: {exc}"
        ) from exc

    hashed_size = len(artifact_bytes)
    if hashed_size != manifest.size_bytes:
        raise ArtifactIntegrityError(
            f"Artifact size mismatch during verification for '{artifact_path}': "
            f"expected {manifest.size_bytes} bytes, read {hashed_size} bytes."
        )

    actual_sha256 = hashlib.sha256(artifact_bytes).hexdigest()
    if not hmac.compare_digest(actual_sha256.lower(), manifest.sha256.lower()):
        raise ArtifactIntegrityError(
            f"Artifact SHA-256 mismatch for '{artifact_path}': "
            f"expected {manifest.sha256}, found {actual_sha256}."
        )

    try:
        return joblib.load(io.BytesIO(artifact_bytes))
    except Exception as exc:
        raise ArtifactIntegrityError(
            f"Failed to deserialize verified artifact '{artifact_path}': {exc}"
        ) from exc


def load_artifact_manifest(experiment_dir: Path) -> ArtifactManifest:
    """Load and validate artifact_manifest.json from an experiment directory."""
    manifest_path = Path(experiment_dir) / "artifact_manifest.json"
    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
        return ArtifactManifest.model_validate(payload)
    except (OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        raise ArtifactIntegrityError(
            f"Failed to load artifact manifest '{manifest_path}': {exc}"
        ) from exc
