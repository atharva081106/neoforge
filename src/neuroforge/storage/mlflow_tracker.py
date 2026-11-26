"""Optional MLflow experiment-mirror adapter (D-022)."""

from __future__ import annotations

import importlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Final, Protocol

from neuroforge.domain.errors import PersistenceError
from neuroforge.domain.experiment import ExperimentRecord
from neuroforge.storage.artifacts import _resolve_safe_artifact_path

_MAX_MLFLOW_PARAM_LENGTH: Final[int] = 500
_MAX_MLFLOW_TAG_LENGTH: Final[int] = 5000
_PARAM_BATCH_SIZE: Final[int] = 100
_METRIC_BATCH_SIZE: Final[int] = 1000


class MLflowRunInfoProtocol(Protocol):
    """Minimal MLflow run metadata exposing run_id."""

    @property
    def run_id(self) -> str: ...


class MLflowActiveRunProtocol(Protocol):
    """Minimal MLflow active run object returned by start_run()."""

    @property
    def info(self) -> MLflowRunInfoProtocol: ...


class MLflowClientProtocol(Protocol):
    """Subset of the mlflow module API used by MLflowTrackingAdapter."""

    def set_tracking_uri(self, uri: str) -> None: ...

    def set_experiment(self, experiment_name: str) -> Any: ...

    def start_run(
        self, run_name: str | None = None
    ) -> AbstractContextManager[MLflowActiveRunProtocol]: ...

    def set_tags(self, tags: dict[str, Any]) -> None: ...

    def log_params(self, params: dict[str, Any]) -> None: ...

    def log_metrics(self, metrics: dict[str, float]) -> None: ...

    def log_artifact(self, local_path: str, artifact_path: str | None = None) -> None: ...


def normalize_windows_tracking_uri(uri: str) -> str:
    """Normalize Windows SQLite and local filesystem URIs per MLflow Windows guidance (D-022)."""
    if not isinstance(uri, str) or not uri.strip():
        raise PersistenceError("MLflow tracking URI must be a non-empty string.")

    cleaned = uri.strip()
    lowered = cleaned.lower()

    if lowered.startswith("sqlite:"):
        normalized = "sqlite:" + cleaned[7:].replace("\\", "/")
        drive_two_slash = re.match(r"^sqlite://([A-Za-z]:/.*)$", normalized)
        if drive_two_slash:
            return f"sqlite:///{drive_two_slash.group(1)}"
        return normalized

    if lowered.startswith("file:"):
        normalized = "file:" + cleaned[5:].replace("\\", "/")
        drive_two_slash = re.match(r"^file://([A-Za-z]:/.*)$", normalized)
        if drive_two_slash:
            return f"file:///{drive_two_slash.group(1)}"
        return normalized

    if lowered == "databricks" or re.match(r"^[a-z][a-z0-9+.-]{1,}://", lowered):
        return cleaned

    if re.match(r"^[A-Za-z]:(?:[\\/]|$)", cleaned):
        forward = cleaned.replace("\\", "/")
        return f"file:///{forward}"

    return cleaned.replace("\\", "/")


def _truncate_text(text: str, *, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _stringify_param(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return _truncate_text(value, max_len=_MAX_MLFLOW_PARAM_LENGTH)
    if isinstance(value, (Mapping, Sequence)) and not isinstance(value, (bytes, bytearray)):
        serialized = json.dumps(value, sort_keys=True, default=str)
        return _truncate_text(serialized, max_len=_MAX_MLFLOW_PARAM_LENGTH)
    return _truncate_text(str(value), max_len=_MAX_MLFLOW_PARAM_LENGTH)


def _extract_seed(record: ExperimentRecord) -> int:
    top_seed = record.config_snapshot.get("seed")
    if isinstance(top_seed, int) and not isinstance(top_seed, bool):
        return top_seed

    run_config = record.config_snapshot.get("run_config")
    if isinstance(run_config, Mapping):
        execution = run_config.get("execution")
        if isinstance(execution, Mapping):
            exec_seed = execution.get("seed")
            if isinstance(exec_seed, int) and not isinstance(exec_seed, bool):
                return exec_seed

    return record.split_metadata.seed


def _build_params_payload(record: ExperimentRecord) -> dict[str, str]:
    params: dict[str, str] = {"seed": str(_extract_seed(record))}

    resolved_params = record.config_snapshot.get("resolved_params")
    if isinstance(resolved_params, Mapping):
        for key, value in resolved_params.items():
            params[f"resolved_params.{key}"] = _stringify_param(value)

    if isinstance(record.preprocessing_summary, Mapping):
        for key, value in record.preprocessing_summary.items():
            params[f"preprocessing_summary.{key}"] = _stringify_param(value)

    return params


def _build_tags_and_metrics(
    record: ExperimentRecord,
) -> tuple[dict[str, str], dict[str, float]]:
    feasible_tag = (
        "unknown" if record.feasible is None else ("true" if record.feasible else "false")
    )
    tags: dict[str, str] = {
        "suite_id": _truncate_text(record.suite_id, max_len=_MAX_MLFLOW_TAG_LENGTH),
        "experiment_id": _truncate_text(record.experiment_id, max_len=_MAX_MLFLOW_TAG_LENGTH),
        "status": record.status.value,
        "model_family": _truncate_text(
            record.model_family or "unknown", max_len=_MAX_MLFLOW_TAG_LENGTH
        ),
        "dataset_sha256": record.dataset_fingerprint.sha256,
        "split_strategy": record.split_metadata.strategy,
        "feasible": feasible_tag,
    }
    if record.error is not None:
        tags["error_type"] = _truncate_text(record.error.error_type, max_len=_MAX_MLFLOW_TAG_LENGTH)

    metrics: dict[str, float] = {}
    if record.duration_seconds is not None and math.isfinite(record.duration_seconds):
        metrics["duration_seconds"] = float(record.duration_seconds)

    if record.validation_report is not None:
        for metric_name, metric_val in record.validation_report.metrics.items():
            if metric_val.value is None:
                tags[f"metric_undefined_{metric_name}"] = _truncate_text(
                    metric_val.reason or "undefined",
                    max_len=_MAX_MLFLOW_TAG_LENGTH,
                )
            elif math.isfinite(metric_val.value):
                metrics[f"val_{metric_name}"] = float(metric_val.value)

    return tags, metrics


class MLflowTrackingAdapter:
    """Optional MLflow mirror adapter; authoritative tracking remains SQLite + JSON (D-022)."""

    def __init__(
        self,
        tracking_uri: str,
        experiment_name: str = "NeuroForge",
        client_module: MLflowClientProtocol | Any | None = None,
    ) -> None:
        if not isinstance(experiment_name, str) or not experiment_name.strip():
            raise PersistenceError("MLflow experiment_name must be a non-empty string.")

        self._tracking_uri = normalize_windows_tracking_uri(tracking_uri)
        self._experiment_name = experiment_name.strip()

        if client_module is not None:
            self._client: MLflowClientProtocol | Any = client_module
        else:
            try:
                self._client = importlib.import_module("mlflow")
            except ImportError as exc:
                raise PersistenceError(
                    "MLflow tracking requested, but the optional 'mlflow' package is not "
                    "installed. Install the optional extra `neuroforge[tracking]` "
                    "(which provides `mlflow-skinny`) to enable MLflow mirroring."
                ) from exc

    @property
    def tracking_uri(self) -> str:
        """Return the normalized MLflow tracking URI."""
        return self._tracking_uri

    @property
    def experiment_name(self) -> str:
        """Return the configured MLflow experiment name."""
        return self._experiment_name

    def _log_params_batched(self, params: dict[str, str]) -> None:
        items = list(params.items())
        for start in range(0, len(items), _PARAM_BATCH_SIZE):
            batch = dict(items[start : start + _PARAM_BATCH_SIZE])
            self._client.log_params(batch)

    def _log_metrics_batched(self, metrics: dict[str, float]) -> None:
        items = list(metrics.items())
        for start in range(0, len(items), _METRIC_BATCH_SIZE):
            batch = dict(items[start : start + _METRIC_BATCH_SIZE])
            self._client.log_metrics(batch)

    def _log_present_artifacts(
        self,
        record: ExperimentRecord,
        *,
        experiment_dir: Path,
        suite_dir: Path,
    ) -> None:
        exp_dir = Path(experiment_dir)
        s_dir = Path(suite_dir)

        experiment_files = (
            exp_dir / "experiment.json",
            exp_dir / "execution.log",
            exp_dir / "artifact_manifest.json",
        )
        for file_path in experiment_files:
            if file_path.is_file():
                self._client.log_artifact(str(file_path), artifact_path="experiment")

        if record.artifact_manifest is not None:
            model_path = _resolve_safe_artifact_path(
                exp_dir,
                record.artifact_manifest.relative_path,
            )
            if model_path.is_file():
                self._client.log_artifact(str(model_path), artifact_path="model")

        suite_files = (
            s_dir / "config_snapshot.yaml",
            s_dir / "dataset_profile.json",
        )
        for file_path in suite_files:
            if file_path.is_file():
                self._client.log_artifact(str(file_path), artifact_path="suite")

    def log_experiment(
        self,
        record: ExperimentRecord,
        *,
        experiment_dir: Path,
        suite_dir: Path,
    ) -> str | None:
        """Mirror an ExperimentRecord and present artifacts to MLflow, returning run_id."""
        if not isinstance(record, ExperimentRecord):
            raise PersistenceError(f"Expected ExperimentRecord; got {type(record).__name__}.")

        run_name = f"{record.suite_id}/{record.experiment_id}"
        tags, metrics = _build_tags_and_metrics(record)
        params = _build_params_payload(record)

        try:
            self._client.set_tracking_uri(self._tracking_uri)
            self._client.set_experiment(self._experiment_name)
            with self._client.start_run(run_name=run_name) as active_run:
                if tags:
                    self._client.set_tags(tags)
                if params:
                    self._log_params_batched(params)
                if metrics:
                    self._log_metrics_batched(metrics)
                self._log_present_artifacts(
                    record,
                    experiment_dir=experiment_dir,
                    suite_dir=suite_dir,
                )
                run_info = getattr(active_run, "info", None)
                run_id = getattr(run_info, "run_id", None)
                return str(run_id) if isinstance(run_id, str) and run_id.strip() else None
        except PersistenceError:
            raise
        except Exception as exc:
            raise PersistenceError(
                f"Failed to mirror experiment '{record.suite_id}/{record.experiment_id}' "
                f"to MLflow tracking URI '{self._tracking_uri}': {exc}"
            ) from exc
