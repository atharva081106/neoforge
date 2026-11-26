"""Atomic JSON persistence for NeuroForge experiment records and suite summaries (D-011)."""

import contextlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from neuroforge.domain.errors import PersistenceError
from neuroforge.domain.experiment import ExperimentRecord, SuiteSummary


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via temp file + fsync + os.replace."""
    if not isinstance(content, str):
        raise PersistenceError(f"Expected text content str; got {type(content).__name__}.")

    target = Path(path)
    tmp_path: Path | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
    except PersistenceError:
        raise
    except Exception as exc:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise PersistenceError(f"Failed to atomically write '{target}': {exc}") from exc


def atomic_write_json(path: Path, payload: BaseModel | Mapping[str, Any]) -> None:
    """Serialize a Pydantic model or mapping to strict JSON and write it atomically."""
    if isinstance(payload, BaseModel):
        serializable: Any = payload.model_dump(mode="json")
    elif isinstance(payload, Mapping):
        serializable = dict(payload)
    else:
        raise PersistenceError(
            f"JSON payload must be a Pydantic BaseModel or Mapping; got {type(payload).__name__}."
        )

    try:
        serialized = json.dumps(serializable, indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise PersistenceError(f"Failed to serialize JSON payload for '{path}': {exc}") from exc

    atomic_write_text(path, serialized)


def save_experiment_record(experiment_dir: Path, record: ExperimentRecord) -> Path:
    """Atomically persist an ExperimentRecord as experiment.json in experiment_dir."""
    if not isinstance(record, ExperimentRecord):
        raise PersistenceError(f"Expected ExperimentRecord; got {type(record).__name__}.")
    target = Path(experiment_dir) / "experiment.json"
    atomic_write_json(target, record)
    return target


def load_experiment_record(path: Path) -> ExperimentRecord:
    """Load and strictly validate an ExperimentRecord from a JSON file."""
    target = Path(path)
    if not target.is_file():
        raise PersistenceError(f"Experiment record file not found: '{target}'.")
    try:
        raw_text = target.read_text(encoding="utf-8")
        return ExperimentRecord.model_validate_json(raw_text)
    except (OSError, UnicodeDecodeError, ValidationError) as exc:
        raise PersistenceError(f"Failed to load ExperimentRecord from '{target}': {exc}") from exc


def save_suite_summary(suite_dir: Path, summary: SuiteSummary) -> Path:
    """Atomically persist a SuiteSummary as suite_summary.json in suite_dir."""
    if not isinstance(summary, SuiteSummary):
        raise PersistenceError(f"Expected SuiteSummary; got {type(summary).__name__}.")
    target = Path(suite_dir) / "suite_summary.json"
    atomic_write_json(target, summary)
    return target


def load_suite_summary(path: Path) -> SuiteSummary:
    """Load and strictly validate a SuiteSummary from a JSON file."""
    target = Path(path)
    if not target.is_file():
        raise PersistenceError(f"Suite summary file not found: '{target}'.")
    try:
        raw_text = target.read_text(encoding="utf-8")
        return SuiteSummary.model_validate_json(raw_text)
    except (OSError, UnicodeDecodeError, ValidationError) as exc:
        raise PersistenceError(f"Failed to load SuiteSummary from '{target}': {exc}") from exc
