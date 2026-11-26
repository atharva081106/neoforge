"""Deterministic experiment reconstruction and reproducibility verification (Phase 3)."""

import math
from dataclasses import dataclass
from pathlib import Path

from neuroforge.data import create_dataset_split, load_and_validate_dataset
from neuroforge.domain import (
    ArtifactIntegrityError,
    EvaluationReport,
    ExperimentRecord,
    ExperimentStatus,
    PersistenceError,
    RunConfig,
    SplitMetadata,
    compute_binary_metrics,
    load_run_config_from_yaml,
)
from neuroforge.ml import predict_positive_probabilities, train_baseline_model
from neuroforge.storage import (
    load_artifact_manifest,
    load_experiment_record,
    load_verified_model_artifact,
)

_NON_REPRODUCIBLE_STATUSES = frozenset(
    {
        ExperimentStatus.FAILED,
        ExperimentStatus.CANCELLED,
        ExperimentStatus.TIMEOUT,
    }
)


@dataclass(frozen=True)
class ReproduceResult:
    """Verified outcome of reconstructing and checking a persisted experiment."""

    suite_id: str
    experiment_id: str
    model_family: str
    dataset_sha256_matched: bool
    split_matched: bool
    artifact_verified: bool
    validation_metrics_matched: bool
    max_metric_diff: float | None
    retrained_metrics_matched: bool | None
    retrained_max_metric_diff: float | None
    reproducible: bool
    details: list[str]


def _validate_inputs(
    suite_dir: Path,
    experiment_id: str,
    *,
    retrain: bool,
    tolerance: float,
) -> tuple[Path, float]:
    """Validate reproduction arguments and return resolved suite directory and tolerance."""
    if not isinstance(retrain, bool):
        raise ValueError(f"retrain must be a boolean; got {type(retrain).__name__}.")
    if isinstance(tolerance, bool) or not isinstance(tolerance, int | float):
        raise ValueError(f"tolerance must be a non-negative finite number; got {tolerance!r}.")
    tolerance_f = float(tolerance)
    if not math.isfinite(tolerance_f) or tolerance_f < 0.0:
        raise ValueError(f"tolerance must be finite and >= 0.0; got {tolerance_f!r}.")

    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise PersistenceError("experiment_id must be a non-empty string.")
    if (
        experiment_id in {".", ".."}
        or any(token in experiment_id for token in ("/", "\\", ":", "\x00"))
        or ".." in experiment_id
    ):
        raise PersistenceError(f"Invalid experiment_id '{experiment_id}': path tokens forbidden.")

    suite_path = Path(suite_dir)
    if not suite_path.is_dir():
        raise PersistenceError(f"Suite directory not found: '{suite_path}'.")

    exp_dir = suite_path / "experiments" / experiment_id
    if not exp_dir.resolve().is_relative_to(suite_path.resolve()):
        raise PersistenceError(
            f"Experiment directory '{exp_dir}' escapes suite directory '{suite_path}'."
        )

    return suite_path, tolerance_f


def _load_suite_config_snapshot(suite_path: Path) -> RunConfig:
    """Load and strictly validate config_snapshot.yaml from a suite directory."""
    config_path = suite_path / "config_snapshot.yaml"
    if not config_path.is_file():
        raise PersistenceError(f"Suite config snapshot not found: '{config_path}'.")
    try:
        raw_yaml = config_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise PersistenceError(f"Failed to read config snapshot '{config_path}': {exc}") from exc
    return load_run_config_from_yaml(raw_yaml)


def _build_terminal_failure_result(record: ExperimentRecord) -> ReproduceResult:
    """Build an explicit non-reproducible result for FAILED/CANCELLED/TIMEOUT records."""
    if record.status == ExperimentStatus.FAILED:
        details = ["Experiment failed during original run; nothing to reproduce."]
    else:
        details = [f"Experiment ended with status {record.status.value}; nothing to reproduce."]

    if record.error is not None:
        details.append(f"Original error ({record.error.error_type}): {record.error.message}")

    return ReproduceResult(
        suite_id=record.suite_id,
        experiment_id=record.experiment_id,
        model_family=record.model_family or "unknown",
        dataset_sha256_matched=False,
        split_matched=False,
        artifact_verified=False,
        validation_metrics_matched=False,
        max_metric_diff=None,
        retrained_metrics_matched=None,
        retrained_max_metric_diff=None,
        reproducible=False,
        details=details,
    )


def _describe_split_mismatch(expected: SplitMetadata, actual: SplitMetadata) -> str:
    """Format differing SplitMetadata fields cleanly for diagnostics."""
    expected_dump = expected.model_dump()
    actual_dump = actual.model_dump()
    diffs = [
        f"{field}(expected={expected_dump[field]!r}, actual={actual_dump[field]!r})"
        for field in expected_dump
        if expected_dump[field] != actual_dump[field]
    ]
    return f"Split metadata mismatch: {', '.join(diffs)}."


def _compare_evaluation_reports(
    expected: EvaluationReport,
    actual: EvaluationReport,
    *,
    tolerance: float,
    label: str,
) -> tuple[bool, float | None, list[str]]:
    """Compare non-null metrics, nullness parity, and confusion matrix against expected."""
    mismatch_details: list[str] = []
    matched = True

    if actual.split != expected.split:
        matched = False
        mismatch_details.append(
            f"{label}: split mismatch (expected '{expected.split}', got '{actual.split}')."
        )
    if actual.positive_class != expected.positive_class:
        matched = False
        mismatch_details.append(
            f"{label}: positive_class mismatch (expected '{expected.positive_class}', "
            f"got '{actual.positive_class}')."
        )
    if abs(actual.threshold - expected.threshold) > tolerance:
        matched = False
        mismatch_details.append(
            f"{label}: threshold mismatch (expected {expected.threshold}, got {actual.threshold})."
        )
    if actual.confusion_matrix != expected.confusion_matrix:
        matched = False
        mismatch_details.append(
            f"{label}: confusion matrix mismatch "
            f"(expected {expected.confusion_matrix}, got {actual.confusion_matrix})."
        )

    max_diff: float | None = None
    all_metric_names = list(expected.metrics.keys())
    for metric_name in actual.metrics:
        if metric_name not in expected.metrics:
            all_metric_names.append(metric_name)

    for metric_name in all_metric_names:
        exp_mv = expected.metrics.get(metric_name)
        act_mv = actual.metrics.get(metric_name)
        if exp_mv is None or act_mv is None:
            matched = False
            which = "expected" if exp_mv is None else "actual"
            mismatch_details.append(f"{label}: metric '{metric_name}' missing in {which} report.")
            continue

        if exp_mv.value is None and act_mv.value is None:
            continue

        if exp_mv.value is None or act_mv.value is None:
            matched = False
            mismatch_details.append(
                f"{label}: metric '{metric_name}' nullness mismatch "
                f"(expected {exp_mv.value}, got {act_mv.value})."
            )
            continue

        diff = abs(act_mv.value - exp_mv.value)
        max_diff = diff if max_diff is None else max(max_diff, diff)
        if diff > tolerance:
            matched = False
            mismatch_details.append(
                f"{label}: metric '{metric_name}' diff {diff:.3e} exceeds tolerance "
                f"{tolerance:.3e} (expected {exp_mv.value:.12g}, got {act_mv.value:.12g})."
            )

    if matched:
        diff_display = f"{max_diff:.3e}" if max_diff is not None else "n/a"
        return (
            True,
            max_diff,
            [
                f"{label}: validation metrics and confusion matrix matched within "
                f"tolerance {tolerance:.3e} (max_diff={diff_display})."
            ],
        )

    return False, max_diff, mismatch_details


def reproduce_experiment(
    suite_dir: Path,
    experiment_id: str,
    *,
    retrain: bool = True,
    data_override: Path | None = None,
    tolerance: float = 1e-9,
) -> ReproduceResult:
    """Reconstruct an experiment, verify SHA-256 dataset/artifact integrity, and check metrics."""
    suite_path, tolerance_f = _validate_inputs(
        suite_dir,
        experiment_id,
        retrain=retrain,
        tolerance=tolerance,
    )
    run_config = _load_suite_config_snapshot(suite_path)

    exp_dir = suite_path / "experiments" / experiment_id
    record = load_experiment_record(exp_dir / "experiment.json")
    if record.experiment_id != experiment_id:
        raise PersistenceError(
            f"Experiment ID mismatch: requested '{experiment_id}', "
            f"found '{record.experiment_id}' in '{exp_dir / 'experiment.json'}'."
        )

    if record.status in _NON_REPRODUCIBLE_STATUSES:
        return _build_terminal_failure_result(record)

    if record.artifact_manifest is None:
        raise PersistenceError(
            f"Experiment '{experiment_id}' (status={record.status.value}) is missing "
            "artifact_manifest; cannot verify or reproduce."
        )
    if record.validation_report is None:
        raise PersistenceError(
            f"Experiment '{experiment_id}' (status={record.status.value}) is missing "
            "validation_report; cannot compare validation metrics."
        )

    model_family = record.model_family
    if model_family is None:
        raise PersistenceError(
            f"Experiment '{experiment_id}' is missing 'model_family' in config_snapshot."
        )

    details: list[str] = []

    if data_override is not None:
        dataset_cfg = run_config.dataset.model_copy(
            update={"path": str(Path(data_override).resolve())}
        )
        loaded = load_and_validate_dataset(dataset_cfg, base_dir=None)
    else:
        loaded = load_and_validate_dataset(run_config.dataset, base_dir=suite_path)

    dataset_sha256_matched = loaded.fingerprint.sha256 == record.dataset_fingerprint.sha256
    if dataset_sha256_matched:
        details.append(f"Dataset SHA-256 matched ({loaded.fingerprint.sha256}).")
    else:
        details.append(
            "Dataset SHA-256 mismatch: "
            f"expected {record.dataset_fingerprint.sha256}, found {loaded.fingerprint.sha256}."
        )

    # Always verify manifest & SHA-256 integrity before loading joblib, even if dataset drifted.
    manifest = load_artifact_manifest(exp_dir)
    if manifest != record.artifact_manifest:
        raise ArtifactIntegrityError(
            f"Artifact manifest in '{exp_dir / 'artifact_manifest.json'}' does not match "
            f"ExperimentRecord.artifact_manifest for '{experiment_id}'."
        )
    verified_pipeline = load_verified_model_artifact(exp_dir, manifest)
    artifact_verified = True
    details.append(f"Artifact '{manifest.relative_path}' verified via SHA-256 ({manifest.sha256}).")

    if (
        not dataset_sha256_matched
        and loaded.fingerprint.columns != record.dataset_fingerprint.columns
    ):
        details.append(
            "Dataset schema columns changed "
            f"(expected {record.dataset_fingerprint.columns}, found {loaded.fingerprint.columns}); "
            "skipping split evaluation and retrain comparison."
        )
        return ReproduceResult(
            suite_id=record.suite_id,
            experiment_id=record.experiment_id,
            model_family=model_family,
            dataset_sha256_matched=False,
            split_matched=False,
            artifact_verified=artifact_verified,
            validation_metrics_matched=False,
            max_metric_diff=None,
            retrained_metrics_matched=False if retrain else None,
            retrained_max_metric_diff=None,
            reproducible=False,
            details=details,
        )

    split = create_dataset_split(loaded, run_config.split)
    split_matched = split.metadata == record.split_metadata
    if split_matched:
        details.append(
            f"Split metadata matched (strategy={split.metadata.strategy}, "
            f"seed={split.metadata.seed}, train={split.metadata.train_size}, "
            f"val={split.metadata.val_size}, test={split.metadata.test_size})."
        )
    else:
        details.append(_describe_split_mismatch(record.split_metadata, split.metadata))

    # D-017: score validation split only; test split remains untouched during reproduction.
    eval_threshold = record.validation_report.threshold
    y_val_prob = predict_positive_probabilities(verified_pipeline, split.X_val)
    artifact_val_report = compute_binary_metrics(
        split.y_val.tolist(),
        y_val_prob,
        split="validation",
        positive_class=str(run_config.dataset.positive_class),
        threshold=eval_threshold,
    )
    validation_metrics_matched, max_metric_diff, val_details = _compare_evaluation_reports(
        record.validation_report,
        artifact_val_report,
        tolerance=tolerance_f,
        label="Stored artifact",
    )
    details.extend(val_details)

    retrained_metrics_matched: bool | None = None
    retrained_max_metric_diff: float | None = None
    if retrain:
        raw_requested = record.config_snapshot.get("requested_params")
        requested_params = raw_requested if isinstance(raw_requested, dict) else None
        raw_seed = record.config_snapshot.get("seed")
        train_seed = (
            raw_seed
            if isinstance(raw_seed, int) and not isinstance(raw_seed, bool)
            else run_config.execution.seed
        )
        retrained = train_baseline_model(
            model_family,
            split.X_train,
            split.y_train,
            seed=train_seed,
            n_jobs=run_config.execution.n_jobs,
            model_params=requested_params,
        )
        y_retrained_prob = predict_positive_probabilities(retrained.pipeline, split.X_val)
        retrained_val_report = compute_binary_metrics(
            split.y_val.tolist(),
            y_retrained_prob,
            split="validation",
            positive_class=str(run_config.dataset.positive_class),
            threshold=eval_threshold,
        )
        retrained_metrics_matched, retrained_max_metric_diff, retrain_details = (
            _compare_evaluation_reports(
                record.validation_report,
                retrained_val_report,
                tolerance=tolerance_f,
                label="Retrained model",
            )
        )
        details.extend(retrain_details)
    else:
        details.append("Retrain check skipped (retrain=False).")

    reproducible = (
        dataset_sha256_matched
        and split_matched
        and artifact_verified
        and validation_metrics_matched
        and (not retrain or retrained_metrics_matched is True)
    )

    return ReproduceResult(
        suite_id=record.suite_id,
        experiment_id=record.experiment_id,
        model_family=model_family,
        dataset_sha256_matched=dataset_sha256_matched,
        split_matched=split_matched,
        artifact_verified=artifact_verified,
        validation_metrics_matched=validation_metrics_matched,
        max_metric_diff=max_metric_diff,
        retrained_metrics_matched=retrained_metrics_matched,
        retrained_max_metric_diff=retrained_max_metric_diff,
        reproducible=reproducible,
        details=details,
    )
