"""End-to-end deterministic Phase 1 suite orchestrator (D-017, D-020)."""

import os
import platform
import subprocess
import time
import traceback
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import yaml

from neuroforge.data import (
    DatasetSplit,
    LoadedDataset,
    create_dataset_split,
    load_and_validate_dataset,
    profile_dataset,
)
from neuroforge.domain import (
    ArtifactIntegrityError,
    ConfigValidationError,
    DatasetProfileReport,
    ErrorRecord,
    EvaluationReport,
    ExperimentRecord,
    ExperimentStatus,
    RunConfig,
    SelectionResult,
    StateTransition,
    SuiteSummary,
    compute_binary_metrics,
    evaluate_constraints,
    select_candidate,
    transition_experiment,
)
from neuroforge.ml import predict_positive_probabilities, train_baseline_model
from neuroforge.storage import (
    atomic_write_json,
    atomic_write_text,
    collect_package_versions,
    load_verified_model_artifact,
    save_experiment_record,
    save_model_artifact,
    save_suite_summary,
)


@dataclass(frozen=True)
class SuiteExecutionOutput:
    """Complete verified outputs from executing a Phase 1/2 experiment suite."""

    suite_dir: Path
    summary: SuiteSummary
    experiments: list[ExperimentRecord]
    warnings: list[str]
    dataset_profile: DatasetProfileReport


def _get_git_commit_hash() -> str | None:
    """Return the short git commit hash if running in a git repository, else None."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    commit = proc.stdout.strip()
    if not commit:
        return None
    try:
        dirty_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
        if dirty_proc.returncode == 0 and dirty_proc.stdout.strip():
            return f"{commit}-dirty"
    except (OSError, subprocess.SubprocessError):
        pass
    return commit


def _collect_environment_metadata(
    package_versions: dict[str, str] | None = None,
) -> dict[str, str]:
    """Collect runtime Python, platform, CPU, git, and package version metadata."""
    versions = package_versions if package_versions is not None else collect_package_versions()
    env: dict[str, str] = {
        "python_version": platform.python_version(),
        "os": platform.system(),
        "platform": platform.platform(),
        "cpu_count": str(os.cpu_count() or "unknown"),
        "git_commit": _get_git_commit_hash() or "unavailable",
    }
    for pkg_name, pkg_version in versions.items():
        env[f"package_{pkg_name}"] = pkg_version
    return env


def _build_effective_config(
    config: RunConfig,
    *,
    data_path: Path | None,
    config_base_dir: Path | None,
    output_dir: Path | None,
) -> tuple[RunConfig, Path | None, Path]:
    """Resolve non-mutating config overrides and dataset/output directories."""
    effective_config = config
    dataset_base_dir = config_base_dir

    if data_path is not None:
        resolved_data_path = str(Path(data_path).resolve())
        effective_config = effective_config.model_copy(
            update={
                "dataset": effective_config.dataset.model_copy(update={"path": resolved_data_path})
            }
        )
        # Explicit data_path overrides config-relative dataset.path, so resolve from caller CWD.
        dataset_base_dir = None

    if output_dir is not None:
        resolved_output_dir = Path(output_dir).resolve()
        effective_config = effective_config.model_copy(
            update={
                "execution": effective_config.execution.model_copy(
                    update={"output_dir": str(resolved_output_dir)}
                )
            }
        )
    else:
        resolved_output_dir = Path(effective_config.execution.output_dir).resolve()

    return effective_config, dataset_base_dir, resolved_output_dir


def _generate_suite_id() -> str:
    """Create a collision-resistant UTC-timestamped suite identifier."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"suite_{stamp}_{uuid.uuid4().hex[:8]}"


def _execute_single_candidate(
    *,
    suite_id: str,
    experiment_id: str,
    model_family: str,
    effective_config: RunConfig,
    loaded: LoadedDataset,
    split: DatasetSplit,
    environment: dict[str, str],
    package_versions: dict[str, str],
    exp_dir: Path,
) -> ExperimentRecord:
    """Run lifecycle, training, artifact persistence, and validation eval for one candidate."""
    created_at = datetime.now(UTC).isoformat()
    config_snapshot = {
        "schema_version": effective_config.schema_version,
        "model_family": model_family,
        "run_config": effective_config.model_dump(mode="json"),
        "resolved_params": None,
    }
    record = ExperimentRecord(
        experiment_id=experiment_id,
        suite_id=suite_id,
        status=ExperimentStatus.CREATED,
        status_history=[
            StateTransition(
                from_status=None,
                to_status=ExperimentStatus.CREATED,
                timestamp_utc=created_at,
                reason="Experiment record created",
            )
        ],
        config_snapshot=config_snapshot,
        dataset_fingerprint=loaded.fingerprint,
        split_metadata=split.metadata,
        environment=dict(environment),
    )

    record = transition_experiment(
        record,
        ExperimentStatus.VALIDATED,
        reason="Configuration, dataset, and split validated",
    )
    record = transition_experiment(
        record,
        ExperimentStatus.QUEUED,
        reason="Queued for serial execution (concurrency=1)",
    )
    save_experiment_record(exp_dir, record)

    record = transition_experiment(
        record,
        ExperimentStatus.RUNNING,
        reason=f"Training baseline model '{model_family}'",
    )
    save_experiment_record(exp_dir, record)

    attempt_start = time.perf_counter()
    try:
        trained = train_baseline_model(
            model_family,
            split.X_train,
            split.y_train,
            seed=effective_config.execution.seed,
            n_jobs=effective_config.execution.n_jobs,
        )
        record.config_snapshot["resolved_params"] = trained.resolved_params
        record.duration_seconds = trained.duration_seconds

        artifact_manifest = save_model_artifact(
            trained.pipeline,
            exp_dir,
            experiment_id=experiment_id,
            artifact_id=f"art_{experiment_id}",
            package_versions=package_versions,
        )
        record.artifact_manifest = artifact_manifest
        record = transition_experiment(
            record,
            ExperimentStatus.COMPLETED,
            reason="Training finished and model artifact persisted with SHA-256 manifest",
        )

        # D-017: candidate evaluation uses validation split only; test split remains isolated.
        y_val_prob = predict_positive_probabilities(trained.pipeline, split.X_val)
        val_report = compute_binary_metrics(
            split.y_val.tolist(),
            y_val_prob,
            split="validation",
            positive_class=str(effective_config.dataset.positive_class),
            threshold=effective_config.objective.threshold,
        )
        constraint_evals = evaluate_constraints(val_report, effective_config.objective.constraints)

        record.validation_report = val_report
        record.constraint_results = constraint_evals
        record.feasible = all(item.passed for item in constraint_evals)
        record = transition_experiment(
            record,
            ExperimentStatus.EVALUATED,
            reason="Validation metrics and constraints evaluated",
        )
    except Exception as exc:
        if record.duration_seconds is None:
            record.duration_seconds = max(0.0, time.perf_counter() - attempt_start)
        error_msg = str(exc) or type(exc).__name__
        record.error = ErrorRecord(
            error_type=type(exc).__name__,
            message=error_msg,
            traceback_summary=traceback.format_exc(limit=5),
        )
        record = transition_experiment(
            record,
            ExperimentStatus.FAILED,
            reason=f"{type(exc).__name__}: {error_msg}",
        )

    save_experiment_record(exp_dir, record)
    return record


def _finalize_candidate_selection(
    records: list[ExperimentRecord],
    selection: SelectionResult,
    suite_dir: Path,
) -> list[ExperimentRecord]:
    """Transition EVALUATED records to SELECTED or REJECTED and persist updates atomically."""
    final_records: list[ExperimentRecord] = []
    for record in records:
        if record.status != ExperimentStatus.EVALUATED:
            final_records.append(record)
            continue

        if (
            selection.selected_experiment_id is not None
            and record.experiment_id == selection.selected_experiment_id
        ):
            updated = transition_experiment(
                record,
                ExperimentStatus.SELECTED,
                reason=selection.reason,
            )
        else:
            reject_reason = selection.rejected_candidates.get(record.experiment_id)
            if reject_reason is None:
                reject_reason = (
                    f"Outranked by '{selection.selected_experiment_id}' "
                    f"under policy '{selection.policy}'."
                )
            updated = transition_experiment(
                record,
                ExperimentStatus.REJECTED,
                reason=reject_reason,
            )

        exp_dir = suite_dir / "experiments" / updated.experiment_id
        save_experiment_record(exp_dir, updated)
        final_records.append(updated)

    return final_records


def _evaluate_selected_on_test(
    selected_experiment_id: str | None,
    records: list[ExperimentRecord],
    suite_dir: Path,
    split: DatasetSplit,
    effective_config: RunConfig,
) -> EvaluationReport | None:
    """Load the single selected artifact after SHA-256 verification and score X_test once."""
    if selected_experiment_id is None:
        return None

    selected_record = next(
        (rec for rec in records if rec.experiment_id == selected_experiment_id),
        None,
    )
    if selected_record is None:
        raise ArtifactIntegrityError(
            f"Selected experiment '{selected_experiment_id}' was not found in suite records."
        )
    if selected_record.artifact_manifest is None:
        raise ArtifactIntegrityError(
            f"Selected experiment '{selected_experiment_id}' is missing its ArtifactManifest."
        )

    exp_dir = suite_dir / "experiments" / selected_record.experiment_id
    verified_pipeline = load_verified_model_artifact(exp_dir, selected_record.artifact_manifest)
    y_test_prob = predict_positive_probabilities(verified_pipeline, split.X_test)
    return compute_binary_metrics(
        split.y_test.tolist(),
        y_test_prob,
        split="test",
        positive_class=str(effective_config.dataset.positive_class),
        threshold=effective_config.objective.threshold,
    )


def run_experiment_suite(
    config: RunConfig,
    *,
    data_path: Path | None = None,
    config_base_dir: Path | None = None,
    output_dir: Path | None = None,
) -> SuiteExecutionOutput:
    """Execute a bounded serial Phase 1 experiment suite with protected test evaluation."""
    if not isinstance(config, RunConfig):
        raise ConfigValidationError(f"Expected RunConfig; got {type(config).__name__}.")

    effective_config, dataset_base_dir, resolved_output_dir = _build_effective_config(
        config,
        data_path=data_path,
        config_base_dir=config_base_dir,
        output_dir=output_dir,
    )

    loaded = load_and_validate_dataset(effective_config.dataset, base_dir=dataset_base_dir)
    split = create_dataset_split(loaded, effective_config.split)
    dataset_profile = profile_dataset(
        loaded,
        positive_class_label=str(effective_config.dataset.positive_class),
        high_cardinality_threshold=effective_config.dataset.high_cardinality_threshold,
        split=split,
    )

    suite_id = _generate_suite_id()
    suite_dir = resolved_output_dir / suite_id
    config_snapshot_yaml = yaml.safe_dump(
        effective_config.model_dump(mode="json"),
        sort_keys=False,
    )
    atomic_write_text(suite_dir / "config_snapshot.yaml", config_snapshot_yaml)
    atomic_write_json(suite_dir / "dataset_profile.json", dataset_profile)

    package_versions = collect_package_versions()
    environment = _collect_environment_metadata(package_versions)

    candidate_records: list[ExperimentRecord] = []
    for index, model_family in enumerate(effective_config.execution.models, start=1):
        experiment_id = f"exp_{index:03d}_{model_family}"
        exp_dir = suite_dir / "experiments" / experiment_id
        record = _execute_single_candidate(
            suite_id=suite_id,
            experiment_id=experiment_id,
            model_family=model_family,
            effective_config=effective_config,
            loaded=loaded,
            split=split,
            environment=environment,
            package_versions=package_versions,
            exp_dir=exp_dir,
        )
        candidate_records.append(record)

    selection = select_candidate(candidate_records, effective_config.objective)
    final_records = _finalize_candidate_selection(candidate_records, selection, suite_dir)
    final_test_report = _evaluate_selected_on_test(
        selection.selected_experiment_id,
        final_records,
        suite_dir,
        split,
        effective_config,
    )

    summary = SuiteSummary(
        suite_id=suite_id,
        created_at_utc=datetime.now(UTC).isoformat(),
        selection=selection,
        final_test_report=final_test_report,
    )
    save_suite_summary(suite_dir, summary)

    return SuiteExecutionOutput(
        suite_dir=suite_dir,
        summary=summary,
        experiments=final_records,
        warnings=list(loaded.warnings),
        dataset_profile=dataset_profile,
    )
