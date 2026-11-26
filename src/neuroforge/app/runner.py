"""End-to-end deterministic Phase 1 suite orchestrator (D-017, D-020)."""

import os
import platform
import subprocess
import time
import traceback
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from neuroforge.agent import PlannerBackend, run_agentic_planning_loop
from neuroforge.data import (
    DatasetSplit,
    LoadedDataset,
    create_dataset_split,
    load_and_validate_dataset,
    profile_dataset,
)
from neuroforge.domain import (
    SELECTION_POLICY,
    SUPPORTED_OPERATIONAL_METRICS,
    AgentDecisionTrace,
    ArtifactIntegrityError,
    BenchmarkComparisonReport,
    BenchmarkProtocolConfig,
    ConfigValidationError,
    DatasetProfileReport,
    ErrorRecord,
    EvaluationDiagnosticsReport,
    EvaluationReport,
    ExperimentRecord,
    ExperimentStatus,
    PersistenceError,
    RunConfig,
    SelectionResult,
    StateTransition,
    SuiteSummary,
    compute_binary_metrics,
    evaluate_constraints,
    load_run_config_from_yaml,
    select_candidate,
    transition_experiment,
)
from neuroforge.ml import (
    build_validation_diagnostics,
    optimize_and_benchmark_experiment,
    predict_positive_probabilities,
    resolve_search_space,
    run_optuna_search,
    train_baseline_model,
    tune_validation_threshold,
)
from neuroforge.storage import (
    MLflowTrackingAdapter,
    TrackingDatabase,
    atomic_write_json,
    atomic_write_text,
    collect_package_versions,
    load_artifact_manifest,
    load_experiment_record,
    load_verified_model_artifact,
    save_experiment_record,
    save_model_artifact,
    save_suite_summary,
)


@dataclass(frozen=True)
class SuiteExecutionOutput:
    """Complete verified outputs from executing a NeuroForge experiment suite."""

    suite_dir: Path
    summary: SuiteSummary
    experiments: list[ExperimentRecord]
    warnings: list[str]
    dataset_profile: DatasetProfileReport
    hpo_summaries: list[dict[str, Any]] = field(default_factory=list)
    selected_diagnostics: EvaluationDiagnosticsReport | None = None
    benchmark_reports: dict[str, BenchmarkComparisonReport] = field(default_factory=dict)
    decision_trace: AgentDecisionTrace | None = None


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


def _should_run_benchmarks(config: RunConfig) -> bool:
    if config.execution.benchmark_enabled:
        return True
    if config.objective.metric in SUPPORTED_OPERATIONAL_METRICS:
        return True
    if any(c.metric in SUPPORTED_OPERATIONAL_METRICS for c in config.objective.constraints):
        return True
    return any(
        p.metric in SUPPORTED_OPERATIONAL_METRICS for p in config.objective.pareto_objectives
    )


def _resolve_benchmark_protocol(config: RunConfig) -> BenchmarkProtocolConfig:
    for constraint in config.objective.constraints:
        if constraint.measurement_profile is not None:
            return constraint.measurement_profile
    return config.execution.benchmark_protocol


def _generate_suite_id() -> str:
    """Create a collision-resistant UTC-timestamped suite identifier."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"suite_{stamp}_{uuid.uuid4().hex[:8]}"


def _append_log(record: ExperimentRecord, message: str) -> None:
    """Append a UTC-timestamped log line to record.logs."""
    stamp = datetime.now(UTC).isoformat()
    record.logs.append(f"[{stamp}] {message}")


def _persist_experiment_state(
    exp_dir: Path,
    record: ExperimentRecord,
    *,
    tracking_db: TrackingDatabase | None,
    primary_metric: str,
) -> None:
    """Atomically write experiment.json, execution.log, and update SQLite tracking."""
    save_experiment_record(exp_dir, record)
    log_text = "\n".join(record.logs) + ("\n" if record.logs else "")
    atomic_write_text(exp_dir / "execution.log", log_text)
    if tracking_db is not None:
        tracking_db.upsert_experiment(
            record,
            experiment_dir=exp_dir,
            primary_metric=primary_metric,
        )


def _execute_single_candidate(
    *,
    suite_id: str,
    experiment_id: str,
    model_family: str,
    effective_config: RunConfig,
    loaded: LoadedDataset,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    split_metadata: Any,
    environment: dict[str, str],
    package_versions: dict[str, str],
    exp_dir: Path,
    tracking_db: TrackingDatabase | None,
    model_params: Mapping[str, Any] | None = None,
    seed_override: int | None = None,
    threshold_override: float | None = None,
    trial_label: str = "baseline",
) -> ExperimentRecord:
    """Run lifecycle, training, artifact persistence, and validation eval for one candidate."""
    resolved_seed = seed_override if seed_override is not None else effective_config.execution.seed
    requested_params = dict(model_params) if model_params is not None else None
    created_at = datetime.now(UTC).isoformat()
    config_snapshot = {
        "schema_version": effective_config.schema_version,
        "model_family": model_family,
        "trial_label": trial_label,
        "seed": resolved_seed,
        "requested_params": requested_params,
        "run_config": effective_config.model_dump(mode="json"),
        "resolved_params": None,
        "preprocessing": None,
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
        split_metadata=split_metadata,
        environment=dict(environment),
    )
    _append_log(
        record,
        f"CREATED experiment '{experiment_id}' for model '{model_family}' ({trial_label}).",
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
    _append_log(
        record,
        f"VALIDATED & QUEUED (dataset_sha256={loaded.fingerprint.sha256[:12]}, "
        f"split_seed={split_metadata.seed}, train_size={split_metadata.train_size}).",
    )
    _persist_experiment_state(
        exp_dir,
        record,
        tracking_db=tracking_db,
        primary_metric=effective_config.objective.metric,
    )

    record = transition_experiment(
        record,
        ExperimentStatus.RUNNING,
        reason=f"Training '{model_family}' ({trial_label})",
    )
    _append_log(
        record,
        f"RUNNING training on CPU (seed={resolved_seed}, "
        f"n_jobs={effective_config.execution.n_jobs}, params={requested_params}).",
    )
    _persist_experiment_state(
        exp_dir,
        record,
        tracking_db=tracking_db,
        primary_metric=effective_config.objective.metric,
    )

    attempt_start = time.perf_counter()
    try:
        trained = train_baseline_model(
            model_family,
            X_train,
            y_train,
            seed=resolved_seed,
            n_jobs=effective_config.execution.n_jobs,
            model_params=requested_params,
        )
        record.config_snapshot["resolved_params"] = trained.resolved_params
        record.config_snapshot["preprocessing"] = trained.preprocessing_summary
        record.preprocessing_summary = dict(trained.preprocessing_summary)
        record.duration_seconds = trained.duration_seconds
        _append_log(
            record,
            f"Trained '{model_family}' in {trained.duration_seconds:.4f}s "
            f"(numeric={len(trained.preprocessing_summary.get('numeric_columns', []))}, "
            f"bool={len(trained.preprocessing_summary.get('boolean_columns', []))}, "
            f"cat={len(trained.preprocessing_summary.get('categorical_columns', []))}).",
        )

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
        _append_log(
            record,
            f"COMPLETED artifact saved ({artifact_manifest.relative_path}, "
            f"sha256={artifact_manifest.sha256[:12]}, bytes={artifact_manifest.size_bytes}).",
        )

        # D-017: candidate evaluation uses validation split only; test split remains isolated.
        y_val_prob = predict_positive_probabilities(trained.pipeline, X_val)
        if threshold_override is not None:
            val_report = compute_binary_metrics(
                y_val.tolist(),
                y_val_prob,
                split="validation",
                positive_class=str(effective_config.dataset.positive_class),
                threshold=threshold_override,
            )
        elif effective_config.objective.tune_threshold:
            selected_threshold, recommended_threshold, val_report, _ = tune_validation_threshold(
                y_val.tolist(),
                y_val_prob,
                objective=effective_config.objective,
                positive_class=str(effective_config.dataset.positive_class),
            )
            record.config_snapshot["tuned_threshold"] = selected_threshold
            _append_log(
                record,
                f"Validation threshold tuning enabled: used={selected_threshold} "
                f"(recommended={recommended_threshold}, "
                f"default={effective_config.objective.threshold}).",
            )
        else:
            val_report = compute_binary_metrics(
                y_val.tolist(),
                y_val_prob,
                split="validation",
                positive_class=str(effective_config.dataset.positive_class),
                threshold=effective_config.objective.threshold,
            )
        record.validation_report = val_report
        if _should_run_benchmarks(effective_config):
            bench_protocol = _resolve_benchmark_protocol(effective_config)
            bench_report = optimize_and_benchmark_experiment(
                exp_dir,
                X_val=X_val,
                y_val=y_val,
                model_family=model_family,
                objective=effective_config.objective,
                positive_class=str(effective_config.dataset.positive_class),
                threshold=val_report.threshold,
                manifest=artifact_manifest,
                protocol=bench_protocol,
            )
            best_opt = next(
                (
                    opt
                    for opt in bench_report.optimizations
                    if opt.strategy == bench_report.best_accepted_variant
                ),
                None,
            )
            best_bm = (
                best_opt.benchmark
                if best_opt is not None and best_opt.benchmark is not None
                else bench_report.baseline_benchmark
            )
            record.benchmark_summary = {
                "baseline_p95_ms": bench_report.baseline_benchmark.warm_p95_ms,
                "baseline_size_mb": bench_report.baseline_benchmark.serialized_model_size_mb,
                "baseline_peak_memory_mb": bench_report.baseline_benchmark.peak_tracemalloc_mb,
                "best_variant": bench_report.best_accepted_variant,
                "best_p95_ms": best_bm.warm_p95_ms,
                "best_size_mb": best_bm.serialized_model_size_mb,
                "best_cold_start_ms": best_bm.cold_start_ms,
                "best_peak_memory_mb": best_bm.peak_tracemalloc_mb,
                "best_rss_mb": best_bm.process_rss_mb,
            }
            _append_log(
                record,
                f"BENCHMARKED: baseline p95={bench_report.baseline_benchmark.warm_p95_ms:.3f}ms "
                f"({bench_report.baseline_benchmark.serialized_model_size_mb:.4f} MB), "
                f"best={bench_report.best_accepted_variant} p95={best_bm.warm_p95_ms:.3f}ms "
                f"({best_bm.serialized_model_size_mb:.4f} MB).",
            )
        constraint_evals = evaluate_constraints(
            val_report,
            effective_config.objective.constraints,
            benchmark_summary=record.benchmark_summary,
        )

        record.constraint_results = constraint_evals
        record.feasible = all(item.passed for item in constraint_evals)
        record = transition_experiment(
            record,
            ExperimentStatus.EVALUATED,
            reason="Validation metrics and constraints evaluated",
        )
        primary_val = val_report.metrics.get(effective_config.objective.metric)
        primary_str = (
            f"{primary_val.value:.6g}" if primary_val and primary_val.value is not None else "null"
        )
        _append_log(
            record,
            f"EVALUATED on validation: {effective_config.objective.metric}={primary_str}, "
            f"feasible={record.feasible}.",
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
        _append_log(record, f"FAILED ({type(exc).__name__}: {error_msg}).")

    _persist_experiment_state(
        exp_dir,
        record,
        tracking_db=tracking_db,
        primary_metric=effective_config.objective.metric,
    )
    return record


def _finalize_candidate_selection(
    records: list[ExperimentRecord],
    selection: SelectionResult,
    suite_dir: Path,
    *,
    tracking_db: TrackingDatabase | None,
    primary_metric: str,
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
            _append_log(updated, f"SELECTED: {selection.reason}")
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
            _append_log(updated, f"REJECTED: {reject_reason}")

        exp_dir = suite_dir / "experiments" / updated.experiment_id
        _persist_experiment_state(
            exp_dir,
            updated,
            tracking_db=tracking_db,
            primary_metric=primary_metric,
        )
        final_records.append(updated)

    return final_records


def _evaluate_selected_and_diagnose(
    selected_experiment_id: str | None,
    records: list[ExperimentRecord],
    suite_dir: Path,
    split: DatasetSplit,
    effective_config: RunConfig,
) -> tuple[EvaluationReport | None, EvaluationDiagnosticsReport | None]:
    """Verify and load the single selected artifact once, score test once, and diagnose on val."""
    if selected_experiment_id is None:
        return None, None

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
    eval_threshold = (
        selected_record.validation_report.threshold
        if selected_record.validation_report is not None
        else effective_config.objective.threshold
    )
    y_test_prob = predict_positive_probabilities(verified_pipeline, split.X_test)
    test_report = compute_binary_metrics(
        split.y_test.tolist(),
        y_test_prob,
        split="test",
        positive_class=str(effective_config.dataset.positive_class),
        threshold=eval_threshold,
    )

    raw_seed = selected_record.config_snapshot.get("seed")
    sel_seed = (
        raw_seed
        if isinstance(raw_seed, int) and not isinstance(raw_seed, bool)
        else effective_config.execution.seed
    )
    diagnostics_report = build_validation_diagnostics(
        verified_pipeline,
        split.X_val,
        split.y_val,
        experiment_id=selected_record.experiment_id,
        model_family=selected_record.model_family or "unknown",
        objective=effective_config.objective,
        positive_class=str(effective_config.dataset.positive_class),
        threshold_used=eval_threshold,
        seed=sel_seed,
        n_jobs=effective_config.execution.n_jobs,
    )
    atomic_write_json(exp_dir / "diagnostics.json", diagnostics_report)
    return test_report, diagnostics_report


def _mirror_to_mlflow(
    records: list[ExperimentRecord],
    *,
    suite_dir: Path,
    effective_config: RunConfig,
    tracking_db: TrackingDatabase,
    mlflow_adapter: MLflowTrackingAdapter | None,
) -> tuple[list[ExperimentRecord], list[str]]:
    """Mirror finalized experiment records to optional MLflow adapter without losing local truth."""
    tracking_uri = effective_config.execution.mlflow_tracking_uri
    if mlflow_adapter is None and tracking_uri is None:
        return records, []

    warnings_out: list[str] = []
    adapter: MLflowTrackingAdapter | None = mlflow_adapter
    if adapter is None and tracking_uri is not None:
        try:
            adapter = MLflowTrackingAdapter(tracking_uri=tracking_uri)
        except PersistenceError as exc:
            if effective_config.execution.mlflow_strict:
                raise
            warnings_out.append(f"MLflow initialization skipped: {exc}")

    updated_records: list[ExperimentRecord] = []
    for record in records:
        exp_dir = suite_dir / "experiments" / record.experiment_id
        updated = record.model_copy(deep=True)
        if adapter is None:
            updated.tracking_warnings.extend(warnings_out)
            _persist_experiment_state(
                exp_dir,
                updated,
                tracking_db=tracking_db,
                primary_metric=effective_config.objective.metric,
            )
            updated_records.append(updated)
            continue

        try:
            run_id = adapter.log_experiment(updated, experiment_dir=exp_dir, suite_dir=suite_dir)
            _append_log(updated, f"Mirrored experiment to MLflow (run_id={run_id}).")
        except Exception as exc:
            if effective_config.execution.mlflow_strict:
                raise PersistenceError(
                    f"MLflow tracking failed for '{updated.experiment_id}': {exc}"
                ) from exc
            msg = f"MLflow tracking failed for '{updated.experiment_id}': {exc}"
            warnings_out.append(msg)
            updated.tracking_warnings.append(msg)
            _append_log(updated, f"WARNING: {msg}")

        _persist_experiment_state(
            exp_dir,
            updated,
            tracking_db=tracking_db,
            primary_metric=effective_config.objective.metric,
        )
        updated_records.append(updated)

    return updated_records, warnings_out


def run_experiment_suite(
    config: RunConfig,
    *,
    data_path: Path | None = None,
    config_base_dir: Path | None = None,
    output_dir: Path | None = None,
    mlflow_adapter: MLflowTrackingAdapter | None = None,
    agent_backend: PlannerBackend | None = None,
) -> SuiteExecutionOutput:
    """Execute a bounded serial experiment suite with tracking and protected test evaluation."""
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

    tracking_db_path = (
        Path(effective_config.execution.tracking_db_path).resolve()
        if effective_config.execution.tracking_db_path is not None
        else resolved_output_dir / "neuroforge.db"
    )
    tracking_db = TrackingDatabase(tracking_db_path)
    created_at_utc = datetime.now(UTC).isoformat()
    initial_summary = SuiteSummary(
        suite_id=suite_id,
        created_at_utc=created_at_utc,
        selection=SelectionResult(
            policy=SELECTION_POLICY,
            reason="Suite execution in progress",
        ),
        final_test_report=None,
    )
    tracking_db.upsert_suite(
        initial_summary,
        suite_dir=suite_dir,
        dataset_fingerprint=loaded.fingerprint,
        objective_metric=effective_config.objective.metric,
        objective_direction=effective_config.objective.direction,
        config_snapshot_yaml=config_snapshot_yaml,
    )

    package_versions = collect_package_versions()
    environment = _collect_environment_metadata(package_versions)

    candidate_records: list[ExperimentRecord] = []
    next_exp_index = 1
    max_total = effective_config.hpo.max_total_experiments

    for model_family in effective_config.execution.models:
        if len(candidate_records) >= max_total:
            break
        experiment_id = f"exp_{next_exp_index:03d}_{model_family}"
        next_exp_index += 1
        exp_dir = suite_dir / "experiments" / experiment_id
        record = _execute_single_candidate(
            suite_id=suite_id,
            experiment_id=experiment_id,
            model_family=model_family,
            effective_config=effective_config,
            loaded=loaded,
            X_train=split.X_train,
            y_train=split.y_train,
            X_val=split.X_val,
            y_val=split.y_val,
            split_metadata=split.metadata,
            environment=environment,
            package_versions=package_versions,
            exp_dir=exp_dir,
            tracking_db=tracking_db,
            trial_label="baseline",
        )
        candidate_records.append(record)

    hpo_summaries: list[dict[str, Any]] = []
    if effective_config.hpo.enabled:
        for model_offset, model_family in enumerate(effective_config.execution.models):
            remaining_budget = max_total - len(candidate_records)
            if remaining_budget <= 0:
                break
            n_trials = min(effective_config.hpo.max_trials_per_model, remaining_budget)
            search_space = resolve_search_space(
                model_family,
                effective_config.hpo.custom_search_spaces,
            )

            def _evaluate_hpo_trial(
                trial_num: int,
                suggested_params: dict[str, Any],
                trial_seed: int,
                *,
                _family: str = model_family,
            ) -> ExperimentRecord:
                nonlocal next_exp_index
                exp_id = f"exp_{next_exp_index:03d}_{_family}_hpo_{trial_num:03d}"
                next_exp_index += 1
                exp_dir = suite_dir / "experiments" / exp_id
                return _execute_single_candidate(
                    suite_id=suite_id,
                    experiment_id=exp_id,
                    model_family=_family,
                    effective_config=effective_config,
                    loaded=loaded,
                    X_train=split.X_train,
                    y_train=split.y_train,
                    X_val=split.X_val,
                    y_val=split.y_val,
                    split_metadata=split.metadata,
                    environment=environment,
                    package_versions=package_versions,
                    exp_dir=exp_dir,
                    tracking_db=tracking_db,
                    model_params=suggested_params,
                    seed_override=trial_seed,
                    trial_label=f"hpo_trial_{trial_num}",
                )

            hpo_result = run_optuna_search(
                model_family=model_family,
                objective=effective_config.objective,
                search_space=search_space,
                n_trials=n_trials,
                timeout_seconds=effective_config.hpo.timeout_seconds_per_model,
                seed=effective_config.hpo.seed + model_offset * 1000,
                evaluate_trial=_evaluate_hpo_trial,
            )
            candidate_records.extend(hpo_result.records)
            hpo_summaries.append(asdict(hpo_result.summary))

        atomic_write_json(
            suite_dir / "hpo_summary.json",
            {"schema_version": "1.0", "studies": hpo_summaries},
        )

    decision_trace: AgentDecisionTrace | None = None
    if effective_config.agent.enabled:
        agent_max_total = max(
            len(candidate_records),
            effective_config.agent.max_total_experiments,
        )

        def _execute_agent_candidate(
            agent_model_family: str,
            agent_params: dict[str, Any],
            agent_threshold: float | None,
            agent_label: str,
        ) -> ExperimentRecord:
            nonlocal next_exp_index
            exp_id = f"exp_{next_exp_index:03d}_{agent_model_family}_agent"
            next_exp_index += 1
            exp_dir = suite_dir / "experiments" / exp_id
            return _execute_single_candidate(
                suite_id=suite_id,
                experiment_id=exp_id,
                model_family=agent_model_family,
                effective_config=effective_config,
                loaded=loaded,
                X_train=split.X_train,
                y_train=split.y_train,
                X_val=split.X_val,
                y_val=split.y_val,
                split_metadata=split.metadata,
                environment=environment,
                package_versions=package_versions,
                exp_dir=exp_dir,
                tracking_db=tracking_db,
                model_params=agent_params or None,
                threshold_override=agent_threshold,
                trial_label=agent_label,
            )

        candidate_records, decision_trace = run_agentic_planning_loop(
            suite_id=suite_id,
            effective_config=effective_config,
            dataset_profile=dataset_profile,
            initial_experiments=candidate_records,
            execute_candidate=_execute_agent_candidate,
            backend=agent_backend,
            max_iterations=effective_config.agent.max_iterations,
            max_total_experiments=agent_max_total,
            max_consecutive_invalid=effective_config.agent.max_consecutive_invalid_proposals,
        )
        atomic_write_json(suite_dir / "decision_trace.json", decision_trace)

    selection = select_candidate(candidate_records, effective_config.objective)
    final_records = _finalize_candidate_selection(
        candidate_records,
        selection,
        suite_dir,
        tracking_db=tracking_db,
        primary_metric=effective_config.objective.metric,
    )
    final_records, mlflow_warnings = _mirror_to_mlflow(
        final_records,
        suite_dir=suite_dir,
        effective_config=effective_config,
        tracking_db=tracking_db,
        mlflow_adapter=mlflow_adapter,
    )

    final_test_report, selected_diagnostics = _evaluate_selected_and_diagnose(
        selection.selected_experiment_id,
        final_records,
        suite_dir,
        split,
        effective_config,
    )

    summary = SuiteSummary(
        suite_id=suite_id,
        created_at_utc=created_at_utc,
        selection=selection,
        final_test_report=final_test_report,
    )
    save_suite_summary(suite_dir, summary)
    tracking_db.upsert_suite(
        summary,
        suite_dir=suite_dir,
        dataset_fingerprint=loaded.fingerprint,
        objective_metric=effective_config.objective.metric,
        objective_direction=effective_config.objective.direction,
        config_snapshot_yaml=config_snapshot_yaml,
    )

    benchmark_reports: dict[str, BenchmarkComparisonReport] = {}
    if _should_run_benchmarks(effective_config):
        import json as _json

        for rec in final_records:
            bm_path = suite_dir / "experiments" / rec.experiment_id / "benchmark_report.json"
            if bm_path.is_file():
                benchmark_reports[rec.experiment_id] = BenchmarkComparisonReport.model_validate(
                    _json.loads(bm_path.read_text(encoding="utf-8"))
                )

    atomic_write_json(
        suite_dir / "selection_report.json",
        {
            "schema_version": "1.0",
            "suite_id": suite_id,
            "selection": selection.model_dump(mode="json"),
            "candidates": [
                {
                    "experiment_id": rec.experiment_id,
                    "model_family": rec.model_family,
                    "status": rec.status.value,
                    "feasible": rec.feasible,
                    "constraints": [c.model_dump(mode="json") for c in rec.constraint_results],
                    "benchmark_summary": rec.benchmark_summary,
                }
                for rec in final_records
            ],
            "limitations": [
                "Candidate feasibility and Pareto dominance reflect measured validation and local "
                "benchmark protocols; production workload traffic may differ."
            ],
        },
    )

    all_warnings = list(loaded.warnings) + list(dict.fromkeys(mlflow_warnings))
    return SuiteExecutionOutput(
        suite_dir=suite_dir,
        summary=summary,
        experiments=final_records,
        warnings=all_warnings,
        dataset_profile=dataset_profile,
        hpo_summaries=hpo_summaries,
        selected_diagnostics=selected_diagnostics,
        benchmark_reports=benchmark_reports,
        decision_trace=decision_trace,
    )


def _load_experiment_context(
    suite_dir: Path,
    experiment_id: str,
    *,
    data_override: Path | None = None,
) -> tuple[RunConfig, ExperimentRecord, DatasetSplit, Path]:
    """Validate suite/experiment paths, split data, and verify artifact manifest."""
    suite_path = Path(suite_dir).resolve()
    if not suite_path.is_dir():
        raise PersistenceError(f"Suite directory not found: '{suite_path}'.")
    clean_exp_id = experiment_id.strip() if isinstance(experiment_id, str) else ""
    if (
        not clean_exp_id
        or clean_exp_id in {".", ".."}
        or any(token in clean_exp_id for token in ("/", "\\", ":", "\x00"))
        or ".." in clean_exp_id
    ):
        raise PersistenceError(f"Invalid experiment_id: {experiment_id!r}.")

    cfg_path = suite_path / "config_snapshot.yaml"
    if not cfg_path.is_file():
        raise PersistenceError(f"Missing config_snapshot.yaml in '{suite_path}'.")
    run_config = load_run_config_from_yaml(cfg_path.read_text(encoding="utf-8"))

    exp_dir = (suite_path / "experiments" / clean_exp_id).resolve()
    if not exp_dir.is_relative_to(suite_path):
        raise PersistenceError(f"Experiment path '{exp_dir}' escapes suite directory.")
    record = load_experiment_record(exp_dir / "experiment.json")
    if record.artifact_manifest is None:
        raise PersistenceError(
            f"Experiment '{experiment_id}' (status={record.status.value}) has no artifact."
        )

    if data_override is not None:
        ds_cfg = run_config.dataset.model_copy(update={"path": str(Path(data_override).resolve())})
        loaded = load_and_validate_dataset(ds_cfg, base_dir=None)
    else:
        loaded = load_and_validate_dataset(run_config.dataset, base_dir=suite_path)

    split = create_dataset_split(loaded, run_config.split)
    manifest = load_artifact_manifest(exp_dir)
    if manifest != record.artifact_manifest:
        raise ArtifactIntegrityError(f"Artifact manifest mismatch for '{experiment_id}'.")
    return run_config, record, split, exp_dir


def diagnose_experiment(
    suite_dir: Path,
    experiment_id: str,
    *,
    data_override: Path | None = None,
) -> EvaluationDiagnosticsReport:
    """Run validation-only Phase 5 evaluation and failure diagnostics for a tracked experiment."""
    run_config, record, split, exp_dir = _load_experiment_context(
        suite_dir,
        experiment_id,
        data_override=data_override,
    )
    assert record.artifact_manifest is not None
    pipeline = load_verified_model_artifact(exp_dir, record.artifact_manifest)

    threshold_used = (
        record.validation_report.threshold
        if record.validation_report is not None
        else run_config.objective.threshold
    )
    raw_seed = record.config_snapshot.get("seed")
    seed = (
        raw_seed
        if isinstance(raw_seed, int) and not isinstance(raw_seed, bool)
        else run_config.execution.seed
    )
    report = build_validation_diagnostics(
        pipeline,
        split.X_val,
        split.y_val,
        experiment_id=record.experiment_id,
        model_family=record.model_family or "unknown",
        objective=run_config.objective,
        positive_class=str(run_config.dataset.positive_class),
        threshold_used=threshold_used,
        seed=seed,
        n_jobs=run_config.execution.n_jobs,
    )
    atomic_write_json(exp_dir / "diagnostics.json", report)
    return report


def benchmark_experiment(
    suite_dir: Path,
    experiment_id: str,
    *,
    protocol: BenchmarkProtocolConfig | None = None,
    data_override: Path | None = None,
) -> BenchmarkComparisonReport:
    """Run Phase 6 latency/size/memory benchmarking and ONNX/compression optimization."""
    run_config, record, split, exp_dir = _load_experiment_context(
        suite_dir,
        experiment_id,
        data_override=data_override,
    )
    assert record.artifact_manifest is not None
    threshold_used = (
        record.validation_report.threshold
        if record.validation_report is not None
        else run_config.objective.threshold
    )
    return optimize_and_benchmark_experiment(
        exp_dir,
        X_val=split.X_val,
        y_val=split.y_val,
        model_family=record.model_family or "unknown",
        objective=run_config.objective,
        positive_class=str(run_config.dataset.positive_class),
        threshold=threshold_used,
        manifest=record.artifact_manifest,
        protocol=protocol or run_config.execution.benchmark_protocol,
    )
