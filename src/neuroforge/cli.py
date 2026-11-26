"""Command-line interface for NeuroForge."""

import json
import os
import re
from pathlib import Path
from typing import Literal

import typer

from neuroforge import __version__
from neuroforge.agent import interpret_objective_text, load_local_dotenv
from neuroforge.app import (
    SuiteExecutionOutput,
    benchmark_experiment,
    diagnose_experiment,
    reproduce_experiment,
    run_experiment_suite,
)
from neuroforge.data import load_and_validate_dataset, profile_dataset
from neuroforge.domain import (
    AgentDecisionTrace,
    BenchmarkProtocolConfig,
    DatasetConfig,
    DatasetProfileReport,
    EvaluationReport,
    ExperimentRecord,
    FindingCategory,
    MetricValue,
    NeuroForgeError,
    RegistryStage,
    load_run_config_from_yaml,
)
from neuroforge.domain.experiment import DEFAULT_ARTIFACT_TRUST_NOTICE
from neuroforge.ml import (
    export_deployment_package,
    predict_with_bundle_dir,
    predict_with_registered_model,
)
from neuroforge.storage import ModelRegistry, TrackingDatabase, atomic_write_json

app = typer.Typer(
    name="neuroforge",
    help="NeuroForge: deterministic ML experimentation and optimization platform.",
    no_args_is_help=True,
)


def _format_metric_value(metric: MetricValue | None) -> str:
    """Format a measured MetricValue truthfully, preserving null + reason."""
    if metric is None:
        return "n/a"
    if metric.value is None:
        return f"null ({metric.reason or 'undefined'})"
    return f"{metric.value:.4f}"


def _echo_suite_summary(output: SuiteExecutionOutput, primary_metric: str) -> None:
    """Print structured, evidence-grounded suite results to stdout."""
    summary = output.summary
    selection = summary.selection
    first_record = output.experiments[0]
    fingerprint = first_record.dataset_fingerprint
    split_meta = first_record.split_metadata

    typer.echo(f"Suite ID:        {summary.suite_id}")
    typer.echo(f"Suite Dir:       {output.suite_dir}")
    typer.echo(
        f"Dataset:         {fingerprint.file_path} "
        f"({fingerprint.num_rows} rows x {fingerprint.num_columns} cols)"
    )
    typer.echo(f"Dataset SHA-256: {fingerprint.sha256}")

    if output.warnings:
        typer.echo("Warnings:")
        for warning in output.warnings:
            typer.echo(f"  - {warning}")
    else:
        typer.echo("Warnings:        none")

    typer.echo(
        f"Split:           strategy={split_meta.strategy}, seed={split_meta.seed}, "
        f"train={split_meta.train_size}, val={split_meta.val_size}, test={split_meta.test_size}"
    )
    _echo_profile_line(output.dataset_profile)

    typer.echo("Experiments:")
    for exp in output.experiments:
        model_label = exp.model_family or "unknown"
        if exp.validation_report is not None:
            metric_display = _format_metric_value(exp.validation_report.metrics.get(primary_metric))
            detail = f"{primary_metric}={metric_display}, feasible={exp.feasible}"
        elif exp.error is not None:
            detail = f"error={exp.error.error_type}: {exp.error.message}"
        else:
            detail = f"feasible={exp.feasible}"
        typer.echo(f"  - {exp.experiment_id} [{exp.status.value}] model={model_label} | {detail}")

    typer.echo("Selection:")
    typer.echo(f"  Selected ID:     {selection.selected_experiment_id or 'None'}")
    typer.echo(f"  Selected Model:  {selection.selected_model_family or 'None'}")
    typer.echo(f"  Policy:          {selection.policy}")
    typer.echo(f"  Reason:          {selection.reason}")
    if selection.pareto_frontier:
        typer.echo("Pareto Frontier:")
        for entry in selection.pareto_frontier:
            marker = "*" if entry.is_pareto_optimal else " "
            typer.echo(f"  [{marker}] {entry.experiment_id}: {entry.tradeoff_summary}")
    if output.hpo_summaries:
        typer.echo("HPO Studies:")
        for study in output.hpo_summaries:
            typer.echo(
                f"  - {study['model_family']}: executed={study['executed_trials']}, "
                f"completed={study['completed_trials']}, failed={study['failed_trials']}, "
                f"feasible={study['feasible_trials']}, best={study['best_experiment_id']}"
            )

    _echo_test_evaluation(summary.final_test_report)
    if output.selected_diagnostics is not None:
        diag = output.selected_diagnostics
        brier_s = f"{diag.brier_score:.4f}" if diag.brier_score is not None else "null"
        ece_s = f"{diag.ece:.4f}" if diag.ece is not None else "null"
        rec_t = (
            f"{diag.recommended_validation_threshold:.2f}"
            if diag.recommended_validation_threshold is not None
            else "none"
        )
        typer.echo(
            f"Validation Diagnostics: brier={brier_s}, ece={ece_s}, "
            f"threshold_used={diag.threshold_used:.2f}, recommended_threshold={rec_t}"
        )
    if output.decision_trace is not None:
        _echo_agent_trace_summary(output.decision_trace)
    _echo_artifact_trust_notice(output.experiments, selection.selected_experiment_id)


def _echo_agent_trace_summary(trace: AgentDecisionTrace) -> None:
    executed = sum(1 for step in trace.steps if step.executed_experiment_id is not None)
    rejected = sum(1 for step in trace.steps if not step.validation.valid)
    typer.echo(
        f"Agent Planning ({trace.planner_backend}): steps={len(trace.steps)}, "
        f"executed={executed}, rejected={rejected}, stop_reason={trace.stop_reason}"
    )


def _echo_test_evaluation(test_report: EvaluationReport | None) -> None:
    """Print protected test-set evaluation metrics if a candidate was selected."""
    if test_report is None:
        typer.echo(
            "Final Test Evaluation: skipped (no feasible candidate selected; test set untouched)."
        )
        return

    cm = test_report.confusion_matrix
    typer.echo(
        f"Final Test Evaluation (split={test_report.split}, "
        f"positive_class={test_report.positive_class}, threshold={test_report.threshold}):"
    )
    metric_parts = [
        f"{name}={_format_metric_value(test_report.metrics.get(name))}"
        for name in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")
    ]
    typer.echo(f"  Metrics:          {', '.join(metric_parts)}")
    typer.echo(f"  Confusion Matrix: tn={cm['tn']}, fp={cm['fp']}, fn={cm['fn']}, tp={cm['tp']}")


def _echo_artifact_trust_notice(
    experiments: list[ExperimentRecord],
    selected_experiment_id: str | None,
) -> None:
    """Print SHA-256 verification provenance and D-018 pickle/joblib trust boundary."""
    if selected_experiment_id is not None:
        selected = next(
            (exp for exp in experiments if exp.experiment_id == selected_experiment_id),
            None,
        )
        if selected is not None and selected.artifact_manifest is not None:
            manifest = selected.artifact_manifest
            typer.echo(f"Selected Artifact: {manifest.relative_path} (sha256={manifest.sha256})")
            typer.echo(f"Artifact Trust Notice: {manifest.trust_notice}")
            return

    typer.echo(f"Artifact Trust Notice: {DEFAULT_ARTIFACT_TRUST_NOTICE}")


def _parse_cli_positive_class(raw: str) -> bool | int | float | str:
    """Parse CLI positive-class strings safely without YAML 1.1 yes/no bool quirks."""
    stripped = raw.strip()
    if stripped in {"true", "True", "TRUE"}:
        return True
    if stripped in {"false", "False", "FALSE"}:
        return False
    if re.fullmatch(r"[+-]?\d+", stripped):
        return int(stripped)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)", stripped):
        return float(stripped)
    return raw


def _count_findings_by_category(profile: DatasetProfileReport) -> dict[FindingCategory, int]:
    counts = {category: 0 for category in FindingCategory}
    for finding in profile.findings:
        counts[finding.category] += 1
    return counts


def _echo_profile_line(profile: DatasetProfileReport) -> None:
    counts = _count_findings_by_category(profile)
    typer.echo(
        "Dataset Profile: "
        f"duplicates={profile.duplicate_row_count}, "
        f"cross_split_dups={profile.cross_split_duplicate_count}, "
        f"imbalance={profile.target_analysis.imbalance_severity}, "
        f"findings(verified={counts[FindingCategory.VERIFIED_ISSUE]}, "
        f"statistical={counts[FindingCategory.STATISTICAL_WARNING]}, "
        f"heuristic={counts[FindingCategory.HEURISTIC_SUSPICION]}, "
        f"unknown={counts[FindingCategory.UNKNOWN]})"
    )


def _echo_profile_report(profile: DatasetProfileReport, saved_path: Path | None) -> None:
    fp = profile.dataset_fingerprint
    ta = profile.target_analysis
    typer.echo(f"Dataset:         {fp.file_path} ({fp.num_rows} rows x {fp.num_columns} cols)")
    typer.echo(f"Dataset SHA-256: {fp.sha256}")
    typer.echo(
        f"Target:          {ta.target_column} (positive_class={ta.positive_class}, "
        f"positive_ratio={ta.positive_ratio:.4f}, imbalance={ta.imbalance_severity})"
    )
    typer.echo(
        f"Duplicates:      {profile.duplicate_row_count} ({profile.duplicate_row_ratio:.2%})"
    )
    typer.echo(f"Leakage Scope:   {profile.leakage_assessment.scope}")
    typer.echo(f"Findings ({len(profile.findings)}):")
    for finding in profile.findings:
        col_part = f" [{finding.column}]" if finding.column else ""
        typer.echo(
            f"  - [{finding.category.value}/{finding.severity.value}] "
            f"{finding.code}{col_part}: {finding.message}"
        )
    if profile.recommendations:
        typer.echo("Recommendations:")
        for rec in profile.recommendations:
            typer.echo(f"  - {rec}")
    typer.echo("Limitations:")
    for lim in profile.leakage_assessment.limitations:
        typer.echo(f"  - {lim}")
    if saved_path is not None:
        typer.echo(f"Report JSON:     {saved_path}")


@app.command("profile")
def profile_cmd(
    data: Path = typer.Option(..., "--data", help="Path to the input CSV dataset."),
    target: str = typer.Option(..., "--target", help="Name of the binary target column."),
    positive_class: str = typer.Option(
        ...,
        "--positive-class",
        help="Positive-class label (supports strings like 'yes', integers like '1', or booleans).",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help="Optional output path to write DatasetProfileReport JSON atomically.",
    ),
    max_file_size_mb: float = typer.Option(
        100.0,
        "--max-file-size-mb",
        help="Maximum CSV file size guardrail in MiB.",
    ),
    max_rows: int = typer.Option(
        200_000,
        "--max-rows",
        help="Maximum row count guardrail.",
    ),
    high_cardinality_threshold: int = typer.Option(
        50,
        "--high-cardinality-threshold",
        help="Warn when categorical unique values exceed this threshold.",
    ),
) -> None:
    """Profile a CSV dataset for structure, quality issues, and categorized leakage risks."""
    parsed_positive = _parse_cli_positive_class(positive_class)
    try:
        dataset_cfg = DatasetConfig(
            path=str(data),
            target=target,
            positive_class=parsed_positive,
            max_file_size_mb=max_file_size_mb,
            max_rows=max_rows,
            high_cardinality_threshold=high_cardinality_threshold,
        )
        loaded = load_and_validate_dataset(dataset_cfg)
        report = profile_dataset(
            loaded,
            positive_class_label=str(parsed_positive),
            high_cardinality_threshold=dataset_cfg.high_cardinality_threshold,
        )
        saved_path: Path | None = None
        if output is not None:
            saved_path = output.resolve()
            atomic_write_json(saved_path, report)
    except (NeuroForgeError, ValueError) as exc:
        typer.echo(f"Error ({type(exc).__name__}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    _echo_profile_report(report, saved_path=saved_path)


@app.command("version")
def version_cmd() -> None:
    """Print the installed NeuroForge version."""
    typer.echo(f"neuroforge {__version__}")


@app.command("run")
def run_cmd(
    config: Path = typer.Option(..., "--config", help="Path to the YAML RunConfig file."),
    data: Path | None = typer.Option(
        None,
        "--data",
        help="Optional CSV dataset path overriding dataset.path in config.",
    ),
    output_dir: Path | None = typer.Option(
        None,
        "--output-dir",
        help="Optional output directory overriding execution.output_dir in config.",
    ),
) -> None:
    """Execute a NeuroForge Phase 1 baseline experiment suite."""
    try:
        resolved_config_path = config.resolve()
    except OSError as exc:
        typer.echo(f"Error: Invalid config path '{config}': {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if not resolved_config_path.exists():
        typer.echo(f"Error: Config file not found: '{resolved_config_path}'.", err=True)
        raise typer.Exit(code=1)
    if not resolved_config_path.is_file():
        typer.echo(
            f"Error: Config path is not a regular file: '{resolved_config_path}'.",
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        yaml_text = resolved_config_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        typer.echo(
            f"Error: Failed to read config file '{resolved_config_path}': {exc}",
            err=True,
        )
        raise typer.Exit(code=1) from exc

    try:
        run_config = load_run_config_from_yaml(yaml_text)
        output = run_experiment_suite(
            run_config,
            data_path=data,
            config_base_dir=resolved_config_path.parent,
            output_dir=output_dir,
        )
    except NeuroForgeError as exc:
        typer.echo(f"Error ({type(exc).__name__}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    _echo_suite_summary(output, primary_metric=run_config.objective.metric)


def _resolve_tracking_db(output_dir: Path, db: Path | None) -> Path:
    return db.resolve() if db is not None else (output_dir.resolve() / "neuroforge.db")


@app.command("history")
def history_cmd(
    output_dir: Path = typer.Option(
        Path("runs"),
        "--output-dir",
        help="Root runs directory containing neuroforge.db.",
    ),
    db: Path | None = typer.Option(
        None,
        "--db",
        help="Optional explicit path to SQLite tracking database.",
    ),
    limit: int = typer.Option(20, "--limit", min=1, max=200, help="Maximum suites to list."),
) -> None:
    """List recorded NeuroForge suites from the local SQLite tracking index."""
    db_path = _resolve_tracking_db(output_dir, db)
    if not db_path.is_file():
        typer.echo(f"No tracking database found at '{db_path}'.")
        return

    try:
        tracking_db = TrackingDatabase(db_path)
        suites = tracking_db.list_suites(limit=limit)
    except NeuroForgeError as exc:
        typer.echo(f"Error ({type(exc).__name__}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if not suites:
        typer.echo(f"Tracking DB ({db_path}) contains 0 suites.")
        return

    typer.echo(f"Suites ({len(suites)} shown, db={db_path}):")
    for suite in suites:
        winner = suite.selected_model_family or "None"
        test_val = (
            f"{suite.test_primary_metric:.4f}" if suite.test_primary_metric is not None else "n/a"
        )
        typer.echo(
            f"  - {suite.suite_id} | {suite.created_at_utc} | "
            f"dataset={suite.dataset_sha256[:12]} | exps={suite.experiment_count} | "
            f"winner={winner} | test_{suite.objective_metric}={test_val}"
        )


@app.command("show")
def show_cmd(
    suite_id: str = typer.Argument(..., help="Suite identifier to reconstruct and inspect."),
    output_dir: Path = typer.Option(
        Path("runs"),
        "--output-dir",
        help="Root runs directory containing neuroforge.db.",
    ),
    db: Path | None = typer.Option(
        None,
        "--db",
        help="Optional explicit path to SQLite tracking database.",
    ),
) -> None:
    """Inspect a tracked suite and reconstruct experiment provenance from SQLite."""
    db_path = _resolve_tracking_db(output_dir, db)
    if not db_path.is_file():
        typer.echo(f"Error: Tracking database not found at '{db_path}'.", err=True)
        raise typer.Exit(code=1)

    try:
        tracking_db = TrackingDatabase(db_path)
        suite = tracking_db.get_suite(suite_id)
        if suite is None:
            typer.echo(f"Error: Suite '{suite_id}' not found in '{db_path}'.", err=True)
            raise typer.Exit(code=1)
        summary = tracking_db.reconstruct_suite_summary(suite_id)
        experiments = tracking_db.list_experiments(suite_id=suite_id)
    except NeuroForgeError as exc:
        typer.echo(f"Error ({type(exc).__name__}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Suite ID:        {suite.suite_id}")
    typer.echo(f"Suite Dir:       {suite.suite_dir}")
    typer.echo(f"Created At:      {suite.created_at_utc}")
    typer.echo(
        f"Dataset:         {suite.dataset_path} "
        f"({suite.dataset_num_rows} rows x {suite.dataset_num_columns} cols)"
    )
    typer.echo(f"Dataset SHA-256: {suite.dataset_sha256}")
    typer.echo(f"Objective:       {suite.objective_direction} {suite.objective_metric}")
    typer.echo(f"Experiments ({len(experiments)}):")
    for entry in experiments:
        record = tracking_db.get_experiment(suite_id, entry.experiment_id)
        metric_str = (
            f"{entry.primary_metric_value:.4f}"
            if entry.primary_metric_value is not None
            else "null"
        )
        sha_str = entry.artifact_sha256[:12] if entry.artifact_sha256 else "none"
        dur_str = f"{entry.duration_seconds:.3f}s" if entry.duration_seconds is not None else "n/a"
        typer.echo(
            f"  - {entry.experiment_id} [{entry.status.value}] model={entry.model_family} | "
            f"{entry.primary_metric_name}={metric_str}, feasible={entry.feasible}, "
            f"duration={dur_str}, artifact={sha_str}"
        )
        if record is not None and record.preprocessing_summary:
            typer.echo(f"      preprocessing={record.preprocessing_summary}")
        if record is not None and record.tracking_warnings:
            typer.echo(f"      tracking_warnings={record.tracking_warnings}")

    if summary is not None:
        typer.echo(
            f"Selection:       {summary.selection.selected_experiment_id or 'None'} "
            f"({summary.selection.reason})"
        )
        _echo_test_evaluation(summary.final_test_report)


@app.command("reproduce")
def reproduce_cmd(
    suite_dir: Path = typer.Argument(..., help="Path to the persisted suite directory."),
    experiment_id: str = typer.Argument(..., help="Experiment ID inside the suite."),
    retrain: bool = typer.Option(
        True,
        "--retrain/--no-retrain",
        help="Retrain from config_snapshot and verify reproduced metrics match.",
    ),
    data: Path | None = typer.Option(
        None,
        "--data",
        help="Optional override path to the dataset CSV.",
    ),
    tolerance: float = typer.Option(
        1e-9,
        "--tolerance",
        min=0.0,
        help="Maximum allowed absolute difference for numeric metric verification.",
    ),
) -> None:
    """Verify dataset/split/artifact integrity and reproduce a tracked experiment."""
    try:
        result = reproduce_experiment(
            suite_dir,
            experiment_id,
            retrain=retrain,
            data_override=data,
            tolerance=tolerance,
        )
    except (NeuroForgeError, ValueError) as exc:
        typer.echo(f"Error ({type(exc).__name__}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Suite ID:                  {result.suite_id}")
    typer.echo(f"Experiment ID:             {result.experiment_id} ({result.model_family})")
    typer.echo(f"Dataset SHA-256 Matched:   {result.dataset_sha256_matched}")
    typer.echo(f"Split Metadata Matched:    {result.split_matched}")
    typer.echo(f"Artifact Verified:         {result.artifact_verified}")
    typer.echo(f"Validation Metrics Match:  {result.validation_metrics_matched}")
    typer.echo(f"Max Metric Diff (Loaded):  {result.max_metric_diff}")
    typer.echo(f"Retrained Metrics Match:   {result.retrained_metrics_matched}")
    typer.echo(f"Max Metric Diff (Retrain): {result.retrained_max_metric_diff}")
    typer.echo(f"Reproducible:              {result.reproducible}")
    for detail in result.details:
        typer.echo(f"  - {detail}")

    if not result.reproducible:
        raise typer.Exit(code=1)


@app.command("diagnose")
def diagnose_cmd(
    suite_dir: Path = typer.Argument(..., help="Path to the persisted suite directory."),
    experiment_id: str = typer.Argument(..., help="Experiment ID inside the suite."),
    output: Path | None = typer.Option(
        None,
        "--output",
        help="Optional explicit output path for diagnostics JSON.",
    ),
    data: Path | None = typer.Option(
        None,
        "--data",
        help="Optional override path to the dataset CSV.",
    ),
) -> None:
    """Run Phase 5 validation-only evaluation, calibration, and failure diagnostics."""
    try:
        report = diagnose_experiment(suite_dir, experiment_id, data_override=data)
        if output is not None:
            atomic_write_json(output.resolve(), report)
    except (NeuroForgeError, ValueError) as exc:
        typer.echo(f"Error ({type(exc).__name__}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    brier_s = f"{report.brier_score:.4f}" if report.brier_score is not None else "null"
    ece_s = f"{report.ece:.4f}" if report.ece is not None else "null"
    loss_s = f"{report.log_loss:.4f}" if report.log_loss is not None else "null"
    rec_t = (
        f"{report.recommended_validation_threshold:.2f}"
        if report.recommended_validation_threshold is not None
        else "none"
    )
    typer.echo(
        f"Diagnostics ({report.experiment_id}, model={report.model_family}, split={report.split}):"
    )
    typer.echo(
        f"  Calibration: brier={brier_s}, ece={ece_s}, log_loss={loss_s}, "
        f"threshold_used={report.threshold_used:.2f}, recommended_threshold={rec_t}"
    )
    if report.feature_importances:
        top_feats = ", ".join(
            f"{item.feature}={item.importance_mean:+.4f}" for item in report.feature_importances[:5]
        )
        typer.echo(f"  Top Feature Importances (permutation): {top_feats}")
    typer.echo("Observations:")
    for obs in report.observations:
        typer.echo(f"  - {obs}")
    typer.echo("Hypotheses:")
    for hyp in report.hypotheses:
        typer.echo(f"  - {hyp}")
    typer.echo("Limitations:")
    for lim in report.limitations:
        typer.echo(f"  - {lim}")
    if output is not None:
        typer.echo(f"Diagnostics JSON: {output.resolve()}")


@app.command("benchmark")
def benchmark_cmd(
    suite_dir: Path = typer.Argument(..., help="Path to the persisted suite directory."),
    experiment_id: str = typer.Argument(..., help="Experiment ID inside the suite."),
    batch_size: int = typer.Option(1, "--batch-size", min=1, max=4096),
    warmup: int = typer.Option(20, "--warmup", min=0, max=1000),
    runs: int = typer.Option(100, "--runs", min=5, max=5000),
    threads: int = typer.Option(1, "--threads", min=1, max=32),
    output: Path | None = typer.Option(
        None,
        "--output",
        help="Optional explicit output path for benchmark_report JSON.",
    ),
    data: Path | None = typer.Option(
        None,
        "--data",
        help="Optional override path to the dataset CSV.",
    ),
) -> None:
    """Run Phase 6 latency/size/memory benchmarking and ONNX/compression optimization."""
    try:
        protocol = BenchmarkProtocolConfig(
            batch_size=batch_size,
            warmup_runs=warmup,
            measurement_runs=runs,
            thread_count=threads,
        )
        report = benchmark_experiment(
            suite_dir,
            experiment_id,
            protocol=protocol,
            data_override=data,
        )
        if output is not None:
            atomic_write_json(output.resolve(), report)
    except (NeuroForgeError, ValueError) as exc:
        typer.echo(f"Error ({type(exc).__name__}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    base = report.baseline_benchmark
    typer.echo(f"Benchmark ({report.experiment_id}, model={report.model_family}):")
    typer.echo(
        f"  Protocol: batch_size={base.protocol.batch_size}, warmup={base.protocol.warmup_runs}, "
        f"runs={base.protocol.measurement_runs}, threads={base.protocol.thread_count}"
    )
    typer.echo(
        f"  Baseline [joblib]: size={base.serialized_model_size_mb:.4f} MB, "
        f"cold={base.cold_start_ms:.3f} ms, p50={base.warm_p50_ms:.3f} ms, "
        f"p95={base.warm_p95_ms:.3f} ms, p99={base.warm_p99_ms:.3f} ms, "
        f"peak_mem={base.peak_tracemalloc_mb:.4f} MB"
    )
    typer.echo("Optimizations:")
    for opt in report.optimizations:
        p95_str = f"{opt.benchmark.warm_p95_ms:.3f} ms" if opt.benchmark else "n/a"
        size_str = f"{opt.benchmark.serialized_model_size_mb:.4f} MB" if opt.benchmark else "n/a"
        diff_str = f"{opt.max_abs_prob_diff:.2e}" if opt.max_abs_prob_diff is not None else "n/a"
        typer.echo(
            f"  - {opt.strategy} [{opt.status}, accepted={opt.accepted}]: "
            f"p95={p95_str}, size={size_str}, max_diff={diff_str} | {opt.reason}"
        )
    typer.echo(f"Best Accepted Variant: {report.best_accepted_variant}")
    if output is not None:
        typer.echo(f"Benchmark JSON:        {output.resolve()}")


@app.command("interpret")
def interpret_cmd(
    objective_text: str = typer.Argument(
        ...,
        help="Natural-language ML engineering objective to draft into structured config.",
    ),
    data: Path | None = typer.Option(
        None,
        "--data",
        help="Optional CSV path to match column names for target guessing.",
    ),
) -> None:
    """Draft a structured ObjectiveDraftProposal from natural language (proposal only)."""
    columns: list[str] | None = None
    if data is not None:
        try:
            header_line = data.resolve().read_text(encoding="utf-8").splitlines()[0]
            columns = [c.strip().strip('"').strip("'") for c in header_line.split(",") if c.strip()]
        except (OSError, IndexError, UnicodeDecodeError) as exc:
            typer.echo(f"Error: Could not read CSV header from '{data}': {exc}", err=True)
            raise typer.Exit(code=1) from exc

    try:
        draft = interpret_objective_text(objective_text, available_columns=columns)
    except NeuroForgeError as exc:
        typer.echo(f"Error ({type(exc).__name__}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Objective:  {draft.direction} {draft.objective_metric}")
    typer.echo(f"Target:     {draft.target_guess or 'unresolved'}")
    typer.echo(f"Positive:   {draft.positive_class_guess or 'unresolved'}")
    typer.echo(f"Requires Confirmation: {draft.requires_owner_confirmation}")
    if draft.constraints:
        typer.echo("Proposed Constraints:")
        for c in draft.constraints:
            typer.echo(f"  - {c['metric']} {c['operator']} {c['threshold']}")
    if draft.assumptions:
        typer.echo("Assumptions:")
        for a in draft.assumptions:
            typer.echo(f"  - {a}")
    if draft.ambiguities:
        typer.echo("Ambiguities:")
        for amb in draft.ambiguities:
            typer.echo(f"  - {amb}")


@app.command("agent-run")
def agent_run_cmd(
    config: Path = typer.Option(..., "--config", help="Path to the YAML RunConfig file."),
    data: Path | None = typer.Option(
        None,
        "--data",
        help="Optional CSV dataset path overriding dataset.path in config.",
    ),
    output_dir: Path | None = typer.Option(
        None,
        "--output-dir",
        help="Optional output directory overriding execution.output_dir in config.",
    ),
    max_iterations: int | None = typer.Option(
        None,
        "--max-iterations",
        min=1,
        max=30,
        help="Optional override for agent.max_iterations.",
    ),
) -> None:
    """Execute bounded LangGraph agentic experimentation suite on validation data."""
    if "PYTEST_CURRENT_TEST" not in os.environ:
        load_local_dotenv()
    try:
        resolved_config_path = config.resolve()
        yaml_text = resolved_config_path.read_text(encoding="utf-8")
        run_config = load_run_config_from_yaml(yaml_text)
        agent_updates: dict[str, object] = {"enabled": True}
        if max_iterations is not None:
            agent_updates["max_iterations"] = max_iterations
        agent_cfg = run_config.model_copy(
            update={"agent": run_config.agent.model_copy(update=agent_updates)}
        )
        output = run_experiment_suite(
            agent_cfg,
            data_path=data,
            config_base_dir=resolved_config_path.parent,
            output_dir=output_dir,
        )
    except (OSError, UnicodeDecodeError, NeuroForgeError) as exc:
        typer.echo(f"Error ({type(exc).__name__}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    _echo_suite_summary(output, primary_metric=agent_cfg.objective.metric)


@app.command("register")
def register_cmd(
    experiment_dir: Path = typer.Argument(..., help="Path to an evaluated experiment directory."),
    name: str = typer.Option(..., "--name", help="Registered model name."),
    version: str | None = typer.Option(
        None, "--version", help="Explicit version tag (default vN)."
    ),
    runtime: Literal["auto", "joblib", "onnx_runtime"] = typer.Option(
        "auto",
        "--runtime",
        help="Runtime artifact selection policy: auto, joblib, or onnx_runtime.",
    ),
    promote: bool = typer.Option(
        False,
        "--promote/--no-promote",
        help="Immediately promote the newly registered version to PRODUCTION.",
    ),
    registry_dir: Path = typer.Option(
        Path("artifacts/registry"),
        "--registry-dir",
        help="Root directory of the local NeuroForge model registry.",
    ),
) -> None:
    """Verify SHA-256 experiment artifacts and register a model version locally."""
    try:
        registry = ModelRegistry(registry_dir)
        entry = registry.register_experiment(
            experiment_dir,
            model_name=name,
            version=version,
            runtime_preference=runtime,
            promote=promote,
        )
    except (OSError, NeuroForgeError, ValueError) as exc:
        typer.echo(f"Error ({type(exc).__name__}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Registered: {entry.model_name}:{entry.version} | stage={entry.stage.value} | "
        f"runtime={entry.runtime_backend} | model_family={entry.model_family} | "
        f"threshold={entry.threshold:.4f}"
    )
    typer.echo(f"Registry Dir: {registry_dir}")
    typer.echo(f"Trust Notice: {entry.trust_notice}")


@app.command("models")
def models_cmd(
    name: str | None = typer.Option(None, "--name", help="Optional model name filter."),
    registry_dir: Path = typer.Option(
        Path("artifacts/registry"),
        "--registry-dir",
        help="Root directory of the local NeuroForge model registry.",
    ),
) -> None:
    """List registered NeuroForge model versions and lifecycle stages."""
    try:
        registry = ModelRegistry(registry_dir)
        entries = registry.list_models(model_name=name)
    except (OSError, NeuroForgeError, ValueError) as exc:
        typer.echo(f"Error ({type(exc).__name__}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if not entries:
        typer.echo(f"No registered model versions found in {registry_dir}.")
        return

    typer.echo(f"Registered Models ({len(entries)} total) in {registry_dir}:")
    for entry in entries:
        typer.echo(
            f"  - {entry.model_name}:{entry.version} | stage={entry.stage.value} | "
            f"family={entry.model_family} | runtime={entry.runtime_backend} | "
            f"exp={entry.experiment_id} | threshold={entry.threshold:.4f}"
        )


@app.command("promote")
def promote_cmd(
    name: str = typer.Argument(..., help="Registered model name."),
    version: str = typer.Argument(..., help="Version tag to promote to PRODUCTION."),
    registry_dir: Path = typer.Option(
        Path("artifacts/registry"),
        "--registry-dir",
        help="Root directory of the local NeuroForge model registry.",
    ),
) -> None:
    """Verify artifact SHA-256 digests and promote a version to PRODUCTION."""
    try:
        registry = ModelRegistry(registry_dir)
        entry = registry.promote_version(name, version)
    except (OSError, NeuroForgeError, ValueError) as exc:
        typer.echo(f"Error ({type(exc).__name__}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Promoted: {entry.model_name}:{entry.version} -> {entry.stage.value} "
        f"(promoted_at={entry.promoted_at_utc})"
    )


@app.command("rollback")
def rollback_cmd(
    name: str = typer.Argument(..., help="Registered model name."),
    to_version: str | None = typer.Option(
        None,
        "--to-version",
        help="Optional target version; defaults to most recently promoted ARCHIVED version.",
    ),
    registry_dir: Path = typer.Option(
        Path("artifacts/registry"),
        "--registry-dir",
        help="Root directory of the local NeuroForge model registry.",
    ),
) -> None:
    """Verify SHA-256 digests and roll PRODUCTION back to a prior registered version."""
    try:
        registry = ModelRegistry(registry_dir)
        entry = registry.rollback_model(name, to_version=to_version)
    except (OSError, NeuroForgeError, ValueError) as exc:
        typer.echo(f"Error ({type(exc).__name__}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Rolled back: {entry.model_name}:{entry.version} -> {entry.stage.value} "
        f"(promoted_at={entry.promoted_at_utc})"
    )


@app.command("predict")
def predict_cmd(
    input_json: Path = typer.Option(
        ...,
        "--input",
        help="Path to JSON file containing a feature object or list of feature objects.",
    ),
    name: str | None = typer.Option(None, "--name", help="Registered model name."),
    version: str | None = typer.Option(None, "--version", help="Explicit registered version."),
    stage: RegistryStage | None = typer.Option(
        None,
        "--stage",
        help="Lifecycle stage when --version is omitted (default: PRODUCTION).",
    ),
    bundle_dir: Path | None = typer.Option(
        None,
        "--bundle-dir",
        help="Optional exported deployment bundle directory (alternative to --name).",
    ),
    registry_dir: Path = typer.Option(
        Path("artifacts/registry"),
        "--registry-dir",
        help="Root directory of the local NeuroForge model registry.",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help="Optional JSON output path for PredictionResult.",
    ),
) -> None:
    """Run strict schema-checked, SHA-256 verified batch inference from JSON records."""
    try:
        raw_payload = json.loads(input_json.read_text(encoding="utf-8"))
        if isinstance(raw_payload, dict):
            records = [raw_payload]
        elif isinstance(raw_payload, list):
            records = raw_payload
        else:
            raise ValueError("Input JSON must be an object or array of objects.")

        if bundle_dir is not None:
            result = predict_with_bundle_dir(bundle_dir, records)
        elif name is not None:
            registry = ModelRegistry(registry_dir)
            result = predict_with_registered_model(
                registry,
                name,
                records,
                version=version,
                stage=stage,
            )
        else:
            raise ValueError("Specify either --name or --bundle-dir for predict.")

        if output is not None:
            atomic_write_json(output, result)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, NeuroForgeError, ValueError) as exc:
        typer.echo(f"Error ({type(exc).__name__}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Prediction: {result.model_name}:{result.model_version} "
        f"({result.stage.value}, runtime={result.runtime_used}, count={len(result.probabilities)})"
    )
    typer.echo(json.dumps(result.model_dump(mode="json"), indent=2))


@app.command("export-bundle")
def export_bundle_cmd(
    name: str = typer.Argument(..., help="Registered model name."),
    output_dir: Path = typer.Argument(..., help="Destination deployment bundle directory."),
    version: str | None = typer.Option(None, "--version", help="Explicit registered version."),
    stage: RegistryStage | None = typer.Option(
        None,
        "--stage",
        help="Lifecycle stage when --version is omitted (default: PRODUCTION).",
    ),
    registry_dir: Path = typer.Option(
        Path("artifacts/registry"),
        "--registry-dir",
        help="Root directory of the local NeuroForge model registry.",
    ),
) -> None:
    """Export a verified standalone deployment package with manifest and serve_predict.py."""
    try:
        registry = ModelRegistry(registry_dir)
        dest_dir, manifest = export_deployment_package(
            registry,
            name,
            output_dir,
            version=version,
            stage=stage,
        )
    except (OSError, NeuroForgeError, ValueError) as exc:
        typer.echo(f"Error ({type(exc).__name__}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Exported Bundle: {manifest.model_name}:{manifest.version} ({manifest.stage.value}, "
        f"runtime={manifest.runtime_backend}) -> {dest_dir}"
    )
    typer.echo(f"Artifacts: {', '.join(manifest.artifact_files.keys())}")
    typer.echo(f"Entrypoint: {dest_dir / 'serve_predict.py'}")


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host (default localhost)."),
    port: int = typer.Option(8000, "--port", min=1, max=65535, help="Bind port."),
    allow_remote: bool = typer.Option(
        False,
        "--allow-remote",
        help="Acknowledge no built-in auth when binding to a non-loopback host.",
    ),
    workspace_dir: Path = typer.Option(
        Path("."),
        "--workspace-dir",
        help="Approved local workspace root for dataset discovery and dashboard files.",
    ),
    output_dir: Path = typer.Option(
        Path("runs"),
        "--output-dir",
        help="Directory holding NeuroForge suite runs and neuroforge.db.",
    ),
    registry_dir: Path = typer.Option(
        Path("artifacts/registry"),
        "--registry-dir",
        help="Directory holding the local versioned model registry.",
    ),
    frontend_dist: Path = typer.Option(
        Path("frontend/dist"),
        "--frontend-dist",
        help="Optional built React frontend dist directory.",
    ),
) -> None:
    """Start the local NeuroForge FastAPI server and dashboard."""
    if "PYTEST_CURRENT_TEST" not in os.environ:
        load_local_dotenv(workspace_dir)
    import uvicorn

    from neuroforge.api import create_app

    clean_host = host.strip().lower()
    if clean_host not in {"127.0.0.1", "localhost", "::1"}:
        if not allow_remote:
            typer.echo(
                f"Error: Refusing to bind unauthenticated NeuroForge API to non-loopback host "
                f"'{host}'. Pass --allow-remote only on a trusted isolated network.",
                err=True,
            )
            raise typer.Exit(code=1)
        typer.echo(
            f"Warning: Binding unauthenticated NeuroForge API to non-loopback host '{host}'.",
            err=True,
        )

    api_app = create_app(
        workspace_dir=workspace_dir,
        output_dir=output_dir,
        registry_dir=registry_dir,
        frontend_dist_dir=frontend_dist,
    )
    uvicorn.run(api_app, host=host, port=port)


if __name__ == "__main__":
    app()
