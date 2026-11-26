"""Command-line interface for NeuroForge."""

import re
from pathlib import Path

import typer

from neuroforge import __version__
from neuroforge.app import SuiteExecutionOutput, run_experiment_suite
from neuroforge.data import load_and_validate_dataset, profile_dataset
from neuroforge.domain import (
    DatasetConfig,
    DatasetProfileReport,
    EvaluationReport,
    ExperimentRecord,
    FindingCategory,
    MetricValue,
    NeuroForgeError,
    load_run_config_from_yaml,
)
from neuroforge.domain.experiment import DEFAULT_ARTIFACT_TRUST_NOTICE
from neuroforge.storage import atomic_write_json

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

    _echo_test_evaluation(summary.final_test_report)
    _echo_artifact_trust_notice(output.experiments, selection.selected_experiment_id)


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
