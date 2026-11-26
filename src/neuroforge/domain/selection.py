"""Deterministic constraint evaluation, candidate ranking, and Pareto frontier selection."""

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

from neuroforge.domain.config import (
    SUPPORTED_OPERATIONAL_METRICS,
    ConstraintSpec,
    ObjectiveConfig,
    ParetoObjectiveSpec,
)
from neuroforge.domain.experiment import (
    ConstraintEvaluation,
    EvaluationReport,
    ExperimentRecord,
    ExperimentStatus,
    ParetoEntry,
    SelectionResult,
)

SELECTION_POLICY: Final[str] = "filter_feasible_then_rank_by_primary_metric_and_tiebreakers"

_OPERATIONAL_METRIC_KEYS: Final[dict[str, str]] = {
    "p95_inference_latency_ms": "best_p95_ms",
    "serialized_model_size_mb": "best_size_mb",
    "peak_memory_mb": "best_peak_memory_mb",
    "cold_start_ms": "best_cold_start_ms",
}


def _compare_metric(observed: float, operator: str, threshold: float) -> bool:
    if operator == ">=":
        return observed >= threshold
    if operator == "<=":
        return observed <= threshold
    if operator == ">":
        return observed > threshold
    if operator == "<":
        return observed < threshold
    raise ValueError(f"Unsupported constraint operator: {operator!r}")


def _resolve_metric_value(
    metric_name: str,
    report: EvaluationReport,
    benchmark_summary: Mapping[str, Any] | None,
) -> tuple[float | None, str | None]:
    """Resolve predictive or measured operational metric value + undefined reason."""
    if metric_name in _OPERATIONAL_METRIC_KEYS:
        if benchmark_summary is None:
            return (
                None,
                f"Operational metric '{metric_name}' requires measured benchmark_summary.",
            )
        summary_key = _OPERATIONAL_METRIC_KEYS[metric_name]
        raw = benchmark_summary.get(summary_key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            fval = float(raw)
            if math.isfinite(fval):
                return fval, None
        return None, f"Operational metric '{metric_name}' missing from benchmark_summary."

    metric_entry = report.metrics.get(metric_name)
    if metric_entry is None or metric_entry.value is None:
        reason = (
            metric_entry.reason
            if metric_entry is not None and metric_entry.reason is not None
            else f"Metric '{metric_name}' is missing or undefined."
        )
        return None, reason
    return metric_entry.value, None


def evaluate_constraints(
    report: EvaluationReport,
    constraints: Sequence[ConstraintSpec],
    *,
    benchmark_summary: Mapping[str, Any] | None = None,
) -> list[ConstraintEvaluation]:
    """Evaluate predictive and operational constraints deterministically."""
    evaluations: list[ConstraintEvaluation] = []
    for constraint in constraints:
        if constraint.evaluation_split == "test":
            raise ValueError(
                "Cannot evaluate 'test' split constraint during candidate selection (D-017)."
            )
        if (
            constraint.metric not in SUPPORTED_OPERATIONAL_METRICS
            and constraint.evaluation_split != report.split
        ):
            raise ValueError(
                f"Cannot evaluate '{constraint.evaluation_split}' constraint against "
                f"'{report.split}' evaluation report."
            )

        observed, missing_reason = _resolve_metric_value(
            constraint.metric,
            report,
            benchmark_summary,
        )
        if observed is None:
            evaluations.append(
                ConstraintEvaluation(
                    metric=constraint.metric,
                    operator=constraint.operator,
                    threshold=constraint.threshold,
                    observed_value=None,
                    passed=False,
                    reason=missing_reason,
                )
            )
            continue

        passed = _compare_metric(observed, constraint.operator, constraint.threshold)
        reason = (
            None
            if passed
            else (
                f"{constraint.metric}={observed:.6g} failed "
                f"{constraint.operator} {constraint.threshold}"
            )
        )
        evaluations.append(
            ConstraintEvaluation(
                metric=constraint.metric,
                operator=constraint.operator,
                threshold=constraint.threshold,
                observed_value=observed,
                passed=passed,
                reason=reason,
            )
        )
    return evaluations


def _dominates(
    metrics_a: Mapping[str, float],
    metrics_b: Mapping[str, float],
    axes: Sequence[ParetoObjectiveSpec],
) -> bool:
    """Return True iff candidate A Pareto-dominates candidate B across all axes."""
    strictly_better_on_one = False
    for axis in axes:
        a_val = metrics_a[axis.metric]
        b_val = metrics_b[axis.metric]
        if math.isclose(a_val, b_val, rel_tol=1e-12, abs_tol=1e-12):
            continue
        if axis.direction == "maximize":
            if a_val < b_val:
                return False
            if a_val > b_val:
                strictly_better_on_one = True
        else:
            if a_val > b_val:
                return False
            if a_val < b_val:
                strictly_better_on_one = True
    return strictly_better_on_one


def compute_pareto_frontier(
    records: Sequence[ExperimentRecord],
    pareto_objectives: Sequence[ParetoObjectiveSpec],
    *,
    feasible_ids: set[str] | None = None,
) -> list[ParetoEntry]:
    """Compute non-dominated Pareto frontier over evaluated candidates."""
    if not pareto_objectives:
        return []

    resolved_rows: list[
        tuple[ExperimentRecord, bool, dict[str, float | None], dict[str, float]]
    ] = []
    for record in records:
        if (
            record.status != ExperimentStatus.EVALUATED
            or record.validation_report is None
            or record.validation_report.split != "validation"
        ):
            continue
        is_feasible = (
            record.experiment_id in feasible_ids
            if feasible_ids is not None
            else bool(record.feasible)
        )
        all_metrics: dict[str, float | None] = {}
        complete_metrics: dict[str, float] = {}
        missing_any = False
        for axis in pareto_objectives:
            val, _ = _resolve_metric_value(
                axis.metric,
                record.validation_report,
                record.benchmark_summary,
            )
            all_metrics[axis.metric] = val
            if val is None:
                missing_any = True
            else:
                complete_metrics[axis.metric] = val
        resolved_rows.append(
            (record, is_feasible, all_metrics, {} if missing_any else complete_metrics)
        )

    # Dominance is computed within the feasible pool when feasible candidates exist;
    # infeasible or incomplete candidates are still reported with is_pareto_optimal=False.
    comparable = [
        (rec, metrics) for rec, is_feas, _, metrics in resolved_rows if is_feas and metrics
    ]

    entries: list[ParetoEntry] = []
    for rec, is_feas, all_metrics, complete_metrics in resolved_rows:
        metric_summary = ", ".join(
            f"{k}={v:.4g}" if v is not None else f"{k}=null" for k, v in all_metrics.items()
        )
        if not is_feas or not complete_metrics:
            reason_tag = "infeasible" if not is_feas else "missing_pareto_metric"
            entries.append(
                ParetoEntry(
                    experiment_id=rec.experiment_id,
                    model_family=rec.model_family,
                    feasible=is_feas,
                    metrics=all_metrics,
                    is_pareto_optimal=False,
                    dominated_by=[],
                    tradeoff_summary=(
                        f"Excluded from Pareto frontier ({reason_tag}): {metric_summary}"
                    ),
                )
            )
            continue

        dominators = sorted(
            other_rec.experiment_id
            for other_rec, other_metrics in comparable
            if other_rec.experiment_id != rec.experiment_id
            and _dominates(other_metrics, complete_metrics, pareto_objectives)
        )
        is_optimal = len(dominators) == 0
        status_note = "Pareto-optimal" if is_optimal else f"Dominated by {', '.join(dominators)}"
        entries.append(
            ParetoEntry(
                experiment_id=rec.experiment_id,
                model_family=rec.model_family,
                feasible=True,
                metrics=all_metrics,
                is_pareto_optimal=is_optimal,
                dominated_by=dominators,
                tradeoff_summary=f"{status_note}: {metric_summary}",
            )
        )
    return entries


def select_candidate(
    records: Sequence[ExperimentRecord],
    objective: ObjectiveConfig,
) -> SelectionResult:
    """Filter eligible records, compute Pareto frontier, and rank deterministically."""
    seen_ids: set[str] = set()
    rejected: dict[str, str] = {}
    eligible_entries: list[
        tuple[ExperimentRecord, float, int, float | None, float | None, float | None, str]
    ] = []

    for record in records:
        if record.experiment_id in seen_ids:
            raise ValueError(f"Duplicate experiment_id '{record.experiment_id}' in records.")
        seen_ids.add(record.experiment_id)

        if record.status != ExperimentStatus.EVALUATED:
            detail = ""
            if record.error is not None:
                detail = f" ({record.error.error_type}: {record.error.message})"
            rejected[record.experiment_id] = (
                f"Ineligible status '{record.status.value}'; expected 'EVALUATED'{detail}."
            )
            continue

        report = record.validation_report
        if report is None:
            rejected[record.experiment_id] = (
                "Ineligible: EVALUATED record has no validation_report."
            )
            continue

        if report.split != "validation":
            rejected[record.experiment_id] = (
                f"Ineligible: expected split='validation' report, got '{report.split}'."
            )
            continue

        constraint_evals = evaluate_constraints(
            report,
            objective.constraints,
            benchmark_summary=record.benchmark_summary,
        )
        failed_evals = [item for item in constraint_evals if not item.passed]
        if failed_evals:
            failures = "; ".join(
                item.reason or f"{item.metric} {item.operator} {item.threshold}"
                for item in failed_evals
            )
            rejected[record.experiment_id] = f"Failed constraint(s): {failures}"
            continue

        primary_val, primary_missing = _resolve_metric_value(
            objective.metric,
            report,
            record.benchmark_summary,
        )
        if primary_val is None:
            rejected[record.experiment_id] = (
                f"Ineligible: primary metric '{objective.metric}' is undefined ({primary_missing})."
            )
            continue

        satisfied_count = sum(1 for item in constraint_evals if item.passed)
        pr_auc_mv = report.metrics.get("pr_auc")
        pr_auc_val = pr_auc_mv.value if pr_auc_mv is not None else None
        p95_val, _ = _resolve_metric_value(
            "p95_inference_latency_ms",
            report,
            record.benchmark_summary,
        )
        size_val, _ = _resolve_metric_value(
            "serialized_model_size_mb",
            report,
            record.benchmark_summary,
        )
        model_family = record.model_family or ""

        eligible_entries.append(
            (record, primary_val, satisfied_count, pr_auc_val, p95_val, size_val, model_family)
        )

    feasible_id_set = {entry[0].experiment_id for entry in eligible_entries}
    pareto_axes = list(objective.pareto_objectives)
    if not pareto_axes and any(r.benchmark_summary is not None for r in records):
        pareto_axes = [
            ParetoObjectiveSpec(metric=objective.metric, direction=objective.direction),
            ParetoObjectiveSpec(metric="p95_inference_latency_ms", direction="minimize"),
            ParetoObjectiveSpec(metric="serialized_model_size_mb", direction="minimize"),
        ]
    pareto_entries = compute_pareto_frontier(
        records,
        pareto_axes,
        feasible_ids=feasible_id_set,
    )

    if not eligible_entries:
        if not records:
            reason = "No feasible candidate: no experiment records were provided."
        else:
            rejection_summary = "; ".join(f"{exp_id}: {msg}" for exp_id, msg in rejected.items())
            reason = (
                "No feasible candidate satisfies all objective constraints "
                "(constraints are never relaxed). "
                f"Rejections: {rejection_summary}"
            )
        return SelectionResult(
            selected_experiment_id=None,
            selected_model_family=None,
            policy=SELECTION_POLICY,
            feasible_candidates=[],
            rejected_candidates=rejected,
            pareto_frontier=pareto_entries,
            reason=reason,
        )

    def _rank_key(
        entry: tuple[ExperimentRecord, float, int, float | None, float | None, float | None, str],
    ) -> tuple[float, int, float, float, float, str, str]:
        record, primary_val, satisfied_count, pr_auc_val, p95_val, size_val, model_family = entry
        primary_key = -primary_val if objective.direction == "maximize" else primary_val
        if objective.metric == "pr_auc":
            pr_key = 0.0
        elif pr_auc_val is None:
            pr_key = float("inf")
        else:
            pr_key = -pr_auc_val
        p95_key = p95_val if p95_val is not None else float("inf")
        size_key = size_val if size_val is not None else float("inf")
        return (
            primary_key,
            -satisfied_count,
            pr_key,
            p95_key,
            size_key,
            model_family,
            record.experiment_id,
        )

    ranked = sorted(eligible_entries, key=_rank_key)
    feasible_ids = [entry[0].experiment_id for entry in ranked]
    winner_record, winner_primary, _, _, _, _, _ = ranked[0]
    winner_family = winner_record.model_family

    reason = (
        f"Selected '{winner_record.experiment_id}' "
        f"(model_family={winner_family or 'unknown'}) "
        f"with {objective.metric}={winner_primary:.6g} ({objective.direction}) "
        f"among {len(feasible_ids)} feasible candidate(s)."
    )
    return SelectionResult(
        selected_experiment_id=winner_record.experiment_id,
        selected_model_family=winner_family,
        policy=SELECTION_POLICY,
        feasible_candidates=feasible_ids,
        rejected_candidates=rejected,
        pareto_frontier=pareto_entries,
        reason=reason,
    )
