"""Deterministic constraint evaluation and candidate selection policy."""

from collections.abc import Sequence
from typing import Final

from neuroforge.domain.config import ConstraintSpec, ObjectiveConfig
from neuroforge.domain.experiment import (
    ConstraintEvaluation,
    EvaluationReport,
    ExperimentRecord,
    ExperimentStatus,
    SelectionResult,
)

SELECTION_POLICY: Final[str] = "filter_feasible_then_rank_by_primary_metric_and_tiebreakers"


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


def evaluate_constraints(
    report: EvaluationReport,
    constraints: Sequence[ConstraintSpec],
) -> list[ConstraintEvaluation]:
    """Evaluate all predictive constraints deterministically against an EvaluationReport."""
    evaluations: list[ConstraintEvaluation] = []
    for constraint in constraints:
        if constraint.evaluation_split != report.split:
            raise ValueError(
                f"Cannot evaluate '{constraint.evaluation_split}' constraint against "
                f"'{report.split}' evaluation report."
            )

        metric_entry = report.metrics.get(constraint.metric)
        if metric_entry is None or metric_entry.value is None:
            reason = (
                metric_entry.reason
                if metric_entry is not None and metric_entry.reason is not None
                else f"Metric '{constraint.metric}' is missing or undefined."
            )
            evaluations.append(
                ConstraintEvaluation(
                    metric=constraint.metric,
                    operator=constraint.operator,
                    threshold=constraint.threshold,
                    observed_value=None,
                    passed=False,
                    reason=reason,
                )
            )
            continue

        observed = metric_entry.value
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


def select_candidate(
    records: Sequence[ExperimentRecord],
    objective: ObjectiveConfig,
) -> SelectionResult:
    """Filter eligible EVALUATED records by feasibility and rank deterministically."""
    seen_ids: set[str] = set()
    rejected: dict[str, str] = {}
    eligible_entries: list[tuple[ExperimentRecord, float, int, float | None, str]] = []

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

        constraint_evals = evaluate_constraints(report, objective.constraints)
        failed_evals = [item for item in constraint_evals if not item.passed]
        if failed_evals:
            failures = "; ".join(
                item.reason or f"{item.metric} {item.operator} {item.threshold}"
                for item in failed_evals
            )
            rejected[record.experiment_id] = f"Failed constraint(s): {failures}"
            continue

        primary_mv = report.metrics.get(objective.metric)
        if primary_mv is None or primary_mv.value is None:
            metric_reason = (
                primary_mv.reason
                if primary_mv is not None and primary_mv.reason is not None
                else "missing from validation_report"
            )
            rejected[record.experiment_id] = (
                f"Ineligible: primary metric '{objective.metric}' is undefined ({metric_reason})."
            )
            continue

        satisfied_count = sum(1 for item in constraint_evals if item.passed)
        pr_auc_mv = report.metrics.get("pr_auc")
        pr_auc_val = pr_auc_mv.value if pr_auc_mv is not None else None
        model_family = record.model_family or ""

        eligible_entries.append(
            (record, primary_mv.value, satisfied_count, pr_auc_val, model_family)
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
            reason=reason,
        )

    def _rank_key(
        entry: tuple[ExperimentRecord, float, int, float | None, str],
    ) -> tuple[float, int, float, str, str]:
        record, primary_val, satisfied_count, pr_auc_val, model_family = entry
        primary_key = -primary_val if objective.direction == "maximize" else primary_val
        # Treat None pr_auc as -inf when sorting descending (so +inf in ascending key).
        if objective.metric == "pr_auc":
            pr_key = 0.0
        elif pr_auc_val is None:
            pr_key = float("inf")
        else:
            pr_key = -pr_auc_val
        return (
            primary_key,
            -satisfied_count,
            pr_key,
            model_family,
            record.experiment_id,
        )

    ranked = sorted(eligible_entries, key=_rank_key)
    feasible_ids = [entry[0].experiment_id for entry in ranked]
    winner_record, winner_primary, _, _, _ = ranked[0]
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
        reason=reason,
    )
