"""Read-only, test-set-isolated evidence tool boundary for Phase 8 agents."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from neuroforge.domain.config import SAFE_SEARCH_BOUNDS, RunConfig
from neuroforge.domain.dataset_profile import DatasetProfileReport
from neuroforge.domain.errors import NeuroForgeError
from neuroforge.domain.experiment import ExperimentRecord
from neuroforge.domain.selection import select_candidate


def _to_json_safe_bounds(
    allowed_models: list[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Serialize SAFE_SEARCH_BOUNDS for allowed models using JSON-compatible primitives."""
    bounds: dict[str, dict[str, dict[str, Any]]] = {}
    for model_family in allowed_models:
        family_rules = SAFE_SEARCH_BOUNDS.get(model_family)
        if family_rules is None:
            continue
        serialized_family: dict[str, dict[str, Any]] = {}
        for param_name, spec in family_rules.items():
            entry: dict[str, Any] = {"type": spec["type"]}
            if "min" in spec:
                entry["min"] = spec["min"]
            if "max" in spec:
                entry["max"] = spec["max"]
            if "choices" in spec:
                entry["choices"] = list(spec["choices"])
            serialized_family[param_name] = entry
        bounds[model_family] = serialized_family
    return bounds


def _extract_validation_metrics(record: ExperimentRecord) -> dict[str, dict[str, Any]]:
    """Return validation-only metrics, never exposing test split evaluations."""
    report = record.validation_report
    if report is None or report.split != "validation":
        return {}
    return {name: {"value": mv.value, "reason": mv.reason} for name, mv in report.metrics.items()}


def _extract_constraint_results(record: ExperimentRecord) -> list[dict[str, Any]]:
    """Return constraint evaluations unless tied to a forbidden non-validation report."""
    if record.validation_report is not None and record.validation_report.split != "validation":
        return []
    return [c.model_dump(mode="json") for c in record.constraint_results]


def _resolve_record_threshold(
    record: ExperimentRecord,
    default_threshold: float,
) -> float:
    """Resolve effective decision threshold from validation report or snapshot."""
    if record.validation_report is not None and record.validation_report.split == "validation":
        return float(record.validation_report.threshold)
    tuned = record.config_snapshot.get("tuned_threshold")
    if isinstance(tuned, (int, float)) and not isinstance(tuned, bool):
        return float(tuned)
    requested = record.config_snapshot.get("requested_threshold")
    if isinstance(requested, (int, float)) and not isinstance(requested, bool):
        return float(requested)
    return float(default_threshold)


@dataclass(frozen=True)
class AgentEvidenceContext:
    """Immutable snapshot of allowed validation/profile evidence and remaining budget."""

    effective_config: RunConfig
    dataset_profile: DatasetProfileReport
    experiments: list[ExperimentRecord]
    remaining_iterations: int = 0
    remaining_experiment_budget: int = 0
    elapsed_seconds: float = 0.0


class AgentToolBox:
    """Strictly read-only tool interface enforcing D-017 test-set isolation."""

    def __init__(self, context: AgentEvidenceContext) -> None:
        self._context = context

    def _find_experiment(self, experiment_id: str) -> ExperimentRecord:
        for record in self._context.experiments:
            if record.experiment_id == experiment_id:
                return record
        raise NeuroForgeError(f"Unknown experiment_id '{experiment_id}'.")

    def get_dataset_summary(self) -> dict[str, Any]:
        """Return aggregate dataset profile metadata without raw row dumps."""
        profile = self._context.dataset_profile
        fp = profile.dataset_fingerprint
        column_summaries: list[dict[str, Any]] = []
        for col in profile.column_profiles:
            col_entry: dict[str, Any] = {
                "name": col.name,
                "inferred_role": col.inferred_role,
                "dtype": col.dtype,
                "missing_count": col.missing_count,
                "missing_ratio": col.missing_ratio,
                "unique_count": col.unique_count,
                "unique_ratio": col.unique_ratio,
                "is_constant": col.is_constant,
                "is_quasi_constant": col.is_quasi_constant,
            }
            if col.numeric_stats is not None:
                col_entry["skewness"] = col.numeric_stats.skewness
                col_entry["outlier_iqr_count"] = col.numeric_stats.outlier_iqr_count
            if col.categorical_stats is not None:
                col_entry["high_cardinality"] = col.categorical_stats.high_cardinality
            column_summaries.append(col_entry)

        return {
            "dataset_name": Path(fp.file_path).name,
            "sha256": fp.sha256,
            "num_rows": fp.num_rows,
            "num_columns": fp.num_columns,
            "columns": list(fp.columns),
            "dtypes": dict(fp.dtypes),
            "warnings": list(fp.warnings),
            "duplicate_row_count": profile.duplicate_row_count,
            "duplicate_row_ratio": profile.duplicate_row_ratio,
            "cross_split_duplicate_count": profile.cross_split_duplicate_count,
            "target_analysis": profile.target_analysis.model_dump(mode="json"),
            "column_summaries": column_summaries,
            "findings": [
                {
                    "code": f.code,
                    "category": f.category.value,
                    "severity": f.severity.value,
                    "column": f.column,
                    "message": f.message,
                    "recommendation": f.recommendation,
                }
                for f in profile.findings
            ],
            "leakage_assessment": {
                "scope": profile.leakage_assessment.scope,
                "checked_signals": list(profile.leakage_assessment.checked_signals),
                "finding_codes": [f.code for f in profile.leakage_assessment.findings],
                "limitations": list(profile.leakage_assessment.limitations),
            },
            "recommendations": list(profile.recommendations),
        }

    def get_objective(self) -> dict[str, Any]:
        """Return objective, constraints, Pareto axes, allowed models, and parameter bounds."""
        cfg = self._context.effective_config
        obj = cfg.objective
        allowed_models = list(cfg.execution.models)
        return {
            "metric": obj.metric,
            "direction": obj.direction,
            "threshold": obj.threshold,
            "tune_threshold": obj.tune_threshold,
            "constraints": [c.model_dump(mode="json") for c in obj.constraints],
            "pareto_objectives": [p.model_dump(mode="json") for p in obj.pareto_objectives],
            "allowed_models": allowed_models,
            "safe_search_bounds": _to_json_safe_bounds(allowed_models),
            "benchmark_enabled": cfg.execution.benchmark_enabled,
        }

    def list_experiments(self) -> list[dict[str, Any]]:
        """Return validation-only summaries of all recorded experiments."""
        default_threshold = self._context.effective_config.objective.threshold
        summaries: list[dict[str, Any]] = []
        for record in self._context.experiments:
            req_params = copy.deepcopy(record.config_snapshot.get("requested_params") or {})
            summaries.append(
                {
                    "experiment_id": record.experiment_id,
                    "suite_id": record.suite_id,
                    "status": record.status.value,
                    "model_family": record.model_family,
                    "trial_label": record.config_snapshot.get("trial_label"),
                    "requested_params": req_params,
                    "threshold": _resolve_record_threshold(record, default_threshold),
                    "feasible": record.feasible,
                    "duration_seconds": record.duration_seconds,
                    "validation_metrics": _extract_validation_metrics(record),
                    "constraint_results": _extract_constraint_results(record),
                    "benchmark_summary": copy.deepcopy(record.benchmark_summary),
                    "error": record.error.model_dump(mode="json") if record.error else None,
                }
            )
        return summaries

    def get_experiment_result(self, experiment_id: str) -> dict[str, Any]:
        """Return detailed validation-only outcome for a single experiment."""
        record = self._find_experiment(experiment_id)
        default_threshold = self._context.effective_config.objective.threshold
        val_report = (
            record.validation_report.model_dump(mode="json")
            if record.validation_report is not None
            and record.validation_report.split == "validation"
            else None
        )
        return {
            "experiment_id": record.experiment_id,
            "suite_id": record.suite_id,
            "status": record.status.value,
            "model_family": record.model_family,
            "trial_label": record.config_snapshot.get("trial_label"),
            "requested_params": copy.deepcopy(record.config_snapshot.get("requested_params") or {}),
            "resolved_params": copy.deepcopy(record.config_snapshot.get("resolved_params")),
            "threshold": _resolve_record_threshold(record, default_threshold),
            "feasible": record.feasible,
            "duration_seconds": record.duration_seconds,
            "validation_report": val_report,
            "constraint_results": _extract_constraint_results(record),
            "benchmark_summary": copy.deepcopy(record.benchmark_summary),
            "preprocessing_summary": copy.deepcopy(record.preprocessing_summary),
            "error": record.error.model_dump(mode="json") if record.error else None,
        }

    def get_best_feasible_candidate(self) -> dict[str, Any]:
        """Run deterministic validation-only candidate selection across recorded experiments."""
        safe_records = [
            rec.model_copy(update={"validation_report": None, "constraint_results": []})
            if rec.validation_report is not None and rec.validation_report.split != "validation"
            else rec
            for rec in self._context.experiments
        ]
        selection = select_candidate(
            safe_records,
            self._context.effective_config.objective,
        )
        result = selection.model_dump(mode="json")
        if selection.selected_experiment_id is not None:
            selected = self._find_experiment(selection.selected_experiment_id)
            result["selected_validation_metrics"] = _extract_validation_metrics(selected)
            result["selected_benchmark_summary"] = copy.deepcopy(selected.benchmark_summary)
        else:
            result["selected_validation_metrics"] = {}
            result["selected_benchmark_summary"] = None
        return result

    def get_failure_report(self, experiment_id: str) -> dict[str, Any]:
        """Summarize execution errors, failed constraints, and undefined validation metrics."""
        record = self._find_experiment(experiment_id)
        val_report = (
            record.validation_report
            if record.validation_report is not None
            and record.validation_report.split == "validation"
            else None
        )
        undefined_metrics = (
            [mv.model_dump(mode="json") for mv in val_report.metrics.values() if mv.value is None]
            if val_report is not None
            else []
        )
        constraints = _extract_constraint_results(record)
        return {
            "experiment_id": record.experiment_id,
            "model_family": record.model_family,
            "status": record.status.value,
            "feasible": record.feasible,
            "error": record.error.model_dump(mode="json") if record.error else None,
            "failed_constraints": [c for c in constraints if not c["passed"]],
            "passed_constraints": [c for c in constraints if c["passed"]],
            "undefined_metrics": undefined_metrics,
            "confusion_matrix": copy.deepcopy(val_report.confusion_matrix)
            if val_report is not None
            else None,
            "logs_tail": list(record.logs[-10:]),
        }

    def get_resource_budget(self) -> dict[str, Any]:
        """Return remaining iteration/experiment budgets, elapsed time, and limits."""
        cfg = self._context.effective_config
        return {
            "remaining_iterations": self._context.remaining_iterations,
            "remaining_experiment_budget": self._context.remaining_experiment_budget,
            "elapsed_seconds": round(float(self._context.elapsed_seconds), 4),
            "total_experiments_recorded": len(self._context.experiments),
            "max_iterations": cfg.agent.max_iterations,
            "max_total_experiments": cfg.agent.max_total_experiments,
            "max_consecutive_invalid_proposals": cfg.agent.max_consecutive_invalid_proposals,
            "n_jobs": cfg.execution.n_jobs,
            "concurrency": cfg.execution.concurrency,
        }

    def build_minimized_evidence_payload(self) -> dict[str, Any]:
        """Build a compact, test-set-free aggregate payload safe for external LLM prompts."""
        dataset_summary = self.get_dataset_summary()
        minimized_dataset = {
            "num_rows": dataset_summary["num_rows"],
            "num_columns": dataset_summary["num_columns"],
            "duplicate_row_ratio": dataset_summary["duplicate_row_ratio"],
            "target_analysis": dataset_summary["target_analysis"],
            "high_missing_columns": [
                c["name"] for c in dataset_summary["column_summaries"] if c["missing_ratio"] >= 0.1
            ],
            "high_cardinality_columns": [
                c["name"] for c in dataset_summary["column_summaries"] if c.get("high_cardinality")
            ],
            "finding_codes": [
                {
                    "code": f["code"],
                    "severity": f["severity"],
                    "column": f["column"],
                }
                for f in dataset_summary["findings"]
            ],
            "leakage_finding_codes": dataset_summary["leakage_assessment"]["finding_codes"],
        }
        return {
            "dataset_summary": minimized_dataset,
            "objective": self.get_objective(),
            "resource_budget": self.get_resource_budget(),
            "best_feasible_candidate": self.get_best_feasible_candidate(),
            "experiments": self.list_experiments(),
        }
