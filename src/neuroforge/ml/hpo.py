"""Bounded, constraint-aware Optuna hyperparameter optimization (Phase 4, D-023)."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import optuna
from optuna.trial import FrozenTrial

from neuroforge.domain.config import (
    SUPPORTED_MODEL_FAMILIES,
    ConstraintSpec,
    ObjectiveConfig,
    SearchParamSpec,
)
from neuroforge.domain.errors import TrainingError
from neuroforge.domain.experiment import EvaluationReport, ExperimentRecord, ExperimentStatus
from neuroforge.domain.selection import _resolve_metric_value

DEFAULT_SEARCH_SPACES: Final[dict[str, dict[str, SearchParamSpec]]] = {
    "logistic_regression": {
        "C": SearchParamSpec(param_type="float", low=1e-3, high=10.0, log=True),
        "class_weight": SearchParamSpec(param_type="categorical", choices=[None, "balanced"]),
    },
    "random_forest": {
        "n_estimators": SearchParamSpec(param_type="int", low=50, high=250, step=25),
        "max_depth": SearchParamSpec(param_type="int", low=3, high=20, step=1),
        "min_samples_split": SearchParamSpec(param_type="int", low=2, high=20, step=1),
        "min_samples_leaf": SearchParamSpec(param_type="int", low=1, high=10, step=1),
        "class_weight": SearchParamSpec(param_type="categorical", choices=[None, "balanced"]),
    },
    "hist_gradient_boosting": {
        "learning_rate": SearchParamSpec(param_type="float", low=0.01, high=0.3, log=True),
        "max_iter": SearchParamSpec(param_type="int", low=50, high=250, step=25),
        "max_leaf_nodes": SearchParamSpec(param_type="int", low=15, high=63, step=4),
        "min_samples_leaf": SearchParamSpec(param_type="int", low=10, high=50, step=5),
        "l2_regularization": SearchParamSpec(param_type="float", low=0.0, high=5.0),
    },
}

_STRICT_INEQUALITY_EPS: Final[float] = 1e-12
_MISSING_METRIC_VIOLATION: Final[float] = 1.0


@dataclass(frozen=True)
class ModelHpoSummary:
    """Measured summary of bounded Optuna HPO for one model family."""

    model_family: str
    requested_trials: int
    executed_trials: int
    completed_trials: int
    failed_trials: int
    feasible_trials: int
    best_experiment_id: str | None
    best_objective_value: float | None
    duration_seconds: float
    trial_experiment_ids: list[str]


@dataclass(frozen=True)
class HpoSearchResult:
    """All executed trial ExperimentRecords and study summary for one model family."""

    records: list[ExperimentRecord]
    summary: ModelHpoSummary


def resolve_search_space(
    model_family: str,
    custom_spaces: Mapping[str, Mapping[str, SearchParamSpec]] | None = None,
) -> dict[str, SearchParamSpec]:
    """Return validated search space for model_family, using custom override if provided."""
    if model_family not in SUPPORTED_MODEL_FAMILIES:
        raise TrainingError(
            f"Unsupported model family '{model_family}' for HPO. "
            f"Supported: {', '.join(SUPPORTED_MODEL_FAMILIES)}."
        )
    if custom_spaces and model_family in custom_spaces:
        override = custom_spaces[model_family]
        if not override:
            raise TrainingError(f"Custom HPO search space for '{model_family}' must not be empty.")
        return dict(override)
    return dict(DEFAULT_SEARCH_SPACES[model_family])


def compute_optuna_constraint_violations(
    report: EvaluationReport | None,
    constraints: Sequence[ConstraintSpec],
    *,
    benchmark_summary: Mapping[str, Any] | None = None,
) -> tuple[float, ...]:
    """Convert constraints into Optuna TPESampler values (<= 0 feasible, > 0 violated)."""
    if not constraints:
        return ()
    violations: list[float] = []
    for constraint in constraints:
        if report is None:
            violations.append(_MISSING_METRIC_VIOLATION)
            continue
        observed, _ = _resolve_metric_value(constraint.metric, report, benchmark_summary)
        if observed is None or not math.isfinite(observed):
            violations.append(_MISSING_METRIC_VIOLATION)
            continue
        thresh = constraint.threshold
        if constraint.operator == ">=":
            violations.append(thresh - observed)
        elif constraint.operator == ">":
            violations.append((thresh - observed) + _STRICT_INEQUALITY_EPS)
        elif constraint.operator == "<=":
            violations.append(observed - thresh)
        elif constraint.operator == "<":
            violations.append((observed - thresh) + _STRICT_INEQUALITY_EPS)
        else:
            raise TrainingError(f"Unsupported constraint operator: {constraint.operator!r}")
    return tuple(violations)


def _suggest_params_from_spec(
    trial: optuna.Trial,
    search_space: Mapping[str, SearchParamSpec],
) -> dict[str, Any]:
    """Suggest bounded hyperparameters deterministically in sorted parameter order."""
    params: dict[str, Any] = {}
    for param_name in sorted(search_space):
        spec = search_space[param_name]
        if spec.param_type == "int":
            assert spec.low is not None and spec.high is not None
            step = int(spec.step) if spec.step is not None else 1
            params[param_name] = trial.suggest_int(
                param_name,
                int(spec.low),
                int(spec.high),
                step=step,
                log=spec.log,
            )
        elif spec.param_type == "float":
            assert spec.low is not None and spec.high is not None
            params[param_name] = trial.suggest_float(
                param_name,
                float(spec.low),
                float(spec.high),
                step=float(spec.step) if spec.step is not None else None,
                log=spec.log,
            )
        else:
            assert spec.choices is not None
            params[param_name] = trial.suggest_categorical(param_name, list(spec.choices))
    return params


def run_optuna_search(
    *,
    model_family: str,
    objective: ObjectiveConfig,
    search_space: Mapping[str, SearchParamSpec],
    n_trials: int,
    timeout_seconds: float | None,
    seed: int,
    evaluate_trial: Callable[[int, dict[str, Any], int], ExperimentRecord],
) -> HpoSearchResult:
    """Run bounded serial Optuna TPE optimization via validation-only trial callback."""
    if n_trials < 1:
        raise TrainingError(f"n_trials must be >= 1; got {n_trials}.")
    if not search_space:
        raise TrainingError(f"Search space for '{model_family}' must not be empty.")

    recorded_records: list[ExperimentRecord] = []
    has_constraints = bool(objective.constraints)

    def _constraints_func(frozen_trial: FrozenTrial) -> Sequence[float]:
        raw = frozen_trial.user_attrs.get("constraint_violations")
        if raw is None:
            return tuple(_MISSING_METRIC_VIOLATION for _ in objective.constraints)
        return tuple(float(v) for v in raw)

    sampler = optuna.samplers.TPESampler(
        seed=seed,
        constraints_func=_constraints_func if has_constraints else None,
    )
    prev_verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        study = optuna.create_study(
            direction=objective.direction,
            sampler=sampler,
            study_name=f"neuroforge_{model_family}",
        )

        def _optuna_objective(trial: optuna.Trial) -> float:
            suggested = _suggest_params_from_spec(trial, search_space)
            trial_seed = seed + trial.number + 1
            record = evaluate_trial(trial.number, suggested, trial_seed)
            recorded_records.append(record)

            trial.set_user_attr("experiment_id", record.experiment_id)
            violations = compute_optuna_constraint_violations(
                record.validation_report,
                objective.constraints,
                benchmark_summary=record.benchmark_summary,
            )
            if has_constraints:
                trial.set_user_attr("constraint_violations", list(violations))

            if record.status != ExperimentStatus.EVALUATED or record.validation_report is None:
                raise optuna.TrialPruned(
                    f"Trial {trial.number} ended with status {record.status.value}."
                )

            primary_mv = record.validation_report.metrics.get(objective.metric)
            if primary_mv is None or primary_mv.value is None:
                raise optuna.TrialPruned(
                    f"Trial {trial.number} had undefined primary metric '{objective.metric}'."
                )
            return float(primary_mv.value)

        start = time.perf_counter()
        study.optimize(
            _optuna_objective,
            n_trials=n_trials,
            timeout=timeout_seconds,
            n_jobs=1,
            show_progress_bar=False,
        )
        duration = max(0.0, time.perf_counter() - start)
    finally:
        optuna.logging.set_verbosity(prev_verbosity)

    completed = [r for r in recorded_records if r.status == ExperimentStatus.EVALUATED]
    failed = [r for r in recorded_records if r.status == ExperimentStatus.FAILED]
    feasible = [r for r in completed if r.feasible is True]

    best_id: str | None = None
    best_val: float | None = None
    candidates_for_best = feasible if feasible else completed
    valid_scored: list[tuple[float, str]] = []
    for rec in candidates_for_best:
        if rec.validation_report is None:
            continue
        mv = rec.validation_report.metrics.get(objective.metric)
        if mv is not None and mv.value is not None:
            valid_scored.append((mv.value, rec.experiment_id))

    if valid_scored:
        best_val, best_id = (
            max(valid_scored, key=lambda x: (x[0], x[1]))
            if objective.direction == "maximize"
            else min(valid_scored, key=lambda x: (x[0], x[1]))
        )

    summary = ModelHpoSummary(
        model_family=model_family,
        requested_trials=n_trials,
        executed_trials=len(recorded_records),
        completed_trials=len(completed),
        failed_trials=len(failed),
        feasible_trials=len(feasible),
        best_experiment_id=best_id,
        best_objective_value=best_val,
        duration_seconds=duration,
        trial_experiment_ids=[r.experiment_id for r in recorded_records],
    )
    return HpoSearchResult(records=recorded_records, summary=summary)
