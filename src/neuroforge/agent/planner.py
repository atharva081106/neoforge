"""Bounded Phase 8 LangGraph planner, heuristic backend, and OpenAI-compatible client."""

from __future__ import annotations

import copy
import json
import os
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Protocol, TypedDict, runtime_checkable

import httpx
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from neuroforge.agent.tools import AgentEvidenceContext, AgentToolBox
from neuroforge.agent.validator import (
    canonicalize_proposal_signature,
    validate_experiment_proposal,
)
from neuroforge.domain.agent import (
    AgentDecisionTrace,
    AgentExperimentProposal,
    DecisionTraceStep,
    ProposalValidationResult,
)
from neuroforge.domain.config import (
    SUPPORTED_OPERATIONAL_METRICS,
    RunConfig,
    validate_llm_base_url,
)
from neuroforge.domain.dataset_profile import DatasetProfileReport
from neuroforge.domain.errors import ConfigValidationError, NeuroForgeError, TrainingError
from neuroforge.domain.experiment import RECORD_SCHEMA_VERSION, ExperimentRecord, ExperimentStatus
from neuroforge.ml.registry import validate_model_params

_DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
_ALLOWED_DOTENV_KEYS: Final[frozenset[str]] = frozenset(
    {
        "NEUROFORGE_LLM_API_KEY",
        "NEUROFORGE_LLM_BASE_URL",
        "NEUROFORGE_LLM_MODEL",
    }
)


def load_local_dotenv(workspace_dir: Path | None = None) -> list[str]:
    """Load allowlisted NeuroForge LLM settings from local .env without overriding env vars."""
    base_dir = Path(workspace_dir) if workspace_dir is not None else Path.cwd()
    env_path = base_dir / ".env"
    if not env_path.is_file() or env_path.is_symlink():
        return []

    loaded: list[str] = []
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return []

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        clean_key = key.strip()
        if clean_key not in _ALLOWED_DOTENV_KEYS:
            continue
        clean_val = raw_val.strip()
        if len(clean_val) >= 2 and clean_val[0] == clean_val[-1] and clean_val[0] in {"'", '"'}:
            clean_val = clean_val[1:-1].strip()
        if not clean_val:
            continue
        existing = os.environ.get(clean_key, "").strip()
        if not existing:
            os.environ[clean_key] = clean_val
            loaded.append(clean_key)
    return loaded


@runtime_checkable
class PlannerBackend(Protocol):
    """Protocol for Phase 8 experiment proposal and trade-off summary backends."""

    backend_name: str

    def propose_next_experiment(
        self,
        tools: AgentToolBox,
        rejection_feedback: list[str],
    ) -> AgentExperimentProposal:
        """Propose the next candidate experiment or stop action from read-only tools."""
        ...

    def summarize_tradeoffs(self, tools: AgentToolBox) -> str:
        """Summarize measured validation and operational trade-offs."""
        ...


def _safe_primary_value(
    exp_summary: dict[str, Any],
    metric_name: str,
) -> float | None:
    metrics = exp_summary.get("validation_metrics") or {}
    entry = metrics.get(metric_name)
    if isinstance(entry, dict):
        val = entry.get("value")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    return None


def _is_better_metric(
    candidate: float,
    incumbent: float,
    direction: str,
    *,
    min_delta: float = 1e-4,
) -> bool:
    if direction == "minimize":
        return candidate < (incumbent - min_delta)
    return candidate > (incumbent + min_delta)


def _format_evidence_summary(tools: AgentToolBox) -> dict[str, Any]:
    best = tools.get_best_feasible_candidate()
    experiments = tools.list_experiments()
    budget = tools.get_resource_budget()
    evaluated_count = sum(
        1 for e in experiments if e.get("status") == ExperimentStatus.EVALUATED.value
    )
    feasible_count = len(best.get("feasible_candidates") or [])
    return {
        "total_experiments": len(experiments),
        "evaluated_count": evaluated_count,
        "feasible_count": feasible_count,
        "best_experiment_id": best.get("selected_experiment_id"),
        "best_model_family": best.get("selected_model_family"),
        "remaining_iterations": budget["remaining_iterations"],
        "remaining_experiment_budget": budget["remaining_experiment_budget"],
    }


def _summarize_measured_outcome(record: ExperimentRecord) -> dict[str, Any]:
    val_metrics: dict[str, float | None] = {}
    threshold: float | None = None
    if record.validation_report is not None and record.validation_report.split == "validation":
        threshold = float(record.validation_report.threshold)
        val_metrics = {name: mv.value for name, mv in record.validation_report.metrics.items()}
    return {
        "experiment_id": record.experiment_id,
        "model_family": record.model_family,
        "status": record.status.value,
        "feasible": record.feasible,
        "threshold": threshold,
        "validation_metrics": val_metrics,
        "failed_constraints": [c.metric for c in record.constraint_results if not c.passed],
        "benchmark_summary": copy.deepcopy(record.benchmark_summary),
        "error": record.error.model_dump(mode="json") if record.error else None,
    }


class EvidenceHeuristicPlanner:
    """Zero-API deterministic planner grounded in measured validation and benchmark evidence."""

    backend_name: str = "heuristic"

    def _existing_signatures(
        self,
        experiments: list[dict[str, Any]],
        default_threshold: float,
    ) -> set[tuple[str, tuple[tuple[str, tuple[str, Any]], ...], float]]:
        signatures: set[tuple[str, tuple[tuple[str, tuple[str, Any]], ...], float]] = set()
        for exp in experiments:
            family = exp.get("model_family")
            if not isinstance(family, str) or not family:
                continue
            raw_params = exp.get("requested_params") or {}
            try:
                normalized = validate_model_params(family, raw_params)
            except TrainingError:
                normalized = dict(raw_params)
            raw_thresh = exp.get("threshold")
            threshold = (
                float(raw_thresh)
                if isinstance(raw_thresh, (int, float)) and not isinstance(raw_thresh, bool)
                else float(default_threshold)
            )
            signatures.add(canonicalize_proposal_signature(family, normalized, threshold))
        return signatures

    def _select_evidence_refs(
        self,
        experiments: list[dict[str, Any]],
        best: dict[str, Any],
    ) -> list[str]:
        refs = ["dataset_profile", "objective"]
        selected_id = best.get("selected_experiment_id")
        if isinstance(selected_id, str) and selected_id:
            refs.append(selected_id)
        for exp in reversed(experiments):
            exp_id = exp.get("experiment_id")
            if isinstance(exp_id, str) and exp_id and exp_id not in refs:
                refs.append(exp_id)
            if len(refs) >= 5:
                break
        return refs

    def _has_converged(
        self,
        experiments: list[dict[str, Any]],
        best: dict[str, Any],
        primary_metric: str,
        direction: str,
    ) -> bool:
        if best.get("selected_experiment_id") is None:
            return False
        agent_exps = [
            exp for exp in experiments if str(exp.get("trial_label") or "").startswith("agent_")
        ]
        if len(agent_exps) < 3:
            return False

        prior_exps = experiments[:-2]
        prior_feasible_vals = [
            val
            for exp in prior_exps
            if exp.get("feasible") and (val := _safe_primary_value(exp, primary_metric)) is not None
        ]
        if not prior_feasible_vals:
            return False

        incumbent = (
            min(prior_feasible_vals) if direction == "minimize" else max(prior_feasible_vals)
        )
        for recent in agent_exps[-2:]:
            if not recent.get("feasible"):
                continue
            recent_val = _safe_primary_value(recent, primary_metric)
            if recent_val is not None and _is_better_metric(recent_val, incumbent, direction):
                return False
        return True

    def propose_next_experiment(
        self,
        tools: AgentToolBox,
        rejection_feedback: list[str],
    ) -> AgentExperimentProposal:
        """Select the next highest-value untried experiment or stop from measured evidence."""
        budget = tools.get_resource_budget()
        objective = tools.get_objective()
        dataset = tools.get_dataset_summary()
        experiments = tools.list_experiments()
        best = tools.get_best_feasible_candidate()
        evidence_refs = self._select_evidence_refs(experiments, best)

        if budget["remaining_iterations"] <= 0 or budget["remaining_experiment_budget"] <= 0:
            return AgentExperimentProposal(
                hypothesis="Budget exhausted; halt experimentation and rely on current selection.",
                evidence_references=evidence_refs,
                experiment_type="stop",
                model_family=None,
                proposed_params={},
                proposed_threshold=None,
                expected_tradeoff="Preserves remaining compute and honors configured budgets.",
                estimated_cost="low",
                uncertainty=(
                    "Additional unexplored configurations remain untried due to budget cap."
                ),
                reason_for_proposal="Remaining iteration or experiment budget reached zero.",
            )

        primary_metric: str = objective["metric"]
        direction: str = objective["direction"]
        default_threshold = float(objective["threshold"])
        allowed_models: list[str] = list(objective["allowed_models"])
        existing_sigs = self._existing_signatures(experiments, default_threshold)

        failed_constraint_metrics: set[str] = set()
        for exp in experiments:
            if exp.get("status") == ExperimentStatus.FAILED.value or exp.get("feasible") is False:
                exp_id = exp.get("experiment_id")
                if isinstance(exp_id, str):
                    failure_report = tools.get_failure_report(exp_id)
                    for fc in failure_report.get("failed_constraints", []):
                        failed_constraint_metrics.add(str(fc["metric"]))

        if self._has_converged(experiments, best, primary_metric, direction):
            selected_id = best["selected_experiment_id"]
            selected_metrics = best.get("selected_validation_metrics") or {}
            best_metric_val = (selected_metrics.get(primary_metric) or {}).get("value")
            return AgentExperimentProposal(
                hypothesis=(
                    f"Candidate '{selected_id}' ({best.get('selected_model_family')}) has "
                    f"converged on validation {primary_metric}={best_metric_val}."
                ),
                evidence_references=evidence_refs,
                experiment_type="stop",
                model_family=None,
                proposed_params={},
                proposed_threshold=None,
                expected_tradeoff=(
                    "Stops search without overfitting validation split or wasting budget."
                ),
                estimated_cost="low",
                uncertainty="Diminishing validation returns observed across recent iterations.",
                reason_for_proposal=(
                    f"Recent agent iterations produced no improvement > 1e-4 over '{selected_id}'."
                ),
            )

        imbalance_severity = dataset["target_analysis"]["imbalance_severity"]
        constraint_metrics = {c["metric"] for c in objective.get("constraints", [])}
        operational_issue = bool(
            failed_constraint_metrics & set(SUPPORTED_OPERATIONAL_METRICS)
        ) or bool(constraint_metrics & set(SUPPORTED_OPERATIONAL_METRICS))
        needs_recall = (
            (primary_metric == "recall" and direction == "maximize")
            or ("recall" in failed_constraint_metrics)
            or (imbalance_severity in {"moderate", "severe"})
        )
        needs_precision = (primary_metric == "precision" and direction == "maximize") or (
            "precision" in failed_constraint_metrics
        )

        # Find best evaluated anchor model for threshold tuning.
        anchor_exp: dict[str, Any] | None = None
        selected_id = best.get("selected_experiment_id")
        if isinstance(selected_id, str):
            anchor_exp = next(
                (e for e in experiments if e.get("experiment_id") == selected_id),
                None,
            )
        if anchor_exp is None:
            evaluated = [
                e for e in experiments if e.get("status") == ExperimentStatus.EVALUATED.value
            ]
            if evaluated:
                evaluated.sort(
                    key=lambda e: (
                        _safe_primary_value(e, "pr_auc")
                        or _safe_primary_value(e, primary_metric)
                        or 0.0
                    ),
                    reverse=True,
                )
                anchor_exp = evaluated[0]

        candidate_specs: list[
            tuple[str, str, dict[str, Any], float | None, str, str, str, str]
        ] = []

        # 1. Untried baselines for all enabled model families.
        for family in allowed_models:
            candidate_specs.append(
                (
                    "baseline",
                    family,
                    {},
                    None,
                    f"Establish baseline validation performance for '{family}'.",
                    "Reference point for predictive quality vs latency and model size.",
                    "low" if family == "logistic_regression" else "medium",
                    f"Model family '{family}' has no default baseline experiment yet.",
                )
            )

        # 2. Operational constraint remedies (latency / size / memory).
        if operational_issue:
            candidate_specs.extend(
                [
                    (
                        "tuned_params",
                        "logistic_regression",
                        {"C": 0.1},
                        None,
                        "Regularized logistic regression cuts inference latency and model size.",
                        "Lower latency and smaller serialized artifact with linear boundary.",
                        "low",
                        "Operational constraint present/violated; testing compact linear model.",
                    ),
                    (
                        "tuned_params",
                        "random_forest",
                        {"n_estimators": 30, "max_depth": 5, "min_samples_leaf": 5},
                        None,
                        "Compact shallow Random Forest reduces model size and p95 latency.",
                        "Trades tree ensemble capacity for faster inference and smaller artifact.",
                        "low",
                        "Operational latency/size constraint favors compact tree ensemble.",
                    ),
                    (
                        "tuned_params",
                        "hist_gradient_boosting",
                        {"max_iter": 40, "max_depth": 4, "learning_rate": 0.1},
                        None,
                        "Shallow compact HistGradientBoosting bounds tree count and latency.",
                        "Faster inference and compact artifact compared to deeper boosting.",
                        "low",
                        "Testing low-latency gradient boosting configuration.",
                    ),
                ]
            )

        # 3. Recall / class-imbalance targeted candidates.
        if needs_recall:
            candidate_specs.extend(
                [
                    (
                        "tuned_params",
                        "logistic_regression",
                        {"C": 1.0, "class_weight": "balanced"},
                        None,
                        "Balanced class weights increase positive-class sensitivity and recall.",
                        "Higher recall, potentially lower precision if false positives rise.",
                        "low",
                        f"Targeting recall under {imbalance_severity} class balance.",
                    ),
                    (
                        "tuned_params",
                        "random_forest",
                        {"n_estimators": 150, "max_depth": 10, "class_weight": "balanced"},
                        None,
                        "Class-balanced Random Forest captures non-linear interactions for recall.",
                        "Higher recall at moderate inference latency and model size cost.",
                        "medium",
                        "Testing non-linear class-weighted ensemble to improve recall.",
                    ),
                ]
            )
            if anchor_exp is not None and anchor_exp.get("model_family") in allowed_models:
                anchor_family = str(anchor_exp["model_family"])
                anchor_params = dict(anchor_exp.get("requested_params") or {})
                for thresh in (0.35, 0.40, 0.30):
                    candidate_specs.append(
                        (
                            "threshold_tune",
                            anchor_family,
                            anchor_params,
                            thresh,
                            f"Lowering decision threshold to {thresh} boosts validation recall.",
                            "Increases recall while potentially lowering validation precision.",
                            "low",
                            f"Lower threshold sweep on anchor '{anchor_exp['experiment_id']}'.",
                        )
                    )

        # 4. Precision targeted candidates.
        if needs_precision:
            if anchor_exp is not None and anchor_exp.get("model_family") in allowed_models:
                anchor_family = str(anchor_exp["model_family"])
                anchor_params = dict(anchor_exp.get("requested_params") or {})
                for thresh in (0.60, 0.65, 0.70):
                    candidate_specs.append(
                        (
                            "threshold_tune",
                            anchor_family,
                            anchor_params,
                            thresh,
                            f"Raising decision threshold to {thresh} suppresses false positives.",
                            "Improves precision while potentially reducing recall.",
                            "low",
                            f"Precision goal favors stricter threshold on "
                            f"'{anchor_exp['experiment_id']}'.",
                        )
                    )
            candidate_specs.append(
                (
                    "tuned_params",
                    "random_forest",
                    {"n_estimators": 150, "max_depth": 8, "min_samples_leaf": 5},
                    None,
                    "Regularized leaf size reduces noisy minority splits for cleaner precision.",
                    "More calibrated probabilities at moderate ensemble cost.",
                    "medium",
                    "Testing regularized tree ensemble to reduce false positives.",
                )
            )

        # 5. General evidence-grounded tuning pool across supported families.
        candidate_specs.extend(
            [
                (
                    "tuned_params",
                    "logistic_regression",
                    {"C": 0.1},
                    None,
                    "Stronger L2 regularization reduces variance on correlated tabular features.",
                    "Lower variance, potentially slightly higher bias.",
                    "low",
                    "Exploring stronger L2 regularization for linear baseline.",
                ),
                (
                    "tuned_params",
                    "logistic_regression",
                    {"C": 10.0},
                    None,
                    "Weaker L2 regularization tests whether linear model was underfitting.",
                    "Lower bias with slight risk of overfitting noisy categories.",
                    "low",
                    "Exploring reduced regularization strength for logistic regression.",
                ),
                (
                    "tuned_params",
                    "hist_gradient_boosting",
                    {
                        "learning_rate": 0.05,
                        "max_iter": 150,
                        "max_leaf_nodes": 31,
                        "min_samples_leaf": 20,
                    },
                    None,
                    "Lower learning rate with more iterations improves ranking calibration.",
                    "Better probability ranking at slightly higher training duration.",
                    "medium",
                    "Exploring regularized gradient boosting configuration.",
                ),
                (
                    "tuned_params",
                    "hist_gradient_boosting",
                    {
                        "learning_rate": 0.1,
                        "max_iter": 200,
                        "max_depth": 6,
                        "l2_regularization": 1.0,
                    },
                    None,
                    "Depth-bounded L2-regularized HistGradientBoosting limits overfitting.",
                    "Balanced predictive quality vs inference latency.",
                    "medium",
                    "Exploring L2-regularized depth-bounded boosting.",
                ),
                (
                    "tuned_params",
                    "random_forest",
                    {"n_estimators": 200, "max_depth": 12, "min_samples_split": 5},
                    None,
                    "Larger ensemble with split regularization stabilizes variance.",
                    "Higher predictive stability at larger artifact size and latency.",
                    "high",
                    "Exploring deeper regularized Random Forest.",
                ),
            ]
        )

        feedback_lower = " ".join(rejection_feedback).lower()
        for (
            exp_type,
            family,
            raw_params,
            threshold,
            hypothesis,
            tradeoff,
            cost,
            reason,
        ) in candidate_specs:
            if family not in allowed_models:
                continue
            try:
                norm_params = validate_model_params(family, raw_params)
            except TrainingError:
                continue
            eff_threshold = float(threshold) if threshold is not None else default_threshold
            sig = canonicalize_proposal_signature(family, norm_params, eff_threshold)
            if sig in existing_sigs:
                continue
            if (
                feedback_lower
                and f"model='{family}'" in feedback_lower
                and f"threshold={round(eff_threshold, 9)}" in feedback_lower
                and f"params={norm_params!r}".lower() in feedback_lower
            ):
                continue

            return AgentExperimentProposal(
                hypothesis=hypothesis,
                evidence_references=evidence_refs,
                experiment_type=exp_type,  # type: ignore[arg-type]
                model_family=family,
                proposed_params=norm_params,
                proposed_threshold=threshold,
                expected_tradeoff=tradeoff,
                estimated_cost=cost,  # type: ignore[arg-type]
                uncertainty=(
                    "Expected validation shift depends on feature-target separability on "
                    "the held-out validation split."
                ),
                reason_for_proposal=reason,
            )

        return AgentExperimentProposal(
            hypothesis=(
                "All prioritized evidence-based candidates for enabled model families have been "
                "explored."
            ),
            evidence_references=evidence_refs,
            experiment_type="stop",
            model_family=None,
            proposed_params={},
            proposed_threshold=None,
            expected_tradeoff="Terminates cleanly after exhausting distinct heuristic candidates.",
            estimated_cost="low",
            uncertainty=(
                "Further gains would require expanded search spaces or feature engineering."
            ),
            reason_for_proposal="No untried heuristic candidate configurations remain.",
        )

    def summarize_tradeoffs(self, tools: AgentToolBox) -> str:
        """Build a deterministic summary strictly from measured validation and benchmark records."""
        obj = tools.get_objective()
        experiments = tools.list_experiments()
        best = tools.get_best_feasible_candidate()
        metric = obj["metric"]
        direction = obj["direction"]

        evaluated = [e for e in experiments if e.get("status") == ExperimentStatus.EVALUATED.value]
        feasible_ids = best.get("feasible_candidates") or []
        selected_id = best.get("selected_experiment_id")

        lines = [
            f"Evaluated {len(evaluated)}/{len(experiments)} recorded experiments for "
            f"objective '{direction} {metric}' ({len(feasible_ids)} feasible).",
        ]
        if selected_id is not None:
            metrics = best.get("selected_validation_metrics") or {}
            primary_val = (metrics.get(metric) or {}).get("value")
            bench = best.get("selected_benchmark_summary")
            bench_note = ""
            if isinstance(bench, dict):
                bench_note = (
                    f", p95_latency={bench.get('best_p95_ms')} ms, "
                    f"size={bench.get('best_size_mb')} MB"
                )
            lines.append(
                f"Best feasible candidate: '{selected_id}' ({best.get('selected_model_family')}) "
                f"with validation {metric}={primary_val}{bench_note}."
            )
        else:
            lines.append(f"No feasible candidate satisfied all constraints: {best.get('reason')}")

        pareto_optimal = [
            entry["experiment_id"]
            for entry in (best.get("pareto_frontier") or [])
            if entry.get("is_pareto_optimal")
        ]
        if pareto_optimal:
            lines.append(f"Pareto-optimal feasible candidates: {', '.join(pareto_optimal)}.")

        lines.append(
            "Limitation: all agent comparisons reflect validation and local benchmark measurements "
            "only; final test-set scoring remains isolated until selection finalization (D-017)."
        )
        return " ".join(lines)


def _strip_json_code_fences(content: str) -> str:
    stripped = content.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped


class OpenAICompatiblePlanner:
    """Optional external LLM planner using minimized aggregate evidence via httpx."""

    backend_name: str = "openai_compatible"

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        clean_model = model.strip() if isinstance(model, str) and model.strip() else None
        env_model = os.environ.get("NEUROFORGE_LLM_MODEL", "").strip()
        self._model = clean_model or env_model or "gpt-4o-mini"

        env_base = os.environ.get("NEUROFORGE_LLM_BASE_URL", "").strip()
        raw_base = (
            base_url or env_base or _DEFAULT_OPENAI_BASE_URL
        ).strip() or _DEFAULT_OPENAI_BASE_URL
        try:
            self._base_url = validate_llm_base_url(raw_base)
        except ValueError as exc:
            raise ConfigValidationError(str(exc)) from exc
        self._api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self._timeout_seconds = float(timeout_seconds)
        self._http_client = http_client

    def __repr__(self) -> str:
        return (
            f"OpenAICompatiblePlanner(model={self._model!r}, base_url={self._base_url!r}, "
            f"api_key_configured={self._api_key is not None})"
        )

    def _resolve_api_key(self) -> str | None:
        if self._api_key is not None:
            return self._api_key
        env_key = os.environ.get("NEUROFORGE_LLM_API_KEY", "").strip()
        if env_key:
            return env_key
        if self._http_client is None:
            raise NeuroForgeError(
                "NEUROFORGE_LLM_API_KEY environment variable is required when no api_key or "
                "http_client is injected."
            )
        return None

    def _post_chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool,
    ) -> str:
        api_key = self._resolve_api_key()
        url = f"{self._base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key is not None:
            headers["Authorization"] = f"Bearer {api_key}"

        request_body: dict[str, Any] = {
            "model": self._model,
            "temperature": 0.0,
            "messages": messages,
        }
        if json_mode:
            request_body["response_format"] = {"type": "json_object"}

        try:
            if self._http_client is not None:
                response = self._http_client.post(url, headers=headers, json=request_body)
            else:
                with httpx.Client(
                    timeout=self._timeout_seconds,
                    follow_redirects=False,
                ) as client:
                    response = client.post(url, headers=headers, json=request_body)
        except httpx.HTTPError as exc:
            raise NeuroForgeError(f"LLM API request failed ({type(exc).__name__}).") from exc

        if response.status_code >= 400:
            raise NeuroForgeError(
                f"LLM API request failed with HTTP status {response.status_code}."
            )

        try:
            payload = response.json()
            content = payload["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise NeuroForgeError("Malformed response JSON from LLM API.") from exc

        if not isinstance(content, str) or not content.strip():
            raise NeuroForgeError("LLM API returned empty message content.")
        return content

    def propose_next_experiment(
        self,
        tools: AgentToolBox,
        rejection_feedback: list[str],
    ) -> AgentExperimentProposal:
        """Request a strictly JSON-formatted experiment proposal from minimized evidence."""
        evidence_payload = tools.build_minimized_evidence_payload()
        system_prompt = (
            "You are a NeuroForge ML experiment planner. You MUST respond ONLY with a single "
            "JSON object conforming to AgentExperimentProposal fields: hypothesis, "
            "evidence_references, experiment_type ('baseline'|'tuned_params'|'threshold_tune'|"
            "'stop'), model_family, proposed_params, proposed_threshold, expected_tradeoff, "
            "estimated_cost ('low'|'medium'|'high'), uncertainty, reason_for_proposal. "
            "Cite ONLY real experiment_ids or 'dataset_profile'/'objective'. Never reference "
            "any test set or test split."
        )
        user_payload = {
            "evidence": evidence_payload,
            "rejection_feedback": list(rejection_feedback),
        }
        raw_content = self._post_chat_completion(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, sort_keys=True)},
            ],
            json_mode=True,
        )
        cleaned_json = _strip_json_code_fences(raw_content)
        try:
            parsed = json.loads(cleaned_json)
        except json.JSONDecodeError as exc:
            raise NeuroForgeError(f"LLM proposal output was not valid JSON: {exc}") from exc

        try:
            return AgentExperimentProposal.model_validate(parsed)
        except ValidationError as exc:
            raise NeuroForgeError(f"LLM proposal JSON failed schema validation: {exc}") from exc

    def summarize_tradeoffs(self, tools: AgentToolBox) -> str:
        """Summarize measured validation and operational trade-offs from minimized evidence."""
        evidence_payload = tools.build_minimized_evidence_payload()
        system_prompt = (
            "Summarize the measured ML experiment trade-offs concisely using ONLY the provided "
            "validation and benchmark metrics. Do not invent metrics or reference test data."
        )
        user_json = json.dumps({"evidence": evidence_payload}, sort_keys=True)
        content = self._post_chat_completion(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_json},
            ],
            json_mode=False,
        )
        return content.strip()


class _AgentLoopState(TypedDict):
    experiments: list[ExperimentRecord]
    steps: list[DecisionTraceStep]
    iteration: int
    consecutive_invalid: int
    rejection_feedback: list[str]
    evidence_summary: dict[str, Any]
    current_proposal: AgentExperimentProposal | None
    current_validation: ProposalValidationResult | None
    stop_reason: str | None
    final_recommendation_summary: str


def run_agentic_planning_loop(
    *,
    suite_id: str,
    effective_config: RunConfig,
    dataset_profile: DatasetProfileReport,
    initial_experiments: Sequence[ExperimentRecord],
    execute_candidate: Callable[[str, dict[str, Any], float | None, str], ExperimentRecord],
    backend: PlannerBackend | None = None,
    max_iterations: int | None = None,
    max_total_experiments: int | None = None,
    max_consecutive_invalid: int | None = None,
) -> tuple[list[ExperimentRecord], AgentDecisionTrace]:
    """Run a bounded LangGraph StateGraph experiment-planning loop with deterministic validation."""
    if not isinstance(suite_id, str) or not suite_id.strip():
        raise ConfigValidationError("suite_id must be a non-empty string.")

    resolved_max_iterations = (
        max_iterations if max_iterations is not None else effective_config.agent.max_iterations
    )
    resolved_max_total = (
        max_total_experiments
        if max_total_experiments is not None
        else effective_config.agent.max_total_experiments
    )
    resolved_max_invalid = (
        max_consecutive_invalid
        if max_consecutive_invalid is not None
        else effective_config.agent.max_consecutive_invalid_proposals
    )
    if resolved_max_iterations < 1:
        raise ConfigValidationError("max_iterations must be >= 1.")
    if resolved_max_total < 1:
        raise ConfigValidationError("max_total_experiments must be >= 1.")
    if resolved_max_invalid < 1:
        raise ConfigValidationError("max_consecutive_invalid must be >= 1.")

    if backend is not None:
        resolved_backend = backend
    elif effective_config.agent.backend == "openai_compatible":
        explicit_model = (
            effective_config.agent.llm_model
            if "llm_model" in effective_config.agent.model_fields_set
            else None
        )
        resolved_backend = OpenAICompatiblePlanner(
            model=explicit_model,
            base_url=effective_config.agent.llm_base_url,
        )
    else:
        resolved_backend = EvidenceHeuristicPlanner()

    loop_start = time.perf_counter()

    def _build_context(state: _AgentLoopState) -> AgentEvidenceContext:
        return AgentEvidenceContext(
            effective_config=effective_config,
            dataset_profile=dataset_profile,
            experiments=list(state["experiments"]),
            remaining_iterations=max(0, resolved_max_iterations - state["iteration"]),
            remaining_experiment_budget=max(0, resolved_max_total - len(state["experiments"])),
            elapsed_seconds=max(0.0, time.perf_counter() - loop_start),
        )

    def _gather_evidence(state: _AgentLoopState) -> dict[str, Any]:
        remaining_iterations = resolved_max_iterations - state["iteration"]
        remaining_experiments = resolved_max_total - len(state["experiments"])
        if remaining_iterations <= 0:
            return {"stop_reason": f"Reached max_iterations cap ({resolved_max_iterations})."}
        if remaining_experiments <= 0:
            return {"stop_reason": (f"Reached max_total_experiments cap ({resolved_max_total}).")}
        tools = AgentToolBox(_build_context(state))
        return {
            "iteration": state["iteration"] + 1,
            "evidence_summary": _format_evidence_summary(tools),
            "current_proposal": None,
            "current_validation": None,
        }

    def _propose(state: _AgentLoopState) -> dict[str, Any]:
        # Expose remaining budget reflecting the active planning iteration.
        context = AgentEvidenceContext(
            effective_config=effective_config,
            dataset_profile=dataset_profile,
            experiments=list(state["experiments"]),
            remaining_iterations=max(1, resolved_max_iterations - state["iteration"] + 1),
            remaining_experiment_budget=max(0, resolved_max_total - len(state["experiments"])),
            elapsed_seconds=max(0.0, time.perf_counter() - loop_start),
        )
        tools = AgentToolBox(context)
        proposal = resolved_backend.propose_next_experiment(
            tools,
            list(state["rejection_feedback"]),
        )
        return {"current_proposal": proposal}

    def _validate(state: _AgentLoopState) -> dict[str, Any]:
        proposal = state["current_proposal"]
        assert proposal is not None
        context = AgentEvidenceContext(
            effective_config=effective_config,
            dataset_profile=dataset_profile,
            experiments=list(state["experiments"]),
            remaining_iterations=max(1, resolved_max_iterations - state["iteration"] + 1),
            remaining_experiment_budget=max(0, resolved_max_total - len(state["experiments"])),
            elapsed_seconds=max(0.0, time.perf_counter() - loop_start),
        )
        validation = validate_experiment_proposal(proposal, context)

        if not validation.valid:
            new_invalid = state["consecutive_invalid"] + 1
            new_feedback = list(state["rejection_feedback"]) + list(validation.rejection_reasons)
            step = DecisionTraceStep(
                step_index=len(state["steps"]) + 1,
                iteration=state["iteration"],
                evidence_summary=copy.deepcopy(state["evidence_summary"]),
                proposal=proposal,
                validation=validation,
                executed_experiment_id=None,
                measured_outcome=None,
                timestamp_utc=datetime.now(UTC).isoformat(),
            )
            update: dict[str, Any] = {
                "steps": [*state["steps"], step],
                "consecutive_invalid": new_invalid,
                "rejection_feedback": new_feedback,
                "current_validation": validation,
            }
            if new_invalid >= resolved_max_invalid:
                update["stop_reason"] = (
                    f"Reached max_consecutive_invalid cap ({resolved_max_invalid})."
                )
            return update

        if proposal.experiment_type == "stop":
            step = DecisionTraceStep(
                step_index=len(state["steps"]) + 1,
                iteration=state["iteration"],
                evidence_summary=copy.deepcopy(state["evidence_summary"]),
                proposal=proposal,
                validation=validation,
                executed_experiment_id=None,
                measured_outcome=None,
                timestamp_utc=datetime.now(UTC).isoformat(),
            )
            return {
                "steps": [*state["steps"], step],
                "consecutive_invalid": 0,
                "rejection_feedback": [],
                "current_validation": validation,
                "stop_reason": f"Agent stopped: {proposal.reason_for_proposal}",
            }

        return {"current_validation": validation}

    def _execute(state: _AgentLoopState) -> dict[str, Any]:
        proposal = state["current_proposal"]
        validation = state["current_validation"]
        assert proposal is not None and validation is not None
        assert proposal.model_family is not None

        trial_label = f"agent_iter_{state['iteration']}_{proposal.experiment_type}"
        record = execute_candidate(
            proposal.model_family,
            dict(validation.normalized_params),
            proposal.proposed_threshold,
            trial_label,
        )
        step = DecisionTraceStep(
            step_index=len(state["steps"]) + 1,
            iteration=state["iteration"],
            evidence_summary=copy.deepcopy(state["evidence_summary"]),
            proposal=proposal,
            validation=validation,
            executed_experiment_id=record.experiment_id,
            measured_outcome=_summarize_measured_outcome(record),
            timestamp_utc=datetime.now(UTC).isoformat(),
        )
        return {
            "experiments": [*state["experiments"], record],
            "steps": [*state["steps"], step],
            "consecutive_invalid": 0,
            "rejection_feedback": [],
        }

    def _finalize(state: _AgentLoopState) -> dict[str, Any]:
        tools = AgentToolBox(_build_context(state))
        try:
            summary = resolved_backend.summarize_tradeoffs(tools).strip()
        except NeuroForgeError:
            summary = ""
        if not summary:
            summary = EvidenceHeuristicPlanner().summarize_tradeoffs(tools)
        stop_reason = state.get("stop_reason") or "Completed bounded agent planning loop."
        return {
            "stop_reason": stop_reason,
            "final_recommendation_summary": summary,
        }

    def _route_after_gather(state: _AgentLoopState) -> str:
        return "finalize" if state.get("stop_reason") is not None else "propose"

    def _route_after_validate(state: _AgentLoopState) -> str:
        if state.get("stop_reason") is not None:
            return "finalize"
        validation = state["current_validation"]
        if validation is not None and validation.valid:
            return "execute"
        return "propose"

    graph = StateGraph(_AgentLoopState)
    graph.add_node("gather_evidence", _gather_evidence)
    graph.add_node("propose", _propose)
    graph.add_node("validate", _validate)
    graph.add_node("execute", _execute)
    graph.add_node("finalize", _finalize)

    graph.add_edge(START, "gather_evidence")
    graph.add_conditional_edges(
        "gather_evidence",
        _route_after_gather,
        {"propose": "propose", "finalize": "finalize"},
    )
    graph.add_edge("propose", "validate")
    graph.add_conditional_edges(
        "validate",
        _route_after_validate,
        {"execute": "execute", "propose": "propose", "finalize": "finalize"},
    )
    graph.add_edge("execute", "gather_evidence")
    graph.add_edge("finalize", END)

    compiled = graph.compile()
    initial_state: _AgentLoopState = {
        "experiments": list(initial_experiments),
        "steps": [],
        "iteration": 0,
        "consecutive_invalid": 0,
        "rejection_feedback": [],
        "evidence_summary": {},
        "current_proposal": None,
        "current_validation": None,
        "stop_reason": None,
        "final_recommendation_summary": "",
    }
    recursion_limit = max(64, resolved_max_iterations * (resolved_max_invalid + 4) + 16)
    final_state = compiled.invoke(initial_state, config={"recursion_limit": recursion_limit})

    trace = AgentDecisionTrace(
        schema_version=RECORD_SCHEMA_VERSION,
        suite_id=suite_id,
        planner_backend=resolved_backend.backend_name,
        max_iterations=resolved_max_iterations,
        max_total_experiments=resolved_max_total,
        steps=final_state["steps"],
        stop_reason=final_state["stop_reason"] or "Completed bounded agent planning loop.",
        final_recommendation_summary=final_state["final_recommendation_summary"],
    )
    return list(final_state["experiments"]), trace
