"""Deterministic validation gate for Phase 8 agent experiment proposals."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from neuroforge.agent.tools import AgentEvidenceContext
from neuroforge.domain.agent import AgentExperimentProposal, ProposalValidationResult
from neuroforge.domain.config import SUPPORTED_MODEL_FAMILIES
from neuroforge.domain.errors import TrainingError
from neuroforge.domain.experiment import ExperimentRecord
from neuroforge.ml.registry import validate_model_params

_TEST_SET_PATTERN = re.compile(
    r"\b(x_test|y_test|test_set|test\s+set|test_split|test\s+split|final_test_report)\b",
    re.IGNORECASE,
)


def _canonical_value(value: Any) -> tuple[str, Any]:
    if value is None:
        return ("none", None)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        return ("float", round(value, 12))
    return (type(value).__name__, str(value))


def canonicalize_proposal_signature(
    model_family: str,
    normalized_params: Mapping[str, Any],
    effective_threshold: float,
) -> tuple[str, tuple[tuple[str, tuple[str, Any]], ...], float]:
    """Build a hashable canonical signature for duplicate-experiment detection."""
    sorted_params = tuple(
        sorted((str(k), _canonical_value(v)) for k, v in normalized_params.items())
    )
    return (model_family, sorted_params, round(float(effective_threshold), 9))


def extract_record_signature(
    record: ExperimentRecord,
    default_threshold: float,
) -> tuple[str, tuple[tuple[str, tuple[str, Any]], ...], float] | None:
    """Extract canonical signature from an existing ExperimentRecord."""
    family = record.model_family
    if family is None:
        return None

    raw_params = record.config_snapshot.get("requested_params") or {}
    if isinstance(raw_params, Mapping):
        try:
            normalized = validate_model_params(family, raw_params)
        except TrainingError:
            normalized = {str(k): v for k, v in raw_params.items()}
    else:
        normalized = {}

    if record.validation_report is not None:
        threshold = float(record.validation_report.threshold)
    else:
        tuned = record.config_snapshot.get("tuned_threshold")
        requested = record.config_snapshot.get("requested_threshold")
        if isinstance(tuned, (int, float)) and not isinstance(tuned, bool):
            threshold = float(tuned)
        elif isinstance(requested, (int, float)) and not isinstance(requested, bool):
            threshold = float(requested)
        else:
            threshold = float(default_threshold)

    return canonicalize_proposal_signature(family, normalized, threshold)


def validate_experiment_proposal(
    proposal: AgentExperimentProposal,
    context: AgentEvidenceContext,
) -> ProposalValidationResult:
    """Deterministically validate an AgentExperimentProposal against bounds, budget, and policy."""
    rejection_reasons: list[str] = []
    checked_rules = ["evidence_references", "test_set_isolation"]

    valid_refs = {rec.experiment_id for rec in context.experiments} | {
        "dataset_profile",
        "objective",
    }
    if not proposal.evidence_references:
        rejection_reasons.append("At least one evidence reference is required.")
    else:
        for ref in proposal.evidence_references:
            if ref not in valid_refs:
                rejection_reasons.append(f"Unknown or hallucinated evidence reference '{ref}'.")

    for field_name, text in (
        ("hypothesis", proposal.hypothesis),
        ("reason_for_proposal", proposal.reason_for_proposal),
        ("expected_tradeoff", proposal.expected_tradeoff),
    ):
        match = _TEST_SET_PATTERN.search(text)
        if match is not None:
            rejection_reasons.append(
                f"Test-set reference '{match.group(0)}' is forbidden in "
                f"proposal.{field_name} (D-017)."
            )

    if proposal.experiment_type == "stop":
        return ProposalValidationResult(
            valid=len(rejection_reasons) == 0,
            rejection_reasons=rejection_reasons,
            normalized_params={},
            checked_rules=checked_rules,
        )

    checked_rules.extend(
        [
            "resource_budget",
            "model_family_availability",
            "safe_search_bounds",
            "non_redundancy",
        ]
    )

    if context.remaining_iterations <= 0:
        rejection_reasons.append(
            "Remaining iteration budget exhausted (remaining_iterations <= 0)."
        )
    if context.remaining_experiment_budget <= 0:
        rejection_reasons.append(
            "Remaining experiment budget exhausted (remaining_experiment_budget <= 0)."
        )

    model_family = proposal.model_family
    allowed_models = list(context.effective_config.execution.models)
    family_supported = False
    family_allowed = False
    if model_family is None or not model_family.strip():
        rejection_reasons.append("model_family is required when experiment_type != 'stop'.")
    else:
        if model_family not in SUPPORTED_MODEL_FAMILIES:
            rejection_reasons.append(
                f"Unsupported model family '{model_family}'. "
                f"Supported families: {', '.join(SUPPORTED_MODEL_FAMILIES)}."
            )
        else:
            family_supported = True
            if model_family not in allowed_models:
                rejection_reasons.append(
                    f"Model family '{model_family}' is not available in execution.models "
                    f"({', '.join(allowed_models)})."
                )
            else:
                family_allowed = True

    validated_params: dict[str, Any] = {}
    params_valid = False
    if family_supported and model_family is not None:
        try:
            validated_params = validate_model_params(model_family, proposal.proposed_params)
            params_valid = True
        except TrainingError as exc:
            rejection_reasons.append(str(exc))

    default_threshold = context.effective_config.objective.threshold
    effective_threshold = (
        float(proposal.proposed_threshold)
        if proposal.proposed_threshold is not None
        else float(default_threshold)
    )
    if not math.isfinite(effective_threshold) or not (0.0 <= effective_threshold <= 1.0):
        rejection_reasons.append(
            f"proposed_threshold must be finite and in [0.0, 1.0]; got {effective_threshold!r}."
        )
    elif family_allowed and params_valid and model_family is not None:
        proposal_sig = canonicalize_proposal_signature(
            model_family,
            validated_params,
            effective_threshold,
        )
        existing_sigs = {
            sig
            for rec in context.experiments
            if (sig := extract_record_signature(rec, default_threshold)) is not None
        }
        if proposal_sig in existing_sigs:
            rejection_reasons.append(
                f"Duplicate redundant experiment proposal for model='{model_family}', "
                f"params={validated_params!r}, threshold={round(effective_threshold, 9)}."
            )

    is_valid = len(rejection_reasons) == 0
    return ProposalValidationResult(
        valid=is_valid,
        rejection_reasons=rejection_reasons,
        normalized_params=validated_params if is_valid else {},
        checked_rules=checked_rules,
    )
