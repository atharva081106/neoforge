"""Pure domain contracts for Phase 8 bounded agentic experimentation."""

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator, model_validator

from neuroforge.domain.experiment import RECORD_SCHEMA_VERSION


class AgentExperimentProposal(BaseModel):
    """Structured experiment or stop proposal conforming to AI_AGENT_PROTOCOL.md §6."""

    model_config = ConfigDict(extra="forbid")

    hypothesis: str = Field(min_length=1)
    evidence_references: list[str] = Field(min_length=1)
    experiment_type: Literal["baseline", "tuned_params", "threshold_tune", "stop"]
    model_family: str | None = None
    proposed_params: dict[str, Any] = Field(default_factory=dict)
    proposed_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    expected_tradeoff: str = Field(min_length=1)
    estimated_cost: Literal["low", "medium", "high"]
    uncertainty: str = Field(min_length=1)
    reason_for_proposal: str = Field(min_length=1)

    @field_validator("proposed_threshold")
    @classmethod
    def _validate_threshold_finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("proposed_threshold must be finite.")
        return value

    @model_validator(mode="after")
    def _validate_proposal_shape(self) -> "AgentExperimentProposal":
        if self.experiment_type != "stop" and (
            self.model_family is None or not self.model_family.strip()
        ):
            raise ValueError("model_family is required when experiment_type != 'stop'.")
        if any(not ref.strip() for ref in self.evidence_references):
            raise ValueError("evidence_references must not contain blank items.")
        return self


class ProposalValidationResult(BaseModel):
    """Result of deterministic validation on an AgentExperimentProposal."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    rejection_reasons: list[str] = Field(default_factory=list)
    normalized_params: dict[str, Any] = Field(default_factory=dict)
    checked_rules: list[str] = Field(default_factory=list)


class DecisionTraceStep(BaseModel):
    """Single traceable evidence -> hypothesis -> proposal -> validation -> outcome step."""

    model_config = ConfigDict(extra="forbid")

    step_index: int = Field(ge=1)
    iteration: int = Field(ge=1)
    evidence_summary: dict[str, Any] = Field(default_factory=dict)
    proposal: AgentExperimentProposal
    validation: ProposalValidationResult
    executed_experiment_id: str | None = None
    measured_outcome: dict[str, Any] | None = None
    timestamp_utc: str = Field(min_length=1)


class AgentDecisionTrace(BaseModel):
    """Complete auditable trace of bounded agentic experimentation."""

    model_config = ConfigDict(extra="forbid")

    schema_version: StrictStr = RECORD_SCHEMA_VERSION
    suite_id: str = Field(min_length=1)
    planner_backend: str = Field(min_length=1)
    max_iterations: int = Field(ge=1)
    max_total_experiments: int = Field(ge=1)
    steps: list[DecisionTraceStep] = Field(default_factory=list)
    stop_reason: str = Field(min_length=1)
    final_recommendation_summary: str = Field(min_length=1)

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if value != RECORD_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version '{value}'. Expected '{RECORD_SCHEMA_VERSION}'."
            )
        return value


class ObjectiveDraftProposal(BaseModel):
    """Proposed structured interpretation of a natural-language ML engineering objective."""

    model_config = ConfigDict(extra="forbid")

    raw_objective_text: str = Field(min_length=1)
    target_guess: str | None = None
    positive_class_guess: str | None = None
    objective_metric: str = Field(min_length=1)
    direction: Literal["maximize", "minimize"]
    constraints: list[dict[str, Any]] = Field(default_factory=list)
    rationale: str = Field(min_length=1)
    assumptions: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)
    requires_owner_confirmation: bool = True
