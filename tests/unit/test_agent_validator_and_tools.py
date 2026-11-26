"""Unit tests for Phase 8 domain schemas, AgentToolBox, proposal validator, and interpreter."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from neuroforge.agent import (
    AgentEvidenceContext,
    AgentToolBox,
    interpret_objective_text,
    validate_experiment_proposal,
)
from neuroforge.domain import (
    AgentConfig,
    AgentExperimentProposal,
    ColumnProfile,
    ConfigValidationError,
    ConstraintEvaluation,
    ConstraintSpec,
    DatasetConfig,
    DatasetFingerprint,
    DatasetProfileReport,
    ErrorRecord,
    EvaluationReport,
    ExecutionConfig,
    ExperimentRecord,
    ExperimentStatus,
    FindingCategory,
    FindingSeverity,
    LeakageAssessment,
    MetricValue,
    NeuroForgeError,
    ObjectiveConfig,
    QualityFinding,
    RunConfig,
    SplitConfig,
    SplitMetadata,
    TargetAnalysis,
)


def _sample_config(
    *,
    models: list[str] | None = None,
    threshold: float = 0.5,
) -> RunConfig:
    return RunConfig(
        dataset=DatasetConfig(
            path="tests/fixtures/synthetic_churn.csv",
            target="churn",
            positive_class="yes",
        ),
        split=SplitConfig(acknowledge_iid=True),
        objective=ObjectiveConfig(
            metric="recall",
            direction="maximize",
            threshold=threshold,
            constraints=[
                ConstraintSpec(
                    metric="precision",
                    operator=">=",
                    threshold=0.75,
                    evaluation_split="validation",
                ),
                ConstraintSpec(
                    metric="p95_inference_latency_ms",
                    operator="<=",
                    threshold=100.0,
                    evaluation_split="benchmark",
                ),
            ],
        ),
        execution=ExecutionConfig(
            models=models or ["logistic_regression", "random_forest", "hist_gradient_boosting"],
            benchmark_enabled=True,
        ),
        agent=AgentConfig(enabled=True, max_iterations=6, max_total_experiments=15),
    )


def _sample_profile() -> DatasetProfileReport:
    return DatasetProfileReport(
        dataset_fingerprint=DatasetFingerprint(
            file_path="secret/local/dir/synthetic_churn.csv",
            file_size_bytes=8192,
            sha256="a" * 64,
            num_rows=240,
            num_columns=7,
            columns=[
                "tenure_months",
                "monthly_charges",
                "support_calls",
                "auto_pay",
                "contract_type",
                "region",
                "churn",
            ],
            dtypes={"tenure_months": "float64", "churn": "object"},
        ),
        duplicate_row_count=0,
        duplicate_row_ratio=0.0,
        cross_split_duplicate_count=0,
        column_profiles=[
            ColumnProfile(
                name="tenure_months",
                inferred_role="numeric",
                dtype="float64",
                missing_count=10,
                missing_ratio=10 / 240,
                unique_count=60,
                unique_ratio=0.25,
                is_constant=False,
                is_quasi_constant=False,
            )
        ],
        target_analysis=TargetAnalysis(
            target_column="churn",
            positive_class="yes",
            class_counts={"no": 160, "yes": 80},
            positive_ratio=80 / 240,
            imbalance_ratio=0.5,
            imbalance_severity="moderate",
        ),
        findings=[
            QualityFinding(
                code="MODERATE_IMBALANCE",
                category=FindingCategory.STATISTICAL_WARNING,
                severity=FindingSeverity.WARNING,
                column="churn",
                message="Moderate class imbalance detected.",
                recommendation="Monitor recall and precision trade-offs.",
            )
        ],
        leakage_assessment=LeakageAssessment(
            scope="train_split_and_partition_overlap",
            checked_signals=["exact_target_copy", "cross_split_duplicates"],
        ),
        recommendations=["Compare class_weight='balanced' against default baseline."],
    )


def _make_experiment(
    exp_id: str,
    *,
    model_family: str = "logistic_regression",
    requested_params: dict | None = None,
    threshold: float = 0.5,
    tuned_threshold: float | None = None,
    recall: float = 0.80,
    precision: float = 0.78,
    p95_ms: float = 2.5,
    size_mb: float = 0.05,
    status: ExperimentStatus = ExperimentStatus.EVALUATED,
    split: str = "validation",
    feasible: bool = True,
    error: ErrorRecord | None = None,
) -> ExperimentRecord:
    report = (
        EvaluationReport(
            split=split,  # type: ignore[arg-type]
            positive_class="yes",
            threshold=threshold,
            metrics={
                "recall": MetricValue(name="recall", value=recall),
                "precision": MetricValue(name="precision", value=precision),
                "pr_auc": MetricValue(name="pr_auc", value=0.84),
            },
            confusion_matrix={"tn": 18, "fp": 4, "fn": 3, "tp": 11},
        )
        if status == ExperimentStatus.EVALUATED
        else None
    )
    snapshot: dict = {
        "model_family": model_family,
        "trial_label": "baseline",
        "requested_params": requested_params,
    }
    if tuned_threshold is not None:
        snapshot["tuned_threshold"] = tuned_threshold

    return ExperimentRecord(
        experiment_id=exp_id,
        suite_id="suite_001",
        status=status,
        config_snapshot=snapshot,
        dataset_fingerprint=_sample_profile().dataset_fingerprint,
        split_metadata=SplitMetadata(
            strategy="stratified_random",
            seed=42,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            train_size=168,
            val_size=36,
            test_size=36,
            train_class_counts={"no": 112, "yes": 56},
            val_class_counts={"no": 24, "yes": 12},
            test_class_counts={"no": 24, "yes": 12},
        ),
        validation_report=report,
        constraint_results=[
            ConstraintEvaluation(
                metric="precision",
                operator=">=",
                threshold=0.75,
                observed_value=precision if report else None,
                passed=bool(feasible and report is not None),
                reason=(
                    None if (feasible and report is not None) else "precision unavailable or < 0.75"
                ),
            )
        ],
        feasible=feasible,
        benchmark_summary={"best_p95_ms": p95_ms, "best_size_mb": size_mb} if report else None,
        error=error,
    )


def _valid_proposal(**overrides: object) -> AgentExperimentProposal:
    base: dict = {
        "hypothesis": (
            "Regularized logistic regression improves precision while maintaining recall."
        ),
        "evidence_references": ["dataset_profile", "objective", "exp_001_lr"],
        "experiment_type": "tuned_params",
        "model_family": "logistic_regression",
        "proposed_params": {"C": 0.1, "class_weight": "balanced"},
        "proposed_threshold": None,
        "expected_tradeoff": "Lower model capacity for stronger generalization and low latency.",
        "estimated_cost": "low",
        "uncertainty": "Validation recall may shift slightly depending on regularization.",
        "reason_for_proposal": "Prior baseline showed moderate class imbalance.",
    }
    base.update(overrides)
    return AgentExperimentProposal.model_validate(base)


def test_agent_proposal_and_config_schemas() -> None:
    cfg = AgentConfig(
        enabled=True,
        backend="openai_compatible",
        max_iterations=10,
        max_total_experiments=25,
        max_consecutive_invalid_proposals=3,
    )
    assert cfg.backend == "openai_compatible"

    with pytest.raises(ValidationError):
        AgentConfig(max_iterations=0)
    with pytest.raises(ValidationError):
        AgentConfig(max_iterations=31)
    with pytest.raises(ValidationError):
        AgentConfig(max_total_experiments=101)
    with pytest.raises(ValidationError):
        AgentConfig(max_consecutive_invalid_proposals=6)
    with pytest.raises(ValidationError):
        AgentConfig(max_iterations=True)  # type: ignore[arg-type]

    # Non-stop proposal requires model_family; stop allows None.
    with pytest.raises(ValidationError):
        _valid_proposal(model_family=None)
    stop = _valid_proposal(experiment_type="stop", model_family=None, proposed_params={})
    assert stop.experiment_type == "stop"

    with pytest.raises(ValidationError):
        _valid_proposal(evidence_references=[])
    with pytest.raises(ValidationError):
        _valid_proposal(evidence_references=["   "])
    with pytest.raises(ValidationError):
        _valid_proposal(proposed_threshold=float("nan"))
    with pytest.raises(ValidationError):
        _valid_proposal(proposed_threshold=1.2)


def test_agent_toolbox_read_only_and_zero_test_set_boundary() -> None:
    exp1 = _make_experiment("exp_001_lr", requested_params={"C": 1.0}, recall=0.82, precision=0.80)
    exp_failed = _make_experiment(
        "exp_002_rf_fail",
        model_family="random_forest",
        status=ExperimentStatus.FAILED,
        feasible=False,
        error=ErrorRecord(error_type="TrainingError", message="Synthetic failure"),
    )
    # Defensive test: even if a misplaced split='test' record is passed in, tools must hide it.
    exp_leaked_test = _make_experiment(
        "exp_003_bad_test",
        split="test",
        recall=0.99,
        precision=0.99,
    )

    context = AgentEvidenceContext(
        effective_config=_sample_config(),
        dataset_profile=_sample_profile(),
        experiments=[exp1, exp_failed, exp_leaked_test],
        remaining_iterations=4,
        remaining_experiment_budget=10,
        elapsed_seconds=1.25,
    )
    toolbox = AgentToolBox(context)

    ds_summary = toolbox.get_dataset_summary()
    assert ds_summary["num_rows"] == 240
    assert ds_summary["target_analysis"]["imbalance_severity"] == "moderate"
    assert "raw_rows" not in ds_summary

    objective = toolbox.get_objective()
    assert objective["metric"] == "recall"
    assert objective["allowed_models"] == [
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
    ]
    lr_bounds = objective["safe_search_bounds"]["logistic_regression"]
    assert isinstance(lr_bounds["class_weight"]["choices"], list)

    listed = toolbox.list_experiments()
    assert len(listed) == 3
    listed[0]["requested_params"]["C"] = 999.0
    assert exp1.config_snapshot["requested_params"] == {"C": 1.0}
    # Test-split report must be stripped from tool outputs.
    assert listed[2]["validation_metrics"] == {}

    detail = toolbox.get_experiment_result("exp_001_lr")
    assert detail["validation_report"]["split"] == "validation"
    assert toolbox.get_experiment_result("exp_003_bad_test")["validation_report"] is None

    best = toolbox.get_best_feasible_candidate()
    assert best["selected_experiment_id"] == "exp_001_lr"
    assert "exp_003_bad_test" in best["rejected_candidates"]

    fail_report = toolbox.get_failure_report("exp_002_rf_fail")
    assert fail_report["error"]["error_type"] == "TrainingError"
    assert len(fail_report["failed_constraints"]) == 1

    budget = toolbox.get_resource_budget()
    assert budget["remaining_iterations"] == 4
    assert budget["remaining_experiment_budget"] == 10

    minimized = toolbox.build_minimized_evidence_payload()
    serialized = json.dumps(minimized)
    assert "final_test_report" not in serialized
    assert "X_test" not in serialized
    assert "y_test" not in serialized
    assert "secret/local/dir" not in serialized
    assert "0.99" not in serialized

    with pytest.raises(NeuroForgeError):
        toolbox.get_experiment_result("nonexistent")
    with pytest.raises(NeuroForgeError):
        toolbox.get_failure_report("nonexistent")


def test_validate_proposal_accepts_valid_and_normalizes_params() -> None:
    exp1 = _make_experiment("exp_001_lr", requested_params=None)
    ctx = AgentEvidenceContext(
        effective_config=_sample_config(),
        dataset_profile=_sample_profile(),
        experiments=[exp1],
        remaining_iterations=3,
        remaining_experiment_budget=5,
        elapsed_seconds=0.5,
    )
    proposal = _valid_proposal(proposed_params={"C": 1, "class_weight": "balanced"})
    result = validate_experiment_proposal(proposal, ctx)
    assert result.valid is True
    assert result.rejection_reasons == []
    assert result.normalized_params == {"C": 1.0, "class_weight": "balanced"}
    assert type(result.normalized_params["C"]) is float

    # Benign use of word "latest" or "test" in uncertainty is not rejected.
    benign = _valid_proposal(
        hypothesis="Latest validation recall improves with stronger regularization.",
        uncertainty="True unseen test set generalization remains uncertain until final eval.",
    )
    assert validate_experiment_proposal(benign, ctx).valid is True


def test_validate_proposal_rejects_hallucinated_refs_and_test_set_mentions() -> None:
    exp1 = _make_experiment("exp_001_lr")
    ctx = AgentEvidenceContext(
        effective_config=_sample_config(),
        dataset_profile=_sample_profile(),
        experiments=[exp1],
        remaining_iterations=3,
        remaining_experiment_budget=5,
    )

    bad_ref = _valid_proposal(evidence_references=["dataset_profile", "exp_999_hallucinated"])
    res_ref = validate_experiment_proposal(bad_ref, ctx)
    assert res_ref.valid is False
    assert any("exp_999_hallucinated" in msg for msg in res_ref.rejection_reasons)

    for forbidden_phrase in ("x_test", "y_test", "test_set", "test split", "final_test_report"):
        bad_hyp = _valid_proposal(hypothesis=f"Improve score on {forbidden_phrase}.")
        assert validate_experiment_proposal(bad_hyp, ctx).valid is False

        bad_reason = _valid_proposal(reason_for_proposal=f"Checked {forbidden_phrase} gaps.")
        assert validate_experiment_proposal(bad_reason, ctx).valid is False

        bad_tradeoff = _valid_proposal(expected_tradeoff=f"Better {forbidden_phrase} recall.")
        assert validate_experiment_proposal(bad_tradeoff, ctx).valid is False

    # Even stop proposals must fail if referencing test set or hallucinated evidence.
    bad_stop = _valid_proposal(
        experiment_type="stop",
        model_family=None,
        proposed_params={},
        evidence_references=["fake_exp"],
        hypothesis="Checked final_test_report and ready to stop.",
    )
    stop_res = validate_experiment_proposal(bad_stop, ctx)
    assert stop_res.valid is False
    assert len(stop_res.rejection_reasons) >= 2


def test_validate_proposal_rejects_bad_params_unavailable_models_and_duplicates() -> None:
    exp1 = _make_experiment("exp_001_lr", requested_params=None, threshold=0.5)
    exp2 = _make_experiment(
        "exp_002_lr_c",
        requested_params={"C": 0.1, "class_weight": "balanced"},
        threshold=0.5,
    )
    exp3 = _make_experiment(
        "exp_003_lr_tuned",
        requested_params={"C": 2.0},
        status=ExperimentStatus.FAILED,
        feasible=False,
        tuned_threshold=0.35,
    )
    ctx = AgentEvidenceContext(
        effective_config=_sample_config(models=["logistic_regression", "random_forest"]),
        dataset_profile=_sample_profile(),
        experiments=[exp1, exp2, exp3],
        remaining_iterations=3,
        remaining_experiment_budget=5,
    )

    # Non-allowlisted param
    non_allowlisted = _valid_proposal(proposed_params={"penalty": "l1"})
    res1 = validate_experiment_proposal(non_allowlisted, ctx)
    assert res1.valid is False
    assert any("not allowlisted" in r for r in res1.rejection_reasons)

    # Out-of-bounds param and wrong type
    oob = _valid_proposal(proposed_params={"C": 500.0})
    assert validate_experiment_proposal(oob, ctx).valid is False

    bad_int = _valid_proposal(
        model_family="random_forest",
        proposed_params={"n_estimators": 100.0},
    )
    assert validate_experiment_proposal(bad_int, ctx).valid is False

    # Unavailable model (supported globally but excluded from execution.models)
    excluded_model = _valid_proposal(
        model_family="hist_gradient_boosting",
        proposed_params={"learning_rate": 0.1},
    )
    res_excl = validate_experiment_proposal(excluded_model, ctx)
    assert res_excl.valid is False
    assert any("not available" in r for r in res_excl.rejection_reasons)

    # Unknown model family
    unknown_model = _valid_proposal(model_family="xgboost", proposed_params={})
    assert validate_experiment_proposal(unknown_model, ctx).valid is False

    # Exact duplicate baseline ({} with default threshold 0.5)
    dup_baseline = _valid_proposal(
        experiment_type="baseline",
        proposed_params={},
        proposed_threshold=None,
    )
    res_dup1 = validate_experiment_proposal(dup_baseline, ctx)
    assert res_dup1.valid is False
    assert any("Duplicate" in r for r in res_dup1.rejection_reasons)

    # Duplicate with flipped key order
    dup_tuned = _valid_proposal(
        proposed_params={"class_weight": "balanced", "C": 0.1},
        proposed_threshold=0.5,
    )
    assert validate_experiment_proposal(dup_tuned, ctx).valid is False

    # Duplicate matching tuned_threshold on failed record + int/float normalization (2 -> 2.0)
    dup_tuned_thresh = _valid_proposal(
        experiment_type="threshold_tune",
        proposed_params={"C": 2},
        proposed_threshold=0.35,
    )
    assert validate_experiment_proposal(dup_tuned_thresh, ctx).valid is False

    # Same params with a NEW threshold must be accepted!
    new_thresh = _valid_proposal(
        experiment_type="threshold_tune",
        proposed_params={"C": 0.1, "class_weight": "balanced"},
        proposed_threshold=0.40,
    )
    assert validate_experiment_proposal(new_thresh, ctx).valid is True


def test_validate_proposal_budget_exhaustion_allows_stop_only() -> None:
    exp1 = _make_experiment("exp_001_lr")
    exhausted_iter = AgentEvidenceContext(
        effective_config=_sample_config(),
        dataset_profile=_sample_profile(),
        experiments=[exp1],
        remaining_iterations=0,
        remaining_experiment_budget=5,
    )
    exhausted_exp = AgentEvidenceContext(
        effective_config=_sample_config(),
        dataset_profile=_sample_profile(),
        experiments=[exp1],
        remaining_iterations=5,
        remaining_experiment_budget=0,
    )

    proposal = _valid_proposal(proposed_params={"C": 0.25})
    assert validate_experiment_proposal(proposal, exhausted_iter).valid is False
    assert validate_experiment_proposal(proposal, exhausted_exp).valid is False

    stop = _valid_proposal(experiment_type="stop", model_family=None, proposed_params={})
    assert validate_experiment_proposal(stop, exhausted_iter).valid is True
    assert validate_experiment_proposal(stop, exhausted_exp).valid is True


def test_interpret_objective_text_churn_and_edge_cases() -> None:
    churn_text = (
        "Build a customer churn classifier. Maximize recall while maintaining "
        "precision >= 75%, p95 inference latency <= 100 ms, and serialized model size <= 100 MB."
    )
    draft = interpret_objective_text(
        churn_text,
        available_columns=["tenure_months", "monthly_charges", "churn"],
    )
    assert draft.objective_metric == "recall"
    assert draft.direction == "maximize"
    assert draft.target_guess == "churn"
    assert draft.requires_owner_confirmation is True
    assert len(draft.constraints) == 3
    assert draft.constraints[0] == {
        "metric": "precision",
        "operator": ">=",
        "threshold": 0.75,
        "evaluation_split": "validation",
        "measurement_profile": None,
    }
    assert draft.constraints[1]["metric"] == "p95_inference_latency_ms"
    assert draft.constraints[1]["threshold"] == 100.0
    assert draft.constraints[1]["evaluation_split"] == "benchmark"
    assert draft.constraints[2]["metric"] == "serialized_model_size_mb"
    assert draft.constraints[2]["threshold"] == 100.0
    assert draft.assumptions
    assert draft.ambiguities

    # Unit conversions and aliases
    draft2 = interpret_objective_text(
        "Minimize p95 latency while keeping pr-auc at least 80%, "
        "cold start <= 0.5 seconds, and model size < 1 GB."
    )
    assert draft2.objective_metric == "p95_inference_latency_ms"
    assert draft2.direction == "minimize"
    metrics_map = {c["metric"]: c["threshold"] for c in draft2.constraints}
    assert metrics_map["pr_auc"] == pytest.approx(0.80)
    assert metrics_map["cold_start_ms"] == pytest.approx(500.0)
    assert metrics_map["serialized_model_size_mb"] == pytest.approx(1024.0)

    # Error cases
    with pytest.raises(ConfigValidationError):
        interpret_objective_text("")
    with pytest.raises(ConfigValidationError):
        interpret_objective_text("   ")
    with pytest.raises(ConfigValidationError):
        interpret_objective_text("Build a great ML classifier for my business.")
    with pytest.raises(ConfigValidationError):
        interpret_objective_text("Maximize magic_custom_score while keeping precision >= 80%.")
