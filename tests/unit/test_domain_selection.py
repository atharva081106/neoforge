"""Unit tests for deterministic constraint evaluation and candidate selection."""

import pytest

from neuroforge.domain import (
    SELECTION_POLICY,
    ConstraintSpec,
    DatasetFingerprint,
    ErrorRecord,
    EvaluationReport,
    ExperimentRecord,
    ExperimentStatus,
    MetricValue,
    ObjectiveConfig,
    SplitMetadata,
    evaluate_constraints,
    select_candidate,
)


def _make_report(
    *,
    split: str = "validation",
    accuracy: float | None = 0.85,
    precision: float | None = 0.80,
    recall: float | None = 0.75,
    f1: float | None = 0.77,
    roc_auc: float | None = 0.88,
    pr_auc: float | None = 0.84,
) -> EvaluationReport:
    raw = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }
    metrics = {
        name: MetricValue(
            name=name,
            value=val,
            reason=None if val is not None else f"undefined: {name}",
        )
        for name, val in raw.items()
    }
    return EvaluationReport(
        split=split,  # type: ignore[arg-type]
        positive_class="yes",
        threshold=0.5,
        metrics=metrics,
        confusion_matrix={"tn": 10, "fp": 2, "fn": 3, "tp": 9},
    )


def _make_record(
    exp_id: str,
    *,
    model_family: str = "logistic_regression",
    status: ExperimentStatus = ExperimentStatus.EVALUATED,
    report: EvaluationReport | None = None,
    error: ErrorRecord | None = None,
) -> ExperimentRecord:
    return ExperimentRecord(
        experiment_id=exp_id,
        suite_id="suite-1",
        status=status,
        config_snapshot={"model_family": model_family},
        dataset_fingerprint=DatasetFingerprint(
            file_path="data/churn.csv",
            file_size_bytes=500,
            sha256="c" * 64,
            num_rows=50,
            num_columns=4,
            columns=["a", "b", "c", "churn"],
            dtypes={"a": "float64", "churn": "object"},
        ),
        split_metadata=SplitMetadata(
            strategy="stratified_random",
            seed=42,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            train_size=35,
            val_size=8,
            test_size=7,
            train_class_counts={"no": 25, "yes": 10},
            val_class_counts={"no": 6, "yes": 2},
            test_class_counts={"no": 5, "yes": 2},
        ),
        validation_report=report,
        error=error,
    )


@pytest.mark.parametrize(
    ("operator", "threshold", "observed", "expected"),
    [
        (">=", 0.75, 0.75, True),
        (">=", 0.75, 0.7499, False),
        (">", 0.75, 0.75, False),
        (">", 0.75, 0.7501, True),
        ("<=", 0.25, 0.25, True),
        ("<=", 0.25, 0.2501, False),
        ("<", 0.25, 0.25, False),
        ("<", 0.25, 0.2499, True),
    ],
)
def test_evaluate_constraints_operators_and_boundaries(
    operator: str,
    threshold: float,
    observed: float,
    expected: bool,
) -> None:
    report = _make_report(precision=observed)
    spec = ConstraintSpec(
        metric="precision",
        operator=operator,  # type: ignore[arg-type]
        threshold=threshold,
    )
    res = evaluate_constraints(report, [spec])
    assert len(res) == 1
    assert res[0].passed is expected
    assert res[0].observed_value == observed
    if expected:
        assert res[0].reason is None
    else:
        assert res[0].reason is not None


def test_evaluate_constraints_null_or_missing_metric_fails() -> None:
    report = _make_report(precision=None)
    constraints = [
        ConstraintSpec(metric="precision", operator=">=", threshold=0.5),
    ]
    res = evaluate_constraints(report, constraints)
    assert res[0].passed is False
    assert res[0].observed_value is None
    assert "undefined" in (res[0].reason or "").lower()

    # Missing metric key in report also fails cleanly
    report_no_f1 = EvaluationReport(
        split="validation",
        positive_class="yes",
        threshold=0.5,
        metrics={"accuracy": MetricValue(name="accuracy", value=0.9)},
        confusion_matrix={"tn": 9, "fp": 0, "fn": 1, "tp": 0},
    )
    res_missing = evaluate_constraints(
        report_no_f1,
        [ConstraintSpec(metric="f1", operator=">=", threshold=0.5)],
    )
    assert res_missing[0].passed is False
    assert res_missing[0].observed_value is None

    # Guard against evaluating validation constraints on test report
    test_report = _make_report(split="test", precision=0.9)
    with pytest.raises(ValueError):
        evaluate_constraints(test_report, constraints)


def test_select_candidate_filters_infeasible_and_non_evaluated() -> None:
    objective = ObjectiveConfig(
        metric="recall",
        direction="maximize",
        constraints=[ConstraintSpec(metric="precision", operator=">=", threshold=0.75)],
    )
    records = [
        _make_record(
            "exp-failed",
            model_family="logistic_regression",
            status=ExperimentStatus.FAILED,
            error=ErrorRecord(error_type="TrainingError", message="solver failed"),
        ),
        _make_record(
            "exp-no-report",
            model_family="random_forest",
            status=ExperimentStatus.EVALUATED,
            report=None,
        ),
        _make_record(
            "exp-infeasible",
            model_family="hist_gradient_boosting",
            report=_make_report(recall=0.99, precision=0.60),
        ),
        _make_record(
            "exp-feasible",
            model_family="random_forest",
            report=_make_report(recall=0.72, precision=0.80),
        ),
    ]
    result = select_candidate(records, objective)
    assert result.policy == SELECTION_POLICY
    assert result.selected_experiment_id == "exp-feasible"
    assert result.selected_model_family == "random_forest"
    assert result.feasible_candidates == ["exp-feasible"]
    assert set(result.rejected_candidates.keys()) == {
        "exp-failed",
        "exp-no-report",
        "exp-infeasible",
    }
    assert "TrainingError" in result.rejected_candidates["exp-failed"]
    assert "precision" in result.rejected_candidates["exp-infeasible"]


def test_select_candidate_rejects_undefined_primary_metric_and_test_split_report() -> None:
    objective = ObjectiveConfig(metric="f1", direction="maximize")
    records = [
        _make_record(
            "exp-null-primary",
            model_family="logistic_regression",
            report=_make_report(f1=None),
        ),
        _make_record(
            "exp-wrong-split",
            model_family="random_forest",
            report=_make_report(split="test", f1=0.95),
        ),
        _make_record(
            "exp-valid",
            model_family="hist_gradient_boosting",
            report=_make_report(f1=0.70),
        ),
    ]
    result = select_candidate(records, objective)
    assert result.selected_experiment_id == "exp-valid"
    assert result.feasible_candidates == ["exp-valid"]
    assert "exp-null-primary" in result.rejected_candidates
    assert "exp-wrong-split" in result.rejected_candidates


def test_select_candidate_minimize_direction() -> None:
    objective = ObjectiveConfig(metric="accuracy", direction="minimize")
    records = [
        _make_record("exp-high", model_family="random_forest", report=_make_report(accuracy=0.90)),
        _make_record(
            "exp-low",
            model_family="logistic_regression",
            report=_make_report(accuracy=0.60),
        ),
    ]
    result = select_candidate(records, objective)
    assert result.selected_experiment_id == "exp-low"
    assert result.feasible_candidates == ["exp-low", "exp-high"]


def test_select_candidate_tiebreakers_pr_auc_and_alphabetical_family() -> None:
    objective = ObjectiveConfig(metric="recall", direction="maximize")

    # Tie on recall (0.80); higher pr_auc wins over lower or None pr_auc
    r_none_pr = _make_record(
        "exp-a",
        model_family="hist_gradient_boosting",
        report=_make_report(recall=0.80, pr_auc=None),
    )
    r_low_pr = _make_record(
        "exp-b",
        model_family="logistic_regression",
        report=_make_report(recall=0.80, pr_auc=0.75),
    )
    r_high_pr = _make_record(
        "exp-c",
        model_family="random_forest",
        report=_make_report(recall=0.80, pr_auc=0.90),
    )
    res1 = select_candidate([r_none_pr, r_low_pr, r_high_pr], objective)
    assert res1.selected_experiment_id == "exp-c"
    assert res1.feasible_candidates == ["exp-c", "exp-b", "exp-a"]

    # Tie on recall AND pr_auc -> alphabetical model_family ascending wins
    r_rf = _make_record(
        "exp-1",
        model_family="random_forest",
        report=_make_report(recall=0.80, pr_auc=0.85),
    )
    r_lr = _make_record(
        "exp-2",
        model_family="logistic_regression",
        report=_make_report(recall=0.80, pr_auc=0.85),
    )
    r_hgb = _make_record(
        "exp-3",
        model_family="hist_gradient_boosting",
        report=_make_report(recall=0.80, pr_auc=0.85),
    )
    res2 = select_candidate([r_rf, r_lr, r_hgb], objective)
    assert res2.selected_experiment_id == "exp-3"
    assert res2.selected_model_family == "hist_gradient_boosting"
    assert res2.feasible_candidates == ["exp-3", "exp-2", "exp-1"]


def test_select_candidate_no_feasible_candidate_never_relaxes_constraints() -> None:
    objective = ObjectiveConfig(
        metric="recall",
        direction="maximize",
        constraints=[ConstraintSpec(metric="precision", operator=">=", threshold=0.95)],
    )
    records = [
        _make_record(
            "exp-1",
            model_family="logistic_regression",
            report=_make_report(recall=0.90, precision=0.80),
        ),
        _make_record(
            "exp-2",
            model_family="random_forest",
            report=_make_report(recall=0.85, precision=None),
        ),
    ]
    result = select_candidate(records, objective)
    assert result.selected_experiment_id is None
    assert result.selected_model_family is None
    assert result.feasible_candidates == []
    assert set(result.rejected_candidates.keys()) == {"exp-1", "exp-2"}
    assert "never relaxed" in result.reason.lower()
    assert "exp-1" in result.reason
    assert "exp-2" in result.reason


def test_select_candidate_empty_and_duplicate_ids() -> None:
    objective = ObjectiveConfig(metric="accuracy", direction="maximize")
    empty_res = select_candidate([], objective)
    assert empty_res.selected_experiment_id is None
    assert empty_res.feasible_candidates == []

    dup = [
        _make_record("exp-dup", report=_make_report()),
        _make_record("exp-dup", report=_make_report()),
    ]
    with pytest.raises(ValueError):
        select_candidate(dup, objective)
