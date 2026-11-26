"""Unit tests for experiment lifecycle transitions and persistent domain schemas."""

from datetime import datetime

import pytest
from pydantic import ValidationError

from neuroforge.domain import (
    ALLOWED_TRANSITIONS,
    ArtifactManifest,
    ConstraintEvaluation,
    DatasetFingerprint,
    ErrorRecord,
    EvaluationReport,
    ExperimentRecord,
    ExperimentStatus,
    InvalidStateTransitionError,
    MetricValue,
    SelectionResult,
    SplitMetadata,
    SuiteSummary,
    transition_experiment,
)


def _sample_record(status: ExperimentStatus = ExperimentStatus.CREATED) -> ExperimentRecord:
    return ExperimentRecord(
        experiment_id="exp-001",
        suite_id="suite-001",
        status=status,
        config_snapshot={"model_family": "logistic_regression", "seed": 42},
        dataset_fingerprint=DatasetFingerprint(
            file_path="data/churn.csv",
            file_size_bytes=1024,
            sha256="a" * 64,
            num_rows=100,
            num_columns=5,
            columns=["f1", "f2", "f3", "f4", "churn"],
            dtypes={"f1": "float64", "churn": "object"},
            warnings=[],
        ),
        split_metadata=SplitMetadata(
            strategy="stratified_random",
            seed=42,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            train_size=70,
            val_size=15,
            test_size=15,
            train_class_counts={"no": 50, "yes": 20},
            val_class_counts={"no": 11, "yes": 4},
            test_class_counts={"no": 11, "yes": 4},
        ),
        environment={"python_version": "3.11.15"},
    )


def test_allowed_transitions_covers_all_statuses_and_terminal_states() -> None:
    assert set(ALLOWED_TRANSITIONS.keys()) == set(ExperimentStatus)
    terminal_states = {
        ExperimentStatus.SELECTED,
        ExperimentStatus.REJECTED,
        ExperimentStatus.FAILED,
        ExperimentStatus.CANCELLED,
        ExperimentStatus.TIMEOUT,
    }
    for terminal in terminal_states:
        assert ALLOWED_TRANSITIONS[terminal] == frozenset()


def test_happy_path_transitions_and_input_immutability() -> None:
    initial = _sample_record()
    assert initial.model_family == "logistic_regression"

    r1 = transition_experiment(initial, ExperimentStatus.VALIDATED, reason="Config and data valid")
    assert initial.status == ExperimentStatus.CREATED
    assert initial.status_history == []
    assert r1.status == ExperimentStatus.VALIDATED
    assert len(r1.status_history) == 1
    assert r1.status_history[0].from_status == ExperimentStatus.CREATED
    assert r1.status_history[0].to_status == ExperimentStatus.VALIDATED
    assert r1.status_history[0].reason == "Config and data valid"
    parsed_ts = datetime.fromisoformat(r1.status_history[0].timestamp_utc)
    assert parsed_ts.tzinfo is not None

    r2 = transition_experiment(r1, ExperimentStatus.QUEUED)
    r3 = transition_experiment(r2, ExperimentStatus.RUNNING)
    r4 = transition_experiment(r3, ExperimentStatus.COMPLETED)
    r5 = transition_experiment(r4, ExperimentStatus.EVALUATED)
    r6 = transition_experiment(r5, ExperimentStatus.SELECTED, reason="Best feasible candidate")
    assert r6.status == ExperimentStatus.SELECTED
    assert len(r6.status_history) == 6
    assert len(r1.status_history) == 1  # Prior snapshots remained untouched

    rejected = transition_experiment(r5, ExperimentStatus.REJECTED, reason="Outranked")
    assert rejected.status == ExperimentStatus.REJECTED


@pytest.mark.parametrize(
    "start_status",
    [
        ExperimentStatus.CREATED,
        ExperimentStatus.VALIDATED,
        ExperimentStatus.QUEUED,
        ExperimentStatus.RUNNING,
        ExperimentStatus.COMPLETED,
    ],
)
def test_failure_transitions_allowed_from_pre_evaluated_states(
    start_status: ExperimentStatus,
) -> None:
    rec = _sample_record(status=start_status)
    failed = transition_experiment(rec, ExperimentStatus.FAILED, reason="Boom")
    assert failed.status == ExperimentStatus.FAILED


@pytest.mark.parametrize("start_status", [ExperimentStatus.QUEUED, ExperimentStatus.RUNNING])
@pytest.mark.parametrize("target_status", [ExperimentStatus.CANCELLED, ExperimentStatus.TIMEOUT])
def test_cancelled_and_timeout_allowed_from_queued_and_running(
    start_status: ExperimentStatus,
    target_status: ExperimentStatus,
) -> None:
    rec = _sample_record(status=start_status)
    nxt = transition_experiment(rec, target_status)
    assert nxt.status == target_status


@pytest.mark.parametrize(
    ("from_status", "to_status"),
    [
        (ExperimentStatus.CREATED, ExperimentStatus.RUNNING),
        (ExperimentStatus.CREATED, ExperimentStatus.EVALUATED),
        (ExperimentStatus.CREATED, ExperimentStatus.CANCELLED),
        (ExperimentStatus.VALIDATED, ExperimentStatus.TIMEOUT),
        (ExperimentStatus.COMPLETED, ExperimentStatus.SELECTED),
        (ExperimentStatus.EVALUATED, ExperimentStatus.FAILED),
        (ExperimentStatus.SELECTED, ExperimentStatus.REJECTED),
        (ExperimentStatus.REJECTED, ExperimentStatus.SELECTED),
        (ExperimentStatus.FAILED, ExperimentStatus.CREATED),
        (ExperimentStatus.CANCELLED, ExperimentStatus.QUEUED),
        (ExperimentStatus.TIMEOUT, ExperimentStatus.RUNNING),
    ],
)
def test_invalid_transitions_raise_error(
    from_status: ExperimentStatus,
    to_status: ExperimentStatus,
) -> None:
    rec = _sample_record(status=from_status)
    with pytest.raises(InvalidStateTransitionError):
        transition_experiment(rec, to_status)


def test_schema_invariants_and_json_roundtrip() -> None:
    with pytest.raises(ValidationError):
        MetricValue(name="precision", value=None, reason=None)
    with pytest.raises(ValidationError):
        MetricValue(name="precision", value=None, reason="   ")
    with pytest.raises(ValidationError):
        MetricValue(name="accuracy", value=float("nan"))

    with pytest.raises(ValidationError):
        ConstraintEvaluation(
            metric="precision",
            operator=">=",
            threshold=0.7,
            observed_value=None,
            passed=True,
        )

    with pytest.raises(ValidationError):
        EvaluationReport(
            split="validation",
            positive_class="yes",
            threshold=0.5,
            metrics={},
            confusion_matrix={"tn": 1, "fp": 0, "fn": 0},  # Missing tp
        )

    report = EvaluationReport(
        split="validation",
        positive_class="yes",
        threshold=0.5,
        metrics={
            "accuracy": MetricValue(name="accuracy", value=0.8),
            "precision": MetricValue(
                name="precision", value=None, reason="undefined: no positive predictions"
            ),
        },
        confusion_matrix={"tn": 8, "fp": 0, "fn": 2, "tp": 0},
    )
    rec = _sample_record(status=ExperimentStatus.EVALUATED).model_copy(
        update={
            "validation_report": report,
            "error": ErrorRecord(error_type="None", message="ok"),
            "artifact_manifest": ArtifactManifest(
                artifact_id="art-1",
                experiment_id="exp-001",
                relative_path="experiments/exp-001/model.joblib",
                sha256="b" * 64,
                size_bytes=512,
                created_at_utc="2026-11-26T00:00:00+00:00",
                python_version="3.11.15",
                package_versions={"scikit-learn": "1.7.2"},
            ),
        }
    )
    json_blob = rec.model_dump_json()
    restored = ExperimentRecord.model_validate_json(json_blob)
    assert restored.validation_report is not None
    assert restored.validation_report.metrics["precision"].value is None
    assert restored.schema_version == "1.0"

    # SuiteSummary D-017 invariant: no test report when no candidate selected
    no_sel = SelectionResult(
        selected_experiment_id=None,
        selected_model_family=None,
        feasible_candidates=[],
        rejected_candidates={"exp-001": "Failed precision"},
        reason="No feasible candidate",
    )
    test_rep = EvaluationReport(
        split="test",
        positive_class="yes",
        threshold=0.5,
        metrics={"accuracy": MetricValue(name="accuracy", value=0.9)},
        confusion_matrix={"tn": 5, "fp": 0, "fn": 1, "tp": 4},
    )
    with pytest.raises(ValidationError):
        SuiteSummary(
            suite_id="suite-1",
            created_at_utc="2026-11-26T00:00:00+00:00",
            selection=no_sel,
            final_test_report=test_rep,
        )

    sel_ok = SelectionResult(
        selected_experiment_id="exp-001",
        selected_model_family="logistic_regression",
        feasible_candidates=["exp-001"],
        rejected_candidates={},
        reason="Selected exp-001",
    )
    with pytest.raises(ValidationError):
        SuiteSummary(
            suite_id="suite-1",
            created_at_utc="2026-11-26T00:00:00+00:00",
            selection=sel_ok,
            final_test_report=report,  # Wrong split="validation"
        )

    summary = SuiteSummary(
        suite_id="suite-1",
        created_at_utc="2026-11-26T00:00:00+00:00",
        selection=sel_ok,
        final_test_report=test_rep,
    )
    assert SuiteSummary.model_validate_json(summary.model_dump_json()) == summary
