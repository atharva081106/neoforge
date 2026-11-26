"""Integration tests for authoritative SQLite experiment tracking persistence."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path

import pytest

from neuroforge.domain import (
    ArtifactManifest,
    ConstraintEvaluation,
    DatasetFingerprint,
    ErrorRecord,
    EvaluationReport,
    ExperimentRecord,
    ExperimentStatus,
    MetricValue,
    PersistenceError,
    SelectionResult,
    SplitMetadata,
    StateTransition,
    SuiteSummary,
    transition_experiment,
)
from neuroforge.storage import (
    ExperimentIndexEntry,
    SuiteIndexEntry,
    TrackingDatabase,
)


def _sample_fingerprint() -> DatasetFingerprint:
    return DatasetFingerprint(
        file_path="data/synthetic_churn.csv",
        file_size_bytes=4096,
        sha256="a" * 64,
        num_rows=120,
        num_columns=5,
        columns=["age", "tenure", "plan", "active", "churn"],
        dtypes={
            "age": "float64",
            "tenure": "int64",
            "plan": "object",
            "active": "bool",
            "churn": "object",
        },
        warnings=[],
    )


def _sample_report(*, split: str = "validation", f1_value: float | None = 0.72) -> EvaluationReport:
    return EvaluationReport(
        split=split,  # type: ignore[arg-type]
        positive_class="yes",
        threshold=0.5,
        metrics={
            "accuracy": MetricValue(name="accuracy", value=0.85, reason=None),
            "precision": MetricValue(
                name="precision",
                value=None,
                reason="undefined: no positive predictions",
            ),
            "recall": MetricValue(name="recall", value=0.0, reason=None),
            "f1": MetricValue(
                name="f1",
                value=f1_value,
                reason=None if f1_value is not None else "undefined: zero denominator",
            ),
            "roc_auc": MetricValue(name="roc_auc", value=0.81, reason=None),
            "pr_auc": MetricValue(name="pr_auc", value=0.69, reason=None),
        },
        confusion_matrix={"tn": 15, "fp": 0, "fn": 3, "tp": 0},
    )


def _sample_record(
    *,
    suite_id: str,
    experiment_id: str,
    model_family: str = "logistic_regression",
    created_at_utc: str = "2026-11-26T01:00:00+00:00",
) -> ExperimentRecord:
    base = ExperimentRecord(
        experiment_id=experiment_id,
        suite_id=suite_id,
        status=ExperimentStatus.CREATED,
        status_history=[
            StateTransition(
                from_status=None,
                to_status=ExperimentStatus.CREATED,
                timestamp_utc=created_at_utc,
                reason="Created",
            )
        ],
        config_snapshot={
            "schema_version": "1.0",
            "model_family": model_family,
            "run_config": {
                "objective": {"metric": "f1", "direction": "maximize"},
                "execution": {"seed": 42},
            },
            "resolved_params": {"C": 1.0},
        },
        dataset_fingerprint=_sample_fingerprint(),
        split_metadata=SplitMetadata(
            strategy="stratified_random",
            seed=42,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            train_size=84,
            val_size=18,
            test_size=18,
            train_class_counts={"no": 60, "yes": 24},
            val_class_counts={"no": 13, "yes": 5},
            test_class_counts={"no": 13, "yes": 5},
        ),
        environment={"python_version": "3.11.15", "os": "Windows"},
        preprocessing_summary={
            "model_family": model_family,
            "numeric_columns": ["age", "tenure"],
            "categorical_columns": ["plan"],
        },
        logs=["line 1: initialized", "line 2: prepared"],
        tracking_warnings=["mirror disabled"],
    )
    validated = transition_experiment(base, ExperimentStatus.VALIDATED, reason="Validated")
    return transition_experiment(validated, ExperimentStatus.QUEUED, reason="Queued")


def _sample_suite_summary(
    *,
    suite_id: str,
    created_at_utc: str,
    selected_experiment_id: str | None = None,
    selected_model_family: str | None = None,
    final_test_report: EvaluationReport | None = None,
    reason: str = "Pending evaluation.",
) -> SuiteSummary:
    return SuiteSummary(
        suite_id=suite_id,
        created_at_utc=created_at_utc,
        selection=SelectionResult(
            selected_experiment_id=selected_experiment_id,
            selected_model_family=selected_model_family,
            feasible_candidates=[selected_experiment_id] if selected_experiment_id else [],
            rejected_candidates={},
            reason=reason,
        ),
        final_test_report=final_test_report,
    )


def test_idempotent_schema_init_and_pragmas(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "tracking" / "neuroforge.db"
    db = TrackingDatabase(db_path)
    assert db.db_path == db_path
    assert db_path.is_file()

    # Re-initializing on existing database must succeed idempotently.
    db_again = TrackingDatabase(db_path)
    assert db_again.list_suites() == []

    with contextlib.closing(sqlite3.connect(db_path)) as conn, conn:
        journal_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        schema_version = conn.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version';"
        ).fetchone()[0]
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table';"
            ).fetchall()
        }

    assert journal_mode == "wal"
    assert schema_version == "1.0"
    assert {"schema_meta", "suites", "experiments"}.issubset(tables)


def test_lifecycle_upserts_queries_and_full_round_trip(tmp_path: Path) -> None:
    db = TrackingDatabase(tmp_path / "neuroforge.db")
    suite_dir = tmp_path / "runs" / "suite-1"
    exp_dir = suite_dir / "experiments" / "exp_001_logistic_regression"
    failed_dir = suite_dir / "experiments" / "exp_002_random_forest"

    # Foreign key constraint enforced when suite does not exist yet.
    orphan = _sample_record(suite_id="suite-missing", experiment_id="exp_001")
    with pytest.raises(PersistenceError, match="FOREIGN KEY"):
        db.upsert_experiment(orphan, experiment_dir=exp_dir)

    initial_summary = _sample_suite_summary(
        suite_id="suite-1",
        created_at_utc="2026-11-26T01:00:00+00:00",
        reason="Running candidates.",
    )
    db.upsert_suite(
        initial_summary,
        suite_dir=suite_dir,
        dataset_fingerprint=_sample_fingerprint(),
        objective_metric="f1",
        objective_direction="maximize",
        config_snapshot_yaml="schema_version: '1.0'\n",
    )

    # Transition experiment through QUEUED -> RUNNING -> EVALUATED -> SELECTED.
    rec = _sample_record(
        suite_id="suite-1",
        experiment_id="exp_001_logistic_regression",
        model_family="logistic_regression",
    )
    db.upsert_experiment(rec, experiment_dir=exp_dir, primary_metric="f1")
    assert db.list_experiments("suite-1", status=ExperimentStatus.QUEUED)[0].status == (
        ExperimentStatus.QUEUED
    )

    rec = transition_experiment(rec, ExperimentStatus.RUNNING, reason="Training started")
    db.upsert_experiment(rec, experiment_dir=exp_dir, primary_metric="f1")
    assert db.list_experiments("suite-1", status=ExperimentStatus.RUNNING)[0].status == (
        ExperimentStatus.RUNNING
    )

    rec = transition_experiment(rec, ExperimentStatus.COMPLETED, reason="Trained")
    rec.duration_seconds = 0.45
    rec.artifact_manifest = ArtifactManifest(
        artifact_id="art_001",
        experiment_id=rec.experiment_id,
        format="joblib",
        relative_path="model.joblib",
        sha256="c" * 64,
        size_bytes=1280,
        created_at_utc="2026-11-26T01:00:05+00:00",
        python_version="3.11.15",
        package_versions={"scikit-learn": "1.7.0"},
    )
    rec.validation_report = _sample_report(split="validation", f1_value=0.72)
    rec.constraint_results = [
        ConstraintEvaluation(
            metric="accuracy",
            operator=">=",
            threshold=0.75,
            observed_value=0.85,
            passed=True,
        )
    ]
    rec.feasible = True
    rec = transition_experiment(rec, ExperimentStatus.EVALUATED, reason="Evaluated")
    db.upsert_experiment(rec, experiment_dir=exp_dir, primary_metric="f1")

    evaluated = db.list_experiments("suite-1", status=ExperimentStatus.EVALUATED)
    assert len(evaluated) == 1
    assert isinstance(evaluated[0], ExperimentIndexEntry)
    assert evaluated[0].primary_metric_name == "f1"
    assert evaluated[0].primary_metric_value == pytest.approx(0.72)
    assert evaluated[0].feasible is True
    assert evaluated[0].artifact_sha256 == "c" * 64

    rec = transition_experiment(rec, ExperimentStatus.SELECTED, reason="Highest validation f1")
    db.upsert_experiment(rec, experiment_dir=exp_dir, primary_metric="f1")

    # Also retain a FAILED experiment with an undefined primary metric test case.
    failed = _sample_record(
        suite_id="suite-1",
        experiment_id="exp_002_random_forest",
        model_family="random_forest",
    )
    failed = transition_experiment(failed, ExperimentStatus.RUNNING, reason="Started")
    failed = transition_experiment(failed, ExperimentStatus.FAILED, reason="Training error")
    failed.error = ErrorRecord(
        error_type="TrainingError",
        message="Simulated fit error",
        traceback_summary="tb line",
    )
    failed.duration_seconds = 0.02
    db.upsert_experiment(failed, experiment_dir=failed_dir, primary_metric="precision")

    # Updating suite summary via upsert_suite must update suite row WITHOUT deleting experiments.
    final_summary = _sample_suite_summary(
        suite_id="suite-1",
        created_at_utc="2026-11-26T01:00:00+00:00",
        selected_experiment_id="exp_001_logistic_regression",
        selected_model_family="logistic_regression",
        final_test_report=_sample_report(split="test", f1_value=None),
        reason="Selected winner.",
    )
    db.upsert_suite(
        final_summary,
        suite_dir=suite_dir,
        dataset_fingerprint=_sample_fingerprint(),
        objective_metric="f1",
        objective_direction="maximize",
        config_snapshot_yaml="schema_version: '1.0'\n",
    )

    suite_entry = db.get_suite("suite-1")
    assert isinstance(suite_entry, SuiteIndexEntry)
    assert suite_entry.suite_dir == suite_dir
    assert suite_entry.selected_experiment_id == "exp_001_logistic_regression"
    assert suite_entry.selected_model_family == "logistic_regression"
    assert suite_entry.test_primary_metric is None  # Null metric stays None, never 0.0.
    assert suite_entry.experiment_count == 2

    assert db.reconstruct_suite_summary("suite-1") == final_summary
    assert db.get_experiment("suite-1", "exp_001_logistic_regression") == rec
    assert db.get_experiment("suite-1", "exp_002_random_forest") == failed


def test_list_suites_ordering_filtering_and_missing_queries(tmp_path: Path) -> None:
    db = TrackingDatabase(tmp_path / "neuroforge.db")
    fp = _sample_fingerprint()

    for idx, ts in enumerate(
        (
            "2026-11-26T01:00:00+00:00",
            "2026-11-26T03:00:00+00:00",
            "2026-11-26T02:00:00+00:00",
        ),
        start=1,
    ):
        suite_id = f"suite-{idx}"
        suite_dir = tmp_path / "runs" / suite_id
        summary = _sample_suite_summary(
            suite_id=suite_id,
            created_at_utc=ts,
            selected_experiment_id="exp_001",
            selected_model_family="logistic_regression",
            final_test_report=_sample_report(split="test", f1_value=0.6 + 0.05 * idx),
            reason="Done",
        )
        db.upsert_suite(
            summary,
            suite_dir=suite_dir,
            dataset_fingerprint=fp,
            objective_metric="f1",
            objective_direction="maximize",
            config_snapshot_yaml="schema_version: '1.0'\n",
        )

        # Identical experiment_id across suites must remain isolated per suite_id.
        rec = _sample_record(suite_id=suite_id, experiment_id="exp_001", created_at_utc=ts)
        rec = transition_experiment(rec, ExperimentStatus.RUNNING)
        if idx == 2:
            rec = transition_experiment(rec, ExperimentStatus.FAILED, reason="Boom")
            rec.error = ErrorRecord(error_type="TrainingError", message="Boom")
        else:
            rec = transition_experiment(rec, ExperimentStatus.COMPLETED)
            rec.validation_report = _sample_report(
                split="validation",
                f1_value=None if idx == 3 else 0.8,
            )
            rec.feasible = idx == 1
            rec = transition_experiment(rec, ExperimentStatus.EVALUATED)
            target_status = ExperimentStatus.SELECTED if idx == 1 else ExperimentStatus.REJECTED
            rec = transition_experiment(rec, target_status)
        db.upsert_experiment(
            rec,
            experiment_dir=suite_dir / "experiments" / "exp_001",
            primary_metric="recall" if idx == 1 else "precision",
        )

    suites = db.list_suites(limit=2)
    assert [entry.suite_id for entry in suites] == ["suite-2", "suite-3"]
    assert suites[0].test_primary_metric == pytest.approx(0.70)

    all_suites = db.list_suites()
    assert [entry.suite_id for entry in all_suites] == ["suite-2", "suite-3", "suite-1"]

    # recall=0.0 must be preserved as 0.0, whereas undefined precision must stay None.
    suite1_exps = db.list_experiments("suite-1")
    assert len(suite1_exps) == 1
    assert suite1_exps[0].primary_metric_value == 0.0

    suite3_exps = db.list_experiments("suite-3")
    assert len(suite3_exps) == 1
    assert suite3_exps[0].primary_metric_value is None

    failed_only = db.list_experiments(status=ExperimentStatus.FAILED)
    assert [(e.suite_id, e.experiment_id) for e in failed_only] == [("suite-2", "exp_001")]

    selected_in_s1 = db.list_experiments("suite-1", status=ExperimentStatus.SELECTED)
    assert len(selected_in_s1) == 1
    assert db.list_experiments("suite-2", status=ExperimentStatus.SELECTED) == []
    assert db.list_experiments("unknown-suite") == []

    assert db.get_suite("unknown-suite") is None
    assert db.reconstruct_suite_summary("unknown-suite") is None
    assert db.get_experiment("suite-1", "missing-exp") is None


def test_corrupted_db_bad_paths_and_corrupted_json_raise_persistence_error(
    tmp_path: Path,
) -> None:
    # Corrupted non-SQLite file.
    corrupt_file = tmp_path / "corrupt.db"
    corrupt_file.write_bytes(b"not a valid sqlite database file at all")
    with pytest.raises(PersistenceError, match="SQLite persistence error"):
        TrackingDatabase(corrupt_file)

    # Directory passed as db_path.
    dir_as_db = tmp_path / "dir_not_file"
    dir_as_db.mkdir()
    with pytest.raises(PersistenceError, match="SQLite persistence error"):
        TrackingDatabase(dir_as_db)

    # Regular file blocking parent directory creation.
    blocker = tmp_path / "file_blocker"
    blocker.write_text("occupied", encoding="utf-8")
    with pytest.raises(PersistenceError, match="SQLite persistence error"):
        TrackingDatabase(blocker / "neuroforge.db")

    # Corrupted JSON / incompatible schema version inside valid SQLite database.
    valid_db_path = tmp_path / "valid.db"
    db = TrackingDatabase(valid_db_path)
    summary = _sample_suite_summary(
        suite_id="suite-corrupt",
        created_at_utc="2026-11-26T01:00:00+00:00",
    )
    db.upsert_suite(
        summary,
        suite_dir=tmp_path / "runs" / "suite-corrupt",
        dataset_fingerprint=_sample_fingerprint(),
        objective_metric="f1",
        objective_direction="maximize",
        config_snapshot_yaml="schema_version: '1.0'\n",
    )
    rec = _sample_record(suite_id="suite-corrupt", experiment_id="exp_001")
    db.upsert_experiment(
        rec,
        experiment_dir=tmp_path / "runs" / "suite-corrupt" / "experiments" / "exp_001",
    )

    with contextlib.closing(sqlite3.connect(valid_db_path)) as conn, conn:
        conn.execute(
            "UPDATE suites SET summary_json = '{bad json' WHERE suite_id = 'suite-corrupt';"
        )
        conn.execute(
            'UPDATE experiments SET record_json = \'{"schema_version": "9.9"}\' '
            "WHERE suite_id = 'suite-corrupt' AND experiment_id = 'exp_001';"
        )

    with pytest.raises(PersistenceError, match="SuiteSummary"):
        db.reconstruct_suite_summary("suite-corrupt")
    with pytest.raises(PersistenceError, match="ExperimentRecord"):
        db.get_experiment("suite-corrupt", "exp_001")

    with contextlib.closing(sqlite3.connect(valid_db_path)) as conn, conn:
        conn.execute("UPDATE experiments SET status = 'BOGUS' WHERE suite_id = 'suite-corrupt';")
    with pytest.raises(PersistenceError, match="Invalid ExperimentStatus"):
        db.list_experiments("suite-corrupt")

    with contextlib.closing(sqlite3.connect(valid_db_path)) as conn, conn:
        conn.execute("UPDATE schema_meta SET value = '2.0' WHERE key = 'schema_version';")
    with pytest.raises(PersistenceError, match="Incompatible tracking DB schema_version"):
        TrackingDatabase(valid_db_path)

    with pytest.raises(PersistenceError, match="positive integer"):
        db.list_suites(limit=0)
