"""Authoritative local SQLite experiment tracking index (D-022)."""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from neuroforge.domain.errors import PersistenceError
from neuroforge.domain.experiment import (
    DatasetFingerprint,
    ExperimentRecord,
    ExperimentStatus,
    SuiteSummary,
)

TRACKING_DB_SCHEMA_VERSION: Final[str] = "1.0"
_SQLITE_TIMEOUT_SECONDS: Final[float] = 10.0

_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS suites (
    suite_id TEXT PRIMARY KEY,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    suite_dir TEXT NOT NULL,
    dataset_path TEXT NOT NULL,
    dataset_sha256 TEXT NOT NULL,
    dataset_num_rows INTEGER NOT NULL,
    dataset_num_columns INTEGER NOT NULL,
    objective_metric TEXT NOT NULL,
    objective_direction TEXT NOT NULL,
    selected_experiment_id TEXT,
    selected_model_family TEXT,
    selection_policy TEXT NOT NULL,
    selection_reason TEXT NOT NULL,
    test_primary_metric REAL,
    config_snapshot_yaml TEXT NOT NULL,
    summary_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_suites_created_at
    ON suites (created_at_utc DESC, suite_id DESC);

CREATE TABLE IF NOT EXISTS experiments (
    suite_id TEXT NOT NULL,
    experiment_id TEXT NOT NULL,
    status TEXT NOT NULL,
    model_family TEXT,
    feasible INTEGER,
    primary_metric_name TEXT,
    primary_metric_value REAL,
    duration_seconds REAL,
    artifact_sha256 TEXT,
    error_type TEXT,
    error_message TEXT,
    experiment_dir TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    record_json TEXT NOT NULL,
    PRIMARY KEY (suite_id, experiment_id),
    FOREIGN KEY (suite_id) REFERENCES suites(suite_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_experiments_suite_status
    ON experiments (suite_id, status);

CREATE INDEX IF NOT EXISTS idx_experiments_status
    ON experiments (status);
"""


@dataclass(frozen=True)
class SuiteIndexEntry:
    """Concise indexed suite summary for CLI history and show queries."""

    suite_id: str
    created_at_utc: str
    suite_dir: Path
    dataset_path: str
    dataset_sha256: str
    dataset_num_rows: int
    dataset_num_columns: int
    objective_metric: str
    objective_direction: str
    selected_experiment_id: str | None
    selected_model_family: str | None
    selection_policy: str
    selection_reason: str
    test_primary_metric: float | None
    experiment_count: int


@dataclass(frozen=True)
class ExperimentIndexEntry:
    """Concise indexed experiment summary for querying suite candidates and failures."""

    suite_id: str
    experiment_id: str
    status: ExperimentStatus
    model_family: str | None
    feasible: bool | None
    primary_metric_name: str | None
    primary_metric_value: float | None
    duration_seconds: float | None
    artifact_sha256: str | None
    error_type: str | None
    error_message: str | None
    experiment_dir: Path
    created_at_utc: str
    updated_at_utc: str


def _require_non_empty_text(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PersistenceError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _extract_test_primary_metric(summary: SuiteSummary, objective_metric: str) -> float | None:
    report = summary.final_test_report
    if report is None:
        return None
    metric = report.metrics.get(objective_metric)
    return metric.value if metric is not None else None


def _resolve_experiment_primary_metric(
    record: ExperimentRecord,
    primary_metric: str | None,
) -> tuple[str | None, float | None]:
    metric_name = primary_metric.strip() if isinstance(primary_metric, str) else None
    if metric_name == "":
        raise PersistenceError("primary_metric must not be blank when provided.")

    if metric_name is None:
        run_config = record.config_snapshot.get("run_config")
        if isinstance(run_config, Mapping):
            objective = run_config.get("objective")
            if isinstance(objective, Mapping):
                raw_metric = objective.get("metric")
                if isinstance(raw_metric, str) and raw_metric.strip():
                    metric_name = raw_metric.strip()

    if metric_name is None or record.validation_report is None:
        return metric_name, None

    metric_val = record.validation_report.metrics.get(metric_name)
    return metric_name, (metric_val.value if metric_val is not None else None)


def _row_to_suite_entry(row: sqlite3.Row) -> SuiteIndexEntry:
    return SuiteIndexEntry(
        suite_id=str(row["suite_id"]),
        created_at_utc=str(row["created_at_utc"]),
        suite_dir=Path(str(row["suite_dir"])),
        dataset_path=str(row["dataset_path"]),
        dataset_sha256=str(row["dataset_sha256"]),
        dataset_num_rows=int(row["dataset_num_rows"]),
        dataset_num_columns=int(row["dataset_num_columns"]),
        objective_metric=str(row["objective_metric"]),
        objective_direction=str(row["objective_direction"]),
        selected_experiment_id=(
            str(row["selected_experiment_id"])
            if row["selected_experiment_id"] is not None
            else None
        ),
        selected_model_family=(
            str(row["selected_model_family"]) if row["selected_model_family"] is not None else None
        ),
        selection_policy=str(row["selection_policy"]),
        selection_reason=str(row["selection_reason"]),
        test_primary_metric=(
            float(row["test_primary_metric"]) if row["test_primary_metric"] is not None else None
        ),
        experiment_count=int(row["experiment_count"]),
    )


def _row_to_experiment_entry(row: sqlite3.Row) -> ExperimentIndexEntry:
    raw_status = str(row["status"])
    try:
        status = ExperimentStatus(raw_status)
    except ValueError as exc:
        raise PersistenceError(
            f"Invalid ExperimentStatus '{raw_status}' stored in database for "
            f"'{row['suite_id']}/{row['experiment_id']}'."
        ) from exc

    raw_feasible = row["feasible"]
    feasible = None if raw_feasible is None else bool(raw_feasible)

    return ExperimentIndexEntry(
        suite_id=str(row["suite_id"]),
        experiment_id=str(row["experiment_id"]),
        status=status,
        model_family=str(row["model_family"]) if row["model_family"] is not None else None,
        feasible=feasible,
        primary_metric_name=(
            str(row["primary_metric_name"]) if row["primary_metric_name"] is not None else None
        ),
        primary_metric_value=(
            float(row["primary_metric_value"]) if row["primary_metric_value"] is not None else None
        ),
        duration_seconds=(
            float(row["duration_seconds"]) if row["duration_seconds"] is not None else None
        ),
        artifact_sha256=(
            str(row["artifact_sha256"]) if row["artifact_sha256"] is not None else None
        ),
        error_type=str(row["error_type"]) if row["error_type"] is not None else None,
        error_message=str(row["error_message"]) if row["error_message"] is not None else None,
        experiment_dir=Path(str(row["experiment_dir"])),
        created_at_utc=str(row["created_at_utc"]),
        updated_at_utc=str(row["updated_at_utc"]),
    )


class TrackingDatabase:
    """SQLite-backed relational index for NeuroForge suites and experiment records."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._initialize_schema()

    @property
    def db_path(self) -> Path:
        """Return the configured SQLite database file path."""
        return self._db_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a configured SQLite connection, manage transaction, and close cleanly."""
        conn: sqlite3.Connection | None = None
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self._db_path, timeout=_SQLITE_TIMEOUT_SECONDS)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            with conn:
                yield conn
        except PersistenceError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise PersistenceError(
                f"SQLite persistence error for '{self._db_path}': {exc}"
            ) from exc
        finally:
            if conn is not None:
                with contextlib.suppress(sqlite3.Error):
                    conn.close()

    def _initialize_schema(self) -> None:
        """Idempotently initialize tracking tables, indexes, and schema_meta version."""
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            conn.execute(
                """
                INSERT INTO schema_meta (key, value)
                VALUES (?, ?)
                ON CONFLICT(key) DO NOTHING;
                """,
                ("schema_version", TRACKING_DB_SCHEMA_VERSION),
            )
            row = conn.execute(
                "SELECT value FROM schema_meta WHERE key = ?;",
                ("schema_version",),
            ).fetchone()
            stored_version = str(row["value"]) if row is not None else None
            if stored_version != TRACKING_DB_SCHEMA_VERSION:
                raise PersistenceError(
                    f"Incompatible tracking DB schema_version '{stored_version}' in "
                    f"'{self._db_path}'; expected '{TRACKING_DB_SCHEMA_VERSION}'."
                )

    def upsert_suite(
        self,
        summary: SuiteSummary,
        *,
        suite_dir: Path,
        dataset_fingerprint: DatasetFingerprint,
        objective_metric: str,
        objective_direction: str,
        config_snapshot_yaml: str,
    ) -> None:
        """Insert or update a suite index row and full serialized SuiteSummary."""
        if not isinstance(summary, SuiteSummary):
            raise PersistenceError(f"Expected SuiteSummary; got {type(summary).__name__}.")
        if not isinstance(dataset_fingerprint, DatasetFingerprint):
            raise PersistenceError(
                f"Expected DatasetFingerprint; got {type(dataset_fingerprint).__name__}."
            )
        if not isinstance(config_snapshot_yaml, str):
            raise PersistenceError("config_snapshot_yaml must be a string.")

        clean_metric = _require_non_empty_text(objective_metric, "objective_metric")
        clean_direction = _require_non_empty_text(objective_direction, "objective_direction")

        try:
            summary_json = summary.model_dump_json()
        except (ValidationError, ValueError, TypeError) as exc:
            raise PersistenceError(
                f"Failed to serialize SuiteSummary '{summary.suite_id}': {exc}"
            ) from exc

        updated_at_utc = datetime.now(UTC).isoformat()
        test_primary_metric = _extract_test_primary_metric(summary, clean_metric)

        with self._connect() as conn:
            # Use ON CONFLICT DO UPDATE (never INSERT OR REPLACE) to preserve child experiment rows.
            conn.execute(
                """
                INSERT INTO suites (
                    suite_id,
                    created_at_utc,
                    updated_at_utc,
                    suite_dir,
                    dataset_path,
                    dataset_sha256,
                    dataset_num_rows,
                    dataset_num_columns,
                    objective_metric,
                    objective_direction,
                    selected_experiment_id,
                    selected_model_family,
                    selection_policy,
                    selection_reason,
                    test_primary_metric,
                    config_snapshot_yaml,
                    summary_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(suite_id) DO UPDATE SET
                    created_at_utc = excluded.created_at_utc,
                    updated_at_utc = excluded.updated_at_utc,
                    suite_dir = excluded.suite_dir,
                    dataset_path = excluded.dataset_path,
                    dataset_sha256 = excluded.dataset_sha256,
                    dataset_num_rows = excluded.dataset_num_rows,
                    dataset_num_columns = excluded.dataset_num_columns,
                    objective_metric = excluded.objective_metric,
                    objective_direction = excluded.objective_direction,
                    selected_experiment_id = excluded.selected_experiment_id,
                    selected_model_family = excluded.selected_model_family,
                    selection_policy = excluded.selection_policy,
                    selection_reason = excluded.selection_reason,
                    test_primary_metric = excluded.test_primary_metric,
                    config_snapshot_yaml = excluded.config_snapshot_yaml,
                    summary_json = excluded.summary_json;
                """,
                (
                    summary.suite_id,
                    summary.created_at_utc,
                    updated_at_utc,
                    str(Path(suite_dir)),
                    dataset_fingerprint.file_path,
                    dataset_fingerprint.sha256,
                    dataset_fingerprint.num_rows,
                    dataset_fingerprint.num_columns,
                    clean_metric,
                    clean_direction,
                    summary.selection.selected_experiment_id,
                    summary.selection.selected_model_family,
                    summary.selection.policy,
                    summary.selection.reason,
                    test_primary_metric,
                    config_snapshot_yaml,
                    summary_json,
                ),
            )

    def upsert_experiment(
        self,
        record: ExperimentRecord,
        *,
        experiment_dir: Path,
        primary_metric: str | None = None,
    ) -> None:
        """Insert or update an experiment index row and full serialized ExperimentRecord."""
        if not isinstance(record, ExperimentRecord):
            raise PersistenceError(f"Expected ExperimentRecord; got {type(record).__name__}.")

        metric_name, metric_value = _resolve_experiment_primary_metric(record, primary_metric)
        try:
            record_json = record.model_dump_json()
        except (ValidationError, ValueError, TypeError) as exc:
            raise PersistenceError(
                f"Failed to serialize ExperimentRecord '{record.suite_id}/{record.experiment_id}': "
                f"{exc}"
            ) from exc

        now_utc = datetime.now(UTC).isoformat()
        created_at_utc = (
            record.status_history[0].timestamp_utc if record.status_history else now_utc
        )
        updated_at_utc = (
            record.status_history[-1].timestamp_utc if record.status_history else created_at_utc
        )
        feasible_int = None if record.feasible is None else (1 if record.feasible else 0)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    suite_id,
                    experiment_id,
                    status,
                    model_family,
                    feasible,
                    primary_metric_name,
                    primary_metric_value,
                    duration_seconds,
                    artifact_sha256,
                    error_type,
                    error_message,
                    experiment_dir,
                    created_at_utc,
                    updated_at_utc,
                    record_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(suite_id, experiment_id) DO UPDATE SET
                    status = excluded.status,
                    model_family = excluded.model_family,
                    feasible = excluded.feasible,
                    primary_metric_name = excluded.primary_metric_name,
                    primary_metric_value = excluded.primary_metric_value,
                    duration_seconds = excluded.duration_seconds,
                    artifact_sha256 = excluded.artifact_sha256,
                    error_type = excluded.error_type,
                    error_message = excluded.error_message,
                    experiment_dir = excluded.experiment_dir,
                    created_at_utc = excluded.created_at_utc,
                    updated_at_utc = excluded.updated_at_utc,
                    record_json = excluded.record_json;
                """,
                (
                    record.suite_id,
                    record.experiment_id,
                    record.status.value,
                    record.model_family,
                    feasible_int,
                    metric_name,
                    metric_value,
                    record.duration_seconds,
                    record.artifact_manifest.sha256 if record.artifact_manifest else None,
                    record.error.error_type if record.error else None,
                    record.error.message if record.error else None,
                    str(Path(experiment_dir)),
                    created_at_utc,
                    updated_at_utc,
                    record_json,
                ),
            )

    def list_suites(self, *, limit: int = 50) -> list[SuiteIndexEntry]:
        """List indexed suites ordered newest first."""
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise PersistenceError(f"limit must be a positive integer; got {limit!r}.")

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    s.suite_id,
                    s.created_at_utc,
                    s.suite_dir,
                    s.dataset_path,
                    s.dataset_sha256,
                    s.dataset_num_rows,
                    s.dataset_num_columns,
                    s.objective_metric,
                    s.objective_direction,
                    s.selected_experiment_id,
                    s.selected_model_family,
                    s.selection_policy,
                    s.selection_reason,
                    s.test_primary_metric,
                    (
                        SELECT COUNT(*)
                        FROM experiments e
                        WHERE e.suite_id = s.suite_id
                    ) AS experiment_count
                FROM suites s
                ORDER BY s.created_at_utc DESC, s.rowid DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
        return [_row_to_suite_entry(row) for row in rows]

    def get_suite(self, suite_id: str) -> SuiteIndexEntry | None:
        """Retrieve a single suite index entry by suite_id, or None if missing."""
        clean_suite_id = _require_non_empty_text(suite_id, "suite_id")
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    s.suite_id,
                    s.created_at_utc,
                    s.suite_dir,
                    s.dataset_path,
                    s.dataset_sha256,
                    s.dataset_num_rows,
                    s.dataset_num_columns,
                    s.objective_metric,
                    s.objective_direction,
                    s.selected_experiment_id,
                    s.selected_model_family,
                    s.selection_policy,
                    s.selection_reason,
                    s.test_primary_metric,
                    (
                        SELECT COUNT(*)
                        FROM experiments e
                        WHERE e.suite_id = s.suite_id
                    ) AS experiment_count
                FROM suites s
                WHERE s.suite_id = ?;
                """,
                (clean_suite_id,),
            ).fetchone()
        return _row_to_suite_entry(row) if row is not None else None

    def reconstruct_suite_summary(self, suite_id: str) -> SuiteSummary | None:
        """Reconstruct and strictly validate a stored SuiteSummary from summary_json."""
        clean_suite_id = _require_non_empty_text(suite_id, "suite_id")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT summary_json FROM suites WHERE suite_id = ?;",
                (clean_suite_id,),
            ).fetchone()
        if row is None:
            return None

        try:
            return SuiteSummary.model_validate_json(str(row["summary_json"]))
        except (ValidationError, ValueError, TypeError) as exc:
            raise PersistenceError(
                f"Failed to validate stored SuiteSummary for '{clean_suite_id}': {exc}"
            ) from exc

    def list_experiments(
        self,
        suite_id: str | None = None,
        *,
        status: ExperimentStatus | None = None,
    ) -> list[ExperimentIndexEntry]:
        """List indexed experiments optionally filtered by suite_id and/or status."""
        clauses: list[str] = []
        params: list[str] = []

        if suite_id is not None:
            clauses.append("suite_id = ?")
            params.append(_require_non_empty_text(suite_id, "suite_id"))

        if status is not None:
            try:
                resolved_status = (
                    status if isinstance(status, ExperimentStatus) else ExperimentStatus(status)
                )
            except ValueError as exc:
                raise PersistenceError(
                    f"Invalid ExperimentStatus filter '{status}': {exc}"
                ) from exc
            clauses.append("status = ?")
            params.append(resolved_status.value)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT
                suite_id,
                experiment_id,
                status,
                model_family,
                feasible,
                primary_metric_name,
                primary_metric_value,
                duration_seconds,
                artifact_sha256,
                error_type,
                error_message,
                experiment_dir,
                created_at_utc,
                updated_at_utc
            FROM experiments
            {where_sql}
            ORDER BY created_at_utc ASC, rowid ASC;
        """

        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [_row_to_experiment_entry(row) for row in rows]

    def get_experiment(self, suite_id: str, experiment_id: str) -> ExperimentRecord | None:
        """Reconstruct and strictly validate a full ExperimentRecord from record_json."""
        clean_suite_id = _require_non_empty_text(suite_id, "suite_id")
        clean_experiment_id = _require_non_empty_text(experiment_id, "experiment_id")
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT record_json
                FROM experiments
                WHERE suite_id = ? AND experiment_id = ?;
                """,
                (clean_suite_id, clean_experiment_id),
            ).fetchone()
        if row is None:
            return None

        try:
            return ExperimentRecord.model_validate_json(str(row["record_json"]))
        except (ValidationError, ValueError, TypeError) as exc:
            raise PersistenceError(
                f"Failed to validate stored ExperimentRecord for "
                f"'{clean_suite_id}/{clean_experiment_id}': {exc}"
            ) from exc

    def delete_suite(self, suite_id: str) -> SuiteIndexEntry | None:
        """Delete a suite index row (and cascaded experiment rows) if present."""
        clean_suite_id = _require_non_empty_text(suite_id, "suite_id")
        existing = self.get_suite(clean_suite_id)
        if existing is None:
            return None
        with self._connect() as conn:
            conn.execute("DELETE FROM suites WHERE suite_id = ?;", (clean_suite_id,))
        return existing
