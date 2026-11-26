"""FastAPI application exposing NeuroForge experimentation, diagnostics, registry, and inference."""

from __future__ import annotations

import io
import os
import platform
import re
import shutil
import subprocess
import threading
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import onnxruntime as ort
import psutil
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from neuroforge import __version__
from neuroforge.agent import interpret_objective_text, load_local_dotenv
from neuroforge.api.schemas import (
    DatasetDiscoveryItem,
    DatasetSchemaColumn,
    DatasetSchemaPreview,
    DeleteSuiteResponse,
    HardwareStatus,
    HealthResponse,
    InterpretObjectiveRequest,
    JobStatusRecord,
    PredictRecordsRequest,
    ProfileDatasetRequest,
    RegisterExperimentRequest,
    SuiteDetailResponse,
    SuiteLaunchRequest,
    SuiteListItem,
    UploadDatasetRequest,
)
from neuroforge.app.runner import benchmark_experiment, diagnose_experiment, run_experiment_suite
from neuroforge.data import load_and_validate_dataset, profile_dataset
from neuroforge.domain import (
    AgentConfig,
    AgentDecisionTrace,
    ArtifactIntegrityError,
    BenchmarkComparisonReport,
    ConfigValidationError,
    DatasetConfig,
    DatasetProfileReport,
    DatasetValidationError,
    EvaluationDiagnosticsReport,
    ExecutionConfig,
    ExperimentRecord,
    HpoConfig,
    InvalidStateTransitionError,
    NeuroForgeError,
    ObjectiveConfig,
    ObjectiveDraftProposal,
    PersistenceError,
    PredictionResult,
    RegisteredModelVersion,
    RunConfig,
    SplitConfig,
    SplitError,
    TrainingError,
)
from neuroforge.ml import predict_with_registered_model
from neuroforge.storage import (
    ModelRegistry,
    TrackingDatabase,
    load_experiment_record,
    load_suite_summary,
)
from neuroforge.storage.registry import validate_registry_identifier


@dataclass
class _ServiceState:
    workspace_dir: Path
    output_dir: Path
    registry_dir: Path
    allowed_data_roots: tuple[Path, ...]
    executor: ThreadPoolExecutor
    lock: threading.Lock
    jobs: dict[str, JobStatusRecord]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _probe_hardware_status() -> HardwareStatus:
    """Inspect runtime CPU, memory, ONNX providers, and GPU availability."""
    vm = psutil.virtual_memory()
    gpu_status = "unavailable (CPU-first mode; nvidia-smi not found)"
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is not None:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                gpu_status = proc.stdout.strip().splitlines()[0].strip()
            else:
                gpu_status = f"unavailable (nvidia-smi exit={proc.returncode})"
        except (OSError, subprocess.SubprocessError) as exc:
            gpu_status = f"unavailable ({type(exc).__name__})"

    return HardwareStatus(
        os_platform=f"{platform.system()} {platform.release()} ({platform.machine()})",
        cpu_logical_cores=os.cpu_count() or 1,
        total_ram_gb=round(vm.total / (1024**3), 2),
        available_ram_gb=round(vm.available / (1024**3), 2),
        gpu_status=gpu_status,
        onnx_providers=list(ort.get_available_providers()),
    )


def _resolve_safe_data_path(raw_path: str, allowed_roots: Sequence[Path]) -> Path:
    """Resolve raw_path strictly to a visible .csv file within approved workspace directories."""
    if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
        raise ConfigValidationError("dataset_path must be a valid non-empty path.")

    blocked_dirs = {".venv", "venv", ".git", "node_modules", "__pycache__", "runs", "artifacts"}
    candidate = Path(raw_path)
    resolved_candidates: list[Path] = []
    if candidate.is_absolute():
        resolved_candidates.append(candidate.resolve())
    else:
        for root in allowed_roots:
            resolved_candidates.append((root / candidate).resolve())

    for resolved in resolved_candidates:
        for root in allowed_roots:
            root_resolved = root.resolve()
            if resolved.is_relative_to(root_resolved):
                rel_parts = resolved.relative_to(root_resolved).parts
                if any(part.startswith(".") or part in blocked_dirs for part in rel_parts):
                    raise ConfigValidationError(
                        f"Access denied: dataset_path '{raw_path}' targets a hidden or "
                        "internal directory/file."
                    )
                if resolved.suffix.lower() != ".csv":
                    raise ConfigValidationError(
                        f"Access denied: dataset_path '{raw_path}' must point to a .csv file."
                    )
                if resolved.is_file():
                    return resolved

    for resolved in resolved_candidates:
        if any(resolved.is_relative_to(root.resolve()) for root in allowed_roots):
            raise DatasetValidationError(f"Dataset file not found inside workspace: '{raw_path}'.")

    raise ConfigValidationError(
        f"Access denied: dataset_path '{raw_path}' escapes approved workspace directories."
    )


def _discover_csv_files(allowed_roots: Sequence[Path]) -> list[DatasetDiscoveryItem]:
    """Find CSV datasets safely inside workspace/data and tests/fixtures."""
    discovered: list[DatasetDiscoveryItem] = []
    seen: set[Path] = set()
    skip_dirs = {".venv", "venv", ".git", "node_modules", "__pycache__", "runs", "artifacts"}

    for root in allowed_roots:
        root_resolved = root.resolve()
        if not root_resolved.is_dir():
            continue
        for current, dirnames, filenames in os.walk(root_resolved):
            dirnames[:] = sorted(
                d for d in dirnames if d not in skip_dirs and not d.startswith(".")
            )
            for filename in sorted(filenames):
                if not filename.lower().endswith(".csv"):
                    continue
                full_path = (Path(current) / filename).resolve()
                if full_path in seen or not full_path.is_file():
                    continue
                seen.add(full_path)
                try:
                    rel = full_path.relative_to(root_resolved).as_posix()
                except ValueError:
                    rel = full_path.as_posix()
                discovered.append(
                    DatasetDiscoveryItem(
                        name=filename,
                        relative_path=rel,
                        size_bytes=full_path.stat().st_size,
                    )
                )
    discovered.sort(key=lambda item: item.relative_path)
    return discovered


def _sanitize_upload_filename(raw_name: str) -> str:
    """Validate and sanitize an uploaded CSV filename with a unique suffix."""
    cleaned = raw_name.strip()
    if (
        not cleaned
        or "\x00" in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or cleaned.startswith(".")
    ):
        raise ConfigValidationError(
            "Uploaded filename must be a plain .csv filename without path separators."
        )
    if not cleaned.lower().endswith(".csv"):
        raise ConfigValidationError("Uploaded dataset must have a .csv extension.")
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(cleaned).stem).strip("_-")[:48]
    if not stem:
        raise ConfigValidationError("Uploaded filename must contain alphanumeric characters.")
    return f"{stem}_{uuid.uuid4().hex[:6]}.csv"


def _format_preview_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _inspect_dataset_schema(resolved_path: Path, display_path: str) -> DatasetSchemaPreview:
    """Read header and light preview rows to assist UI target/label selection."""
    import pandas as pd

    try:
        df = pd.read_csv(resolved_path, nrows=2000)
    except Exception as exc:
        raise DatasetValidationError(f"Failed to read CSV schema: {exc}") from exc

    if len(df.columns) < 2:
        raise DatasetValidationError("Dataset must contain at least 2 columns (features + target).")

    columns: list[DatasetSchemaColumn] = []
    binary_columns: list[DatasetSchemaColumn] = []
    for raw_col in df.columns:
        col_name = str(raw_col)
        series = df[raw_col].dropna()
        unique_raw = list(dict.fromkeys(series.tolist()))
        sample_values = [_format_preview_value(v) for v in unique_raw[:12]]
        inferred_binary = len(unique_raw) == 2
        col_meta = DatasetSchemaColumn(
            name=col_name,
            dtype=str(df[raw_col].dtype),
            inferred_binary=inferred_binary,
            sample_values=sample_values,
        )
        columns.append(col_meta)
        if inferred_binary:
            binary_columns.append(col_meta)

    preferred_names = ("target", "label", "y", "churn", "outcome", "default", "fraud", "class")
    suggested_target: str | None = None
    for candidate in binary_columns:
        if candidate.name.strip().lower() in preferred_names:
            suggested_target = candidate.name
            break
    if suggested_target is None and binary_columns:
        suggested_target = binary_columns[-1].name

    suggested_pos: str | None = None
    if suggested_target is not None:
        target_col = next((c for c in binary_columns if c.name == suggested_target), None)
        if target_col and target_col.sample_values:
            pos_priority = ("1", "yes", "true", "positive", "churn", "fraud")
            for v in target_col.sample_values:
                if v.strip().lower() in pos_priority:
                    suggested_pos = v
                    break
            if suggested_pos is None:
                suggested_pos = sorted(target_col.sample_values)[-1]

    return DatasetSchemaPreview(
        dataset_path=display_path,
        row_preview_count=int(len(df)),
        columns=columns,
        suggested_target=suggested_target,
        suggested_positive_class=suggested_pos,
    )


def _load_suite_bundle(state: _ServiceState, suite_id: str) -> SuiteDetailResponse:
    """Load complete suite evidence from SQLite + verified disk JSON artifacts."""
    safe_suite_id = validate_registry_identifier(suite_id, "suite_id")
    db_path = state.output_dir / "neuroforge.db"
    suite_dir = (state.output_dir / safe_suite_id).resolve()

    if db_path.is_file():
        db = TrackingDatabase(db_path)
        entry = db.get_suite(safe_suite_id)
    else:
        entry = None

    if entry is not None:
        suite_dir = entry.suite_dir.resolve()
        summary = db.reconstruct_suite_summary(safe_suite_id)
        if summary is None:
            summary = load_suite_summary(suite_dir / "suite_summary.json")
        config_yaml_path = suite_dir / "config_snapshot.yaml"
        config_snapshot_yaml = (
            config_yaml_path.read_text(encoding="utf-8") if config_yaml_path.is_file() else ""
        )
        created_at_utc = entry.created_at_utc
        objective_metric = entry.objective_metric
        objective_direction = entry.objective_direction
    elif suite_dir.is_dir() and (suite_dir / "suite_summary.json").is_file():
        summary = load_suite_summary(suite_dir / "suite_summary.json")
        created_at_utc = summary.created_at_utc
        config_yaml_path = suite_dir / "config_snapshot.yaml"
        config_snapshot_yaml = (
            config_yaml_path.read_text(encoding="utf-8") if config_yaml_path.is_file() else ""
        )
        objective_metric = ""
        objective_direction = "maximize"
    else:
        raise PersistenceError(f"Suite '{safe_suite_id}' not found in '{state.output_dir}'.")

    dataset_profile: DatasetProfileReport | None = None
    profile_path = suite_dir / "dataset_profile.json"
    if profile_path.is_file():
        dataset_profile = DatasetProfileReport.model_validate_json(
            profile_path.read_text(encoding="utf-8")
        )

    decision_trace: AgentDecisionTrace | None = None
    trace_path = suite_dir / "decision_trace.json"
    if trace_path.is_file():
        decision_trace = AgentDecisionTrace.model_validate_json(
            trace_path.read_text(encoding="utf-8")
        )

    experiments: list[ExperimentRecord] = []
    diagnostics: dict[str, EvaluationDiagnosticsReport] = {}
    benchmarks: dict[str, BenchmarkComparisonReport] = {}

    experiments_root = suite_dir / "experiments"
    if experiments_root.is_dir():
        for exp_dir in sorted(p for p in experiments_root.iterdir() if p.is_dir()):
            rec_path = exp_dir / "experiment.json"
            if not rec_path.is_file():
                continue
            record = load_experiment_record(rec_path)
            experiments.append(record)
            if not objective_metric:
                run_cfg = record.config_snapshot.get("run_config")
                if isinstance(run_cfg, dict) and isinstance(run_cfg.get("objective"), dict):
                    objective_metric = str(run_cfg["objective"].get("metric", ""))
                    objective_direction = str(run_cfg["objective"].get("direction", "maximize"))

            diag_path = exp_dir / "diagnostics.json"
            if diag_path.is_file():
                diagnostics[record.experiment_id] = EvaluationDiagnosticsReport.model_validate_json(
                    diag_path.read_text(encoding="utf-8")
                )

            bench_path = exp_dir / "benchmark_report.json"
            if bench_path.is_file():
                benchmarks[record.experiment_id] = BenchmarkComparisonReport.model_validate_json(
                    bench_path.read_text(encoding="utf-8")
                )

    return SuiteDetailResponse(
        suite_id=summary.suite_id,
        created_at_utc=created_at_utc,
        objective_metric=objective_metric or "unknown",
        objective_direction=objective_direction,
        config_snapshot_yaml=config_snapshot_yaml,
        summary=summary,
        dataset_profile=dataset_profile,
        experiments=experiments,
        diagnostics=diagnostics,
        benchmarks=benchmarks,
        decision_trace=decision_trace,
    )


def _execute_suite_job(state: _ServiceState, job_id: str, run_config: RunConfig) -> None:
    """Execute one bounded suite inside the single-worker background executor."""
    with state.lock:
        current = state.jobs[job_id]
        state.jobs[job_id] = current.model_copy(
            update={"status": "RUNNING", "started_at_utc": _utc_now()}
        )

    try:
        output = run_experiment_suite(run_config)
        with state.lock:
            done_job = state.jobs[job_id]
            state.jobs[job_id] = done_job.model_copy(
                update={
                    "status": "SUCCEEDED",
                    "finished_at_utc": _utc_now(),
                    "suite_id": output.summary.suite_id,
                    "selected_experiment_id": output.summary.selection.selected_experiment_id,
                    "selected_model_family": output.summary.selection.selected_model_family,
                }
            )
    except Exception as exc:
        with state.lock:
            failed_job = state.jobs[job_id]
            state.jobs[job_id] = failed_job.model_copy(
                update={
                    "status": "FAILED",
                    "finished_at_utc": _utc_now(),
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )


def _build_run_config_from_request(
    req: SuiteLaunchRequest,
    resolved_data_path: Path,
    output_dir: Path,
) -> RunConfig:
    return RunConfig(
        dataset=DatasetConfig(
            path=str(resolved_data_path),
            target=req.target,
            positive_class=req.positive_class,
        ),
        split=SplitConfig(
            strategy=req.split_strategy,
            train_ratio=req.train_ratio,
            val_ratio=req.val_ratio,
            test_ratio=req.test_ratio,
            acknowledge_iid=req.acknowledge_iid,
            seed=req.split_seed,
        ),
        objective=ObjectiveConfig(
            metric=req.metric,
            direction=req.direction,
            threshold=req.threshold,
            tune_threshold=req.tune_threshold,
            constraints=req.constraints,
            pareto_objectives=req.pareto_objectives,
        ),
        execution=ExecutionConfig(
            models=req.models,
            seed=req.seed,
            concurrency=1,
            n_jobs=req.n_jobs,
            output_dir=str(output_dir),
            benchmark_enabled=req.benchmark_enabled,
        ),
        hpo=HpoConfig(
            enabled=req.hpo_enabled,
            max_trials_per_model=req.hpo_max_trials_per_model,
            max_total_experiments=req.hpo_max_total_experiments,
            seed=req.seed,
        ),
        agent=AgentConfig(
            enabled=req.agent_enabled,
            backend=req.agent_backend,
            max_iterations=req.agent_max_iterations,
            max_total_experiments=req.agent_max_total_experiments,
        ),
    )


_MAX_PENDING_JOBS = 16
_MAX_RETAINED_JOBS = 100
_MAX_API_BODY_BYTES = 2 * 1024 * 1024
_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'; "
    "form-action 'self'"
)


def create_app(
    *,
    workspace_dir: Path | None = None,
    output_dir: Path | None = None,
    registry_dir: Path | None = None,
    allowed_data_roots: Sequence[Path] | None = None,
    frontend_dist_dir: Path | None = None,
) -> FastAPI:
    """Create configured FastAPI application bound cleanly to local NeuroForge directories."""
    ws_dir = Path(workspace_dir or Path.cwd()).resolve()
    if "PYTEST_CURRENT_TEST" not in os.environ:
        load_local_dotenv(ws_dir)
    out_dir = Path(output_dir or (ws_dir / "runs")).resolve()
    reg_dir = Path(registry_dir or (ws_dir / "artifacts" / "registry")).resolve()
    roots = tuple(Path(r).resolve() for r in (allowed_data_roots or (ws_dir,)))
    dist_dir = Path(frontend_dist_dir or (ws_dir / "frontend" / "dist")).resolve()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nf-suite-worker")
        application.state.nf = _ServiceState(
            workspace_dir=ws_dir,
            output_dir=out_dir,
            registry_dir=reg_dir,
            allowed_data_roots=roots,
            executor=executor,
            lock=threading.Lock(),
            jobs={},
        )
        try:
            yield
        finally:
            executor.shutdown(wait=True, cancel_futures=False)

    app = FastAPI(
        title="NeuroForge API",
        version=__version__,
        description=(
            "Evidence-grounded autonomous ML experimentation, optimization, and registry API."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:4173",
            "http://localhost:4173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app.middleware("http")
    async def _security_and_size_guard(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        is_api = request.url.path.startswith("/api/")
        if is_api and request.method in {"POST", "PUT", "PATCH"}:
            raw_len = request.headers.get("content-length")
            if raw_len is not None:
                try:
                    parsed_len = int(raw_len)
                except ValueError:
                    return JSONResponse(
                        status_code=400,
                        content={"detail": "Invalid Content-Length header."},
                    )
                if parsed_len > _MAX_API_BODY_BYTES:
                    return JSONResponse(
                        status_code=413,
                        content={"detail": "Request payload exceeds 2 MiB limit."},
                    )
            body = await request.body()
            if len(body) > _MAX_API_BODY_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={"detail": "Request payload exceeds 2 MiB limit."},
                )

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy",
            "camera=(), microphone=(), geolocation=()",
        )
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
        if is_api:
            response.headers.setdefault("Cache-Control", "no-store")
            response.headers.setdefault("Pragma", "no-cache")
        if not (request.url.path.startswith("/docs") or request.url.path.startswith("/redoc")):
            response.headers.setdefault("Content-Security-Policy", _CSP_POLICY)
        return response

    def _state(request: Request) -> _ServiceState:
        return request.app.state.nf  # type: ignore[no-any-return]

    @app.exception_handler(NeuroForgeError)
    async def _handle_neuroforge_error(_: Request, exc: NeuroForgeError) -> JSONResponse:
        msg = str(exc).lower()
        if isinstance(exc, (ArtifactIntegrityError, InvalidStateTransitionError)):
            code = 409
        elif isinstance(exc, PersistenceError) and "not found" in msg:
            code = 404
        elif isinstance(
            exc, (ConfigValidationError, DatasetValidationError, SplitError, TrainingError)
        ):
            code = 400
        else:
            code = 400
        return JSONResponse(
            status_code=code,
            content={"error_type": type(exc).__name__, "detail": str(exc)},
        )

    @app.get("/api/health", response_model=HealthResponse)
    def get_health(request: Request) -> HealthResponse:
        st = _state(request)
        with st.lock:
            active_jobs = sum(1 for j in st.jobs.values() if j.status == "RUNNING")
            queued_jobs = sum(1 for j in st.jobs.values() if j.status == "QUEUED")
        llm_configured = bool(os.environ.get("NEUROFORGE_LLM_API_KEY", "").strip())
        llm_model = (
            os.environ.get("NEUROFORGE_LLM_MODEL", "").strip() or "gpt-4o-mini"
            if llm_configured
            else None
        )
        return HealthResponse(
            version=__version__,
            python_version=platform.python_version(),
            hardware=_probe_hardware_status(),
            workspace_dir=str(st.workspace_dir),
            output_dir=str(st.output_dir),
            registry_dir=str(st.registry_dir),
            active_jobs=active_jobs,
            queued_jobs=queued_jobs,
            llm_configured=llm_configured,
            llm_model=llm_model,
        )

    @app.get("/api/datasets", response_model=list[DatasetDiscoveryItem])
    def list_datasets(request: Request) -> list[DatasetDiscoveryItem]:
        st = _state(request)
        return _discover_csv_files(st.allowed_data_roots)

    @app.get("/api/datasets/schema", response_model=DatasetSchemaPreview)
    def get_dataset_schema(
        request: Request,
        dataset_path: str = Query(min_length=1),
    ) -> DatasetSchemaPreview:
        st = _state(request)
        resolved = _resolve_safe_data_path(dataset_path, st.allowed_data_roots)
        return _inspect_dataset_schema(resolved, dataset_path)

    @app.post("/api/datasets/upload", response_model=DatasetDiscoveryItem, status_code=201)
    def upload_csv_dataset(
        req: UploadDatasetRequest,
        request: Request,
    ) -> DatasetDiscoveryItem:
        import pandas as pd

        st = _state(request)
        safe_name = _sanitize_upload_filename(req.filename)
        try:
            preview_df = pd.read_csv(io.StringIO(req.csv_content), nrows=5000)
        except Exception as exc:
            raise DatasetValidationError(f"Uploaded file is not valid UTF-8 CSV: {exc}") from exc

        if len(preview_df.columns) < 2 or len(preview_df) < 2:
            raise DatasetValidationError(
                "Uploaded CSV must contain at least 2 columns and 2 data rows."
            )

        base_root = st.allowed_data_roots[0].resolve()
        uploads_dir = (base_root / "uploads").resolve()
        if not uploads_dir.is_relative_to(base_root) or uploads_dir.is_symlink():
            raise ConfigValidationError("Upload directory failed workspace containment checks.")
        uploads_dir.mkdir(parents=True, exist_ok=True)

        target_path = (uploads_dir / safe_name).resolve()
        if not target_path.is_relative_to(uploads_dir) or target_path.exists():
            raise ConfigValidationError("Resolved upload destination is invalid.")

        encoded = req.csv_content.encode("utf-8")
        target_path.write_bytes(encoded)
        return DatasetDiscoveryItem(
            name=safe_name,
            relative_path=target_path.relative_to(base_root).as_posix(),
            size_bytes=len(encoded),
        )

    @app.post("/api/datasets/profile", response_model=DatasetProfileReport)
    def run_dataset_profile(
        req: ProfileDatasetRequest,
        request: Request,
    ) -> DatasetProfileReport:
        st = _state(request)
        resolved = _resolve_safe_data_path(req.dataset_path, st.allowed_data_roots)
        ds_cfg = DatasetConfig(
            path=str(resolved),
            target=req.target,
            positive_class=req.positive_class,
            max_file_size_mb=req.max_file_size_mb,
            max_rows=req.max_rows,
            high_cardinality_threshold=req.high_cardinality_threshold,
        )
        loaded = load_and_validate_dataset(ds_cfg)
        return profile_dataset(
            loaded,
            positive_class_label=str(req.positive_class),
            high_cardinality_threshold=req.high_cardinality_threshold,
        )

    @app.post("/api/objectives/interpret", response_model=ObjectiveDraftProposal)
    def interpret_objective(
        req: InterpretObjectiveRequest,
        request: Request,
    ) -> ObjectiveDraftProposal:
        st = _state(request)
        available_columns: list[str] | None = None
        if req.dataset_path is not None:
            resolved = _resolve_safe_data_path(req.dataset_path, st.allowed_data_roots)
            import pandas as pd

            available_columns = [str(c) for c in pd.read_csv(resolved, nrows=5).columns]
        return interpret_objective_text(req.objective_text, available_columns=available_columns)

    @app.post("/api/runs", response_model=JobStatusRecord, status_code=202)
    def launch_suite_run(req: SuiteLaunchRequest, request: Request) -> JobStatusRecord:
        st = _state(request)
        resolved_data = _resolve_safe_data_path(req.dataset_path, st.allowed_data_roots)
        try:
            run_config = _build_run_config_from_request(req, resolved_data, st.output_dir)
        except ValidationError as exc:
            raise ConfigValidationError(str(exc)) from exc

        job_id = f"job_{uuid.uuid4().hex[:12]}"
        job_record = JobStatusRecord(
            job_id=job_id,
            status="QUEUED",
            created_at_utc=_utc_now(),
            request_summary={
                "dataset": resolved_data.name,
                "target": req.target,
                "metric": req.metric,
                "direction": req.direction,
                "models": list(req.models),
                "hpo_enabled": req.hpo_enabled,
                "agent_enabled": req.agent_enabled,
                "benchmark_enabled": req.benchmark_enabled,
            },
        )
        with st.lock:
            pending_jobs = sum(1 for j in st.jobs.values() if j.status in {"QUEUED", "RUNNING"})
            if pending_jobs >= _MAX_PENDING_JOBS:
                raise HTTPException(
                    status_code=429,
                    detail=(
                        f"Execution queue limit reached ({_MAX_PENDING_JOBS} pending jobs). "
                        "Wait for active suite runs to complete."
                    ),
                )
            while len(st.jobs) >= _MAX_RETAINED_JOBS:
                evict_id = next(
                    (
                        jid
                        for jid, existing in st.jobs.items()
                        if existing.status in {"SUCCEEDED", "FAILED"}
                    ),
                    None,
                )
                if evict_id is None:
                    break
                del st.jobs[evict_id]
            st.jobs[job_id] = job_record
        st.executor.submit(_execute_suite_job, st, job_id, run_config)
        return job_record

    @app.get("/api/jobs", response_model=list[JobStatusRecord])
    def list_jobs(request: Request) -> list[JobStatusRecord]:
        st = _state(request)
        with st.lock:
            return list(reversed(list(st.jobs.values())))

    @app.get("/api/jobs/{job_id}", response_model=JobStatusRecord)
    def get_job(job_id: str, request: Request) -> JobStatusRecord:
        st = _state(request)
        with st.lock:
            job = st.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return job

    @app.get("/api/suites", response_model=list[SuiteListItem])
    def list_suites(request: Request, limit: int = 50) -> list[SuiteListItem]:
        st = _state(request)
        clamped_limit = max(1, min(limit, 200))
        db_path = st.output_dir / "neuroforge.db"
        if not db_path.is_file():
            return []
        db = TrackingDatabase(db_path)
        entries = db.list_suites(limit=clamped_limit)
        return [
            SuiteListItem(
                suite_id=e.suite_id,
                created_at_utc=e.created_at_utc,
                dataset_path=e.dataset_path,
                dataset_sha256=e.dataset_sha256,
                dataset_num_rows=e.dataset_num_rows,
                dataset_num_columns=e.dataset_num_columns,
                objective_metric=e.objective_metric,
                objective_direction=e.objective_direction,
                selected_experiment_id=e.selected_experiment_id,
                selected_model_family=e.selected_model_family,
                selection_policy=e.selection_policy,
                selection_reason=e.selection_reason,
                test_primary_metric=e.test_primary_metric,
                experiment_count=e.experiment_count,
            )
            for e in entries
        ]

    @app.get("/api/suites/{suite_id}", response_model=SuiteDetailResponse)
    def get_suite_detail(suite_id: str, request: Request) -> SuiteDetailResponse:
        st = _state(request)
        return _load_suite_bundle(st, suite_id)

    @app.delete("/api/suites/{suite_id}", response_model=DeleteSuiteResponse)
    def delete_suite_run(suite_id: str, request: Request) -> DeleteSuiteResponse:
        st = _state(request)
        safe_suite = validate_registry_identifier(suite_id, "suite_id")
        output_root = st.output_dir.resolve()
        expected_dir = (output_root / safe_suite).resolve()
        if not expected_dir.is_relative_to(output_root) or expected_dir == output_root:
            raise PersistenceError(f"Suite directory outside output root: '{safe_suite}'.")

        removed_db_entry = None
        db_path = st.output_dir / "neuroforge.db"
        if db_path.is_file():
            removed_db_entry = TrackingDatabase(db_path).delete_suite(safe_suite)

        removed_dir = False
        candidate_dirs = [expected_dir]
        if removed_db_entry is not None:
            recorded_dir = removed_db_entry.suite_dir.resolve()
            if recorded_dir.is_relative_to(output_root) and recorded_dir != output_root:
                candidate_dirs.append(recorded_dir)

        for target_dir in dict.fromkeys(candidate_dirs):
            if target_dir.is_symlink():
                raise PersistenceError(f"Refusing to delete symlinked suite dir: '{safe_suite}'.")
            if target_dir.is_dir():
                shutil.rmtree(target_dir)
                removed_dir = True

        if removed_db_entry is None and not removed_dir:
            raise HTTPException(status_code=404, detail=f"Suite '{safe_suite}' not found.")

        with st.lock:
            to_drop = [jid for jid, job in st.jobs.items() if job.suite_id == safe_suite]
            for jid in to_drop:
                del st.jobs[jid]

        return DeleteSuiteResponse(deleted=True, suite_id=safe_suite)

    @app.post(
        "/api/suites/{suite_id}/experiments/{experiment_id}/diagnose",
        response_model=EvaluationDiagnosticsReport,
    )
    def run_experiment_diagnostics(
        suite_id: str,
        experiment_id: str,
        request: Request,
    ) -> EvaluationDiagnosticsReport:
        st = _state(request)
        safe_suite = validate_registry_identifier(suite_id, "suite_id")
        safe_exp = validate_registry_identifier(experiment_id, "experiment_id")
        suite_dir = (st.output_dir / safe_suite).resolve()
        if not suite_dir.is_relative_to(st.output_dir):
            raise PersistenceError(f"Suite directory outside output root: '{safe_suite}'.")
        return diagnose_experiment(suite_dir, safe_exp)

    @app.post(
        "/api/suites/{suite_id}/experiments/{experiment_id}/benchmark",
        response_model=BenchmarkComparisonReport,
    )
    def run_experiment_benchmark(
        suite_id: str,
        experiment_id: str,
        request: Request,
    ) -> BenchmarkComparisonReport:
        st = _state(request)
        safe_suite = validate_registry_identifier(suite_id, "suite_id")
        safe_exp = validate_registry_identifier(experiment_id, "experiment_id")
        suite_dir = (st.output_dir / safe_suite).resolve()
        if not suite_dir.is_relative_to(st.output_dir):
            raise PersistenceError(f"Suite directory outside output root: '{safe_suite}'.")
        return benchmark_experiment(suite_dir, safe_exp)

    @app.get("/api/registry", response_model=list[RegisteredModelVersion])
    def list_registry_models(
        request: Request,
        name: str | None = None,
    ) -> list[RegisteredModelVersion]:
        st = _state(request)
        validated_name = (
            validate_registry_identifier(name, "model_name") if name is not None else None
        )
        registry = ModelRegistry(st.registry_dir)
        return registry.list_models(model_name=validated_name)

    @app.post("/api/registry/register", response_model=RegisteredModelVersion)
    def register_experiment_model(
        req: RegisterExperimentRequest,
        request: Request,
    ) -> RegisteredModelVersion:
        st = _state(request)
        safe_suite = validate_registry_identifier(req.suite_id, "suite_id")
        safe_exp = validate_registry_identifier(req.experiment_id, "experiment_id")
        exp_dir = (st.output_dir / safe_suite / "experiments" / safe_exp).resolve()
        if not exp_dir.is_relative_to(st.output_dir) or not exp_dir.is_dir():
            raise PersistenceError(f"Experiment directory not found: '{safe_suite}/{safe_exp}'.")
        registry = ModelRegistry(st.registry_dir)
        return registry.register_experiment(
            exp_dir,
            model_name=req.model_name,
            version=req.version,
            runtime_preference=req.runtime_preference,
            promote=req.promote,
        )

    @app.post("/api/registry/{model_name}/{version}/promote", response_model=RegisteredModelVersion)
    def promote_registry_model(
        model_name: str,
        version: str,
        request: Request,
    ) -> RegisteredModelVersion:
        st = _state(request)
        registry = ModelRegistry(st.registry_dir)
        return registry.promote_version(model_name, version)

    @app.post("/api/registry/{model_name}/rollback", response_model=RegisteredModelVersion)
    def rollback_registry_model(
        model_name: str,
        request: Request,
        to_version: str | None = None,
    ) -> RegisteredModelVersion:
        st = _state(request)
        registry = ModelRegistry(st.registry_dir)
        return registry.rollback_model(model_name, to_version=to_version)

    @app.post("/api/registry/{model_name}/predict", response_model=PredictionResult)
    def predict_registered(
        model_name: str,
        req: PredictRecordsRequest,
        request: Request,
    ) -> PredictionResult:
        st = _state(request)
        registry = ModelRegistry(st.registry_dir)
        return predict_with_registered_model(
            registry,
            model_name,
            req.records,
            version=req.version,
            stage=req.stage,
        )

    if dist_dir.is_dir() and (dist_dir / "index.html").is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found.")
            candidate = (dist_dir / full_path).resolve()
            if (
                full_path
                and not (dist_dir / full_path).is_symlink()
                and candidate.is_relative_to(dist_dir)
                and candidate.is_file()
            ):
                return FileResponse(candidate)
            return FileResponse(dist_dir / "index.html")

    return app
