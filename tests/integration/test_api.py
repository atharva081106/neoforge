"""Integration tests for Phase 10 FastAPI service endpoints and workspace safety."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from neuroforge.api import create_app

FIXTURE_CSV = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_churn.csv"
REPO_ROOT = FIXTURE_CSV.parents[2]


def _wait_for_job(client: TestClient, job_id: str, timeout_sec: float = 120.0) -> dict[str, object]:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        payload = resp.json()
        if payload["status"] in {"SUCCEEDED", "FAILED"}:
            return payload
        time.sleep(0.1)
    raise AssertionError(f"Job '{job_id}' did not finish within {timeout_sec}s.")


def test_api_health_datasets_profile_and_interpret(tmp_path: Path) -> None:
    app = create_app(
        workspace_dir=REPO_ROOT,
        output_dir=tmp_path / "runs",
        registry_dir=tmp_path / "registry",
        allowed_data_roots=[REPO_ROOT],
    )
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        h_json = health.json()
        assert h_json["status"] == "ok"
        assert h_json["hardware"]["cpu_logical_cores"] >= 1
        assert "CPUExecutionProvider" in h_json["hardware"]["onnx_providers"]

        datasets = client.get("/api/datasets")
        assert datasets.status_code == 200
        names = [item["name"] for item in datasets.json()]
        assert "synthetic_churn.csv" in names

        prof = client.post(
            "/api/datasets/profile",
            json={
                "dataset_path": "tests/fixtures/synthetic_churn.csv",
                "target": "churn",
                "positive_class": "yes",
            },
        )
        assert prof.status_code == 200, prof.text
        assert prof.json()["dataset_fingerprint"]["num_rows"] > 0

        # Escaping workspace must be rejected
        escape = client.post(
            "/api/datasets/profile",
            json={
                "dataset_path": "../../outside.csv",
                "target": "churn",
                "positive_class": "yes",
            },
        )
        assert escape.status_code == 400

        # Non-CSV and dot-files inside workspace must be rejected
        non_csv = client.post(
            "/api/datasets/profile",
            json={
                "dataset_path": ".env.example",
                "target": "churn",
                "positive_class": "yes",
            },
        )
        assert non_csv.status_code == 400

        py_file = client.post(
            "/api/datasets/profile",
            json={
                "dataset_path": "pyproject.toml",
                "target": "churn",
                "positive_class": "yes",
            },
        )
        assert py_file.status_code == 400

        interp = client.post(
            "/api/objectives/interpret",
            json={
                "objective_text": (
                    "Build a churn classifier. Maximize recall with precision >= 70% "
                    "and p95 latency <= 50 ms"
                ),
                "dataset_path": "tests/fixtures/synthetic_churn.csv",
            },
        )
        assert interp.status_code == 200, interp.text
        i_json = interp.json()
        assert i_json["objective_metric"] == "recall"
        assert i_json["target_guess"] == "churn"
        assert len(i_json["constraints"]) == 2


def test_api_run_agent_suite_details_registry_and_predict(tmp_path: Path) -> None:
    app = create_app(
        workspace_dir=REPO_ROOT,
        output_dir=tmp_path / "runs",
        registry_dir=tmp_path / "registry",
        allowed_data_roots=[REPO_ROOT],
    )
    with TestClient(app) as client:
        launch = client.post(
            "/api/runs",
            json={
                "dataset_path": "tests/fixtures/synthetic_churn.csv",
                "target": "churn",
                "positive_class": "yes",
                "split_strategy": "stratified_random",
                "acknowledge_iid": True,
                "metric": "recall",
                "direction": "maximize",
                "pareto_objectives": [
                    {"metric": "recall", "direction": "maximize"},
                    {"metric": "p95_inference_latency_ms", "direction": "minimize"},
                ],
                "models": ["logistic_regression", "random_forest"],
                "benchmark_enabled": True,
                "agent_enabled": True,
                "agent_max_iterations": 2,
                "agent_max_total_experiments": 6,
            },
        )
        assert launch.status_code == 202, launch.text
        job = launch.json()
        done_job = _wait_for_job(client, job["job_id"])
        assert done_job["status"] == "SUCCEEDED", done_job
        suite_id = str(done_job["suite_id"])
        selected_exp = str(done_job["selected_experiment_id"])
        assert suite_id.startswith("suite_")

        suites = client.get("/api/suites")
        assert suites.status_code == 200
        assert any(s["suite_id"] == suite_id for s in suites.json())

        detail = client.get(f"/api/suites/{suite_id}")
        assert detail.status_code == 200, detail.text
        d_json = detail.json()
        assert d_json["dataset_profile"] is not None
        assert d_json["decision_trace"] is not None
        assert len(d_json["experiments"]) >= 2
        assert selected_exp in d_json["diagnostics"]
        assert selected_exp in d_json["benchmarks"]

        # Register -> Promote -> Predict -> Rollback lifecycle via API
        reg = client.post(
            "/api/registry/register",
            json={
                "suite_id": suite_id,
                "experiment_id": selected_exp,
                "model_name": "api-churn",
                "runtime_preference": "joblib",
                "promote": True,
            },
        )
        assert reg.status_code == 200, reg.text
        assert reg.json()["stage"] == "PRODUCTION"
        assert reg.json()["version"] == "v1"

        reg2 = client.post(
            "/api/registry/register",
            json={
                "suite_id": suite_id,
                "experiment_id": selected_exp,
                "model_name": "api-churn",
                "runtime_preference": "joblib",
                "promote": True,
            },
        )
        assert reg2.status_code == 200
        assert reg2.json()["version"] == "v2"

        models_res = client.get("/api/registry?name=api-churn")
        assert models_res.status_code == 200
        assert len(models_res.json()) == 2

        sample_records = (
            pd.read_csv(FIXTURE_CSV).drop(columns=["churn"]).head(2).to_dict(orient="records")
        )
        pred_res = client.post(
            "/api/registry/api-churn/predict",
            json={"records": sample_records},
        )
        assert pred_res.status_code == 200, pred_res.text
        p_json = pred_res.json()
        assert p_json["model_version"] == "v2"
        assert len(p_json["probabilities"]) == 2

        # Missing required feature must return HTTP 400
        bad_rec = dict(sample_records[0])
        bad_rec.pop(next(iter(bad_rec)))
        bad_pred = client.post(
            "/api/registry/api-churn/predict",
            json={"records": [bad_rec]},
        )
        assert bad_pred.status_code == 400

        rb = client.post("/api/registry/api-churn/rollback")
        assert rb.status_code == 200
        assert rb.json()["version"] == "v1"
        assert rb.json()["stage"] == "PRODUCTION"


def test_api_serves_built_frontend_dist_when_present(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text(
        "<html><body>NeuroForge UI</body></html>", encoding="utf-8"
    )

    app = create_app(
        workspace_dir=REPO_ROOT,
        output_dir=tmp_path / "runs",
        registry_dir=tmp_path / "registry",
        allowed_data_roots=[REPO_ROOT],
        frontend_dist_dir=dist_dir,
    )
    with TestClient(app) as client:
        root_res = client.get("/")
        assert root_res.status_code == 200
        assert "NeuroForge UI" in root_res.text

        missing_api = client.get("/api/nonexistent-route")
        assert missing_api.status_code == 404
