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
        assert isinstance(h_json["llm_configured"], bool)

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

        # Delete suite -> removes SQLite row, disk artifacts, and queued job reference
        del_res = client.delete(f"/api/suites/{suite_id}")
        assert del_res.status_code == 200, del_res.text
        assert del_res.json() == {"deleted": True, "suite_id": suite_id}
        assert not (tmp_path / "runs" / suite_id).exists()

        suites_after = client.get("/api/suites")
        assert suites_after.status_code == 200
        assert all(s["suite_id"] != suite_id for s in suites_after.json())

        missing_detail = client.get(f"/api/suites/{suite_id}")
        assert missing_detail.status_code == 404

        missing_del = client.delete(f"/api/suites/{suite_id}")
        assert missing_del.status_code == 404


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


def test_api_security_headers_csp_bounds_and_serve_guard(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    import pytest
    from typer.testing import CliRunner

    from neuroforge.api import app as api_module
    from neuroforge.cli import app as cli_app

    mp = monkeypatch
    assert isinstance(mp, pytest.MonkeyPatch)

    # Non-loopback serve must fail unless --allow-remote is explicitly given
    runner = CliRunner()
    res_blocked = runner.invoke(cli_app, ["serve", "--host", "0.0.0.0"])
    assert res_blocked.exit_code == 1
    assert "--allow-remote" in res_blocked.output

    dist_dir = tmp_path / "dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>NF</body></html>", encoding="utf-8")

    app = create_app(
        workspace_dir=REPO_ROOT,
        output_dir=tmp_path / "runs",
        registry_dir=tmp_path / "registry",
        allowed_data_roots=[REPO_ROOT],
        frontend_dist_dir=dist_dir,
    )
    with TestClient(app) as client:
        api_resp = client.get("/api/health")
        assert api_resp.status_code == 200
        assert api_resp.headers["x-content-type-options"] == "nosniff"
        assert api_resp.headers["x-frame-options"] == "DENY"
        assert api_resp.headers["referrer-policy"] == "no-referrer"
        assert api_resp.headers["cache-control"] == "no-store"
        assert "'unsafe-inline'" not in api_resp.headers["content-security-policy"]
        assert "frame-ancestors 'none'" in api_resp.headers["content-security-policy"]

        html_resp = client.get("/")
        assert html_resp.status_code == 200
        assert html_resp.headers["x-frame-options"] == "DENY"
        assert "'unsafe-inline'" not in html_resp.headers["content-security-policy"]

        # Request payload > 2 MiB must return 413
        oversized = client.post(
            "/api/objectives/interpret",
            content=b'{"objective_text": "' + (b"x" * (2 * 1024 * 1024 + 64)) + b'"}',
            headers={"Content-Type": "application/json"},
        )
        assert oversized.status_code == 413

        # Inference batch > 1000 records must fail schema validation (422)
        too_many_records = client.post(
            "/api/registry/sample/predict",
            json={"records": [{"x": i} for i in range(1001)]},
        )
        assert too_many_records.status_code == 422

        # Execution queue bound (> 16 pending jobs -> HTTP 429)
        mp.setattr(api_module, "_execute_suite_job", lambda *_args, **_kwargs: None)
        suite_payload = {
            "dataset_path": "tests/fixtures/synthetic_churn.csv",
            "target": "churn",
            "positive_class": "yes",
            "split_strategy": "stratified_random",
            "acknowledge_iid": True,
            "metric": "recall",
            "direction": "maximize",
            "models": ["logistic_regression"],
        }
        for _ in range(api_module._MAX_PENDING_JOBS):
            queued = client.post("/api/runs", json=suite_payload)
            assert queued.status_code == 202
        capped = client.post("/api/runs", json=suite_payload)
        assert capped.status_code == 429


def test_api_dataset_schema_preview_and_safe_csv_upload(tmp_path: Path) -> None:
    uploads_root = tmp_path / "workspace"
    uploads_root.mkdir()
    app = create_app(
        workspace_dir=uploads_root,
        output_dir=tmp_path / "runs",
        registry_dir=tmp_path / "registry",
        allowed_data_roots=[uploads_root, REPO_ROOT],
    )
    with TestClient(app) as client:
        schema_res = client.get(
            "/api/datasets/schema",
            params={"dataset_path": "tests/fixtures/synthetic_churn.csv"},
        )
        assert schema_res.status_code == 200, schema_res.text
        schema_json = schema_res.json()
        assert schema_json["suggested_target"] == "churn"
        assert schema_json["suggested_positive_class"] == "yes"
        assert len(schema_json["columns"]) >= 4

        bad_schema = client.get(
            "/api/datasets/schema",
            params={"dataset_path": "../../etc/passwd"},
        )
        assert bad_schema.status_code == 400

        csv_body = "\n".join(
            [
                "tenure,spend,churn",
                *[f"{i % 12},{10 + i},{'yes' if i % 2 == 0 else 'no'}" for i in range(40)],
            ]
        )
        upload_res = client.post(
            "/api/datasets/upload",
            json={"filename": "customer-data.csv", "csv_content": csv_body},
        )
        assert upload_res.status_code == 201, upload_res.text
        uploaded = upload_res.json()
        assert uploaded["relative_path"].startswith("uploads/customer-data_")
        assert (uploads_root / uploaded["relative_path"]).is_file()

        uploaded_schema = client.get(
            "/api/datasets/schema",
            params={"dataset_path": uploaded["relative_path"]},
        )
        assert uploaded_schema.status_code == 200
        assert uploaded_schema.json()["suggested_target"] == "churn"
        assert uploaded_schema.json()["suggested_positive_class"] == "yes"

        # Path traversal & non-CSV uploads must be rejected cleanly
        bad_name = client.post(
            "/api/datasets/upload",
            json={"filename": "../evil.csv", "csv_content": csv_body},
        )
        assert bad_name.status_code == 400

        bad_ext = client.post(
            "/api/datasets/upload",
            json={"filename": "payload.py", "csv_content": "print(1)"},
        )
        assert bad_ext.status_code == 400

        malformed = client.post(
            "/api/datasets/upload",
            json={"filename": "one_col.csv", "csv_content": "only_one_col\n1\n2\n"},
        )
        assert malformed.status_code == 400
