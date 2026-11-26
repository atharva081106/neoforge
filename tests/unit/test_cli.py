"""CLI tests for NeuroForge commands and Phase 1 execution workflow."""

import shutil
from pathlib import Path

import yaml
from typer.testing import CliRunner

from neuroforge import __version__
from neuroforge.cli import app
from neuroforge.storage import load_suite_summary

runner = CliRunner()
FIXTURE_CSV = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_churn.csv"


def _write_sample_config(
    target_path: Path,
    *,
    dataset_path: str,
    strategy: str = "stratified_random",
    acknowledge_iid: bool = True,
    constraint_metric: str = "precision",
    constraint_threshold: float = 0.70,
) -> None:
    payload = {
        "schema_version": "1.0",
        "dataset": {
            "path": dataset_path,
            "target": "churn",
            "positive_class": "yes",
        },
        "split": {
            "strategy": strategy,
            "train_ratio": 0.70,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
            "seed": 42,
            "acknowledge_iid": acknowledge_iid,
        },
        "objective": {
            "metric": "recall",
            "direction": "maximize",
            "threshold": 0.5,
            "constraints": [
                {
                    "metric": constraint_metric,
                    "operator": ">=",
                    "threshold": constraint_threshold,
                    "evaluation_split": "validation",
                }
            ],
        },
        "execution": {
            "models": ["logistic_regression", "random_forest"],
            "seed": 42,
            "concurrency": 1,
            "n_jobs": 1,
            "output_dir": "runs",
        },
    }
    target_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def test_cli_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "neuroforge" in result.stdout.lower()
    assert "agent-run" in result.stdout
    assert "benchmark" in result.stdout
    assert "diagnose" in result.stdout
    assert "history" in result.stdout
    assert "interpret" in result.stdout
    assert "profile" in result.stdout
    assert "reproduce" in result.stdout
    assert "run" in result.stdout
    assert "show" in result.stdout
    assert "version" in result.stdout


def test_cli_run_missing_config_exits_nonzero(tmp_path: Path) -> None:
    missing_cfg = tmp_path / "does_not_exist.yaml"
    result = runner.invoke(app, ["run", "--config", str(missing_cfg)])
    assert result.exit_code == 1
    assert "not found" in result.output.lower()


def test_cli_run_config_directory_exits_nonzero(tmp_path: Path) -> None:
    result = runner.invoke(app, ["run", "--config", str(tmp_path)])
    assert result.exit_code == 1
    assert "not a regular file" in result.output.lower()


def test_cli_run_invalid_yaml_and_policy_exit_nonzero(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_syntax.yaml"
    bad_yaml.write_text("schema_version: [unclosed", encoding="utf-8")
    res_yaml = runner.invoke(app, ["run", "--config", str(bad_yaml)])
    assert res_yaml.exit_code == 1
    assert "ConfigValidationError" in res_yaml.output

    temporal_cfg = tmp_path / "temporal.yaml"
    _write_sample_config(temporal_cfg, dataset_path="unused.csv", strategy="temporal")
    res_temporal = runner.invoke(app, ["run", "--config", str(temporal_cfg)])
    assert res_temporal.exit_code == 1
    assert "ConfigValidationError" in res_temporal.output

    unknown_metric_cfg = tmp_path / "unknown_metric.yaml"
    _write_sample_config(
        unknown_metric_cfg,
        dataset_path="unused.csv",
        constraint_metric="totally_invalid_metric",
    )
    res_metric = runner.invoke(app, ["run", "--config", str(unknown_metric_cfg)])
    assert res_metric.exit_code == 1
    assert "ConfigValidationError" in res_metric.output


def test_cli_run_with_explicit_data_and_output_dir(tmp_path: Path) -> None:
    cfg_path = tmp_path / "run.yaml"
    out_dir = tmp_path / "custom_runs"
    _write_sample_config(cfg_path, dataset_path="ignored_when_data_flag_given.csv")

    result = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(cfg_path),
            "--data",
            str(FIXTURE_CSV),
            "--output-dir",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Suite ID:" in result.output
    assert "Dataset SHA-256:" in result.output
    assert "Final Test Evaluation" in result.output
    assert "Artifact Trust Notice:" in result.output

    suite_dirs = list(out_dir.glob("suite_*"))
    assert len(suite_dirs) == 1
    summary = load_suite_summary(suite_dirs[0] / "suite_summary.json")
    assert summary.selection.selected_experiment_id is not None
    assert summary.final_test_report is not None
    assert summary.final_test_report.split == "test"


def test_cli_run_omitting_data_resolves_relative_to_config_parent(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "configs"
    data_dir = cfg_dir / "data"
    out_dir = tmp_path / "runs"
    data_dir.mkdir(parents=True)
    local_csv = data_dir / "churn_copy.csv"
    shutil.copy2(FIXTURE_CSV, local_csv)

    cfg_path = cfg_dir / "experiment.yaml"
    _write_sample_config(cfg_path, dataset_path="data/churn_copy.csv")

    result = runner.invoke(
        app,
        ["run", "--config", str(cfg_path), "--output-dir", str(out_dir)],
    )
    assert result.exit_code == 0, result.output
    suite_dirs = list(out_dir.glob("suite_*"))
    assert len(suite_dirs) == 1
    assert (suite_dirs[0] / "suite_summary.json").is_file()


def test_cli_run_missing_data_file_exits_nonzero(tmp_path: Path) -> None:
    cfg_path = tmp_path / "run.yaml"
    _write_sample_config(cfg_path, dataset_path="missing.csv")

    result = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(cfg_path),
            "--data",
            str(tmp_path / "missing_override.csv"),
        ],
    )
    assert result.exit_code == 1
    assert "DatasetValidationError" in result.output


def test_cli_run_no_feasible_candidate_succeeds_and_skips_test(tmp_path: Path) -> None:
    cfg_path = tmp_path / "infeasible.yaml"
    out_dir = tmp_path / "runs"
    _write_sample_config(
        cfg_path,
        dataset_path=str(FIXTURE_CSV),
        constraint_threshold=0.999,
    )

    result = runner.invoke(
        app,
        ["run", "--config", str(cfg_path), "--output-dir", str(out_dir)],
    )
    assert result.exit_code == 0, result.output
    assert "Selected ID:     None" in result.output
    assert "Final Test Evaluation: skipped" in result.output


def test_cli_profile_command_outputs_report_and_saves_json(tmp_path: Path) -> None:
    out_json = tmp_path / "profile_report.json"
    result = runner.invoke(
        app,
        [
            "profile",
            "--data",
            str(FIXTURE_CSV),
            "--target",
            "churn",
            "--positive-class",
            "yes",
            "--output",
            str(out_json),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Dataset SHA-256:" in result.output
    assert "Leakage Scope:   full_dataset_pre_split" in result.output
    assert "UNOBSERVABLE_LEAKAGE_BLIND_SPOTS" in result.output
    assert "Limitations:" in result.output
    assert out_json.is_file()

    # Numeric positive-class parsing (e.g. 0/1 integer CSV target).
    num_csv = tmp_path / "numeric_target.csv"
    num_csv.write_text(
        "f1,f2,label\n" + "\n".join(f"{i * 0.1},{i % 3},{i % 2}" for i in range(30)) + "\n",
        encoding="utf-8",
    )
    num_res = runner.invoke(
        app,
        ["profile", "--data", str(num_csv), "--target", "label", "--positive-class", "1"],
    )
    assert num_res.exit_code == 0, num_res.output
    assert "positive_class=1" in num_res.output


def test_cli_profile_invalid_target_exits_nonzero(tmp_path: Path) -> None:
    res = runner.invoke(
        app,
        [
            "profile",
            "--data",
            str(FIXTURE_CSV),
            "--target",
            "nonexistent",
            "--positive-class",
            "yes",
        ],
    )
    assert res.exit_code == 1
    assert "DatasetValidationError" in res.output


def test_cli_history_show_and_reproduce_workflow(tmp_path: Path) -> None:
    out_dir = tmp_path / "tracked_runs"
    empty_hist = runner.invoke(app, ["history", "--output-dir", str(out_dir)])
    assert empty_hist.exit_code == 0
    assert "No tracking database found" in empty_hist.output

    cfg_path = tmp_path / "run.yaml"
    _write_sample_config(cfg_path, dataset_path=str(FIXTURE_CSV))
    run_res = runner.invoke(
        app,
        ["run", "--config", str(cfg_path), "--output-dir", str(out_dir)],
    )
    assert run_res.exit_code == 0, run_res.output

    hist_res = runner.invoke(app, ["history", "--output-dir", str(out_dir)])
    assert hist_res.exit_code == 0, hist_res.output
    assert "Suites (1 shown" in hist_res.output

    suite_dir = next(out_dir.glob("suite_*"))
    show_res = runner.invoke(app, ["show", suite_dir.name, "--output-dir", str(out_dir)])
    assert show_res.exit_code == 0, show_res.output
    assert suite_dir.name in show_res.output
    assert "preprocessing=" in show_res.output

    repro_res = runner.invoke(
        app,
        ["reproduce", str(suite_dir), "exp_001_logistic_regression"],
    )
    assert repro_res.exit_code == 0, repro_res.output
    assert "Reproducible:              True" in repro_res.output

    missing_show = runner.invoke(
        app,
        ["show", "suite_missing", "--output-dir", str(out_dir)],
    )
    assert missing_show.exit_code == 1
    assert "not found" in missing_show.output.lower()

    diag_json = tmp_path / "diag.json"
    diag_res = runner.invoke(
        app,
        [
            "diagnose",
            str(suite_dir),
            "exp_001_logistic_regression",
            "--output",
            str(diag_json),
        ],
    )
    assert diag_res.exit_code == 0, diag_res.output
    assert "Calibration:" in diag_res.output
    assert "Observations:" in diag_res.output
    assert "Hypotheses:" in diag_res.output
    assert "Limitations:" in diag_res.output
    assert diag_json.is_file()

    bench_json = tmp_path / "bench.json"
    bench_res = runner.invoke(
        app,
        [
            "benchmark",
            str(suite_dir),
            "exp_001_logistic_regression",
            "--warmup",
            "2",
            "--runs",
            "10",
            "--output",
            str(bench_json),
        ],
    )
    assert bench_res.exit_code == 0, bench_res.output
    assert "Baseline [joblib]:" in bench_res.output
    assert "Best Accepted Variant:" in bench_res.output
    assert bench_json.is_file()


def test_cli_interpret_and_agent_run(tmp_path: Path) -> None:
    interp_res = runner.invoke(
        app,
        [
            "interpret",
            "Build a customer churn classifier. Maximize recall while maintaining "
            "precision >= 75%, p95 inference latency <= 100 ms, and serialized "
            "model size <= 100 MB.",
            "--data",
            str(FIXTURE_CSV),
        ],
    )
    assert interp_res.exit_code == 0, interp_res.output
    assert "Objective:  maximize recall" in interp_res.output
    assert "Target:     churn" in interp_res.output
    assert "Requires Confirmation: True" in interp_res.output
    assert "precision >= 0.75" in interp_res.output

    cfg_path = tmp_path / "agent.yaml"
    out_dir = tmp_path / "agent_runs"
    _write_sample_config(cfg_path, dataset_path=str(FIXTURE_CSV))
    agent_res = runner.invoke(
        app,
        [
            "agent-run",
            "--config",
            str(cfg_path),
            "--output-dir",
            str(out_dir),
            "--max-iterations",
            "3",
        ],
    )
    assert agent_res.exit_code == 0, agent_res.output
    assert "Agent Planning (heuristic):" in agent_res.output
    suite_dir = next(out_dir.glob("suite_*"))
    assert (suite_dir / "decision_trace.json").is_file()


def test_cli_registry_predict_rollback_and_export(tmp_path: Path) -> None:
    import json

    import pandas as pd

    cfg_path = tmp_path / "reg.yaml"
    out_dir = tmp_path / "runs"
    reg_dir = tmp_path / "registry"
    _write_sample_config(cfg_path, dataset_path=str(FIXTURE_CSV))

    run_res = runner.invoke(
        app,
        ["run", "--config", str(cfg_path), "--output-dir", str(out_dir)],
    )
    assert run_res.exit_code == 0, run_res.output
    suite_dir = next(out_dir.glob("suite_*"))
    exp_dir = suite_dir / "experiments" / "exp_001_logistic_regression"

    r1 = runner.invoke(
        app,
        [
            "register",
            str(exp_dir),
            "--name",
            "churn-cli",
            "--registry-dir",
            str(reg_dir),
            "--promote",
        ],
    )
    assert r1.exit_code == 0, r1.output
    assert "churn-cli:v1 | stage=PRODUCTION" in r1.output

    r2 = runner.invoke(
        app,
        [
            "register",
            str(exp_dir),
            "--name",
            "churn-cli",
            "--registry-dir",
            str(reg_dir),
            "--promote",
        ],
    )
    assert r2.exit_code == 0, r2.output
    assert "churn-cli:v2 | stage=PRODUCTION" in r2.output

    ls_res = runner.invoke(
        app,
        ["models", "--name", "churn-cli", "--registry-dir", str(reg_dir)],
    )
    assert ls_res.exit_code == 0, ls_res.output
    assert "churn-cli:v1 | stage=ARCHIVED" in ls_res.output
    assert "churn-cli:v2 | stage=PRODUCTION" in ls_res.output

    rb_res = runner.invoke(
        app,
        ["rollback", "churn-cli", "--registry-dir", str(reg_dir)],
    )
    assert rb_res.exit_code == 0, rb_res.output
    assert "churn-cli:v1 -> PRODUCTION" in rb_res.output

    records = pd.read_csv(FIXTURE_CSV).drop(columns=["churn"]).head(2).to_dict(orient="records")
    in_file = tmp_path / "records.json"
    in_file.write_text(json.dumps(records), encoding="utf-8")
    out_pred = tmp_path / "pred.json"

    pred_res = runner.invoke(
        app,
        [
            "predict",
            "--name",
            "churn-cli",
            "--input",
            str(in_file),
            "--registry-dir",
            str(reg_dir),
            "--output",
            str(out_pred),
        ],
    )
    assert pred_res.exit_code == 0, pred_res.output
    assert out_pred.is_file()

    bundle_dir = tmp_path / "cli_bundle"
    exp_res = runner.invoke(
        app,
        [
            "export-bundle",
            "churn-cli",
            str(bundle_dir),
            "--registry-dir",
            str(reg_dir),
        ],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert (bundle_dir / "serve_predict.py").is_file()

    bundle_pred = runner.invoke(
        app,
        ["predict", "--bundle-dir", str(bundle_dir), "--input", str(in_file)],
    )
    assert bundle_pred.exit_code == 0, bundle_pred.output
    assert "churn-cli:v1" in bundle_pred.output
