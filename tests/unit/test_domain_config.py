"""Unit tests for Phase 1 domain configuration validation and domain import boundaries."""

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from neuroforge.domain import (
    SCHEMA_VERSION,
    SUPPORTED_MODEL_FAMILIES,
    SUPPORTED_PREDICTIVE_METRICS,
    ConfigValidationError,
    ConstraintSpec,
    DatasetConfig,
    ExecutionConfig,
    ObjectiveConfig,
    RunConfig,
    SplitConfig,
    load_run_config_from_yaml,
    validate_run_config,
)

VALID_YAML = """
schema_version: "1.0"

dataset:
  path: "data/churn.csv"
  target: "churn"
  positive_class: "yes"
  max_file_size_mb: 100.0
  max_rows: 200000
  high_cardinality_threshold: 50

split:
  strategy: "stratified_random"
  train_ratio: 0.70
  val_ratio: 0.15
  test_ratio: 0.15
  seed: 42
  acknowledge_iid: true

objective:
  metric: "recall"
  direction: "maximize"
  threshold: 0.5
  constraints:
    - metric: "precision"
      operator: ">="
      threshold: 0.75
      evaluation_split: "validation"

execution:
  models:
    - "logistic_regression"
    - "random_forest"
    - "hist_gradient_boosting"
  seed: 42
  concurrency: 1
  n_jobs: 2
  output_dir: "runs"
"""


def _base_config_dict() -> dict:
    return {
        "schema_version": "1.0",
        "dataset": {
            "path": "data/churn.csv",
            "target": "churn",
            "positive_class": "yes",
        },
        "split": {
            "strategy": "stratified_random",
            "train_ratio": 0.70,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
            "seed": 42,
            "acknowledge_iid": True,
        },
        "objective": {
            "metric": "recall",
            "direction": "maximize",
            "threshold": 0.5,
            "constraints": [
                {
                    "metric": "precision",
                    "operator": ">=",
                    "threshold": 0.75,
                    "evaluation_split": "validation",
                }
            ],
        },
        "execution": {
            "models": ["logistic_regression", "random_forest", "hist_gradient_boosting"],
            "seed": 42,
            "concurrency": 1,
            "n_jobs": 2,
            "output_dir": "runs",
        },
    }


def test_domain_layer_has_no_forbidden_imports() -> None:
    domain_dir = Path(__file__).resolve().parents[2] / "src" / "neuroforge" / "domain"
    forbidden_roots = {
        "sklearn",
        "scikit_learn",
        "pandas",
        "numpy",
        "joblib",
        "typer",
        "os",
        "pathlib",
        "shutil",
        "io",
    }
    py_files = sorted(domain_dir.glob("*.py"))
    assert py_files, "Expected Python modules in src/neuroforge/domain"

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_roots, f"{py_file.name} imports forbidden {root}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden_roots, f"{py_file.name} imports forbidden {root}"


def test_load_valid_run_config_from_yaml() -> None:
    cfg = load_run_config_from_yaml(VALID_YAML)
    assert cfg.schema_version == SCHEMA_VERSION
    assert cfg.dataset.path == "data/churn.csv"
    assert cfg.dataset.positive_class == "yes"
    assert cfg.split.strategy == "stratified_random"
    assert cfg.split.acknowledge_iid is True
    assert cfg.objective.metric == "recall"
    assert cfg.objective.threshold == 0.5
    assert len(cfg.objective.constraints) == 1
    assert cfg.execution.models == list(SUPPORTED_MODEL_FAMILIES)
    assert cfg.execution.concurrency == 1


def test_run_config_is_frozen_and_forbids_extra_fields() -> None:
    cfg = load_run_config_from_yaml(VALID_YAML)
    with pytest.raises(ValidationError):
        cfg.schema_version = "2.0"  # type: ignore[misc]

    raw = _base_config_dict()
    raw["unknown_top_level"] = 123
    with pytest.raises(ConfigValidationError):
        validate_run_config(raw)

    raw2 = _base_config_dict()
    raw2["dataset"]["unexpected"] = True
    with pytest.raises(ConfigValidationError):
        validate_run_config(raw2)


@pytest.mark.parametrize("pos_val", ["yes", 1, 0, 1.5, True, False])
def test_dataset_positive_class_preserves_type(pos_val: str | int | float | bool) -> None:
    ds = DatasetConfig(path="data.csv", target="label", positive_class=pos_val)
    assert ds.positive_class == pos_val
    assert type(ds.positive_class) is type(pos_val)


@pytest.mark.parametrize("bad_pos", ["", "   ", float("nan"), float("inf"), None, [1]])
def test_dataset_rejects_invalid_positive_class(bad_pos: object) -> None:
    with pytest.raises(ValidationError):
        DatasetConfig(path="data.csv", target="label", positive_class=bad_pos)  # type: ignore[arg-type]


def test_dataset_guardrails_reject_bools_and_nonpositive_limits() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig(path="  ", target="label", positive_class=1)
    with pytest.raises(ValidationError):
        DatasetConfig(path="data.csv", target="", positive_class=1)
    with pytest.raises(ValidationError):
        DatasetConfig(path="data.csv", target="label", positive_class=1, max_file_size_mb=0.0)
    with pytest.raises(ValidationError):
        DatasetConfig(path="data.csv", target="label", positive_class=1, max_rows=0)
    with pytest.raises(ValidationError):
        DatasetConfig(path="data.csv", target="label", positive_class=1, max_rows=True)
    with pytest.raises(ValidationError):
        DatasetConfig(
            path="data.csv", target="label", positive_class=1, high_cardinality_threshold=0
        )


def test_split_config_valid_ratios_and_tolerance() -> None:
    split = SplitConfig(
        strategy="stratified_random",
        train_ratio=0.3333333,
        val_ratio=0.3333333,
        test_ratio=0.3333334,
        seed=7,
        acknowledge_iid=True,
    )
    assert split.seed == 7


@pytest.mark.parametrize(
    "ratios",
    [
        (0.5, 0.3, 0.3),
        (0.7, 0.15, 0.15001),
        (0.0, 0.5, 0.5),
        (-0.1, 0.6, 0.5),
        (float("nan"), 0.5, 0.5),
    ],
)
def test_split_config_rejects_invalid_ratios(ratios: tuple[float, float, float]) -> None:
    with pytest.raises(ValidationError):
        SplitConfig(
            train_ratio=ratios[0],
            val_ratio=ratios[1],
            test_ratio=ratios[2],
            acknowledge_iid=True,
        )


@pytest.mark.parametrize("bad_strategy", ["temporal", "group"])
def test_split_config_rejects_temporal_and_group_with_clear_d019_message(
    bad_strategy: str,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        SplitConfig(strategy=bad_strategy, acknowledge_iid=True)
    msg = str(exc_info.value).lower()
    assert bad_strategy in msg
    assert "phase 1" in msg
    assert "silently fall back" in msg


def test_split_config_rejects_unknown_strategy_and_unacknowledged_iid() -> None:
    with pytest.raises(ValidationError):
        SplitConfig(strategy="kfold", acknowledge_iid=True)

    with pytest.raises(ValidationError) as exc_info:
        SplitConfig(strategy="stratified_random", acknowledge_iid=False)
    assert "acknowledge_iid" in str(exc_info.value)

    with pytest.raises(ValidationError):
        SplitConfig(strategy="stratified_random")


def test_objective_and_constraint_validation() -> None:
    for metric in SUPPORTED_PREDICTIVE_METRICS:
        obj = ObjectiveConfig(metric=metric, direction="minimize", threshold=0.0)
        assert obj.metric == metric
    ObjectiveConfig(metric="f1", threshold=1.0)

    with pytest.raises(ValidationError):
        ObjectiveConfig(metric="log_loss")
    with pytest.raises(ValidationError):
        ObjectiveConfig(metric="recall", direction="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ObjectiveConfig(metric="recall", threshold=-0.01)
    with pytest.raises(ValidationError):
        ObjectiveConfig(metric="recall", threshold=1.01)
    with pytest.raises(ValidationError):
        ObjectiveConfig(metric="recall", threshold=float("nan"))
    with pytest.raises(ValidationError):
        ObjectiveConfig(metric="recall", threshold=True)


@pytest.mark.parametrize(
    "op_metric",
    [
        "p95_inference_latency_ms",
        "serialized_model_size_mb",
        "peak_memory_mb",
        "cold_start_ms",
    ],
)
def test_constraint_accepts_operational_metrics_in_phase7(op_metric: str) -> None:
    constraint = ConstraintSpec(
        metric=op_metric,
        operator="<=",
        threshold=100.0,
        evaluation_split="benchmark",
    )
    assert constraint.metric == op_metric
    assert constraint.evaluation_split == "benchmark"


def test_constraint_rejects_test_split_and_invalid_values() -> None:
    with pytest.raises(ValidationError) as exc_info:
        ConstraintSpec(metric="precision", operator=">=", threshold=0.8, evaluation_split="test")
    assert "test" in str(exc_info.value).lower()

    with pytest.raises(ValidationError):
        ConstraintSpec(metric="precision", operator=">=", threshold=0.8, evaluation_split="train")

    with pytest.raises(ValidationError):
        ConstraintSpec(metric="unknown_metric", operator=">=", threshold=0.8)

    with pytest.raises(ValidationError):
        ConstraintSpec(metric="precision", operator=">=", threshold=float("inf"))


def test_execution_config_validation() -> None:
    exe = ExecutionConfig(models=["random_forest"], n_jobs=1)
    assert exe.models == ["random_forest"]

    with pytest.raises(ValidationError):
        ExecutionConfig(models=[])
    with pytest.raises(ValidationError):
        ExecutionConfig(models=["logistic_regression", "logistic_regression"])
    with pytest.raises(ValidationError):
        ExecutionConfig(models=["xgboost"])
    with pytest.raises(ValidationError) as exc_info:
        ExecutionConfig(concurrency=2)
    assert "concurrency must be 1" in str(exc_info.value)
    with pytest.raises(ValidationError):
        ExecutionConfig(concurrency=True)
    with pytest.raises(ValidationError):
        ExecutionConfig(n_jobs=0)
    with pytest.raises(ValidationError):
        ExecutionConfig(output_dir="   ")


def test_schema_version_and_yaml_error_handling() -> None:
    raw = _base_config_dict()
    raw["schema_version"] = "2.0"
    with pytest.raises(ConfigValidationError):
        validate_run_config(raw)

    with pytest.raises(ConfigValidationError):
        load_run_config_from_yaml("dataset: [unclosed")

    with pytest.raises(ConfigValidationError):
        load_run_config_from_yaml("")

    with pytest.raises(ConfigValidationError):
        load_run_config_from_yaml("- item1\n- item2\n")

    with pytest.raises(ConfigValidationError):
        load_run_config_from_yaml(123)  # type: ignore[arg-type]

    # Temporal YAML wraps cleanly as ConfigValidationError
    bad_yaml = VALID_YAML.replace('strategy: "stratified_random"', 'strategy: "temporal"')
    with pytest.raises(ConfigValidationError) as exc_info:
        load_run_config_from_yaml(bad_yaml)
    assert "temporal" in str(exc_info.value)

    # Confirm RunConfig is instantiable directly too
    parsed = RunConfig.model_validate(_base_config_dict())
    assert parsed.execution.n_jobs == 2
