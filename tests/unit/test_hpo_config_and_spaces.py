"""Unit tests for Phase 4 HPO configuration schemas, search bounds, and constraint math."""

import pytest

from neuroforge.domain import (
    ConfigValidationError,
    ConstraintSpec,
    EvaluationReport,
    HpoConfig,
    MetricValue,
    SearchParamSpec,
    TrainingError,
    load_run_config_from_yaml,
)
from neuroforge.ml import compute_optuna_constraint_violations, validate_model_params


def test_hpo_config_defaults_and_valid_custom_space() -> None:
    cfg = HpoConfig(
        enabled=True,
        max_trials_per_model=5,
        timeout_seconds_per_model=30.0,
        max_total_experiments=20,
        seed=99,
        custom_search_spaces={
            "random_forest": {
                "n_estimators": SearchParamSpec(param_type="int", low=20, high=120, step=20),
                "class_weight": SearchParamSpec(
                    param_type="categorical",
                    choices=[None, "balanced"],
                ),
            }
        },
    )
    assert cfg.enabled is True
    assert cfg.max_trials_per_model == 5


@pytest.mark.parametrize(
    "yaml_override",
    [
        "enabled: true\n  max_trials_per_model: 0",
        "enabled: true\n  max_trials_per_model: 101",
        "enabled: true\n  timeout_seconds_per_model: 0.0",
        "enabled: true\n  max_total_experiments: 301",
        "enabled: true\n  max_trials_per_model: true",
        (
            "enabled: true\n  custom_search_spaces:\n"
            "    random_forest:\n"
            "      n_estimators:\n"
            "        param_type: int\n"
            "        low: 10\n"
            "        high: 5000"
        ),
        (
            "enabled: true\n  custom_search_spaces:\n"
            "    logistic_regression:\n"
            "      max_iter:\n"
            "        param_type: int\n"
            "        low: 100\n"
            "        high: 500"
        ),
        (
            "enabled: true\n  custom_search_spaces:\n"
            "    logistic_regression:\n"
            "      C:\n"
            "        param_type: float\n"
            "        low: 0.0\n"
            "        high: 1.0\n"
            "        log: true"
        ),
    ],
)
def test_hpo_yaml_validation_rejects_unsafe_or_invalid_specs(yaml_override: str) -> None:
    yaml_text = f"""
schema_version: "1.0"
dataset:
  path: "d.csv"
  target: "churn"
  positive_class: "yes"
split:
  strategy: "stratified_random"
  acknowledge_iid: true
objective:
  metric: "recall"
  direction: "maximize"
hpo:
  {yaml_override}
"""
    with pytest.raises(ConfigValidationError):
        load_run_config_from_yaml(yaml_text)


def test_validate_model_params_enforces_allowlist_and_bounds() -> None:
    assert validate_model_params("logistic_regression", {"C": 1.5, "class_weight": "balanced"}) == {
        "C": 1.5,
        "class_weight": "balanced",
    }

    with pytest.raises(TrainingError, match="not allowlisted"):
        validate_model_params("random_forest", {"n_jobs": 64})

    with pytest.raises(TrainingError, match="outside"):
        validate_model_params("random_forest", {"n_estimators": 9999})

    with pytest.raises(TrainingError, match="must be an int"):
        validate_model_params("random_forest", {"max_depth": True})


def test_compute_optuna_constraint_violations_sign_convention() -> None:
    report = EvaluationReport(
        split="validation",
        positive_class="yes",
        threshold=0.5,
        metrics={
            "precision": MetricValue(name="precision", value=0.70),
            "recall": MetricValue(name="recall", value=0.80),
            "f1": MetricValue(name="f1", value=None, reason="undefined"),
        },
        confusion_matrix={"tn": 10, "fp": 3, "fn": 2, "tp": 7},
    )
    constraints = [
        ConstraintSpec(metric="precision", operator=">=", threshold=0.75),
        ConstraintSpec(metric="recall", operator=">=", threshold=0.80),
        ConstraintSpec(metric="recall", operator=">", threshold=0.80),
        ConstraintSpec(metric="f1", operator=">=", threshold=0.50),
    ]
    violations = compute_optuna_constraint_violations(report, constraints)
    assert violations[0] == pytest.approx(0.05)  # > 0 violated
    assert violations[1] == pytest.approx(0.0)  # <= 0 feasible
    assert violations[2] > 0.0  # strict > violated on equality
    assert violations[3] == 1.0  # None metric -> violated
