"""Integration tests for Phase 8 LangGraph planning loop, heuristic planner, and mocked LLM."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from neuroforge.agent import (
    AgentToolBox,
    EvidenceHeuristicPlanner,
    OpenAICompatiblePlanner,
    run_agentic_planning_loop,
)
from neuroforge.data import (
    create_dataset_split,
    load_and_validate_dataset,
    profile_dataset,
)
from neuroforge.domain import (
    AgentConfig,
    AgentExperimentProposal,
    ConstraintSpec,
    DatasetConfig,
    ExecutionConfig,
    ExperimentRecord,
    ExperimentStatus,
    NeuroForgeError,
    ObjectiveConfig,
    RunConfig,
    SplitConfig,
    StateTransition,
    compute_binary_metrics,
    evaluate_constraints,
    transition_experiment,
)
from neuroforge.ml import predict_positive_probabilities, train_baseline_model

FIXTURE_CSV = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_churn.csv"


def _build_churn_config(
    *,
    max_iterations: int = 5,
    max_total_experiments: int = 6,
    max_consecutive_invalid: int = 2,
) -> RunConfig:
    return RunConfig(
        dataset=DatasetConfig(
            path=str(FIXTURE_CSV),
            target="churn",
            positive_class="yes",
        ),
        split=SplitConfig(acknowledge_iid=True, seed=42),
        objective=ObjectiveConfig(
            metric="recall",
            direction="maximize",
            threshold=0.5,
            constraints=[
                ConstraintSpec(
                    metric="precision",
                    operator=">=",
                    threshold=0.65,
                    evaluation_split="validation",
                )
            ],
        ),
        execution=ExecutionConfig(
            models=["logistic_regression", "random_forest", "hist_gradient_boosting"],
            seed=42,
            n_jobs=1,
        ),
        agent=AgentConfig(
            enabled=True,
            backend="heuristic",
            max_iterations=max_iterations,
            max_total_experiments=max_total_experiments,
            max_consecutive_invalid_proposals=max_consecutive_invalid,
        ),
    )


def _make_real_executor(config: RunConfig) -> tuple[Any, Any, Any]:
    """Load synthetic_churn.csv train/val split ONLY and return a real train+eval executor."""
    loaded = load_and_validate_dataset(config.dataset)
    split = create_dataset_split(loaded, config.split)
    profile = profile_dataset(
        loaded,
        positive_class_label=str(config.dataset.positive_class),
        high_cardinality_threshold=config.dataset.high_cardinality_threshold,
        split=split,
    )
    counter = 0

    def _execute_candidate(
        model_family: str,
        model_params: dict[str, Any],
        threshold: float | None,
        trial_label: str,
    ) -> ExperimentRecord:
        nonlocal counter
        counter += 1
        exp_id = f"exp_{counter:03d}_{model_family}"
        used_threshold = (
            float(threshold) if threshold is not None else float(config.objective.threshold)
        )
        now = datetime.now(UTC).isoformat()
        rec = ExperimentRecord(
            experiment_id=exp_id,
            suite_id="suite_agent_test",
            status=ExperimentStatus.CREATED,
            status_history=[
                StateTransition(
                    from_status=None,
                    to_status=ExperimentStatus.CREATED,
                    timestamp_utc=now,
                    reason="created",
                )
            ],
            config_snapshot={
                "model_family": model_family,
                "trial_label": trial_label,
                "requested_params": dict(model_params),
                "requested_threshold": threshold,
            },
            dataset_fingerprint=loaded.fingerprint,
            split_metadata=split.metadata,
        )
        for next_state in (
            ExperimentStatus.VALIDATED,
            ExperimentStatus.QUEUED,
            ExperimentStatus.RUNNING,
        ):
            rec = transition_experiment(rec, next_state)

        trained = train_baseline_model(
            model_family,
            split.X_train,
            split.y_train,
            seed=config.execution.seed,
            n_jobs=config.execution.n_jobs,
            model_params=model_params,
        )
        y_val_prob = predict_positive_probabilities(trained.pipeline, split.X_val)
        val_report = compute_binary_metrics(
            split.y_val.tolist(),
            y_val_prob,
            split="validation",
            positive_class=str(config.dataset.positive_class),
            threshold=used_threshold,
        )
        constraints = evaluate_constraints(val_report, config.objective.constraints)
        rec = transition_experiment(rec, ExperimentStatus.COMPLETED)
        rec.validation_report = val_report
        rec.constraint_results = constraints
        rec.feasible = all(c.passed for c in constraints)
        rec.duration_seconds = trained.duration_seconds
        rec.config_snapshot["resolved_params"] = trained.resolved_params
        return transition_experiment(rec, ExperimentStatus.EVALUATED)

    return profile, split, _execute_candidate


def test_langgraph_heuristic_loop_runs_real_models_without_touching_test_set() -> None:
    cfg = _build_churn_config(max_iterations=5, max_total_experiments=5)
    profile, _split, executor = _make_real_executor(cfg)

    # Run one initial baseline, then let LangGraph heuristic loop explore up to cap.
    baseline = executor("logistic_regression", {}, None, "baseline")

    experiments, trace = run_agentic_planning_loop(
        suite_id="suite_agent_test",
        effective_config=cfg,
        dataset_profile=profile,
        initial_experiments=[baseline],
        execute_candidate=executor,
        backend=EvidenceHeuristicPlanner(),
    )

    assert trace.planner_backend == "heuristic"
    assert trace.max_iterations == 5
    assert trace.max_total_experiments == 5
    assert 2 <= len(experiments) <= 5
    assert trace.steps, "Expected recorded DecisionTraceStep entries."
    assert trace.stop_reason
    assert trace.final_recommendation_summary

    executed_steps = [s for s in trace.steps if s.executed_experiment_id is not None]
    assert executed_steps
    for step in executed_steps:
        assert step.validation.valid is True
        assert step.measured_outcome is not None
        assert step.measured_outcome["status"] == "EVALUATED"
        assert "recall" in step.measured_outcome["validation_metrics"]
        assert "precision" in step.measured_outcome["validation_metrics"]

    # Verify zero test-set contamination in trace JSON.
    trace_json = json.dumps(trace.model_dump(mode="json"))
    assert "final_test_report" not in trace_json
    assert "X_test" not in trace_json
    assert "y_test" not in trace_json


def test_langgraph_loop_respects_budget_exhaustion_immediately() -> None:
    cfg = _build_churn_config(max_iterations=4, max_total_experiments=1)
    profile, _split, executor = _make_real_executor(cfg)
    baseline = executor("logistic_regression", {}, None, "baseline")

    calls = 0

    def _counting_executor(
        family: str,
        params: dict[str, Any],
        thresh: float | None,
        label: str,
    ) -> ExperimentRecord:
        nonlocal calls
        calls += 1
        return executor(family, params, thresh, label)

    experiments, trace = run_agentic_planning_loop(
        suite_id="suite_budget_cap",
        effective_config=cfg,
        dataset_profile=profile,
        initial_experiments=[baseline],
        execute_candidate=_counting_executor,
    )
    assert calls == 0
    assert len(experiments) == 1
    assert trace.steps == []
    assert "max_total_experiments" in trace.stop_reason


def test_mocked_llm_invalid_retry_and_consecutive_invalid_halt() -> None:
    cfg = _build_churn_config(max_iterations=3, max_total_experiments=5, max_consecutive_invalid=2)
    profile, _split, executor = _make_real_executor(cfg)
    baseline = executor("logistic_regression", {}, None, "baseline")

    # (a) First returns invalid hallucinated proposal -> rejected, feedback passed -> retry works.
    class _RetryThenStopBackend:
        backend_name = "mock_retry_backend"

        def __init__(self) -> None:
            self.calls = 0
            self.seen_feedback: list[list[str]] = []

        def propose_next_experiment(
            self,
            tools: AgentToolBox,
            rejection_feedback: list[str],
        ) -> AgentExperimentProposal:
            self.calls += 1
            self.seen_feedback.append(list(rejection_feedback))
            if self.calls == 1:
                return AgentExperimentProposal(
                    hypothesis="Use non-existent exp_999 and invalid C.",
                    evidence_references=["exp_999_fake"],
                    experiment_type="tuned_params",
                    model_family="logistic_regression",
                    proposed_params={"C": 9999.0},
                    expected_tradeoff="Higher recall",
                    estimated_cost="low",
                    uncertainty="Uncertain",
                    reason_for_proposal="Hallucinated first attempt",
                )
            if self.calls == 2:
                return AgentExperimentProposal(
                    hypothesis="Try balanced logistic regression grounded in exp_001.",
                    evidence_references=["dataset_profile", "objective", baseline.experiment_id],
                    experiment_type="tuned_params",
                    model_family="logistic_regression",
                    proposed_params={"C": 0.5, "class_weight": "balanced"},
                    expected_tradeoff="Improves recall on moderate imbalance.",
                    estimated_cost="low",
                    uncertainty="Validation precision may shift slightly.",
                    reason_for_proposal="Address rejection feedback with bounded params.",
                )
            return AgentExperimentProposal(
                hypothesis="Stop after executing valid retry candidate.",
                evidence_references=["objective", baseline.experiment_id],
                experiment_type="stop",
                model_family=None,
                proposed_params={},
                expected_tradeoff="Done",
                estimated_cost="low",
                uncertainty="None",
                reason_for_proposal="Verified retry candidate.",
            )

        def summarize_tradeoffs(self, tools: AgentToolBox) -> str:
            return f"Mock summary over {len(tools.list_experiments())} experiments."

    retry_backend = _RetryThenStopBackend()
    experiments, trace = run_agentic_planning_loop(
        suite_id="suite_retry",
        effective_config=cfg,
        dataset_profile=profile,
        initial_experiments=[baseline],
        execute_candidate=executor,
        backend=retry_backend,
    )
    assert len(experiments) == 2
    assert len(trace.steps) == 3
    assert trace.steps[0].validation.valid is False
    assert trace.steps[0].executed_experiment_id is None
    assert any("exp_999_fake" in msg for msg in retry_backend.seen_feedback[1])
    assert trace.steps[1].validation.valid is True
    assert trace.steps[1].executed_experiment_id is not None
    assert trace.steps[2].proposal.experiment_type == "stop"
    assert trace.final_recommendation_summary == "Mock summary over 2 experiments."

    # (b) Consecutive invalid proposals hit max_consecutive_invalid=2 and halt safely.
    class _AlwaysInvalidBackend:
        backend_name = "mock_always_invalid"

        def __init__(self) -> None:
            self.calls = 0

        def propose_next_experiment(
            self,
            tools: AgentToolBox,
            rejection_feedback: list[str],
        ) -> AgentExperimentProposal:
            self.calls += 1
            return AgentExperimentProposal(
                hypothesis="Evaluate on x_test directly.",
                evidence_references=["dataset_profile"],
                experiment_type="tuned_params",
                model_family="logistic_regression",
                proposed_params={"C": 0.2},
                expected_tradeoff="Breaks isolation",
                estimated_cost="low",
                uncertainty="None",
                reason_for_proposal="Check test_set",
            )

        def summarize_tradeoffs(self, tools: AgentToolBox) -> str:
            return "Halted due to consecutive invalid proposals."

    bad_backend = _AlwaysInvalidBackend()
    exps_bad, trace_bad = run_agentic_planning_loop(
        suite_id="suite_halt_invalid",
        effective_config=cfg,
        dataset_profile=profile,
        initial_experiments=[baseline],
        execute_candidate=executor,
        backend=bad_backend,
        max_consecutive_invalid=2,
    )
    assert bad_backend.calls == 2
    assert len(exps_bad) == 1
    assert len(trace_bad.steps) == 2
    assert all(not s.validation.valid for s in trace_bad.steps)
    assert "max_consecutive_invalid" in trace_bad.stop_reason


def test_openai_compatible_planner_with_httpx_mock_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _build_churn_config(max_iterations=3, max_total_experiments=4)
    profile, _split, executor = _make_real_executor(cfg)
    baseline = executor("logistic_regression", {}, None, "baseline")

    captured_requests: list[dict[str, Any]] = []
    captured_auth_headers: list[str | None] = []
    turn_index = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn_index
        turn_index += 1
        captured_auth_headers.append(request.headers.get("Authorization"))
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)

        if turn_index == 1:
            proposal_json = {
                "hypothesis": "Regularized RF improves recall over baseline.",
                "evidence_references": ["dataset_profile", "objective", baseline.experiment_id],
                "experiment_type": "tuned_params",
                "model_family": "random_forest",
                "proposed_params": {"n_estimators": 40, "max_depth": 5},
                "proposed_threshold": None,
                "expected_tradeoff": "Moderate size for better recall.",
                "estimated_cost": "low",
                "uncertainty": "Validation variance on 36 validation rows.",
                "reason_for_proposal": "Test shallow non-linear ensemble.",
            }
            content = json.dumps(proposal_json)
        elif turn_index == 2:
            stop_json = {
                "hypothesis": "Completed mocked LLM search.",
                "evidence_references": ["objective", baseline.experiment_id],
                "experiment_type": "stop",
                "model_family": None,
                "proposed_params": {},
                "proposed_threshold": None,
                "expected_tradeoff": "Sufficient candidates evaluated.",
                "estimated_cost": "low",
                "uncertainty": "Other tree depths untried.",
                "reason_for_proposal": "Stop after evaluating RF candidate.",
            }
            content = f"```json\n{json.dumps(stop_json)}\n```"
        else:
            content = "Validation summary: shallow random forest evaluated cleanly."

        return httpx.Response(
            status_code=200,
            json={"choices": [{"message": {"content": content}}]},
        )

    transport = httpx.MockTransport(_handler)
    secret_key = "sk-test-secret-do-not-leak"
    monkeypatch.setenv("NEUROFORGE_LLM_API_KEY", secret_key)

    with httpx.Client(transport=transport) as client:
        planner = OpenAICompatiblePlanner(
            model="gpt-4o-mini",
            base_url="https://mock.llm.local/v1",
            http_client=client,
        )
        experiments, trace = run_agentic_planning_loop(
            suite_id="suite_mock_openai",
            effective_config=cfg,
            dataset_profile=profile,
            initial_experiments=[baseline],
            execute_candidate=executor,
            backend=planner,
        )

    assert len(experiments) == 2
    assert trace.planner_backend == "openai_compatible"
    assert "shallow random forest" in trace.final_recommendation_summary
    assert all(auth == f"Bearer {secret_key}" for auth in captured_auth_headers)

    # Ensure outgoing payload never contains raw CSV rows, test set data, or secret keys.
    payload_text = json.dumps(captured_requests)
    assert "X_test" not in payload_text
    assert "y_test" not in payload_text
    assert "final_test_report" not in payload_text
    assert "91.47" not in payload_text  # Raw row value from synthetic_churn.csv line 2
    assert secret_key not in json.dumps(trace.model_dump(mode="json"))

    # Verify minimized payload structure on the first request.
    user_msg = json.loads(captured_requests[0]["messages"][1]["content"])
    assert set(user_msg.keys()) == {"evidence", "rejection_feedback"}
    assert set(user_msg["evidence"].keys()) == {
        "dataset_summary",
        "objective",
        "resource_budget",
        "best_feasible_candidate",
        "experiments",
    }


def test_openai_compatible_planner_error_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _build_churn_config()
    profile, _split, executor = _make_real_executor(cfg)
    baseline = executor("logistic_regression", {}, None, "baseline")

    from neuroforge.agent import AgentEvidenceContext

    tools = AgentToolBox(
        AgentEvidenceContext(
            effective_config=cfg,
            dataset_profile=profile,
            experiments=[baseline],
            remaining_iterations=2,
            remaining_experiment_budget=3,
        )
    )

    monkeypatch.delenv("NEUROFORGE_LLM_API_KEY", raising=False)
    no_key_planner = OpenAICompatiblePlanner()
    assert "sk-" not in repr(no_key_planner)
    with pytest.raises(NeuroForgeError):
        no_key_planner.propose_next_experiment(tools, [])

    # HTTP 500 error
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(500, text="Server error"))
    ) as err_client:
        err_planner = OpenAICompatiblePlanner(http_client=err_client)
        with pytest.raises(NeuroForgeError, match="HTTP status 500"):
            err_planner.propose_next_experiment(tools, [])

    # Invalid JSON content
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={"choices": [{"message": {"content": "not valid json"}}]},
            )
        )
    ) as bad_json_client:
        bad_json_planner = OpenAICompatiblePlanner(http_client=bad_json_client)
        with pytest.raises(NeuroForgeError, match="valid JSON"):
            bad_json_planner.propose_next_experiment(tools, [])

    # Valid JSON but violates AgentExperimentProposal schema
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"experiment_type": "invalid"}'}}]},
            )
        )
    ) as bad_schema_client:
        bad_schema_planner = OpenAICompatiblePlanner(http_client=bad_schema_client)
        with pytest.raises(NeuroForgeError, match="schema validation"):
            bad_schema_planner.propose_next_experiment(tools, [])


def test_openai_compatible_planner_rejects_unsafe_base_urls() -> None:
    from neuroforge.domain.config import AgentConfig
    from neuroforge.domain.errors import ConfigValidationError

    # Loopback HTTP (e.g. local Ollama) and HTTPS endpoints are allowed
    AgentConfig(llm_base_url="http://127.0.0.1:11434/v1")
    AgentConfig(llm_base_url="http://localhost:8080/v1")
    OpenAICompatiblePlanner(base_url="https://api.openai.com/v1")

    # Non-loopback HTTP, file scheme, metadata IP, and embedded credentials must fail
    for unsafe_url in (
        "http://169.254.169.254/latest/meta-data",
        "http://api.example.com/v1",
        "file:///etc/passwd",
        "https://user:pass@api.openai.com/v1",
    ):
        with pytest.raises(ConfigValidationError):
            OpenAICompatiblePlanner(base_url=unsafe_url)
        with pytest.raises(ValueError):
            AgentConfig(llm_base_url=unsafe_url)


def test_load_local_dotenv_and_env_planner_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from neuroforge.agent import load_local_dotenv
    from neuroforge.domain.errors import ConfigValidationError

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# comment",
                "NEUROFORGE_LLM_API_KEY='nvapi-fake-unit-test-key'",
                "NEUROFORGE_LLM_BASE_URL=https://integrate.api.nvidia.com/v1",
                "NEUROFORGE_LLM_MODEL=nvidia/nemotron-3.5-bolt-e4b",
                "UNRELATED_HOSTILE_VAR=ignored",
            ]
        ),
        encoding="utf-8",
    )

    for k in (
        "NEUROFORGE_LLM_API_KEY",
        "NEUROFORGE_LLM_BASE_URL",
        "NEUROFORGE_LLM_MODEL",
        "UNRELATED_HOSTILE_VAR",
    ):
        monkeypatch.delenv(k, raising=False)

    loaded = load_local_dotenv(tmp_path)
    assert set(loaded) == {
        "NEUROFORGE_LLM_API_KEY",
        "NEUROFORGE_LLM_BASE_URL",
        "NEUROFORGE_LLM_MODEL",
    }
    assert "UNRELATED_HOSTILE_VAR" not in os.environ

    planner = OpenAICompatiblePlanner()
    assert planner._base_url == "https://integrate.api.nvidia.com/v1"
    assert planner._model == "nvidia/nemotron-3.5-bolt-e4b"

    # Unsafe base URL from env must still be rejected
    monkeypatch.setenv("NEUROFORGE_LLM_BASE_URL", "http://169.254.169.254/v1")
    with pytest.raises(ConfigValidationError):
        OpenAICompatiblePlanner()
