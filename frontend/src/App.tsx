import React, { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "./api";
import {
  BenchmarkBars,
  CalibrationPlot,
  CurveSvgChart,
  ParetoScatterChart,
} from "./components/Charts";
import type {
  ConstraintSpec,
  DatasetDiscoveryItem,
  DatasetProfileReport,
  ExperimentRecord,
  HealthResponse,
  JobStatusRecord,
  ObjectiveDraftProposal,
  PredictionResult,
  RegisteredModelVersion,
  SuiteDetailResponse,
  SuiteListItem,
} from "./types";

type TabId = "launch" | "suites" | "diagnostics" | "trace" | "registry";

const fmtNum = (val: number | null | undefined, digits = 4): string =>
  val === null || val === undefined || !Number.isFinite(val) ? "null" : val.toFixed(digits);

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabId>("launch");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [datasets, setDatasets] = useState<DatasetDiscoveryItem[]>([]);
  const [suites, setSuites] = useState<SuiteListItem[]>([]);
  const [selectedSuiteId, setSelectedSuiteId] = useState<string>("");
  const [suiteDetail, setSuiteDetail] = useState<SuiteDetailResponse | null>(null);
  const [selectedExpId, setSelectedExpId] = useState<string>("");
  const [jobs, setJobs] = useState<JobStatusRecord[]>([]);
  const [registryModels, setRegistryModels] = useState<RegisteredModelVersion[]>([]);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  // Launchpad state
  const [datasetPath, setDatasetPath] = useState<string>("tests/fixtures/synthetic_churn.csv");
  const [targetCol, setTargetCol] = useState<string>("churn");
  const [positiveClass, setPositiveClass] = useState<string>("yes");
  const [objectivePrompt, setObjectivePrompt] = useState<string>(
    "Build a customer churn classifier. Maximize recall while maintaining precision >= 70% and p95 inference latency <= 100 ms.",
  );
  const [draft, setDraft] = useState<ObjectiveDraftProposal | null>(null);
  const [metric, setMetric] = useState<string>("recall");
  const [direction, setDirection] = useState<"maximize" | "minimize">("maximize");
  const [constraints, setConstraints] = useState<ConstraintSpec[]>([
    { metric: "precision", operator: ">=", threshold: 0.7, evaluation_split: "validation" },
    {
      metric: "p95_inference_latency_ms",
      operator: "<=",
      threshold: 100,
      evaluation_split: "benchmark",
    },
  ]);
  const [selectedModels, setSelectedModels] = useState<string[]>([
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting",
  ]);
  const [ackIid, setAckIid] = useState<boolean>(true);
  const [benchmarkEnabled, setBenchmarkEnabled] = useState<boolean>(true);
  const [tuneThreshold, setTuneThreshold] = useState<boolean>(false);
  const [hpoEnabled, setHpoEnabled] = useState<boolean>(false);
  const [agentEnabled, setAgentEnabled] = useState<boolean>(true);
  const [maxIterations, setMaxIterations] = useState<number>(4);
  const [liveProfile, setLiveProfile] = useState<DatasetProfileReport | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  // Registry / inference state
  const [regModelName, setRegModelName] = useState<string>("churn-classifier");
  const [regRuntime, setRegRuntime] = useState<"auto" | "joblib" | "onnx_runtime">("auto");
  const [regPromote, setRegPromote] = useState<boolean>(true);
  const [selectedPredictModel, setSelectedPredictModel] = useState<string>("");
  const [inferValues, setInferValues] = useState<Record<string, string>>({});
  const [predictionOut, setPredictionOut] = useState<PredictionResult | null>(null);

  const refreshAll = useCallback(async () => {
    try {
      const [h, ds, s, j, reg] = await Promise.all([
        api.health(),
        api.datasets(),
        api.suites(),
        api.jobs(),
        api.registryList(),
      ]);
      setHealth(h);
      setDatasets(ds);
      if (ds.length > 0 && !ds.some((d) => d.relative_path === datasetPath)) {
        const churn = ds.find((d) => d.name.includes("churn")) ?? ds[0];
        setDatasetPath(churn.relative_path);
      }
      setSuites(s);
      if (s.length > 0 && !selectedSuiteId) {
        setSelectedSuiteId(s[0].suite_id);
      }
      setJobs(j);
      setRegistryModels(reg);
      if (reg.length > 0 && !selectedPredictModel) {
        setSelectedPredictModel(reg[0].model_name);
      }
      setErrorBanner(null);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    }
  }, [datasetPath, selectedPredictModel, selectedSuiteId]);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  useEffect(() => {
    if (!selectedSuiteId) {
      setSuiteDetail(null);
      return;
    }
    let cancelled = false;
    api
      .suiteDetail(selectedSuiteId)
      .then((detail) => {
        if (cancelled) return;
        setSuiteDetail(detail);
        const preferred =
          detail.summary.selection.selected_experiment_id ??
          detail.experiments[0]?.experiment_id ??
          "";
        setSelectedExpId(preferred);
      })
      .catch((err) => {
        if (!cancelled) {
          setErrorBanner(err instanceof Error ? err.message : String(err));
        }
      });
    return () => {
      cancelled = true;
    };
  }, [selectedSuiteId]);

  // Poll active background jobs every 1.2s until complete
  useEffect(() => {
    const hasPending = jobs.some((j) => j.status === "QUEUED" || j.status === "RUNNING");
    if (!hasPending) return;
    const timer = window.setInterval(async () => {
      try {
        const updatedJobs = await api.jobs();
        setJobs(updatedJobs);
        const finished = updatedJobs.find(
          (j) =>
            j.status === "SUCCEEDED" &&
            j.suite_id &&
            !suites.some((s) => s.suite_id === j.suite_id),
        );
        if (finished?.suite_id) {
          const updatedSuites = await api.suites();
          setSuites(updatedSuites);
          setSelectedSuiteId(finished.suite_id);
          const reg = await api.registryList();
          setRegistryModels(reg);
        }
      } catch {
        // Ignore transient poll error
      }
    }, 1200);
    return () => window.clearInterval(timer);
  }, [jobs, suites]);

  const activeExperiment: ExperimentRecord | null = useMemo(() => {
    if (!suiteDetail) return null;
    return (
      suiteDetail.experiments.find((e) => e.experiment_id === selectedExpId) ??
      suiteDetail.experiments[0] ??
      null
    );
  }, [selectedExpId, suiteDetail]);

  const activeProdModel: RegisteredModelVersion | null = useMemo(() => {
    if (!selectedPredictModel) return null;
    const matches = registryModels.filter((m) => m.model_name === selectedPredictModel);
    return matches.find((m) => m.stage === "PRODUCTION") ?? matches[matches.length - 1] ?? null;
  }, [registryModels, selectedPredictModel]);

  useEffect(() => {
    if (!activeProdModel) return;
    setInferValues((prev) => {
      const next: Record<string, string> = {};
      for (const f of activeProdModel.feature_schema) {
        if (prev[f.name] !== undefined) {
          next[f.name] = prev[f.name];
        } else if (f.role === "numeric") {
          next[f.name] = "12";
        } else if (f.role === "boolean") {
          next[f.name] = "false";
        } else {
          next[f.name] = "standard";
        }
      }
      return next;
    });
  }, [activeProdModel]);

  const handleInterpret = async () => {
    setBusyAction("interpret");
    setErrorBanner(null);
    try {
      const res = await api.interpretObjective({
        objective_text: objectivePrompt,
        dataset_path: datasetPath,
      });
      setDraft(res);
      setMetric(res.objective_metric);
      setDirection(res.direction);
      if (res.target_guess) setTargetCol(res.target_guess);
      if (res.positive_class_guess) setPositiveClass(res.positive_class_guess);
      setConstraints(res.constraints);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleProfile = async () => {
    setBusyAction("profile");
    setErrorBanner(null);
    try {
      const rep = await api.profileDataset({
        dataset_path: datasetPath,
        target: targetCol,
        positive_class: positiveClass,
      });
      setLiveProfile(rep);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleLaunchSuite = async () => {
    setBusyAction("launch");
    setErrorBanner(null);
    try {
      const job = await api.launchSuite({
        dataset_path: datasetPath,
        target: targetCol,
        positive_class: positiveClass,
        split_strategy: "stratified_random",
        acknowledge_iid: ackIid,
        metric,
        direction,
        tune_threshold: tuneThreshold,
        constraints,
        pareto_objectives: [
          { metric, direction },
          { metric: "p95_inference_latency_ms", direction: "minimize" },
          { metric: "serialized_model_size_mb", direction: "minimize" },
        ],
        models: selectedModels,
        benchmark_enabled: benchmarkEnabled,
        hpo_enabled: hpoEnabled,
        hpo_max_trials_per_model: 4,
        hpo_max_total_experiments: 16,
        agent_enabled: agentEnabled,
        agent_backend: "heuristic",
        agent_max_iterations: maxIterations,
        agent_max_total_experiments: 12,
      });
      setJobs((prev) => [job, ...prev]);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleRegister = async (expId: string) => {
    if (!suiteDetail) return;
    setBusyAction("register");
    setErrorBanner(null);
    try {
      const entry = await api.registerModel({
        suite_id: suiteDetail.suite_id,
        experiment_id: expId,
        model_name: regModelName,
        runtime_preference: regRuntime,
        promote: regPromote,
      });
      const updated = await api.registryList();
      setRegistryModels(updated);
      setSelectedPredictModel(entry.model_name);
      setTab("registry");
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handlePromote = async (name: string, version: string) => {
    setErrorBanner(null);
    try {
      await api.promoteModel(name, version);
      setRegistryModels(await api.registryList());
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    }
  };

  const handleRollback = async (name: string) => {
    setErrorBanner(null);
    try {
      await api.rollbackModel(name);
      setRegistryModels(await api.registryList());
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    }
  };

  const handlePredict = async () => {
    if (!activeProdModel) return;
    setErrorBanner(null);
    setBusyAction("predict");
    try {
      const record: Record<string, unknown> = {};
      for (const f of activeProdModel.feature_schema) {
        const raw = (inferValues[f.name] ?? "").trim();
        if (!raw) {
          record[f.name] = null;
        } else if (f.role === "numeric") {
          const parsed = Number(raw);
          if (!Number.isFinite(parsed)) {
            throw new Error(`Feature '${f.name}' must be a finite number (got '${raw}').`);
          }
          record[f.name] = parsed;
        } else if (f.role === "boolean") {
          const lowered = raw.toLowerCase();
          if (!["true", "false", "1", "0"].includes(lowered)) {
            throw new Error(`Feature '${f.name}' must be true/false/1/0 (got '${raw}').`);
          }
          record[f.name] = lowered === "true" || lowered === "1";
        } else {
          record[f.name] = raw;
        }
      }
      const res = await api.predictModel(activeProdModel.model_name, {
        records: [record],
        version: activeProdModel.version,
      });
      setPredictionOut(res);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleRunDiagnostics = async () => {
    if (!suiteDetail || !activeExperiment) return;
    setErrorBanner(null);
    setBusyAction("diagnose");
    try {
      const rep = await api.diagnoseExperiment(
        suiteDetail.suite_id,
        activeExperiment.experiment_id,
      );
      setSuiteDetail((prev) =>
        prev
          ? {
              ...prev,
              diagnostics: { ...prev.diagnostics, [activeExperiment.experiment_id]: rep },
            }
          : prev,
      );
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleRunBenchmark = async () => {
    if (!suiteDetail || !activeExperiment) return;
    setErrorBanner(null);
    setBusyAction("benchmark");
    try {
      const rep = await api.benchmarkExperiment(
        suiteDetail.suite_id,
        activeExperiment.experiment_id,
      );
      setSuiteDetail((prev) =>
        prev
          ? {
              ...prev,
              benchmarks: { ...prev.benchmarks, [activeExperiment.experiment_id]: rep },
            }
          : prev,
      );
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const toggleModelFamily = (family: string) => {
    setSelectedModels((prev) =>
      prev.includes(family)
        ? prev.length > 1
          ? prev.filter((m) => m !== family)
          : prev
        : [...prev, family],
    );
  };

  const activeDiagnostics =
    suiteDetail && activeExperiment
      ? suiteDetail.diagnostics[activeExperiment.experiment_id] ?? null
      : null;
  const activeBenchmark =
    suiteDetail && activeExperiment
      ? suiteDetail.benchmarks[activeExperiment.experiment_id] ?? null
      : null;

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">NF</div>
          <div>
            <div className="brand-title">NeuroForge Workbench</div>
            <div className="brand-sub">
              Deterministic Execution • Evidence-Grounded Agent Planning • SHA-256 Registry
            </div>
          </div>
        </div>
        <div className="status-strip">
          {health ? (
            <>
              <span className="pill">
                Python {health.python_version} • v{health.version}
              </span>
              <span className="pill">
                {health.hardware.cpu_logical_cores} Cores • {health.hardware.available_ram_gb}/
                {health.hardware.total_ram_gb} GB RAM
              </span>
              <span className="pill pill-muted">GPU: {health.hardware.gpu_status}</span>
            </>
          ) : (
            <span className="pill">Connecting to API...</span>
          )}
        </div>
      </header>

      <nav className="nav-tabs">
        {(
          [
            ["launch", "1. Launch & Interpret"],
            ["suites", "2. Suites & Pareto"],
            ["diagnostics", "3. Data & Diagnostics"],
            ["trace", "4. Benchmarks & Agent Trace"],
            ["registry", "5. Registry & Inference"],
          ] as Array<[TabId, string]>
        ).map(([id, label]) => (
          <button
            key={id}
            className={`tab-btn ${tab === id ? "tab-active" : ""}`}
            onClick={() => setTab(id)}
          >
            {label}
          </button>
        ))}
        <div className="nav-spacer" />
        <label className="suite-picker">
          <span>Active Suite:</span>
          <select
            value={selectedSuiteId}
            onChange={(e) => setSelectedSuiteId(e.target.value)}
          >
            {suites.length === 0 && <option value="">None executed yet</option>}
            {suites.map((s) => (
              <option key={s.suite_id} value={s.suite_id}>
                {s.suite_id} ({s.selected_model_family ?? "none"} • {s.objective_metric})
              </option>
            ))}
          </select>
        </label>
      </nav>

      {errorBanner && (
        <div className="error-banner" role="alert">
          <strong>Backend / Validation Error:</strong> {errorBanner}
          <button className="btn-ghost" onClick={() => setErrorBanner(null)}>
            Dismiss
          </button>
        </div>
      )}

      <main className="main-grid">
        {tab === "launch" && (
          <div className="two-col">
            <section className="panel">
              <h2>Objective Interpreter & Suite Configuration</h2>
              <label className="field">
                <span>Engineering Objective (Natural Language)</span>
                <textarea
                  rows={3}
                  value={objectivePrompt}
                  onChange={(e) => setObjectivePrompt(e.target.value)}
                />
              </label>
              <div className="btn-row">
                <button
                  className="btn-secondary"
                  disabled={busyAction !== null}
                  onClick={handleInterpret}
                >
                  {busyAction === "interpret" ? "Interpreting..." : "Interpret Objective"}
                </button>
                <button
                  className="btn-secondary"
                  disabled={busyAction !== null}
                  onClick={handleProfile}
                >
                  {busyAction === "profile" ? "Profiling..." : "Profile Dataset"}
                </button>
              </div>

              {draft && (
                <div className="notice-box">
                  <div>
                    <strong>Draft Proposal:</strong> {draft.rationale}
                  </div>
                  {draft.ambiguities.map((a, idx) => (
                    <div key={idx} className="warn-text">
                      • {a}
                    </div>
                  ))}
                </div>
              )}

              <div className="form-grid">
                <label className="field">
                  <span>Dataset CSV (Workspace)</span>
                  <select
                    value={datasetPath}
                    onChange={(e) => setDatasetPath(e.target.value)}
                  >
                    {datasets.map((d) => (
                      <option key={d.relative_path} value={d.relative_path}>
                        {d.relative_path} ({(d.size_bytes / 1024).toFixed(1)} KB)
                      </option>
                    ))}
                  </select>
                </label>
                <label className="field">
                  <span>Target Column</span>
                  <input value={targetCol} onChange={(e) => setTargetCol(e.target.value)} />
                </label>
                <label className="field">
                  <span>Positive Class</span>
                  <input
                    value={positiveClass}
                    onChange={(e) => setPositiveClass(e.target.value)}
                  />
                </label>
                <label className="field">
                  <span>Primary Metric</span>
                  <select value={metric} onChange={(e) => setMetric(e.target.value)}>
                    <option value="recall">recall</option>
                    <option value="precision">precision</option>
                    <option value="f1">f1</option>
                    <option value="roc_auc">roc_auc</option>
                    <option value="pr_auc">pr_auc</option>
                    <option value="accuracy">accuracy</option>
                  </select>
                </label>
              </div>

              <div className="field">
                <span>Model Families</span>
                <div className="chip-row">
                  {["logistic_regression", "random_forest", "hist_gradient_boosting"].map(
                    (fam) => (
                      <button
                        type="button"
                        key={fam}
                        className={`chip ${selectedModels.includes(fam) ? "chip-on" : ""}`}
                        onClick={() => toggleModelFamily(fam)}
                      >
                        {fam}
                      </button>
                    ),
                  )}
                </div>
              </div>

              <div className="checks-grid">
                <label className="check-item">
                  <input
                    type="checkbox"
                    checked={ackIid}
                    onChange={(e) => setAckIid(e.target.checked)}
                  />
                  Acknowledge IID data (no temporal/group leakage, D-019)
                </label>
                <label className="check-item">
                  <input
                    type="checkbox"
                    checked={benchmarkEnabled}
                    onChange={(e) => setBenchmarkEnabled(e.target.checked)}
                  />
                  Run ONNX / zlib optimization & latency benchmarking
                </label>
                <label className="check-item">
                  <input
                    type="checkbox"
                    checked={agentEnabled}
                    onChange={(e) => setAgentEnabled(e.target.checked)}
                  />
                  Enable bounded LangGraph agentic planner ({maxIterations} steps)
                </label>
                <label className="check-item">
                  <input
                    type="checkbox"
                    checked={hpoEnabled}
                    onChange={(e) => setHpoEnabled(e.target.checked)}
                  />
                  Enable Optuna constrained HPO
                </label>
                <label className="check-item">
                  <input
                    type="checkbox"
                    checked={tuneThreshold}
                    onChange={(e) => setTuneThreshold(e.target.checked)}
                  />
                  Validation-only threshold tuning
                </label>
              </div>

              <div className="btn-row">
                <button
                  className="btn-primary"
                  disabled={busyAction !== null}
                  onClick={handleLaunchSuite}
                >
                  {busyAction === "launch" ? "Queuing Suite..." : "Launch Real Experiment Suite"}
                </button>
                <label className="inline-num">
                  Agent Iters:
                  <input
                    type="number"
                    min={1}
                    max={15}
                    value={maxIterations}
                    onChange={(e) => setMaxIterations(Number(e.target.value) || 4)}
                  />
                </label>
              </div>
            </section>

            <section className="panel">
              <h2>Serial Execution Queue & Live Profile</h2>
              <div className="subhead">Background Jobs (max_workers = 1 per D-009)</div>
              {jobs.length === 0 ? (
                <div className="empty-inline">No jobs submitted in this server session.</div>
              ) : (
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Job</th>
                      <th>Status</th>
                      <th>Suite / Outcome</th>
                    </tr>
                  </thead>
                  <tbody>
                    {jobs.map((j) => (
                      <tr key={j.job_id}>
                        <td className="mono">{j.job_id}</td>
                        <td>
                          <span className={`badge badge-${j.status.toLowerCase()}`}>
                            {j.status}
                          </span>
                        </td>
                        <td>
                          {j.suite_id ? (
                            <button
                              className="link-btn mono"
                              onClick={() => {
                                setSelectedSuiteId(j.suite_id!);
                                setTab("suites");
                              }}
                            >
                              {j.suite_id} ({j.selected_model_family ?? "none"})
                            </button>
                          ) : (
                            <span className="muted-note">
                              {j.error_message ?? String(j.request_summary.dataset ?? "")}
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}

              {(liveProfile || suiteDetail?.dataset_profile) && (
                <div className="profile-preview">
                  <h3>Dataset Intelligence Snapshot</h3>
                  {(() => {
                    const prof = liveProfile ?? suiteDetail!.dataset_profile!;
                    return (
                      <div>
                        <div className="kpi-row">
                          <div className="kpi-mini">
                            <span>Rows × Cols</span>
                            <strong className="mono">
                              {prof.dataset_fingerprint.num_rows} ×{" "}
                              {prof.dataset_fingerprint.num_columns}
                            </strong>
                          </div>
                          <div className="kpi-mini">
                            <span>Positive Rate</span>
                            <strong className="mono">
                              {(prof.target_analysis.positive_ratio * 100).toFixed(1)}% (
                              {prof.target_analysis.imbalance_severity})
                            </strong>
                          </div>
                          <div className="kpi-mini">
                            <span>Duplicate Rows</span>
                            <strong className="mono">{prof.duplicate_row_count}</strong>
                          </div>
                        </div>
                        <div className="findings-list">
                          {prof.findings.slice(0, 4).map((f, i) => (
                            <div key={i} className="finding-item">
                              <span className={`badge badge-${f.severity.toLowerCase()}`}>
                                {f.category}
                              </span>
                              <span>{f.message}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    );
                  })()}
                </div>
              )}
            </section>
          </div>
        )}

        {tab === "suites" && (
          <div className="stack">
            {!suiteDetail ? (
              <section className="panel empty-panel">
                No suites available yet. Launch a real experiment suite in Tab 1.
              </section>
            ) : (
              <>
                <section className="kpi-grid">
                  <div className="kpi-card">
                    <div className="kpi-label">Selected Winner</div>
                    <div className="kpi-val mono">
                      {suiteDetail.summary.selection.selected_experiment_id ?? "No feasible model"}
                    </div>
                    <div className="kpi-sub">
                      {suiteDetail.summary.selection.selected_model_family ?? "All rejected"}
                    </div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Objective ({suiteDetail.objective_metric})</div>
                    <div className="kpi-val mono">
                      {suiteDetail.objective_direction.toUpperCase()}
                    </div>
                    <div className="kpi-sub">
                      Feasible {suiteDetail.summary.selection.feasible_candidates.length} /{" "}
                      {suiteDetail.experiments.length}
                    </div>
                  </div>
                  <div className="kpi-card kpi-protected">
                    <div className="kpi-label">Protected Test Split (Once Post-Selection)</div>
                    <div className="kpi-val mono">
                      {fmtNum(
                        suiteDetail.summary.final_test_report?.metrics[
                          suiteDetail.objective_metric
                        ]?.value,
                      )}
                    </div>
                    <div className="kpi-sub">
                      Precision{" "}
                      {fmtNum(
                        suiteDetail.summary.final_test_report?.metrics["precision"]?.value,
                      )}{" "}
                      • Recall{" "}
                      {fmtNum(
                        suiteDetail.summary.final_test_report?.metrics["recall"]?.value,
                      )}
                    </div>
                  </div>
                </section>

                <div className="two-col">
                  <section className="panel">
                    <h2>Candidate Selection & Constraints</h2>
                    <div className="selection-note">{suiteDetail.summary.selection.reason}</div>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Experiment</th>
                          <th>Family</th>
                          <th>Val {suiteDetail.objective_metric}</th>
                          <th>p95 (ms)</th>
                          <th>Feasible</th>
                          <th>Register</th>
                        </tr>
                      </thead>
                      <tbody>
                        {suiteDetail.experiments.map((exp) => {
                          const pVal =
                            exp.validation_report?.metrics[suiteDetail.objective_metric]?.value;
                          const p95 = exp.benchmark_summary?.best_p95_ms as number | undefined;
                          const isSelected = exp.experiment_id === selectedExpId;
                          return (
                            <tr
                              key={exp.experiment_id}
                              className={isSelected ? "row-selected" : ""}
                              onClick={() => setSelectedExpId(exp.experiment_id)}
                            >
                              <td className="mono">{exp.experiment_id}</td>
                              <td>{exp.model_family ?? "-"}</td>
                              <td className="mono">{fmtNum(pVal)}</td>
                              <td className="mono">
                                {p95 !== undefined ? p95.toFixed(3) : "-"}
                              </td>
                              <td>
                                <span
                                  className={`badge ${
                                    exp.feasible ? "badge-succeeded" : "badge-failed"
                                  }`}
                                >
                                  {exp.status}
                                </span>
                              </td>
                              <td>
                                {exp.artifact_manifest && (
                                  <button
                                    className="btn-xs"
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      void handleRegister(exp.experiment_id);
                                    }}
                                  >
                                    Register
                                  </button>
                                )}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>

                    <div className="register-bar">
                      <label>
                        Model Name:
                        <input
                          value={regModelName}
                          onChange={(e) => setRegModelName(e.target.value)}
                        />
                      </label>
                      <label>
                        Runtime:
                        <select
                          value={regRuntime}
                          onChange={(e) =>
                            setRegRuntime(
                              e.target.value as "auto" | "joblib" | "onnx_runtime",
                            )
                          }
                        >
                          <option value="auto">auto</option>
                          <option value="joblib">joblib</option>
                          <option value="onnx_runtime">onnx_runtime</option>
                        </select>
                      </label>
                      <label className="check-item">
                        <input
                          type="checkbox"
                          checked={regPromote}
                          onChange={(e) => setRegPromote(e.target.checked)}
                        />
                        Auto-promote
                      </label>
                    </div>
                  </section>

                  <section className="panel">
                    <h2>Pareto Frontier Trade-off Analysis</h2>
                    <ParetoScatterChart
                      entries={suiteDetail.summary.selection.pareto_frontier}
                      selectedId={suiteDetail.summary.selection.selected_experiment_id}
                    />
                  </section>
                </div>
              </>
            )}
          </div>
        )}

        {tab === "diagnostics" && (
          <div className="stack">
            {!suiteDetail || !activeDiagnostics ? (
              <section className="panel empty-panel">
                <div>
                  No cached diagnostics for{" "}
                  <strong className="mono">{activeExperiment?.experiment_id ?? "selected suite"}</strong>.
                </div>
                {suiteDetail && activeExperiment?.artifact_manifest && (
                  <button
                    className="btn-secondary"
                    style={{ marginTop: "10px" }}
                    disabled={busyAction !== null}
                    onClick={() => void handleRunDiagnostics()}
                  >
                    {busyAction === "diagnose"
                      ? "Computing Diagnostics..."
                      : "Compute Validation Diagnostics"}
                  </button>
                )}
              </section>
            ) : (
              <>
                <div className="two-col">
                  <section className="panel">
                    <h2>
                      Validation Calibration & Curves ({activeDiagnostics.experiment_id})
                    </h2>
                    <div className="kpi-row">
                      <div className="kpi-mini">
                        <span>Brier Score</span>
                        <strong className="mono">{fmtNum(activeDiagnostics.brier_score)}</strong>
                      </div>
                      <div className="kpi-mini">
                        <span>ECE</span>
                        <strong className="mono">{fmtNum(activeDiagnostics.ece)}</strong>
                      </div>
                      <div className="kpi-mini">
                        <span>Log Loss</span>
                        <strong className="mono">{fmtNum(activeDiagnostics.log_loss)}</strong>
                      </div>
                      <div className="kpi-mini">
                        <span>Rec. Threshold</span>
                        <strong className="mono">
                          {fmtNum(activeDiagnostics.recommended_validation_threshold, 2)}
                        </strong>
                      </div>
                    </div>
                    <div className="curves-grid">
                      <CurveSvgChart
                        points={activeDiagnostics.roc_curve}
                        title="ROC Curve (Validation)"
                        xLabel="FPR"
                        yLabel="TPR"
                        color="#22d3ee"
                        diagonal
                      />
                      <CurveSvgChart
                        points={activeDiagnostics.pr_curve}
                        title="Precision-Recall Curve"
                        xLabel="Recall"
                        yLabel="Precision"
                        color="#f59e0b"
                      />
                      <CalibrationPlot diagnostics={activeDiagnostics} />
                    </div>
                  </section>

                  <section className="panel">
                    <h2>Evidence-Backed Observations vs Hypotheses</h2>
                    <div className="subhead">Measured Observations</div>
                    <ul className="plain-list">
                      {activeDiagnostics.observations.map((o, i) => (
                        <li key={i}>{o}</li>
                      ))}
                    </ul>
                    <div className="subhead">Generated Engineering Hypotheses</div>
                    <ul className="plain-list">
                      {activeDiagnostics.hypotheses.map((h, i) => (
                        <li key={i}>{h}</li>
                      ))}
                    </ul>
                    <div className="subhead">Permutation Feature Importance</div>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Feature</th>
                          <th>Mean Drop</th>
                          <th>Std</th>
                        </tr>
                      </thead>
                      <tbody>
                        {activeDiagnostics.feature_importances.slice(0, 8).map((fi) => (
                          <tr key={fi.feature}>
                            <td className="mono">{fi.feature}</td>
                            <td className="mono">{fi.importance_mean.toFixed(4)}</td>
                            <td className="mono">{fi.importance_std.toFixed(4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </section>
                </div>

                {suiteDetail.dataset_profile && (
                  <section className="panel">
                    <h2>Leakage Assessment & Explicit Blind Spots</h2>
                    <div className="muted-note">
                      Scope: {suiteDetail.dataset_profile.leakage_assessment.scope} • Checked:{" "}
                      {suiteDetail.dataset_profile.leakage_assessment.checked_signals.join(", ")}
                    </div>
                    <ul className="plain-list">
                      {suiteDetail.dataset_profile.leakage_assessment.limitations.map((l, i) => (
                        <li key={i}>{l}</li>
                      ))}
                    </ul>
                  </section>
                )}
              </>
            )}
          </div>
        )}

        {tab === "trace" && (
          <div className="two-col">
            <section className="panel">
              <h2>Runtime Optimization & Benchmarks</h2>
              {!activeBenchmark ? (
                <div className="empty-inline">
                  <div>
                    No benchmark report recorded for{" "}
                    <span className="mono">{activeExperiment?.experiment_id ?? "candidate"}</span>.
                  </div>
                  {suiteDetail && activeExperiment?.artifact_manifest && (
                    <button
                      className="btn-secondary"
                      style={{ marginTop: "10px" }}
                      disabled={busyAction !== null}
                      onClick={() => void handleRunBenchmark()}
                    >
                      {busyAction === "benchmark"
                        ? "Benchmarking Runtime..."
                        : "Run ONNX & Latency Benchmark"}
                    </button>
                  )}
                </div>
              ) : (
                <>
                  <div className="selection-note">
                    Best Accepted Variant:{" "}
                    <strong className="mono">{activeBenchmark.best_accepted_variant}</strong>
                  </div>
                  <BenchmarkBars report={activeBenchmark} />
                </>
              )}
            </section>

            <section className="panel">
              <h2>LangGraph Agent Decision Trace</h2>
              {!suiteDetail?.decision_trace ? (
                <div className="empty-inline">
                  Agentic planning was disabled for this suite (`agent_enabled=false`).
                </div>
              ) : (
                <>
                  <div className="selection-note">
                    Backend: <strong className="mono">{suiteDetail.decision_trace.planner_backend}</strong>{" "}
                    • Stop Reason: {suiteDetail.decision_trace.stop_reason}
                  </div>
                  <div className="trace-list">
                    {suiteDetail.decision_trace.steps.map((step) => (
                      <div key={step.step_index} className="trace-card">
                        <div className="trace-head">
                          <span className="mono">
                            Step {step.step_index} (iter {step.iteration}) •{" "}
                            {step.proposal.experiment_type}
                          </span>
                          <span
                            className={`badge ${
                              step.validation.valid ? "badge-succeeded" : "badge-failed"
                            }`}
                          >
                            {step.validation.valid ? "VALIDATED" : "REJECTED"}
                          </span>
                        </div>
                        <div className="trace-body">
                          <div>
                            <strong>Hypothesis:</strong> {step.proposal.hypothesis}
                          </div>
                          <div>
                            <strong>Evidence Refs:</strong>{" "}
                            <span className="mono">
                              {step.proposal.evidence_references.join(", ")}
                            </span>
                          </div>
                          {step.executed_experiment_id && (
                            <div className="mono">
                              Executed: {step.executed_experiment_id} • Outcome:{" "}
                              {JSON.stringify(step.measured_outcome)}
                            </div>
                          )}
                          {!step.validation.valid && (
                            <div className="warn-text">
                              Rejected: {step.validation.rejection_reasons.join("; ")}
                            </div>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                </>
              )}
            </section>
          </div>
        )}

        {tab === "registry" && (
          <div className="two-col">
            <section className="panel">
              <h2>Versioned Model Registry (SHA-256 Verified)</h2>
              {registryModels.length === 0 ? (
                <div className="empty-inline">
                  No registered models yet. Open Tab 2 (Suites & Pareto) and click Register on any
                  verified candidate.
                </div>
              ) : (
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Model : Version</th>
                      <th>Stage</th>
                      <th>Runtime</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {registryModels.map((m) => (
                      <tr key={`${m.model_name}:${m.version}`}>
                        <td>
                          <div className="mono">
                            {m.model_name}:{m.version}
                          </div>
                          <div className="muted-note">
                            {m.model_family} • thr {m.threshold.toFixed(3)} •{" "}
                            {Object.keys(m.artifact_files).join(", ")}
                          </div>
                        </td>
                        <td>
                          <span className={`badge badge-stage-${m.stage.toLowerCase()}`}>
                            {m.stage}
                          </span>
                        </td>
                        <td className="mono">{m.runtime_backend}</td>
                        <td>
                          <div className="btn-row-tight">
                            {m.stage !== "PRODUCTION" && (
                              <button
                                className="btn-xs"
                                onClick={() => void handlePromote(m.model_name, m.version)}
                              >
                                Promote
                              </button>
                            )}
                            {m.stage === "PRODUCTION" && (
                              <button
                                className="btn-xs"
                                onClick={() => void handleRollback(m.model_name)}
                              >
                                Rollback
                              </button>
                            )}
                            <button
                              className="btn-xs"
                              onClick={() => setSelectedPredictModel(m.model_name)}
                            >
                              Test
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </section>

            <section className="panel">
              <h2>Live Verified Inference Tester</h2>
              {!activeProdModel ? (
                <div className="empty-inline">
                  Select a registered model to run strict schema-checked predictions.
                </div>
              ) : (
                <>
                  <div className="selection-note">
                    Target:{" "}
                    <strong className="mono">
                      {activeProdModel.model_name}:{activeProdModel.version}
                    </strong>{" "}
                    ({activeProdModel.stage} • {activeProdModel.runtime_backend})
                    <div className="muted-note">{activeProdModel.trust_notice}</div>
                  </div>
                  <div className="form-grid">
                    {activeProdModel.feature_schema.map((f) => (
                      <label key={f.name} className="field">
                        <span>
                          {f.name} <em className="muted-note">({f.role})</em>
                        </span>
                        <input
                          value={inferValues[f.name] ?? ""}
                          onChange={(e) =>
                            setInferValues((prev) => ({ ...prev, [f.name]: e.target.value }))
                          }
                        />
                      </label>
                    ))}
                  </div>
                  <button
                    className="btn-primary"
                    disabled={busyAction !== null}
                    onClick={handlePredict}
                  >
                    {busyAction === "predict" ? "Running Verified Predict..." : "Run Prediction"}
                  </button>
                  {predictionOut && (
                    <div className="predict-result">
                      <div className="kpi-row">
                        <div className="kpi-mini">
                          <span>Positive Probability</span>
                          <strong className="mono">
                            {predictionOut.probabilities[0].toFixed(6)}
                          </strong>
                        </div>
                        <div className="kpi-mini">
                          <span>Predicted Label</span>
                          <strong className="mono">{predictionOut.predicted_labels[0]}</strong>
                        </div>
                        <div className="kpi-mini">
                          <span>Verified Runtime</span>
                          <strong className="mono">{predictionOut.runtime_used}</strong>
                        </div>
                      </div>
                    </div>
                  )}
                </>
              )}
            </section>
          </div>
        )}
      </main>
    </div>
  );
};

export default App;
