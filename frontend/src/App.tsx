import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { api } from "./api";
import {
  BenchmarkBars,
  CalibrationPlot,
  CurveSvgChart,
  ParetoScatterChart,
  ThresholdSweepChart,
} from "./components/Charts";
import {
  AlertCircleIcon,
  BrandMarkIcon,
  PlusIcon,
  RefreshIcon,
  ShieldCheckIcon,
  TrashIcon,
} from "./components/Icons";
import type {
  ConstraintSpec,
  DatasetDiscoveryItem,
  DatasetProfileReport,
  DatasetSchemaPreview,
  ExperimentRecord,
  HealthResponse,
  JobStatusRecord,
  ObjectiveDraftProposal,
  PredictionResult,
  RegisteredModelVersion,
  SuiteDetailResponse,
  SuiteListItem,
} from "./types";

type TabId = "run" | "results" | "analysis" | "deploy";
type AnalysisLens = "curves" | "thresholds" | "benchmarks" | "planner";
type GuideTab = "guide" | "trust";

const CONSTRAINT_METRICS = [
  "precision",
  "recall",
  "f1",
  "roc_auc",
  "pr_auc",
  "accuracy",
  "p95_inference_latency_ms",
  "serialized_model_size_mb",
  "peak_memory_mb",
  "cold_start_ms",
] as const;

const OPERATIONAL_METRICS = new Set<string>([
  "p95_inference_latency_ms",
  "serialized_model_size_mb",
  "peak_memory_mb",
  "cold_start_ms",
]);

const METRIC_HINTS: Record<string, string> = {
  recall: "Prioritizes catching actual positive cases (minimizes missed events).",
  precision: "Minimizes false alarms when flagging positive cases carries high cost.",
  f1: "Balances precision and recall into a single harmonic score.",
  roc_auc: "Measures probability ranking separation across all cutoffs.",
  pr_auc: "Evaluates precision vs. recall across thresholds (helpful for rare positives).",
  accuracy: "Measures overall share of correct predictions.",
};

const TAB_META: Array<{ id: TabId; num: string; label: string; title: string }> = [
  { id: "run", num: "1", label: "Run", title: "Experiment setup" },
  { id: "results", num: "2", label: "Results", title: "Model comparison" },
  { id: "analysis", num: "3", label: "Analysis", title: "Diagnostics & runtime" },
  { id: "deploy", num: "4", label: "Deploy", title: "Registry & scoring" },
];

interface GoalPreset {
  id: string;
  label: string;
  prompt: string;
  metric: string;
  direction: "maximize" | "minimize";
  constraints: ConstraintSpec[];
}

const GOAL_PRESETS: GoalPreset[] = [
  {
    id: "catch-positives",
    label: "Maximize recall",
    prompt:
      "Build a customer churn classifier. Maximize recall while maintaining precision >= 70% and p95 inference latency <= 100 ms.",
    metric: "recall",
    direction: "maximize",
    constraints: [
      { metric: "precision", operator: ">=", threshold: 0.7, evaluation_split: "validation" },
      {
        metric: "p95_inference_latency_ms",
        operator: "<=",
        threshold: 100,
        evaluation_split: "benchmark",
      },
    ],
  },
  {
    id: "balanced-fast",
    label: "Balanced F1 & latency",
    prompt:
      "Build a binary classifier maximizing F1 score while keeping p95 inference latency <= 20 ms and serialized model size <= 2 MB.",
    metric: "f1",
    direction: "maximize",
    constraints: [
      {
        metric: "p95_inference_latency_ms",
        operator: "<=",
        threshold: 20,
        evaluation_split: "benchmark",
      },
      {
        metric: "serialized_model_size_mb",
        operator: "<=",
        threshold: 2,
        evaluation_split: "benchmark",
      },
    ],
  },
  {
    id: "high-precision",
    label: "High precision",
    prompt:
      "Maximize precision so flagged alerts are trustworthy while maintaining recall >= 60% and roc_auc >= 0.75.",
    metric: "precision",
    direction: "maximize",
    constraints: [
      { metric: "recall", operator: ">=", threshold: 0.6, evaluation_split: "validation" },
      { metric: "roc_auc", operator: ">=", threshold: 0.75, evaluation_split: "validation" },
    ],
  },
];

const fmtNum = (val: number | null | undefined, digits = 4): string =>
  val === null || val === undefined || !Number.isFinite(val) ? "n/a" : val.toFixed(digits);

const humanizeKey = (raw: string): string => {
  const labels: Record<string, string> = {
    metric_value: "Primary metric",
    primary_metric_name: "Metric",
    feasible: "Passed rules",
    model_family: "Model family",
    threshold: "Threshold",
    experiment_id: "Experiment",
  };
  return labels[raw] ?? raw.replace(/_/g, " ");
};

const formatKvValue = (val: unknown): string => {
  if (val === null || val === undefined) return "none";
  if (typeof val === "boolean") return val ? "yes" : "no";
  if (typeof val === "number") return Number.isInteger(val) ? String(val) : val.toFixed(4);
  if (typeof val === "string") return val;
  return JSON.stringify(val);
};

const extractKvEntries = (obj: Record<string, unknown> | null | undefined): Array<[string, string]> => {
  if (!obj) return [];
  return Object.entries(obj)
    .filter(([, v]) => v !== null && v !== undefined)
    .map(([k, v]) => [humanizeKey(k), formatKvValue(v)]);
};

const extractResolvedParams = (snapshot: Record<string, unknown>): Array<[string, string]> => {
  const raw =
    (snapshot.resolved_params as Record<string, unknown> | null | undefined) ??
    (snapshot.requested_params as Record<string, unknown> | null | undefined) ??
    null;
  return extractKvEntries(raw);
};

const formatElapsed = (isoStart: string | null, fallbackIso: string, nowMs: number): string => {
  const ts = Date.parse(isoStart ?? fallbackIso);
  if (!Number.isFinite(ts)) return "";
  const secs = Math.max(0, Math.floor((nowMs - ts) / 1000));
  if (secs < 60) return `${secs}s`;
  const mins = Math.floor(secs / 60);
  const rem = secs % 60;
  return `${mins}m ${String(rem).padStart(2, "0")}s`;
};

const inferDefaultFieldValue = (role: string): string => {
  if (role === "numeric") return "12";
  if (role === "boolean") return "false";
  return "standard";
};

const buildTypedRecord = (
  schema: RegisteredModelVersion["feature_schema"],
  values: Record<string, string>,
): Record<string, unknown> => {
  const record: Record<string, unknown> = {};
  for (const f of schema) {
    const raw = (values[f.name] ?? "").trim();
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
        throw new Error(`Feature '${f.name}' must be true, false, 1, or 0 (got '${raw}').`);
      }
      record[f.name] = lowered === "true" || lowered === "1";
    } else {
      record[f.name] = raw;
    }
  }
  return record;
};

const TablePager: React.FC<{
  total: number;
  pageSize: number;
  page: number;
  onPageChange: (nextPage: number) => void;
}> = ({ total, pageSize, page, onPageChange }) => {
  const totalPages = Math.max(1, Math.ceil(total / pageSize));
  if (total <= pageSize) return null;
  const clamped = Math.min(page, totalPages - 1);
  const start = clamped * pageSize + 1;
  const end = Math.min(total, (clamped + 1) * pageSize);
  return (
    <div className="table-pager">
      <span className="mono muted-note">
        {start}-{end} of {total}
      </span>
      <div className="btn-row-tight">
        <button
          type="button"
          className="btn-xs"
          disabled={clamped <= 0}
          onClick={() => onPageChange(Math.max(0, clamped - 1))}
        >
          Prev
        </button>
        <button
          type="button"
          className="btn-xs"
          disabled={clamped >= totalPages - 1}
          onClick={() => onPageChange(Math.min(totalPages - 1, clamped + 1))}
        >
          Next
        </button>
      </div>
    </div>
  );
};

type DocumentWithVT = Document & {
  startViewTransition?: (callback: () => void) => unknown;
};

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabId>("run");
  const [analysisLens, setAnalysisLens] = useState<AnalysisLens>("curves");
  const [selectedTraceStepIdx, setSelectedTraceStepIdx] = useState<number>(0);
  const [showGuide, setShowGuide] = useState<boolean>(false);
  const [guideTab, setGuideTab] = useState<GuideTab>("guide");
  const [dismissWelcome, setDismissWelcome] = useState<boolean>(false);
  const [confirmDeleteSuiteId, setConfirmDeleteSuiteId] = useState<string | null>(null);
  const [copiedNote, setCopiedNote] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [datasets, setDatasets] = useState<DatasetDiscoveryItem[]>([]);
  const [schemaPreview, setSchemaPreview] = useState<DatasetSchemaPreview | null>(null);
  const [suites, setSuites] = useState<SuiteListItem[]>([]);
  const [selectedSuiteId, setSelectedSuiteId] = useState<string>("");
  const [suiteDetail, setSuiteDetail] = useState<SuiteDetailResponse | null>(null);
  const [selectedExpId, setSelectedExpId] = useState<string>("");
  const [jobs, setJobs] = useState<JobStatusRecord[]>([]);
  const [registryModels, setRegistryModels] = useState<RegisteredModelVersion[]>([]);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [initialLoading, setInitialLoading] = useState<boolean>(true);
  const [suiteLoading, setSuiteLoading] = useState<boolean>(false);
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  // Pagination states (eliminating inner scrollbars)
  const [jobsPage, setJobsPage] = useState<number>(0);
  const [colsPage, setColsPage] = useState<number>(0);
  const [expPage, setExpPage] = useState<number>(0);
  const [sweepPage, setSweepPage] = useState<number>(0);
  const [subPage, setSubPage] = useState<number>(0);
  const [tracePage, setTracePage] = useState<number>(0);
  const [regPage, setRegPage] = useState<number>(0);
  const [featPage, setFeatPage] = useState<number>(0);
  const [batchPage, setBatchPage] = useState<number>(0);

  // Run configuration state
  const [datasetPath, setDatasetPath] = useState<string>("tests/fixtures/synthetic_churn.csv");
  const [targetCol, setTargetCol] = useState<string>("churn");
  const [positiveClass, setPositiveClass] = useState<string>("yes");
  const [objectivePrompt, setObjectivePrompt] = useState<string>("");
  const [draft, setDraft] = useState<ObjectiveDraftProposal | null>(null);
  const [metric, setMetric] = useState<string>("recall");
  const [direction, setDirection] = useState<"maximize" | "minimize">("maximize");
  const [constraints, setConstraints] = useState<ConstraintSpec[]>(GOAL_PRESETS[0].constraints);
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
  const [agentBackend, setAgentBackend] = useState<"heuristic" | "openai_compatible">("heuristic");
  const [maxIterations, setMaxIterations] = useState<number>(4);
  const [liveProfile, setLiveProfile] = useState<DatasetProfileReport | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  // Deploy / predict state
  const [regModelName, setRegModelName] = useState<string>("churn-classifier");
  const [regRuntime, setRegRuntime] = useState<"auto" | "joblib" | "onnx_runtime">("auto");
  const [regPromote, setRegPromote] = useState<boolean>(true);
  const [selectedPredictModel, setSelectedPredictModel] = useState<string>("");
  const [inferValues, setInferValues] = useState<Record<string, string>>({});
  const [inferMode, setInferMode] = useState<"form" | "json">("form");
  const [batchJsonText, setBatchJsonText] = useState<string>("[]");
  const [predictionOut, setPredictionOut] = useState<PredictionResult | null>(null);

  const prevJobStatusesRef = useRef<Record<string, string>>({});
  const demoAutoOpenRef = useRef<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const plannerPickedRef = useRef<boolean>(false);

  const supportsViewTransition =
    typeof document !== "undefined" &&
    typeof (document as DocumentWithVT).startViewTransition === "function";

  const copyText = (tag: string, text: string) => {
    void navigator.clipboard?.writeText(text).then(() => {
      setCopiedNote(tag);
      window.setTimeout(() => setCopiedNote((prev) => (prev === tag ? null : prev)), 1600);
    });
  };

  const switchTab = useCallback((next: TabId, suiteOverride?: string) => {
    const apply = () => {
      if (suiteOverride !== undefined) setSelectedSuiteId(suiteOverride);
      setTab(next);
    };
    const prefersReduced =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const doc = document as DocumentWithVT;
    if (!prefersReduced && typeof doc.startViewTransition === "function") {
      try {
        doc.startViewTransition(() => {
          flushSync(apply);
        });
      } catch {
        apply();
      }
    } else {
      apply();
    }
  }, []);

  const refreshOverview = useCallback(async () => {
    setBusyAction((prev) => prev ?? "refresh");
    try {
      const [h, ds, s, j, reg] = await Promise.all([
        api.health(),
        api.datasets(),
        api.suites(),
        api.jobs(),
        api.registryList(),
      ]);
      setHealth(h);
      if (!plannerPickedRef.current && h.llm_configured) {
        setAgentBackend("openai_compatible");
      }
      setDatasets(ds);
      setDatasetPath((prev) => {
        if (ds.length === 0 || ds.some((d) => d.relative_path === prev)) return prev;
        const churn = ds.find((d) => d.name.includes("churn")) ?? ds[0];
        return churn.relative_path;
      });
      setSuites(s);
      setSelectedSuiteId((prev) => prev || (s[0]?.suite_id ?? ""));
      setJobs(j);
      const snapshot: Record<string, string> = {};
      for (const job of j) snapshot[job.job_id] = job.status;
      prevJobStatusesRef.current = snapshot;
      setRegistryModels(reg);
      setSelectedPredictModel((prev) => prev || (reg[0]?.model_name ?? ""));
      setErrorBanner(null);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setInitialLoading(false);
      setBusyAction((prev) => (prev === "refresh" ? null : prev));
    }
  }, []);

  useEffect(() => {
    void refreshOverview();
  }, [refreshOverview]);

  useEffect(() => {
    if (!datasetPath) {
      setSchemaPreview(null);
      return;
    }
    let cancelled = false;
    api
      .datasetSchema(datasetPath)
      .then((preview) => {
        if (cancelled) return;
        setSchemaPreview(preview);
        setColsPage(0);
        const colNames = new Set(preview.columns.map((c) => c.name));
        setTargetCol((prevTarget) => {
          const nextTarget =
            colNames.has(prevTarget)
              ? prevTarget
              : preview.suggested_target ?? preview.columns[0]?.name ?? prevTarget;
          const nextColMeta = preview.columns.find((c) => c.name === nextTarget);
          setPositiveClass((prevPos) => {
            if (nextTarget === prevTarget && nextColMeta?.sample_values.includes(prevPos)) {
              return prevPos;
            }
            if (nextTarget === preview.suggested_target && preview.suggested_positive_class) {
              return preview.suggested_positive_class;
            }
            return nextColMeta?.sample_values[0] ?? prevPos;
          });
          return nextTarget;
        });
      })
      .catch(() => {
        if (!cancelled) setSchemaPreview(null);
      });
    return () => {
      cancelled = true;
    };
  }, [datasetPath]);

  useEffect(() => {
    if (!selectedSuiteId) {
      setSuiteDetail(null);
      return;
    }
    let cancelled = false;
    setSuiteLoading(true);
    api
      .suiteDetail(selectedSuiteId)
      .then((detail) => {
        if (cancelled) return;
        setSuiteDetail(detail);
        setSelectedTraceStepIdx(0);
        setExpPage(0);
        setTracePage(0);
        setSweepPage(0);
        setSubPage(0);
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
      })
      .finally(() => {
        if (!cancelled) setSuiteLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedSuiteId]);

  const hasPendingJobs = useMemo(
    () => jobs.some((j) => j.status === "QUEUED" || j.status === "RUNNING"),
    [jobs],
  );

  useEffect(() => {
    if (!hasPendingJobs) return;
    setNowMs(Date.now());
    const secTimer = window.setInterval(() => setNowMs(Date.now()), 1000);
    const pollTimer = window.setInterval(async () => {
      try {
        const updatedJobs = await api.jobs();
        const prevMap = prevJobStatusesRef.current;
        let finishedSuiteId: string | null = null;
        let finishedJobId: string | null = null;
        let newestFailure: string | null = null;

        for (const job of updatedJobs) {
          const prior = prevMap[job.job_id];
          if (prior && (prior === "QUEUED" || prior === "RUNNING")) {
            if (job.status === "SUCCEEDED" && job.suite_id) {
              finishedSuiteId = job.suite_id;
              finishedJobId = job.job_id;
            } else if (job.status === "FAILED") {
              newestFailure = job.error_message ?? `Suite job ${job.job_id} failed.`;
              if (demoAutoOpenRef.current === job.job_id) demoAutoOpenRef.current = null;
            }
          }
          prevMap[job.job_id] = job.status;
        }
        setJobs(updatedJobs);

        if (newestFailure) setErrorBanner(newestFailure);
        if (finishedSuiteId) {
          const [updatedSuites, reg] = await Promise.all([api.suites(), api.registryList()]);
          setSuites(updatedSuites);
          setSelectedSuiteId(finishedSuiteId);
          setRegistryModels(reg);
          if (finishedJobId && demoAutoOpenRef.current === finishedJobId) {
            demoAutoOpenRef.current = null;
            switchTab("results", finishedSuiteId);
          }
        }
      } catch {
        // Ignore transient poll errors
      }
    }, 1200);
    return () => {
      window.clearInterval(secTimer);
      window.clearInterval(pollTimer);
    };
  }, [hasPendingJobs, switchTab]);

  const activeExperiment: ExperimentRecord | null = useMemo(() => {
    if (!suiteDetail) return null;
    return (
      suiteDetail.experiments.find((e) => e.experiment_id === selectedExpId) ??
      suiteDetail.experiments[0] ??
      null
    );
  }, [selectedExpId, suiteDetail]);

  const activeDiagnostics =
    suiteDetail && activeExperiment
      ? suiteDetail.diagnostics[activeExperiment.experiment_id] ?? null
      : null;
  const activeBenchmark =
    suiteDetail && activeExperiment
      ? suiteDetail.benchmarks[activeExperiment.experiment_id] ?? null
      : null;

  useEffect(() => {
    setSweepPage(0);
    setSubPage(0);
  }, [activeExperiment?.experiment_id]);

  const activeProdModel: RegisteredModelVersion | null = useMemo(() => {
    if (!selectedPredictModel) return null;
    const matches = registryModels.filter((m) => m.model_name === selectedPredictModel);
    return matches.find((m) => m.stage === "PRODUCTION") ?? matches[matches.length - 1] ?? null;
  }, [registryModels, selectedPredictModel]);

  const resetFormDefaults = useCallback((model: RegisteredModelVersion) => {
    const defaults: Record<string, string> = {};
    const sampleObj: Record<string, unknown> = {};
    for (const f of model.feature_schema) {
      defaults[f.name] = inferDefaultFieldValue(f.role);
      if (f.role === "numeric") sampleObj[f.name] = 12;
      else if (f.role === "boolean") sampleObj[f.name] = false;
      else sampleObj[f.name] = "standard";
    }
    setInferValues(defaults);
    setBatchJsonText(JSON.stringify([sampleObj], null, 2));
    setPredictionOut(null);
    setFeatPage(0);
    setBatchPage(0);
  }, []);

  useEffect(() => {
    if (!activeProdModel) return;
    resetFormDefaults(activeProdModel);
  }, [activeProdModel, resetFormDefaults]);

  const applyPreset = (preset: GoalPreset) => {
    setObjectivePrompt(preset.prompt);
    setMetric(preset.metric);
    setDirection(preset.direction);
    setConstraints(preset.constraints);
    setDraft(null);
  };

  const handleTargetChange = (nextTarget: string) => {
    setTargetCol(nextTarget);
    const colMeta = schemaPreview?.columns.find((c) => c.name === nextTarget);
    if (colMeta && colMeta.sample_values.length > 0 && !colMeta.sample_values.includes(positiveClass)) {
      const priority = ["1", "yes", "true", "positive"];
      const matched = colMeta.sample_values.find((v) => priority.includes(v.trim().toLowerCase()));
      setPositiveClass(matched ?? colMeta.sample_values[colMeta.sample_values.length - 1]);
    }
  };

  const handleCsvUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".csv")) {
      setErrorBanner("Please select a .csv file.");
      return;
    }
    if (file.size > 1_800_000) {
      setErrorBanner("CSV upload limit is 1.8 MB in web mode; place larger CSVs directly in the workspace.");
      return;
    }
    setBusyAction("upload");
    setErrorBanner(null);
    try {
      const csvText = await file.text();
      const uploaded = await api.uploadCsvDataset(file.name, csvText);
      const [dsList, preview] = await Promise.all([
        api.datasets(),
        api.datasetSchema(uploaded.relative_path),
      ]);
      setDatasets(dsList);
      setSchemaPreview(preview);
      setDatasetPath(uploaded.relative_path);
      const nextTarget = preview.suggested_target ?? preview.columns[0]?.name ?? targetCol;
      const nextPos =
        preview.suggested_positive_class ??
        preview.columns.find((c) => c.name === nextTarget)?.sample_values[0] ??
        positiveClass;
      setTargetCol(nextTarget);
      setPositiveClass(nextPos);
      setLiveProfile(null);
      try {
        const rep = await api.profileDataset({
          dataset_path: uploaded.relative_path,
          target: nextTarget,
          positive_class: nextPos,
        });
        setLiveProfile(rep);
        setColsPage(0);
      } catch {
        // Schema dropdowns still remain ready
      }
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleInterpret = async () => {
    const cleaned = objectivePrompt.trim();
    if (!cleaned) {
      setErrorBanner("Enter an objective or click a preset above before parsing.");
      return;
    }
    setBusyAction("interpret");
    setErrorBanner(null);
    try {
      const res = await api.interpretObjective({
        objective_text: cleaned,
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
      setColsPage(0);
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
        agent_backend: agentBackend,
        agent_max_iterations: maxIterations,
        agent_max_total_experiments: 12,
      });
      prevJobStatusesRef.current[job.job_id] = job.status;
      setJobs((prev) => [job, ...prev]);
      setJobsPage(0);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleRunDemo = async () => {
    const samplePath =
      datasets.find((d) => d.name === "synthetic_churn.csv")?.relative_path ??
      "tests/fixtures/synthetic_churn.csv";
    const preset = GOAL_PRESETS[0];
    setDatasetPath(samplePath);
    setTargetCol("churn");
    setPositiveClass("yes");
    applyPreset(preset);
    setAckIid(true);
    setBenchmarkEnabled(true);
    setAgentEnabled(true);
    setBusyAction("launch");
    setErrorBanner(null);
    try {
      const job = await api.launchSuite({
        dataset_path: samplePath,
        target: "churn",
        positive_class: "yes",
        split_strategy: "stratified_random",
        acknowledge_iid: true,
        metric: preset.metric,
        direction: preset.direction,
        tune_threshold: false,
        constraints: preset.constraints,
        pareto_objectives: [
          { metric: preset.metric, direction: preset.direction },
          { metric: "p95_inference_latency_ms", direction: "minimize" },
          { metric: "serialized_model_size_mb", direction: "minimize" },
        ],
        models: ["logistic_regression", "random_forest", "hist_gradient_boosting"],
        benchmark_enabled: true,
        hpo_enabled: false,
        agent_enabled: true,
        agent_backend: agentBackend,
        agent_max_iterations: 4,
        agent_max_total_experiments: 12,
      });
      demoAutoOpenRef.current = job.job_id;
      prevJobStatusesRef.current[job.job_id] = job.status;
      setJobs((prev) => [job, ...prev]);
      setJobsPage(0);
      switchTab("run");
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
      setRegPage(0);
      setSelectedPredictModel(entry.model_name);
      switchTab("deploy");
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
      let records: Array<Record<string, unknown>>;
      if (inferMode === "form") {
        records = [buildTypedRecord(activeProdModel.feature_schema, inferValues)];
      } else {
        const parsed = JSON.parse(batchJsonText) as unknown;
        if (!Array.isArray(parsed) || parsed.length === 0 || parsed.length > 1000) {
          throw new Error("Batch JSON must be a non-empty array of 1 to 1000 record objects.");
        }
        for (const item of parsed) {
          if (typeof item !== "object" || item === null || Array.isArray(item)) {
            throw new Error("Each item in batch JSON must be a flat JSON object.");
          }
        }
        records = parsed as Array<Record<string, unknown>>;
      }
      const res = await api.predictModel(activeProdModel.model_name, {
        records,
        version: activeProdModel.version,
      });
      setBatchPage(0);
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

  const handleDeleteSuite = async (suiteId: string) => {
    if (!suiteId) return;
    setErrorBanner(null);
    setBusyAction("delete-suite");
    try {
      await api.deleteSuite(suiteId);
      const remaining = suites.filter((s) => s.suite_id !== suiteId);
      setSuites(remaining);
      setJobs((prev) => prev.filter((j) => j.suite_id !== suiteId));
      setConfirmDeleteSuiteId(null);
      const nextId = remaining[0]?.suite_id ?? "";
      setSelectedSuiteId(nextId);
      if (!nextId) {
        setSuiteDetail(null);
      }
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

  const addConstraint = () => {
    setConstraints((prev) => [
      ...prev,
      { metric: "precision", operator: ">=", threshold: 0.75, evaluation_split: "validation" },
    ]);
  };

  const updateConstraint = (
    idx: number,
    patch: Partial<Pick<ConstraintSpec, "metric" | "operator" | "threshold">>,
  ) => {
    setConstraints((prev) =>
      prev.map((c, i) => {
        if (i !== idx) return c;
        const nextMetric = patch.metric ?? c.metric;
        return {
          ...c,
          ...patch,
          evaluation_split: OPERATIONAL_METRICS.has(nextMetric) ? "benchmark" : "validation",
        };
      }),
    );
  };

  const removeConstraint = (idx: number) => {
    setConstraints((prev) => prev.filter((_, i) => i !== idx));
  };

  const pendingJobCount = jobs.filter((j) => j.status === "QUEUED" || j.status === "RUNNING").length;
  const latestSucceededJob = jobs.find((j) => j.status === "SUCCEEDED" && j.suite_id);
  const currentTabMeta = TAB_META.find((t) => t.id === tab) ?? TAB_META[0];
  const inspectedProfile = liveProfile ?? suiteDetail?.dataset_profile ?? null;
  const traceSteps = suiteDetail?.decision_trace?.steps ?? [];
  const activeTraceStep = traceSteps[selectedTraceStepIdx] ?? traceSteps[0] ?? null;

  const activeTargetColMeta = schemaPreview?.columns.find((c) => c.name === targetCol) ?? null;
  const targetSampleOptions = activeTargetColMeta?.sample_values ?? [];

  const navReadyMap: Record<TabId, boolean> = {
    run: inspectedProfile !== null || suites.length > 0,
    results: suites.length > 0,
    analysis: suites.length > 0,
    deploy: registryModels.length > 0,
  };

  // Paginated slices
  const jobsSlice = jobs.slice(jobsPage * 3, jobsPage * 3 + 3);
  const colProfiles = inspectedProfile?.column_profiles ?? [];
  const colSlice = colProfiles.slice(colsPage * 6, colsPage * 6 + 6);
  const schemaCols = schemaPreview?.columns ?? [];
  const schemaColsSlice = schemaCols.slice(colsPage * 6, colsPage * 6 + 6);
  const experiments = suiteDetail?.experiments ?? [];
  const expSlice = experiments.slice(expPage * 8, expPage * 8 + 8);
  const sweepList = activeDiagnostics?.threshold_sweep ?? [];
  const sweepSlice = sweepList.slice(sweepPage * 8, sweepPage * 8 + 8);
  const subList = activeDiagnostics?.subgroup_metrics ?? [];
  const subSlice = subList.slice(subPage * 5, subPage * 5 + 5);
  const traceSlice = traceSteps.slice(tracePage * 8, tracePage * 8 + 8);
  const regSlice = registryModels.slice(regPage * 7, regPage * 7 + 7);
  const featSchema = activeProdModel?.feature_schema ?? [];
  const featSlice = featSchema.slice(featPage * 12, featPage * 12 + 12);

  // Clean summary string for clipboard copy in Results
  const buildSuiteSummaryText = (): string => {
    if (!suiteDetail) return "";
    const sel = suiteDetail.summary.selection;
    const testM = suiteDetail.summary.final_test_report?.metrics;
    const primaryTest = testM?.[suiteDetail.objective_metric]?.value;
    return [
      `Suite: ${suiteDetail.suite_id}`,
      `Goal: ${suiteDetail.objective_direction} ${suiteDetail.objective_metric}`,
      `Selected candidate: ${sel.selected_experiment_id ?? "none"} (${sel.selected_model_family ?? "none"})`,
      `Feasible: ${sel.feasible_candidates.length}/${suiteDetail.experiments.length}`,
      `Holdout test ${suiteDetail.objective_metric}: ${fmtNum(primaryTest)}`,
      `Selection policy: ${sel.policy}`,
    ].join("\n");
  };

  const batchStats = useMemo(() => {
    if (!predictionOut || predictionOut.probabilities.length <= 1) return null;
    const total = predictionOut.probabilities.length;
    const pos = predictionOut.predicted_binary.filter((b) => b === 1).length;
    const avg = predictionOut.probabilities.reduce((a, b) => a + b, 0) / total;
    return { total, pos, posPct: (pos / total) * 100, avg };
  }, [predictionOut]);

  return (
    <div className="sheet">
      <header className="masthead">
        <div className="brand">
          <div className="brand-mark">
            <BrandMarkIcon />
          </div>
          <div>
            <div className="brand-title">NeuroForge</div>
            <div className="brand-sub">ML Experimentation</div>
          </div>
        </div>

        <nav className="top-nav" aria-label="Workflow steps">
          {TAB_META.map((item) => {
            const isActive = tab === item.id;
            const isReady = navReadyMap[item.id];
            return (
              <button
                key={item.id}
                type="button"
                aria-current={isActive ? "page" : undefined}
                className={`nav-tab ${isActive ? "nav-tab-active" : ""}`}
                onClick={() => switchTab(item.id)}
              >
                <span className="nav-num">{item.num}</span>
                <span>{item.label}</span>
                {isReady && (
                  <span
                    className={`nav-dot ${isActive ? "nav-dot-on-dark" : ""}`}
                    aria-hidden="true"
                  />
                )}
              </button>
            );
          })}
        </nav>

        <div className="masthead-meta mono">
          {health ? (
            <span>
              {health.hardware.cpu_logical_cores}c · {health.hardware.available_ram_gb}/
              {health.hardware.total_ram_gb} GB
            </span>
          ) : (
            <span>Connecting...</span>
          )}
          {pendingJobCount > 0 && <span className="status-running">{pendingJobCount} running</span>}
          <button
            type="button"
            className="btn-xs"
            aria-expanded={showGuide}
            onClick={() => setShowGuide((prev) => !prev)}
          >
            {showGuide ? "Close guide" : "How it works"}
          </button>
          <button
            type="button"
            className="btn-icon"
            title="Refresh data"
            aria-label="Refresh workspace data"
            disabled={busyAction !== null}
            onClick={() => void refreshOverview()}
          >
            <RefreshIcon />
          </button>
        </div>
      </header>

      <section
        className={`guide-shell ${showGuide ? "guide-shell-open" : ""}`}
        aria-label="How NeuroForge works"
        aria-hidden={!showGuide}
      >
        <div className="guide-shell-inner">
          <div className="guide-drawer">
            <div className="guide-top-row">
              <div className="segmented-tabs" role="tablist" aria-label="Guide view">
                <button
                  type="button"
                  role="tab"
                  aria-selected={guideTab === "guide"}
                  className={`seg-btn ${guideTab === "guide" ? "seg-btn-active" : ""}`}
                  onClick={() => setGuideTab("guide")}
                >
                  Workflow guide
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={guideTab === "trust"}
                  className={`seg-btn ${guideTab === "trust" ? "seg-btn-active" : ""}`}
                  onClick={() => setGuideTab("trust")}
                >
                  System guarantees
                </button>
              </div>
              <span className="muted-note">
                UTF-8 CSV with header row and binary target column (max 1.8 MB via web upload).
              </span>
            </div>

            {guideTab === "guide" ? (
              <div key="guide" className="guide-grid sub-enter">
                <div className="guide-item">
                  <h3>1. Choose or upload CSV</h3>
                  <p>
                    Upload a CSV or select the sample dataset, choose the target column and positive
                    value, then inspect columns for data issues.
                  </p>
                </div>
                <div className="guide-item">
                  <h3>2. Define target & rules</h3>
                  <p>
                    Choose an optimization metric and hard constraints such as minimum precision or
                    maximum latency before launching serial training.
                  </p>
                </div>
                <div className="guide-item">
                  <h3>3. Inspect trade-offs</h3>
                  <p>
                    Review feasible candidates on the Pareto chart, protected test scores,
                    calibration plots, threshold cutoffs, and CPU latency.
                  </p>
                </div>
                <div className="guide-item">
                  <h3>4. Register & score</h3>
                  <p>
                    Save any verified candidate to the registry, promote versions across stages, and
                    run single or batch inference live.
                  </p>
                </div>
              </div>
            ) : (
              <div key="trust" className="guide-grid sub-enter">
                <div className="guide-item">
                  <h3>Three-way 70/15/15 split</h3>
                  <p>
                    Data splits into training, validation, and isolated test partitions. Selection
                    and threshold tuning never inspect the test split.
                  </p>
                </div>
                <div className="guide-item">
                  <h3>Constraint-first selection</h3>
                  <p>
                    Candidates must pass every predictive and operational constraint before ranking
                    by the primary validation metric.
                  </p>
                </div>
                <div className="guide-item">
                  <h3>Measured CPU benchmarks</h3>
                  <p>
                    Warm p50/p95 latency and serialized size are measured locally; unsupported ONNX
                    or quantization strategies are flagged explicitly.
                  </p>
                </div>
                <div className="guide-item">
                  <h3>SHA-256 artifact checks</h3>
                  <p>
                    Registry versions track schema signatures and SHA-256 hashes verified before
                    loading or executing predictions.
                  </p>
                </div>
              </div>
            )}
          </div>
        </div>
      </section>

      <section className="context-bar">
        <h1 className="context-title">{currentTabMeta.title}</h1>

        <div className="run-picker-bar">
          <label className="run-picker">
            <span className="run-picker-label">
              <span>Selected run</span>
              <span className="mono">
                {suiteDetail
                  ? `${suiteDetail.summary.selection.feasible_candidates.length}/${suiteDetail.experiments.length} feasible`
                  : `${suites.length} saved`}
              </span>
            </span>
            <select
              aria-label="Selected experiment run"
              value={selectedSuiteId}
              onChange={(e) => {
                setConfirmDeleteSuiteId(null);
                setSelectedSuiteId(e.target.value);
              }}
            >
              {suites.length === 0 && <option value="">No completed runs</option>}
              {suites.map((s) => (
                <option key={s.suite_id} value={s.suite_id}>
                  {s.suite_id} / {s.selected_model_family ?? "none"} ({s.objective_metric})
                </option>
              ))}
            </select>
          </label>

          {selectedSuiteId && (
            confirmDeleteSuiteId === selectedSuiteId ? (
              <div className="btn-row-tight">
                <button
                  type="button"
                  className="btn-xs btn-danger-outline"
                  disabled={busyAction !== null}
                  onClick={() => void handleDeleteSuite(selectedSuiteId)}
                >
                  {busyAction === "delete-suite" ? "Removing..." : "Confirm remove"}
                </button>
                <button
                  type="button"
                  className="btn-xs"
                  disabled={busyAction !== null}
                  onClick={() => setConfirmDeleteSuiteId(null)}
                >
                  Cancel
                </button>
              </div>
            ) : (
              <button
                type="button"
                className="btn-icon"
                title="Delete selected run"
                aria-label="Delete selected run"
                disabled={busyAction !== null}
                onClick={() => setConfirmDeleteSuiteId(selectedSuiteId)}
              >
                <TrashIcon />
              </button>
            )
          )}
        </div>
      </section>

      {errorBanner && (
        <div className="error-banner" role="alert">
          <div className="error-banner-body">
            <AlertCircleIcon />
            <span>
              <strong>Error:</strong> {errorBanner}
            </span>
          </div>
          <button type="button" className="btn-ghost" onClick={() => setErrorBanner(null)}>
            Dismiss
          </button>
        </div>
      )}

      <main className="workspace-stage">
        {initialLoading ? (
          <div className="band empty-panel">
            <div className="skeleton-block" />
          </div>
        ) : (
          <div
            key={tab}
            className={`tab-pane ${supportsViewTransition ? "" : "tab-pane-fallback"}`}
          >
            {tab === "run" && (
              <div className="split-main pane-row">
                <section className="col-primary pane-col">
                  <div className="pane-scroll pane-run-form">
                    <div className="run-section">
                      {suites.length === 0 && jobs.length === 0 && !dismissWelcome && (
                        <div className="welcome-strip">
                          <span>
                            New workspace: run the built-in 20s churn sample or upload a binary `.csv`
                            file.
                          </span>
                          <div className="btn-row-tight">
                            <button
                              type="button"
                              className="btn-primary"
                              disabled={busyAction !== null}
                              onClick={() => void handleRunDemo()}
                            >
                              {busyAction === "launch" ? "Starting..." : "Run sample demo"}
                            </button>
                            <button
                              type="button"
                              className="btn-xs"
                              onClick={() => setDismissWelcome(true)}
                            >
                              Hide
                            </button>
                          </div>
                        </div>
                      )}

                      <div className="inline-header-row">
                        <h2 className="section-head">Objective</h2>
                        <div className="preset-row">
                          {GOAL_PRESETS.map((p) => (
                            <button
                              key={p.id}
                              type="button"
                              className="btn-xs"
                              onClick={() => applyPreset(p)}
                            >
                              {p.label}
                            </button>
                          ))}
                        </div>
                      </div>

                      <label className="field">
                        <span>Objective text</span>
                        <textarea
                          rows={3}
                          maxLength={4000}
                          value={objectivePrompt}
                          placeholder={GOAL_PRESETS[0].prompt}
                          onChange={(e) => setObjectivePrompt(e.target.value)}
                        />
                      </label>
                      <div className="btn-row">
                        <button
                          type="button"
                          className="btn-secondary"
                          disabled={busyAction !== null || objectivePrompt.trim().length === 0}
                          onClick={() => void handleInterpret()}
                        >
                          {busyAction === "interpret" ? "Parsing..." : "Parse into settings"}
                        </button>
                        <button
                          type="button"
                          className="btn-secondary"
                          disabled={busyAction !== null}
                          onClick={() => void handleProfile()}
                        >
                          {busyAction === "profile" ? "Inspecting..." : "Inspect dataset"}
                        </button>
                        <input
                          ref={fileInputRef}
                          type="file"
                          accept=".csv,text/csv"
                          aria-label="Upload CSV dataset"
                          className="sr-only-input"
                          onChange={(e) => void handleCsvUpload(e)}
                        />
                        <button
                          type="button"
                          className="btn-secondary"
                          disabled={busyAction !== null}
                          onClick={() => fileInputRef.current?.click()}
                        >
                          <PlusIcon />
                          {busyAction === "upload" ? "Uploading..." : "Upload CSV"}
                        </button>
                      </div>

                      {draft && (
                        <div className="notice-box notice-compact">
                          <span>
                            <strong>Parsed:</strong> {draft.rationale}
                            {draft.ambiguities.length > 0 && ` (${draft.ambiguities.join("; ")})`}
                          </span>
                          <button
                            type="button"
                            className="btn-ghost btn-tight"
                            onClick={() => setDraft(null)}
                          >
                            Clear
                          </button>
                        </div>
                      )}
                    </div>

                    <hr className="rule-divider-tight" />

                    <div className="run-section">
                      <h2 className="section-head">Dataset & constraints</h2>
                      <div className="form-grid-4">
                        <label className="field">
                          <span>Dataset CSV</span>
                          <select value={datasetPath} onChange={(e) => setDatasetPath(e.target.value)}>
                            {datasets.map((d) => (
                              <option key={d.relative_path} value={d.relative_path}>
                                {d.relative_path} ({(d.size_bytes / 1024).toFixed(1)} KB)
                              </option>
                            ))}
                          </select>
                        </label>
                        <label className="field">
                          <span>Target column</span>
                          {schemaPreview && schemaPreview.columns.length > 0 ? (
                            <select
                              aria-label="Target column"
                              value={targetCol}
                              onChange={(e) => handleTargetChange(e.target.value)}
                            >
                              {!schemaPreview.columns.some((c) => c.name === targetCol) && (
                                <option value={targetCol}>{targetCol}</option>
                              )}
                              {schemaPreview.columns.map((c) => (
                                <option key={c.name} value={c.name}>
                                  {c.name}
                                  {c.inferred_binary ? " (binary)" : ""}
                                </option>
                              ))}
                            </select>
                          ) : (
                            <input value={targetCol} onChange={(e) => setTargetCol(e.target.value)} />
                          )}
                        </label>
                        <label className="field">
                          <span>Positive value</span>
                          {targetSampleOptions.length > 0 ? (
                            <select
                              aria-label="Positive outcome value"
                              value={positiveClass}
                              onChange={(e) => setPositiveClass(e.target.value)}
                            >
                              {!targetSampleOptions.includes(positiveClass) && (
                                <option value={positiveClass}>{positiveClass}</option>
                              )}
                              {targetSampleOptions.map((val) => (
                                <option key={val} value={val}>
                                  {val}
                                </option>
                              ))}
                            </select>
                          ) : (
                            <input
                              value={positiveClass}
                              onChange={(e) => setPositiveClass(e.target.value)}
                            />
                          )}
                        </label>
                        <label className="field">
                          <span>Main metric</span>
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
                      <div className="muted-note helper-line">
                        <strong>{metric}:</strong>{" "}
                        {METRIC_HINTS[metric] ?? "Validation score used to rank feasible models."}
                      </div>

                      <div className="run-bottom-grid">
                        <div className="run-models-options">
                          <div className="field">
                            <span>Model families</span>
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

                          <div className="checks-grid-single">
                            <label className="check-item">
                              <input
                                type="checkbox"
                                checked={ackIid}
                                onChange={(e) => setAckIid(e.target.checked)}
                              />
                              Independent rows (non-temporal)
                            </label>
                            <label className="check-item">
                              <input
                                type="checkbox"
                                checked={benchmarkEnabled}
                                onChange={(e) => setBenchmarkEnabled(e.target.checked)}
                              />
                              Benchmark ONNX speed & model size
                            </label>
                            <label className="check-item">
                              <input
                                type="checkbox"
                                checked={agentEnabled}
                                onChange={(e) => setAgentEnabled(e.target.checked)}
                              />
                              Bounded agent search ({maxIterations} steps)
                            </label>
                            <label className="check-item">
                              <input
                                type="checkbox"
                                checked={hpoEnabled}
                                onChange={(e) => setHpoEnabled(e.target.checked)}
                              />
                              Hyperparameter search (Optuna)
                            </label>
                            <label className="check-item">
                              <input
                                type="checkbox"
                                checked={tuneThreshold}
                                onChange={(e) => setTuneThreshold(e.target.checked)}
                              />
                              Tune classification cutoff on validation split
                            </label>
                          </div>
                        </div>

                        <div className="constraints-box">
                          <div className="constraints-head">
                            <span className="field-label">Pass / fail rules ({constraints.length})</span>
                            <button type="button" className="btn-xs" onClick={addConstraint}>
                              <PlusIcon />
                              Add rule
                            </button>
                          </div>
                          {constraints.length === 0 ? (
                            <div className="muted-note">
                              No rules set; candidates rank solely by {metric}.
                            </div>
                          ) : (
                            constraints.map((c, idx) => (
                              <div key={idx} className="constraint-row">
                                <select
                                  aria-label={`Rule ${idx + 1} metric`}
                                  value={c.metric}
                                  onChange={(e) => updateConstraint(idx, { metric: e.target.value })}
                                >
                                  {CONSTRAINT_METRICS.map((m) => (
                                    <option key={m} value={m}>
                                      {m}
                                    </option>
                                  ))}
                                </select>
                                <select
                                  aria-label={`Rule ${idx + 1} operator`}
                                  value={c.operator}
                                  onChange={(e) =>
                                    updateConstraint(idx, {
                                      operator: e.target.value as ConstraintSpec["operator"],
                                    })
                                  }
                                >
                                  <option value=">=">&gt;=</option>
                                  <option value="<=">&lt;=</option>
                                  <option value=">">&gt;</option>
                                  <option value="<">&lt;</option>
                                </select>
                                <input
                                  type="number"
                                  step="any"
                                  aria-label={`Rule ${idx + 1} threshold`}
                                  value={c.threshold}
                                  onChange={(e) => {
                                    const v = Number(e.target.value);
                                    if (Number.isFinite(v)) {
                                      updateConstraint(idx, { threshold: v });
                                    }
                                  }}
                                />
                                <button
                                  type="button"
                                  className="btn-icon"
                                  aria-label={`Remove rule ${idx + 1}`}
                                  onClick={() => removeConstraint(idx)}
                                >
                                  <TrashIcon />
                                </button>
                              </div>
                            ))
                          )}
                        </div>
                      </div>
                    </div>
                  </div>

                  <div className="pane-footer">
                    <div className="btn-row">
                      <button
                        type="button"
                        className="btn-primary"
                        disabled={busyAction !== null}
                        onClick={() => void handleLaunchSuite()}
                      >
                        {busyAction === "launch" ? "Queuing..." : "Start experiment run"}
                      </button>
                      <label className="inline-num">
                        <span>Agent steps</span>
                        <input
                          type="number"
                          min={1}
                          max={15}
                          value={maxIterations}
                          onChange={(e) => setMaxIterations(Number(e.target.value) || 4)}
                        />
                      </label>
                      {agentEnabled && (
                        <label className="inline-num">
                          <span>Planner</span>
                          <select
                            aria-label="Agent planner backend"
                            value={agentBackend}
                            onChange={(e) => {
                              plannerPickedRef.current = true;
                              setAgentBackend(e.target.value as "heuristic" | "openai_compatible");
                            }}
                          >
                            <option value="heuristic">Local heuristic</option>
                            <option value="openai_compatible" disabled={!health?.llm_configured}>
                              {health?.llm_configured
                                ? `LLM (${health.llm_model ?? "openai_compatible"})`
                                : "LLM (no API key)"}
                            </option>
                          </select>
                        </label>
                      )}
                    </div>
                    <span className="muted-note">Serial local CPU · 70/15/15 split</span>
                  </div>
                </section>

                <aside className="col-secondary pane-col">
                  <div className="pane-subband">
                    <div className="inline-header-row">
                      <h2 className="section-head">Jobs ({jobs.length})</h2>
                      {latestSucceededJob && (
                        <button
                          type="button"
                          className="btn-primary btn-xs"
                          onClick={() => switchTab("results", latestSucceededJob.suite_id!)}
                        >
                          Open {latestSucceededJob.suite_id}
                        </button>
                      )}
                    </div>

                    {jobs.length === 0 ? (
                      <div className="muted-note">
                        No active jobs in this session. Press <strong>Start experiment run</strong>{" "}
                        to queue a training suite.
                      </div>
                    ) : (
                      <>
                        <div className="table-wrap">
                          <table className="data-table">
                            <thead>
                              <tr>
                                <th>Job ID</th>
                                <th>Status</th>
                                <th>Outcome</th>
                              </tr>
                            </thead>
                            <tbody>
                              {jobsSlice.map((j) => {
                                const elapsed =
                                  j.status === "RUNNING" || j.status === "QUEUED"
                                    ? ` · ${formatElapsed(j.started_at_utc, j.created_at_utc, nowMs)}`
                                    : "";
                                return (
                                  <tr key={j.job_id}>
                                    <td className="mono">{j.job_id}</td>
                                    <td>
                                      <span className={`badge badge-${j.status.toLowerCase()}`}>
                                        {j.status}
                                        {elapsed}
                                      </span>
                                    </td>
                                    <td>
                                      {j.suite_id ? (
                                        <button
                                          type="button"
                                          className="link-btn mono"
                                          onClick={() => switchTab("results", j.suite_id!)}
                                        >
                                          Open {j.suite_id}
                                        </button>
                                      ) : (
                                        <span className="muted-note">
                                          {j.error_message ??
                                            String(j.request_summary.dataset ?? "")}
                                        </span>
                                      )}
                                    </td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                        <TablePager
                          total={jobs.length}
                          pageSize={3}
                          page={jobsPage}
                          onPageChange={setJobsPage}
                        />
                      </>
                    )}
                  </div>

                  <div className="pane-scroll pane-dataset-zone">
                    <h2 className="section-head">
                      Dataset health{" "}
                      {inspectedProfile
                        ? `(${inspectedProfile.column_profiles.length} columns)`
                        : schemaCols.length > 0
                          ? `(${schemaCols.length} detected)`
                          : ""}
                    </h2>

                    {inspectedProfile ? (
                      <>
                        <div className="kpi-row">
                          <div className="kpi-mini">
                            <span>Shape</span>
                            <strong className="mono">
                              {inspectedProfile.dataset_fingerprint.num_rows} ×{" "}
                              {inspectedProfile.dataset_fingerprint.num_columns}
                            </strong>
                          </div>
                          <div className="kpi-mini">
                            <span>Positive rate</span>
                            <strong className="mono">
                              {(inspectedProfile.target_analysis.positive_ratio * 100).toFixed(1)}% (
                              {inspectedProfile.target_analysis.imbalance_severity})
                            </strong>
                          </div>
                          <div className="kpi-mini">
                            <span>Duplicates</span>
                            <strong className="mono">{inspectedProfile.duplicate_row_count}</strong>
                          </div>
                        </div>

                        {inspectedProfile.findings.length > 0 && (
                          <div className="findings-list">
                            {inspectedProfile.findings.slice(0, 3).map((f, i) => (
                              <div key={i} className="finding-item">
                                <span className={`badge badge-${f.severity.toLowerCase()}`}>
                                  {f.category}
                                </span>
                                <span>{f.message}</span>
                              </div>
                            ))}
                          </div>
                        )}

                        {inspectedProfile.recommendations.length > 0 && (
                          <div>
                            <div className="subhead">Recommendations</div>
                            <ul className="plain-list">
                              {inspectedProfile.recommendations.slice(0, 2).map((r, i) => (
                                <li key={i}>{r}</li>
                              ))}
                            </ul>
                          </div>
                        )}

                        {colProfiles.length > 0 && (
                          <div>
                            <div className="subhead">Column health</div>
                            <div className="table-wrap">
                              <table className="data-table">
                                <thead>
                                  <tr>
                                    <th>Column</th>
                                    <th>Role</th>
                                    <th>Missing</th>
                                    <th>Unique</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {colSlice.map((col) => (
                                    <tr key={col.name}>
                                      <td className="mono">{col.name}</td>
                                      <td>{col.inferred_role}</td>
                                      <td className="mono">
                                        {(col.missing_ratio * 100).toFixed(1)}%
                                      </td>
                                      <td className="mono">{col.unique_count}</td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                            <TablePager
                              total={colProfiles.length}
                              pageSize={6}
                              page={colsPage}
                              onPageChange={setColsPage}
                            />
                          </div>
                        )}
                      </>
                    ) : schemaCols.length > 0 ? (
                      <>
                        <p className="muted-note">
                          Header schema preview ({schemaPreview?.row_preview_count ?? 0} sampled rows).
                          Click <strong>Inspect dataset</strong> for missingness, class balance,
                          and leakage checks.
                        </p>
                        <div className="table-wrap mt-8">
                          <table className="data-table">
                            <thead>
                              <tr>
                                <th>Column</th>
                                <th>Type</th>
                                <th>Target candidate</th>
                                <th>Sample values</th>
                              </tr>
                            </thead>
                            <tbody>
                              {schemaColsSlice.map((c) => (
                                <tr key={c.name}>
                                  <td className="mono">{c.name}</td>
                                  <td className="mono">{c.dtype}</td>
                                  <td>{c.inferred_binary ? "binary" : "-"}</td>
                                  <td className="mono muted-note">
                                    {c.sample_values.slice(0, 3).join(", ")}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                        <TablePager
                          total={schemaCols.length}
                          pageSize={6}
                          page={colsPage}
                          onPageChange={setColsPage}
                        />
                      </>
                    ) : (
                      <div className="empty-inline">
                        Click <strong>Inspect dataset</strong> on the left to inspect columns,
                        imbalance, and leakage warnings.
                      </div>
                    )}
                  </div>
                </aside>
              </div>
            )}

            {tab === "results" && (
              <>
                {suiteLoading ? (
                  <div className="band empty-panel">
                    <div className="skeleton-block" />
                  </div>
                ) : !suiteDetail ? (
                  <div className="band empty-panel">
                    <h2 className="section-head">No completed runs</h2>
                    <p className="muted-note">
                      Run an experiment suite first to compare candidates, constraint checks,
                      Pareto trade-offs, and test-split scores.
                    </p>
                    <div className="btn-row mt-12">
                      <button
                        type="button"
                        className="btn-primary"
                        disabled={busyAction !== null}
                        onClick={() => void handleRunDemo()}
                      >
                        {busyAction === "launch" ? "Starting..." : "Run sample demo"}
                      </button>
                      <button
                        type="button"
                        className="btn-secondary"
                        onClick={() => switchTab("run")}
                      >
                        Go to Setup
                      </button>
                    </div>
                  </div>
                ) : (
                  <>
                    <section className="summary-strip">
                      <div className="summary-cell">
                        <div className="summary-label">Selected model</div>
                        <div className="summary-val mono">
                          {suiteDetail.summary.selection.selected_experiment_id ?? "None"}
                        </div>
                        <div className="summary-sub">
                          {suiteDetail.summary.selection.selected_model_family ??
                            "No candidate passed all constraints"}
                        </div>
                      </div>

                      <div className="summary-cell">
                        <div className="summary-label">Target metric</div>
                        <div className="summary-val mono">
                          {suiteDetail.objective_direction} {suiteDetail.objective_metric}
                        </div>
                        <div className="summary-sub">Ranked strictly on validation split</div>
                      </div>

                      <div className="summary-cell">
                        <div className="summary-label">Feasible runs</div>
                        <div className="summary-val mono">
                          {suiteDetail.summary.selection.feasible_candidates.length} /{" "}
                          {suiteDetail.experiments.length}
                        </div>
                        <div className="summary-sub">Passed all configured rules</div>
                      </div>

                      <div className="summary-cell summary-cell-inverse">
                        <div className="summary-label">
                          Test set score (protected 15% split)
                        </div>
                        <div className="summary-val mono">
                          {fmtNum(
                            suiteDetail.summary.final_test_report?.metrics[
                              suiteDetail.objective_metric
                            ]?.value,
                          )}
                        </div>
                        <div className="summary-sub mono">
                          P {fmtNum(suiteDetail.summary.final_test_report?.metrics["precision"]?.value, 3)}{" "}
                          · R {fmtNum(suiteDetail.summary.final_test_report?.metrics["recall"]?.value, 3)}{" "}
                          · F1 {fmtNum(suiteDetail.summary.final_test_report?.metrics["f1"]?.value, 3)}{" "}
                          · AUC {fmtNum(suiteDetail.summary.final_test_report?.metrics["roc_auc"]?.value, 3)}
                        </div>
                      </div>
                    </section>

                    <div className="split-main pane-row">
                      <section className="col-primary pane-col">
                        <div className="pane-scroll">
                          <div className="inline-header-row">
                            <h2 className="section-head">Pareto trade-off</h2>
                            <button
                              type="button"
                              className="btn-xs"
                              onClick={() => copyText("summary", buildSuiteSummaryText())}
                            >
                              {copiedNote === "summary" ? "Copied summary" : "Copy summary"}
                            </button>
                          </div>

                          <ParetoScatterChart
                            entries={suiteDetail.summary.selection.pareto_frontier}
                            selectedId={
                              activeExperiment?.experiment_id ??
                              suiteDetail.summary.selection.selected_experiment_id
                            }
                            onSelectExperiment={(expId) => setSelectedExpId(expId)}
                          />

                          {activeExperiment && (
                            <div key={activeExperiment.experiment_id} className="detail-card sub-enter">
                              <div className="detail-head">
                                <div>
                                  <strong className="mono">{activeExperiment.experiment_id}</strong>{" "}
                                  <span className="muted-note">
                                    ({activeExperiment.model_family ?? "unknown"}
                                    {activeExperiment.duration_seconds !== null
                                      ? ` · ${activeExperiment.duration_seconds.toFixed(2)}s`
                                      : ""}
                                    )
                                  </span>
                                </div>
                                <button
                                  type="button"
                                  className="btn-secondary"
                                  onClick={() => switchTab("analysis")}
                                >
                                  Open analysis
                                </button>
                              </div>

                              {activeExperiment.validation_report && (
                                <div className="metrics-grid-6">
                                  {["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"].map(
                                    (mName) => (
                                      <div key={mName} className="kpi-mini">
                                        <span>{mName}</span>
                                        <strong className="mono">
                                          {fmtNum(
                                            activeExperiment.validation_report?.metrics[mName]
                                              ?.value,
                                          )}
                                        </strong>
                                      </div>
                                    ),
                                  )}
                                </div>
                              )}

                              {activeExperiment.constraint_results.length > 0 && (
                                <div className="rule-pills-row">
                                  {activeExperiment.constraint_results.map((cr, i) => (
                                    <span
                                      key={i}
                                      className={`badge ${
                                        cr.passed ? "badge-succeeded" : "badge-failed"
                                      }`}
                                    >
                                      {cr.passed ? "PASS" : "FAIL"} {cr.metric} {cr.operator}{" "}
                                      {cr.threshold} ({fmtNum(cr.observed_value, 3)})
                                    </span>
                                  ))}
                                </div>
                              )}

                              {extractResolvedParams(activeExperiment.config_snapshot).length > 0 && (
                                <div className="kv-inline-line mono muted-note">
                                  Params:{" "}
                                  {extractResolvedParams(activeExperiment.config_snapshot)
                                    .slice(0, 5)
                                    .map(([k, v]) => `${k}=${v}`)
                                    .join(" · ")}
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      </section>

                      <aside className="col-secondary pane-col">
                        <div className="pane-head">
                          <h2 className="section-head">Candidates ({experiments.length})</h2>
                          {suiteDetail.summary.selection.selected_experiment_id ? (
                            <div className="selection-note compact-note">
                              {suiteDetail.summary.selection.reason}
                            </div>
                          ) : (
                            <div className="selection-note compact-note">
                              No candidate met every constraint. Failed checks per run:
                              <ul className="plain-list compact-reject-list">
                                {Object.entries(suiteDetail.summary.selection.rejected_candidates)
                                  .slice(0, 3)
                                  .map(([cid, why]) => (
                                    <li key={cid}>
                                      <strong className="mono">{cid}:</strong> {why}
                                    </li>
                                  ))}
                              </ul>
                            </div>
                          )}
                        </div>

                        <div className="pane-scroll">
                          <div className="table-wrap">
                            <table className="data-table data-table-interactive">
                              <thead>
                                <tr>
                                  <th>ID</th>
                                  <th>Model</th>
                                  <th>Val {suiteDetail.objective_metric}</th>
                                  <th>p95 (ms)</th>
                                  <th>Rules</th>
                                  <th>Save</th>
                                </tr>
                              </thead>
                              <tbody>
                                {expSlice.map((exp) => {
                                  const pVal =
                                    exp.validation_report?.metrics[suiteDetail.objective_metric]
                                      ?.value;
                                  const p95 = exp.benchmark_summary?.best_p95_ms as
                                    | number
                                    | undefined;
                                  const isSelected = exp.experiment_id === selectedExpId;
                                  return (
                                    <tr
                                      key={exp.experiment_id}
                                      tabIndex={0}
                                      className={isSelected ? "row-selected" : ""}
                                      onClick={() => setSelectedExpId(exp.experiment_id)}
                                      onKeyDown={(e) => {
                                        if (e.key === "Enter" || e.key === " ") {
                                          e.preventDefault();
                                          setSelectedExpId(exp.experiment_id);
                                        }
                                      }}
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
                                          {exp.feasible ? "PASS" : "FAIL"}
                                        </span>
                                      </td>
                                      <td>
                                        {exp.artifact_manifest && (
                                          <button
                                            type="button"
                                            className="btn-xs"
                                            disabled={busyAction !== null}
                                            onClick={(e) => {
                                              e.stopPropagation();
                                              void handleRegister(exp.experiment_id);
                                            }}
                                          >
                                            Save
                                          </button>
                                        )}
                                      </td>
                                    </tr>
                                  );
                                })}
                              </tbody>
                            </table>
                          </div>
                          <TablePager
                            total={experiments.length}
                            pageSize={8}
                            page={expPage}
                            onPageChange={setExpPage}
                          />
                        </div>

                        <div className="pane-footer">
                          <div className="register-bar">
                            <label className="field">
                              <span>Registry name</span>
                              <input
                                value={regModelName}
                                onChange={(e) => setRegModelName(e.target.value)}
                              />
                            </label>
                            <label className="field">
                              <span>Runtime</span>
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
                              Set PRODUCTION
                            </label>
                          </div>
                        </div>
                      </aside>
                    </div>
                  </>
                )}
              </>
            )}

            {tab === "analysis" && (
              <>
                {!suiteDetail ? (
                  <div className="band empty-panel">
                    <h2 className="section-head">No diagnostics available</h2>
                    <p className="muted-note">
                      Complete a run to inspect calibration curves, threshold sweeps, subgroup
                      errors, ONNX speed, and search logs.
                    </p>
                    <div className="btn-row mt-12">
                      <button
                        type="button"
                        className="btn-primary"
                        disabled={busyAction !== null}
                        onClick={() => void handleRunDemo()}
                      >
                        {busyAction === "launch" ? "Starting..." : "Run sample demo"}
                      </button>
                      <button
                        type="button"
                        className="btn-secondary"
                        onClick={() => switchTab("run")}
                      >
                        Go to Setup
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="analysis-cockpit">
                    <section className="analysis-ribbon">
                      <div className="analysis-ribbon-top">
                        <div className="segmented-tabs" role="tablist" aria-label="Analysis view">
                          <button
                            type="button"
                            role="tab"
                            aria-selected={analysisLens === "curves"}
                            className={`seg-btn ${analysisLens === "curves" ? "seg-btn-active" : ""}`}
                            onClick={() => setAnalysisLens("curves")}
                          >
                            Curves
                          </button>
                          <button
                            type="button"
                            role="tab"
                            aria-selected={analysisLens === "thresholds"}
                            className={`seg-btn ${
                              analysisLens === "thresholds" ? "seg-btn-active" : ""
                            }`}
                            onClick={() => setAnalysisLens("thresholds")}
                          >
                            Thresholds & slices
                          </button>
                          <button
                            type="button"
                            role="tab"
                            aria-selected={analysisLens === "benchmarks"}
                            className={`seg-btn ${
                              analysisLens === "benchmarks" ? "seg-btn-active" : ""
                            }`}
                            onClick={() => setAnalysisLens("benchmarks")}
                          >
                            Runtime
                          </button>
                          <button
                            type="button"
                            role="tab"
                            aria-selected={analysisLens === "planner"}
                            className={`seg-btn ${analysisLens === "planner" ? "seg-btn-active" : ""}`}
                            onClick={() => setAnalysisLens("planner")}
                          >
                            Search log ({traceSteps.length})
                          </button>
                        </div>

                        <label className="inline-num">
                          <span>Candidate:</span>
                          <select
                            aria-label="Inspect candidate"
                            value={activeExperiment?.experiment_id ?? ""}
                            onChange={(e) => setSelectedExpId(e.target.value)}
                          >
                            {suiteDetail.experiments.map((e) => (
                              <option key={e.experiment_id} value={e.experiment_id}>
                                {e.experiment_id} ({e.model_family ?? "unknown"})
                              </option>
                            ))}
                          </select>
                        </label>
                      </div>

                      {activeDiagnostics && (
                        <div className="kpi-ribbon">
                          <div className="kpi-chip">
                            <span>Brier</span>
                            <strong className="mono">{fmtNum(activeDiagnostics.brier_score)}</strong>
                          </div>
                          <div className="kpi-chip">
                            <span>ECE</span>
                            <strong className="mono">{fmtNum(activeDiagnostics.ece)}</strong>
                          </div>
                          <div className="kpi-chip">
                            <span>Log loss</span>
                            <strong className="mono">{fmtNum(activeDiagnostics.log_loss)}</strong>
                          </div>
                          <div className="kpi-chip">
                            <span>Eval thr</span>
                            <strong className="mono">
                              {fmtNum(activeDiagnostics.threshold_used, 2)}
                            </strong>
                          </div>
                          <div className="kpi-chip">
                            <span>Rec thr</span>
                            <strong className="mono">
                              {fmtNum(activeDiagnostics.recommended_validation_threshold, 2)}
                            </strong>
                          </div>
                          <div className="kpi-chip">
                            <span>TP / FP</span>
                            <strong className="mono">
                              {activeDiagnostics.confusion_matrix.tp} /{" "}
                              {activeDiagnostics.confusion_matrix.fp}
                            </strong>
                          </div>
                          <div className="kpi-chip">
                            <span>FN / TN</span>
                            <strong className="mono">
                              {activeDiagnostics.confusion_matrix.fn} /{" "}
                              {activeDiagnostics.confusion_matrix.tn}
                            </strong>
                          </div>
                        </div>
                      )}
                    </section>

                    <div key={analysisLens} className="lens-stage sub-enter">
                      {analysisLens === "curves" && (
                        <>
                          {!activeDiagnostics ? (
                            <div className="band empty-panel">
                              <div>
                                Diagnostics have not been computed for{" "}
                                <span className="mono">{activeExperiment?.experiment_id}</span> yet.
                              </div>
                              {activeExperiment?.artifact_manifest && (
                                <button
                                  type="button"
                                  className="btn-primary mt-12"
                                  disabled={busyAction !== null}
                                  onClick={() => void handleRunDiagnostics()}
                                >
                                  {busyAction === "diagnose"
                                    ? "Computing..."
                                    : "Compute validation diagnostics"}
                                </button>
                              )}
                            </div>
                          ) : (
                            <div className="pane-scroll">
                              <div className="curves-grid-4">
                                <CurveSvgChart
                                  points={activeDiagnostics.roc_curve}
                                  title="ROC curve"
                                  xLabel="False positive rate"
                                  yLabel="True positive rate"
                                  diagonal
                                  strokeColor="#16a34a"
                                />
                                <CurveSvgChart
                                  points={activeDiagnostics.pr_curve}
                                  title="Precision-recall curve"
                                  xLabel="Recall"
                                  yLabel="Precision"
                                  strokeColor="#eab308"
                                />
                                <CalibrationPlot diagnostics={activeDiagnostics} />
                                <ThresholdSweepChart
                                  sweep={activeDiagnostics.threshold_sweep}
                                  recommendedThreshold={
                                    activeDiagnostics.recommended_validation_threshold
                                  }
                                />
                              </div>

                              <div className="split-even split-embedded">
                                <div className="embedded-col">
                                  <div className="subhead">Validation observations</div>
                                  <ul className="plain-list">
                                    {activeDiagnostics.observations.slice(0, 4).map((o, i) => (
                                      <li key={`obs-${i}`}>{o}</li>
                                    ))}
                                  </ul>
                                  {activeDiagnostics.hypotheses.length > 0 && (
                                    <>
                                      <div className="subhead">Follow-up checks</div>
                                      <ul className="plain-list">
                                        {activeDiagnostics.hypotheses.slice(0, 2).map((h, i) => (
                                          <li key={`hyp-${i}`} className="muted-note">
                                            {h.replace(/^Hypothesis:\s*/i, "")}
                                          </li>
                                        ))}
                                      </ul>
                                    </>
                                  )}
                                </div>
                                <div className="embedded-col">
                                  <div className="subhead">Feature importance (permutation drop)</div>
                                  <div className="table-wrap">
                                    <table className="data-table">
                                      <thead>
                                        <tr>
                                          <th>Feature</th>
                                          <th>Mean drop</th>
                                          <th>Std</th>
                                        </tr>
                                      </thead>
                                      <tbody>
                                        {activeDiagnostics.feature_importances.slice(0, 5).map((fi) => (
                                          <tr key={fi.feature}>
                                            <td className="mono">{fi.feature}</td>
                                            <td className="mono">{fi.importance_mean.toFixed(4)}</td>
                                            <td className="mono">{fi.importance_std.toFixed(4)}</td>
                                          </tr>
                                        ))}
                                      </tbody>
                                    </table>
                                  </div>
                                </div>
                              </div>
                            </div>
                          )}
                        </>
                      )}

                      {analysisLens === "thresholds" && (
                        <>
                          {!activeDiagnostics ? (
                            <div className="band empty-panel">
                              <div>
                                Compute validation diagnostics first to inspect cutoff sweeps and
                                subgroup error slices.
                              </div>
                              {activeExperiment?.artifact_manifest && (
                                <button
                                  type="button"
                                  className="btn-primary mt-12"
                                  disabled={busyAction !== null}
                                  onClick={() => void handleRunDiagnostics()}
                                >
                                  {busyAction === "diagnose"
                                    ? "Computing..."
                                    : "Compute validation diagnostics"}
                                </button>
                              )}
                            </div>
                          ) : (
                            <div className="split-even pane-row">
                              <section className="col-primary pane-col">
                                <div className="pane-head">
                                  <h2 className="section-head">Threshold sweep</h2>
                                  <div className="muted-note">
                                    Recommended validation cutoff:{" "}
                                    <strong className="mono">
                                      {fmtNum(activeDiagnostics.recommended_validation_threshold, 2)}
                                    </strong>
                                  </div>
                                </div>
                                <div className="pane-scroll">
                                  {sweepList.length === 0 ? (
                                    <div className="empty-inline">
                                      No threshold sweep points recorded.
                                    </div>
                                  ) : (
                                    <>
                                      <div className="table-wrap">
                                        <table className="data-table">
                                          <thead>
                                            <tr>
                                              <th>Threshold</th>
                                              <th>Precision</th>
                                              <th>Recall</th>
                                              <th>F1</th>
                                              <th>Accuracy</th>
                                              <th>Positives</th>
                                              <th>Rules</th>
                                            </tr>
                                          </thead>
                                          <tbody>
                                            {sweepSlice.map((pt) => {
                                              const isRec =
                                                activeDiagnostics.recommended_validation_threshold !==
                                                  null &&
                                                Math.abs(
                                                  pt.threshold -
                                                    activeDiagnostics.recommended_validation_threshold,
                                                ) < 0.005;
                                              return (
                                                <tr
                                                  key={pt.threshold}
                                                  className={isRec ? "row-selected" : ""}
                                                >
                                                  <td className="mono">{pt.threshold.toFixed(2)}</td>
                                                  <td className="mono">{fmtNum(pt.precision, 3)}</td>
                                                  <td className="mono">{fmtNum(pt.recall, 3)}</td>
                                                  <td className="mono">{fmtNum(pt.f1, 3)}</td>
                                                  <td className="mono">{fmtNum(pt.accuracy, 3)}</td>
                                                  <td className="mono">{pt.predicted_positives}</td>
                                                  <td>
                                                    <span
                                                      className={`badge ${
                                                        pt.feasible ? "badge-succeeded" : "badge-failed"
                                                      }`}
                                                    >
                                                      {pt.feasible ? "PASS" : "FAIL"}
                                                    </span>
                                                  </td>
                                                </tr>
                                              );
                                            })}
                                          </tbody>
                                        </table>
                                      </div>
                                      <TablePager
                                        total={sweepList.length}
                                        pageSize={8}
                                        page={sweepPage}
                                        onPageChange={setSweepPage}
                                      />
                                    </>
                                  )}
                                </div>
                              </section>

                              <section className="col-secondary pane-col">
                                <div className="pane-scroll">
                                  <h2 className="section-head">Subgroup metrics & leakage scope</h2>
                                  {subList.length > 0 && (
                                    <>
                                      <div className="table-wrap">
                                        <table className="data-table">
                                          <thead>
                                            <tr>
                                              <th>Feature</th>
                                              <th>Slice</th>
                                              <th>N</th>
                                              <th>Precision</th>
                                              <th>Recall</th>
                                              <th>FP / FN</th>
                                            </tr>
                                          </thead>
                                          <tbody>
                                            {subSlice.map((s, idx) => (
                                              <tr key={`${s.feature}:${s.slice_value}:${idx}`}>
                                                <td className="mono">{s.feature}</td>
                                                <td className="mono">{s.slice_value}</td>
                                                <td className="mono">{s.count}</td>
                                                <td className="mono">{fmtNum(s.precision, 3)}</td>
                                                <td className="mono">{fmtNum(s.recall, 3)}</td>
                                                <td className="mono">
                                                  {s.fp_count} / {s.fn_count}
                                                </td>
                                              </tr>
                                            ))}
                                          </tbody>
                                        </table>
                                      </div>
                                      <TablePager
                                        total={subList.length}
                                        pageSize={5}
                                        page={subPage}
                                        onPageChange={setSubPage}
                                      />
                                    </>
                                  )}

                                  {suiteDetail.dataset_profile && (
                                    <div className="mt-8">
                                      <div className="subhead">Leakage checks</div>
                                      <div className="muted-note">
                                        Scope: {suiteDetail.dataset_profile.leakage_assessment.scope}{" "}
                                        · Checked:{" "}
                                        {suiteDetail.dataset_profile.leakage_assessment.checked_signals.join(
                                          ", ",
                                        )}
                                      </div>
                                      <ul className="plain-list">
                                        {suiteDetail.dataset_profile.leakage_assessment.limitations
                                          .slice(0, 3)
                                          .map((l, i) => (
                                            <li key={i}>{l}</li>
                                          ))}
                                      </ul>
                                    </div>
                                  )}
                                </div>
                              </section>
                            </div>
                          )}
                        </>
                      )}

                      {analysisLens === "benchmarks" && (
                        <div className="split-even pane-row">
                          <section className="col-primary pane-col">
                            <div className="pane-scroll">
                              <h2 className="section-head">Runtime comparison</h2>
                              {!activeBenchmark ? (
                                <div className="empty-inline">
                                  <div>
                                    No latency benchmark recorded for{" "}
                                    <span className="mono">{activeExperiment?.experiment_id}</span>{" "}
                                    yet.
                                  </div>
                                  {activeExperiment?.artifact_manifest && (
                                    <button
                                      type="button"
                                      className="btn-primary mt-12"
                                      disabled={busyAction !== null}
                                      onClick={() => void handleRunBenchmark()}
                                    >
                                      {busyAction === "benchmark"
                                        ? "Benchmarking..."
                                        : "Run ONNX & latency benchmark"}
                                    </button>
                                  )}
                                </div>
                              ) : (
                                <>
                                  <div className="selection-note">
                                    Selected fastest variant:{" "}
                                    <strong className="mono">
                                      {activeBenchmark.best_accepted_variant}
                                    </strong>
                                  </div>
                                  <BenchmarkBars report={activeBenchmark} />
                                </>
                              )}
                            </div>
                          </section>

                          <section className="col-secondary pane-col">
                            <div className="pane-scroll">
                              <h2 className="section-head">Measured runtime details</h2>
                              {!activeBenchmark ? (
                                <div className="empty-inline">
                                  Run the benchmark to measure warm p50/p95 latency, cold start, RSS
                                  memory, and artifact size.
                                </div>
                              ) : (
                                <>
                                  <div className="table-wrap">
                                    <table className="data-table">
                                      <thead>
                                        <tr>
                                          <th>Variant</th>
                                          <th>p50 (ms)</th>
                                          <th>p95 (ms)</th>
                                          <th>Cold (ms)</th>
                                          <th>Size (MB)</th>
                                          <th>Status</th>
                                        </tr>
                                      </thead>
                                      <tbody>
                                        <tr>
                                          <td className="mono">
                                            {activeBenchmark.baseline_benchmark.variant_name}
                                          </td>
                                          <td className="mono">
                                            {activeBenchmark.baseline_benchmark.warm_p50_ms.toFixed(
                                              3,
                                            )}
                                          </td>
                                          <td className="mono">
                                            {activeBenchmark.baseline_benchmark.warm_p95_ms.toFixed(
                                              3,
                                            )}
                                          </td>
                                          <td className="mono">
                                            {activeBenchmark.baseline_benchmark.cold_start_ms.toFixed(
                                              2,
                                            )}
                                          </td>
                                          <td className="mono">
                                            {activeBenchmark.baseline_benchmark.serialized_model_size_mb.toFixed(
                                              4,
                                            )}
                                          </td>
                                          <td>
                                            <span className="badge badge-ok">BASELINE</span>
                                          </td>
                                        </tr>
                                        {activeBenchmark.optimizations.map((opt) => (
                                          <tr key={opt.strategy}>
                                            <td className="mono">{opt.strategy}</td>
                                            <td className="mono">
                                              {opt.benchmark
                                                ? opt.benchmark.warm_p50_ms.toFixed(3)
                                                : "-"}
                                            </td>
                                            <td className="mono">
                                              {opt.benchmark
                                                ? opt.benchmark.warm_p95_ms.toFixed(3)
                                                : "-"}
                                            </td>
                                            <td className="mono">
                                              {opt.benchmark
                                                ? opt.benchmark.cold_start_ms.toFixed(2)
                                                : "-"}
                                            </td>
                                            <td className="mono">
                                              {opt.benchmark
                                                ? opt.benchmark.serialized_model_size_mb.toFixed(4)
                                                : "-"}
                                            </td>
                                            <td>
                                              <span
                                                className={`badge badge-${
                                                  opt.accepted ? "ok" : opt.status.toLowerCase()
                                                }`}
                                              >
                                                {opt.status}
                                              </span>
                                            </td>
                                          </tr>
                                        ))}
                                      </tbody>
                                    </table>
                                  </div>

                                  {activeBenchmark.limitations.length > 0 && (
                                    <div className="mt-12">
                                      <div className="subhead">Scope & limitations</div>
                                      <ul className="plain-list">
                                        {activeBenchmark.limitations.slice(0, 4).map((lim, idx) => (
                                          <li key={idx}>{lim}</li>
                                        ))}
                                      </ul>
                                    </div>
                                  )}
                                </>
                              )}
                            </div>
                          </section>
                        </div>
                      )}

                      {analysisLens === "planner" && (
                        <>
                          {!suiteDetail.decision_trace ? (
                            <div className="band empty-panel">
                              Search planner was disabled for this run. Enable{" "}
                              <strong>Agent search</strong> in <strong>1 Run</strong> to record
                              step hypotheses and validation outcomes.
                            </div>
                          ) : (
                            <div className="split-main pane-row">
                              <section className="col-primary pane-col">
                                <div className="pane-head">
                                  <h2 className="section-head">Search steps ({traceSteps.length})</h2>
                                  <div className="selection-note compact-note">
                                    Backend:{" "}
                                    <strong className="mono">
                                      {suiteDetail.decision_trace.planner_backend}
                                    </strong>{" "}
                                    · Stop reason: {suiteDetail.decision_trace.stop_reason}
                                  </div>
                                </div>
                                <div className="pane-scroll">
                                  <div className="table-wrap">
                                    <table className="data-table data-table-interactive">
                                      <thead>
                                        <tr>
                                          <th>Step</th>
                                          <th>Iter</th>
                                          <th>Type</th>
                                          <th>Validation</th>
                                          <th>Candidate</th>
                                        </tr>
                                      </thead>
                                      <tbody>
                                        {traceSlice.map((step, sliceIdx) => {
                                          const globalIdx = tracePage * 8 + sliceIdx;
                                          return (
                                            <tr
                                              key={step.step_index}
                                              tabIndex={0}
                                              className={
                                                globalIdx === selectedTraceStepIdx
                                                  ? "row-selected"
                                                  : ""
                                              }
                                              onClick={() => setSelectedTraceStepIdx(globalIdx)}
                                              onKeyDown={(e) => {
                                                if (e.key === "Enter" || e.key === " ") {
                                                  e.preventDefault();
                                                  setSelectedTraceStepIdx(globalIdx);
                                                }
                                              }}
                                            >
                                              <td className="mono">#{step.step_index}</td>
                                              <td className="mono">{step.iteration}</td>
                                              <td className="mono">{step.proposal.experiment_type}</td>
                                              <td>
                                                <span
                                                  className={`badge ${
                                                    step.validation.valid
                                                      ? "badge-succeeded"
                                                      : "badge-failed"
                                                  }`}
                                                >
                                                  {step.validation.valid ? "VALIDATED" : "REJECTED"}
                                                </span>
                                              </td>
                                              <td className="mono">
                                                {step.executed_experiment_id ?? "-"}
                                              </td>
                                            </tr>
                                          );
                                        })}
                                      </tbody>
                                    </table>
                                  </div>
                                  <TablePager
                                    total={traceSteps.length}
                                    pageSize={8}
                                    page={tracePage}
                                    onPageChange={setTracePage}
                                  />
                                </div>
                              </section>

                              <aside className="col-secondary pane-col">
                                <div key={activeTraceStep?.step_index} className="pane-scroll sub-enter">
                                  <h2 className="section-head">
                                    {activeTraceStep
                                      ? `Step #${activeTraceStep.step_index} details`
                                      : "Step details"}
                                  </h2>
                                  {!activeTraceStep ? (
                                    <div className="empty-inline">
                                      No planner steps recorded in this trace.
                                    </div>
                                  ) : (
                                    <div className="trace-list">
                                      <div className="trace-card">
                                        <div className="subhead">Hypothesis</div>
                                        <div>{activeTraceStep.proposal.hypothesis}</div>
                                        <div className="subhead">Reason</div>
                                        <div className="muted-note">
                                          {activeTraceStep.proposal.reason_for_proposal}
                                        </div>
                                        <div className="subhead">Evidence references</div>
                                        <div className="mono muted-note">
                                          {activeTraceStep.proposal.evidence_references.join(", ")}
                                        </div>
                                      </div>

                                      <div className="trace-card">
                                        <div className="subhead">Proposed parameters</div>
                                        <div className="kv-grid">
                                          <div className="kv-pill">
                                            <span>Model family</span>
                                            <strong className="mono">
                                              {activeTraceStep.proposal.model_family ?? "auto"}
                                            </strong>
                                          </div>
                                          {extractKvEntries(
                                            activeTraceStep.proposal.proposed_params,
                                          ).map(([k, v]) => (
                                            <div key={k} className="kv-pill">
                                              <span>{k}</span>
                                              <strong className="mono">{v}</strong>
                                            </div>
                                          ))}
                                        </div>

                                        {activeTraceStep.measured_outcome && (
                                          <>
                                            <div className="subhead">
                                              Measured outcome (
                                              {activeTraceStep.executed_experiment_id})
                                            </div>
                                            <div className="kv-grid">
                                              {extractKvEntries(
                                                activeTraceStep.measured_outcome,
                                              ).map(([k, v]) => (
                                                <div key={k} className="kv-pill">
                                                  <span>{k}</span>
                                                  <strong className="mono">{v}</strong>
                                                </div>
                                              ))}
                                            </div>
                                          </>
                                        )}

                                        {!activeTraceStep.validation.valid && (
                                          <div className="warn-text">
                                            Rejected:{" "}
                                            {activeTraceStep.validation.rejection_reasons.join("; ")}
                                          </div>
                                        )}
                                      </div>
                                    </div>
                                  )}
                                </div>
                              </aside>
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  </div>
                )}
              </>
            )}

            {tab === "deploy" && (
              <div className="split-even pane-row">
                <section className="col-primary pane-col">
                  <div className="pane-head">
                    <h2 className="section-head">Model registry ({registryModels.length})</h2>
                    <p className="section-note">
                      Versions are SHA-256 verified before promotion or live inference.
                    </p>
                  </div>

                  <div className="pane-scroll">
                    {registryModels.length === 0 ? (
                      <div className="empty-inline">
                        <p>
                          No models registered yet. Complete a run, then click <strong>Save</strong>{" "}
                          on any verified candidate in <strong>2 Results</strong>.
                        </p>
                        <div className="btn-row mt-12">
                          <button
                            type="button"
                            className="btn-secondary"
                            onClick={() => switchTab(suites.length > 0 ? "results" : "run")}
                          >
                            {suites.length > 0 ? "Go to Results" : "Go to Setup"}
                          </button>
                          {suites.length === 0 && (
                            <button
                              type="button"
                              className="btn-primary"
                              disabled={busyAction !== null}
                              onClick={() => void handleRunDemo()}
                            >
                              {busyAction === "launch" ? "Starting..." : "Run sample demo"}
                            </button>
                          )}
                        </div>
                      </div>
                    ) : (
                      <>
                        <div className="table-wrap">
                          <table className="data-table">
                            <thead>
                              <tr>
                                <th>Model : version</th>
                                <th>Stage</th>
                                <th>Runtime</th>
                                <th>Actions</th>
                              </tr>
                            </thead>
                            <tbody>
                              {regSlice.map((m) => (
                                <tr key={`${m.model_name}:${m.version}`}>
                                  <td>
                                    <div className="mono">
                                      {m.model_name}:{m.version}
                                    </div>
                                    <div className="muted-note">
                                      {m.model_family} · cutoff {m.threshold.toFixed(3)} ·{" "}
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
                                          type="button"
                                          className="btn-xs"
                                          onClick={() => void handlePromote(m.model_name, m.version)}
                                        >
                                          Promote
                                        </button>
                                      )}
                                      {m.stage === "PRODUCTION" && (
                                        <button
                                          type="button"
                                          className="btn-xs"
                                          onClick={() => void handleRollback(m.model_name)}
                                        >
                                          Rollback
                                        </button>
                                      )}
                                      <button
                                        type="button"
                                        className="btn-xs"
                                        onClick={() => setSelectedPredictModel(m.model_name)}
                                      >
                                        Select
                                      </button>
                                    </div>
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                        <TablePager
                          total={registryModels.length}
                          pageSize={7}
                          page={regPage}
                          onPageChange={setRegPage}
                        />
                      </>
                    )}
                  </div>

                  {activeProdModel && (
                    <div className="pane-footer">
                      <div className="cmd-hint-inline mono">
                        Export bundle:{" "}
                        <strong>neuroforge export-bundle {activeProdModel.model_name} ./bundle</strong>
                      </div>
                    </div>
                  )}
                </section>

                <aside className="col-secondary pane-col">
                  <div className="pane-head">
                    <h2 className="section-head">Live scoring</h2>
                    {activeProdModel && (
                      <>
                        <div className="selection-note compact-note">
                          <div className="btn-row-tight">
                            <ShieldCheckIcon />
                            <span>
                              Target:{" "}
                              <strong className="mono">
                                {activeProdModel.model_name}:{activeProdModel.version}
                              </strong>{" "}
                              ({activeProdModel.stage} · {activeProdModel.runtime_backend} · cutoff{" "}
                              {activeProdModel.threshold.toFixed(3)})
                            </span>
                          </div>
                        </div>

                        <div className="btn-row mt-8">
                          <div className="mode-switch" role="group" aria-label="Prediction input mode">
                            <button
                              type="button"
                              className={inferMode === "form" ? "mode-on" : ""}
                              onClick={() => setInferMode("form")}
                            >
                              Single record
                            </button>
                            <button
                              type="button"
                              className={inferMode === "json" ? "mode-on" : ""}
                              onClick={() => setInferMode("json")}
                            >
                              Batch JSON
                            </button>
                          </div>
                          <button
                            type="button"
                            className="btn-xs"
                            onClick={() => resetFormDefaults(activeProdModel)}
                          >
                            Reset sample
                          </button>
                        </div>
                      </>
                    )}
                  </div>

                  <div className="pane-scroll">
                    {!activeProdModel ? (
                      <div className="empty-inline">
                        Save or select a model on the left to test schema-validated predictions.
                      </div>
                    ) : (
                      <>
                        {inferMode === "form" ? (
                          <>
                            <div className="form-grid-3">
                              {featSlice.map((f) => (
                                <label key={f.name} className="field">
                                  <span>
                                    {f.name} <em className="muted-note">({f.role})</em>
                                  </span>
                                  <input
                                    value={inferValues[f.name] ?? ""}
                                    onChange={(e) =>
                                      setInferValues((prev) => ({
                                        ...prev,
                                        [f.name]: e.target.value,
                                      }))
                                    }
                                  />
                                </label>
                              ))}
                            </div>
                            <TablePager
                              total={featSchema.length}
                              pageSize={12}
                              page={featPage}
                              onPageChange={setFeatPage}
                            />
                          </>
                        ) : (
                          <label className="field">
                            <span>JSON array of feature records (1 to 1000 items)</span>
                            <textarea
                              rows={6}
                              className="mono"
                              value={batchJsonText}
                              onChange={(e) => setBatchJsonText(e.target.value)}
                            />
                          </label>
                        )}

                        {predictionOut && predictionOut.probabilities.length === 1 && (
                          <div className="predict-card sub-enter">
                            <div className="predict-card-head">
                              <div>
                                <span className="muted-note">Outcome: </span>
                                <strong className="mono">{predictionOut.predicted_labels[0]}</strong>{" "}
                                <span
                                  className={`badge ${
                                    predictionOut.predicted_binary[0] === 1
                                      ? "badge-succeeded"
                                      : "badge-ok"
                                  }`}
                                >
                                  {predictionOut.predicted_binary[0] === 1
                                    ? "POSITIVE"
                                    : "NEGATIVE"}
                                </span>
                              </div>
                              <span className="mono muted-note">
                                {predictionOut.runtime_used}
                              </span>
                            </div>

                            <svg
                              className="prob-meter-svg"
                              viewBox="0 0 100 8"
                              preserveAspectRatio="none"
                              aria-label="Predicted probability vs decision cutoff"
                            >
                              <rect x="0" y="1" width="100" height="6" fill="#e5e5e5" />
                              <rect
                                className="bench-bar-fill"
                                x="0"
                                y="1"
                                width={Math.max(1, Math.min(100, predictionOut.probabilities[0] * 100))}
                                height="6"
                                fill={
                                  Math.abs(
                                    predictionOut.probabilities[0] - predictionOut.threshold_used,
                                  ) < 0.08
                                    ? "#eab308"
                                    : predictionOut.predicted_binary[0] === 1
                                      ? "#16a34a"
                                      : "#dc2626"
                                }
                              />
                              <line
                                x1={predictionOut.threshold_used * 100}
                                y1="0"
                                x2={predictionOut.threshold_used * 100}
                                y2="8"
                                stroke="#525252"
                                strokeWidth="0.9"
                              />
                            </svg>

                            <div className="mono muted-note">
                              Probability {(predictionOut.probabilities[0] * 100).toFixed(1)}% (
                              {predictionOut.probabilities[0].toFixed(4)}) · cutoff{" "}
                              {predictionOut.threshold_used.toFixed(3)} · margin{" "}
                              {predictionOut.probabilities[0] - predictionOut.threshold_used >= 0
                                ? "+"
                                : ""}
                              {(
                                predictionOut.probabilities[0] - predictionOut.threshold_used
                              ).toFixed(4)}
                            </div>
                          </div>
                        )}

                        {predictionOut && batchStats && (
                          <div className="mt-12 sub-enter">
                            <div className="selection-note compact-note">
                              Scored <strong>{batchStats.total}</strong> rows ·{" "}
                              <strong>{batchStats.pos}</strong> predicted{" "}
                              <span className="mono">{predictionOut.positive_class}</span> (
                              {batchStats.posPct.toFixed(1)}%) · mean probability{" "}
                              <span className="mono">{batchStats.avg.toFixed(4)}</span>
                            </div>
                            <div className="table-wrap mt-8">
                              <table className="data-table">
                                <thead>
                                  <tr>
                                    <th>Row</th>
                                    <th>Probability</th>
                                    <th>Margin</th>
                                    <th>Label</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {predictionOut.probabilities
                                    .slice(batchPage * 5, batchPage * 5 + 5)
                                    .map((p, idx) => {
                                      const rowIndex = batchPage * 5 + idx;
                                      const margin = p - predictionOut.threshold_used;
                                      return (
                                        <tr key={rowIndex}>
                                          <td className="mono">#{rowIndex + 1}</td>
                                          <td className="mono">{p.toFixed(4)}</td>
                                          <td className="mono">
                                            {margin >= 0 ? "+" : ""}
                                            {margin.toFixed(4)}
                                          </td>
                                          <td className="mono">
                                            {predictionOut.predicted_labels[rowIndex]}
                                          </td>
                                        </tr>
                                      );
                                    })}
                                </tbody>
                              </table>
                            </div>
                            <TablePager
                              total={predictionOut.probabilities.length}
                              pageSize={5}
                              page={batchPage}
                              onPageChange={setBatchPage}
                            />
                          </div>
                        )}
                      </>
                    )}
                  </div>

                  {activeProdModel && (
                    <div className="pane-footer">
                      <button
                        type="button"
                        className="btn-primary"
                        disabled={busyAction !== null}
                        onClick={() => void handlePredict()}
                      >
                        {busyAction === "predict" ? "Scoring..." : "Run prediction"}
                      </button>

                      {predictionOut && (
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() =>
                            copyText("prediction", JSON.stringify(predictionOut, null, 2))
                          }
                        >
                          {copiedNote === "prediction" ? "Copied JSON" : "Copy prediction JSON"}
                        </button>
                      )}
                    </div>
                  )}
                </aside>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
};

export default App;
