export interface HardwareStatus {
  os_platform: string;
  cpu_logical_cores: number;
  total_ram_gb: number;
  available_ram_gb: number;
  gpu_status: string;
  onnx_providers: string[];
}

export interface HealthResponse {
  status: "ok";
  version: string;
  python_version: string;
  hardware: HardwareStatus;
  workspace_dir: string;
  output_dir: string;
  registry_dir: string;
  active_jobs: number;
  queued_jobs: number;
  llm_configured?: boolean;
  llm_model?: string | null;
}

export interface DatasetDiscoveryItem {
  name: string;
  relative_path: string;
  size_bytes: number;
}

export interface DatasetSchemaColumn {
  name: string;
  dtype: string;
  inferred_binary: boolean;
  sample_values: string[];
}

export interface DatasetSchemaPreview {
  dataset_path: string;
  row_preview_count: number;
  columns: DatasetSchemaColumn[];
  suggested_target: string | null;
  suggested_positive_class: string | null;
}

export interface ConstraintSpec {
  metric: string;
  operator: ">=" | "<=" | ">" | "<";
  threshold: number;
  evaluation_split?: string;
}

export interface ParetoObjectiveSpec {
  metric: string;
  direction: "maximize" | "minimize";
}

export interface ObjectiveDraftProposal {
  raw_objective_text: string;
  target_guess: string | null;
  positive_class_guess: string | null;
  objective_metric: string;
  direction: "maximize" | "minimize";
  constraints: ConstraintSpec[];
  rationale: string;
  assumptions: string[];
  ambiguities: string[];
  requires_owner_confirmation: boolean;
}

export interface JobStatusRecord {
  job_id: string;
  status: "QUEUED" | "RUNNING" | "SUCCEEDED" | "FAILED";
  created_at_utc: string;
  started_at_utc: string | null;
  finished_at_utc: string | null;
  suite_id: string | null;
  selected_experiment_id: string | null;
  selected_model_family: string | null;
  error_type: string | null;
  error_message: string | null;
  request_summary: Record<string, unknown>;
}

export interface SuiteListItem {
  suite_id: string;
  created_at_utc: string;
  dataset_path: string;
  dataset_sha256: string;
  dataset_num_rows: number;
  dataset_num_columns: number;
  objective_metric: string;
  objective_direction: string;
  selected_experiment_id: string | null;
  selected_model_family: string | null;
  selection_policy: string;
  selection_reason: string;
  test_primary_metric: number | null;
  experiment_count: number;
}

export interface MetricValue {
  value: number | null;
  reason?: string | null;
}

export interface EvaluationReport {
  split: string;
  positive_class: string;
  threshold: number;
  sample_count: number;
  metrics: Record<string, MetricValue>;
  confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
}

export interface ConstraintEvaluation {
  metric: string;
  operator: string;
  threshold: number;
  observed_value: number | null;
  passed: boolean;
  reason: string | null;
}

export interface ExperimentRecord {
  experiment_id: string;
  suite_id: string;
  status: string;
  model_family?: string | null;
  config_snapshot: Record<string, unknown>;
  feasible: boolean | null;
  duration_seconds: number | null;
  validation_report: EvaluationReport | null;
  constraint_results: ConstraintEvaluation[];
  benchmark_summary: Record<string, unknown> | null;
  artifact_manifest: {
    sha256: string;
    size_bytes: number;
    relative_path: string;
    trust_notice: string;
  } | null;
  error: { error_type: string; message: string } | null;
  logs: string[];
}

export interface ParetoEntry {
  experiment_id: string;
  model_family: string | null;
  feasible: boolean;
  metrics: Record<string, number | null>;
  is_pareto_optimal: boolean;
  dominated_by: string[];
  tradeoff_summary: string;
}

export interface SuiteSummary {
  suite_id: string;
  created_at_utc: string;
  selection: {
    selected_experiment_id: string | null;
    selected_model_family: string | null;
    policy: string;
    feasible_candidates: string[];
    rejected_candidates: Record<string, string>;
    pareto_frontier: ParetoEntry[];
    reason: string;
  };
  final_test_report: EvaluationReport | null;
}

export interface QualityFinding {
  code: string;
  category: string;
  severity: "ERROR" | "WARNING" | "INFO";
  column: string | null;
  message: string;
  evidence: Record<string, unknown>;
  recommendation: string;
}

export interface ColumnProfile {
  name: string;
  inferred_role: string;
  dtype: string;
  missing_count: number;
  missing_ratio: number;
  unique_count: number;
  unique_ratio: number;
  is_constant: boolean;
  is_quasi_constant: boolean;
  top_frequency_ratio: number | null;
}

export interface DatasetProfileReport {
  dataset_fingerprint: {
    file_path: string;
    file_size_bytes: number;
    sha256: string;
    num_rows: number;
    num_columns: number;
    columns: string[];
    warnings: string[];
  };
  duplicate_row_count: number;
  duplicate_row_ratio: number;
  cross_split_duplicate_count: number | null;
  column_profiles: ColumnProfile[];
  target_analysis: {
    target_column: string;
    positive_class: string;
    class_counts: Record<string, number>;
    positive_ratio: number;
    imbalance_ratio: number;
    imbalance_severity: "balanced" | "moderate" | "severe";
  };
  findings: QualityFinding[];
  leakage_assessment: {
    scope: string;
    findings: QualityFinding[];
    checked_signals: string[];
    limitations: string[];
  };
  recommendations: string[];
}

export interface EvaluationDiagnosticsReport {
  experiment_id: string;
  model_family: string;
  positive_class: string;
  threshold_used: number;
  recommended_validation_threshold: number | null;
  confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
  brier_score: number | null;
  ece: number | null;
  log_loss: number | null;
  threshold_sweep: Array<{
    threshold: number;
    accuracy: number | null;
    precision: number | null;
    recall: number | null;
    f1: number | null;
    predicted_positives: number;
    feasible: boolean;
  }>;
  calibration_bins: Array<{
    bin_lower: number;
    bin_upper: number;
    count: number;
    mean_predicted_prob: number | null;
    observed_positive_rate: number | null;
  }>;
  roc_curve: Array<{ x: number; y: number; threshold: number }>;
  pr_curve: Array<{ x: number; y: number; threshold: number }>;
  feature_importances: Array<{
    feature: string;
    importance_mean: number;
    importance_std: number;
    method: string;
  }>;
  subgroup_metrics: Array<{
    feature: string;
    slice_value: string;
    count: number;
    positive_rate: number;
    precision: number | null;
    recall: number | null;
    f1: number | null;
    fp_count: number;
    fn_count: number;
  }>;
  error_patterns: Array<{
    feature: string;
    feature_type: string;
    summary: string;
    highest_error_group: string | null;
    highest_error_rate: number | null;
  }>;
  observations: string[];
  hypotheses: string[];
  limitations: string[];
}

export interface RuntimeBenchmarkResult {
  variant_name: string;
  runtime_backend: string;
  hardware_summary: string;
  serialized_size_bytes: number;
  serialized_model_size_mb: number;
  cold_start_ms: number;
  warm_mean_ms: number;
  warm_p50_ms: number;
  warm_p95_ms: number;
  warm_p99_ms: number;
  throughput_rows_per_sec: number;
  peak_tracemalloc_mb: number;
  process_rss_mb: number;
}

export interface OptimizationOutcome {
  strategy: string;
  status: "APPLIED" | "UNSUPPORTED" | "FAILED" | "REJECTED";
  accepted: boolean;
  max_abs_prob_diff: number | null;
  validation_primary_metric: number | null;
  size_reduction_pct: number | null;
  p95_speedup_ratio: number | null;
  benchmark: RuntimeBenchmarkResult | null;
  reason: string;
}

export interface BenchmarkComparisonReport {
  experiment_id: string;
  model_family: string;
  primary_metric_name: string;
  baseline_benchmark: RuntimeBenchmarkResult;
  optimizations: OptimizationOutcome[];
  best_accepted_variant: string;
  limitations: string[];
}

export interface DecisionTraceStep {
  step_index: number;
  iteration: number;
  evidence_summary: Record<string, unknown>;
  proposal: {
    hypothesis: string;
    evidence_references: string[];
    experiment_type: string;
    model_family: string | null;
    proposed_params: Record<string, unknown>;
    proposed_threshold: number | null;
    expected_tradeoff: string;
    estimated_cost: string;
    uncertainty: string;
    reason_for_proposal: string;
  };
  validation: {
    valid: boolean;
    rejection_reasons: string[];
    checked_rules: string[];
  };
  executed_experiment_id: string | null;
  measured_outcome: Record<string, unknown> | null;
  timestamp_utc: string;
}

export interface AgentDecisionTrace {
  suite_id: string;
  planner_backend: string;
  max_iterations: number;
  max_total_experiments: number;
  steps: DecisionTraceStep[];
  stop_reason: string;
  final_recommendation_summary: string;
}

export interface SuiteDetailResponse {
  suite_id: string;
  created_at_utc: string;
  objective_metric: string;
  objective_direction: string;
  config_snapshot_yaml: string;
  summary: SuiteSummary;
  dataset_profile: DatasetProfileReport | null;
  experiments: ExperimentRecord[];
  diagnostics: Record<string, EvaluationDiagnosticsReport>;
  benchmarks: Record<string, BenchmarkComparisonReport>;
  decision_trace: AgentDecisionTrace | null;
}

export interface FeatureFieldSpec {
  name: string;
  dtype: string;
  role: "numeric" | "boolean" | "categorical";
  nullable: boolean;
}

export interface RegisteredModelVersion {
  model_name: string;
  version: string;
  stage: "STAGING" | "PRODUCTION" | "ARCHIVED";
  suite_id: string;
  experiment_id: string;
  model_family: string;
  positive_class: string;
  threshold: number;
  runtime_backend: "joblib" | "onnx_runtime";
  artifact_files: Record<string, string>;
  feature_schema: FeatureFieldSpec[];
  python_version: string;
  package_versions: Record<string, string>;
  validation_metrics: Record<string, number | null>;
  benchmark_summary: Record<string, unknown> | null;
  created_at_utc: string;
  promoted_at_utc: string | null;
  trust_notice: string;
}

export interface PredictionResult {
  model_name: string;
  model_version: string;
  stage: string;
  runtime_used: string;
  positive_class: string;
  threshold_used: number;
  probabilities: number[];
  predicted_binary: number[];
  predicted_labels: string[];
}
