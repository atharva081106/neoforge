import type {
  BenchmarkComparisonReport,
  DatasetDiscoveryItem,
  DatasetProfileReport,
  DatasetSchemaPreview,
  EvaluationDiagnosticsReport,
  HealthResponse,
  JobStatusRecord,
  ObjectiveDraftProposal,
  PredictionResult,
  RegisteredModelVersion,
  SuiteDetailResponse,
  SuiteListItem,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!response.ok) {
    let message = `HTTP ${response.status} ${response.statusText}`;
    try {
      const payload = (await response.json()) as {
        error_type?: string;
        detail?: unknown;
      };
      if (payload.error_type && payload.detail) {
        message = `${payload.error_type}: ${String(payload.detail)}`;
      } else if (payload.detail) {
        message = typeof payload.detail === "string"
          ? payload.detail
          : JSON.stringify(payload.detail);
      }
    } catch {
      // Ignore non-JSON error body
    }
    throw new Error(message);
  }
  return (await response.json()) as T;
}

export const api = {
  health: () => requestJson<HealthResponse>("/api/health"),
  datasets: () => requestJson<DatasetDiscoveryItem[]>("/api/datasets"),
  datasetSchema: (datasetPath: string) =>
    requestJson<DatasetSchemaPreview>(
      `/api/datasets/schema?dataset_path=${encodeURIComponent(datasetPath)}`,
    ),
  uploadCsvDataset: (filename: string, csvContent: string) =>
    requestJson<DatasetDiscoveryItem>("/api/datasets/upload", {
      method: "POST",
      body: JSON.stringify({ filename, csv_content: csvContent }),
    }),
  profileDataset: (payload: {
    dataset_path: string;
    target: string;
    positive_class: string | number | boolean;
  }) =>
    requestJson<DatasetProfileReport>("/api/datasets/profile", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  interpretObjective: (payload: { objective_text: string; dataset_path?: string | null }) =>
    requestJson<ObjectiveDraftProposal>("/api/objectives/interpret", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  launchSuite: (payload: Record<string, unknown>) =>
    requestJson<JobStatusRecord>("/api/runs", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  jobs: () => requestJson<JobStatusRecord[]>("/api/jobs"),
  job: (jobId: string) => requestJson<JobStatusRecord>(`/api/jobs/${encodeURIComponent(jobId)}`),
  suites: () => requestJson<SuiteListItem[]>("/api/suites"),
  suiteDetail: (suiteId: string) =>
    requestJson<SuiteDetailResponse>(`/api/suites/${encodeURIComponent(suiteId)}`),
  deleteSuite: (suiteId: string) =>
    requestJson<{ deleted: boolean; suite_id: string }>(
      `/api/suites/${encodeURIComponent(suiteId)}`,
      { method: "DELETE" },
    ),
  diagnoseExperiment: (suiteId: string, expId: string) =>
    requestJson<EvaluationDiagnosticsReport>(
      `/api/suites/${encodeURIComponent(suiteId)}/experiments/${encodeURIComponent(expId)}/diagnose`,
      { method: "POST" },
    ),
  benchmarkExperiment: (suiteId: string, expId: string) =>
    requestJson<BenchmarkComparisonReport>(
      `/api/suites/${encodeURIComponent(suiteId)}/experiments/${encodeURIComponent(expId)}/benchmark`,
      { method: "POST" },
    ),
  registryList: () => requestJson<RegisteredModelVersion[]>("/api/registry"),
  registerModel: (payload: {
    suite_id: string;
    experiment_id: string;
    model_name: string;
    runtime_preference: "auto" | "joblib" | "onnx_runtime";
    promote: boolean;
  }) =>
    requestJson<RegisteredModelVersion>("/api/registry/register", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  promoteModel: (name: string, version: string) =>
    requestJson<RegisteredModelVersion>(
      `/api/registry/${encodeURIComponent(name)}/${encodeURIComponent(version)}/promote`,
      { method: "POST" },
    ),
  rollbackModel: (name: string, toVersion?: string) =>
    requestJson<RegisteredModelVersion>(
      `/api/registry/${encodeURIComponent(name)}/rollback${
        toVersion ? `?to_version=${encodeURIComponent(toVersion)}` : ""
      }`,
      { method: "POST" },
    ),
  predictModel: (
    name: string,
    payload: { records: Record<string, unknown>[]; version?: string; stage?: string },
  ) =>
    requestJson<PredictionResult>(`/api/registry/${encodeURIComponent(name)}/predict`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
