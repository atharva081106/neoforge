import React from "react";
import type {
  BenchmarkComparisonReport,
  EvaluationDiagnosticsReport,
  ParetoEntry,
} from "../types";

export const ParetoScatterChart: React.FC<{
  entries: ParetoEntry[];
  selectedId: string | null;
}> = ({ entries, selectedId }) => {
  if (entries.length === 0) {
    return (
      <div className="empty-inline">
        No Pareto trade-off frontier recorded for this suite (configure 2+ Pareto objectives or
        enable benchmarking).
      </div>
    );
  }

  const metricKeys = Array.from(
    new Set(entries.flatMap((e) => Object.keys(e.metrics))),
  );
  const xKey = metricKeys.find((k) => k.includes("latency") || k.includes("size")) ?? metricKeys[1] ?? metricKeys[0];
  const yKey = metricKeys.find((k) => k !== xKey) ?? metricKeys[0];

  const valid = entries.filter(
    (e) =>
      typeof e.metrics[xKey] === "number" &&
      Number.isFinite(e.metrics[xKey]) &&
      typeof e.metrics[yKey] === "number" &&
      Number.isFinite(e.metrics[yKey]),
  );

  if (valid.length === 0) {
    return <div className="empty-inline">Pareto entries lack finite coordinates.</div>;
  }

  const xs = valid.map((e) => Number(e.metrics[xKey]));
  const ys = valid.map((e) => Number(e.metrics[yKey]));
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const padX = Math.max((maxX - minX) * 0.15, 0.01);
  const padY = Math.max((maxY - minY) * 0.15, 0.01);
  const loX = minX - padX;
  const hiX = maxX + padX;
  const loY = minY - padY;
  const hiY = maxY + padY;

  const w = 520;
  const h = 260;
  const ml = 58;
  const mr = 22;
  const mt = 18;
  const mb = 40;
  const pw = w - ml - mr;
  const ph = h - mt - mb;

  const mapX = (v: number) => ml + ((v - loX) / (hiX - loX || 1)) * pw;
  const mapY = (v: number) => mt + ph - ((v - loY) / (hiY - loY || 1)) * ph;

  const frontierPts = valid
    .filter((e) => e.is_pareto_optimal && e.feasible)
    .sort((a, b) => Number(a.metrics[xKey]) - Number(b.metrics[xKey]));

  const polyline = frontierPts
    .map((e) => `${mapX(Number(e.metrics[xKey])).toFixed(1)},${mapY(Number(e.metrics[yKey])).toFixed(1)}`)
    .join(" ");

  return (
    <div className="chart-box">
      <svg viewBox={`0 0 ${w} ${h}`} className="chart-svg" role="img" aria-label="Pareto Trade-off">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const y = mt + ph * t;
          const x = ml + pw * t;
          return (
            <g key={t}>
              <line x1={ml} y1={y} x2={ml + pw} y2={y} stroke="#1f2a3a" strokeWidth={1} />
              <line x1={x} y1={mt} x2={x} y2={mt + ph} stroke="#1f2a3a" strokeWidth={1} />
            </g>
          );
        })}
        <line x1={ml} y1={mt} x2={ml} y2={mt + ph} stroke="#475569" strokeWidth={1.2} />
        <line x1={ml} y1={mt + ph} x2={ml + pw} y2={mt + ph} stroke="#475569" strokeWidth={1.2} />

        {frontierPts.length >= 2 && (
          <polyline
            fill="none"
            stroke="#f59e0b"
            strokeWidth={1.6}
            strokeDasharray="4 3"
            points={polyline}
          />
        )}

        {valid.map((entry) => {
          const cx = mapX(Number(entry.metrics[xKey]));
          const cy = mapY(Number(entry.metrics[yKey]));
          const isSelected = entry.experiment_id === selectedId;
          const fill = isSelected
            ? "#22d3ee"
            : entry.feasible
              ? "#10b981"
              : "#64748b";
          return (
            <g key={entry.experiment_id}>
              {entry.is_pareto_optimal && (
                <circle
                  cx={cx}
                  cy={cy}
                  r={9}
                  fill="none"
                  stroke="#f59e0b"
                  strokeWidth={1.5}
                />
              )}
              <circle cx={cx} cy={cy} r={isSelected ? 5.5 : 4.5} fill={fill}>
                <title>
                  {`${entry.experiment_id} (${entry.model_family ?? "unknown"})\n${xKey}=${Number(
                    entry.metrics[xKey],
                  ).toFixed(4)}\n${yKey}=${Number(entry.metrics[yKey]).toFixed(4)}\n${
                    entry.tradeoff_summary
                  }`}
                </title>
              </circle>
            </g>
          );
        })}

        <text x={ml + pw / 2} y={h - 6} textAnchor="middle" fill="#94a3b8" fontSize="11">
          {xKey} [{minX.toFixed(3)} .. {maxX.toFixed(3)}]
        </text>
        <text
          x={14}
          y={mt + ph / 2}
          textAnchor="middle"
          fill="#94a3b8"
          fontSize="11"
          transform={`rotate(-90 14 ${mt + ph / 2})`}
        >
          {yKey} [{minY.toFixed(3)} .. {maxY.toFixed(3)}]
        </text>
      </svg>
      <div className="chart-legend">
        <span><i className="dot dot-cyan" /> Selected Winner</span>
        <span><i className="dot dot-emerald" /> Feasible Candidate</span>
        <span><i className="dot dot-amber-ring" /> Pareto Optimal</span>
        <span><i className="dot dot-muted" /> Infeasible</span>
      </div>
    </div>
  );
};

export const CurveSvgChart: React.FC<{
  points: Array<{ x: number; y: number }>;
  title: string;
  xLabel: string;
  yLabel: string;
  color: string;
  diagonal?: boolean;
}> = ({ points, title, xLabel, yLabel, color, diagonal = false }) => {
  const w = 280;
  const h = 210;
  const m = 34;
  const pw = w - m * 1.6;
  const ph = h - m * 1.6;
  const mapX = (v: number) => m + v * pw;
  const mapY = (v: number) => 16 + ph - v * ph;
  const poly = points.map((p) => `${mapX(p.x).toFixed(1)},${mapY(p.y).toFixed(1)}`).join(" ");

  return (
    <div className="mini-chart">
      <div className="mini-chart-title">{title}</div>
      <svg viewBox={`0 0 ${w} ${h}`} className="chart-svg">
        <rect x={m} y={16} width={pw} height={ph} fill="#0a0f17" stroke="#243247" />
        {diagonal && (
          <line
            x1={mapX(0)}
            y1={mapY(0)}
            x2={mapX(1)}
            y2={mapY(1)}
            stroke="#475569"
            strokeDasharray="3 3"
          />
        )}
        {points.length >= 2 && (
          <polyline fill="none" stroke={color} strokeWidth={2} points={poly} />
        )}
        <text x={m + pw / 2} y={h - 6} textAnchor="middle" fill="#94a3b8" fontSize="10">
          {xLabel}
        </text>
        <text
          x={12}
          y={16 + ph / 2}
          textAnchor="middle"
          fill="#94a3b8"
          fontSize="10"
          transform={`rotate(-90 12 ${16 + ph / 2})`}
        >
          {yLabel}
        </text>
      </svg>
    </div>
  );
};

export const CalibrationPlot: React.FC<{
  diagnostics: EvaluationDiagnosticsReport;
}> = ({ diagnostics }) => {
  const pts = diagnostics.calibration_bins
    .filter(
      (b) =>
        b.count > 0 &&
        b.mean_predicted_prob !== null &&
        b.observed_positive_rate !== null,
    )
    .map((b) => ({
      x: Number(b.mean_predicted_prob),
      y: Number(b.observed_positive_rate),
    }));

  const w = 280;
  const h = 210;
  const m = 34;
  const pw = w - m * 1.6;
  const ph = h - m * 1.6;
  const mapX = (v: number) => m + v * pw;
  const mapY = (v: number) => 16 + ph - v * ph;
  const poly = pts.map((p) => `${mapX(p.x).toFixed(1)},${mapY(p.y).toFixed(1)}`).join(" ");

  return (
    <div className="mini-chart">
      <div className="mini-chart-title">
        Reliability Diagram (ECE {diagnostics.ece !== null ? diagnostics.ece.toFixed(4) : "n/a"})
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="chart-svg">
        <rect x={m} y={16} width={pw} height={ph} fill="#0a0f17" stroke="#243247" />
        <line
          x1={mapX(0)}
          y1={mapY(0)}
          x2={mapX(1)}
          y2={mapY(1)}
          stroke="#475569"
          strokeDasharray="3 3"
        />
        {pts.length >= 2 && (
          <polyline fill="none" stroke="#10b981" strokeWidth={2} points={poly} />
        )}
        {pts.map((p, idx) => (
          <circle key={idx} cx={mapX(p.x)} cy={mapY(p.y)} r={3.5} fill="#22d3ee" />
        ))}
        <text x={m + pw / 2} y={h - 6} textAnchor="middle" fill="#94a3b8" fontSize="10">
          Mean Predicted Prob
        </text>
        <text
          x={12}
          y={16 + ph / 2}
          textAnchor="middle"
          fill="#94a3b8"
          fontSize="10"
          transform={`rotate(-90 12 ${16 + ph / 2})`}
        >
          Observed Rate
        </text>
      </svg>
    </div>
  );
};

export const BenchmarkBars: React.FC<{ report: BenchmarkComparisonReport }> = ({ report }) => {
  const rows = [
    {
      name: report.baseline_benchmark.variant_name,
      backend: report.baseline_benchmark.runtime_backend,
      p95: report.baseline_benchmark.warm_p95_ms,
      sizeMb: report.baseline_benchmark.serialized_model_size_mb,
      status: "BASELINE",
      reason: "Reference scikit-learn joblib pipeline",
      accepted: true,
    },
    ...report.optimizations.map((o) => ({
      name: o.strategy,
      backend: o.benchmark?.runtime_backend ?? "-",
      p95: o.benchmark?.warm_p95_ms ?? null,
      sizeMb: o.benchmark?.serialized_model_size_mb ?? null,
      status: o.status,
      reason: o.reason,
      accepted: o.accepted,
    })),
  ];

  const maxP95 = Math.max(
    0.001,
    ...rows.map((r) => (r.p95 !== null ? r.p95 : 0)),
  );

  return (
    <div className="bench-list">
      {rows.map((r) => (
        <div key={r.name} className="bench-row">
          <div className="bench-head">
            <span className="mono">{r.name}</span>
            <span className={`badge badge-${r.accepted ? "ok" : r.status.toLowerCase()}`}>
              {r.status}
              {r.name === report.best_accepted_variant ? " • BEST" : ""}
            </span>
          </div>
          {r.p95 !== null && r.sizeMb !== null ? (
            <div className="bar-wrap">
              <div
                className="bar-fill"
                style={{ width: `${Math.max(4, (r.p95 / maxP95) * 100)}%` }}
              />
              <span className="mono bar-stats">
                p95 {r.p95.toFixed(3)} ms • {r.sizeMb.toFixed(4)} MB ({r.backend})
              </span>
            </div>
          ) : (
            <div className="muted-note">{r.reason}</div>
          )}
        </div>
      ))}
    </div>
  );
};
