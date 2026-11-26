import React from "react";
import type {
  BenchmarkComparisonReport,
  EvaluationDiagnosticsReport,
  ParetoEntry,
} from "../types";

export const ParetoScatterChart: React.FC<{
  entries: ParetoEntry[];
  selectedId: string | null;
  onSelectExperiment?: (experimentId: string) => void;
}> = ({ entries, selectedId, onSelectExperiment }) => {
  if (entries.length === 0) {
    return (
      <div className="empty-inline">
        No trade-off data recorded for this run. Enable benchmarking or add two metrics to compare.
      </div>
    );
  }

  const metricKeys = Array.from(new Set(entries.flatMap((e) => Object.keys(e.metrics))));
  const xKey =
    metricKeys.find((k) => k.includes("latency") || k.includes("size")) ??
    metricKeys[1] ??
    metricKeys[0];
  const yKey = metricKeys.find((k) => k !== xKey) ?? metricKeys[0];

  const valid = entries.filter(
    (e) =>
      typeof e.metrics[xKey] === "number" &&
      Number.isFinite(e.metrics[xKey]) &&
      typeof e.metrics[yKey] === "number" &&
      Number.isFinite(e.metrics[yKey]),
  );

  if (valid.length === 0) {
    return <div className="empty-inline">Trade-off entries lack finite coordinates.</div>;
  }

  const xs = valid.map((e) => Number(e.metrics[xKey]));
  const ys = valid.map((e) => Number(e.metrics[yKey]));
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const padX = Math.max((maxX - minX) * 0.14, 0.01);
  const padY = Math.max((maxY - minY) * 0.14, 0.01);
  const loX = minX - padX;
  const hiX = maxX + padX;
  const loY = minY - padY;
  const hiY = maxY + padY;

  const w = 540;
  const h = 276;
  const ml = 62;
  const mr = 20;
  const mt = 16;
  const mb = 44;
  const pw = w - ml - mr;
  const ph = h - mt - mb;

  const mapX = (v: number) => ml + ((v - loX) / (hiX - loX || 1)) * pw;
  const mapY = (v: number) => mt + ph - ((v - loY) / (hiY - loY || 1)) * ph;

  const frontierPts = valid
    .filter((e) => e.is_pareto_optimal && e.feasible)
    .sort((a, b) => Number(a.metrics[xKey]) - Number(b.metrics[xKey]));

  const polyline = frontierPts
    .map(
      (e) =>
        `${mapX(Number(e.metrics[xKey])).toFixed(1)},${mapY(Number(e.metrics[yKey])).toFixed(1)}`,
    )
    .join(" ");

  return (
    <div className="chart-box">
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="chart-svg"
        role="img"
        aria-label="Pareto trade-off scatter plot"
      >
        {[0, 0.5, 1].map((t) => {
          const y = mt + ph * t;
          const x = ml + pw * t;
          const yTickVal = hiY - (hiY - loY) * t;
          const xTickVal = loX + (hiX - loX) * t;
          return (
            <g key={t}>
              <line x1={ml} y1={y} x2={ml + pw} y2={y} stroke="#ebebeb" strokeWidth={1} />
              <line x1={x} y1={mt} x2={x} y2={mt + ph} stroke="#ebebeb" strokeWidth={1} />
              <text x={ml - 6} y={y + 3} textAnchor="end" fill="#737373" fontSize="10" className="mono">
                {yTickVal.toFixed(2)}
              </text>
              <text x={x} y={mt + ph + 14} textAnchor="middle" fill="#737373" fontSize="10" className="mono">
                {xTickVal.toFixed(2)}
              </text>
            </g>
          );
        })}
        <line x1={ml} y1={mt} x2={ml} y2={mt + ph} stroke="#0a0a0a" strokeWidth={1} />
        <line x1={ml} y1={mt + ph} x2={ml + pw} y2={mt + ph} stroke="#0a0a0a" strokeWidth={1} />

        {frontierPts.length >= 2 && (
          <polyline
            fill="none"
            stroke="#16a34a"
            strokeWidth={1.6}
            strokeDasharray="4 3"
            points={polyline}
          />
        )}

        {valid.map((entry) => {
          const cx = mapX(Number(entry.metrics[xKey]));
          const cy = mapY(Number(entry.metrics[yKey]));
          const isSelected = entry.experiment_id === selectedId;
          const fill = !entry.feasible
            ? "#dc2626"
            : isSelected || entry.is_pareto_optimal
              ? "#16a34a"
              : "#eab308";
          const stroke = !entry.feasible
            ? "#991b1b"
            : isSelected || entry.is_pareto_optimal
              ? "#14532d"
              : "#854d0e";
          return (
            <g
              key={entry.experiment_id}
              className={onSelectExperiment ? "svg-clickable" : undefined}
              onClick={onSelectExperiment ? () => onSelectExperiment(entry.experiment_id) : undefined}
            >
              {(entry.is_pareto_optimal || isSelected) && (
                <circle
                  className="pareto-ring"
                  cx={cx}
                  cy={cy}
                  r={isSelected ? 9 : 7.5}
                  fill="none"
                  stroke={isSelected ? "#0a0a0a" : "#16a34a"}
                  strokeWidth={isSelected ? 1.6 : 1.2}
                />
              )}
              <circle
                className="pareto-dot"
                cx={cx}
                cy={cy}
                r={isSelected ? 4.8 : 4}
                fill={fill}
                stroke={stroke}
                strokeWidth={1.25}
              >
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

        <text x={ml + pw / 2} y={h - 6} textAnchor="middle" fill="#404040" fontSize="11">
          {xKey}
        </text>
        <text
          x={14}
          y={mt + ph / 2}
          textAnchor="middle"
          fill="#404040"
          fontSize="11"
          transform={`rotate(-90 14 ${mt + ph / 2})`}
        >
          {yKey}
        </text>
      </svg>
      <div className="chart-legend">
        <span><i className="dot dot-winner" /> Pareto optimal / winner</span>
        <span><i className="dot dot-feasible" /> Passes constraints</span>
        <span><i className="dot dot-pareto-ring" /> Frontier</span>
        <span><i className="dot dot-infeasible" /> Fails constraints</span>
      </div>
    </div>
  );
};

export const CurveSvgChart: React.FC<{
  points: Array<{ x: number; y: number; threshold?: number }>;
  title: string;
  xLabel: string;
  yLabel: string;
  dashed?: boolean;
  diagonal?: boolean;
  strokeColor?: string;
}> = ({
  points,
  title,
  xLabel,
  yLabel,
  dashed = false,
  diagonal = false,
  strokeColor = "#16a34a",
}) => {
  const w = 290;
  const h = 216;
  const ml = 38;
  const mr = 14;
  const mt = 14;
  const mb = 34;
  const pw = w - ml - mr;
  const ph = h - mt - mb;
  const mapX = (v: number) => ml + v * pw;
  const mapY = (v: number) => mt + ph - v * ph;
  const poly = points.map((p) => `${mapX(p.x).toFixed(1)},${mapY(p.y).toFixed(1)}`).join(" ");

  return (
    <div className="mini-chart">
      <div className="mini-chart-title">{title}</div>
      <svg viewBox={`0 0 ${w} ${h}`} className="chart-svg" role="img" aria-label={title}>
        <rect x={ml} y={mt} width={pw} height={ph} fill="#ffffff" stroke="#d4d4d4" />
        <line x1={ml} y1={mapY(0.5)} x2={ml + pw} y2={mapY(0.5)} stroke="#f0f0f0" />
        <line x1={mapX(0.5)} y1={mt} x2={mapX(0.5)} y2={mt + ph} stroke="#f0f0f0" />
        {diagonal && (
          <line
            x1={mapX(0)}
            y1={mapY(0)}
            x2={mapX(1)}
            y2={mapY(1)}
            stroke="#a3a3a3"
            strokeDasharray="3 3"
          />
        )}
        {points.length >= 2 && (
          <polyline
            fill="none"
            stroke={strokeColor}
            strokeWidth={2}
            strokeDasharray={dashed ? "5 3" : undefined}
            points={poly}
          />
        )}
        <text x={ml - 5} y={mt + 6} textAnchor="end" fill="#737373" fontSize="9" className="mono">
          1.0
        </text>
        <text x={ml - 5} y={mt + ph} textAnchor="end" fill="#737373" fontSize="9" className="mono">
          0.0
        </text>
        <text x={ml + pw} y={mt + ph + 12} textAnchor="end" fill="#737373" fontSize="9" className="mono">
          1.0
        </text>
        <text x={ml + pw / 2} y={h - 5} textAnchor="middle" fill="#404040" fontSize="10">
          {xLabel}
        </text>
        <text
          x={12}
          y={mt + ph / 2}
          textAnchor="middle"
          fill="#404040"
          fontSize="10"
          transform={`rotate(-90 12 ${mt + ph / 2})`}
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
      count: b.count,
    }));

  const w = 290;
  const h = 216;
  const ml = 38;
  const mr = 14;
  const mt = 14;
  const mb = 34;
  const pw = w - ml - mr;
  const ph = h - mt - mb;
  const mapX = (v: number) => ml + v * pw;
  const mapY = (v: number) => mt + ph - v * ph;
  const poly = pts.map((p) => `${mapX(p.x).toFixed(1)},${mapY(p.y).toFixed(1)}`).join(" ");
  const calColor =
    diagnostics.ece === null
      ? "#16a34a"
      : diagnostics.ece < 0.05
        ? "#16a34a"
        : diagnostics.ece < 0.12
          ? "#eab308"
          : "#dc2626";

  return (
    <div className="mini-chart">
      <div className="mini-chart-title">
        Reliability diagram (ECE {diagnostics.ece !== null ? diagnostics.ece.toFixed(4) : "n/a"})
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="chart-svg" role="img" aria-label="Calibration plot">
        <rect x={ml} y={mt} width={pw} height={ph} fill="#ffffff" stroke="#d4d4d4" />
        <line
          x1={mapX(0)}
          y1={mapY(0)}
          x2={mapX(1)}
          y2={mapY(1)}
          stroke="#a3a3a3"
          strokeDasharray="3 3"
        />
        {pts.length >= 2 && (
          <polyline fill="none" stroke={calColor} strokeWidth={2} points={poly} />
        )}
        {pts.map((p, idx) => (
          <circle
            key={idx}
            cx={mapX(p.x)}
            cy={mapY(p.y)}
            r={3.5}
            fill={calColor}
            stroke="#ffffff"
            strokeWidth={1.2}
          >
            <title>{`Predicted ${p.x.toFixed(3)} | Observed ${p.y.toFixed(3)} | n=${p.count}`}</title>
          </circle>
        ))}
        <text x={ml - 5} y={mt + 6} textAnchor="end" fill="#737373" fontSize="9" className="mono">
          1.0
        </text>
        <text x={ml - 5} y={mt + ph} textAnchor="end" fill="#737373" fontSize="9" className="mono">
          0.0
        </text>
        <text x={ml + pw} y={mt + ph + 12} textAnchor="end" fill="#737373" fontSize="9" className="mono">
          1.0
        </text>
        <text x={ml + pw / 2} y={h - 5} textAnchor="middle" fill="#404040" fontSize="10">
          Mean predicted probability
        </text>
        <text
          x={12}
          y={mt + ph / 2}
          textAnchor="middle"
          fill="#404040"
          fontSize="10"
          transform={`rotate(-90 12 ${mt + ph / 2})`}
        >
          Observed positive rate
        </text>
      </svg>
    </div>
  );
};

export const ThresholdSweepChart: React.FC<{
  sweep: EvaluationDiagnosticsReport["threshold_sweep"];
  recommendedThreshold: number | null;
}> = ({ sweep, recommendedThreshold }) => {
  if (sweep.length === 0) {
    return <div className="empty-inline">No threshold sweep points recorded.</div>;
  }

  const w = 360;
  const h = 216;
  const ml = 38;
  const mr = 14;
  const mt = 14;
  const mb = 34;
  const pw = w - ml - mr;
  const ph = h - mt - mb;
  const mapX = (v: number) => ml + v * pw;
  const mapY = (v: number) => mt + ph - v * ph;

  const buildPoly = (key: "precision" | "recall" | "f1") =>
    sweep
      .filter((pt) => typeof pt[key] === "number" && pt[key] !== null)
      .map((pt) => `${mapX(pt.threshold).toFixed(1)},${mapY(Number(pt[key])).toFixed(1)}`)
      .join(" ");

  const precPoly = buildPoly("precision");
  const recPoly = buildPoly("recall");
  const f1Poly = buildPoly("f1");

  return (
    <div className="mini-chart">
      <div className="mini-chart-title">Precision / recall vs threshold</div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="chart-svg"
        role="img"
        aria-label="Precision and recall vs classification threshold"
      >
        <rect x={ml} y={mt} width={pw} height={ph} fill="#ffffff" stroke="#d4d4d4" />
        <line x1={ml} y1={mapY(0.5)} x2={ml + pw} y2={mapY(0.5)} stroke="#f0f0f0" />
        <line x1={mapX(0.5)} y1={mt} x2={mapX(0.5)} y2={mt + ph} stroke="#f0f0f0" />

        {recommendedThreshold !== null && (
          <line
            x1={mapX(recommendedThreshold)}
            y1={mt}
            x2={mapX(recommendedThreshold)}
            y2={mt + ph}
            stroke="#0a0a0a"
            strokeWidth={1}
            strokeDasharray="2 2"
          />
        )}

        {recPoly && <polyline fill="none" stroke="#16a34a" strokeWidth={2} points={recPoly} />}
        {precPoly && <polyline fill="none" stroke="#dc2626" strokeWidth={1.8} points={precPoly} />}
        {f1Poly && <polyline fill="none" stroke="#eab308" strokeWidth={1.8} points={f1Poly} />}

        <text x={ml - 5} y={mt + 6} textAnchor="end" fill="#737373" fontSize="9" className="mono">
          1.0
        </text>
        <text x={ml - 5} y={mt + ph} textAnchor="end" fill="#737373" fontSize="9" className="mono">
          0.0
        </text>
        <text x={ml} y={mt + ph + 12} textAnchor="start" fill="#737373" fontSize="9" className="mono">
          0.0
        </text>
        <text x={ml + pw} y={mt + ph + 12} textAnchor="end" fill="#737373" fontSize="9" className="mono">
          1.0
        </text>
        <text x={ml + pw / 2} y={h - 5} textAnchor="middle" fill="#404040" fontSize="10">
          Decision threshold (dashed line = recommended)
        </text>
      </svg>
      <div className="chart-legend">
        <span><i className="line-key line-recall" /> Recall</span>
        <span><i className="line-key line-precision" /> Precision</span>
        <span><i className="line-key line-f1" /> F1</span>
      </div>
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
      {rows.map((r) => {
        const widthPct = r.p95 !== null ? Math.max(4, Math.min(100, (r.p95 / maxP95) * 100)) : 0;
        const barColor =
          r.name === report.best_accepted_variant
            ? "#16a34a"
            : r.accepted
              ? "#eab308"
              : "#dc2626";
        return (
          <div key={r.name} className="bench-row">
            <div className="bench-head">
              <span className="mono">{r.name}</span>
              <span className={`badge badge-${r.accepted ? "ok" : r.status.toLowerCase()}`}>
                {r.status}
                {r.name === report.best_accepted_variant ? " (selected)" : ""}
              </span>
            </div>
            {r.p95 !== null && r.sizeMb !== null ? (
              <div className="bar-wrap">
                <svg
                  className="bench-bar-svg"
                  viewBox="0 0 100 6"
                  preserveAspectRatio="none"
                  aria-hidden="true"
                >
                  <rect x="0" y="0" width="100" height="6" fill="#e5e5e5" />
                  <rect className="bench-bar-fill" x="0" y="0" width={widthPct} height="6" fill={barColor} />
                </svg>
                <span className="mono bar-stats">
                  p95 {r.p95.toFixed(3)} ms · {r.sizeMb.toFixed(4)} MB · {r.backend}
                </span>
              </div>
            ) : (
              <div className="muted-note">{r.reason}</div>
            )}
          </div>
        );
      })}
    </div>
  );
};
