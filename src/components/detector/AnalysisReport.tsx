import { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Eye,
  Grid,
  Info,
  Layers,
  Sparkles,
} from 'lucide-react';
import type { AnalysisResponse } from '../../types/analysis';

type ViewMode = 'split' | 'original' | 'ela';

export function AnalysisReport({
  result,
  previewUrl,
}: {
  result: AnalysisResponse;
  previewUrl: string;
}) {
  const [viewMode, setViewMode] = useState<ViewMode>('split');

  const verdictColor = result.is_forged
    ? 'border-red-500/30 bg-red-500/10'
    : 'border-emerald-500/30 bg-emerald-500/10';

  const barColor = result.is_forged
    ? 'bg-gradient-to-r from-red-500 to-orange-500'
    : 'bg-gradient-to-r from-emerald-500 to-cyan-500';

  return (
    <div className="space-y-6">
      {/* Verdict Card */}
      <div className={`rounded-2xl border p-6 ${verdictColor}`}>
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
          <div className="flex items-start gap-3">
            {result.is_forged ? (
              <AlertTriangle className="mt-0.5 h-7 w-7 shrink-0 text-red-400" />
            ) : (
              <CheckCircle2 className="mt-0.5 h-7 w-7 shrink-0 text-emerald-400" />
            )}
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-xl font-bold text-white">
                  {result.is_forged ? 'Potential Manipulation Detected' : 'Image Appears Authentic'}
                </h2>
                <span className="rounded-full border border-slate-700 bg-slate-900/80 px-2.5 py-0.5 text-[11px] font-medium text-slate-300">
                  {result.cnn_available ? 'Dual-Stream CNN + Forensics' : 'Multi-Signal Forensics'}
                </span>
                <span className="rounded-full border border-slate-800 bg-slate-950/70 px-2 py-0.5 font-mono text-[10px] text-slate-400">
                  {result.model_version}
                </span>
              </div>
              <p className="mt-1 text-xs text-slate-300">
                {result.image_metadata.width} × {result.image_metadata.height} px •{' '}
                {result.image_metadata.format}
                {result.persisted ? ' • Saved to your history' : ' • Stateless (not stored)'}
              </p>
            </div>
          </div>

          <div className="text-left sm:text-right">
            <div className="text-xs font-medium uppercase tracking-wider text-slate-400">
              Verdict Confidence
            </div>
            <div className="font-mono text-3xl font-bold tabular-nums text-white">
              {result.confidence.toFixed(1)}%
            </div>
          </div>
        </div>

        <div className="mt-4">
          <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-950/70">
            <div
              className={`h-full rounded-full transition-all duration-700 ${barColor}`}
              style={{ width: `${Math.min(100, Math.max(0, result.confidence))}%` }}
            />
          </div>
        </div>
      </div>

      {/* Visual Inspection: Original vs ELA Heatmap */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Eye className="h-4 w-4 text-violet-400" />
            <h3 className="text-sm font-semibold text-white">Visual Forensic Inspection</h3>
          </div>

          <div className="inline-flex rounded-lg bg-slate-950 p-1 ring-1 ring-slate-800">
            {(
              [
                { id: 'split', label: 'Side-by-Side' },
                { id: 'original', label: 'Original' },
                { id: 'ela', label: 'ELA Heatmap' },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setViewMode(tab.id)}
                className={`rounded-md px-3 py-1 text-xs font-medium transition-colors ${
                  viewMode === tab.id
                    ? 'bg-slate-800 text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        <div className={`grid gap-4 ${viewMode === 'split' ? 'md:grid-cols-2' : 'grid-cols-1'}`}>
          {viewMode !== 'ela' && (
            <figure className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
              <img
                src={previewUrl}
                alt="Uploaded source"
                className="max-h-80 w-full object-contain"
              />
              <figcaption className="border-t border-slate-800/80 px-3 py-2 text-xs text-slate-400">
                Original Source Image
              </figcaption>
            </figure>
          )}

          {viewMode !== 'original' && (
            <figure className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
              <img
                src={result.ela.heatmap_data_uri}
                alt="Error Level Analysis heatmap"
                className="max-h-80 w-full object-contain"
              />
              <figcaption className="border-t border-slate-800/80 px-3 py-2 text-xs text-slate-400">
                ELA Heatmap (12× amplified Q90 residual • Q90/Q75 ratio {result.ela.scale_ratio})
              </figcaption>
            </figure>
          )}
        </div>
      </div>

      {/* Forensic Metric Cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          icon={<Layers className="h-4 w-4 text-violet-400" />}
          label="Multi-Scale ELA"
          value={`${result.ela.score.toFixed(1)}`}
          unit="/ 100"
          detail={`Mean ${result.ela.mean_error} • P95 ${result.ela.p95_error} • CV ${result.ela.spatial_cv}`}
          progress={result.ela.score}
        />
        <MetricCard
          icon={<Grid className="h-4 w-4 text-cyan-400" />}
          label="8×8 Block Grid"
          value={`${result.block_noise.block_score.toFixed(1)}`}
          unit="/ 100"
          detail={`Grid CV ${result.block_noise.block_grid_cv} • High-err ${result.ela.high_error_ratio}%`}
          progress={result.block_noise.block_score}
        />
        <MetricCard
          icon={<Sparkles className="h-4 w-4 text-fuchsia-400" />}
          label="Noise & CFA"
          value={`${result.block_noise.noise_score.toFixed(1)}`}
          unit="/ 100"
          detail={`${result.block_noise.suspicious_regions}/16 outliers • CFA ${result.block_noise.cfa_score.toFixed(0)}`}
          progress={result.block_noise.noise_score}
        />
        <MetricCard
          icon={<Cpu className="h-4 w-4 text-amber-400" />}
          label="Dual-Stream CNN"
          value={result.cnn_score !== null ? `${result.cnn_score.toFixed(1)}%` : 'N/A'}
          unit={result.cnn_score !== null ? 'forgery prob.' : ''}
          detail={
            result.cnn_available
              ? '2× TTA calibrated score'
              : 'Deploy trained weights to enable'
          }
          progress={result.cnn_score ?? 0}
          muted={!result.cnn_available}
        />
      </div>

      {/* Diagnostic Findings */}
      {result.findings.length > 0 && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="mb-3 flex items-center gap-2">
            <Info className="h-4 w-4 text-cyan-400" />
            <h3 className="text-sm font-semibold text-white">Diagnostic Summary</h3>
          </div>
          <ul className="space-y-2 text-sm text-slate-300">
            {result.findings.map((finding, idx) => (
              <li key={idx} className="flex items-start gap-2.5">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-violet-400" />
                <span>{finding}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

function MetricCard({
  icon,
  label,
  value,
  unit,
  detail,
  progress,
  muted = false,
}: {
  icon: React.ReactNode;
  label: string;
  value: string;
  unit: string;
  detail: string;
  progress: number;
  muted?: boolean;
}) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-slate-400">{label}</span>
        {icon}
      </div>
      <div className="mt-2 flex items-baseline gap-1">
        <span
          className={`font-mono text-2xl font-bold tabular-nums ${
            muted ? 'text-slate-500' : 'text-white'
          }`}
        >
          {value}
        </span>
        {unit && <span className="text-xs text-slate-500">{unit}</span>}
      </div>
      <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-950">
        <div
          className={`h-full rounded-full ${muted ? 'bg-slate-700' : 'bg-violet-500'}`}
          style={{ width: `${Math.min(100, Math.max(0, progress))}%` }}
        />
      </div>
      <p className="mt-2 text-[11px] text-slate-400">{detail}</p>
    </div>
  );
}
