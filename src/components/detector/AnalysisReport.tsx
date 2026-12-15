import { useState } from 'react';
import type { AnalysisResponse } from '../../types/analysis';

type ViewMode = 'split' | 'original' | 'ela' | 'localization';

export function AnalysisReport({
  result,
  previewUrl,
}: {
  result: AnalysisResponse;
  previewUrl: string;
}) {
  const [viewMode, setViewMode] = useState<ViewMode>('split');

  return (
    <section aria-label="Forensic report" className="space-y-6">
      {/* Verdict Header */}
      <div className="rounded-lg border border-[#dadce0] bg-white p-5">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
          <div>
            <div className="flex flex-wrap items-center gap-2.5">
              <span
                className={`inline-block rounded px-2 py-0.5 text-xs font-medium ${
                  result.is_forged
                    ? 'bg-[#fce8e6] text-[#c5221f]'
                    : 'bg-[#e6f4ea] text-[#137333]'
                }`}
              >
                {result.is_forged ? 'Manipulation Detected' : 'Likely Authentic'}
              </span>
              <span className="font-mono text-xs text-[#5f6368]">{result.model_version}</span>
            </div>
            <p className="mt-2 text-xs text-[#5f6368]">
              {result.image_metadata.width} × {result.image_metadata.height} px ·{' '}
              {result.image_metadata.format} ·{' '}
              {result.cnn_available ? 'PyTorch Tri-Stream + Forensics' : 'Signal Forensics'}
            </p>
          </div>

          <div className="sm:text-right">
            <div className="text-xs text-[#5f6368]">Confidence</div>
            <div className="font-mono text-2xl font-medium tabular-nums text-[#202124]">
              {result.confidence.toFixed(1)}%
            </div>
          </div>
        </div>

        <div className="mt-4 h-1.5 w-full overflow-hidden rounded-full bg-[#e8eaed]">
          <div
            className={`h-full transition-all duration-500 ${
              result.is_forged ? 'bg-[#d93025]' : 'bg-[#1e8e3e]'
            }`}
            style={{ width: `${Math.min(100, Math.max(0, result.confidence))}%` }}
          />
        </div>
      </div>

      {/* Visual Comparison */}
      <div className="rounded-lg border border-[#dadce0] bg-white p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-medium text-[#202124]">Residual & Spatial Inspection</h2>
          <div className="inline-flex rounded border border-[#dadce0] bg-[#f8f9fa] p-0.5 text-xs">
            {(
              [
                { id: 'split', label: 'Side-by-Side' },
                { id: 'original', label: 'Source' },
                { id: 'ela', label: 'ELA Map' },
                ...(result.localization_map_uri
                  ? [{ id: 'localization' as const, label: 'Localization' }]
                  : []),
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setViewMode(tab.id)}
                className={`rounded px-2.5 py-1 font-medium ${
                  viewMode === tab.id ? 'bg-white text-[#1a73e8] shadow-sm' : 'text-[#5f6368]'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        <div className={`grid gap-4 ${viewMode === 'split' ? 'md:grid-cols-2' : 'grid-cols-1'}`}>
          {(viewMode === 'split' || viewMode === 'original') && (
            <figure className="overflow-hidden rounded border border-[#e8eaed] bg-[#f8f9fa]">
              <img src={previewUrl} alt="Source" className="max-h-72 w-full object-contain" />
              <figcaption className="border-t border-[#e8eaed] bg-white px-3 py-2 text-xs text-[#5f6368]">
                Input Image
              </figcaption>
            </figure>
          )}
          {(viewMode === 'split' || viewMode === 'ela') && (
            <figure className="overflow-hidden rounded border border-[#e8eaed] bg-[#0f172a]">
              <img
                src={result.ela.heatmap_data_uri}
                alt="Error Level Analysis map"
                className="max-h-72 w-full object-contain"
              />
              <figcaption className="border-t border-[#e8eaed] bg-white px-3 py-2 text-xs text-[#5f6368]">
                ELA Residual (12× Q90 · P95={result.ela.p95_error})
              </figcaption>
            </figure>
          )}
          {viewMode === 'localization' && result.localization_map_uri && (
            <figure className="overflow-hidden rounded border border-[#e8eaed] bg-[#0f172a]">
              <img
                src={result.localization_map_uri}
                alt="Neural tampering localization"
                className="max-h-72 w-full object-contain"
              />
              <figcaption className="border-t border-[#e8eaed] bg-white px-3 py-2 text-xs text-[#5f6368]">
                TrueFrameNet Spatial Localization Map
              </figcaption>
            </figure>
          )}
        </div>
      </div>

      {/* Quantitative Telemetry Table */}
      <div className="overflow-hidden rounded-lg border border-[#dadce0] bg-white">
        <div className="border-b border-[#e8eaed] bg-[#f8f9fa] px-5 py-3 text-xs font-medium uppercase tracking-wider text-[#5f6368]">
          Forensic Telemetry
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <tbody className="divide-y divide-[#e8eaed]">
              <tr>
                <td className="px-5 py-3 text-[#5f6368]">Multi-Scale ELA Score</td>
                <td className="px-5 py-3 font-mono tabular-nums text-[#202124]">
                  {result.ela.score.toFixed(2)} / 100
                </td>
                <td className="px-5 py-3 text-xs text-[#5f6368]">
                  Mean {result.ela.mean_error} · Spatial CV {result.ela.spatial_cv} · High-err{' '}
                  {result.ela.high_error_ratio}%
                </td>
              </tr>
              <tr>
                <td className="px-5 py-3 text-[#5f6368]">8×8 Block Grid Anomaly</td>
                <td className="px-5 py-3 font-mono tabular-nums text-[#202124]">
                  {result.block_noise.block_score.toFixed(2)} / 100
                </td>
                <td className="px-5 py-3 text-xs text-[#5f6368]">
                  Quadrant Grid CV {result.block_noise.block_grid_cv}
                </td>
              </tr>
              <tr>
                <td className="px-5 py-3 text-[#5f6368]">Laplacian Noise & CFA</td>
                <td className="px-5 py-3 font-mono tabular-nums text-[#202124]">
                  {result.block_noise.noise_score.toFixed(2)} / 100
                </td>
                <td className="px-5 py-3 text-xs text-[#5f6368]">
                  {result.block_noise.suspicious_regions}/16 outlier patches · CFA score{' '}
                  {result.block_noise.cfa_score.toFixed(1)}
                </td>
              </tr>
              <tr>
                <td className="px-5 py-3 text-[#5f6368]">PyTorch TrueFrameNet</td>
                <td className="px-5 py-3 font-mono tabular-nums text-[#202124]">
                  {result.cnn_score !== null ? `${result.cnn_score.toFixed(2)}%` : 'Not Loaded'}
                </td>
                <td className="px-5 py-3 text-xs text-[#5f6368]">
                  {result.modality_gates
                    ? `Gates: RGB ${result.modality_gates.semantic_rgb} · SRM/Bayar ${result.modality_gates.noise_srm_bayar} · DCT/ELA ${result.modality_gates.frequency_ela_dct}`
                    : 'Deploy trained_model.pt for 2× TTA neural inference'}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* Diagnostic Notes */}
      {result.findings.length > 0 && (
        <div className="rounded-lg border border-[#dadce0] bg-[#f8f9fa] px-5 py-4">
          <h3 className="mb-2 text-xs font-medium uppercase tracking-wider text-[#5f6368]">
            Observations
          </h3>
          <ul className="space-y-1 text-xs leading-relaxed text-[#3c4043]">
            {result.findings.map((line, i) => (
              <li key={i}>• {line}</li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
