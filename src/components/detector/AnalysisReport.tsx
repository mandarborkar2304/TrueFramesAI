import { useState } from 'react';
import type { AnalysisResponse } from '../../types/analysis';
import { CompareSlider } from './CompareSlider';

type ViewMode = 'slider' | 'split' | 'original' | 'ela' | 'localization';

function severityBadge(score: number) {
  if (score >= 60) return { label: 'Elevated', cls: 'bg-[#fce8e6] text-[#c5221f]' };
  if (score >= 35) return { label: 'Moderate', cls: 'bg-[#fef7e0] text-[#b06000]' };
  return { label: 'Normal', cls: 'bg-[#e6f4ea] text-[#137333]' };
}

export function AnalysisReport({
  result,
  previewUrl,
}: {
  result: AnalysisResponse;
  previewUrl: string;
}) {
  const [viewMode, setViewMode] = useState<ViewMode>('slider');
  const [sliderOverlay, setSliderOverlay] = useState<'ela' | 'localization'>('ela');
  const [expandedKey, setExpandedKey] = useState<string | null>('cnn');

  const rubricItems = [
    {
      key: 'cnn',
      title: 'TrueFrameNet Neural Score',
      score: result.cnn_score,
      display: result.cnn_score !== null ? `${result.cnn_score.toFixed(1)}%` : 'Not Loaded',
      summary: result.cnn_available
        ? 'Tri-stream RGB + SRM/Bayar + DCT/ELA network with 2× TTA'
        : 'Deploy trained checkpoint for neural probability',
      explanation:
        'Fuses ImageNet semantic features with Bayar constrained prediction-error residuals, SRM high-pass filters, and 8×8 DCT spectral energy via learned modality gates.',
    },
    {
      key: 'ela',
      title: 'Multi-Scale ELA Residual',
      score: result.ela.score,
      display: `${result.ela.score.toFixed(1)} / 100`,
      summary: `Mean ${result.ela.mean_error} · P95 ${result.ela.p95_error} · Spatial CV ${result.ela.spatial_cv}`,
      explanation:
        'Measures pixel-level recompression differences at JPEG Q90/Q75 across a 4×4 spatial grid. Localized spikes indicate pasted or retouched regions.',
    },
    {
      key: 'block',
      title: '8×8 JPEG Block Grid',
      score: result.block_noise.block_score,
      display: `${result.block_noise.block_score.toFixed(1)} / 100`,
      summary: `Quadrant Grid CV ${result.block_noise.block_grid_cv} · High-err ${result.ela.high_error_ratio}%`,
      explanation:
        'Evaluates discontinuities along 8-pixel JPEG macroblock boundaries across image quadrants to detect misaligned or double-compressed splices.',
    },
    {
      key: 'noise',
      title: 'Laplacian Noise & CFA',
      score: result.block_noise.noise_score,
      display: `${result.block_noise.noise_score.toFixed(1)} / 100`,
      summary: `${result.block_noise.suspicious_regions}/16 outlier patches · CFA ${result.block_noise.cfa_score.toFixed(1)}`,
      explanation:
        'Quantifies patch-level sensor noise consistency and RGB high-frequency cross-channel correlation disrupted by copy-move or splicing.',
    },
  ];

  const activeRightUrl =
    sliderOverlay === 'localization' && result.localization_map_uri
      ? result.localization_map_uri
      : result.ela.heatmap_data_uri;

  const activeRightLabel =
    sliderOverlay === 'localization' && result.localization_map_uri
      ? 'Neural Localization'
      : 'ELA Residual';

  return (
    <section
      aria-label="Forensic analysis results"
      className="grid grid-cols-1 items-start gap-6 transition-opacity duration-300 lg:grid-cols-12"
    >
      {/* LEFT COLUMN: Interactive Visual Inspector */}
      <div className="space-y-3 lg:sticky lg:top-6 lg:col-span-6">
        <div className="rounded-lg border border-[#dadce0] bg-white p-4 shadow-sm transition-shadow">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-medium text-[#202124]">Visual Inspector</h2>
            <div className="inline-flex flex-wrap rounded border border-[#dadce0] bg-[#f8f9fa] p-0.5 text-xs">
              {(
                [
                  { id: 'slider', label: 'Slider' },
                  { id: 'split', label: 'Side-by-Side' },
                  { id: 'original', label: 'Source' },
                  { id: 'ela', label: 'ELA' },
                  ...(result.localization_map_uri
                    ? [{ id: 'localization' as const, label: 'Localization' }]
                    : []),
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setViewMode(tab.id)}
                  className={`rounded px-2.5 py-1 font-medium transition-all duration-150 ${
                    viewMode === tab.id
                      ? 'bg-white text-[#1a73e8] shadow-sm'
                      : 'text-[#5f6368] hover:text-[#202124]'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          {viewMode === 'slider' && (
            <div className="space-y-2.5">
              <CompareSlider
                leftUrl={previewUrl}
                rightUrl={activeRightUrl}
                leftLabel="Original"
                rightLabel={activeRightLabel}
              />
              <div className="flex items-center justify-between text-xs text-[#5f6368]">
                <span>Drag handle or use ← / → keys to compare</span>
                {result.localization_map_uri && (
                  <div className="inline-flex items-center gap-1.5">
                    <span>Overlay:</span>
                    <button
                      type="button"
                      onClick={() => setSliderOverlay('ela')}
                      className={`rounded px-2 py-0.5 font-medium transition-colors ${
                        sliderOverlay === 'ela'
                          ? 'bg-[#e8f0fe] text-[#1a73e8]'
                          : 'hover:bg-[#f1f3f4]'
                      }`}
                    >
                      ELA
                    </button>
                    <button
                      type="button"
                      onClick={() => setSliderOverlay('localization')}
                      className={`rounded px-2 py-0.5 font-medium transition-colors ${
                        sliderOverlay === 'localization'
                          ? 'bg-[#e8f0fe] text-[#1a73e8]'
                          : 'hover:bg-[#f1f3f4]'
                      }`}
                    >
                      Localization
                    </button>
                  </div>
                )}
              </div>
            </div>
          )}

          {viewMode === 'split' && (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <figure className="overflow-hidden rounded border border-[#e8eaed] bg-[#f8f9fa]">
                <img src={previewUrl} alt="Source" className="h-64 w-full object-contain" />
                <figcaption className="border-t border-[#e8eaed] bg-white px-2.5 py-1.5 text-[11px] text-[#5f6368]">
                  Input Image
                </figcaption>
              </figure>
              <figure className="overflow-hidden rounded border border-[#e8eaed] bg-[#0f172a]">
                <img
                  src={result.ela.heatmap_data_uri}
                  alt="ELA residual"
                  className="h-64 w-full object-contain"
                />
                <figcaption className="border-t border-[#e8eaed] bg-white px-2.5 py-1.5 text-[11px] text-[#5f6368]">
                  ELA Residual (12× Q90)
                </figcaption>
              </figure>
            </div>
          )}

          {viewMode === 'original' && (
            <figure className="overflow-hidden rounded border border-[#e8eaed] bg-[#f8f9fa]">
              <img src={previewUrl} alt="Source" className="h-80 w-full object-contain" />
            </figure>
          )}

          {viewMode === 'ela' && (
            <figure className="overflow-hidden rounded border border-[#e8eaed] bg-[#0f172a]">
              <img
                src={result.ela.heatmap_data_uri}
                alt="ELA residual map"
                className="h-80 w-full object-contain"
              />
            </figure>
          )}

          {viewMode === 'localization' && result.localization_map_uri && (
            <figure className="overflow-hidden rounded border border-[#e8eaed] bg-[#0f172a]">
              <img
                src={result.localization_map_uri}
                alt="TrueFrameNet localization map"
                className="h-80 w-full object-contain"
              />
            </figure>
          )}
        </div>
      </div>

      {/* RIGHT COLUMN: Forensic Result Rubric */}
      <div className="space-y-4 lg:col-span-6">
        {/* Verdict Summary Card */}
        <div className="rounded-lg border border-[#dadce0] bg-white p-5 shadow-sm">
          <div className="flex items-start justify-between gap-4">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`inline-block rounded px-2.5 py-0.5 text-xs font-medium ${
                    result.is_forged
                      ? 'bg-[#fce8e6] text-[#c5221f]'
                      : 'bg-[#e6f4ea] text-[#137333]'
                  }`}
                >
                  {result.is_forged ? 'Manipulation Detected' : 'Likely Authentic'}
                </span>
                <span className="font-mono text-[11px] text-[#5f6368]">
                  {result.model_version}
                </span>
              </div>
              <p className="mt-2 text-xs text-[#5f6368]">
                {result.image_metadata.width} × {result.image_metadata.height} px ·{' '}
                {result.image_metadata.format} ·{' '}
                {result.cnn_available ? 'PyTorch TrueFrameNet + Forensics' : 'Signal Forensics'}
              </p>
            </div>

            <div className="text-right">
              <div className="text-[11px] uppercase tracking-wider text-[#5f6368]">Confidence</div>
              <div className="font-mono text-2xl font-medium tabular-nums text-[#202124]">
                {result.confidence.toFixed(1)}%
              </div>
            </div>
          </div>

          <div className="mt-4 h-1.5 w-full overflow-hidden rounded-full bg-[#e8eaed]">
            <div
              className={`h-full transition-all duration-700 ease-out ${
                result.is_forged ? 'bg-[#d93025]' : 'bg-[#1e8e3e]'
              }`}
              style={{ width: `${Math.min(100, Math.max(0, result.confidence))}%` }}
            />
          </div>
        </div>

        {/* Interactive Rubric Breakdown */}
        <div className="divide-y divide-[#e8eaed] overflow-hidden rounded-lg border border-[#dadce0] bg-white shadow-sm">
          <div className="bg-[#f8f9fa] px-4 py-2.5 text-[11px] font-medium uppercase tracking-wider text-[#5f6368]">
            Forensic Result Rubric (click row for detail)
          </div>

          {rubricItems.map((item) => {
            const isOpen = expandedKey === item.key;
            const badge = item.score !== null ? severityBadge(item.score) : null;

            return (
              <div key={item.key} className="transition-colors hover:bg-[#f8f9fa]/60">
                <button
                  type="button"
                  onClick={() => setExpandedKey(isOpen ? null : item.key)}
                  aria-expanded={isOpen}
                  className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left focus:outline-none"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-medium text-[#202124]">{item.title}</span>
                      {badge && (
                        <span className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${badge.cls}`}>
                          {badge.label}
                        </span>
                      )}
                    </div>
                    <p className="mt-0.5 truncate text-xs text-[#5f6368]">{item.summary}</p>
                  </div>

                  <div className="flex shrink-0 items-center gap-3">
                    <span className="font-mono text-sm font-medium tabular-nums text-[#202124]">
                      {item.display}
                    </span>
                    <span
                      className={`text-xs text-[#5f6368] transition-transform duration-200 ${
                        isOpen ? 'rotate-180' : ''
                      }`}
                    >
                      ▾
                    </span>
                  </div>
                </button>

                {item.score !== null && (
                  <div className="px-4 pb-2">
                    <div className="h-1 w-full overflow-hidden rounded-full bg-[#e8eaed]">
                      <div
                        className="h-full rounded-full bg-[#1a73e8] transition-all duration-500 ease-out"
                        style={{ width: `${Math.min(100, Math.max(0, item.score))}%` }}
                      />
                    </div>
                  </div>
                )}

                {isOpen && (
                  <div className="border-t border-[#f1f3f4] bg-[#f8f9fa] px-4 py-2.5 text-xs leading-relaxed text-[#3c4043]">
                    {item.explanation}
                  </div>
                )}
              </div>
            );
          })}
        </div>

        {/* Modality Gate Attribution (when PyTorch/ONNX TrueFrameNet active) */}
        {result.modality_gates && (
          <div className="rounded-lg border border-[#dadce0] bg-white p-4 shadow-sm">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-medium text-[#202124]">TrueFrameNet Modality Attention Gates</span>
              <span className="text-[#5f6368]">Softmax attribution</span>
            </div>
            <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-[#e8eaed]">
              <div
                className="bg-[#1a73e8] transition-all duration-500"
                style={{ width: `${result.modality_gates.semantic_rgb * 100}%` }}
                title={`Semantic RGB: ${(result.modality_gates.semantic_rgb * 100).toFixed(1)}%`}
              />
              <div
                className="bg-[#1e8e3e] transition-all duration-500"
                style={{ width: `${result.modality_gates.noise_srm_bayar * 100}%` }}
                title={`SRM/Bayar Noise: ${(result.modality_gates.noise_srm_bayar * 100).toFixed(1)}%`}
              />
              <div
                className="bg-[#f9ab00] transition-all duration-500"
                style={{ width: `${result.modality_gates.frequency_ela_dct * 100}%` }}
                title={`DCT/ELA Frequency: ${(result.modality_gates.frequency_ela_dct * 100).toFixed(1)}%`}
              />
            </div>
            <div className="mt-2 flex flex-wrap gap-4 text-[11px] text-[#5f6368]">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-[#1a73e8]" />
                RGB {(result.modality_gates.semantic_rgb * 100).toFixed(1)}%
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-[#1e8e3e]" />
                SRM / Bayar {(result.modality_gates.noise_srm_bayar * 100).toFixed(1)}%
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-[#f9ab00]" />
                DCT / ELA {(result.modality_gates.frequency_ela_dct * 100).toFixed(1)}%
              </span>
            </div>
          </div>
        )}

        {/* Observations */}
        {result.findings.length > 0 && (
          <div className="rounded-lg border border-[#dadce0] bg-[#f8f9fa] px-4 py-3.5">
            <h3 className="mb-1.5 text-[11px] font-medium uppercase tracking-wider text-[#5f6368]">
              Observations
            </h3>
            <ul className="space-y-1 text-xs leading-relaxed text-[#3c4043]">
              {result.findings.map((line, i) => (
                <li key={i}>• {line}</li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </section>
  );
}
