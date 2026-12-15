export function AboutPage() {
  const streams = [
    {
      name: 'Stream 1 — Semantic RGB Backbone',
      module: 'ResNet50 / EfficientNet-B0 (torchvision)',
      details:
        'Extracts high-level semantic features via dual Global Average + Global Max pooling, fine-tuned in Phase 2 with BatchNorm layers frozen.',
    },
    {
      name: 'Stream 2 — Manipulation Noise Residuals',
      module: 'SRMConv2d (9 kernels + TLU) & BayarConv2d',
      details:
        'Combines fixed Steganalysis Rich Model high-pass filters with Bayar constrained convolutions (w[0,0] = -1, surrounding sum = +1) and CBAM channel-spatial attention.',
    },
    {
      name: 'Stream 3 — Compression & Spectral Frequency',
      module: 'DCTFrequencyExtractor (8×8 2D-DCT) & Multi-Scale ELA',
      details:
        'Projects luminance into orthonormal 8×8 DCT frequency bands (DC, low, mid, high log-energy) alongside Q90/Q75 Error Level Analysis residuals.',
    },
    {
      name: 'Fusion, Calibration & Localization',
      module: 'CrossModalGatedFusion + TemperatureScaler',
      details:
        'Computes softmax modality reliability gates, outputs a spatial tampering localization heatmap, and fits post-hoc Temperature Scaling (L-BFGS) to minimize ECE.',
    },
  ];

  return (
    <div className="mx-auto max-w-4xl px-4 py-10 sm:px-6">
      <h1 className="text-2xl font-medium tracking-tight text-[#202124] sm:text-3xl">
        TrueFrameNet Architecture
      </h1>
      <p className="mt-3 text-sm leading-relaxed text-[#5f6368]">
        TrueFrame combines classical signal-level digital image forensics with a tri-stream PyTorch
        neural network designed to detect splicing, copy-move edits, and recompression mismatches.
      </p>

      <div className="mt-8 divide-y divide-[#e8eaed] rounded-lg border border-[#dadce0] bg-white">
        {streams.map((item) => (
          <div key={item.name} className="p-5">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-sm font-medium text-[#202124]">{item.name}</h2>
              <code className="font-mono text-xs text-[#1a73e8]">{item.module}</code>
            </div>
            <p className="mt-2 text-xs leading-relaxed text-[#5f6368]">{item.details}</p>
          </div>
        ))}
      </div>

      <div className="mt-8 rounded-lg border border-[#dadce0] bg-[#f8f9fa] p-5 text-xs leading-relaxed text-[#3c4043]">
        <strong className="font-medium text-[#202124]">Training & Calibration Pipeline:</strong>{' '}
        Two-phase mixed-precision PyTorch training (`AMP` + `AdamW` + `CosineAnnealingLR` +
        `FocalBCEWithLogitsLoss`), class-balanced sampling, ROC-AUC / PR-AUC / ECE evaluation, and
        F1-optimal threshold export. When no `.pt` checkpoint is deployed, the system falls back
        transparently to deterministic signal forensics without running untrained weights.
      </div>
    </div>
  );
}
