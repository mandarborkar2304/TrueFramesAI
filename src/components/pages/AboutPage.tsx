export function AboutPage() {
  const streams = [
    {
      name: 'Stream 1 — Semantic RGB Backbone',
      module: 'EfficientNet-B0 / ResNet50 (torchvision)',
      details:
        'Extracts semantic context via dual Global Average + Global Max pooling, trained in two phases (frozen head warmup followed by top-block fine-tuning with BatchNorm frozen).',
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
        'Projects luminance into orthonormal 8×8 DCT frequency bands (DC, low, mid, high log-energy) alongside JPEG Q90/Q75 Error Level Analysis residuals.',
    },
    {
      name: 'Fusion, Calibration & Cross-Platform Inference',
      module: 'CrossModalGatedFusion + TemperatureScaler + ONNX Web',
      details:
        'Computes softmax modality reliability gates, outputs a spatial tampering localization map, fits L-BFGS Temperature Scaling, and exports to single-file ONNX for browser 2× TTA execution.',
    },
  ];

  const metrics = [
    { label: 'Held-Out CASIA v2.0 ROC-AUC (n=600)', value: '0.9189' },
    { label: 'Held-Out PR-AUC (Average Precision)', value: '0.9365' },
    { label: 'Held-Out F1 Score', value: '0.8748' },
    { label: 'Precision / Recall', value: '90.1% / 85.0%' },
    { label: 'Validation ROC-AUC (n=200)', value: '0.9061' },
    { label: 'Post-Hoc Calibrated ECE', value: '0.0938' },
  ];

  return (
    <div className="mx-auto max-w-5xl px-4 py-10 sm:px-6">
      <h1 className="text-2xl font-medium tracking-tight text-[#202124] sm:text-3xl">
        TrueFrameNet Architecture & Benchmarks
      </h1>
      <p className="mt-3 max-w-3xl text-sm leading-relaxed text-[#5f6368]">
        TrueFrame is an ML-first digital image forensics system built around a tri-stream PyTorch
        neural network trained on the CASIA v2.0 tampering benchmark (Authentic, Splicing, and
        Copy-Move manipulations with pixel ground-truth masks).
      </p>

      {/* Measured Benchmarks */}
      <div className="mt-8 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        {metrics.map((m) => (
          <div key={m.label} className="rounded-lg border border-[#dadce0] bg-[#f8f9fa] p-3.5">
            <div className="font-mono text-lg font-medium text-[#202124]">{m.value}</div>
            <div className="mt-1 text-[11px] leading-snug text-[#5f6368]">{m.label}</div>
          </div>
        ))}
      </div>

      {/* Stream Breakdown */}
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
        <strong className="font-medium text-[#202124]">CASIA v2.0 Training Protocol:</strong>{' '}
        Trained on a balanced CASIA v2.0 subset (800 train / 200 validation images with paired
        segmentation masks) using `FocalBCEWithLogitsLoss` + Dice/BCE localization supervision,
        two-phase `AdamW` + `CosineAnnealingLR`, and evaluated on 600 untouched held-out CASIA v2.0
        images (300 authentic, 300 tampered; confusion matrix [[272, 28], [45, 255]]). Exported to
        both PyTorch (`trained_model.pt`) and single-file ONNX (`trueframenet.onnx`) for live
        client-side inference.
      </div>
    </div>
  );
}
