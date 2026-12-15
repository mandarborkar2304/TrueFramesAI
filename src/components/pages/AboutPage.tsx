import { Activity, Cpu, Database, Grid, Layers, Shield } from 'lucide-react';

export function AboutPage() {
  const stages = [
    {
      step: '01',
      title: 'Safe Image Ingestion & Validation',
      description:
        'Uploaded files are verified with Pillow against decompression bombs (25M px cap), 10 MB payload limits, EXIF orientation, and normalized cleanly to RGB regardless of alpha or grayscale channels.',
      icon: Shield,
    },
    {
      step: '02',
      title: 'Multi-Scale Error Level Analysis (Q90 & Q75)',
      description:
        'The image is re-compressed at JPEG quality 90 and 75 and subtracted pixel-by-pixel via NumPy. 4×4 spatial coefficient of variation surfaces localized tampering and generates an amplified PNG heatmap.',
      icon: Layers,
    },
    {
      step: '03',
      title: '8×8 Block Grid, Noise & CFA Correlation',
      description:
        'Quadrant-level 8-pixel JPEG macroblock boundary dispersion, 4×4 patch Laplacian noise variance, and RGB cross-channel residual correlation detect splicing, resampling, and mismatched compression history.',
      icon: Grid,
    },
    {
      step: '04',
      title: 'Dual-Stream RGB + SRM/ELA Neural Architecture',
      description:
        'When trained weights are deployed, a Dual-Stream EfficientNetB0/ResNet50V2 + 5×5 SRM High-Pass Filter + Squeeze-and-Excitation network runs 2× Test-Time Augmentation with temperature calibration. Without weights, TrueFrame honestly runs pure forensics.',
      icon: Cpu,
    },
  ];

  return (
    <div className="mx-auto max-w-5xl px-4 py-12 sm:px-6 lg:px-8">
      <div className="rounded-2xl border border-slate-800/80 bg-slate-900/70 p-6 backdrop-blur-xl sm:p-10">
        <div className="mb-10 max-w-2xl">
          <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-xs font-medium text-cyan-300">
            <Activity className="h-3.5 w-3.5" />
            <span>Technical Architecture</span>
          </div>
          <h1 className="text-3xl font-bold tracking-tight text-white">How TrueFrame Analyzes Images</h1>
          <p className="mt-3 text-sm leading-relaxed text-slate-300 sm:text-base">
            TrueFrame combines signal-level digital image forensics with a dual-stream SRM/ELA +
            RGB deep learning architecture behind a hardened Django REST API.
          </p>
        </div>

        <div className="grid gap-5 md:grid-cols-2">
          {stages.map(({ step, title, description, icon: Icon }) => (
            <div
              key={step}
              className="rounded-xl border border-slate-800 bg-slate-950/70 p-5 transition-colors hover:border-slate-700"
            >
              <div className="mb-3 flex items-center justify-between">
                <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-violet-500/15 text-violet-300 ring-1 ring-violet-500/30">
                  <Icon className="h-4 w-4" />
                </div>
                <span className="font-mono text-xs font-semibold text-slate-500">STAGE {step}</span>
              </div>
              <h2 className="text-base font-semibold text-white">{title}</h2>
              <p className="mt-2 text-sm leading-relaxed text-slate-400">{description}</p>
            </div>
          ))}
        </div>

        <div className="mt-8 rounded-xl border border-slate-800 bg-slate-950/60 p-5">
          <div className="flex items-start gap-3">
            <Database className="mt-0.5 h-5 w-5 shrink-0 text-emerald-400" />
            <div>
              <h3 className="text-sm font-semibold text-white">Stateless Privacy Architecture</h3>
              <p className="mt-1 text-xs leading-relaxed text-slate-400">
                By default, uploaded images are analyzed in memory and immediately discarded.
                Authenticated users can optionally enable <strong className="text-slate-200">Save to history</strong>{' '}
                to persist forensic scores and image previews under their isolated account.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
