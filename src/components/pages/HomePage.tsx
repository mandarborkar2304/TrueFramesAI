import { ArrowRight, Cpu, Layers, Lock, ScanSearch, ShieldCheck } from 'lucide-react';
import type { HealthStatus, Page } from '../../types/analysis';

type HomePageProps = {
  onNavigate: (page: Page) => void;
  health: HealthStatus | null;
};

export function HomePage({ onNavigate, health }: HomePageProps) {
  return (
    <div className="relative overflow-hidden">
      <div className="pointer-events-none absolute inset-x-0 -top-40 -z-10 flex justify-center">
        <div className="h-96 w-[760px] rounded-full bg-gradient-to-r from-violet-600/20 via-fuchsia-500/10 to-cyan-500/20 blur-3xl" />
      </div>

      <section className="mx-auto max-w-7xl px-4 pb-16 pt-14 sm:px-6 lg:px-8 lg:pt-20">
        <div className="mx-auto max-w-3xl text-center">
          <div className="mb-6 inline-flex items-center gap-2 rounded-full border border-violet-500/30 bg-violet-500/10 px-3.5 py-1 text-xs font-medium text-violet-200">
            <ShieldCheck className="h-3.5 w-3.5 text-violet-400" />
            <span>
              {health?.cnn_available
                ? 'Dual-Stream RGB + SRM/ELA CNN Active'
                : 'Multi-Scale ELA, 8×8 Block & CFA Noise Forensics'}
            </span>
          </div>

          <h1 className="text-4xl font-bold tracking-tight text-white sm:text-5xl lg:text-6xl">
            Verify image authenticity with{' '}
            <span className="bg-gradient-to-r from-violet-400 via-fuchsia-300 to-cyan-300 bg-clip-text text-transparent">
              forensic precision
            </span>
          </h1>

          <p className="mt-6 text-base leading-relaxed text-slate-300 sm:text-lg">
            TrueFrame inspects multi-scale Error Level Analysis heatmaps, 8×8 JPEG block grid
            discontinuities, Laplacian noise residuals, and CFA channel correlation—fused with a
            dual-stream SRM/RGB deep network when trained weights are deployed.
          </p>

          <div className="mt-8 flex flex-wrap items-center justify-center gap-4">
            <button
              type="button"
              onClick={() => onNavigate('detect')}
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 to-indigo-600 px-6 py-3 text-sm font-semibold text-white shadow-lg shadow-violet-600/25 transition-all hover:from-violet-500 hover:to-indigo-500 focus:outline-none focus-visible:ring-2 focus-visible:ring-violet-400"
            >
              <ScanSearch className="h-4 w-4" />
              <span>Launch Analyzer</span>
              <ArrowRight className="h-4 w-4" />
            </button>

            <button
              type="button"
              onClick={() => onNavigate('about')}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900/80 px-6 py-3 text-sm font-semibold text-slate-200 transition-colors hover:border-slate-600 hover:bg-slate-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-slate-500"
            >
              <span>Explore Methodology</span>
            </button>
          </div>
        </div>

        <div className="mt-16 grid gap-6 md:grid-cols-3">
          <FeatureCard
            icon={<Layers className="h-5 w-5 text-violet-400" />}
            title="Multi-Scale ELA"
            description="Vectorized Q90 & Q75 JPEG re-compression analysis separates natural texture from localized splicing mismatches and exports an interactive heatmap."
          />
          <FeatureCard
            icon={<Cpu className="h-5 w-5 text-cyan-400" />}
            title="Dual-Stream Forensics & DL"
            description="Combines 8×8 DCT grid dispersion, Laplacian noise kurtosis, and CFA correlation with a Dual-Stream RGB + SRM high-pass neural architecture."
          />
          <FeatureCard
            icon={<Lock className="h-5 w-5 text-emerald-400" />}
            title="Privacy-First Processing"
            description="Analyses run statelessly in memory by default. Images are only persisted to your personal history when you sign in and opt in."
          />
        </div>
      </section>
    </div>
  );
}

function FeatureCard({
  icon,
  title,
  description,
}: {
  icon: React.ReactNode;
  title: string;
  description: string;
}) {
  return (
    <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-6 backdrop-blur-sm transition-colors hover:border-slate-700">
      <div className="mb-4 flex h-10 w-10 items-center justify-center rounded-xl border border-slate-700/80 bg-slate-950">
        {icon}
      </div>
      <h2 className="text-base font-semibold text-white">{title}</h2>
      <p className="mt-2 text-sm leading-relaxed text-slate-400">{description}</p>
    </div>
  );
}
