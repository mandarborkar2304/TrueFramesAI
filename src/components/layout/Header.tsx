import { Home, Info, LogIn, LogOut, ScanSearch, Shield, UserCheck } from 'lucide-react';
import type { HealthStatus, Page, User } from '../../types/analysis';

type HeaderProps = {
  user: User | null;
  health: HealthStatus | null;
  healthError: boolean;
  currentPage: Page;
  setCurrentPage: (page: Page) => void;
  onOpenAuth: () => void;
  onLogout: () => void;
};

export function Header({
  user,
  health,
  healthError,
  currentPage,
  setCurrentPage,
  onOpenAuth,
  onLogout,
}: HeaderProps) {
  const navItems: { id: Page; label: string; icon: typeof Home }[] = [
    { id: 'home', label: 'Overview', icon: Home },
    { id: 'detect', label: 'Analyzer', icon: ScanSearch },
    { id: 'about', label: 'Methodology', icon: Info },
  ];

  return (
    <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-slate-950/80 backdrop-blur-xl">
      <nav
        aria-label="Primary navigation"
        className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8"
      >
        <button
          type="button"
          onClick={() => setCurrentPage('home')}
          className="flex items-center gap-2.5 rounded-lg text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-violet-500"
        >
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-violet-500 to-cyan-500 shadow-lg shadow-violet-500/20">
            <Shield className="h-5 w-5 text-white" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-base font-semibold tracking-tight text-white">TrueFrame</span>
              <span className="rounded-md border border-violet-500/30 bg-violet-500/10 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-violet-300">
                AI
              </span>
            </div>
            <p className="hidden text-[11px] text-slate-400 sm:block">Forensic Integrity Studio</p>
          </div>
        </button>

        <div className="flex items-center gap-1 sm:gap-2">
          {navItems.map(({ id, label, icon: Icon }) => {
            const active = currentPage === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setCurrentPage(id)}
                className={`flex items-center gap-1.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-violet-500 ${
                  active
                    ? 'bg-slate-800/90 text-white shadow-inner ring-1 ring-slate-700/80'
                    : 'text-slate-400 hover:bg-slate-900 hover:text-slate-200'
                }`}
              >
                <Icon className="h-4 w-4" />
                <span className="hidden sm:inline">{label}</span>
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-3">
          <div
            className={`hidden items-center gap-2 rounded-full border px-2.5 py-1 text-xs font-medium md:flex ${
              healthError
                ? 'border-cyan-500/30 bg-cyan-500/10 text-cyan-300'
                : health
                ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                : 'border-slate-700 bg-slate-900 text-slate-400'
            }`}
            title={
              healthError
                ? 'Django backend offline — running client-side Canvas ELA & block/noise forensics'
                : health?.cnn_available
                ? `Dual-stream CNN + Forensics (${health.model_version})`
                : 'Multi-scale ELA, 8x8 Block, Laplacian Noise & CFA Forensics active'
            }
          >
            <span
              className={`h-2 w-2 rounded-full ${
                healthError
                  ? 'bg-cyan-400'
                  : health
                  ? 'animate-pulse bg-emerald-400'
                  : 'bg-slate-500'
              }`}
            />
            {healthError
              ? 'Browser Forensics'
              : health?.cnn_available
              ? 'Dual-Stream CNN'
              : health
              ? 'Forensics Ready'
              : 'Connecting...'}
          </div>

          {user ? (
            <div className="flex items-center gap-2">
              <span className="hidden items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/90 px-2.5 py-1.5 text-xs text-slate-300 lg:flex">
                <UserCheck className="h-3.5 w-3.5 text-cyan-400" />
                <span className="max-w-[140px] truncate">{user.email}</span>
              </span>
              <button
                type="button"
                onClick={onLogout}
                className="flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-300 transition-colors hover:border-slate-600 hover:bg-slate-800 hover:text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-violet-500"
              >
                <LogOut className="h-3.5 w-3.5" />
                <span>Sign out</span>
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={onOpenAuth}
              className="flex items-center gap-1.5 rounded-lg bg-violet-600 px-3 py-1.5 text-xs font-semibold text-white shadow-sm shadow-violet-600/30 transition-colors hover:bg-violet-500 focus:outline-none focus-visible:ring-2 focus-visible:ring-violet-400"
            >
              <LogIn className="h-3.5 w-3.5" />
              <span>Sign in</span>
            </button>
          )}
        </div>
      </nav>
    </header>
  );
}
