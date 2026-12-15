import { useEffect, useState } from 'react';
import type { HealthStatus, Page, User } from '../../types/analysis';
import { getOnnxBundle } from '../../utils/onnxInference';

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
  const [onnxReady, setOnnxReady] = useState(false);

  useEffect(() => {
    if (!healthError) return;
    void getOnnxBundle().then((bundle) => {
      if (bundle) setOnnxReady(true);
    });
  }, [healthError]);

  const statusText = healthError
    ? onnxReady
      ? 'PyTorch ONNX Web'
      : 'Browser Forensics'
    : health?.cnn_available
    ? 'PyTorch TrueFrameNet'
    : health
    ? 'Backend Forensics'
    : 'Connecting';

  const dotColor = healthError
    ? onnxReady
      ? 'bg-[#137333]'
      : 'bg-[#1a73e8]'
    : health
    ? 'bg-[#137333]'
    : 'bg-[#dadce0]';

  return (
    <header className="border-b border-[#e8eaed] bg-white">
      <nav
        aria-label="Primary"
        className="mx-auto flex h-14 max-w-6xl items-center justify-between px-4 sm:px-6"
      >
        <div className="flex items-center gap-6">
          <button
            type="button"
            onClick={() => setCurrentPage('detect')}
            className="flex items-baseline gap-1.5 text-left focus:outline-none"
          >
            <span className="text-[17px] font-medium tracking-tight text-[#202124]">
              TrueFrame
            </span>
            <span className="text-xs font-normal text-[#5f6368]">Research</span>
          </button>

          <div className="flex items-center gap-1">
            {(
              [
                { id: 'detect', label: 'Analyzer' },
                { id: 'about', label: 'Architecture' },
              ] as const
            ).map(({ id, label }) => {
              const active = currentPage === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setCurrentPage(id)}
                  className={`border-b-2 px-3 py-4 text-sm font-medium transition-colors ${
                    active
                      ? 'border-[#1a73e8] text-[#1a73e8]'
                      : 'border-transparent text-[#5f6368] hover:text-[#202124]'
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </div>
        </div>

        <div className="flex items-center gap-3 text-xs">
          <span className="hidden items-center gap-1.5 text-[#5f6368] sm:inline-flex">
            <span className={`h-2 w-2 rounded-full transition-colors ${dotColor}`} />
            {statusText}
          </span>

          {!healthError &&
            (user ? (
              <button
                type="button"
                onClick={onLogout}
                className="rounded border border-[#dadce0] px-3 py-1.5 font-medium text-[#3c4043] hover:bg-[#f8f9fa]"
              >
                Sign out
              </button>
            ) : (
              <button
                type="button"
                onClick={onOpenAuth}
                className="rounded border border-[#dadce0] px-3 py-1.5 font-medium text-[#1a73e8] hover:bg-[#f8f9fa]"
              >
                Sign in
              </button>
            ))}
        </div>
      </nav>
    </header>
  );
}
