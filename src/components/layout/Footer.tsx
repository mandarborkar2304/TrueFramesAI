import { Shield } from 'lucide-react';

export function Footer() {
  return (
    <footer className="border-t border-slate-800/80 bg-slate-950/90">
      <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-3 px-4 py-6 text-xs text-slate-400 sm:flex-row sm:px-6 lg:px-8">
        <div className="flex items-center gap-2">
          <Shield className="h-4 w-4 text-violet-400" />
          <span className="font-medium text-slate-200">TrueFrame AI</span>
          <span className="text-slate-600">•</span>
          <span>Stateless by default. Images are only stored when you opt in.</span>
        </div>
        <p>© {new Date().getFullYear()} TrueFrame AI. All rights reserved.</p>
      </div>
    </footer>
  );
}
