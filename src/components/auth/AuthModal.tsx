import React, { useEffect, useState } from 'react';
import { ApiError, loginUser, registerUser } from '../../api/client';
import type { User } from '../../types/analysis';

type AuthModalProps = {
  isOpen: boolean;
  onClose: () => void;
  onAuthenticated: (user: User) => void;
};

export function AuthModal({ isOpen, onClose, onAuthenticated }: AuthModalProps) {
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    if (!isOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const res =
        mode === 'login' ? await loginUser(email, password) : await registerUser(email, password);
      onAuthenticated(res.user);
      setPassword('');
      onClose();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Authentication failed.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/30 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="auth-dialog-title"
    >
      <div className="w-full max-w-sm rounded-lg border border-[#dadce0] bg-white p-6 shadow-lg">
        <div className="mb-4 flex items-center justify-between">
          <h2 id="auth-dialog-title" className="text-lg font-medium text-[#202124]">
            {mode === 'login' ? 'Sign in' : 'Create account'}
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="text-sm text-[#5f6368] hover:text-[#202124]"
          >
            Close
          </button>
        </div>

        <div className="mb-4 flex gap-4 border-b border-[#e8eaed] text-xs font-medium">
          {(['login', 'register'] as const).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => {
                setMode(m);
                setError(null);
              }}
              className={`border-b-2 pb-2 ${
                mode === m
                  ? 'border-[#1a73e8] text-[#1a73e8]'
                  : 'border-transparent text-[#5f6368]'
              }`}
            >
              {m === 'login' ? 'Sign in' : 'Register'}
            </button>
          ))}
        </div>

        {error && (
          <p className="mb-3 rounded border border-[#f6aea9] bg-[#fce8e6] px-3 py-2 text-xs text-[#c5221f]">
            {error}
          </p>
        )}

        <form onSubmit={handleSubmit} className="space-y-3">
          <div>
            <label htmlFor="auth-email" className="mb-1 block text-xs font-medium text-[#3c4043]">
              Email
            </label>
            <input
              id="auth-email"
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="w-full rounded border border-[#dadce0] px-3 py-2 text-sm text-[#202124] focus:border-[#1a73e8] focus:outline-none"
            />
          </div>
          <div>
            <label htmlFor="auth-password" className="mb-1 block text-xs font-medium text-[#3c4043]">
              Password
            </label>
            <input
              id="auth-password"
              type="password"
              required
              minLength={8}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full rounded border border-[#dadce0] px-3 py-2 text-sm text-[#202124] focus:border-[#1a73e8] focus:outline-none"
            />
          </div>
          <button
            type="submit"
            disabled={submitting}
            className="w-full rounded bg-[#1a73e8] py-2 text-sm font-medium text-white hover:bg-[#1557b0] disabled:opacity-60"
          >
            {submitting ? 'Submitting...' : mode === 'login' ? 'Sign in' : 'Create account'}
          </button>
        </form>
      </div>
    </div>
  );
}
