import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Check,
  Clock,
  FileImage,
  Loader2,
  Lock,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import {
  analyzeImageFile,
  ApiError,
  deleteHistoryItem,
  fetchHistory,
} from '../../api/client';
import { analyzeImageInBrowser } from '../../utils/browserForensics';
import type { AnalysisHistoryItem, AnalysisResponse, HealthStatus, User } from '../../types/analysis';
import { AnalysisReport } from './AnalysisReport';

type DetectorWorkspaceProps = {
  user: User | null;
  health: HealthStatus | null;
  onOpenAuth: () => void;
};

const DEFAULT_MAX_BYTES = 10 * 1024 * 1024;

export function DetectorWorkspace({ user, health, onOpenAuth }: DetectorWorkspaceProps) {
  const [isDragging, setIsDragging] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [selectedFileName, setSelectedFileName] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saveToHistory, setSaveToHistory] = useState(false);
  const [history, setHistory] = useState<AnalysisHistoryItem[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);

  const abortControllerRef = useRef<AbortController | null>(null);
  const previewUrlRef = useRef<string | null>(null);

  const maxUploadBytes = health?.max_upload_bytes ?? DEFAULT_MAX_BYTES;

  const loadHistory = useCallback(async () => {
    if (!user) {
      setHistory([]);
      return;
    }
    setHistoryLoading(true);
    try {
      const items = await fetchHistory();
      setHistory(items);
    } catch {
      // Silently ignore background history load errors if backend is offline.
    } finally {
      setHistoryLoading(false);
    }
  }, [user]);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
      }
    };
  }, []);

  const clearSelection = useCallback(() => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }
    setPreviewUrl(null);
    setSelectedFileName(null);
    setResult(null);
    setError(null);
    setIsAnalyzing(false);
  }, []);

  const processFile = useCallback(
    async (file: File) => {
      if (!file.type.startsWith('image/')) {
        setError('Please select a valid image file (JPEG, PNG, WebP, BMP, or TIFF).');
        return;
      }

      if (file.size > maxUploadBytes) {
        setError(
          `File "${file.name}" exceeds the ${Math.round(maxUploadBytes / (1024 * 1024))} MB limit.`,
        );
        return;
      }

      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;

      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
      }
      const objectUrl = URL.createObjectURL(file);
      previewUrlRef.current = objectUrl;

      setPreviewUrl(objectUrl);
      setSelectedFileName(file.name);
      setResult(null);
      setError(null);
      setIsAnalyzing(true);

      try {
        const analysis = await analyzeImageFile(file, {
          saveToHistory: Boolean(user && saveToHistory),
          signal: controller.signal,
        });
        setResult(analysis);
        if (analysis.persisted) {
          void loadHistory();
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') {
          return;
        }
        // When hosted statically (e.g. GitHub Pages) or backend is offline, fall back
        // to real client-side Canvas ELA & block/noise forensics.
        if (err instanceof ApiError && (err.status === 0 || err.status === 404)) {
          try {
            const browserAnalysis = await analyzeImageInBrowser(file);
            if (!controller.signal.aborted) {
              setResult(browserAnalysis);
            }
          } catch (fallbackErr) {
            setError(
              fallbackErr instanceof Error
                ? fallbackErr.message
                : 'Unable to analyze image in browser.',
            );
          }
          return;
        }
        if (err instanceof ApiError) {
          setError(err.message);
        } else {
          setError('Unexpected error while analyzing image.');
        }
      } finally {
        if (abortControllerRef.current === controller) {
          setIsAnalyzing(false);
        }
      }
    },
    [loadHistory, maxUploadBytes, saveToHistory, user],
  );

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setIsDragging(false);
      const file = e.dataTransfer.files[0];
      if (file) {
        void processFile(file);
      }
    },
    [processFile],
  );

  const handleFileInput = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      e.target.value = '';
      if (file) {
        void processFile(file);
      }
    },
    [processFile],
  );

  const handleDeleteHistory = async (id: number) => {
    try {
      await deleteHistoryItem(id);
      setHistory((prev) => prev.filter((item) => item.id !== id));
    } catch {
      setError('Failed to delete history entry.');
    }
  };

  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6 lg:px-8">
      <div className="mb-8 flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <h1 className="text-3xl font-bold tracking-tight text-white">Forensic Image Analyzer</h1>
          <p className="mt-1.5 text-sm text-slate-400">
            Upload an image to inspect multi-scale ELA, 8×8 JPEG grid anomalies, noise variance, and CFA consistency.
          </p>
        </div>

        <div className="flex items-center gap-3 rounded-xl border border-slate-800 bg-slate-900/70 px-3.5 py-2">
          <label className="flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-300">
            <input
              type="checkbox"
              checked={Boolean(user && saveToHistory)}
              disabled={!user}
              onChange={(e) => setSaveToHistory(e.target.checked)}
              className="h-4 w-4 rounded border-slate-600 bg-slate-950 text-violet-600 focus:ring-violet-500 disabled:opacity-40"
            />
            <span>Save to history</span>
          </label>
          {!user && (
            <button
              type="button"
              onClick={onOpenAuth}
              className="inline-flex items-center gap-1 text-xs font-semibold text-violet-400 hover:text-violet-300"
            >
              <Lock className="h-3 w-3" />
              <span>Sign in</span>
            </button>
          )}
        </div>
      </div>

      {/* Upload Dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={(e) => {
          e.preventDefault();
          setIsDragging(false);
        }}
        onDrop={handleDrop}
        className={`relative rounded-2xl border-2 border-dashed p-8 text-center transition-all ${
          isDragging
            ? 'border-violet-400 bg-violet-500/10'
            : 'border-slate-800 bg-slate-900/60 hover:border-slate-700'
        }`}
      >
        {previewUrl ? (
          <div className="space-y-4">
            <div className="relative mx-auto max-w-md overflow-hidden rounded-xl border border-slate-800 bg-slate-950 p-2">
              <img
                src={previewUrl}
                alt={selectedFileName || 'Selected image preview'}
                className="mx-auto max-h-64 rounded-lg object-contain"
              />
            </div>
            <div className="flex flex-wrap items-center justify-center gap-3 text-xs text-slate-300">
              <span className="inline-flex items-center gap-1.5 rounded-lg bg-slate-950 px-3 py-1.5 ring-1 ring-slate-800">
                <FileImage className="h-3.5 w-3.5 text-violet-400" />
                <span>{selectedFileName}</span>
              </span>
              <button
                type="button"
                onClick={clearSelection}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 font-medium text-slate-300 transition-colors hover:border-slate-600 hover:text-white"
              >
                <X className="h-3.5 w-3.5" />
                <span>{isAnalyzing ? 'Cancel' : 'Clear image'}</span>
              </button>
            </div>
          </div>
        ) : (
          <div className="mx-auto max-w-md space-y-4 py-4">
            <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl border border-slate-700 bg-slate-950 text-violet-400">
              <Upload className="h-6 w-6" />
            </div>
            <div>
              <p className="text-sm font-medium text-slate-200">
                Drag & drop an image here, or browse from disk
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Supports JPEG, PNG, WebP, BMP, TIFF up to {Math.round(maxUploadBytes / (1024 * 1024))} MB
              </p>
            </div>
            <label
              htmlFor="forensic-file-input"
              className="inline-flex cursor-pointer items-center gap-2 rounded-xl bg-violet-600 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-violet-600/25 transition-colors hover:bg-violet-500 focus-within:ring-2 focus-within:ring-violet-400"
            >
              <span>Choose Image</span>
              <input
                id="forensic-file-input"
                type="file"
                accept="image/*"
                onChange={handleFileInput}
                className="sr-only"
              />
            </label>
          </div>
        )}
      </div>

      {error && (
        <div
          role="alert"
          className="mt-6 flex items-start gap-3 rounded-2xl border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-200"
        >
          <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-red-400" />
          <div>
            <p className="font-semibold text-red-100">Analysis could not be completed</p>
            <p className="mt-0.5 text-xs text-red-200/90">{error}</p>
          </div>
        </div>
      )}

      {isAnalyzing && (
        <div className="mt-6 rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
          <div className="mb-4 flex items-center gap-2.5">
            <Loader2 className="h-5 w-5 animate-spin text-violet-400" />
            <h2 className="text-sm font-semibold text-white">Running Forensic Pipeline...</h2>
          </div>
          <div className="grid gap-3 sm:grid-cols-4">
            {[
              'Image Validation & RGB Normalization',
              'Multi-Scale ELA (Q90 & Q75)',
              '8×8 Block, Noise & CFA Scan',
              health?.cnn_available ? 'Dual-Stream CNN Inference' : 'Scoring & Heatmap Export',
            ].map((stage) => (
              <div
                key={stage}
                className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-xs text-slate-300"
              >
                <div className="mb-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div className="h-full w-2/3 animate-pulse rounded-full bg-violet-500" />
                </div>
                <span>{stage}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {result && !isAnalyzing && previewUrl && (
        <div className="mt-8">
          <AnalysisReport result={result} previewUrl={previewUrl} />
        </div>
      )}

      {user && (
        <section className="mt-12 rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
          <div className="mb-4 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Clock className="h-4 w-4 text-cyan-400" />
              <h2 className="text-base font-semibold text-white">Saved Analysis History</h2>
            </div>
            {historyLoading && <Loader2 className="h-4 w-4 animate-spin text-slate-400" />}
          </div>

          {history.length === 0 ? (
            <p className="text-sm text-slate-400">
              No saved analyses yet. Enable <strong className="text-slate-200">Save to history</strong>{' '}
              above before uploading an image to keep a record.
            </p>
          ) : (
            <div className="divide-y divide-slate-800/80">
              {history.map((item) => (
                <div
                  key={item.id}
                  className="flex flex-col justify-between gap-3 py-3.5 sm:flex-row sm:items-center"
                >
                  <div className="flex items-center gap-3">
                    {item.image_url ? (
                      <img
                        src={item.image_url}
                        alt={item.filename || 'Saved analysis thumbnail'}
                        className="h-12 w-12 rounded-lg border border-slate-800 object-cover"
                      />
                    ) : (
                      <div className="flex h-12 w-12 items-center justify-center rounded-lg border border-slate-800 bg-slate-950 text-slate-500">
                        <FileImage className="h-5 w-5" />
                      </div>
                    )}
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-medium text-white">
                          {item.filename || `Analysis #${item.id}`}
                        </span>
                        <span
                          className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                            item.is_forged
                              ? 'bg-red-500/15 text-red-300'
                              : 'bg-emerald-500/15 text-emerald-300'
                          }`}
                        >
                          {!item.is_forged && <Check className="h-3 w-3" />}
                          {item.is_forged ? 'Forged' : 'Authentic'} ({item.confidence.toFixed(1)}%)
                        </span>
                      </div>
                      <p className="mt-0.5 text-xs text-slate-400">
                        {item.image_width}×{item.image_height} {item.image_format} • ELA{' '}
                        {item.ela_score.toFixed(1)} • Block {item.block_score.toFixed(1)} •{' '}
                        {new Date(item.created_at).toLocaleString()}
                      </p>
                    </div>
                  </div>

                  <button
                    type="button"
                    onClick={() => void handleDeleteHistory(item.id)}
                    aria-label={`Delete analysis ${item.id}`}
                    className="inline-flex items-center gap-1 self-start rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-400 transition-colors hover:border-red-500/40 hover:text-red-300 sm:self-auto"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    <span>Delete</span>
                  </button>
                </div>
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
}
