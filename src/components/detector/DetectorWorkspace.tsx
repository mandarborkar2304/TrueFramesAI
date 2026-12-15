import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  analyzeImageFile,
  deleteHistoryItem,
  fetchHistory,
  isBackendUnavailableError,
} from '../../api/client';
import type { AnalysisHistoryItem, AnalysisResponse, HealthStatus, User } from '../../types/analysis';
import { analyzeImageInBrowser, createSyntheticSampleFile } from '../../utils/browserForensics';
import { AnalysisReport } from './AnalysisReport';

type DetectorWorkspaceProps = {
  user: User | null;
  health: HealthStatus | null;
  healthError: boolean;
};

const DEFAULT_MAX_BYTES = 10 * 1024 * 1024;

export function DetectorWorkspace({ user, health, healthError }: DetectorWorkspaceProps) {
  const [isDragging, setIsDragging] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [selectedFileName, setSelectedFileName] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saveToHistory, setSaveToHistory] = useState(false);
  const [history, setHistory] = useState<AnalysisHistoryItem[]>([]);

  const abortRef = useRef<AbortController | null>(null);
  const previewRef = useRef<string | null>(null);
  const maxBytes = health?.max_upload_bytes ?? DEFAULT_MAX_BYTES;

  const loadHistory = useCallback(async () => {
    if (!user || healthError) {
      setHistory([]);
      return;
    }
    try {
      setHistory(await fetchHistory());
    } catch {
      // Ignore if backend unavailable
    }
  }, [user, healthError]);

  useEffect(() => {
    void loadHistory();
  }, [loadHistory]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      if (previewRef.current) URL.revokeObjectURL(previewRef.current);
    };
  }, []);

  const clearSelection = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    if (previewRef.current) {
      URL.revokeObjectURL(previewRef.current);
      previewRef.current = null;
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
        setError('Unsupported file type. Choose a JPEG, PNG, WebP, BMP, or TIFF image.');
        return;
      }
      if (file.size > maxBytes) {
        setError(`File exceeds ${Math.round(maxBytes / (1024 * 1024))} MB upload limit.`);
        return;
      }

      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      if (previewRef.current) URL.revokeObjectURL(previewRef.current);
      const url = URL.createObjectURL(file);
      previewRef.current = url;

      setPreviewUrl(url);
      setSelectedFileName(file.name);
      setResult(null);
      setError(null);
      setIsAnalyzing(true);

      try {
        if (healthError) {
          const localRes = await analyzeImageInBrowser(file);
          if (!controller.signal.aborted) setResult(localRes);
          return;
        }

        const apiRes = await analyzeImageFile(file, {
          saveToHistory: Boolean(user && saveToHistory),
          signal: controller.signal,
        });
        setResult(apiRes);
        if (apiRes.persisted) void loadHistory();
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        if (isBackendUnavailableError(err)) {
          try {
            const localRes = await analyzeImageInBrowser(file);
            if (!controller.signal.aborted) setResult(localRes);
          } catch (fallbackErr) {
            setError(fallbackErr instanceof Error ? fallbackErr.message : 'Browser analysis failed.');
          }
          return;
        }
        setError(err instanceof Error ? err.message : 'Analysis failed.');
      } finally {
        if (abortRef.current === controller) setIsAnalyzing(false);
      }
    },
    [healthError, loadHistory, maxBytes, saveToHistory, user],
  );

  const runSample = async (kind: 'authentic' | 'spliced') => {
    try {
      const sample = await createSyntheticSampleFile(kind);
      void processFile(sample);
    } catch {
      setError('Could not generate synthetic sample.');
    }
  };

  return (
    <div className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
      <div className="mb-6 flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div className="max-w-2xl">
          <h1 className="text-2xl font-medium tracking-tight text-[#202124] sm:text-3xl">
            Image Manipulation & Residual Forensics
          </h1>
          <p className="mt-1.5 text-sm leading-relaxed text-[#5f6368]">
            Tri-stream PyTorch analysis (RGB + SRM/Bayar noise + 8×8 DCT/ELA) paired with
            interactive residual inspection.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {!healthError && user && (
            <label className="flex cursor-pointer items-center gap-2 text-xs text-[#3c4043]">
              <input
                type="checkbox"
                checked={saveToHistory}
                onChange={(e) => setSaveToHistory(e.target.checked)}
                className="h-4 w-4 rounded border-[#dadce0] text-[#1a73e8]"
              />
              <span>Save to history</span>
            </label>
          )}

          {previewUrl && (
            <div className="flex items-center gap-2 text-xs">
              <span className="max-w-[180px] truncate font-mono text-[#5f6368]">
                {selectedFileName}
              </span>
              <button
                type="button"
                onClick={clearSelection}
                className="rounded border border-[#dadce0] bg-white px-3 py-1.5 font-medium text-[#3c4043] transition-colors hover:bg-[#f1f3f4]"
              >
                {isAnalyzing ? 'Cancel' : 'New image'}
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Dropzone shown cleanly when no image is active */}
      {!previewUrl && (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={(e) => {
            e.preventDefault();
            setIsDragging(false);
          }}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragging(false);
            const f = e.dataTransfer.files[0];
            if (f) void processFile(f);
          }}
          className={`rounded-lg border border-dashed p-10 text-center transition-all duration-200 ${
            isDragging
              ? 'scale-[1.01] border-[#1a73e8] bg-[#e8f0fe]/40'
              : 'border-[#dadce0] bg-[#f8f9fa] hover:border-[#bdc1c6]'
          }`}
        >
          <div className="space-y-4">
            <p className="text-sm text-[#3c4043]">
              Drag and drop an image file here, or select from disk
            </p>
            <div className="flex flex-wrap items-center justify-center gap-2.5">
              <label
                htmlFor="forensic-file-input"
                className="cursor-pointer rounded bg-[#1a73e8] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-[#1557b0]"
              >
                Select image
                <input
                  id="forensic-file-input"
                  type="file"
                  accept="image/*"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    e.target.value = '';
                    if (f) void processFile(f);
                  }}
                  className="sr-only"
                />
              </label>
              <button
                type="button"
                onClick={() => void runSample('authentic')}
                className="rounded border border-[#dadce0] bg-white px-3.5 py-2 text-xs font-medium text-[#3c4043] transition-colors hover:bg-[#f1f3f4]"
              >
                Sample: Authentic
              </button>
              <button
                type="button"
                onClick={() => void runSample('spliced')}
                className="rounded border border-[#dadce0] bg-white px-3.5 py-2 text-xs font-medium text-[#3c4043] transition-colors hover:bg-[#f1f3f4]"
              >
                Sample: Spliced
              </button>
            </div>
            <p className="text-[11px] text-[#5f6368]">
              JPEG, PNG, WebP, BMP, TIFF · Up to {Math.round(maxBytes / (1024 * 1024))} MB ·
              Stateless execution
            </p>
          </div>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="mt-4 rounded border border-[#f6aea9] bg-[#fce8e6] px-4 py-3 text-xs text-[#c5221f]"
        >
          {error}
        </div>
      )}

      {isAnalyzing && previewUrl && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="overflow-hidden rounded-lg border border-[#dadce0] bg-[#f8f9fa] p-4 lg:col-span-6">
            <img
              src={previewUrl}
              alt={selectedFileName || 'Analyzing'}
              className="mx-auto h-72 object-contain opacity-80 transition-opacity"
            />
          </div>
          <div className="rounded-lg border border-[#dadce0] bg-white p-5 lg:col-span-6">
            <div className="text-sm font-medium text-[#202124]">Running Forensic Pipeline...</div>
            <p className="mt-1 text-xs text-[#5f6368]">
              Extracting multi-scale ELA residuals, 8×8 macroblock dispersion, and neural TTA inference.
            </p>
            <div className="mt-4 space-y-2.5">
              {[
                'Multi-scale JPEG ELA (Q90 / Q75)',
                '8×8 Block Grid & Laplacian Noise',
                'TrueFrameNet 2× TTA Inference',
              ].map((step) => (
                <div key={step} className="space-y-1">
                  <div className="text-xs text-[#5f6368]">{step}</div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#e8eaed]">
                    <div className="h-full w-2/3 animate-pulse rounded-full bg-[#1a73e8]" />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {result && !isAnalyzing && previewUrl && (
        <AnalysisReport result={result} previewUrl={previewUrl} />
      )}

      {!healthError && user && history.length > 0 && (
        <section className="mt-10 rounded-lg border border-[#dadce0] bg-white">
          <div className="border-b border-[#e8eaed] bg-[#f8f9fa] px-5 py-3 text-xs font-medium uppercase tracking-wider text-[#5f6368]">
            Saved Analyses
          </div>
          <div className="divide-y divide-[#e8eaed]">
            {history.map((item) => (
              <div key={item.id} className="flex items-center justify-between px-5 py-3 text-xs">
                <div>
                  <span className="font-medium text-[#202124]">
                    {item.filename || `Analysis #${item.id}`}
                  </span>
                  <span className="ml-2 font-mono text-[#5f6368]">
                    {item.is_forged ? 'Forged' : 'Authentic'} ({item.confidence.toFixed(1)}%)
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() =>
                    void deleteHistoryItem(item.id).then(() =>
                      setHistory((p) => p.filter((x) => x.id !== item.id)),
                    )
                  }
                  className="text-[#5f6368] hover:text-[#c5221f]"
                >
                  Delete
                </button>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
