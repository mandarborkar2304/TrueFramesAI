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
    <div className="mx-auto max-w-5xl px-4 py-10 sm:px-6">
      <div className="mb-8 flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div className="max-w-2xl">
          <h1 className="text-2xl font-medium tracking-tight text-[#202124] sm:text-3xl">
            Image Manipulation & Residual Forensics
          </h1>
          <p className="mt-2 text-sm leading-relaxed text-[#5f6368]">
            Inspect multi-scale Error Level Analysis, 8×8 JPEG block grid consistency, and local
            noise residuals—paired with Tri-Stream PyTorch inference when trained weights are loaded.
          </p>
        </div>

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
      </div>

      {/* Minimal Upload Zone */}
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
        className={`rounded-lg border border-dashed p-8 text-center transition-colors ${
          isDragging ? 'border-[#1a73e8] bg-[#e8f0fe]/40' : 'border-[#dadce0] bg-[#f8f9fa]'
        }`}
      >
        {previewUrl ? (
          <div className="space-y-4">
            <img
              src={previewUrl}
              alt={selectedFileName || 'Preview'}
              className="mx-auto max-h-60 rounded border border-[#e8eaed] bg-white object-contain"
            />
            <div className="flex flex-wrap items-center justify-center gap-3 text-xs">
              <span className="font-mono text-[#3c4043]">{selectedFileName}</span>
              <button
                type="button"
                onClick={clearSelection}
                className="rounded border border-[#dadce0] bg-white px-3 py-1 font-medium text-[#3c4043] hover:bg-[#f1f3f4]"
              >
                {isAnalyzing ? 'Cancel' : 'Reset'}
              </button>
            </div>
          </div>
        ) : (
          <div className="space-y-4 py-2">
            <p className="text-sm text-[#3c4043]">
              Drag and drop an image file here, or select from disk
            </p>
            <div className="flex flex-wrap items-center justify-center gap-2.5">
              <label
                htmlFor="forensic-file-input"
                className="cursor-pointer rounded bg-[#1a73e8] px-4 py-2 text-xs font-medium text-white hover:bg-[#1557b0]"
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
                className="rounded border border-[#dadce0] bg-white px-3.5 py-2 text-xs font-medium text-[#3c4043] hover:bg-[#f1f3f4]"
              >
                Sample: Authentic
              </button>
              <button
                type="button"
                onClick={() => void runSample('spliced')}
                className="rounded border border-[#dadce0] bg-white px-3.5 py-2 text-xs font-medium text-[#3c4043] hover:bg-[#f1f3f4]"
              >
                Sample: Spliced
              </button>
            </div>
            <p className="text-[11px] text-[#5f6368]">
              JPEG, PNG, WebP, BMP, TIFF · Up to {Math.round(maxBytes / (1024 * 1024))} MB ·
              Processed statelessly
            </p>
          </div>
        )}
      </div>

      {error && (
        <div
          role="alert"
          className="mt-5 rounded border border-[#f6aea9] bg-[#fce8e6] px-4 py-3 text-xs text-[#c5221f]"
        >
          {error}
        </div>
      )}

      {isAnalyzing && (
        <div className="mt-5 rounded-lg border border-[#dadce0] bg-white px-5 py-4 text-xs text-[#5f6368]">
          Computing multi-scale ELA residuals and block-grid statistics...
        </div>
      )}

      {result && !isAnalyzing && previewUrl && (
        <div className="mt-6">
          <AnalysisReport result={result} previewUrl={previewUrl} />
        </div>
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
