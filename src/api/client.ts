import type {
  AnalysisHistoryItem,
  AnalysisResponse,
  HealthStatus,
  User,
} from '../types/analysis';

const API_BASE = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '');

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

export function isBackendUnavailableError(err: unknown): boolean {
  return (
    err instanceof ApiError &&
    (err.status === 0 || err.status === 404 || err.status === 405 || err.status >= 502)
  );
}

function getCookie(name: string): string | null {
  const cookies = document.cookie ? document.cookie.split('; ') : [];
  for (const cookie of cookies) {
    const [key, ...rest] = cookie.split('=');
    if (key === name) {
      return decodeURIComponent(rest.join('='));
    }
  }
  return null;
}

async function ensureCsrfToken(): Promise<string> {
  let token = getCookie('csrftoken');
  if (!token) {
    const res = await fetch(`${API_BASE}/auth/csrf/`, { credentials: 'include' });
    if (!res.ok) {
      throw new ApiError('Backend API unavailable.', res.status);
    }
    token = getCookie('csrftoken');
  }
  return token || '';
}

function extractErrorMessage(payload: unknown, fallback: string): string {
  if (!payload || typeof payload !== 'object') return fallback;
  const record = payload as Record<string, unknown>;
  if (typeof record.error === 'string') return record.error;
  if (typeof record.detail === 'string') return record.detail;
  for (const val of Object.values(record)) {
    if (Array.isArray(val) && typeof val[0] === 'string') return val[0];
    if (typeof val === 'string') return val;
  }
  return fallback;
}

async function requestJson<T>(
  path: string,
  options: RequestInit = {},
  requiresCsrf = false,
): Promise<T> {
  const headers = new Headers(options.headers);
  if (requiresCsrf) {
    const csrf = await ensureCsrfToken();
    if (csrf) {
      headers.set('X-CSRFToken', csrf);
    }
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers,
      credentials: 'include',
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    throw new ApiError('Backend API unreachable.', 0);
  }

  const contentType = response.headers.get('content-type') || '';
  const data = contentType.includes('application/json') ? await response.json() : null;

  if (!response.ok) {
    throw new ApiError(
      extractErrorMessage(data, `Request failed with status ${response.status}.`),
      response.status,
    );
  }

  return data as T;
}

export function fetchHealth(): Promise<HealthStatus> {
  return requestJson<HealthStatus>('/health/');
}

export function fetchCurrentUser(): Promise<{ authenticated: boolean; user: User | null }> {
  return requestJson<{ authenticated: boolean; user: User | null }>('/auth/me/');
}

export function loginUser(email: string, password: string): Promise<{ user: User }> {
  return requestJson<{ user: User }>(
    '/auth/login/',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password }),
    },
    true,
  );
}

export function registerUser(email: string, password: string): Promise<{ user: User }> {
  return requestJson<{ user: User }>(
    '/auth/register/',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password }),
    },
    true,
  );
}

export function logoutUser(): Promise<{ detail: string }> {
  return requestJson<{ detail: string }>('/auth/logout/', { method: 'POST' }, true);
}

export function analyzeImageFile(
  file: File,
  options: { saveToHistory: boolean; signal?: AbortSignal },
): Promise<AnalysisResponse> {
  const formData = new FormData();
  formData.append('image', file);
  formData.append('save_to_history', options.saveToHistory ? 'true' : 'false');

  return requestJson<AnalysisResponse>(
    '/analysis/',
    {
      method: 'POST',
      body: formData,
      signal: options.signal,
    },
    true,
  );
}

export function fetchHistory(): Promise<AnalysisHistoryItem[]> {
  return requestJson<AnalysisHistoryItem[]>('/analysis/');
}

export function deleteHistoryItem(id: number): Promise<void> {
  return requestJson<void>(`/analysis/${id}/`, { method: 'DELETE' }, true);
}
