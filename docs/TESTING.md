# Testing & Verification Guide

TrueFrame AI separates automated verification into **backend unit/API tests** (`backend/detector/tests/`) and **frontend static/build checks** (`tsc`, `eslint`, `vite build`).

## 1. Backend Test Suite

### Covered Scenarios
- **Forensics & ML Unit Tests** (`backend/detector/tests/test_forensics.py`):
  - `RGBA`, palette (`P`), and grayscale (`L`) image normalization to `RGB`.
  - Multi-scale ELA (`Q=90` & `Q=75`) metrics, PNG heatmap encoding, and tensor output shape.
  - 8×8 JPEG macroblock grid dispersion, 4×4 Laplacian noise variance, and CFA cross-channel correlation.
  - Fallback `forensics_heuristic` mode when no trained `.keras` checkpoint is present.
  - Dual-stream 2× TTA inference and score blending with a mocked Keras model.
  - Decompression / invalid-bytes rejection (`ValueError`).
- **API & Security Tests** (`backend/detector/tests/test_api.py`):
  - `/api/health/` readiness and `/api/auth/csrf/` cookie issuance.
  - Full `/api/auth/register/`, `/api/auth/login/`, `/api/auth/me/`, and `/api/auth/logout/` session lifecycle.
  - Stateless guest analysis (`persisted: false`, zero DB/media writes).
  - Rejection of oversized uploads (`MAX_UPLOAD_SIZE_BYTES`) and malformed Base64 payloads (`400 Bad Request`).
  - Authenticated persistence (`save_to_history=true`) and strict per-user isolation (`User B` cannot list or delete `User A`'s records).
  - Sanitized `500` responses ensuring internal exception strings/paths are not leaked.

### Running Backend Tests

```powershell
cd backend
.\.venv\Scripts\python.exe manage.py migrate
.\.venv\Scripts\python.exe manage.py test detector
```

## 2. Frontend Checks

```powershell
npm ci
npx tsc --noEmit
npm run lint
npm run build
```

## 3. Optional Deep Learning Architecture Verification

If you install `backend/requirements-ml.txt` in a Python 3.10–3.12 environment with TensorFlow:

```powershell
cd backend
python -c "from detector.ml.architecture import build_dual_stream_model; m = build_dual_stream_model(); m.summary()"
```
