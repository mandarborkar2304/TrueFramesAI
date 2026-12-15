# Testing & Verification Guide

## 1. Automated Backend & PyTorch Test Suite (`backend/detector/tests/`)

- **`test_pytorch_architecture.py`**:
  - `SRMConv2d` output shape & `[-3, 3]` TLU truncation bounds.
  - `BayarConv2d` constrained kernel invariant ($w_{0,0} = -1$, surrounding sum $= +1$).
  - `DCTFrequencyExtractor` 4-band 8×8 2D-DCT spectral output shape.
  - `CBAM` and `CrossModalGatedFusion` softmax gate normalization (`sum == 1.0`).
  - `TrueFrameNet` forward pass (`logits`, `localization_map`, `modality_gates`), `freeze_backbone()` / `unfreeze_backbone_top()`, `HybridForensicLoss`, `TemperatureScaler.fit()`, and `compute_ece()`.
  - End-to-end `ForgeryDetector` checkpoint save/load (`.pt` + `model_metadata.json`) and 2× TTA inference.
- **`test_forensics.py`**:
  - `RGBA`, `P`, and `L` image normalization to `RGB`.
  - Multi-scale ELA (`Q=90` & `Q=75`), 8×8 block grid, Laplacian noise, and CFA correlation.
  - Fallback `forensics_heuristic` mode and invalid-byte `ValueError` rejection.
- **`test_api.py`**:
  - `/api/health/`, `/api/auth/csrf/`, `/api/auth/register/`, `/api/auth/login/`, `/api/auth/me/`, `/api/auth/logout/`.
  - Stateless guest analysis (`persisted: false`), size/Base64 validation, per-user isolation, and 500 error sanitization.

### Run Backend Tests

```powershell
cd backend
.\.venv\Scripts\python.exe manage.py check
.\.venv\Scripts\python.exe manage.py makemigrations --check --dry-run
.\.venv\Scripts\python.exe manage.py test detector -v 2
```

## 2. CASIA v2.0 Held-Out Evaluation

Training (`800` train / `200` val from `casia2_data`, `--max-per-class 500`) and held-out evaluation on the remaining **600 untouched CASIA v2.0 images** (`300 Au` + `300 Tp`) achieved:
- **ROC-AUC**: `0.9189`
- **PR-AUC**: `0.9365`
- **F1**: `0.8748` (`Precision 0.9011`, `Recall 0.8500`)
- **ECE**: `0.0938`
- **Confusion Matrix**: `[[272, 28], [45, 255]]`

## 3. Frontend Checks

```powershell
npm ci
npx tsc --noEmit
npm run lint
npm run build
```
