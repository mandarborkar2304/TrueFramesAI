# TrueFrame AI

TrueFrame AI is an image forensics and forgery detection web application powered by a **React + TypeScript + Tailwind CSS** frontend and a **Django REST Framework + NumPy/Pillow/TensorFlow** backend.

## Key Capabilities

- **Multi-Signal Digital Forensics**:
  - **Multi-Scale Error Level Analysis (ELA)**: Vectorized NumPy Q90 & Q75 JPEG re-compression comparison with 4×4 spatial variance and amplified PNG heatmap generation.
  - **8×8 JPEG Block Grid & Noise Residuals**: Detects macroblock boundary discontinuities, quadrant grid dispersion, 4×4 Laplacian noise variance outliers, and RGB cross-channel (CFA) correlation drops.
- **Production Dual-Stream Deep Learning Architecture**:
  - Combines a pretrained `EfficientNetB0` / `ResNet50V2` RGB branch with a dedicated Forensic Residual stream (**5×5 SRM high-pass filters + ELA input + Squeeze-and-Excitation channel attention**), two-phase fine-tuning, F1-optimal threshold calibration, and 2× Test-Time Augmentation (TTA).
  - When no trained checkpoint is deployed, TrueFrame transparently operates in `forensics_heuristic` mode rather than using untrained random weights.
- **Privacy-First API**: Stateless in-memory analysis by default; signed-in users can opt in to save reports to isolated per-user history.

## Documentation

- [System Architecture](docs/ARCHITECTURE.md)
- [Design Decisions (ADRs)](docs/DESIGN_DECISIONS.md)
- [Testing & Verification Guide](docs/TESTING.md)

## Quick Start

### 1. Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python manage.py migrate
python manage.py test detector
python manage.py runserver
```

*(Optional DL Training — Python 3.10–3.12 recommended for TensorFlow)*:

```powershell
pip install -r requirements-ml.txt
python -m detector.ml.train --authentic-dir path\to\CASIA\Au --tampered-dir path\to\CASIA\Tp
```

### 2. Frontend

```powershell
npm install
npm run dev
```

Vite proxies `/api` and `/media` to `http://127.0.0.1:8000` (override with `VITE_API_TARGET`).
