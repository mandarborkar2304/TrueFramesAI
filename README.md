# TrueFrame

TrueFrame is an image forensics and manipulation detection research project powered by a **PyTorch Tri-Stream Neural Architecture (`TrueFrameNet`)**, **NumPy/Pillow signal-level forensics**, a **Django REST Framework** API, and a minimal **React + TypeScript** workbench.

## Architecture Highlights

- **Tri-Stream PyTorch Network (`backend/detector/ml/architecture.py`)**:
  - **Semantic Stream**: `ResNet50` / `EfficientNet-B0` (`torchvision`) with dual Global Avg + Max pooling and two-phase fine-tuning.
  - **Noise Residual Stream**: 9 fixed **SRM (`SRMConv2d`)** high-pass filters with TLU truncation + **Bayar Constrained Convolutions (`BayarConv2d`)** + **CBAM** channel-spatial attention.
  - **Frequency & Compression Stream**: Exact 8×8 **2D-DCT Spectral Extractor (`DCTFrequencyExtractor`)** + Multi-Scale **ELA** residual map + **CBAM**.
  - **Cross-Modal Gated Fusion & Spatial Localization**: Learned softmax modality gates, auxiliary pixel-level tampering localization heatmap, **2× Test-Time Augmentation (TTA)**, and post-hoc **Temperature Scaling** (`L-BFGS`).
- **Signal-Level Forensic Engine (`backend/detector/ml/forensics.py`)**:
  - Multi-scale JPEG (`Q=90` & `Q=75`) Error Level Analysis, 8×8 macroblock grid dispersion, 4×4 patch Laplacian noise variance, and RGB cross-channel CFA correlation.
- **Minimal Research Workbench**: Clean light interface with interactive Side-by-Side / ELA / Localization inspection, synthetic authentic vs. spliced sample generators, and seamless client-side Canvas ELA fallback on static hosts (GitHub Pages).

## Documentation

- [System Architecture](docs/ARCHITECTURE.md)
- [Design Decisions (ADRs)](docs/DESIGN_DECISIONS.md)
- [Testing & Verification Guide](docs/TESTING.md)

## Quick Start

### 1. Backend & PyTorch Suite

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-ml.txt
copy .env.example .env
python manage.py migrate
python manage.py test detector -v 2
python manage.py runserver
```

### 2. Train `TrueFrameNet` (CASIA Dataset)

```powershell
cd backend
python -m detector.ml.train --authentic-dir path\to\CASIA\Au --tampered-dir path\to\CASIA\Tp --backbone resnet50
```

### 3. Frontend

```powershell
npm ci
npm run dev
```
