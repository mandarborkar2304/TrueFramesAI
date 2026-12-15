# TrueFrame

TrueFrame is an **ML-first digital image forensics and manipulation detection system** centered on **`TrueFrameNet`**—a tri-stream PyTorch neural network trained and calibrated on the **CASIA v2.0** tampering dataset (Authentic, Splicing, and Copy-Move manipulations with pixel-level ground-truth masks).

The trained model runs natively on the Django/PyTorch backend (`backend/detector/trained_model.pt`) and is exported as a self-contained ONNX graph (`public/models/trueframenet.onnx`) so live browser deployments (GitHub Pages) execute the exact same 2× Test-Time Augmentation neural inference directly via WebAssembly.

## Measured CASIA v2.0 Benchmarks

Trained on balanced CASIA v2.0 (`800` train / `200` validation with ground-truth masks) and evaluated on **600 untouched held-out CASIA v2.0 test images** (`300` authentic, `300` tampered):

| Metric | Validation (`n=200`) | Held-Out Test (`n=600`) |
| --- | --- | --- |
| **ROC-AUC** | `0.9061` | **`0.9189`** |
| **PR-AUC** | `0.9062` | **`0.9365`** |
| **F1 Score** | `0.8416` | **`0.8748`** |
| **Precision / Recall** | `83.3% / 85.0%` | **`90.1% / 85.0%`** |
| **Calibrated ECE** | `0.1213` | **`0.0938`** |
| **Confusion Matrix** | `[[83, 17], [15, 85]]` | `[[272, 28], [45, 255]]` |

## Tri-Stream PyTorch Architecture (`backend/detector/ml/`)

1. **Stream 1 — Semantic RGB (`EfficientNet-B0` / `ResNet50`)**: Dual Global Avg + Max pooling with two-phase fine-tuning (frozen warmup -> top-stage fine-tuning with frozen BatchNorm).
2. **Stream 2 — Manipulation Noise Residuals (`SRMConv2d` + `BayarConv2d` + `CBAM`)**: 9 fixed Steganalysis Rich Model high-pass filters with TLU truncation paired with Bayar constrained prediction-error kernels ($w_{0,0}=-1$, $\sum_{i,j\neq(0,0)} w_{i,j}=1$).
3. **Stream 3 — Compression & Spectral Frequency (`DCTFrequencyExtractor` + Multi-Scale ELA + `CBAM`)**: Orthonormal 8×8 2D-DCT energy bands (DC, low, mid, high) combined with JPEG Q90/Q75 Error Level Analysis residuals.
4. **Fusion, Calibration & Localization**: `CrossModalGatedFusion` (softmax modality reliability gates), auxiliary spatial tampering localization decoder, `HybridForensicLoss` (Focal-BCE + Dice/BCE), and post-hoc `TemperatureScaler` (`L-BFGS`).

## Documentation

- [System Architecture](docs/ARCHITECTURE.md)
- [Design Decisions (ADRs)](docs/DESIGN_DECISIONS.md)
- [Testing & Verification Guide](docs/TESTING.md)

## Quick Start

### 1. Backend & PyTorch Training / Testing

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

**Prepare CASIA v2.0, Train, and Export ONNX**:

```powershell
cd backend
python -m detector.ml.prepare_casia --out-dir ..\casia2_data --max-per-class 800
python -m detector.ml.train --authentic-dir ..\casia2_data\Au --tampered-dir ..\casia2_data\Tp --masks-dir ..\casia2_data\Gt --backbone efficientnet_b0
python -m detector.ml.export_onnx --checkpoint detector\trained_model.pt --output ..\public\models\trueframenet.onnx
```

### 2. Frontend Workbench

```powershell
npm ci
npm run dev
```
