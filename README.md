# TrueFrame — Tri-Stream PyTorch Image Forensics

**Live Interactive Demo:** https://mandarborkar2304.github.io/TrueFramesAI/

TrueFrame is an **ML-first digital image forensics and manipulation detection system** built around **`TrueFrameNet`**—a tri-stream PyTorch neural network trained and calibrated on the **CASIA v2.0** dataset (Authentic, Splicing, and Copy-Move manipulations with pixel-level ground-truth masks).

The trained model executes natively on the Django/PyTorch backend ([`backend/detector/trained_model.pt`](backend/detector/trained_model.pt)) and is exported to a self-contained ONNX graph ([`public/models/trueframenet.onnx`](public/models/trueframenet.onnx)) so the static GitHub Pages frontend runs the exact same **2× Test-Time Augmentation (TTA)** neural inference and spatial tampering localization directly in the browser via `onnxruntime-web`.

---

## CASIA v2.0 Benchmarks

Trained on balanced CASIA v2.0 (`800` train / `200` validation images with pixel ground-truth masks) and evaluated on **600 untouched held-out CASIA v2.0 test images** (`300` authentic, `300` tampered):

| Metric | Validation (`n=200`) | Held-Out Test (`n=600`) |
| --- | --- | --- |
| **ROC-AUC** | `0.9061` | **`0.9189`** |
| **PR-AUC** | `0.9062` | **`0.9365`** |
| **F1 Score** | `0.8416` | **`0.8748`** |
| **Precision / Recall** | `83.3% / 85.0%` | **`90.1% / 85.0%`** |
| **Calibrated ECE** | `0.1213` | **`0.0938`** |
| **Confusion Matrix** | `[[83, 17], [15, 85]]` | `[[272, 28], [45, 255]]` |

![CASIA v2.0 Validation ROC, PR, and Reliability Calibration Curves](backend/detector/evaluation_curves.png)

---

## Tri-Stream PyTorch Architecture (`backend/detector/ml/`)

1. **Stream 1 — Semantic RGB (`architecture.py`)**: `EfficientNet-B0` (or `ResNet50`) backbone with dual Global Average + Global Max pooling, trained in two phases (frozen backbone warmup followed by top-stage fine-tuning with frozen BatchNorm).
2. **Stream 2 — Manipulation Noise Residuals (`srm_layers.py`, `attention.py`)**: 9 fixed Steganalysis Rich Model (`SRMConv2d`) high-pass kernels with TLU truncation (`[-3, 3]`) paired with Bayar constrained convolutions (`BayarConv2d`, enforcing $w_{0,0}=-1$ and $\sum_{(i,j)\neq(0,0)} w_{i,j}=1$) and `CBAM` channel-spatial attention.
3. **Stream 3 — Compression & Spectral Frequency (`srm_layers.py`, `forensics.py`)**: Orthonormal 8×8 2D-DCT spectral bands (`DCTFrequencyExtractor`: DC, low, mid, high log-energy) fused with multi-scale JPEG Error Level Analysis (`Q=90` / `Q=75`) and `CBAM`.
4. **Fusion, Localization & Calibration (`attention.py`, `losses.py`)**: `CrossModalGatedFusion` (softmax modality reliability gates), auxiliary spatial localization decoder, `HybridForensicLoss` (`FocalBCEWithLogitsLoss` + Dice/BCE mask supervision), and post-hoc `TemperatureScaler` (`L-BFGS`).
5. **Signal-Level Forensics (`forensics.py`)**: Vectorized NumPy multi-scale ELA, 8×8 macroblock grid boundary dispersion, 4×4 patch Laplacian noise variance, and RGB cross-channel CFA correlation. When no `.pt` weights are present, `ForgeryDetector` operates transparently in `forensics_heuristic` mode.

---

## Repository Structure

```text
TrueFramesAI/
├── .github/workflows/deploy.yml       # CI (Django + PyTorch tests, tsc, lint) & GitHub Pages deploy
├── docs/
│   ├── ARCHITECTURE.md                # System topology, Tri-Stream data flow, module map
│   ├── DESIGN_DECISIONS.md            # Architecture Decision Records (ADRs)
│   └── TESTING.md                     # Unit, API, and PyTorch verification guide
├── backend/
│   ├── manage.py
│   ├── .env.example
│   ├── requirements.txt               # Core API + NumPy/Pillow signal forensics
│   ├── requirements-ml.txt            # PyTorch, torchvision, ONNX export, scikit-learn
│   ├── forgery_detection/             # Django settings, root URLs, WSGI/ASGI
│   └── detector/
│       ├── trained_model.pt           # Trained CASIA v2.0 PyTorch checkpoint
│       ├── model_metadata.json        # Calibrated threshold, temperature, metrics
│       ├── evaluation_curves.png      # ROC, PR, and reliability calibration plots
│       ├── models.py / serializers.py / services.py / views.py / urls.py
│       ├── ml/                        # PyTorch TrueFrameNet, SRM/Bayar/DCT, train, export_onnx
│       └── tests/                     # test_api.py, test_forensics.py, test_pytorch_architecture.py
├── public/models/
│   ├── trueframenet.onnx              # Self-contained ONNX export for browser inference
│   └── model_metadata.json
├── scripts/copy-ort-wasm.mjs          # Copies onnxruntime-web WASM assets for dev/build
└── src/
    ├── api/client.ts                  # Typed Django REST client (CSRF + AbortSignal)
    ├── hooks/                         # useAuth, useHealth
    ├── types/analysis.ts              # Shared TypeScript API contracts
    ├── utils/                         # onnxInference.ts (ONNX Web 2x TTA), browserForensics.ts
    └── components/                    # Two-column interactive UI (CompareSlider, AnalysisReport, etc.)
```

---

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

### 2. Reproduce CASIA v2.0 Training & ONNX Export

```powershell
cd backend
python -m detector.ml.prepare_casia --out-dir ..\..\casia2_data --max-per-class 800
python -m detector.ml.train --authentic-dir ..\..\casia2_data\Au --tampered-dir ..\..\casia2_data\Tp --masks-dir ..\..\casia2_data\Gt --backbone efficientnet_b0 --max-per-class 500 --warmup-epochs 2 --finetune-epochs 3
python -m detector.ml.export_onnx --checkpoint detector\trained_model.pt --metadata detector\model_metadata.json --output ..\public\models\trueframenet.onnx
```

### 3. Frontend Workbench

```powershell
npm ci
npm run dev
```

Vite proxies `/api` and `/media` to `http://127.0.0.1:8000` (override via `VITE_API_TARGET`). If the Django backend is offline (such as on GitHub Pages), the frontend automatically runs `trueframenet.onnx` + Canvas signal forensics in the browser.

## Documentation

- [System Architecture](docs/ARCHITECTURE.md)
- [Design Decisions (ADRs)](docs/DESIGN_DECISIONS.md)
- [Testing & Verification Guide](docs/TESTING.md)
