# System Architecture

TrueFrame combines a minimal **React + TypeScript** forensic workbench (`src/`) with a **Django REST Framework + PyTorch** backend (`backend/`). When hosted statically without an API server (such as GitHub Pages), the frontend automatically executes client-side Canvas ELA and 8×8 block/noise forensics in the browser.

## System Topology

```mermaid
flowchart LR
    U["Browser UI (React + TypeScript)"] -->|"Backend Available: Multipart / CSRF"| V["Vite Proxy / Django REST API"]
    U -->|"Static Host / API Absent"| BF["Browser Canvas ELA & Block Forensics"]
    V --> S["Service Layer (detector.services)"]
    S --> DET["ForgeryDetector Singleton (detector.ml.detector)"]
    DET --> FOR["Signal Forensics (detector.ml.forensics)"]
    DET -->|"trained_model.pt present"| NET["PyTorch TrueFrameNet (detector.ml.architecture)"]
    S -->|"Opt-in Authenticated Only"| DB["SQLite + Media Storage"]
```

## PyTorch `TrueFrameNet` Tri-Stream Architecture

```mermaid
flowchart TD
    RGB["Input RGB (B, 3, H, W)"] --> S1["Stream 1: ResNet50 / EfficientNet-B0"]
    RGB --> SRM["SRMConv2d (9 Kernels + TLU)"]
    RGB --> BAYAR["BayarConv2d (Constrained 5x5)"]
    SRM --> S2["Stream 2: Noise Residual Encoder + CBAM"]
    BAYAR --> S2
    RGB --> DCT["DCTFrequencyExtractor (8x8 2D-DCT Bands)"]
    ELA["Multi-Scale ELA (Q90/Q75)"] --> S3["Stream 3: Frequency/Compression Encoder + CBAM"]
    DCT --> S3
    S1 --> FUSE["CrossModalGatedFusion (Softmax Modality Gates)"]
    S2 --> FUSE
    S3 --> FUSE
    S2 --> LOC["Spatial Localization Decoder (B, 1, H, W)"]
    S3 --> LOC
    FUSE --> CAL["Classifier + TemperatureScaler (L-BFGS)"]
```

## Module Map

- `backend/detector/ml/srm_layers.py` — `SRMConv2d`, `BayarConv2d`, `DCTFrequencyExtractor`
- `backend/detector/ml/attention.py` — `CBAM` (Channel + Spatial Attention), `CrossModalGatedFusion`
- `backend/detector/ml/architecture.py` — `TrueFrameNet` (tri-stream network + localization decoder + two-phase freeze/unfreeze)
- `backend/detector/ml/losses.py` — `FocalBCEWithLogitsLoss`, `HybridForensicLoss`, `TemperatureScaler`, `compute_ece`
- `backend/detector/ml/dataset.py` — `CASIAForensicsDataset` with paired masks and JPEG recompression augmentation
- `backend/detector/ml/evaluate.py` — ROC-AUC, PR-AUC, F1 threshold search, ECE, confusion matrix, 3-panel curves
- `backend/detector/ml/train.py` — Two-phase mixed-precision PyTorch trainer
- `backend/detector/ml/detector.py` — Lazy singleton `ForgeryDetector` with 2× TTA and `trained_model.pt` loading
- `backend/detector/ml/forensics.py` — Vectorized NumPy multi-scale ELA, 8×8 block dispersion, Laplacian noise, and CFA correlation
