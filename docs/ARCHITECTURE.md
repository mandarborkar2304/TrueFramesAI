# System Architecture

TrueFrame is an ML-centric digital image forensics project. Its core is **`TrueFrameNet`**, a tri-stream PyTorch neural architecture trained on CASIA v2.0 and deployed symmetrically across both the Django/PyTorch backend (`trained_model.pt`) and the static browser frontend (`trueframenet.onnx` via `onnxruntime-web`).

## Cross-Platform Inference Topology

```mermaid
flowchart LR
    U["Browser UI (Two-Column Inspector + Rubric)"] -->|"Backend Available"| API["Django REST API (detector.views)"]
    U -->|"Static Host (GitHub Pages)"| ONNX["ONNX Web Runtime (trueframenet.onnx + 2x TTA)"]
    U -->|"Static Host"| BF["Canvas Signal Forensics (ELA + 8x8 Block + Noise)"]
    API --> DET["ForgeryDetector (PyTorch trained_model.pt + 2x TTA)"]
    DET --> FOR["NumPy Signal Forensics (Q90/Q75 ELA + BAG + CFA)"]
```

## PyTorch `TrueFrameNet` Tri-Stream Architecture

```mermaid
flowchart TD
    RGB["Input RGB (B, 3, 224, 224)"] --> S1["Stream 1: EfficientNet-B0 / ResNet50"]
    RGB --> SRM["SRMConv2d (9 Kernels + TLU)"]
    RGB --> BAYAR["BayarConv2d (Constrained 5x5)"]
    SRM --> S2["Stream 2: Noise Residual Encoder + CBAM"]
    BAYAR --> S2
    RGB --> DCT["DCTFrequencyExtractor (8x8 2D-DCT Bands)"]
    ELA["JPEG Q90 ELA Map"] --> S3["Stream 3: Frequency/Compression Encoder + CBAM"]
    DCT --> S3
    S1 --> FUSE["CrossModalGatedFusion (Softmax Modality Gates)"]
    S2 --> FUSE
    S3 --> FUSE
    S2 --> LOC["Spatial Localization Decoder (B, 1, 224, 224)"]
    S3 --> LOC
    FUSE --> CAL["Classifier + TemperatureScaler (L-BFGS)"]
```

## Module Map

- `backend/detector/ml/srm_layers.py` — `SRMConv2d`, `BayarConv2d`, `DCTFrequencyExtractor`
- `backend/detector/ml/attention.py` — `CBAM` (Channel + Spatial Attention), `CrossModalGatedFusion`
- `backend/detector/ml/architecture.py` — `TrueFrameNet` (tri-stream network + localization decoder)
- `backend/detector/ml/losses.py` — `FocalBCEWithLogitsLoss`, `HybridForensicLoss`, `TemperatureScaler`, `compute_ece`
- `backend/detector/ml/dataset.py` — `CASIAForensicsDataset` with paired masks and JPEG recompression augmentation
- `backend/detector/ml/prepare_casia.py` — Streams balanced CASIA v2.0 (`Au/`, `Tp/`, `Gt/`) from HuggingFace
- `backend/detector/ml/evaluate.py` — ROC-AUC, PR-AUC, F1 threshold search, ECE, confusion matrix, 3-panel curves
- `backend/detector/ml/train.py` — Two-phase mixed-precision PyTorch trainer
- `backend/detector/ml/export_onnx.py` — Single-file ONNX exporter (`public/models/trueframenet.onnx`)
- `backend/detector/ml/detector.py` — Lazy singleton `ForgeryDetector` with 2× TTA and `trained_model.pt` loading
- `backend/detector/ml/forensics.py` — Vectorized NumPy multi-scale ELA, 8×8 block dispersion, Laplacian noise, and CFA correlation
- `src/utils/onnxInference.ts` — Browser `onnxruntime-web` 2× TTA runner + localization heatmap encoder
