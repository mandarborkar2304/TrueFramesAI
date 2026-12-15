# Design Decisions & Rationale (ADRs)

### ADR-001: PyTorch Tri-Stream `TrueFrameNet` (`EfficientNet-B0` + `SRM/Bayar` + `DCT/ELA`)
- **Context**: A single frozen ImageNet backbone learns semantic object features rather than forensic tampering traces. In addition, we needed a compact model suitable for both server-side PyTorch inference and browser-side ONNX execution.
- **Decision**: Built `TrueFrameNet` combining `EfficientNet-B0` (Semantic RGB) with two specialized forensic streams: `SRMConv2d` + `BayarConv2d` (constrained prediction-error noise) and `DCTFrequencyExtractor` + `ELA` (8×8 spectral & compression energy), fused via `CrossModalGatedFusion` and supervised jointly with `HybridForensicLoss` (Focal-BCE + Dice/BCE spatial masks from CASIA v2.0).
- **Consequences**: Achieved **0.9061 validation ROC-AUC** and **0.9189 held-out test ROC-AUC** (`0.9365` PR-AUC, `0.8748` F1) on CASIA v2.0 with a `30.48 MB` ONNX footprint.

### ADR-002: Symmetric PyTorch -> ONNX Web Deployment
- **Context**: Static web hosts like GitHub Pages cannot execute Python/Django servers, which left the neural model `"Not Loaded"` in static previews and returned `HTTP 405` on `POST /api/analysis/`.
- **Decision**: Added `backend/detector/ml/export_onnx.py` to bake `TemperatureScaler` into a self-contained single-file ONNX model (`public/models/trueframenet.onnx`) and executed it in-browser with `onnxruntime-web/wasm` (`numThreads = 1` to avoid COOP/COEP header requirements on GitHub Pages) alongside 2× TTA.
- **Consequences**: Both the local Django server and the public GitHub Pages app run the exact same trained CASIA v2.0 neural network with spatial localization heatmaps and modality attention gates.

### ADR-003: Post-Hoc Temperature Scaling & Calibration
- **Decision**: Applied `TemperatureScaler` (`L-BFGS` on validation logits) and monitored Expected Calibration Error (`compute_ece`), achieving `0.0938` ECE on the 600-image held-out CASIA v2.0 test set.

### ADR-004: Explicit `model_path` Resolution in `ForgeryDetector`
- **Decision**: `ForgeryDetector._resolve_model_path` honors an explicitly supplied `model_path` without falling back to `DEFAULT_MODEL_PATH`, ensuring tests and callers targeting missing checkpoints deterministically enter `forensics_heuristic` mode rather than silently loading default weights.

### ADR-005: Two-Column Minimal Research Interface
- **Decision**: Structured `AnalysisReport` as a sticky two-column layout (Interactive Before/After `CompareSlider` on the left; Verdict + Expandable Forensic Result Rubric + Modality Attention Bar on the right) in a clean Google-Research-inspired light palette (`#FFFFFF` / `#F8F9FA`, `#DADCE0`, `#1A73E8`).
