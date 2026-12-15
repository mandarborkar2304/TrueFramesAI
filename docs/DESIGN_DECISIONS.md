# Design Decisions & Rationale (ADRs)

### ADR-001: Migrating from TensorFlow Sequential CNN to PyTorch Tri-Stream `TrueFrameNet`
- **Context**: A single frozen ImageNet backbone learns semantic object features rather than forensic manipulation traces. In addition, PyTorch provides cleaner custom constrained layer mechanics (`BayarConv2d`), exact einsum-based 2D-DCT blocks, and native Python 3.15 wheel support.
- **Decision**: Built `TrueFrameNet` in PyTorch combining three specialized streams: (1) Semantic RGB (`ResNet50`/`EfficientNet-B0`), (2) Manipulation Noise (`SRMConv2d` + `BayarConv2d` + `CBAM`), and (3) Compression & Spectral Frequency (`DCTFrequencyExtractor` + `ELA` + `CBAM`), joined via `CrossModalGatedFusion` and an auxiliary spatial localization head.
- **Consequences**: Directly models prediction-error residuals, JPEG DCT spectral bands, and semantic context while providing interpretable modality gates and spatial tampering localization maps.

### ADR-002: Post-Hoc Temperature Scaling & Focal-BCE Supervision
- **Context**: Deep binary forgery classifiers trained on imbalanced datasets like CASIA tend to be overconfident or miscalibrated.
- **Decision**: Used `FocalBCEWithLogitsLoss` (with label smoothing `0.05`) paired with optional Dice+BCE spatial mask supervision (`HybridForensicLoss`), followed by post-hoc `TemperatureScaler` (`L-BFGS`) and `compute_ece` evaluation in `evaluate.py`.
- **Consequences**: Calibrated confidence probabilities and F1-optimal decision thresholds saved to `model_metadata.json`.

### ADR-003: Honest Forensic Mode vs. Untrained Weights
- **Decision**: When `trained_model.pt` is not deployed, `ForgeryDetector` executes deterministic signal forensics (`forensics_heuristic`) and reports `cnn_available: false` rather than running random uninitialized weights.

### ADR-004: Static GitHub Pages Fallback & HTTP 405 Handling
- **Context**: Static hosts like GitHub Pages return HTTP `405 Method Not Allowed` for `POST /api/analysis/` and `404` for `/api/health/`, which previously caused an unhandled failure in the browser demo.
- **Decision**: Added `healthError` short-circuiting and `isBackendUnavailableError` detection (`0`, `404`, `405`, `>=502`) in `src/api/client.ts` & `DetectorWorkspace.tsx`, routing static-host sessions to real client-side Canvas ELA & 8×8 block/noise forensics (`src/utils/browserForensics.ts`) plus 1-click authentic vs. spliced sample generation.
- **Consequences**: Zero failed `POST` requests on GitHub Pages and immediate interactive usability for evaluators.

### ADR-005: Minimal Research-First Light Interface
- **Decision**: Replaced dark neon gradients and marketing cards with a clean Google-Research-style light workspace (`#FFFFFF` / `#F8F9FA`, `#DADCE0` hairline borders, `#1A73E8` accent, tabular telemetry table) centered directly on the Analyzer and Architecture documentation.

### ADR-006: Privacy-First Stateless Execution & Fail-Closed Security
- **Decision**: Uploaded images are processed in memory and discarded by default (`persisted: false`), only stored inside `transaction.atomic()` when an authenticated user opts in via `save_to_history=true`. Production Django enforces `DJANGO_SECRET_KEY`, 10 MB upload caps, `MAX_IMAGE_PIXELS = 25_000_000`, and sanitized 500 error responses.
