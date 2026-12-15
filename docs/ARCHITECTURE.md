# System Architecture

TrueFrame AI is split into a **React + TypeScript SPA** (`src/`) and a **Django REST Framework + NumPy/Pillow/TensorFlow API** (`backend/`), connected in local development through Vite's `/api` and `/media` reverse proxy.

## High-Level Component Diagram

```mermaid
flowchart LR
    U["User Browser (React + Vite SPA)"] -->|"Multipart / JSON + CSRF Cookie"| V["Vite Dev Proxy (/api, /media)"]
    V -->|"HTTP"| D["Django REST Framework (detector.views)"]
    D --> S["Service Layer (detector.services)"]
    S -->|"Validated Bytes"| DET["ForgeryDetector Singleton (detector.ml.detector)"]
    DET --> FOR["Forensics Engine (detector.ml.forensics)"]
    DET -->|"Optional Trained Weights"| CNN["Dual-Stream CNN (detector.ml.architecture)"]
    S -->|"Opt-in Only (Authenticated)"| DB["SQLite / Media Storage"]
```

## Folder Structure

```text
TrueFramesAI/
├── docs/
│   ├── ARCHITECTURE.md          # System topology, request lifecycle, ML streams
│   ├── DESIGN_DECISIONS.md      # Architecture Decision Records (ADRs)
│   └── TESTING.md               # Test strategy & verification commands
├── backend/
│   ├── manage.py
│   ├── requirements.txt         # Core API + NumPy/Pillow forensic runtime
│   ├── requirements-ml.txt      # Optional TensorFlow/scikit-learn training stack
│   ├── forgery_detection/       # Django settings, root URLs, WSGI/ASGI
│   └── detector/
│       ├── models.py            # Analysis persistence model
│       ├── serializers.py       # User auth & Analysis serializers
│       ├── services.py          # Upload size validation & atomic persistence
│       ├── views.py             # Health, Auth, and AnalysisViewSet endpoints
│       ├── ml/
│       │   ├── forensics.py     # Multi-scale ELA, 8x8 BAG, Laplacian noise & CFA
│       │   ├── architecture.py  # Dual-Stream RGB + SRM/ELA CNN + SE attention
│       │   ├── detector.py      # Lazy singleton ForgeryDetector + 2x TTA
│       │   └── train.py         # Two-phase training + F1 threshold tuning
│       └── tests/
│           ├── test_api.py
│           └── test_forensics.py
└── src/
    ├── api/client.ts            # Typed fetch wrapper with CSRF & AbortSignal
    ├── hooks/                   # useAuth, useHealth
    ├── types/analysis.ts        # Shared TypeScript API contracts
    └── components/
        ├── auth/AuthModal.tsx
        ├── detector/{DetectorWorkspace.tsx, AnalysisReport.tsx}
        ├── layout/{Header.tsx, Footer.tsx}
        └── pages/{HomePage.tsx, AboutPage.tsx}
```

## Dual-Stream ML & Forensic Pipeline

```mermaid
flowchart TD
    IN["Validated RGB Image"] --> ELA["Multi-Scale ELA (Q90 & Q75)"]
    IN --> BAG["8x8 JPEG Macroblock Grid + Quadrant CV"]
    IN --> NOISE["4x4 Laplacian Noise Variance + CFA Correlation"]
    IN -->|"If trained_model.keras exists"| RGB_STREAM["Stream A: EfficientNetB0 / ResNet50V2"]
    IN -->|"5x5 SRM High-Pass Filters"| FOR_STREAM["Stream B: SRM + ELA Conv + SE Attention"]
    ELA --> FOR_STREAM
    RGB_STREAM --> FUSE["LayerNorm Fusion Head + 2x TTA + Temperature Scaling"]
    FOR_STREAM --> FUSE
    FUSE -->|"72% CNN + 28% Forensics"| VERDICT["Calibrated Verdict + Heatmap"]
    ELA -->|"When no weights deployed"| VERDICT
    BAG --> VERDICT
    NOISE --> VERDICT
```

## Request Lifecycle (`POST /api/analysis/`)

1. **Extraction & Size Cap** (`detector.services.extract_image_bytes`): Accepts either `multipart/form-data` (`image` file) or JSON Base64 URI, enforcing `MAX_UPLOAD_SIZE_BYTES` (default 10 MB) prior to decoding.
2. **Safety & Mode Normalization** (`detector.ml.forensics`): Enforces `Image.MAX_IMAGE_PIXELS = 25_000_000`, verifies image headers via `Image.verify()`, applies EXIF orientation, and converts `RGBA`/`LA`/`P`/`L` images safely to `RGB`.
3. **Forensic & Optional CNN Scoring** (`detector.ml.detector.ForgeryDetector.analyze_image`): Runs vectorized multi-scale ELA, 8×8 block boundary/quadrant dispersion, Laplacian noise variance, and CFA cross-channel correlation. If `trained_model.keras` is present, runs 2× Test-Time Augmentation (original + horizontal flip) and blends CNN probability (72%) with forensic score (28%).
4. **Stateless Privacy by Default**: Results and the PNG ELA heatmap (`data:image/png;base64,...`) are returned immediately without disk writes unless the user is authenticated and explicitly sends `save_to_history=true`.
