# Design Decisions & Rationale (ADRs)

This document records the engineering choices made while hardening TrueFrame AI from a prototype into a production-ready architecture.

---

### ADR-001: Dual-Stream (RGB + SRM/ELA) Architecture over Single Frozen ResNet50V2
- **Context**: A naive frozen ImageNet `ResNet50V2` on raw RGB learns high-level semantic objects (cats, cars, faces) rather than low-level tampering artifacts (recompression mismatches, resampling noise, splice boundaries).
- **Decision**: Implemented `build_dual_stream_model` in `backend/detector/ml/architecture.py` pairing an `EfficientNetB0` (or `ResNet50V2`) semantic branch with a dedicated Forensic Residual branch combining **3 fixed 5×5 SRM (Steganalysis Rich Model) high-pass filters** and an **ELA residual input**, weighted by a **Squeeze-and-Excitation (SE)** channel-attention block.
- **Consequences**: Captures both semantic inconsistencies and pixel-level noise/compression anomalies. Two-phase training (`train.py`) warms up the fusion head first and then fine-tunes top backbone layers with `BatchNormalization` kept frozen, class-balanced weights, label smoothing (`0.05`), and F1-optimal threshold tuning exported to `model_metadata.json`.

### ADR-002: Honest Forensic Mode Instead of Untrained Random Weights
- **Context**: Previously, `ForgeryDetector.__init__` constructed a ResNet50V2 model with freshly initialized random `Dense` weights and ran inference on it without loading any trained checkpoint, yielding meaningless predictions.
- **Decision**: `ForgeryDetector` only activates CNN inference when a real checkpoint exists on disk (`FORGERY_MODEL_PATH`). When absent, it runs deterministic **Multi-Scale ELA + 8×8 Block Grid + Laplacian Noise + CFA Correlation** forensics and reports `analysis_mode: "forensics_heuristic"` and `cnn_available: false` transparently in both the API and UI.
- **Consequences**: Zero silent garbage predictions; the application works immediately out-of-the-box for signal-level forensics and upgrades seamlessly to `trained_cnn+forensics` once a model is trained.

### ADR-003: Vectorized NumPy Forensics & Core/ML Dependency Split
- **Context**: The original `perform_ela` used nested Python `getpixel`/`putpixel` loops (taking tens of seconds per photo) and crashed on `RGBA`/`L` images. Additionally, TensorFlow requires specific Python versions (3.10–3.12), whereas Django/NumPy/Pillow run across Python 3.10–3.15.
- **Decision**: Rewrote ELA, 8×8 block grid dispersion, Laplacian noise variance, and CFA correlation using vectorized NumPy operations (`backend/detector/ml/forensics.py`), normalized all images to `RGB` with EXIF transpose, and split dependencies into `backend/requirements.txt` (core API + forensics) and `backend/requirements-ml.txt` (optional TensorFlow training/DL inference).
- **Consequences**: Sub-second forensic processing per image, crash-free handling of PNG/WebP/grayscale inputs, and broad Python runtime compatibility.

### ADR-004: Lazy Thread-Safe Singleton Detector
- **Context**: Instantiating TensorFlow/Keras models at module import time (`views.py`) breaks or slows down Django management commands (`migrate`, `makemigrations`, `test`).
- **Decision**: Introduced `get_detector()` and `reset_detector()` in `backend/detector/ml/detector.py` protected by `threading.Lock`, plus a per-model `_predict_lock`.
- **Consequences**: Management commands start instantaneously, and inference calls remain safe under multi-threaded WSGI workers.

### ADR-005: Privacy-First Stateless Analysis with Opt-In History
- **Context**: The landing page promised images are *"never stored"*, while the backend unconditionally saved every uploaded image to `MEDIA_ROOT` and SQLite.
- **Decision**: `POST /api/analysis/` processes images strictly in memory by default (`persisted: false`) and only creates an `Analysis` record + media file inside `transaction.atomic()` when the user is authenticated **and** passes `save_to_history=true`. History `GET`/`DELETE` endpoints filter strictly by `user=request.user`.
- **Consequences**: Truthful privacy behavior by default, zero orphaned DB rows if media writes fail, and strict tenant isolation for saved reports.

### ADR-006: Session Auth + CSRF + Vite Reverse Proxy
- **Context**: Cross-origin cookie authentication fails in local development without matching origins and CSRF headers, and the original frontend simulated auth and ML results client-side.
- **Decision**: Configured Django `SessionAuthentication` with `/api/auth/csrf/`, `/api/auth/register/`, `/api/auth/login/`, `/api/auth/logout/`, and `/api/auth/me/`, proxied `/api` and `/media` in `vite.config.ts`, and built a typed `src/api/client.ts` with `AbortController` cancellation and CSRF header injection.
- **Consequences**: Same-origin cookie handling during dev (`localhost:5173`), real password validation via Django validators, and clean cancellation when clearing or replacing images mid-upload.

### ADR-007: Correct Confidence Semantics & Fail-Closed Production Settings
- **Context**: Returning `P(forged) * 100` for authentic images displayed e.g. `5% confidence` for an image predicted authentic. Meanwhile, `settings.py` used a static hardcoded fallback `SECRET_KEY` and broke on empty `CORS_ALLOWED_ORIGINS`.
- **Decision**: Confidence is computed as `P(forged)` when forged and `1 - P(forged)` when authentic (`[50%, 100%]`). `settings.py` raises `ImproperlyConfigured` if `DEBUG=False` without `DJANGO_SECRET_KEY`, uses `get_random_secret_key()` for local dev, caps uploads at 10 MB, and sanitizes unexpected 500 errors so tracebacks are never exposed to clients.
