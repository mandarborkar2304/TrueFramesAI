import io
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from .forensics import (
    compute_block_and_noise_forensics,
    normalize_rgb_image,
    perform_multi_scale_ela,
)

logger = logging.getLogger(__name__)

ML_DIR = Path(__file__).resolve().parent
DETECTOR_DIR = ML_DIR.parent
DEFAULT_MODEL_PATH = DETECTOR_DIR / 'trained_model.keras'
LEGACY_MODEL_PATH = DETECTOR_DIR / 'trained_model.h5'
DEFAULT_METADATA_PATH = DETECTOR_DIR / 'model_metadata.json'

_detector_lock = threading.Lock()
_detector_instance: 'ForgeryDetector | None' = None


def get_detector() -> 'ForgeryDetector':
    """Return a lazily initialized singleton ForgeryDetector instance."""
    global _detector_instance
    if _detector_instance is None:
        with _detector_lock:
            if _detector_instance is None:
                model_path: str | Path | None = None
                try:
                    from django.conf import settings

                    if getattr(settings, 'configured', False):
                        model_path = getattr(settings, 'FORGERY_MODEL_PATH', None)
                except Exception:
                    model_path = os.getenv('FORGERY_MODEL_PATH')
                _detector_instance = ForgeryDetector(model_path=model_path)
    return _detector_instance


def reset_detector() -> None:
    """Reset the singleton instance (primarily for isolated test runs)."""
    global _detector_instance
    with _detector_lock:
        _detector_instance = None


class ForgeryDetector:
    """
    Production hybrid image forgery detector.

    Combines signal-level forensics (Multi-Scale ELA, 8x8 JPEG block artifact grid,
    Laplacian noise residuals, and CFA cross-channel correlation) with an optional
    trained Dual-Stream (RGB + SRM/ELA) deep neural network using Test-Time Augmentation.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
        load_model: bool = True,
    ):
        self.image_size = (224, 224)
        self.model = None
        self.has_trained_model = False
        self.is_dual_stream = False
        self.decision_threshold = 0.5
        self.temperature = 1.0
        self.model_version = 'forensics-v2'
        self._predict_lock = threading.Lock()

        self.model_path = self._resolve_model_path(model_path)
        self.metadata_path = Path(metadata_path) if metadata_path else self._resolve_metadata_path()
        self._load_metadata()

        if load_model and self.model_path is not None and self.model_path.exists():
            self._load_saved_model(self.model_path)

    @staticmethod
    def _resolve_model_path(model_path: str | Path | None) -> Path | None:
        if model_path:
            candidate = Path(model_path)
            if candidate.exists():
                return candidate
        if DEFAULT_MODEL_PATH.exists():
            return DEFAULT_MODEL_PATH
        if LEGACY_MODEL_PATH.exists():
            return LEGACY_MODEL_PATH
        return Path(model_path) if model_path else DEFAULT_MODEL_PATH

    def _resolve_metadata_path(self) -> Path:
        if self.model_path is not None:
            sibling = self.model_path.with_name('model_metadata.json')
            if sibling.exists():
                return sibling
        return DEFAULT_METADATA_PATH

    def _load_metadata(self) -> None:
        if not self.metadata_path.exists():
            return
        try:
            data = json.loads(self.metadata_path.read_text(encoding='utf-8'))
            self.decision_threshold = float(data.get('optimal_threshold', 0.5))
            self.temperature = max(0.25, float(data.get('temperature', 1.0)))
            self.is_dual_stream = bool(data.get('dual_stream', False))
            self.model_version = str(data.get('model_version', 'dual-stream-v1'))
            size = data.get('input_size')
            if isinstance(size, list) and len(size) == 2:
                self.image_size = (int(size[0]), int(size[1]))
        except Exception as exc:
            logger.warning('Failed to parse model metadata at %s: %s', self.metadata_path, exc)

    def _load_saved_model(self, path: Path) -> None:
        try:
            import tensorflow as tf
            # Ensure custom serializable layers (SRMFilterLayer, SqueezeExciteBlock) are registered.
            from . import architecture as _arch  # noqa: F401

            self.model = tf.keras.models.load_model(str(path))
            self.has_trained_model = True
            self.is_dual_stream = isinstance(self.model.inputs, list) and len(self.model.inputs) == 2
            logger.info(
                'Loaded trained %s model from %s',
                'dual-stream' if self.is_dual_stream else 'single-stream',
                path,
            )
        except Exception as exc:
            logger.warning('Could not load trained model at %s: %s', path, exc)
            self.model = None
            self.has_trained_model = False

    def _predict_cnn_tta(self, rgb_image: Image.Image, ela_array: np.ndarray | None) -> float | None:
        """Run 2x Test-Time Augmentation (original + horizontal flip) with optional temperature scaling."""
        if not self.has_trained_model or self.model is None:
            return None

        resized_rgb = rgb_image.resize(self.image_size, Image.Resampling.BILINEAR)
        rgb_norm = np.asarray(resized_rgb, dtype=np.float32) / 255.0
        rgb_batch = np.stack([rgb_norm, np.fliplr(rgb_norm)], axis=0)

        with self._predict_lock:
            if self.is_dual_stream and ela_array is not None:
                ela_img = Image.fromarray((np.clip(ela_array, 0.0, 1.0) * 255.0).astype(np.uint8))
                ela_resized = np.asarray(
                    ela_img.resize(self.image_size, Image.Resampling.BILINEAR),
                    dtype=np.float32,
                ) / 255.0
                ela_batch = np.stack([ela_resized, np.fliplr(ela_resized)], axis=0)
                preds = self.model.predict([rgb_batch, ela_batch], verbose=0).ravel()
            else:
                # Legacy single-stream ResNetV2 preprocessing compatibility
                import tensorflow as tf

                resnet_batch = tf.keras.applications.resnet_v2.preprocess_input(rgb_batch * 255.0)
                preds = self.model.predict(resnet_batch, verbose=0).ravel()

        raw_prob = float(np.clip(np.mean(preds), 1e-6, 1.0 - 1e-6))
        if abs(self.temperature - 1.0) > 1e-3:
            logit = float(np.log(raw_prob / (1.0 - raw_prob)))
            raw_prob = float(1.0 / (1.0 + np.exp(-logit / self.temperature)))
        return raw_prob

    def analyze_image(self, image_data: bytes) -> dict[str, Any]:
        """Validate image bytes and return full forensic + optional CNN diagnostic report."""
        try:
            with Image.open(io.BytesIO(image_data)) as probe:
                probe.verify()
            raw_image = Image.open(io.BytesIO(image_data))
            raw_image.load()
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
            raise ValueError(f'Invalid or unsupported image file: {exc}') from exc

        orig_format = (raw_image.format or 'UNKNOWN').upper()
        rgb_image = normalize_rgb_image(raw_image)
        width, height = rgb_image.size

        ela = perform_multi_scale_ela(
            rgb_image,
            return_tensor_map=self.has_trained_model and self.is_dual_stream,
        )
        ela_tensor = ela.pop('ela_array', None)
        block_noise = compute_block_and_noise_forensics(rgb_image)
        cnn_prob = self._predict_cnn_tta(rgb_image, ela_tensor)

        forensic_prob = float(
            np.clip(
                (0.45 * (ela['score'] / 100.0))
                + (0.22 * (block_noise['block_score'] / 100.0))
                + (0.23 * (block_noise['noise_score'] / 100.0))
                + (0.10 * (block_noise['cfa_score'] / 100.0)),
                0.01,
                0.99,
            )
        )

        if cnn_prob is not None:
            combined_prob = float(np.clip(0.72 * cnn_prob + 0.28 * forensic_prob, 0.01, 0.99))
            threshold = self.decision_threshold
            analysis_mode = 'trained_cnn+forensics'
        else:
            combined_prob = forensic_prob
            threshold = 0.5
            analysis_mode = 'forensics_heuristic'

        is_forged = bool(combined_prob >= threshold)
        confidence = float((combined_prob if is_forged else (1.0 - combined_prob)) * 100.0)

        findings: list[str] = []
        if ela['score'] >= 60:
            findings.append('Elevated localized JPEG error-level variance detected across regions.')
        elif ela['score'] >= 35:
            findings.append('Moderate multi-scale compression error differences observed.')
        else:
            findings.append('Multi-scale JPEG error levels appear spatially uniform.')

        if block_noise['block_score'] >= 45:
            findings.append('Strong 8x8 JPEG macroblock grid discontinuities detected.')
        if block_noise['suspicious_regions'] >= 3:
            findings.append(
                f"{block_noise['suspicious_regions']} of 16 regions show divergent Laplacian noise variance."
            )
        if block_noise['cfa_score'] >= 45:
            findings.append('Reduced inter-channel high-frequency correlation (possible resampling/splicing).')
        if cnn_prob is None:
            findings.append(
                'No trained dual-stream CNN weights deployed; verdict uses deterministic multi-signal forensics.'
            )

        return {
            'is_forged': is_forged,
            'confidence': round(confidence, 2),
            'forgery_probability': round(combined_prob * 100.0, 2),
            'analysis_mode': analysis_mode,
            'model_version': self.model_version,
            'cnn_available': cnn_prob is not None,
            'cnn_score': round(cnn_prob * 100.0, 2) if cnn_prob is not None else None,
            'image_metadata': {
                'width': width,
                'height': height,
                'format': orig_format,
            },
            'ela': ela,
            'block_noise': block_noise,
            'findings': findings,
        }
