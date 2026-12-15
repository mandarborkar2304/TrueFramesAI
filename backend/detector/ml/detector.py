import base64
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
DEFAULT_MODEL_PATH = DETECTOR_DIR / 'trained_model.pt'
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


def _encode_localization_heatmap(prob_map: np.ndarray, target_size: tuple[int, int]) -> str:
    """Render a 2D [0, 1] spatial tampering probability map as a crisp PNG heatmap."""
    norm = np.clip(prob_map, 0.0, 1.0)
    r = np.clip(norm * 2.0, 0.0, 1.0)
    g = np.clip(1.0 - np.abs(norm - 0.5) * 2.0, 0.0, 1.0) * norm
    b = np.clip((1.0 - norm) * 0.6, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    img = Image.fromarray((rgb * 255.0).astype(np.uint8), mode='RGB')
    img = img.resize(target_size, Image.Resampling.BILINEAR)
    img.thumbnail((640, 640))
    buf = io.BytesIO()
    img.save(buf, format='PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


class ForgeryDetector:
    """
    Production hybrid image forgery detector powered by PyTorch TrueFrameNet
    (Tri-Stream RGB + SRM/Bayar + DCT/ELA) and vectorized NumPy forensics.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
        load_model: bool = True,
    ):
        self.image_size = (224, 224)
        self.model = None
        self.device = None
        self.has_trained_model = False
        self.is_tri_stream = False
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
            self.temperature = max(0.2, float(data.get('temperature', 1.0)))
            self.is_tri_stream = bool(data.get('tri_stream', True))
            self.model_version = str(data.get('model_version', 'trueframenet-pytorch-v1'))
            size = data.get('input_size')
            if isinstance(size, list) and len(size) == 2:
                self.image_size = (int(size[0]), int(size[1]))
        except Exception as exc:
            logger.warning('Failed to parse model metadata at %s: %s', self.metadata_path, exc)

    def _load_saved_model(self, path: Path) -> None:
        try:
            import torch
            from .architecture import TrueFrameNet

            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            checkpoint = torch.load(str(path), map_location=device, weights_only=True)
            backbone = checkpoint.get('backbone_name', 'resnet50')
            model = TrueFrameNet(backbone_name=backbone, pretrained=False)
            model.load_state_dict(checkpoint['state_dict'])
            model.to(device)
            model.eval()

            self.model = model
            self.device = device
            self.has_trained_model = True
            self.is_tri_stream = True
            self.temperature = float(checkpoint.get('temperature', self.temperature))
            logger.info('Loaded trained PyTorch TrueFrameNet (%s) from %s', backbone, path)
        except Exception as exc:
            logger.warning('Could not load PyTorch checkpoint at %s: %s', path, exc)
            self.model = None
            self.has_trained_model = False

    def _predict_pytorch_tta(
        self,
        rgb_image: Image.Image,
        ela_array: np.ndarray,
    ) -> dict[str, Any] | None:
        """Run 2x Test-Time Augmentation with PyTorch TrueFrameNet under torch.inference_mode."""
        if not self.has_trained_model or self.model is None:
            return None

        import torch

        resized_rgb = rgb_image.resize(self.image_size, Image.Resampling.BILINEAR)
        rgb_np = np.asarray(resized_rgb, dtype=np.float32) / 255.0

        ela_img = Image.fromarray((np.clip(ela_array, 0.0, 1.0) * 255.0).astype(np.uint8))
        ela_np = np.asarray(ela_img.resize(self.image_size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

        # 2x TTA batch: [original, horizontally flipped]
        rgb_batch = np.stack([rgb_np, np.fliplr(rgb_np)], axis=0).transpose(0, 3, 1, 2)
        ela_batch = np.stack([ela_np, np.fliplr(ela_np)], axis=0).transpose(0, 3, 1, 2)

        dev = self.device or torch.device('cpu')
        rgb_tensor = torch.from_numpy(rgb_batch).to(dev)
        ela_tensor = torch.from_numpy(ela_batch).to(dev)

        with self._predict_lock, torch.inference_mode():
            out = self.model(rgb_tensor, ela_tensor)
            logits = out['logits'].squeeze(-1) / self.temperature
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            loc_maps = out['localization_map'].squeeze(1).detach().cpu().numpy()
            gates = out['modality_gates'].mean(dim=0).detach().cpu().numpy()

        avg_prob = float(np.clip(probs.mean(), 1e-6, 1.0 - 1e-6))
        avg_loc = 0.5 * (loc_maps[0] + np.fliplr(loc_maps[1]))

        return {
            'cnn_prob': avg_prob,
            'localization_uri': _encode_localization_heatmap(avg_loc, rgb_image.size),
            'modality_gates': {
                'semantic_rgb': round(float(gates[0]), 3),
                'noise_srm_bayar': round(float(gates[1]), 3),
                'frequency_ela_dct': round(float(gates[2]), 3),
            },
        }

    def analyze_image(self, image_data: bytes) -> dict[str, Any]:
        """Validate image bytes and execute signal-level forensics + optional PyTorch TrueFrameNet."""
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

        ela = perform_multi_scale_ela(rgb_image, return_tensor_map=self.has_trained_model)
        ela_tensor = ela.pop('ela_array', None)
        block_noise = compute_block_and_noise_forensics(rgb_image)

        neural_out = (
            self._predict_pytorch_tta(rgb_image, ela_tensor)
            if self.has_trained_model and ela_tensor is not None
            else None
        )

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

        if neural_out is not None:
            cnn_prob = neural_out['cnn_prob']
            combined_prob = float(np.clip(0.75 * cnn_prob + 0.25 * forensic_prob, 0.01, 0.99))
            threshold = self.decision_threshold
            analysis_mode = 'trained_cnn+forensics'
        else:
            cnn_prob = None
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
        if neural_out is None:
            findings.append(
                'No trained PyTorch TrueFrameNet checkpoint deployed; verdict uses deterministic multi-signal forensics.'
            )

        return {
            'is_forged': is_forged,
            'confidence': round(confidence, 2),
            'forgery_probability': round(combined_prob * 100.0, 2),
            'analysis_mode': analysis_mode,
            'model_version': self.model_version,
            'cnn_available': cnn_prob is not None,
            'cnn_score': round(cnn_prob * 100.0, 2) if cnn_prob is not None else None,
            'localization_map_uri': neural_out['localization_uri'] if neural_out else None,
            'modality_gates': neural_out['modality_gates'] if neural_out else None,
            'image_metadata': {
                'width': width,
                'height': height,
                'format': orig_format,
            },
            'ela': ela,
            'block_noise': block_noise,
            'findings': findings,
        }
