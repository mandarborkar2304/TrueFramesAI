import io
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from django.test import SimpleTestCase
from PIL import Image

from detector.ml.detector import ForgeryDetector, reset_detector
from detector.ml.forensics import (
    compute_block_and_noise_forensics,
    normalize_rgb_image,
    perform_multi_scale_ela,
)


def _encode_image(img: Image.Image, fmt: str = 'JPEG', quality: int = 92) -> bytes:
    buf = io.BytesIO()
    save_kwargs = {'format': fmt}
    if fmt.upper() == 'JPEG':
        save_kwargs['quality'] = quality
    img.save(buf, **save_kwargs)
    return buf.getvalue()


class ForensicsUnitTests(SimpleTestCase):
    def tearDown(self):
        reset_detector()

    def test_normalize_handles_rgba_palette_and_grayscale(self):
        rgba = Image.new('RGBA', (64, 64), (10, 20, 30, 128))
        pal = Image.new('P', (64, 64))
        gray = Image.new('L', (64, 64), 180)

        for img in (rgba, pal, gray):
            normalized = normalize_rgb_image(img)
            self.assertEqual(normalized.mode, 'RGB')
            self.assertEqual(normalized.size, (64, 64))

    def test_multi_scale_ela_and_block_noise_metrics(self):
        rng = np.random.default_rng(42)
        arr = rng.integers(80, 180, size=(128, 128, 3), dtype=np.uint8)
        rgb = Image.fromarray(arr, mode='RGB')

        ela = perform_multi_scale_ela(rgb, return_tensor_map=True)
        self.assertIn('score', ela)
        self.assertIn('scale_ratio', ela)
        self.assertTrue(ela['heatmap_data_uri'].startswith('data:image/png;base64,'))
        self.assertEqual(ela['ela_array'].shape, (128, 128, 3))

        block_noise = compute_block_and_noise_forensics(rgb)
        for key in ('block_score', 'noise_score', 'cfa_score', 'suspicious_regions'):
            self.assertIn(key, block_noise)

    def test_detector_handles_multiple_modes_without_trained_weights(self):
        detector = ForgeryDetector(model_path=Path('/nonexistent/model.keras'), load_model=True)
        self.assertFalse(detector.has_trained_model)

        for fmt, mode in [('JPEG', 'RGB'), ('PNG', 'RGBA'), ('PNG', 'L')]:
            raw = _encode_image(
                Image.new(mode, (96, 96), (120, 140, 160, 220) if 'A' in mode else 140),
                fmt=fmt,
            )
            result = detector.analyze_image(raw)
            self.assertEqual(result['analysis_mode'], 'forensics_heuristic')
            self.assertFalse(result['cnn_available'])
            self.assertGreaterEqual(result['confidence'], 50.0)
            self.assertLessEqual(result['confidence'], 100.0)

    def test_detector_dual_stream_tta_blending_with_mocked_model(self):
        detector = ForgeryDetector(load_model=False)
        mock_model = MagicMock()
        mock_model.inputs = [MagicMock(), MagicMock()]
        mock_model.predict.return_value = np.array([[0.92], [0.88]], dtype=np.float32)

        detector.model = mock_model
        detector.has_trained_model = True
        detector.is_dual_stream = True
        detector.decision_threshold = 0.5

        raw = _encode_image(Image.new('RGB', (128, 128), (100, 120, 140)), fmt='JPEG')
        result = detector.analyze_image(raw)

        self.assertEqual(result['analysis_mode'], 'trained_cnn+forensics')
        self.assertTrue(result['cnn_available'])
        self.assertAlmostEqual(result['cnn_score'], 90.0, places=1)
        self.assertEqual(mock_model.predict.call_count, 1)

    def test_invalid_bytes_raise_value_error(self):
        detector = ForgeryDetector(load_model=False)
        with self.assertRaises(ValueError):
            detector.analyze_image(b'corrupt-not-an-image')
