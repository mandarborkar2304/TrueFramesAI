import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from django.test import SimpleTestCase
from PIL import Image

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, 'PyTorch not installed in this environment')
class PyTorchArchitectureTests(SimpleTestCase):
    def test_srm_and_bayar_constraints_and_dct_extractor(self):
        from detector.ml.srm_layers import BayarConv2d, DCTFrequencyExtractor, SRMConv2d

        x = torch.rand(2, 3, 64, 64)

        srm = SRMConv2d(threshold=3.0)
        srm_out = srm(x)
        self.assertEqual(srm_out.shape, (2, 9, 64, 64))
        self.assertLessEqual(float(srm_out.max()), 3.0)
        self.assertGreaterEqual(float(srm_out.min()), -3.0)

        bayar = BayarConv2d(in_channels=3, out_channels=12, kernel_size=5)
        w = bayar._constrained_weights()
        center = w[:, :, 2, 2]
        self.assertTrue(torch.allclose(center, torch.full_like(center, -1.0), atol=1e-5))
        total_sum = w.sum(dim=(-2, -1))
        # Center (-1) + surrounding (+1) == 0
        self.assertTrue(torch.allclose(total_sum, torch.zeros_like(total_sum), atol=1e-4))
        self.assertEqual(bayar(x).shape, (2, 12, 64, 64))

        dct = DCTFrequencyExtractor(block_size=8)
        dct_out = dct(x)
        self.assertEqual(dct_out.shape, (2, 4, 64, 64))

    def test_cbam_and_cross_modal_gated_fusion(self):
        from detector.ml.attention import CBAM, CrossModalGatedFusion

        feat = torch.randn(2, 64, 16, 16)
        cbam = CBAM(channels=64)
        self.assertEqual(cbam(feat).shape, (2, 64, 16, 16))

        fusion = CrossModalGatedFusion(embed_dim=32, num_modalities=3)
        fused, gates = fusion([torch.randn(2, 32), torch.randn(2, 32), torch.randn(2, 32)])
        self.assertEqual(fused.shape, (2, 96))
        self.assertEqual(gates.shape, (2, 3))
        self.assertTrue(torch.allclose(gates.sum(dim=-1), torch.ones(2), atol=1e-5))

    def test_trueframenet_forward_freeze_unfreeze_and_losses(self):
        from detector.ml.architecture import TrueFrameNet
        from detector.ml.losses import HybridForensicLoss, TemperatureScaler, compute_ece

        model = TrueFrameNet(backbone_name='resnet50', pretrained=False, embed_dim=64)
        rgb = torch.rand(2, 3, 128, 128)
        ela = torch.rand(2, 3, 128, 128)

        out = model(rgb, ela)
        self.assertEqual(out['logits'].shape, (2, 1))
        self.assertEqual(out['localization_map'].shape, (2, 1, 128, 128))
        self.assertEqual(out['modality_gates'].shape, (2, 3))

        model.freeze_backbone()
        self.assertTrue(all(not p.requires_grad for p in model.backbone.parameters()))
        model.unfreeze_backbone_top(num_modules=1)
        self.assertTrue(any(p.requires_grad for p in model.backbone.parameters()))

        loss_fn = HybridForensicLoss()
        labels = torch.tensor([0.0, 1.0])
        masks = torch.ones(2, 1, 128, 128)
        loss = loss_fn(out, labels, masks=masks)
        self.assertGreater(float(loss.item()), 0.0)

        scaler = TemperatureScaler()
        fitted_t = scaler.fit(torch.tensor([[2.0], [-2.0], [1.5], [-1.5]]), torch.tensor([1.0, 0.0, 1.0, 0.0]))
        self.assertGreaterEqual(fitted_t, 0.2)
        ece = compute_ece(np.array([0.9, 0.1, 0.8, 0.2]), np.array([1, 0, 1, 0]))
        self.assertGreaterEqual(ece, 0.0)

    def test_detector_loads_real_pytorch_checkpoint_and_runs_tta(self):
        from detector.ml.architecture import TrueFrameNet
        from detector.ml.detector import ForgeryDetector

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ckpt_path = tmp / 'trained_model.pt'
            meta_path = tmp / 'model_metadata.json'

            model = TrueFrameNet(backbone_name='resnet50', pretrained=False)
            torch.save(
                {
                    'state_dict': model.state_dict(),
                    'backbone_name': 'resnet50',
                    'input_size': [128, 128],
                    'temperature': 1.15,
                },
                str(ckpt_path),
            )
            meta_path.write_text(
                json.dumps(
                    {
                        'model_version': 'trueframenet-pytorch-resnet50-test',
                        'tri_stream': True,
                        'input_size': [128, 128],
                        'optimal_threshold': 0.5,
                        'temperature': 1.15,
                    }
                ),
                encoding='utf-8',
            )

            detector = ForgeryDetector(model_path=ckpt_path, metadata_path=meta_path, load_model=True)
            self.assertTrue(detector.has_trained_model)
            self.assertTrue(detector.is_tri_stream)

            img = Image.new('RGB', (128, 128), (110, 130, 150))
            buf = io.BytesIO()
            img.save(buf, format='JPEG')
            res = detector.analyze_image(buf.getvalue())

            self.assertEqual(res['analysis_mode'], 'trained_cnn+forensics')
            self.assertTrue(res['cnn_available'])
            self.assertIsNotNone(res['cnn_score'])
            self.assertTrue(res['localization_map_uri'].startswith('data:image/png;base64,'))
            self.assertIn('noise_srm_bayar', res['modality_gates'])
