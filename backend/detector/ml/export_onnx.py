"""
Export a trained PyTorch TrueFrameNet checkpoint (.pt) to a self-contained single-file
ONNX model for browser-side inference via onnxruntime-web (GitHub Pages / static hosts).

Usage (from backend/):
    python -m detector.ml.export_onnx --checkpoint detector/trained_model.pt --output ../public/models/trueframenet.onnx
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from detector.ml.architecture import TrueFrameNet  # noqa: E402
from detector.ml.detector import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH  # noqa: E402


class _OnnxExportWrapper(nn.Module):
    """Wraps TrueFrameNet to bake temperature scaling into calibrated probability output."""

    def __init__(self, net: TrueFrameNet, temperature: float):
        super().__init__()
        self.net = net
        self.temperature = max(0.2, float(temperature))

    def forward(self, rgb: torch.Tensor, ela: torch.Tensor):
        out = self.net(rgb, ela)
        prob = torch.sigmoid(out['logits'] / self.temperature)
        return prob, out['localization_map'], out['modality_gates']


def export_checkpoint_to_onnx(
    checkpoint_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    output_path: str | Path = BACKEND_DIR.parent / 'public' / 'models' / 'trueframenet.onnx',
    opset_version: int = 17,
) -> Path:
    import onnx

    ckpt_file = Path(checkpoint_path)
    meta_file = Path(metadata_path)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(str(ckpt_file), map_location='cpu', weights_only=True)
    backbone = checkpoint.get('backbone_name', 'efficientnet_b0')
    input_size = checkpoint.get('input_size', [224, 224])
    temperature = float(checkpoint.get('temperature', 1.0))

    net = TrueFrameNet(backbone_name=backbone, pretrained=False)
    net.load_state_dict(checkpoint['state_dict'])
    net.eval()

    wrapper = _OnnxExportWrapper(net, temperature=temperature)
    wrapper.eval()

    h, w = int(input_size[0]), int(input_size[1])
    dummy_rgb = torch.rand(1, 3, h, w, dtype=torch.float32)
    dummy_ela = torch.rand(1, 3, h, w, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy_rgb, dummy_ela),
        str(out_file),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['rgb', 'ela'],
        output_names=['probability', 'localization_map', 'modality_gates'],
        dynamic_axes={
            'rgb': {0: 'batch'},
            'ela': {0: 'batch'},
            'probability': {0: 'batch'},
            'localization_map': {0: 'batch'},
            'modality_gates': {0: 'batch'},
        },
        dynamo=False,
    )

    # Consolidate into a single self-contained ONNX file so static web hosts serve one binary.
    onnx_model = onnx.load(str(out_file), load_external_data=True)
    onnx.checker.check_model(onnx_model)
    onnx.save_model(onnx_model, str(out_file), save_as_external_data=False)

    # Remove any leftover .data sidecar if created during export
    sidecar = Path(str(out_file) + '.data')
    if sidecar.exists():
        sidecar.unlink()

    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding='utf-8'))
        (out_file.with_name('model_metadata.json')).write_text(
            json.dumps(meta, indent=2),
            encoding='utf-8',
        )

    size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f'Exported self-contained ONNX model to {out_file} ({size_mb:.2f} MB)')
    return out_file


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export TrueFrameNet PyTorch model to ONNX.')
    parser.add_argument('--checkpoint', default=str(DEFAULT_MODEL_PATH))
    parser.add_argument('--metadata', default=str(DEFAULT_METADATA_PATH))
    parser.add_argument(
        '--output',
        default=str(BACKEND_DIR.parent / 'public' / 'models' / 'trueframenet.onnx'),
    )
    args = parser.parse_args()
    export_checkpoint_to_onnx(args.checkpoint, args.metadata, args.output)
