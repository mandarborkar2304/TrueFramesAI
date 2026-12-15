"""
Two-Phase Mixed-Precision PyTorch Trainer for TrueFrameNet.

Usage (from backend/):
    python -m detector.ml.train --authentic-dir path/to/CASIA/Au --tampered-dir path/to/CASIA/Tp
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from detector.ml.architecture import BackboneName, TrueFrameNet  # noqa: E402
from detector.ml.dataset import build_dataloaders  # noqa: E402
from detector.ml.detector import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH  # noqa: E402
from detector.ml.evaluate import evaluate_predictions, save_evaluation_figure  # noqa: E402
from detector.ml.losses import HybridForensicLoss, TemperatureScaler  # noqa: E402


def _collect_validation_logits(
    model: TrueFrameNet,
    loader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    all_logits = []
    all_labels = []
    with torch.inference_mode():
        for rgb, ela, labels, _, _ in loader:
            rgb = rgb.to(device, non_blocking=True)
            ela = ela.to(device, non_blocking=True)
            out = model(rgb, ela)
            all_logits.append(out['logits'].cpu())
            all_labels.append(labels.cpu())
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def _train_epoch(
    model: TrueFrameNet,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: HybridForensicLoss,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> float:
    model.train()
    running_loss = 0.0
    total = 0

    for rgb, ela, labels, masks, has_mask in loader:
        rgb = rgb.to(device, non_blocking=True)
        ela = ela.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True) if has_mask.any() else None

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(rgb, ela)
            loss = criterion(outputs, labels, masks=masks)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        bs = rgb.size(0)
        running_loss += float(loss.item()) * bs
        total += bs

    return running_loss / max(1, total)


def train_pipeline(
    authentic_dir: str,
    tampered_dir: str,
    masks_dir: str | None = None,
    backbone: BackboneName = 'efficientnet_b0',
    warmup_epochs: int = 8,
    finetune_epochs: int = 12,
    batch_size: int = 32,
    num_workers: int = 0,
    max_per_class: int | None = None,
    output_path: str | Path = DEFAULT_MODEL_PATH,
) -> None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda'
    image_size = (224, 224)

    train_loader, val_loader, _ = build_dataloaders(
        authentic_dir=authentic_dir,
        tampered_dir=tampered_dir,
        masks_dir=masks_dir,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
        max_per_class=max_per_class,
    )

    save_target = Path(output_path)
    save_target.parent.mkdir(parents=True, exist_ok=True)

    model = TrueFrameNet(backbone_name=backbone, pretrained=True).to(device)
    criterion = HybridForensicLoss(focal_gamma=2.0, label_smoothing=0.05)
    amp_scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    best_auc = -1.0
    best_state = None

    # --- Phase 1: Frozen semantic backbone warmup ---
    model.freeze_backbone()
    opt_p1 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-3,
        weight_decay=1e-4,
    )
    sched_p1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p1, T_max=max(1, warmup_epochs))

    print(f'Phase 1: Warmup training on {device} ({backbone} frozen) for {warmup_epochs} epochs...')
    for epoch in range(1, warmup_epochs + 1):
        tr_loss = _train_epoch(model, train_loader, opt_p1, criterion, amp_scaler, device, use_amp)
        sched_p1.step()
        v_logits, v_labels = _collect_validation_logits(model, val_loader, device)
        v_probs = torch.sigmoid(v_logits).numpy().ravel()
        metrics = evaluate_predictions(v_labels.numpy(), v_probs)
        print(f'[P1 {epoch}/{warmup_epochs}] loss={tr_loss:.4f} val_auc={metrics["roc_auc"]:.4f} f1={metrics["f1"]:.4f}')
        if metrics['roc_auc'] > best_auc:
            best_auc = metrics['roc_auc']
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # --- Phase 2: Fine-tune top semantic layers ---
    model.unfreeze_backbone_top(num_modules=2)
    opt_p2 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=2e-5,
        weight_decay=1e-4,
    )
    sched_p2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p2, T_max=max(1, finetune_epochs))

    print(f'Phase 2: Fine-tuning top semantic blocks for {finetune_epochs} epochs...')
    for epoch in range(1, finetune_epochs + 1):
        tr_loss = _train_epoch(model, train_loader, opt_p2, criterion, amp_scaler, device, use_amp)
        sched_p2.step()
        v_logits, v_labels = _collect_validation_logits(model, val_loader, device)
        v_probs = torch.sigmoid(v_logits).numpy().ravel()
        metrics = evaluate_predictions(v_labels.numpy(), v_probs)
        print(f'[P2 {epoch}/{finetune_epochs}] loss={tr_loss:.4f} val_auc={metrics["roc_auc"]:.4f} f1={metrics["f1"]:.4f}')
        if metrics['roc_auc'] > best_auc:
            best_auc = metrics['roc_auc']
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # --- Post-hoc Temperature Calibration ---
    v_logits, v_labels = _collect_validation_logits(model, val_loader, device)
    temp_scaler = TemperatureScaler(initial_temperature=1.0)
    fitted_temp = temp_scaler.fit(v_logits, v_labels)
    calibrated_probs = torch.sigmoid(temp_scaler(v_logits)).detach().numpy().ravel()
    final_metrics = evaluate_predictions(v_labels.numpy(), calibrated_probs)

    torch.save(
        {
            'state_dict': model.state_dict(),
            'backbone_name': backbone,
            'input_size': list(image_size),
            'temperature': fitted_temp,
        },
        str(save_target),
    )

    metadata = {
        'model_version': f'trueframenet-pytorch-{backbone}-v1',
        'framework': 'pytorch',
        'backbone': backbone,
        'tri_stream': True,
        'input_size': list(image_size),
        'optimal_threshold': final_metrics['optimal_threshold'],
        'temperature': round(fitted_temp, 4),
        'metrics': final_metrics,
    }
    metadata_path = save_target.with_name(DEFAULT_METADATA_PATH.name)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    save_evaluation_figure(v_labels.numpy(), calibrated_probs, save_target.parent / 'evaluation_curves.png')

    print('Training & calibration complete:', json.dumps(metadata, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train TrueFrameNet Tri-Stream PyTorch Forgery Detector.')
    parser.add_argument('--authentic-dir', required=True, help='Directory of authentic images.')
    parser.add_argument('--tampered-dir', required=True, help='Directory of tampered images.')
    parser.add_argument('--masks-dir', default=None, help='Optional directory of *_gt.png tampering masks.')
    parser.add_argument('--backbone', choices=['resnet50', 'efficientnet_b0'], default='efficientnet_b0')
    parser.add_argument('--warmup-epochs', type=int, default=8)
    parser.add_argument('--finetune-epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--max-per-class', type=int, default=None)
    parser.add_argument('--output', default=str(DEFAULT_MODEL_PATH))
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train_pipeline(
        authentic_dir=args.authentic_dir,
        tampered_dir=args.tampered_dir,
        masks_dir=args.masks_dir,
        backbone=args.backbone,
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_per_class=args.max_per_class,
        output_path=args.output,
    )
