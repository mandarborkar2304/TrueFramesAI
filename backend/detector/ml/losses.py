"""
Loss functions and post-hoc probability calibration for TrueFrameNet:
- FocalBCEWithLogitsLoss: Label-smoothed focal binary cross-entropy.
- HybridForensicLoss: Joint classification + spatial Dice-BCE mask supervision.
- TemperatureScaler: L-BFGS post-hoc temperature scaling + Expected Calibration Error (ECE).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalBCEWithLogitsLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.05, pos_weight: float | None = None):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        if pos_weight is not None:
            self.register_buffer('pos_weight', torch.tensor([pos_weight], dtype=torch.float32))
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.view_as(logits).float()
        smoothed = targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        bce = F.binary_cross_entropy_with_logits(
            logits, smoothed, pos_weight=self.pos_weight, reduction='none'
        )
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        focal_weight = (1.0 - pt).pow(self.gamma)
        return (focal_weight * bce).mean()


class HybridForensicLoss(nn.Module):
    """Combines Focal-BCE image classification with optional spatial Dice + BCE mask supervision."""

    def __init__(self, focal_gamma: float = 2.0, label_smoothing: float = 0.05, mask_weight: float = 0.35):
        super().__init__()
        self.cls_loss = FocalBCEWithLogitsLoss(gamma=focal_gamma, label_smoothing=label_smoothing)
        self.mask_weight = mask_weight

    @staticmethod
    def _dice_loss(pred_map: torch.Tensor, target_mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        pred_flat = pred_map.flatten(1)
        target_flat = target_mask.flatten(1)
        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
        dice = (2.0 * intersection + eps) / (union + eps)
        return (1.0 - dice).mean()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        labels: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss = self.cls_loss(outputs['logits'], labels)
        if masks is not None and self.mask_weight > 0:
            pred_map = outputs['localization_map'].clamp(1e-6, 1.0 - 1e-6)
            bce_mask = F.binary_cross_entropy(pred_map, masks)
            dice = self._dice_loss(pred_map, masks)
            loss = loss + self.mask_weight * (0.5 * bce_mask + 0.5 * dice)
        return loss


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling (Guo et al., ICML 2017) fitted via L-BFGS on validation logits."""

    def __init__(self, initial_temperature: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * initial_temperature)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature.clamp(min=0.2, max=10.0)

    def fit(self, logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 50) -> float:
        logits = logits.detach().float().view(-1, 1)
        labels = labels.detach().float().view(-1, 1)
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.05, max_iter=max_iter)

        def _closure():
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(self.forward(logits), labels)
            loss.backward()
            return loss

        optimizer.step(_closure)
        return float(self.temperature.clamp(min=0.2, max=10.0).item())


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) over probability confidence bins."""
    probs = np.asarray(probs, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.float64).ravel()
    if len(probs) == 0:
        return 0.0

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs <= bins[i + 1] if i == n_bins - 1 else probs < bins[i + 1])
        if mask.any():
            bin_acc = float(labels[mask].mean())
            bin_conf = float(probs[mask].mean())
            ece += (mask.sum() / len(probs)) * abs(bin_acc - bin_conf)
    return float(ece)
