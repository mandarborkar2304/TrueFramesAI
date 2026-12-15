"""
Forensic signal extraction layers in PyTorch:
- SRMConv2d: Fixed Steganalysis Rich Model (Fridrich & Kodovsky) high-pass noise bank + TLU.
- BayarConv2d: Constrained prediction-error filter (Bayar & Stamm, IEEE TIFS 2018).
- DCTFrequencyExtractor: Exact 8x8 block 2D Discrete Cosine Transform spectral energy extractor.
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_srm_kernels() -> torch.Tensor:
    """
    Build 9 canonical 5x5 SRM high-pass residual kernels across 3 RGB channels.
    Output shape: (9, 3, 5, 5) so each filter extracts residual noise across RGB.
    """
    kernels_2d: list[np.ndarray] = []

    # 1. Horizontal 1st-order edge
    k = np.zeros((5, 5), dtype=np.float32)
    k[2, 1:4] = [1.0, -2.0, 1.0]
    kernels_2d.append(k / 2.0)

    # 2. Vertical 1st-order edge
    kernels_2d.append(k.T / 2.0)

    # 3. Diagonal 1st-order residual
    kd = np.zeros((5, 5), dtype=np.float32)
    kd[1, 1], kd[2, 2], kd[3, 3] = 1.0, -2.0, 1.0
    kernels_2d.append(kd / 2.0)

    # 4. Anti-diagonal 1st-order residual
    kernels_2d.append(np.fliplr(kd) / 2.0)

    # 5. 3x3 Square residual (Laplacian-like)
    ks3 = np.zeros((5, 5), dtype=np.float32)
    ks3[1:4, 1:4] = [
        [-1.0, 2.0, -1.0],
        [2.0, -4.0, 2.0],
        [-1.0, 2.0, -1.0],
    ]
    kernels_2d.append(ks3 / 4.0)

    # 6. 5x5 Square residual (Fridrich KV kernel)
    ks5 = np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=np.float32,
    ) / 12.0
    kernels_2d.append(ks5)

    # 7. Horizontal 3rd-order residual
    k3h = np.zeros((5, 5), dtype=np.float32)
    k3h[2, :] = [1.0, -3.0, 3.0, -1.0, 0.0]
    kernels_2d.append(k3h / 3.0)

    # 8. Vertical 3rd-order residual
    kernels_2d.append(k3h.T / 3.0)

    # 9. Horizontal 2nd-order edge-3x3
    ke = np.zeros((5, 5), dtype=np.float32)
    ke[1:4, 1:4] = [
        [-1.0, 2.0, -1.0],
        [2.0, -4.0, 2.0],
        [0.0, 0.0, 0.0],
    ]
    kernels_2d.append(ke / 4.0)

    # Stack -> (9, 1, 5, 5) and repeat cleanly across 3 input channels -> (9, 3, 5, 5)
    bank = np.stack(kernels_2d, axis=0)[:, np.newaxis, :, :]
    bank_rgb = np.repeat(bank, 3, axis=1) / 3.0
    return torch.from_numpy(bank_rgb.astype(np.float32))


class SRMConv2d(nn.Module):
    """Non-trainable 9-kernel SRM high-pass filter bank with TLU truncation."""

    def __init__(self, threshold: float = 3.0):
        super().__init__()
        self.register_buffer('weight', _build_srm_kernels())
        self.tlu = nn.Hardtanh(min_val=-threshold, max_val=threshold)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = F.conv2d(x, self.weight, stride=1, padding=2)
        return self.tlu(residual)


class BayarConv2d(nn.Module):
    """
    Constrained Convolutional Layer (Bayar & Stamm, IEEE TIFS 2018).

    Enforces w(0, 0) = -1 and sum_{i,j != (0,0)} w(i, j) = +1 on every forward pass,
    suppressing semantic image content and learning adaptive manipulation residuals.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 12, kernel_size: int = 5):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError('BayarConv2d requires an odd kernel_size.')
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2

        self.kernel = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.05
        )
        mask = torch.ones((1, 1, kernel_size, kernel_size), dtype=torch.float32)
        mask[0, 0, self.padding, self.padding] = 0.0
        self.register_buffer('surround_mask', mask)

    def _constrained_weights(self) -> torch.Tensor:
        # Zero out center and normalize surrounding weights per (out_c, in_c) filter to sum to 1.
        surround = self.kernel * self.surround_mask
        surround_sum = surround.sum(dim=(-2, -1), keepdim=True)
        # Preserve sign stability if random initialization sums near zero
        safe_denom = torch.where(
            surround_sum.abs() < 1e-6,
            torch.ones_like(surround_sum),
            surround_sum,
        )
        normalized = surround / safe_denom
        center = torch.zeros_like(normalized)
        center[:, :, self.padding, self.padding] = -1.0
        return normalized + center

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self._constrained_weights()
        return F.conv2d(x, weights, stride=1, padding=self.padding)


def _dct_basis_matrix(n: int = 8) -> torch.Tensor:
    """Construct orthonormal 1D DCT-II basis matrix of shape (n, n)."""
    basis = np.zeros((n, n), dtype=np.float32)
    for k in range(n):
        alpha = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for i in range(n):
            basis[k, i] = alpha * math.cos(math.pi * (2 * i + 1) * k / (2 * n))
    return torch.from_numpy(basis)


class DCTFrequencyExtractor(nn.Module):
    """
    Block-wise 8x8 2D-DCT spectral feature extractor.

    Projects luminance into 8x8 DCT coefficients and groups them into DC,
    low-frequency, mid-frequency, and high-frequency log-energy maps to expose
    JPEG double compression and resampling artifacts.
    """

    def __init__(self, block_size: int = 8):
        super().__init__()
        self.block_size = block_size
        basis = _dct_basis_matrix(block_size)
        self.register_buffer('dct_mat', basis)

        # Frequency masks by Manhattan index (u + v)
        u = torch.arange(block_size).unsqueeze(1).expand(block_size, block_size)
        v = torch.arange(block_size).unsqueeze(0).expand(block_size, block_size)
        freq_idx = u + v

        self.register_buffer('dc_mask', (freq_idx == 0).float())
        self.register_buffer('low_mask', ((freq_idx >= 1) & (freq_idx <= 3)).float())
        self.register_buffer('mid_mask', ((freq_idx >= 4) & (freq_idx <= 7)).float())
        self.register_buffer('high_mask', (freq_idx >= 8).float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Convert RGB [0, 1] -> Luminance Y [0, 1]
        lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        b, _, h, w = lum.shape
        bs = self.block_size

        pad_h = (bs - (h % bs)) % bs
        pad_w = (bs - (w % bs)) % bs
        if pad_h or pad_w:
            lum = F.pad(lum, (0, pad_w, 0, pad_h), mode='reflect')

        _, _, hp, wp = lum.shape
        nh, nw = hp // bs, wp // bs

        # Reshape into (B, nh, nw, bs, bs) blocks and apply 2D DCT: T @ block @ T^T
        blocks = lum.view(b, 1, nh, bs, nw, bs).permute(0, 2, 4, 3, 5, 1).squeeze(-1)
        dct_coeffs = torch.einsum('ij,bhwjk,lk->bhwil', self.dct_mat, blocks, self.dct_mat)
        energy = torch.log1p(dct_coeffs.abs())

        bands = []
        for mask in (self.dc_mask, self.low_mask, self.mid_mask, self.high_mask):
            band = (energy * mask).sum(dim=(-2, -1)) / mask.sum().clamp(min=1.0)
            bands.append(band)

        # (B, 4, nh, nw) upsampled back to original (H, W)
        band_tensor = torch.stack(bands, dim=1)
        return F.interpolate(band_tensor, size=(h, w), mode='bilinear', align_corners=False)
