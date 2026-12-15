"""
Attention & Multi-Modal Fusion Modules for Forensic Deep Learning:
- CBAM: Convolutional Block Attention Module (Channel + Spatial Attention).
- CrossModalGatedFusion: Learned reliability gating across RGB, Noise, and Frequency streams.
"""

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_pool = x.mean(dim=(-2, -1))
        max_pool = x.amax(dim=(-2, -1))
        scale = torch.sigmoid(self.mlp(avg_pool) + self.mlp(max_pool))
        return x * scale.unsqueeze(-1).unsqueeze(-1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_map = x.mean(dim=1, keepdim=True)
        max_map = x.amax(dim=1, keepdim=True)
        attn = torch.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * attn


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al., ECCV 2018)."""

    def __init__(self, channels: int, reduction: int = 8, spatial_kernel: int = 7):
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction=reduction)
        self.spatial_attn = SpatialAttention(kernel_size=spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial_attn(self.channel_attn(x))


class CrossModalGatedFusion(nn.Module):
    """
    Dynamically weights embeddings from Semantic RGB, Manipulation Noise (SRM/Bayar),
    and Frequency/Compression (DCT/ELA) streams using learned softmax modality gates.
    """

    def __init__(self, embed_dim: int = 256, num_modalities: int = 3):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_modalities = num_modalities
        self.gate_net = nn.Sequential(
            nn.Linear(embed_dim * num_modalities, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, num_modalities),
        )
        self.norm = nn.LayerNorm(embed_dim * num_modalities)

    def forward(self, embeddings: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        concat = torch.cat(embeddings, dim=-1)
        gates = torch.softmax(self.gate_net(concat), dim=-1)  # (B, M)

        gated_parts = [
            emb * gates[:, idx : idx + 1]
            for idx, emb in enumerate(embeddings)
        ]
        fused = self.norm(torch.cat(gated_parts, dim=-1))
        return fused, gates
