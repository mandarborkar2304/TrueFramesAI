"""
TrueFrameNet: Tri-Stream Forensic Architecture in PyTorch.

Streams:
1. Semantic Stream: Pretrained ResNet50 / EfficientNet-B0 backbone.
2. Noise Residual Stream: SRMConv2d + BayarConv2d + CBAM residual encoder.
3. Compression & Frequency Stream: Multi-Scale ELA + 8x8 DCT spectral bands + CBAM.

Outputs:
- Global manipulation logit (B, 1)
- Spatial tampering localization map (B, 1, H, W)
- Modality reliability gates (B, 3) for interpretability
"""

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .attention import CBAM, CrossModalGatedFusion
from .srm_layers import BayarConv2d, DCTFrequencyExtractor, SRMConv2d

BackboneName = Literal['resnet50', 'efficientnet_b0']


class _ForensicConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, downsample: bool = True):
        super().__init__()
        stride = 2 if downsample else 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            CBAM(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TrueFrameNet(nn.Module):
    """Tri-stream forensic neural network with cross-modal gated fusion and spatial localization."""

    def __init__(
        self,
        backbone_name: BackboneName = 'resnet50',
        pretrained: bool = True,
        embed_dim: int = 256,
        dropout_rate: float = 0.35,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.embed_dim = embed_dim

        # ImageNet normalization buffers for Stream 1
        self.register_buffer('img_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('img_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # --- Stream 1: Semantic RGB Backbone ---
        if backbone_name == 'resnet50':
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            base = models.resnet50(weights=weights)
            backbone_dim = 2048
            self.backbone = nn.Sequential(
                base.conv1,
                base.bn1,
                base.relu,
                base.maxpool,
                base.layer1,
                base.layer2,
                base.layer3,
                base.layer4,
            )
        elif backbone_name == 'efficientnet_b0':
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            base = models.efficientnet_b0(weights=weights)
            backbone_dim = 1280
            self.backbone = base.features
        else:
            raise ValueError(f'Unsupported PyTorch backbone: {backbone_name}')

        self.rgb_proj = nn.Sequential(
            nn.Linear(backbone_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

        # --- Stream 2: SRM + Bayar Noise Residual Stream ---
        self.srm_layer = SRMConv2d(threshold=3.0)
        self.bayar_layer = BayarConv2d(in_channels=3, out_channels=12, kernel_size=5)
        self.noise_stem = nn.Sequential(
            nn.Conv2d(9 + 12, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.noise_enc = nn.Sequential(
            _ForensicConvBlock(32, 64, downsample=True),
            _ForensicConvBlock(64, 128, downsample=True),
            _ForensicConvBlock(128, embed_dim, downsample=True),
        )

        # --- Stream 3: Multi-Scale ELA + 8x8 DCT Frequency Stream ---
        self.dct_extractor = DCTFrequencyExtractor(block_size=8)
        self.freq_stem = nn.Sequential(
            nn.Conv2d(3 + 4, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.freq_enc = nn.Sequential(
            _ForensicConvBlock(32, 64, downsample=True),
            _ForensicConvBlock(64, 128, downsample=True),
            _ForensicConvBlock(128, embed_dim, downsample=True),
        )

        # --- Cross-Modal Fusion & Classification Head ---
        self.fusion = CrossModalGatedFusion(embed_dim=embed_dim, num_modalities=3)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(embed_dim * 3, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate * 0.75),
            nn.Linear(embed_dim, 1),
        )

        # --- Spatial Forgery Localization Decoder (1/8 -> full resolution) ---
        self.localization_head = nn.Sequential(
            nn.Conv2d(embed_dim * 2, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def freeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone_top(self, num_modules: int = 2) -> None:
        """Phase 2 fine-tuning: unfreeze top semantic stages while keeping BatchNorm frozen."""
        children = list(self.backbone.children())
        cutoff = max(0, len(children) - num_modules)
        for idx, child in enumerate(children):
            trainable = idx >= cutoff
            for module in child.modules():
                if isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                else:
                    for param in module.parameters():
                        param.requires_grad = trainable

    def forward(self, rgb: torch.Tensor, ela: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            rgb: Float tensor (B, 3, H, W) scaled to [0, 1].
            ela: Float tensor (B, 3, H, W) scaled to [0, 1].
        """
        _, _, h, w = rgb.shape

        # Stream 1: Semantic RGB
        rgb_norm = (rgb - self.img_mean) / self.img_std
        sem_feat = self.backbone(rgb_norm)
        sem_gap = sem_feat.mean(dim=(-2, -1))
        sem_gmp = sem_feat.amax(dim=(-2, -1))
        rgb_embed = self.rgb_proj(torch.cat([sem_gap, sem_gmp], dim=-1))

        # Stream 2: SRM + Bayar Noise Residuals
        noise_cat = torch.cat([self.srm_layer(rgb), self.bayar_layer(rgb)], dim=1)
        noise_feat = self.noise_enc(self.noise_stem(noise_cat))
        noise_embed = noise_feat.mean(dim=(-2, -1))

        # Stream 3: ELA + 8x8 DCT Frequency Bands
        dct_bands = self.dct_extractor(rgb)
        freq_cat = torch.cat([ela, dct_bands], dim=1)
        freq_feat = self.freq_enc(self.freq_stem(freq_cat))
        freq_embed = freq_feat.mean(dim=(-2, -1))

        # Cross-Modal Gated Classification
        fused, gates = self.fusion([rgb_embed, noise_embed, freq_embed])
        logits = self.classifier(fused)

        # Spatial Localization Heatmap (interpolated to input size)
        loc_input = torch.cat([noise_feat, freq_feat], dim=1)
        loc_logits = self.localization_head(loc_input)
        loc_map = torch.sigmoid(
            F.interpolate(loc_logits, size=(h, w), mode='bilinear', align_corners=False)
        )

        return {
            'logits': logits,
            'localization_map': loc_map,
            'modality_gates': gates,
        }
