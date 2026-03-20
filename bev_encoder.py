"""
BEV (Bird's-Eye View) Encoder Module.

Encodes satellite images into token representations using a lightweight ViT.

For 12GB GPU: uses a tiny ViT-Tiny with 1 layer, 4 heads, 128-dim.
For full training: uses Dinov2-ViT-Large-14 with pretrained weights.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class BEVEncoder(nn.Module):
    """BEV Encoder using ViT architecture.

    Supports:
    - Dinov2 pretrained (when pretrained weights available)
    - Lightweight from-scratch ViT (for 12GB GPU training)
    """

    def __init__(
        self,
        model_name: str = "facebook/dinov2-large",
        image_size: int = 896,
        patch_size: int = 14,
        hidden_size: int = 1024,
        num_layers: int = 24,
        num_heads: int = 16,
        mlp_size: int = 4096,
        dropout: float = 0.0,
        force_scratch: bool = False,
    ):
        """
        Args:
            model_name: Pretrained model name or path
            image_size: Input image size (default 896×896 for training)
            patch_size: Patch size for ViT
            hidden_size: Hidden dimension size (D)
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            mlp_size: MLP hidden size
            dropout: Dropout rate
            force_scratch: Force building from scratch (for small configs)
        """
        super().__init__()

        self.model_name = model_name
        self.image_size = image_size
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.mlp_size = mlp_size
        self.dropout = dropout

        self._build_encoder(force_scratch=force_scratch)

    def _build_encoder(self, force_scratch: bool = False):
        """Build the encoder, trying pretrained first."""
        if not force_scratch and self.hidden_size >= 384 and self.num_layers >= 4:
            try:
                from transformers import Dinov2Model, Dinov2Config

                dinov2_config = Dinov2Config(
                    image_size=self.image_size,
                    patch_size=self.patch_size,
                    hidden_size=self.hidden_size,
                    num_hidden_layers=self.num_layers,
                    num_attention_heads=self.num_heads,
                    intermediate_size=self.mlp_size,
                )
                self.vit = Dinov2Model(dinov2_config)
                self.use_vit = True
                print(f"[BEVEncoder] Using Dinov2: layers={self.num_layers}, "
                      f"heads={self.num_heads}, dim={self.hidden_size}")
                return
            except Exception as e:
                print(f"[BEVEncoder] Dinov2 init failed: {e}, building from scratch")

        self.vit = None
        self.use_vit = False
        self._build_vit_scratch()
        print(f"[BEVEncoder] Using scratch ViT: layers={self.num_layers}, "
              f"heads={self.num_heads}, dim={self.hidden_size}")

    def _build_vit_scratch(self):
        """Build a lightweight ViT from scratch."""
        self.patch_embed = nn.Conv2d(
            3, self.hidden_size,
            kernel_size=self.patch_size,
            stride=self.patch_size
        )

        num_patches = (self.image_size // self.patch_size) ** 2
        self.num_patches = num_patches

        self.cls_token = nn.Parameter(torch.randn(1, 1, self.hidden_size) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, self.hidden_size) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_size,
            nhead=self.num_heads,
            dim_feedforward=max(self.hidden_size, 256) * 4,
            dropout=self.dropout,
            batch_first=True,
            activation='gelu',
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.num_layers
        )
        self.layernorm = nn.LayerNorm(self.hidden_size)

    def forward(
        self,
        images: torch.Tensor,
        return_all_tokens: bool = False
    ) -> torch.Tensor:
        """
        Args:
            images: Input images [B, 3, H, W]
            return_all_tokens: If True, return all patch tokens; else return CLS token

        Returns:
            Encoded features [B, N, D] or [B, 1, D]
        """
        if self.use_vit and self.vit is not None:
            outputs = self.vit(pixel_values=images)
            features = outputs.last_hidden_state
        else:
            features = self._forward_manual(images)

        if not return_all_tokens:
            features = features[:, 0:1, :]

        return features

    def _forward_manual(self, images: torch.Tensor) -> torch.Tensor:
        """Manual ViT forward pass."""
        B, C, H, W = images.shape

        patches = self.patch_embed(images)
        patches = patches.flatten(2).transpose(1, 2)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        features = torch.cat([cls_tokens, patches], dim=1)

        features = features + self.pos_embed[:, :features.size(1), :]
        features = self.transformer(features)
        features = self.layernorm(features)

        return features

    def get_num_tokens(self, image_size: int = None) -> int:
        """Get number of output tokens for given image size."""
        size = image_size or self.image_size
        num_patches_per_side = size // self.patch_size
        return num_patches_per_side ** 2


class BEVEncoderWrapper:
    """Wrapper for loading pretrained BEV encoder with fallback."""

    @staticmethod
    def from_pretrained(
        model_name: str = "facebook/dinov2-large",
        image_size: int = 896,
        device: Optional[str] = None
    ) -> Tuple[nn.Module, int]:
        """Load pretrained BEV encoder."""
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        try:
            from transformers import Dinov2Model

            model = Dinov2Model.from_pretrained(model_name)
            model = model.to(device)
            model.eval()

            hidden_size = model.config.hidden_size
            print(f"[BEVEncoder] Loaded pretrained Dinov2-Large: {model_name}")
            print(f"[BEVEncoder] Hidden size: {hidden_size}")
            print(f"[BEVEncoder] Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

            return model, hidden_size

        except Exception as e:
            print(f"[BEVEncoder] Failed to load pretrained model: {e}")
            print("[BEVEncoder] Building from scratch with default config.")

            model = BEVEncoder(
                image_size=image_size,
                hidden_size=1024,
                num_layers=24,
                num_heads=16,
                mlp_size=4096,
            )
            model = model.to(device)

            return model, 1024


def extract_bev_features(
    bev_encoder: nn.Module,
    satellite_image: torch.Tensor,
    device: str = "cuda"
) -> torch.Tensor:
    """Extract BEV features from satellite image."""
    bev_encoder.eval()
    satellite_image = satellite_image.to(device)

    with torch.no_grad():
        features = bev_encoder(satellite_image, return_all_tokens=True)

    return features
