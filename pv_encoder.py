"""
PV (Perspective View) Encoder Module.

Encodes ground-level perspective view frames using 3D Conv + Qwen2-VL-2B ViT.

Paper: UniMapGen - Section 3.2 Model Architecture
- PV Encoder: 3D Convolution + Qwen2-VL-ViT
- Output: M D-dimensional tokens e_PV ∈ R^(D×M)
"""

import torch
import torch.nn as nn
from typing import List, Optional, Tuple
import torch.nn.functional as F


class PVEncoder3D(nn.Module):
    """3D Convolutional layer for temporal PV frame processing.

    Processes L PV frames to capture temporal information.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 768,
        temporal_window: int = 2
    ):
        super().__init__()

        self.conv3d = nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(temporal_window, 3, 3),
            stride=(1, 2, 2),
            padding=(temporal_window // 2, 1, 1)
        )
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input frames [B, L, C, H, W]

        Returns:
            Temporal features [B, L', C', H', W']
        """
        B, L, C, H, W = x.shape

        x = x.view(B, C, L, H, W)
        x = self.conv3d(x)
        x = self.bn(x)
        x = self.relu(x)

        _, C_out, L_out, H_out, W_out = x.shape
        x = x.view(B, L_out, C_out, H_out, W_out)

        return x


class PVEncoderViT(nn.Module):
    """Vision Transformer encoder for PV frames.

    Based on Qwen2-VL-ViT architecture.
    """

    def __init__(
        self,
        hidden_size: int = 1536,
        num_layers: int = 32,
        num_heads: int = 16,
        mlp_size: int = 6144,
        image_size: Tuple[int, int] = (364, 644),
        dropout: float = 0.0,
    ):
        """
        Args:
            hidden_size: Hidden dimension (D)
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            mlp_size: MLP hidden size
            image_size: Input PV image size [H, W]
            dropout: Dropout rate
        """
        super().__init__()

        self.image_size = image_size
        self.hidden_size = hidden_size

        patch_size = 14
        self.patch_embed = nn.Conv2d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=patch_size,
            stride=patch_size
        )

        num_patches_h = image_size[0] // patch_size
        num_patches_w = image_size[1] // patch_size
        num_patches = num_patches_h * num_patches_w

        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, hidden_size))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=mlp_size,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layernorm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features [B*L, C, H, W] or [B, C, H, W]

        Returns:
            Encoded features [B*L, N, D] or [B, N, D]
        """
        is_3d_input = len(x.shape) == 5
        if is_3d_input:
            B, L, C, H, W = x.shape
            x = x.reshape(B * L, C, H, W)

        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)

        x = x + self.pos_embed
        x = self.transformer(x)
        x = self.layernorm(x)

        if is_3d_input:
            T = x.shape[1]
            x = x.reshape(B, L * T, -1)

        return x


class PVEncoder(nn.Module):
    """Full PV Encoder combining 3D convolution and ViT.

    Processes L perspective-view frames into M D-dimensional tokens.
    """

    def __init__(
        self,
        hidden_size: int = 1536,
        num_layers: int = 32,
        num_heads: int = 16,
        mlp_size: int = 6144,
        pv_image_size: Tuple[int, int] = (364, 644),
        dropout: float = 0.0,
    ):
        """
        Args:
            hidden_size: Hidden dimension (D)
            num_layers: Number of ViT layers
            num_heads: Number of attention heads
            mlp_size: MLP hidden size
            pv_image_size: Input PV image size [H, W]
            dropout: Dropout rate
        """
        super().__init__()

        self.conv3d = PVEncoder3D(
            in_channels=3,
            out_channels=hidden_size,
            temporal_window=2
        )

        self.vit = PVEncoderViT(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            mlp_size=mlp_size,
            image_size=pv_image_size,
            dropout=dropout
        )

        self.projection = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        pv_frames: torch.Tensor,
        pv_positions: Optional[torch.Tensor] = None,
        pv_angles: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            pv_frames: PV frames [B, L, 3, H, W] where L is number of frames
            pv_positions: Position coordinates [B, L, 2] in BEV coordinate system
            pv_angles: Camera angles [B, L] in degrees (0-359)

        Returns:
            PV features [B, M, D] where M is number of output tokens
        """
        B, L, C, H, W = pv_frames.shape

        x = self.conv3d(pv_frames)
        B_new, L_new, C_new, H_new, W_new = x.shape

        x = x.reshape(B_new, L_new * C_new * H_new * W_new, 1, 1)
        x = x.reshape(B_new, L_new, C_new, H_new, W_new)

        x = self.vit(x)

        if pv_positions is not None and pv_angles is not None:
            pos_emb = self._get_positional_embedding(pv_positions, pv_angles)
            x = x + pos_emb.unsqueeze(1)

        x = self.projection(x)

        return x

    def _get_positional_embedding(
        self,
        positions: torch.Tensor,
        angles: torch.Tensor
    ) -> torch.Tensor:
        """Create positional embedding from PV positions and angles.

        Args:
            positions: [B, L, 2] - (x, y) in BEV coords
            angles: [B, L] - camera angles in degrees

        Returns:
            Positional embeddings [B, L, D]
        """
        B, L = positions.shape[0], positions.shape[1]
        D = self.vit.hidden_size

        pos_emb = torch.zeros(B, L, D, device=positions.device, dtype=positions.dtype)

        positions_norm = positions / 1000.0
        angles_rad = angles * 3.14159 / 180.0

        pos_emb[..., 0:2] = positions_norm
        pos_emb[..., 2:4] = torch.stack([torch.sin(angles_rad), torch.cos(angles_rad)], dim=-1)

        return pos_emb


class PVEncoderWrapper:
    """Wrapper for loading PV encoder with optional pretrained weights."""

    @staticmethod
    def from_pretrained(
        hidden_size: int = 1536,
        num_layers: int = 32,
        pv_image_size: Tuple[int, int] = (364, 644),
        device: Optional[str] = None
    ) -> nn.Module:
        """
        Load PV encoder.

        Args:
            hidden_size: Hidden dimension
            num_layers: Number of transformer layers
            pv_image_size: Input image size [H, W]
            device: Device to load on

        Returns:
            PV encoder model
        """
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        try:
            from transformers import Qwen2VLImageProcessor

            processor = Qwen2VLImageProcessor.from_pretrained("Qwen/Qwen2-VL-2B")
            print(f"[PVEncoder] Loaded Qwen2-VL-2B image processor")

        except Exception as e:
            print(f"[PVEncoder] Could not load Qwen2-VL processor: {e}")

        model = PVEncoder(
            hidden_size=hidden_size,
            num_layers=num_layers,
            pv_image_size=pv_image_size,
        )
        model = model.to(device)

        print(f"[PVEncoder] Built PV encoder:")
        print(f"  Hidden size: {hidden_size}")
        print(f"  Layers: {num_layers}")
        print(f"  PV image size: {pv_image_size}")
        print(f"  Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

        return model


def extract_pv_features(
    pv_encoder: nn.Module,
    pv_frames: torch.Tensor,
    pv_positions: Optional[torch.Tensor] = None,
    pv_angles: Optional[torch.Tensor] = None,
    device: str = "cuda"
) -> torch.Tensor:
    """
    Extract PV features from perspective view frames.

    Args:
        pv_encoder: PV encoder model
        pv_frames: Input frames [B, L, 3, H, W]
        pv_positions: Position coordinates [B, L, 2]
        pv_angles: Camera angles [B, L]
        device: Device for computation

    Returns:
        PV features [B, M, D]
    """
    pv_encoder.eval()
    pv_frames = pv_frames.to(device)

    if pv_positions is not None:
        pv_positions = pv_positions.to(device)
    if pv_angles is not None:
        pv_angles = pv_angles.to(device)

    with torch.no_grad():
        features = pv_encoder(pv_frames, pv_positions, pv_angles)

    return features
