"""
Vision Transformer-based denoiser for quantum states.
Patches the input, applies transformer blocks, reconstructs output.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PatchEmbed(nn.Module):
    """Split image into patches and embed them."""

    def __init__(self, img_size: int = 128, patch_size: int = 8, in_ch: int = 2, embed_dim: int = 384):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        return x


class TransformerBlock(nn.Module):
    """Standard transformer block: LayerNorm -> MHA -> LayerNorm -> MLP."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)

        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False)
        x = x + attn_out

        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformerDenoiser(nn.Module):
    """
    Vision Transformer for quantum state denoising.

    Architecture:
    1. Patch embedding with learnable positional encoding
    2. Stack of transformer blocks with self-attention
    3. Patch reconstruction to output image

    Args:
        in_ch: Input channels (2 for complex: real, imag)
        out_ch: Output channels (2 for complex: real, imag)
        img_size: Input image size (assumed square)
        patch_size: Size of patches
        embed_dim: Embedding dimension
        depth: Number of transformer blocks
        num_heads: Number of attention heads
        mlp_ratio: Ratio of mlp hidden dim to embedding dim
        dropout: Dropout rate
    """

    def __init__(
            self,
            in_ch: int = 2,
            out_ch: int = 2,
            img_size: int = 128,
            patch_size: int = 8,
            embed_dim: int = 384,
            depth: int = 12,
            num_heads: int = 8,
            mlp_ratio: float = 4.0,
            dropout: float = 0.1,
            keep_input_spatial: bool = True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2

        self.patch_embed = PatchEmbed(img_size, patch_size, in_ch, embed_dim)

        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

        self.head = nn.Linear(embed_dim, patch_size * patch_size * out_ch)

        self.img_size = img_size
        self.out_ch = out_ch
        self.keep_input_spatial = keep_input_spatial

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        orig_h, orig_w = H, W

        if H != self.img_size or W != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)

        x = self.patch_embed(x)

        x = x + self.pos_embed

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        x = self.head(x)

        n_patches_per_side = self.img_size // self.patch_size
        x = x.reshape(B, n_patches_per_side, n_patches_per_side,
                      self.patch_size, self.patch_size, self.out_ch)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        x = x.reshape(B, self.out_ch, self.img_size, self.img_size)

        if self.keep_input_spatial and (orig_h != self.img_size or orig_w != self.img_size):
            x = x[:, :, :orig_h, :orig_w]

        return x


class VisionTransformerDenoiserLight(VisionTransformerDenoiser):
    """Lighter ViT variant with fewer parameters."""

    def __init__(self, in_ch: int = 2, out_ch: int = 2, img_size: int = 128):
        super().__init__(
            in_ch=in_ch,
            out_ch=out_ch,
            img_size=img_size,
            patch_size=8,
            embed_dim=256,
            depth=8,
            num_heads=8,
            mlp_ratio=3.0,
            dropout=0.1,
        )
