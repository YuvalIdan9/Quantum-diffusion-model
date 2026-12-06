from __future__ import annotations
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F



def conv3x3(in_ch: int, out_ch: int, *, stride: int = 1, bias: bool = True) -> nn.Module:
    return nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1,
                     padding_mode="reflect", bias=bias)


def conv1x1(in_ch: int, out_ch: int, *, bias: bool = True) -> nn.Module:
    return nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias)


class NormAct(nn.Module):
    """GroupNorm + activation. Kept minimal and robust."""
    def __init__(self, ch: int, groups: int = 8, act: str = "silu"):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=min(groups, ch), num_channels=ch, eps=1e-5, affine=True)
        if act == "silu":
            self.act = nn.SiLU(inplace=True)
        elif act == "relu":
            self.act = nn.ReLU(inplace=True)
        else:
            raise ValueError(f"Unsupported activation: {act}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(x))


class ResBlock(nn.Module):
    """
    Simple residual block:
      GN+Act -> Conv3x3 -> GN+Act -> Conv3x3 -> skip (1x1 if channels change)
    """
    def __init__(self, in_ch: int, out_ch: int, *, groups: int = 8, act: str = "silu", dropout: float = 0.0):
        super().__init__()
        self.na1 = NormAct(in_ch, groups, act)
        self.conv1 = conv3x3(in_ch, out_ch)
        self.na2 = NormAct(out_ch, groups, act)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = conv3x3(out_ch, out_ch)
        self.skip = conv1x1(in_ch, out_ch) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.na1(x))
        h = self.conv2(self.drop(self.na2(h)))
        return h + self.skip(x)


class Downsample(nn.Module):
    """Stride-2 conv keeps aliasing controlled; no custom pooling."""
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1, padding_mode="reflect")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Upsample(nn.Module):
    """Nearest neighbor upsample + 3x3 conv (stable, fast, simple)."""
    def __init__(self, ch: int):
        super().__init__()
        self.conv = conv3x3(ch, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class AttentionBlockMHA(nn.Module):
    """
    Spatial self-attention using PyTorch's built-in MultiheadAttention (batch_first=True).
    - Flattens HxW -> sequence (N=H*W), applies MHA, reshapes back.
    - Residual connection included.
    """
    def __init__(self, ch: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=min(8, ch), num_channels=ch, eps=1e-5, affine=True)
        self.mha = nn.MultiheadAttention(embed_dim=ch, num_heads=num_heads, dropout=dropout, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        y = self.norm(x).permute(0, 2, 3, 1).reshape(b, h * w, c)
        z, _ = self.mha(y, y, y, need_weights=False)
        z = z.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        return x + z


class DenoiseUNet(nn.Module):
    def __init__(self, in_ch=2, out_ch=2, base_ch=48):
        super().__init__()
        self.down1 = ResBlock(in_ch, base_ch)
        self.down2 = ResBlock(base_ch, base_ch * 2)
        self.down3 = ResBlock(base_ch * 2, base_ch * 4)
        self.mid = AttentionBlockMHA(base_ch * 4)
        self.up3 = ResBlock(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.up2 = ResBlock(base_ch * 2 + base_ch, base_ch)
        self.out = nn.Conv2d(base_ch, out_ch, 3, padding=1)

    def forward(self, x):
        s1 = self.down1(x)
        s2 = self.down2(F.avg_pool2d(s1, 2))
        s3 = self.down3(F.avg_pool2d(s2, 2))
        h = self.mid(s3)
        h = F.interpolate(h, scale_factor=2)
        h = self.up3(torch.cat([h, s2], dim=1))
        h = F.interpolate(h, scale_factor=2)
        h = self.up2(torch.cat([h, s1], dim=1))
        return self.out(h)


