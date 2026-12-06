"""
Dedicated decompression architecture for [d*2, 2, 2] → [2, 2^d, 2^d]
Simplified and optimized specifically for quantum state reconstruction.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def _group_count(channels: int, max_groups: int = 32) -> int:
    g = min(max_groups, channels)
    while g > 1 and (channels % g) != 0:
        g -= 1
    return g


class ResBlock(nn.Module):
    """Residual block with group normalization."""

    def __init__(self, channels, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(_group_count(channels), channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(_group_count(channels), channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x):
        h = self.conv1(self.act(self.norm1(x)))
        h = self.conv2(self.dropout(self.act(self.norm2(h))))
        return x + h


class AttentionBlock(nn.Module):
    """Self-attention block."""

    def __init__(self, channels, num_heads=8):
        super().__init__()
        self.norm = nn.GroupNorm(_group_count(channels), channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        residual = x
        x = self.norm(x)
        x = x.reshape(B, C, H*W).permute(0, 2, 1)
        x, _ = self.attn(x, x, x)
        x = x.permute(0, 2, 1).reshape(B, C, H, W)
        return residual + x


class UpsampleBlock(nn.Module):
    """Upsampling block with residual connections."""

    def __init__(self, in_ch, out_ch, num_res_blocks=2, use_attn=False, num_heads=8):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)

        self.res_blocks = nn.ModuleList([
            ResBlock(out_ch) for _ in range(num_res_blocks)
        ])

        self.attn = AttentionBlock(out_ch, num_heads) if use_attn else None

    def forward(self, x):
        x = self.upsample(x)
        x = self.conv(x)

        for block in self.res_blocks:
            x = block(x)

        if self.attn is not None:
            x = self.attn(x)

        return x


class QuantumDecompressionNet(nn.Module):
    """
    Dedicated architecture for quantum state decompression.

    Input: [B, 2*d, 2, 2] - d local 2x2 reduced density matrices
    Output: [B, 2, 2^d, 2^d] - full 2^d x 2^d density matrix

    Strategy:
    1. Channel expansion: 2*d → high dimension (e.g., 256)
    2. Spatial upsampling: 2×2 → 2^d × 2^d through progressive upsampling
    3. Channel reduction: → 2 output channels
    """

    def __init__(
        self,
        d: int = 5,
        in_ch: int = 10,
        out_ch: int = 2,
        base_ch: int = 128,
        ch_decay: tuple = (1.0, 0.75, 0.5, 0.5, 0.25),
        num_res_blocks: int = 2,
        use_attention: tuple = (False, False, True, True, True),
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.d = d
        self.target_size = 2 ** d

        self.num_stages = d - 1

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 1),
            nn.GroupNorm(_group_count(base_ch), base_ch),
            nn.SiLU(),
            ResBlock(base_ch, dropout),
            ResBlock(base_ch, dropout),
        )

        self.up_blocks = nn.ModuleList()
        current_ch = base_ch

        for i in range(self.num_stages):
            next_ch = int(base_ch * ch_decay[min(i, len(ch_decay)-1)])
            use_attn = use_attention[min(i, len(use_attention)-1)]

            self.up_blocks.append(
                UpsampleBlock(
                    current_ch,
                    next_ch,
                    num_res_blocks=num_res_blocks,
                    use_attn=use_attn,
                    num_heads=num_heads
                )
            )
            current_ch = next_ch

        self.output = nn.Sequential(
            nn.GroupNorm(_group_count(current_ch), current_ch),
            nn.SiLU(),
            nn.Conv2d(current_ch, out_ch, 3, padding=1),
        )

    def forward(self, x):

        h = self.stem(x)

        for up_block in self.up_blocks:
            h = up_block(h)

        out = self.output(h)

        return out


if __name__ == "__main__":
    model = QuantumDecompressionNet(d=5, in_ch=10, out_ch=2)
    x = torch.randn(4, 10, 2, 2)
    y = model(x)
    print(f"Input: {x.shape}")
    print(f"Output: {y.shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
