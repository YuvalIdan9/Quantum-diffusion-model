"""
Enhanced U-Net with multi-head attention and positional encodings.
Incorporates best practices for attention-based denoising architectures.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def conv3x3(in_ch: int, out_ch: int, stride: int = 1, bias: bool = True) -> nn.Module:
    return nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1,
                     padding_mode="reflect", bias=bias)


def conv1x1(in_ch: int, out_ch: int, bias: bool = True) -> nn.Module:
    return nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias)


class NormAct(nn.Module):
    """GroupNorm + activation."""

    def __init__(self, ch: int, groups: int = 8, act: str = "silu"):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=min(groups, ch), num_channels=ch, eps=1e-5, affine=True)
        self.act = nn.SiLU(inplace=True) if act == "silu" else nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(x))


class PositionalEncoding2D(nn.Module):
    """
    2D sinusoidal positional encoding.
    Generates learnable or fixed positional embeddings for spatial locations.
    """

    def __init__(self, channels: int, max_size: int = 256, learnable: bool = False):
        super().__init__()
        self.channels = channels
        self.learnable = learnable

        if learnable:
            self.pos_enc = nn.Parameter(torch.randn(1, channels, max_size, max_size) * 0.02)
        else:
            pos_enc = self._generate_sinusoidal_encoding(channels, max_size, max_size)
            self.register_buffer('pos_enc', pos_enc.unsqueeze(0))

    def _generate_sinusoidal_encoding(self, channels: int, height: int, width: int) -> torch.Tensor:
        """Generate fixed sinusoidal positional encoding."""
        pe = torch.zeros(channels, height, width)

        d_model = channels // 2

        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) *
                             -(math.log(10000.0) / d_model))

        pos_h = torch.arange(0, height, dtype=torch.float).view(-1, 1)
        pos_w = torch.arange(0, width, dtype=torch.float).view(1, -1)

        num_pairs = len(div_term)

        for i in range(num_pairs):
            if 2 * i < d_model:
                pe[2 * i, :, :] = torch.sin(pos_h * div_term[i]).expand(height, width)
            if 2 * i + 1 < d_model:
                pe[2 * i + 1, :, :] = torch.cos(pos_h * div_term[i]).expand(height, width)

        for i in range(num_pairs):
            if d_model + 2 * i < channels:
                pe[d_model + 2 * i, :, :] = torch.sin(pos_w * div_term[i]).expand(height, width)
            if d_model + 2 * i + 1 < channels:
                pe[d_model + 2 * i + 1, :, :] = torch.cos(pos_w * div_term[i]).expand(height, width)

        return pe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input."""
        B, C, H, W = x.shape
        return x + self.pos_enc[:, :, :H, :W]


class ResBlock(nn.Module):
    """
    Residual block with pre-activation design.
    """

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8, act: str = "silu", dropout: float = 0.0):
        super().__init__()
        self.na1 = NormAct(in_ch, groups, act)
        self.conv1 = conv3x3(in_ch, out_ch)
        self.na2 = NormAct(out_ch, groups, act)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = conv3x3(out_ch, out_ch)
        self.skip = conv1x1(in_ch, out_ch, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.na1(x))
        h = self.conv2(self.drop(self.na2(h)))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """
    Multi-head self-attention block with positional encoding and layer normalization.
    Implements efficient spatial self-attention for feature maps.
    """

    def __init__(self, ch: int, num_heads: int = 8, dropout: float = 0.0, use_pos_enc: bool = True,
                 max_pos_size: int = 256):
        super().__init__()
        assert ch % num_heads == 0, f"channels {ch} must be divisible by num_heads {num_heads}"

        self.use_pos_enc = use_pos_enc
        self.norm = nn.GroupNorm(num_groups=min(8, ch), num_channels=ch, eps=1e-5)

        if use_pos_enc:
            self.pos_enc = PositionalEncoding2D(ch, max_size=max_pos_size, learnable=False)

        self.mha = nn.MultiheadAttention(
            embed_dim=ch,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
            bias=True,
        )

        self.ffn = nn.Sequential(
            nn.LayerNorm(ch),
            nn.Linear(ch, ch * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ch * 4, ch),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        residual = x
        x = self.norm(x)

        if self.use_pos_enc:
            x = self.pos_enc(x)

        x = x.permute(0, 2, 3, 1).reshape(B, H * W, C)

        attn_out, _ = self.mha(x, x, x, need_weights=False)

        attn_out = attn_out + self.ffn(attn_out)

        x = attn_out.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()

        return residual + x


class DownBlock(nn.Module):
    """Downsampling block with residual blocks."""

    def __init__(self, in_ch: int, out_ch: int, num_res: int = 2, use_attention: bool = False, num_heads: int = 8,
                 max_pos_size: int = 256):
        super().__init__()
        self.res_blocks = nn.ModuleList([
            ResBlock(in_ch if i == 0 else out_ch, out_ch) for i in range(num_res)
        ])

        self.attention = AttentionBlock(out_ch, num_heads, max_pos_size=max_pos_size) if use_attention else None

        self.downsample = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=2, padding=1,
                                    padding_mode="reflect")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for block in self.res_blocks:
            x = block(x)

        if self.attention is not None:
            x = self.attention(x)

        skip = x
        x = self.downsample(x)
        return x, skip


class UpBlock(nn.Module):
    """Upsampling block with optional skip connections."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, num_res: int = 2,
                 use_attention: bool = False, num_heads: int = 8, max_pos_size: int = 256):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv_up = conv3x3(in_ch, in_ch)
        self.skip_ch = skip_ch

        self.res_blocks = nn.ModuleList([
            ResBlock(in_ch + skip_ch if i == 0 else out_ch, out_ch) for i in range(num_res)
        ])

        self.attention = AttentionBlock(out_ch, num_heads, max_pos_size=max_pos_size) if use_attention else None

    def forward(self, x: torch.Tensor, skip: torch.Tensor = None) -> torch.Tensor:
        x = self.conv_up(self.upsample(x))
        if self.skip_ch > 0 and skip is not None:
            x = torch.cat([x, skip], dim=1)

        for block in self.res_blocks:
            x = block(x)

        if self.attention is not None:
            x = self.attention(x)

        return x


class UNetAttentionEnhanced(nn.Module):
    """
    Enhanced U-Net with multi-head attention and positional encodings.

    Key features:
    - Positional encodings in attention blocks for spatial awareness
    - Multi-head self-attention at multiple resolutions
    - Feed-forward networks in attention blocks
    - Residual connections throughout
    - Group normalization for stable training

    Args:
        in_ch: Input channels (2 for complex: real, imag)
        out_ch: Output channels (2 for complex: real, imag)
        img_size: Input image size (determines positional encoding size)
        base_ch: Base channel dimension
        ch_mult: Channel multipliers for each resolution level
        num_res_blocks: Number of residual blocks per level
        attention_resolutions: Indices of resolutions where attention is applied
        num_heads: Number of attention heads
        dropout: Dropout rate
        use_pos_enc_input: Whether to add positional encoding to input
    """

    def __init__(
            self,
            in_ch: int = 2,
            out_ch: int = 2,
            img_size: int = 256,
            base_ch: int = 64,
            ch_mult: tuple[int, ...] = (1, 2, 4, 8),
            num_res_blocks: int = 2,
            attention_resolutions: tuple[int, ...] = (1, 2, 3),
            num_heads: int = 8,
            dropout: float = 0.0,
            use_pos_enc_input: bool = True,
            target_resolution: int = None,
    ):
        super().__init__()

        self.use_pos_enc_input = use_pos_enc_input
        self.out_ch = out_ch
        self.in_ch = in_ch
        self.img_size = img_size
        self.target_resolution = target_resolution if target_resolution else 2
        self.base_ch = base_ch
        self.ch_mult = ch_mult
        self.num_res_blocks = num_res_blocks
        self.num_heads = num_heads
        self.dropout = dropout
        self.attention_resolutions = attention_resolutions

        if in_ch != out_ch and img_size > 2:
            self.mode = 'compression'
        elif in_ch != out_ch and img_size == 2:
            self.mode = 'decompression'
        else:
            self.mode = 'standard'

        if use_pos_enc_input:
            self.input_pos_enc = PositionalEncoding2D(in_ch, max_size=img_size, learnable=True)

        self.conv_in = conv3x3(in_ch, base_ch)

        if self.mode == 'decompression':
            self._build_decompression_arch()
        else:
            self._build_standard_arch()

    def _build_standard_arch(self):
        """Build standard or compression architecture."""
        self.down_blocks = nn.ModuleList()
        ch = self.base_ch
        skip_channels = [self.base_ch]

        for i, mult in enumerate(self.ch_mult):
            next_ch = self.base_ch * mult
            use_attn = i in self.attention_resolutions
            self.down_blocks.append(
                DownBlock(ch, next_ch, self.num_res_blocks, use_attn, self.num_heads, max_pos_size=self.img_size)
            )
            skip_channels.append(next_ch)
            ch = next_ch

        self.mid_blocks = nn.ModuleList([
            ResBlock(ch, ch, dropout=self.dropout),
            AttentionBlock(ch, self.num_heads, self.dropout, use_pos_enc=True, max_pos_size=self.img_size),
            ResBlock(ch, ch, dropout=self.dropout),
        ])

        self.up_blocks = nn.ModuleList()

        for i in range(len(self.ch_mult), 0, -1):
            skip_ch = skip_channels[i]
            decoder_out_ch = skip_channels[i - 1]
            use_attn = (i - 1) in self.attention_resolutions

            self.up_blocks.append(
                UpBlock(
                    in_ch=ch,
                    skip_ch=skip_ch,
                    out_ch=decoder_out_ch,
                    num_res=self.num_res_blocks,
                    use_attention=use_attn,
                    num_heads=self.num_heads,
                    max_pos_size=self.img_size
                )
            )
            ch = decoder_out_ch

        self.norm_out = NormAct(self.base_ch)
        self.conv_out = conv1x1(self.base_ch, self.out_ch)

        if self.mode == 'compression':
            bottleneck_ch = self.base_ch * self.ch_mult[-1]
            self.compression_norm = NormAct(bottleneck_ch)
            self.compression_conv = conv1x1(bottleneck_ch, self.out_ch)

    def _build_decompression_arch(self):
        """Build decompression architecture (decoder-only, upsample from 2x2 to target)."""
        self.down_blocks = nn.ModuleList()

        ch = self.base_ch
        self.mid_blocks = nn.ModuleList([
            ResBlock(ch, ch, dropout=self.dropout),
            AttentionBlock(ch, self.num_heads, self.dropout, use_pos_enc=True, max_pos_size=2),
            ResBlock(ch, ch, dropout=self.dropout),
        ])

        num_stages = 0
        current_size = self.img_size
        while current_size < self.target_resolution:
            num_stages += 1
            current_size = current_size * 2

        ch_mult_reversed = list(reversed(self.ch_mult[-num_stages:]))
        self.up_blocks = nn.ModuleList()

        for i, mult in enumerate(ch_mult_reversed):
            ch_out = self.base_ch * mult if i < len(ch_mult_reversed) - 1 else self.base_ch
            use_attn = (len(ch_mult_reversed) - i - 1) in self.attention_resolutions

            self.up_blocks.append(
                UpBlock(
                    in_ch=ch,
                    skip_ch=0,
                    out_ch=ch_out,
                    num_res=self.num_res_blocks,
                    use_attention=use_attn,
                    num_heads=self.num_heads,
                    max_pos_size=self.target_resolution
                )
            )
            ch = ch_out

        self.norm_out = NormAct(self.base_ch)
        self.conv_out = conv1x1(self.base_ch, self.out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_pos_enc_input:
            x = self.input_pos_enc(x)

        h = self.conv_in(x)

        skips = [h]
        for down in self.down_blocks:
            h, skip = down(h)
            skips.append(skip)

        for mid in self.mid_blocks:
            h = mid(h)

        if self.mode == 'compression':
            h = self.compression_norm(h)
            h = self.compression_conv(h)

            while h.shape[-1] > self.target_resolution:
                h = F.avg_pool2d(h, kernel_size=2, stride=2)

            return h
        elif self.mode == 'decompression':
            for up in self.up_blocks:
                h = up(h, None)

            h = self.norm_out(h)
            return self.conv_out(h)
        else:
            for up in self.up_blocks:
                skip = skips.pop()
                h = up(h, skip)

            h = self.norm_out(h)
            return self.conv_out(h)


class UNetAttentionEnhancedLight(UNetAttentionEnhanced):
    """Lighter variant with fewer channels and attention layers."""

    def __init__(self, in_ch: int = 2, out_ch: int = 2, img_size: int = 256):
        super().__init__(
            in_ch=in_ch,
            out_ch=out_ch,
            img_size=img_size,
            base_ch=48,
            ch_mult=(1, 2, 4),
            num_res_blocks=2,
            attention_resolutions=(2,),
            num_heads=8,
            dropout=0.0,
            use_pos_enc_input=True,
        )