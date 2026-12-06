"""
Plain U-Net without attention mechanisms.
Pure convolutional encoder-decoder with skip connections.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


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


class ResBlock(nn.Module):
    """Residual block: GN+Act -> Conv -> GN+Act -> Conv -> skip"""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8, act: str = "silu", dropout: float = 0.0, use_1x1: bool = False):
        super().__init__()
        self.na1 = NormAct(in_ch, groups, act)
        self.conv1 = conv1x1(in_ch, out_ch) if use_1x1 else conv3x3(in_ch, out_ch)
        self.na2 = NormAct(out_ch, groups, act)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = conv1x1(out_ch, out_ch) if use_1x1 else conv3x3(out_ch, out_ch)
        self.skip = conv1x1(in_ch, out_ch) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.na1(x))
        h = self.conv2(self.drop(self.na2(h)))
        return h + self.skip(x)


class DownBlock(nn.Module):
    """Downsampling block: ResBlock -> Downsample."""

    def __init__(self, in_ch: int, out_ch: int, num_res: int = 2):
        super().__init__()
        self.res_blocks = nn.ModuleList([
            ResBlock(in_ch if i == 0 else out_ch, out_ch) for i in range(num_res)
        ])
        self.downsample = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=2, padding=1,
                                    padding_mode="reflect")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for block in self.res_blocks:
            x = block(x)
        skip = x
        x = self.downsample(x)
        return x, skip


class UpBlock(nn.Module):
    """Upsampling block: Upsample -> Concat -> ResBlock."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, num_res: int = 2):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv_up = conv3x3(in_ch, in_ch)
        self.skip_ch = skip_ch

        concat_ch = in_ch + skip_ch
        self.res_blocks = nn.ModuleList()
        self.res_blocks.append(ResBlock(concat_ch, out_ch))

        for _ in range(num_res - 1):
            self.res_blocks.append(ResBlock(out_ch, out_ch))

    def forward(self, x: torch.Tensor, skip: torch.Tensor = None) -> torch.Tensor:
        x = self.conv_up(self.upsample(x))
        if self.skip_ch > 0 and skip is not None:
            x = torch.cat([x, skip], dim=1)
        for block in self.res_blocks:
            x = block(x)
        return x


class PlainUNet(nn.Module):
    """
    Plain U-Net without attention mechanisms.

    Architecture:
    - Encoder: Downsampling stages with residual blocks
    - Bottleneck: Additional residual blocks at lowest resolution
    - Decoder: Upsampling stages with skip connections
    - Output: 1x1 conv to produce denoised output

    Args:
        in_ch: Input channels (2 for complex: real, imag)
        out_ch: Output channels (2 for complex: real, imag)
        base_ch: Base channel dimension (scales at each level)
        ch_mult: Channel multipliers for each level
        num_res_blocks: Number of residual blocks per level
        dropout: Dropout rate
    """

    def __init__(
            self,
            in_ch: int = 2,
            out_ch: int = 2,
            base_ch: int = 64,
            ch_mult: tuple[int, ...] = (1, 2, 4, 8),
            num_res_blocks: int = 2,
            dropout: float = 0.0,
    ):
        super().__init__()

        self.conv_in = conv3x3(in_ch, base_ch)

        self.down_blocks = nn.ModuleList()
        ch_in = base_ch
        encoder_channels = [base_ch]

        for i, mult in enumerate(ch_mult):
            ch_out = base_ch * mult
            self.down_blocks.append(DownBlock(ch_in, ch_out, num_res_blocks))
            encoder_channels.append(ch_out)
            ch_in = ch_out

        self.mid_blocks = nn.ModuleList([
            ResBlock(ch_in, ch_in, dropout=dropout) for _ in range(num_res_blocks)
        ])

        self.up_blocks = nn.ModuleList()
        for i in range(len(ch_mult) - 1, -1, -1):
            ch_out_dec = base_ch * ch_mult[i]

            if i == len(ch_mult) - 1:
                ch_in_dec = encoder_channels[-1]
                skip_ch = encoder_channels[-1]
            else:
                ch_in_dec = base_ch * ch_mult[i + 1]
                skip_ch = encoder_channels[i + 1]

            self.up_blocks.append(UpBlock(ch_in_dec, skip_ch, ch_out_dec, num_res_blocks))

        self.norm_out = NormAct(base_ch)
        self.conv_out = conv1x1(base_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)

        skips = []
        for down in self.down_blocks:
            h, skip = down(h)
            skips.append(skip)

        for mid in self.mid_blocks:
            h = mid(h)

        for i, up in enumerate(self.up_blocks):
            skip = skips[-(i + 1)]
            h = up(h, skip)

        h = self.norm_out(h)
        h = self.conv_out(h)
        return h


class PlainUNetLight(PlainUNet):
    """Lighter U-Net with fewer channels and layers."""

    def __init__(self, in_ch: int = 2, out_ch: int = 2):
        super().__init__(
            in_ch=in_ch,
            out_ch=out_ch,
            base_ch=48,
            ch_mult=(1, 2, 4),
            num_res_blocks=2,
            dropout=0.0,
        )


class PlainUNetAdaptive(nn.Module):
    """
    Adaptive Plain U-Net that automatically adjusts depth based on input resolution.
    Supports standard denoising, compression, and decompression tasks.
    - Compression: downsamples to min_resolution (default 2x2) without upsampling
    - Decompression: upsamples from min_resolution to target_resolution
    """

    def __init__(
            self,
            in_ch: int = 2,
            out_ch: int = 2,
            base_ch: int = 64,
            ch_mult: tuple[int, ...] = (1, 2, 4, 8),
            num_res_blocks: int = 2,
            dropout: float = 0.0,
            min_resolution: int = 2,
            target_resolution: int = None,
    ):
        super().__init__()
        self.min_resolution = min_resolution
        self.target_resolution = target_resolution
        self.base_ch_mult = ch_mult
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.base_ch = base_ch
        self.num_res_blocks = num_res_blocks
        self.dropout = dropout

        self.conv_in = conv3x3(in_ch, base_ch)
        self.norm_out = NormAct(base_ch)
        self.conv_out = conv1x1(base_ch, out_ch)

        self.down_blocks = None
        self.up_blocks = None
        self.mid_blocks = None
        self._last_input_size = None
        self._mode = None

    def _build_encoder_decoder(self, input_size: int):
        """Build encoder/decoder based on input resolution and output requirements."""
        if self.target_resolution and input_size == self.min_resolution:
            return self._build_decompression_path(input_size)

        max_stages = 0
        current_size = input_size
        while current_size > self.min_resolution:
            max_stages += 1
            current_size = current_size // 2

        num_stages = min(len(self.base_ch_mult), max_stages)
        ch_mult = self.base_ch_mult[:num_stages]

        down_blocks = nn.ModuleList()
        ch_in = self.base_ch
        encoder_channels = [self.base_ch]

        for i, mult in enumerate(ch_mult):
            ch_out = self.base_ch * mult
            down_blocks.append(DownBlock(ch_in, ch_out, self.num_res_blocks))
            encoder_channels.append(ch_out)
            ch_in = ch_out

        bottleneck_size = input_size // (2 ** num_stages)
        use_1x1_in_bottleneck = bottleneck_size <= 2

        mid_blocks = nn.ModuleList([
            ResBlock(ch_in, ch_in, dropout=self.dropout, use_1x1=use_1x1_in_bottleneck)
            for _ in range(self.num_res_blocks)
        ])

        compression_mode = (bottleneck_size == self.min_resolution)

        if compression_mode:
            up_blocks = nn.ModuleList()
        else:
            up_blocks = nn.ModuleList()
            for i in range(len(ch_mult) - 1, -1, -1):
                ch_out_dec = self.base_ch * ch_mult[i]

                if i == len(ch_mult) - 1:
                    ch_in_dec = encoder_channels[-1]
                    skip_ch = encoder_channels[-1]
                else:
                    ch_in_dec = self.base_ch * ch_mult[i + 1]
                    skip_ch = encoder_channels[i + 1]

                up_blocks.append(UpBlock(ch_in_dec, skip_ch, ch_out_dec, self.num_res_blocks))

        device = self.conv_in.weight.device
        return down_blocks.to(device), mid_blocks.to(device), up_blocks.to(device), 'compression' if compression_mode else 'standard'

    def _build_decompression_path(self, input_size: int):
        """Build decoder-only path for decompression (upsample from min to target resolution)."""
        num_stages = 0
        current_size = input_size
        while current_size < self.target_resolution:
            num_stages += 1
            current_size = current_size * 2

        ch_mult = list(reversed(self.base_ch_mult[-num_stages:]))

        down_blocks = nn.ModuleList()

        ch_in = self.base_ch
        use_1x1_in_bottleneck = input_size <= 2
        mid_blocks = nn.ModuleList([
            ResBlock(ch_in, ch_in, dropout=self.dropout, use_1x1=use_1x1_in_bottleneck)
            for _ in range(self.num_res_blocks)
        ])

        up_blocks = nn.ModuleList()
        for i, mult in enumerate(ch_mult):
            ch_out = self.base_ch * mult if i < len(ch_mult) - 1 else self.base_ch
            up_blocks.append(UpBlock(ch_in, 0, ch_out, self.num_res_blocks))
            ch_in = ch_out

        device = self.conv_in.weight.device
        return down_blocks.to(device), mid_blocks.to(device), up_blocks.to(device), 'decompression'

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-1]

        if self.down_blocks is None or self._last_input_size != input_size:
            self.down_blocks, self.mid_blocks, self.up_blocks, self._mode = self._build_encoder_decoder(input_size)
            self._last_input_size = input_size

        h = self.conv_in(x)

        skips = []
        for down in self.down_blocks:
            h, skip = down(h)
            skips.append(skip)

        for mid in self.mid_blocks:
            h = mid(h)

        if self._mode == 'decompression':
            for up in self.up_blocks:
                h = up(h, None)
        elif self._mode == 'standard':
            for i, up in enumerate(self.up_blocks):
                skip = skips[-(i + 1)]
                h = up(h, skip)

        h = self.norm_out(h)
        h = self.conv_out(h)
        return h