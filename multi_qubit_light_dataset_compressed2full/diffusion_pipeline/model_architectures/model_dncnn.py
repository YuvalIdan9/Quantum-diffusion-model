import torch
import torch.nn as nn
import torch.nn.functional as F


class DnCNNLike(nn.Module):
    """
    Residual CNN denoiser with support for compression.
    For standard denoising: predicts residual delta and adds to input.
    For compression (out_ch != in_ch): direct prediction with downsampling.
    """

    def __init__(
        self,
        in_ch: int = 2,
        out_ch: int = 2,
        width: int = 64,
        num_layers: int = 17,
        use_bn: bool = True,
        act: str = "silu",
        target_resolution: int = 2,
    ):
        super().__init__()
        assert num_layers >= 2
        self.act = nn.SiLU(inplace=True) if act == "silu" else nn.ReLU(inplace=True)
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.target_resolution = target_resolution
        self.compression_mode = (out_ch != in_ch)

        layers = [nn.Conv2d(in_ch, width, kernel_size=3, padding=1), self.act]

        if self.compression_mode:
            self.resize_layers = None
            num_processing_layers = max(num_layers - 2 - 4, 2)
        else:
            num_processing_layers = num_layers - 2

        for _ in range(num_processing_layers):
            layers.append(nn.Conv2d(width, width, kernel_size=3, padding=1, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm2d(width, eps=1e-5, momentum=0.1))
            layers.append(self.act)

        layers.append(nn.Conv2d(width, out_ch, kernel_size=3, padding=1))
        self.net = nn.Sequential(*layers)

    def _build_resize_layers(self, input_size: int, device):
        """Build resize layers to reach target resolution."""
        if input_size == self.target_resolution:
            return nn.Identity().to(device)

        layers = []
        if input_size > self.target_resolution:
            current_size = input_size
            while current_size > self.target_resolution:
                layers.append(
                    nn.Conv2d(self.out_ch, self.out_ch, kernel_size=3, stride=2, padding=1, padding_mode='reflect')
                )
                layers.append(self.act)
                current_size = current_size // 2
        else:
            current_size = input_size
            while current_size < self.target_resolution:
                layers.append(nn.Upsample(scale_factor=2, mode='nearest'))
                layers.append(nn.Conv2d(self.out_ch, self.out_ch, kernel_size=3, padding=1, padding_mode='reflect'))
                layers.append(self.act)
                current_size = current_size * 2

        return nn.Sequential(*layers).to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)

        if self.compression_mode:
            if self.resize_layers is None:
                input_size = x.shape[-1]
                self.resize_layers = self._build_resize_layers(input_size, x.device)

            out = self.resize_layers(out)
            return out
        else:
            return x + out
