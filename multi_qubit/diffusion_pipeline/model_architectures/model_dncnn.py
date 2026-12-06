import torch
import torch.nn as nn


class DnCNNLike(nn.Module):
    """
    Residual CNN denoiser.
    Predicts a residual delta and adds it to the input to get the clean output.
    in_ch=2, out_ch=2 for complex (real, imag).
    """

    def __init__(
        self,
        in_ch: int = 2,
        out_ch: int = 2,
        width: int = 64,
        num_layers: int = 17,
        use_bn: bool = True,
        act: str = "silu",
    ):
        super().__init__()
        assert num_layers >= 2
        self.act = nn.SiLU(inplace=True) if act == "silu" else nn.ReLU(inplace=True)

        layers = [nn.Conv2d(in_ch, width, kernel_size=3, padding=1), self.act]

        for _ in range(num_layers - 2):
            layers.append(nn.Conv2d(width, width, kernel_size=3, padding=1, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm2d(width, eps=1e-5, momentum=0.1))
            layers.append(self.act)

        layers.append(nn.Conv2d(width, out_ch, kernel_size=3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.net(x)
        return x + delta
