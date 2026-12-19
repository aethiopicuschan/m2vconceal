"""Model A: a small convolutional network over the macroblock grid.

The architecture is fixed and must match the Go inference in internal/nn
exactly; only the hyperparameters (input channels Cin, scalars S, width C and
the dilations) vary and are stored in the header of the weights file (see
export.py). For one picture with inputs x [Cin,H,W] and scalars s [S]::

    f = Linear(S->32) -> ReLU -> Linear(32->2C)          ; gamma, beta = split(f)
    h = ReLU(Conv1x1(Cin->C)(x) * (1 + gamma) + beta)
    for d in dilations:
        u = DepthwiseConv3x3(C, dilation=d, padding=d)(h)
        h = h + ReLU(Conv1x1(C->C)(u))
    r = mean of h over the columns of each row, broadcast to [C,H,W]
    z = Conv1x1(2C->1)(concat(h, r))
    p = sigmoid(z) * mask

Every convolution has a bias and zero padding; everything is float32. The 1x1
convolutions keep their weights as matrices [out, in], so that the parameter
names and shapes are those of the weights file:

    film.0.weight [32,S], film.0.bias [32], film.2.weight [2C,32], film.2.bias [2C]
    stem.weight [C,Cin], stem.bias [C]
    blocks.i.dw.weight [C,1,3,3], blocks.i.dw.bias [C]
    blocks.i.pw.weight [C,C], blocks.i.pw.bias [C]
    head.weight [1,2C], head.bias [1]

Inputs may carry more channels or scalars than the model uses: the model takes
the first Cin channels and the first S scalars (prefix semantics of the
feature schema). The Go side expects exactly Cin and S values.

Run ``python -m m2vconceal_train.model --selftest`` for the synthetic checks.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

# DEFAULT_DILATIONS are the dilations of the residual blocks unless the
# header says otherwise.
DEFAULT_DILATIONS = (1, 2, 4, 8, 16, 1)
# FILM_HIDDEN is the number of hidden units of the FiLM network.
FILM_HIDDEN = 32


class Pointwise(nn.Module):
    """Pointwise is a 1x1 convolution with its weight kept as a matrix [out, in]."""

    def __init__(self, cin: int, cout: int) -> None:
        """__init__ creates the parameters with PyTorch's default Conv2d initialisation."""
        super().__init__()
        self.weight = nn.Parameter(torch.empty(cout, cin))
        self.bias = nn.Parameter(torch.empty(cout))
        bound = 1 / math.sqrt(cin)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """forward applies the convolution to x [N, in, H, W]."""
        return F.conv2d(x, self.weight[:, :, None, None], self.bias)


class Block(nn.Module):
    """Block is a residual block: dilated depthwise 3x3, pointwise, ReLU, add."""

    def __init__(self, width: int, dilation: int) -> None:
        """__init__ creates the convolutions of a block of width channels."""
        super().__init__()
        self.dw = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation, groups=width, bias=True)
        self.pw = Pointwise(width, width)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """forward returns h + ReLU(pw(dw(h)))."""
        return h + F.relu(self.pw(self.dw(h)))


class ModelA(nn.Module):
    """ModelA is the network of the module docstring."""

    def __init__(
        self, channels: int, scalars: int, width: int = 24, dilations: Sequence[int] = DEFAULT_DILATIONS
    ) -> None:
        """__init__ creates a model with Cin = channels, S = scalars and C = width.

        The modules are registered in file order, so state_dict() lists the
        parameters in the order of the weights file.
        """
        super().__init__()
        if channels < 1 or scalars < 1 or width < 1 or not dilations or min(dilations) < 1:
            raise ValueError(f"invalid hyperparameters {channels=} {scalars=} {width=} {dilations=}")
        self.channels = channels
        self.scalars = scalars
        self.width = width
        self.dilations = tuple(int(d) for d in dilations)
        self.film = nn.Sequential(nn.Linear(scalars, FILM_HIDDEN), nn.ReLU(), nn.Linear(FILM_HIDDEN, 2 * width))
        self.stem = Pointwise(channels, width)
        self.blocks = nn.ModuleList(Block(width, d) for d in self.dilations)
        self.head = Pointwise(2 * width, 1)

    def hyperparameters(self) -> dict[str, object]:
        """hyperparameters returns the header keys that define the architecture."""
        return {
            "channels": self.channels,
            "scalars": self.scalars,
            "width": self.width,
            "dilations": list(self.dilations),
        }

    def forward(
        self, x: torch.Tensor, s: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """forward returns (p, z) for x [N,>=Cin,H,W], s [N,>=S] and mask [N,H,W] (bool, or None).

        z [N,H,W] are the logits (use them with BCE-with-logits for training);
        p = sigmoid(z), set to 0 where mask is False.
        """
        x = x[:, : self.channels]
        s = s[:, : self.scalars]
        gamma, beta = self.film(s).split(self.width, dim=1)
        h = F.relu(self.stem(x) * (1 + gamma[:, :, None, None]) + beta[:, :, None, None])
        for block in self.blocks:
            h = block(h)
        r = h.mean(dim=3, keepdim=True).expand_as(h)
        z = self.head(torch.cat((h, r), dim=1))[:, 0]
        p = torch.sigmoid(z)
        if mask is not None:
            p = p * mask.to(p.dtype)
        return p, z


def selftest() -> None:
    """selftest checks the parameter names and shapes, the output shapes and the row-mean head."""
    torch.manual_seed(0)
    m = ModelA(channels=5, scalars=3, width=6, dilations=(1, 2))
    shapes = {k: list(v.shape) for k, v in m.state_dict().items()}
    want = {
        "film.0.weight": [32, 3],
        "film.0.bias": [32],
        "film.2.weight": [12, 32],
        "film.2.bias": [12],
        "stem.weight": [6, 5],
        "stem.bias": [6],
        "blocks.0.dw.weight": [6, 1, 3, 3],
        "blocks.0.dw.bias": [6],
        "blocks.0.pw.weight": [6, 6],
        "blocks.0.pw.bias": [6],
        "blocks.1.dw.weight": [6, 1, 3, 3],
        "blocks.1.dw.bias": [6],
        "blocks.1.pw.weight": [6, 6],
        "blocks.1.pw.bias": [6],
        "head.weight": [1, 12],
        "head.bias": [1],
    }
    assert shapes == want and list(shapes) == list(want), shapes
    x = torch.randn(2, 7, 4, 9)
    s = torch.rand(2, 4)
    mask = torch.rand(2, 4, 9) > 0.3
    p, z = m(x, s, mask)
    assert p.shape == z.shape == (2, 4, 9)
    assert torch.equal(p[~mask], torch.zeros_like(p[~mask]))
    assert torch.allclose(p[mask], torch.sigmoid(z)[mask])
    # Extra channels and scalars beyond the prefix are ignored.
    p2, _ = m(x[:, :5], s[:, :3], mask)
    assert torch.equal(p, p2)
    # A plain re-implementation of the head and of the FiLM stem.
    with torch.no_grad():
        gamma, beta = m.film(s[:, :3]).split(6, dim=1)
        h = torch.einsum("oi,nihw->nohw", m.stem.weight, x[:, :5]) + m.stem.bias[None, :, None, None]
        h = torch.relu(h * (1 + gamma[:, :, None, None]) + beta[:, :, None, None])
        for b in m.blocks:
            h = b(h)
        r = h.mean(dim=3, keepdim=True).expand_as(h)
        z2 = torch.einsum("c,nchw->nhw", m.head.weight[0, :6], h)
        z2 = z2 + torch.einsum("c,nchw->nhw", m.head.weight[0, 6:], r) + m.head.bias[0]
    assert torch.allclose(z, z2, atol=1e-5), (z - z2).abs().max()
    print("model selftest: passed")


def main(argv: list[str] | None = None) -> int:
    """main is the command-line entry point."""
    parser = argparse.ArgumentParser(description="Model A of m2vconceal.")
    parser.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
