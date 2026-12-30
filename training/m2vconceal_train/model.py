"""Models A and B: small convolutional networks over the macroblock grid.

Model A takes the features of the bitstream (feature schema 1, features.py).
Model B takes those and the pixel features of the decoded frames that the Go
package internal/pixel computes (feature schema 2: the non-recurrent channels
of schema 1, then the 13 pixel channels, then the recurrent channel
prop_value; the non-recurrent scalars of schema 1, then the 4 pixel scalars,
then the recurrent scalar; see internal/feature.LayoutB). Both have the same
architecture; KINDS describes their inputs, and the header key "model" of a
weights file names the kind (export.py).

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
feature schema; for both kinds the recurrent tail comes last, so a model
without recurrence takes the prefix without it). The Go side expects exactly
Cin and S values.

Run ``python -m m2vconceal_train.model --selftest`` for the synthetic checks.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

# DEFAULT_DILATIONS are the dilations of the residual blocks unless the
# header says otherwise.
DEFAULT_DILATIONS = (1, 2, 4, 8, 16, 1)
# FILM_HIDDEN is the number of hidden units of the FiLM network.
FILM_HIDDEN = 32
# PIXEL_CHANNELS and PIXEL_SCALARS are the numbers of per-MB channels and
# per-picture scalars of the pixel features (internal/pixel, schema 1), as
# m2vcdata writes them to pix.npz.
PIXEL_CHANNELS = 13
PIXEL_SCALARS = 4


@dataclass(frozen=True)
class Kind:
    """Kind describes the input of a model kind: its feature schema and its numbers of channels and scalars.

    channels and scalars count the whole input, the recurrent tail of length
    1 included (internal/feature.Layout); a model without recurrence takes
    one channel and one scalar fewer.
    """

    # name is the header value of "model".
    name: str
    # feature_schema is the header value of "feature_schema".
    feature_schema: int
    # channels and scalars are the sizes of the input with recurrence.
    channels: int
    scalars: int

    def sizes(self, recurrent: bool) -> tuple[int, int]:
        """sizes returns the numbers of channels and scalars of a model of the kind with or without recurrence."""
        return (self.channels, self.scalars) if recurrent else (self.channels - 1, self.scalars - 1)


# The counts of schema 1 are those of features.py (22 channels, 17 scalars);
# the selftest checks them, without importing it here.
# KIND_A is model A: the features of the bitstream (feature schema 1).
KIND_A = Kind("A", 1, 22, 17)
# KIND_B is model B: those and the pixel features (feature schema 2).
KIND_B = Kind("B", 2, KIND_A.channels + PIXEL_CHANNELS, KIND_A.scalars + PIXEL_SCALARS)
# KINDS maps the header value of "model" to its kind.
KINDS = {k.name: k for k in (KIND_A, KIND_B)}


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


class Model(nn.Module):
    """Model is the network of the module docstring, of model kind A or B."""

    def __init__(
        self,
        channels: int,
        scalars: int,
        width: int = 24,
        dilations: Sequence[int] = DEFAULT_DILATIONS,
        kind: str = KIND_A.name,
    ) -> None:
        """__init__ creates a model of the kind (a key of KINDS) with Cin = channels, S = scalars and C = width.

        The kind does not restrict Cin and S, so that small synthetic models
        can be made for tests; the Go Estimator checks them against the
        kind's feature schema. The modules are registered in file order, so
        state_dict() lists the parameters in the order of the weights file.
        """
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"unknown model kind {kind!r}, want one of {sorted(KINDS)}")
        if channels < 1 or scalars < 1 or width < 1 or not dilations or min(dilations) < 1:
            raise ValueError(f"invalid hyperparameters {channels=} {scalars=} {width=} {dilations=}")
        self.kind = kind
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


class ModelA(Model):
    """ModelA is a Model of kind A, taking the features of the bitstream."""

    def __init__(
        self, channels: int, scalars: int, width: int = 24, dilations: Sequence[int] = DEFAULT_DILATIONS
    ) -> None:
        """__init__ creates a model of kind A with Cin = channels, S = scalars and C = width."""
        super().__init__(channels, scalars, width, dilations, KIND_A.name)


class ModelB(Model):
    """ModelB is a Model of kind B, taking the features of the bitstream and of the decoded frames."""

    def __init__(
        self, channels: int, scalars: int, width: int = 24, dilations: Sequence[int] = DEFAULT_DILATIONS
    ) -> None:
        """__init__ creates a model of kind B with Cin = channels, S = scalars and C = width."""
        super().__init__(channels, scalars, width, dilations, KIND_B.name)


def make(kind: str, channels: int, scalars: int, width: int = 24,
         dilations: Sequence[int] = DEFAULT_DILATIONS) -> Model:
    """make returns a model of the kind (ModelA or ModelB) with the given hyperparameters."""
    if kind not in KINDS:
        raise ValueError(f"unknown model kind {kind!r}, want one of {sorted(KINDS)}")
    cls = ModelA if kind == KIND_A.name else ModelB
    return cls(channels, scalars, width, dilations)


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
    selftest_kinds()
    print("model selftest: passed")


def selftest_kinds() -> None:
    """selftest_kinds checks the kinds against features.py and that both kinds share the architecture."""
    from . import features

    assert ModelA(3, 2, 4, (1,)).kind == "A" and Model(3, 2, 4, (1,)).kind == "A"
    assert KIND_A.sizes(True) == features.sizes(True) and KIND_A.sizes(False) == features.sizes(False)
    assert KIND_A.feature_schema == features.SCHEMA == 1
    assert KIND_B.sizes(True) == (35, 21) and KIND_B.sizes(False) == (34, 20) and KIND_B.feature_schema == 2
    torch.manual_seed(3)
    a = make("A", 5, 3, 6, (1, 2))
    b = make("B", 5, 3, 6, (1, 2))
    assert isinstance(a, ModelA) and isinstance(b, ModelB) and (a.kind, b.kind) == ("A", "B")
    assert {k: v.shape for k, v in a.state_dict().items()} == {k: v.shape for k, v in b.state_dict().items()}
    b.load_state_dict(a.state_dict())
    x, s = torch.randn(1, 5, 3, 4), torch.rand(1, 3)
    with torch.no_grad():
        assert torch.equal(a(x, s)[0], b(x, s)[0])
    for bad in (lambda: make("C", 5, 3), lambda: Model(5, 3, kind="b")):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("unknown kind accepted")


def main(argv: list[str] | None = None) -> int:
    """main is the command-line entry point."""
    parser = argparse.ArgumentParser(description="Models A and B of m2vconceal.")
    parser.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
