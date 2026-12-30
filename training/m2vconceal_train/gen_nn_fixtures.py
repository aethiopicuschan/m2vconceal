"""Generate the parity fixtures of models A and B in testdata/nn (synthetic data only).

Each case is a model of kind A or B (model.py) with random weights (a fixed seed per case), random
inputs and the outputs of the PyTorch model on the CPU in float32. The Go test
internal/nn/fixture_test.go runs the same inputs through internal/nn and
compares within 1e-5. Nothing here is derived from recordings.

Files (see testdata/nn/README.md):

* ``fixtures.json``: the manifest; per case the model kind, the weights
  file, the data file, the grid size, the number of samples and the arrays of the data file
  (name, dtype, shape, byte offset).
* ``headers.json``: JSON headers that internal/nn and export.decode must
  both accept or both reject (see header_cases).
* ``<case>.m2vcnn``: the weights file (export.py format).
* ``<case>.bin``: the arrays concatenated, little endian: x ``<f2``
  [N,Cin,H,W] (inputs are drawn as float16 values to keep the files small),
  s ``<f4`` [N,S], mask ``|u1`` [N,H,W], z ``<f4`` [N,H,W] (logits) and p
  ``<f4`` [N,H,W] (p = sigmoid(z) * mask).

Run from the training directory::

    python -m m2vconceal_train.gen_nn_fixtures           # write testdata/nn
    python -m m2vconceal_train.gen_nn_fixtures --check   # compare with the committed files
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import common, export
from .model import DEFAULT_DILATIONS, KIND_B, Model, make

# OUT is the fixture directory of the repository.
OUT = common.REPO / "testdata" / "nn"
# FORMAT names the manifest format.
FORMAT = "m2vconceal nn fixtures 1"
# META is the meta object of every fixture weights file.
META = {
    "data": "synthetic: random weights, no training data",
    "decoder": "none",
    "tsfixer_commit": "none",
    "fold": "none",
    "git_commit": "none",
    "created": "2026-12-18",
    "generator": "training/m2vconceal_train/gen_nn_fixtures.py",
}
# THRESHOLD is the operating point stored in the fixture headers.
THRESHOLD = 0.5
# GAIN scales the uniform bound of the weights (not of the biases) beyond
# PyTorch's default initialisation, so that the logits spread over a few
# units and the sigmoid is tested away from 0.5. The head bias is then
# shifted so that the mean logit over the case's inputs is 0.
GAIN = 1.6


@dataclass(frozen=True)
class Case:
    """Case is one fixture: a model and a set of input samples."""

    # name is the file stem.
    name: str
    # seed seeds the weights and the inputs.
    seed: int
    # channels, scalars and width are Cin, S and C.
    channels: int
    scalars: int
    width: int
    # dilations of the blocks.
    dilations: tuple[int, ...]
    # height and grid_width are the grid size in macroblocks.
    height: int
    grid_width: int
    # samples is the number of input samples.
    samples: int
    # kind is the model kind, "A" or "B" (the header key "model").
    kind: str = "A"


# CASES are the fixtures: small grids, grids smaller than the dilation, a
# width and channel counts that are no multiple of four, and a full picture;
# then models of kind B with the input sizes of feature schema 2, without and
# with recurrence (34/20 and 35/21). The B weights are also those of the
# root package's tests and benchmarks of EstimateFrame.
CASES = (
    Case("c8-9x7", 1, 21, 16, 8, (1, 2), 7, 9, 3),
    Case("c24-9x7", 2, 22, 17, 24, DEFAULT_DILATIONS, 7, 9, 2),
    Case("c10-5x13", 3, 22, 17, 10, (1, 3, 1), 13, 5, 2),
    Case("c24-90x68", 4, 21, 16, 24, DEFAULT_DILATIONS, 68, 90, 1),
    Case("b8-9x7", 5, *KIND_B.sizes(False), 8, (1, 2), 7, 9, 2, kind="B"),
    Case("b24-9x7", 6, *KIND_B.sizes(True), 24, DEFAULT_DILATIONS, 7, 9, 2, kind="B"),
)


def random_model(case: Case, rng: np.random.Generator) -> Model:
    """random_model returns a model of the case with weights uniform within +-GAIN/sqrt(fan-in).

    Biases are uniform within +-1/sqrt(fan-in), as PyTorch initialises them.
    """
    model = make(case.kind, case.channels, case.scalars, case.width, case.dilations)
    state = {}
    fan_in = 1
    for name, v in model.state_dict().items():
        if v.dim() > 1:
            fan_in = v[0].numel()
        bound = (GAIN if v.dim() > 1 else 1.0) / np.sqrt(fan_in)
        state[name] = torch.from_numpy(rng.uniform(-bound, bound, size=tuple(v.shape)).astype(np.float32))
    model.load_state_dict(state)
    return model.eval()


def random_inputs(case: Case, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """random_inputs returns x (float16 values: every third channel 0/1, others in [-1, 1]), s in [0, 1] and a mask."""
    n, h, w = case.samples, case.height, case.grid_width
    x = rng.uniform(-1, 1, size=(n, case.channels, h, w))
    flags = rng.integers(0, 2, size=x.shape)
    x[:, ::3] = flags[:, ::3]
    x = x.astype(np.float16)
    s = rng.uniform(0, 1, size=(n, case.scalars)).astype(np.float32)
    mask = rng.integers(0, 4, size=(n, h, w)) != 0
    return x, s, mask


def build(case: Case) -> tuple[bytes, bytes, list[dict]]:
    """build returns the weights file, the data file and the array list of a case."""
    rng = np.random.Generator(np.random.PCG64(case.seed))
    model = random_model(case, rng)
    x, s, mask = random_inputs(case, rng)
    xt, st, mt = torch.from_numpy(x.astype(np.float32)), torch.from_numpy(s), torch.from_numpy(mask)
    with torch.no_grad():
        _, z = model(xt, st, mt)
        model.head.bias -= z.mean()
        p, z = model(xt, st, mt)
    arrays = [
        ("x", x.astype("<f2")),
        ("s", s.astype("<f4")),
        ("mask", mask.astype("|u1")),
        ("z", z.numpy().astype("<f4")),
        ("p", p.numpy().astype("<f4")),
    ]
    data, listing = b"", []
    for name, a in arrays:
        listing.append({"name": name, "dtype": a.dtype.str, "shape": list(a.shape), "offset": len(data)})
        data += np.ascontiguousarray(a).tobytes()
    return export.encode(model, THRESHOLD, META), data, listing


# HEADERS_FORMAT names the format of headers.json.
HEADERS_FORMAT = "m2vconceal nn headers 1"
# HEADER_MODEL is the hyperparameters of the model of headers.json.
HEADER_MODEL = {"channels": 3, "scalars": 2, "width": 5, "dilations": [1, 2]}


def header_cases() -> dict:
    """header_cases returns headers.json: JSON headers that internal/nn and export.py must both accept or both reject.

    Every header belongs to the model HEADER_MODEL, whose files hold "values"
    float32 values; each invalid case changes one thing of the valid header.
    """
    tensors = export.expected_tensors(**HEADER_MODEL)  # type: ignore[arg-type]
    base: dict = {
        "model": "A",
        "feature_schema": 1,
        **HEADER_MODEL,
        "threshold": 0.5,
        "label_threshold": 8,
        "tensors": [{"name": n, "shape": sh} for n, sh in tensors],
        "meta": {"data": "header cases"},
    }

    def dump(h: dict) -> str:
        return json.dumps(h, ensure_ascii=False, separators=(",", ":"))

    raw = dump(base)
    cases: list[tuple[str, str, bool]] = []

    def add(name: str, header: str, valid: bool = False) -> None:
        cases.append((name, header, valid))

    def changed(name: str, key: str, value: object, valid: bool = False) -> None:
        h = json.loads(raw)
        h[key] = value
        add(name, dump(h), valid)

    def raw_value(name: str, key: str, text: str) -> None:
        # The placeholder lets a value be any JSON text, valid or not.
        h = json.loads(raw)
        h[key] = "\x00placeholder"
        add(name, dump(h).replace(json.dumps("\x00placeholder"), text))

    def tensor(name: str, i: int, entry: object) -> None:
        h = json.loads(raw)
        h["tensors"][i] = entry
        add(name, dump(h))

    add("valid", raw, True)
    add("valid, other key order and spaces", json.dumps(dict(reversed(list(base.items()))), indent=1), True)
    changed("valid integer thresholds", "threshold", 1, True)
    changed("valid zero label threshold", "label_threshold", 0, True)
    changed("valid largest dilation", "dilations", [1 << 16, 1], True)
    changed("valid largest feature schema", "feature_schema", 2**31 - 1, True)
    changed("valid empty meta", "meta", {}, True)
    changed("valid nested meta", "meta", {"a": [1, 2.5, None, True, {"b": "\U0001f600"}], "c": 1e300}, True)
    raw_value("valid escaped surrogate pair", "meta", '{"s":"\\ud83d\\ude00"}')
    cases[-1] = (cases[-1][0], cases[-1][1], True)

    add("empty", "")
    add("not an object", "[]")
    add("trailing value", raw + " {}")
    add("trailing brace", raw + "}")
    add("trailing brackets", raw + "}}]")
    add("trailing comma", raw[:-1] + ",}")
    add("duplicate key", '{"width":5,' + raw[1:])
    add("key in other case besides", '{"CHANNELS":3,' + raw[1:])
    add("key only in other case", raw.replace('"channels":', '"Channels":'))
    add("unknown key", '{"comment":"x",' + raw[1:])
    for key in base:
        h = json.loads(raw)
        del h[key]
        add(f"missing {key}", dump(h))
        changed(f"null {key}", key, None)
    changed("valid model B", "model", "B", True)
    h = json.loads(raw)
    h["model"], h["feature_schema"] = "B", 2
    add("valid model B of feature schema 2", dump(h), True)
    changed("model C", "model", "C")
    changed("model in lower case", "model", "b")
    changed("model empty", "model", "")
    changed("model list", "model", ["B"])
    changed("model number", "model", 1)
    changed("feature schema 0", "feature_schema", 0)
    changed("feature schema too large", "feature_schema", 2**31)
    changed("feature schema fraction", "feature_schema", 1.5)
    raw_value("feature schema 1.0", "feature_schema", "1.0")
    raw_value("feature schema 1e0", "feature_schema", "1e0")
    changed("feature schema true", "feature_schema", True)
    changed("feature schema string", "feature_schema", "1")
    changed("channels 0", "channels", 0)
    changed("channels 4097", "channels", 4097)
    changed("channels true", "channels", True)
    changed("scalars -1", "scalars", -1)
    changed("width 4097", "width", 4097)
    raw_value("width 5.0", "width", "5.0")
    changed("no dilations", "dilations", [])
    changed("dilation 0", "dilations", [0, 2])
    changed("dilation too large", "dilations", [(1 << 16) + 1, 1])
    raw_value("dilation 1.0", "dilations", "[1.0,2]")
    changed("dilation true", "dilations", [True, 2])
    changed("dilations not a list", "dilations", 1)
    changed("threshold 1.5", "threshold", 1.5)
    changed("threshold -0.5", "threshold", -0.5)
    changed("threshold true", "threshold", True)
    changed("threshold string", "threshold", "0.5")
    raw_value("threshold NaN", "threshold", "NaN")
    raw_value("threshold 1e400", "threshold", "1e400")
    changed("label threshold -1", "label_threshold", -1)
    changed("label threshold false", "label_threshold", False)
    raw_value("label threshold Infinity", "label_threshold", "Infinity")
    raw_value("label threshold 1e400", "label_threshold", "1e400")
    changed("tensors not a list", "tensors", 5)
    changed("tensors empty", "tensors", [])
    tensor("tensor entry number", 0, 1)
    tensor("tensor entry null", 0, None)
    tensor("tensor entry extra key", 3, {"name": "film.2.bias", "shape": [10], "dtype": "float32"})
    tensor("tensor entry missing shape", 3, {"name": "film.2.bias"})
    tensor("tensor entry missing name", 3, {"shape": [10]})
    tensor("tensor name number", 3, {"name": 7, "shape": [10]})
    tensor("tensor shape 10.0", 3, {"name": "film.2.bias", "shape": [10.0]})
    tensor("tensor shape true", len(tensors) - 1, {"name": "head.bias", "shape": [True]})
    tensor("tensor renamed", 2, {"name": "film.1.weight", "shape": [10, 32]})
    tensor("tensor reshaped", 4, {"name": "stem.weight", "shape": [3, 5]})
    tensor("tensor entry duplicate key", 3, None)
    cases[-1] = (cases[-1][0], cases[-1][1].replace("null", '{"name":"film.2.bias","name":"film.2.bias","shape":[10]}', 1), False)
    changed("meta list", "meta", [1])
    changed("meta string", "meta", "x")
    raw_value("meta duplicate key", "meta", '{"a":1,"a":1}')
    raw_value("meta NaN", "meta", '{"a":NaN}')
    raw_value("meta 1e400", "meta", '{"a":1e400}')
    raw_value("meta huge integer", "meta", '{"a":1' + "0" * 400 + "}")
    raw_value("meta unpaired surrogate", "meta", '{"a":"\\ud800"}')
    raw_value("meta unpaired surrogate key", "meta", '{"\\udc00":1}')
    return {
        "format": HEADERS_FORMAT,
        "generator": "training/m2vconceal_train/gen_nn_fixtures.py",
        "values": sum(int(np.prod(sh)) for _, sh in tensors),
        "cases": [{"name": n, "header": h, "valid": v} for n, h, v in cases],
    }


def manifest(listings: dict[str, list[dict]]) -> dict:
    """manifest returns the manifest of all cases."""
    return {
        "format": FORMAT,
        "generator": "training/m2vconceal_train/gen_nn_fixtures.py",
        "cases": [
            {
                "name": c.name,
                "model": c.kind,
                "weights": f"{c.name}.m2vcnn",
                "data": f"{c.name}.bin",
                "height": c.height,
                "grid_width": c.grid_width,
                "samples": c.samples,
                "arrays": listings[c.name],
            }
            for c in CASES
        ],
    }


def check(out: Path) -> int:
    """check regenerates every case and compares it with the files in out; it returns the exit status."""
    status = 0
    listings = {}
    for c in CASES:
        weights, data, listing = build(c)
        listings[c.name] = listing
        if not (out / f"{c.name}.m2vcnn").is_file() or not (out / f"{c.name}.bin").is_file():
            print(f"{c.name}: files missing")
            status = 1
            continue
        if (out / f"{c.name}.m2vcnn").read_bytes() != weights:
            print(f"{c.name}: weights differ")
            status = 1
        old = (out / f"{c.name}.bin").read_bytes()
        if len(old) != len(data):
            print(f"{c.name}: data size differs")
            status = 1
            continue
        # Inputs must match exactly; outputs may differ in the last bits
        # between PyTorch versions.
        for a in listing:
            n = int(np.prod(a["shape"]))
            got = np.frombuffer(data, a["dtype"], n, a["offset"]).astype(np.float64)
            want = np.frombuffer(old, a["dtype"], n, a["offset"]).astype(np.float64)
            diff = float(np.abs(got - want).max()) if n else 0.0
            limit = 1e-6 if a["name"] in ("z", "p") else 0.0
            if diff > limit:
                print(f"{c.name}: {a['name']} differs by {diff:.3g}")
                status = 1
    if json.loads((out / "fixtures.json").read_text()) != manifest(listings):
        print("fixtures.json differs")
        status = 1
    if json.loads((out / "headers.json").read_text()) != header_cases():
        print("headers.json differs")
        status = 1
    print("fixtures match" if status == 0 else "fixtures differ")
    return status


def main(argv: list[str] | None = None) -> int:
    """main is the command-line entry point."""
    parser = argparse.ArgumentParser(description="Generate the parity fixtures of models A and B (synthetic).")
    parser.add_argument("--out", type=Path, default=OUT, help="fixture directory (default: testdata/nn)")
    parser.add_argument("--check", action="store_true", help="compare with the existing files instead of writing")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.check:
        return check(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    listings = {}
    for c in CASES:
        weights, data, listing = build(c)
        (args.out / f"{c.name}.m2vcnn").write_bytes(weights)
        (args.out / f"{c.name}.bin").write_bytes(data)
        listings[c.name] = listing
        z = np.frombuffer(data, "<f4", c.samples * c.height * c.grid_width, listing[3]["offset"])
        print(f"{c.name}: {len(weights)} + {len(data)} bytes, logits in [{z.min():.3f}, {z.max():.3f}]")
    (args.out / "fixtures.json").write_text(json.dumps(manifest(listings), indent=1) + "\n")
    (args.out / "headers.json").write_text(json.dumps(header_cases(), indent=1, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
