"""Features of model A (feature schema 1), computed from the columns of bits.npz.

The Go package ``internal/feature`` is the source of truth. This module
reproduces it from the columns that m2vcdata writes (archive schema 3), so
that a model trained on them sees what the Go estimator computes from the
bitstream. Both agree up to float32 rounding (about 1e-7; the parity checks
below require at most 1e-6).

- ``features(columns, recurrent)`` computes with NumPy: per-MB channels in
  float32, logarithms and means in float64 rounded once to float32, as Go.
- ``features_torch(columns, recurrent)`` computes the same from raw column
  tensors on any device. MPS has no float64, so it computes in float32 and
  agrees with NumPy within about 1e-6 instead of bit for bit.

The non-recurrent model uses the first ``CHANNELS - 1`` channels and the first
``SCALARS - 1`` scalars (it ignores ``prop_value`` and ``prop_value_mean``).

Model B (feature schema 2, ``features_b``) inserts the pixel features that
Go wrote to pix.npz between the non-recurrent channels and scalars of schema 1
and the recurrent tail; see "model B" below.

Usage::

    python -m m2vconceal_train.features --selftest
    python -m m2vconceal_train.features parity --synthetic
    python -m m2vconceal_train.features parity --ts trim.ts --bits bits.npz \\
        [--values labels.npz --values-key label:8] [--count 200] [--seed 0]

``parity --synthetic`` builds m2vcsynth, m2vcdata and m2vcfeat with Go
(GOWORK=off, CGO_ENABLED=0) into a temporary directory, writes synthetic
streams with damage, and compares the features of every picture computed here
from m2vcdata's archive with those that m2vcfeat dumps from the Go package.
``parity --ts`` does the same for chosen pictures of a real realisation. Its
outputs are derived from a recording, so they stay under the data directory:
in a temporary directory under DATA/scratch, or under ``--keep``, which must
then be inside the data directory.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from . import common

# SCHEMA is the feature schema; BITS_SCHEMA the m2vcdata archive schema the
# columns come from.
SCHEMA = 1
BITS_SCHEMA = 3

CHANNEL_NAMES = (
    "lost", "reach_only", "frac", "max", "intra", "skipped", "coded", "fwd", "bwd", "field",
    "mvf_x", "mvf_y", "mvb_x", "mvb_y", "mvdiff", "bits", "quant",
    "src_motion", "src_intra", "src_lost", "src_damage", "prop_value",
)
SCALAR_NAMES = (
    "type_i", "type_p", "type_b", "lost_share", "reach_share", "misref_fwd", "misref_bwd",
    "distance_fwd", "distance_bwd", "activity", "activity_known", "intra_share", "bits_mean",
    "quant_mean", "src_unknown", "src_damage_mean", "prop_value_mean",
)
CHANNELS = len(CHANNEL_NAMES)
SCALARS = len(SCALAR_NAMES)

# PICTURE_COLUMNS and MB_COLUMNS are the columns of bits.npz that the features
# read: one value (or a few) per picture, and per-MB maps [N,H,W(,4)].
PICTURE_COLUMNS = ("coding_type", "misref", "distance", "activity", "activity_known", "quantiser", "src_unknown")
MB_COLUMNS = (
    "lost", "reach", "frac", "max", "intra", "skipped", "coded", "fwd", "bwd", "field", "mv", "mvdiff", "bits",
    "src_motion", "src_intra", "src_lost", "src_damage", "prop_value",
)
COLUMNS = PICTURE_COLUMNS + MB_COLUMNS

# FLAG_COLUMNS are the syntax flags, channels 4 to 9.
FLAG_COLUMNS = ("intra", "skipped", "coded", "fwd", "bwd", "field")
# CODING_B is picture_coding_type of a B picture; such a picture has two
# concealment sources, the others one (src_intra and src_lost count sources).
CODING_I, CODING_P, CODING_B = 1, 2, 3
# MAX_BITS caps the size of an MB as the int16 column does; MAX_DISTANCE caps
# the reference distances as the tracker does.
MAX_BITS = (1 << 15) - 1
MAX_DISTANCE = 127


# --- model B (feature schema 2) ----------------------------------------------------
#
# Model B takes the decoded frames besides the bitstream. Its pixel features
# are computed only in Go (internal/pixel, run by m2vcdata -frames), already
# transformed and rounded to float16, and stored in pix.npz; Python never
# recomputes them. The input layout (internal/feature.LayoutB) is: the 21
# non-recurrent channels of schema 1, the 13 pixel channels, then
# prop_value; the 16 non-recurrent scalars of schema 1, the 4 pixel
# scalars, then prop_value_mean. A non-recurrent model drops the recurrent
# tail (the last channel and scalar), as for model A, so the prefix rule
# still holds.

# MODELS are the model kinds; MODEL_A takes the bitstream features only,
# MODEL_B the decoded frames too.
MODEL_A, MODEL_B = "A", "B"
MODELS = (MODEL_A, MODEL_B)
# SCHEMA_B is the feature schema of model B.
SCHEMA_B = 2
# PIX_SCHEMA is the layout version of pix.npz (m2vcdata's pixSchema) and
# PIXEL_SCHEMA the version of the pixel features (internal/pixel.Schema).
PIX_SCHEMA = 1
PIXEL_SCHEMA = 1
# PIX_CHANNEL_NAMES and PIX_SCALAR_NAMES are internal/pixel.ChannelNames and ScalarNames.
PIX_CHANNEL_NAMES = (
    "b_max", "b_rel", "bc_max", "v_logvar", "v_gx", "v_gy",
    "c_dA1", "c_dA2", "c_dA1c", "aa", "aa_c", "comb", "comb_rel",
)
PIX_SCALAR_NAMES = ("g_dA1", "g_aa", "g_hist", "g_hist_aa")
PIX_CHANNELS = len(PIX_CHANNEL_NAMES)
PIX_SCALARS = len(PIX_SCALAR_NAMES)
# CHANNEL_NAMES_B and SCALAR_NAMES_B are the inputs of model B in order.
CHANNEL_NAMES_B = (*CHANNEL_NAMES[:-1], *PIX_CHANNEL_NAMES, CHANNEL_NAMES[-1])
SCALAR_NAMES_B = (*SCALAR_NAMES[:-1], *PIX_SCALAR_NAMES, SCALAR_NAMES[-1])
CHANNELS_B = len(CHANNEL_NAMES_B)
SCALARS_B = len(SCALAR_NAMES_B)


def check_model(model: str) -> str:
    """check_model returns model if it is a model kind, else raises ValueError."""
    if model not in MODELS:
        raise ValueError(f"model {model!r}, want one of {list(MODELS)}")
    return model


def sizes(recurrent: bool, model: str = MODEL_A) -> tuple[int, int]:
    """sizes returns the number of channels and scalars of a model of the given kind."""
    c, s = (CHANNELS, SCALARS) if check_model(model) == MODEL_A else (CHANNELS_B, SCALARS_B)
    return (c, s) if recurrent else (c - 1, s - 1)


def schema(model: str) -> int:
    """schema returns the feature schema of a model kind."""
    return SCHEMA if check_model(model) == MODEL_A else SCHEMA_B


def features_b(columns: dict[str, np.ndarray], pix: np.ndarray, pix_scalars: np.ndarray,
               recurrent: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """features_b returns the input of model B (x[N,C,H,W], s[N,S], mask) from the bits columns and pix.npz rows.

    pix is the float16 [N,13,H,W] and pix_scalars the [N,4] of the same
    pictures; they are used as they are (Go transformed and rounded them).
    """
    x, s, mask = features(columns, recurrent)
    xb = np.concatenate([x[:, :CHANNELS - 1], np.asarray(pix, np.float32), x[:, CHANNELS - 1:]], axis=1)
    sb = np.concatenate([s[:, :SCALARS - 1], np.asarray(pix_scalars, np.float32), s[:, SCALARS - 1:]], axis=1)
    return xb, sb, mask


def features_b_torch(columns: dict[str, Any], pix: Any, pix_scalars: Any, recurrent: bool):
    """features_b_torch is features_b on torch tensors on their device (see features_torch)."""
    import torch

    x, s, mask = features_torch(columns, recurrent)
    xb = torch.cat([x[:, :CHANNELS - 1], pix.to(torch.float32), x[:, CHANNELS - 1:]], 1)
    sb = torch.cat([s[:, :SCALARS - 1], pix_scalars.to(torch.float32), s[:, SCALARS - 1:]], 1)
    return xb, sb, mask


def _ssign(u: np.ndarray) -> np.ndarray:
    """_ssign maps float32 u to (-1, 1) as u/(|u|+8), in float32."""
    return u / (np.abs(u) + np.float32(8))


def features(columns: dict[str, np.ndarray], recurrent: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """features computes the channels x[N,C,H,W], scalars s[N,S] (float32) and mask[N,H,W] = lost | reach.

    columns holds the arrays of ``COLUMNS`` for N pictures, as stored in
    bits.npz (rows of the same pictures in the same order).
    """
    ct = np.asarray(columns["coding_type"]).astype(np.int64)
    lost = np.asarray(columns["lost"]) != 0
    reach = np.asarray(columns["reach"]) != 0
    n, h, w = lost.shape
    intact = ~lost
    c, sc = sizes(recurrent)
    x = np.empty((n, c, h, w), np.float32)
    zero = np.float32(0)
    x[:, 0] = lost
    x[:, 1] = reach & intact
    x[:, 2] = np.asarray(columns["frac"], np.float32)
    x[:, 3] = np.asarray(columns["max"], np.float32)
    for i, name in enumerate(FLAG_COLUMNS, 4):
        x[:, i] = (np.asarray(columns[name]) != 0) & intact
    mv = np.asarray(columns["mv"]).astype(np.float32) / np.float32(2)
    for j in range(4):
        x[:, 10 + j] = np.where(intact, _ssign(mv[..., j]), zero)
    x[:, 14] = np.where(intact, _ssign(np.asarray(columns["mvdiff"]).astype(np.float32) / np.float32(2)), zero)
    bits = np.minimum(np.asarray(columns["bits"]).astype(np.int64), MAX_BITS).clip(0)
    log_bits = np.log2(1.0 + bits.astype(np.float64))
    x[:, 15] = np.where(intact, (log_bits / 16).astype(np.float32), zero)
    quant = np.asarray(columns["quantiser"]).astype(np.int64)
    x[:, 16] = np.where(intact, (quant.astype(np.float32) / np.float32(31))[:, :, None], zero)
    r = np.asarray(columns["src_motion"], np.float32)
    x[:, 17] = r / (r + np.float32(8))
    sources = np.where(ct == CODING_B, 2, 1).astype(np.float32)[:, None, None]
    x[:, 18] = np.asarray(columns["src_intra"]).astype(np.float32) / sources
    x[:, 19] = np.asarray(columns["src_lost"]).astype(np.float32) / sources
    x[:, 20] = np.asarray(columns["src_damage"], np.float32)
    if recurrent:
        x[:, 21] = np.asarray(columns["prop_value"], np.float32)

    s = np.zeros((n, sc), np.float32)
    s[:, 0], s[:, 1], s[:, 2] = ct == CODING_I, ct == CODING_P, ct == CODING_B
    mbs = h * w
    s[:, 3] = lost.sum((1, 2)) / mbs if mbs else 0
    s[:, 4] = reach.sum((1, 2)) / mbs if mbs else 0
    misref = np.asarray(columns["misref"]).reshape(n, 2)
    s[:, 5], s[:, 6] = misref[:, 0], misref[:, 1]
    dist = np.minimum(np.abs(np.asarray(columns["distance"]).astype(np.int64).reshape(n, 2)), MAX_DISTANCE)
    s[:, 7] = dist[:, 0].astype(np.float32) / np.float32(8)
    s[:, 8] = dist[:, 1].astype(np.float32) / np.float32(8)
    activity = np.maximum(np.asarray(columns["activity"]).astype(np.int64), 0)
    s[:, 9] = (np.log2(1.0 + activity.astype(np.float64)) / 8).astype(np.float32)
    s[:, 10] = np.asarray(columns["activity_known"]) != 0
    n_intact = intact.sum((1, 2))
    some = n_intact > 0
    n_intra = ((np.asarray(columns["intra"]) != 0) & intact).sum((1, 2))
    s[:, 11] = np.where(some, n_intra / np.maximum(n_intact, 1), 0)
    bits_sum = np.where(intact, log_bits, 0.0).sum((1, 2))
    s[:, 12] = np.where(some, bits_sum / np.maximum(n_intact, 1) / 16, 0)
    rows = (quant > 0).sum(1)
    s[:, 13] = np.where(rows > 0, quant.sum(1) / np.maximum(rows, 1) / 31, 0)
    s[:, 14] = np.asarray(columns["src_unknown"]) != 0
    if mbs:
        s[:, 15] = x[:, 20].astype(np.float64).sum((1, 2)) / mbs
        if recurrent:
            s[:, 16] = x[:, 21].astype(np.float64).sum((1, 2)) / mbs
    return x, s, lost | reach


def features_torch(columns: dict[str, Any], recurrent: bool):
    """features_torch is features on torch tensors of the raw columns, on their device, in float32.

    It returns (x[N,C,H,W], s[N,S], mask[N,H,W]) as torch tensors.
    """
    import torch

    f32 = torch.float32
    ct = columns["coding_type"].to(torch.int64)
    lost = columns["lost"] != 0
    reach = columns["reach"] != 0
    n, h, w = lost.shape
    intact = ~lost
    zero = torch.zeros((), dtype=f32, device=lost.device)

    def f(t):
        return t.to(f32)

    def ssign(u):
        return u / (u.abs() + 8)

    xs = [f(lost), f(reach & intact), f(columns["frac"]), f(columns["max"])]
    xs += [f((columns[k] != 0) & intact) for k in FLAG_COLUMNS]
    mv = f(columns["mv"]) / 2
    xs += [torch.where(intact, ssign(mv[..., j]), zero) for j in range(4)]
    xs.append(torch.where(intact, ssign(f(columns["mvdiff"]) / 2), zero))
    bits = columns["bits"].to(torch.int32).clamp(0, MAX_BITS)
    log_bits = torch.log2(1 + f(bits))
    xs.append(torch.where(intact, log_bits / 16, zero))
    quant = f(columns["quantiser"])
    xs.append(torch.where(intact, (quant / 31)[:, :, None].expand(n, h, w), zero))
    r = f(columns["src_motion"])
    xs.append(r / (r + 8))
    sources = torch.where(ct == CODING_B, 2.0, 1.0).to(f32)[:, None, None]
    xs.append(f(columns["src_intra"]) / sources)
    xs.append(f(columns["src_lost"]) / sources)
    xs.append(f(columns["src_damage"]))
    if recurrent:
        xs.append(f(columns["prop_value"]))
    x = torch.stack(xs, 1)

    mbs = max(h * w, 1)
    n_intact = f(intact.sum((1, 2)))
    some = n_intact > 0
    safe = n_intact.clamp(min=1)
    misref = columns["misref"].reshape(n, 2)
    dist = columns["distance"].to(torch.int32).reshape(n, 2).abs().clamp(max=MAX_DISTANCE)
    activity = columns["activity"].to(torch.int64).clamp(min=0)
    quant_i = columns["quantiser"].to(torch.int32)
    rows = f((quant_i > 0).sum(1))
    ss = [
        f(ct == CODING_I), f(ct == CODING_P), f(ct == CODING_B),
        f(lost.sum((1, 2))) / mbs, f(reach.sum((1, 2))) / mbs,
        f(misref[:, 0]), f(misref[:, 1]),
        f(dist[:, 0]) / 8, f(dist[:, 1]) / 8,
        torch.log2(1 + f(activity)) / 8,
        f(columns["activity_known"] != 0),
        torch.where(some, f(((columns["intra"] != 0) & intact).sum((1, 2))) / safe, zero),
        torch.where(some, torch.where(intact, log_bits, zero).sum((1, 2)) / safe / 16, zero),
        torch.where(rows > 0, f(quant_i.sum(1)) / rows.clamp(min=1) / 31, zero),
        f(columns["src_unknown"] != 0),
        x[:, 20].sum((1, 2)) / mbs,
    ]
    if recurrent:
        ss.append(x[:, 21].sum((1, 2)) / mbs)
    return x, torch.stack(ss, 1), lost | reach


# --- reading bits.npz ----------------------------------------------------------


def bits_meta(path: Path | str) -> dict[str, Any]:
    """bits_meta returns the meta JSON of a bits.npz without reading its arrays."""
    with zipfile.ZipFile(path) as z, z.open("meta.npy") as f:
        data = np.lib.format.read_array(f)
    return json.loads(data.tobytes().decode())


def load_rows(path: Path | str, rows: np.ndarray, names: tuple[str, ...] = COLUMNS) -> dict[str, np.ndarray]:
    """load_rows reads the given rows (sorted, unique picture indices) of the named columns of bits.npz.

    Per-MB columns are streamed, so only the chosen rows are kept in memory.
    """
    rows = np.asarray(rows, np.int64)
    out: dict[str, np.ndarray] = {}
    with zipfile.ZipFile(path) as z:
        members = {m[:-4] for m in z.namelist() if m.endswith(".npy")}
    missing = [m for m in names if m not in members]
    if missing:
        raise ValueError(f"{path}: no columns {missing} (archive schema {bits_meta(path).get('schema')}, need {BITS_SCHEMA})")
    for name in names:
        parts = []
        for start, chunk in common.iter_npz_rows(path, name):
            sel = rows[(rows >= start) & (rows < start + len(chunk))] - start
            if sel.size:
                parts.append(chunk[sel].copy())
        out[name] = np.concatenate(parts) if parts else np.zeros((0,), np.uint8)
    return out


# --- parity --------------------------------------------------------------------


def build_tools(out_dir: Path, names: tuple[str, ...] = ("m2vcsynth", "m2vcdata", "m2vcfeat")) -> dict[str, Path]:
    """build_tools builds the named commands of training/cmd into out_dir and returns their paths."""
    env = dict(os.environ, GOWORK="off", CGO_ENABLED="0")
    paths = {}
    for name in names:
        p = out_dir / name
        subprocess.run(["go", "build", "-trimpath", "-o", str(p), f"./cmd/{name}"], cwd=common.TRAINING, env=env, check=True)
        paths[name] = p
    return paths


def compare(columns: dict[str, np.ndarray], dump: dict[str, np.ndarray], recurrent: bool = True) -> dict[str, Any]:
    """compare computes the features of columns and compares them with an m2vcfeat dump of the same pictures."""
    x, s, mask = features(columns, recurrent)
    c, sc = sizes(recurrent)
    gx, gs = dump["x"][:, :c], dump["s"][:, :sc]
    dx, ds = np.abs(x - gx), np.abs(s - gs)
    out: dict[str, Any] = {
        "pictures": int(len(x)),
        "max_abs_x": float(dx.max(initial=0)),
        "max_abs_s": float(ds.max(initial=0)),
        "mask_equal": bool(np.array_equal(mask, dump["mask"])),
        "channels": {CHANNEL_NAMES[i]: float(dx[:, i].max(initial=0)) for i in range(c)},
        "scalars": {SCALAR_NAMES[i]: float(ds[:, i].max(initial=0)) for i in range(sc)},
    }
    try:
        import torch
    except ImportError:
        return out
    tx, ts_, tm = features_torch({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in columns.items()}, recurrent)
    out["torch_cpu_max_abs_x"] = float(np.abs(tx.numpy() - gx).max(initial=0))
    out["torch_cpu_max_abs_s"] = float(np.abs(ts_.numpy() - gs).max(initial=0))
    out["torch_mask_equal"] = bool(np.array_equal(tm.numpy(), dump["mask"]))
    return out


def _load_dump(path: Path) -> dict[str, np.ndarray]:
    """_load_dump reads every array of an m2vcfeat archive."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _check(result: dict[str, Any], tolerance: float) -> bool:
    """_check reports whether a comparison is within the tolerance (1e-5 for torch, which computes in float32)."""
    ok = result["max_abs_x"] <= tolerance and result["max_abs_s"] <= tolerance and result["mask_equal"]
    if "torch_cpu_max_abs_x" in result:
        ok = ok and result["torch_mask_equal"] and max(result["torch_cpu_max_abs_x"], result["torch_cpu_max_abs_s"]) <= 1e-5
    return ok


def parity_synthetic(work: Path, tolerance: float = 1e-6) -> list[dict[str, Any]]:
    """parity_synthetic compares Go and Python features on synthetic streams; raises on a mismatch."""
    tools = build_tools(work)
    results = []
    for seed, extra, values in ((1, [], True), (2, ["-width", "11", "-height", "5", "-anchors", "5"], True), (3, [], False)):
        ts, labels = work / f"synth{seed}.ts", work / f"labels{seed}.npz"
        bits, dump = work / f"bits{seed}.npz", work / f"features{seed}.npz"
        subprocess.run([str(tools["m2vcsynth"]), "-o", str(ts), "-labels", str(labels), "-seed", str(seed), *extra], check=True)
        v = ["-values", str(labels), "-values-key", "label:8"] if values else []
        subprocess.run([str(tools["m2vcdata"]), "-i", str(ts), "-o", str(bits), *v], check=True)
        subprocess.run([str(tools["m2vcfeat"]), "-i", str(ts), "-o", str(dump), "-all", *v], check=True)
        with np.load(bits) as z:
            columns = {k: z[k] for k in COLUMNS}
            assert np.array_equal(z["decode_index"], _load_dump(dump)["decode_index"]), "picture sets differ"
        meta = bits_meta(bits)
        assert meta["schema"] == BITS_SCHEMA and meta["feature_schema"] == SCHEMA, meta
        r = compare(columns, _load_dump(dump))
        r.update(seed=seed, values=values, prop_value_max=float(columns["prop_value"].astype(np.float32).max()))
        results.append(r)
        if not _check(r, tolerance):
            raise AssertionError(f"features differ: {json.dumps(r, indent=1)}")
    return results


def choose(bits: Path, count: int, seed: int) -> np.ndarray:
    """choose draws about count displayed pictures, a third of each type, half of them with reach (seeded)."""
    with np.load(bits) as z:
        ct, displayed = z["coding_type"], z["displayed"]
    has_reach = np.zeros(len(ct), bool)
    for start, chunk in common.iter_npz_rows(bits, "reach"):
        has_reach[start:start + len(chunk)] = chunk.reshape(len(chunk), -1).any(1)
    rng = np.random.default_rng(seed)
    out = []
    for t in (CODING_I, CODING_P, CODING_B):
        for r in (True, False):
            pool = np.flatnonzero(displayed & (ct == t) & (has_reach == r))
            k = min(len(pool), count // 6)
            out += rng.choice(pool, k, replace=False).tolist()
    return np.array(sorted(out), np.int64)


def parity_real(ts: Path, bits: Path, values: Path | None, key: str | None, count: int, seed: int, work: Path,
                tolerance: float = 1e-6) -> dict[str, Any]:
    """parity_real compares Go and Python features on chosen pictures of a real realisation."""
    meta = bits_meta(bits)
    if meta.get("schema") != BITS_SCHEMA:
        raise ValueError(f"{bits} has archive schema {meta.get('schema')}, need {BITS_SCHEMA}")
    tools = build_tools(work, ("m2vcfeat",))
    rows = choose(bits, count, seed)
    with np.load(bits) as z:
        index = z["decode_index"][rows]
    (work / "index.txt").write_text("".join(f"{i}\n" for i in index))
    dump = work / "features.npz"
    v = ["-values", str(values), "-values-key", key] if values else []
    subprocess.run([str(tools["m2vcfeat"]), "-i", str(ts), "-o", str(dump), "-index", f"@{work / 'index.txt'}", *v], check=True)
    d = _load_dump(dump)
    if not np.array_equal(d["decode_index"], index):
        raise AssertionError("m2vcfeat wrote other pictures than chosen")
    r = compare(load_rows(bits, rows), d)
    r["types"] = {str(t): int((d["coding_type"] == t).sum()) for t in (CODING_I, CODING_P, CODING_B)}
    r["with_reach"] = int(d["mask"].reshape(len(rows), -1).any(1).sum())
    r["values"] = meta.get("values")
    r["ok"] = _check(r, tolerance)
    return r


# --- self-test -----------------------------------------------------------------


def _example() -> dict[str, np.ndarray]:
    """_example is the picture of internal/feature's TestCompute as bits.npz columns (one B picture, 3x2 MBs)."""
    f16 = np.float16
    c = {
        "coding_type": np.array([CODING_B], np.uint8),
        "misref": np.array([[True, False]]),
        "distance": np.array([[3, -2]], np.int8),
        "activity": np.array([255], np.int32),
        "activity_known": np.array([True]),
        "quantiser": np.array([[6, 0]], np.uint8),
        "src_unknown": np.array([True]),
        "lost": np.array([[[1, 0, 0], [0, 0, 1]]], np.uint8),
        "reach": np.array([[[1, 0, 1], [1, 0, 1]]], np.uint8),
        "frac": np.array([[[1, 0, 1 / 3], [0.5, 0, 1]]], f16),
        "max": np.array([[[1, 0, 0.7], [0.5, 0, 1]]], f16),
        "intra": np.array([[[0, 1, 0], [0, 0, 0]]], np.uint8),
        "skipped": np.array([[[0, 0, 0], [0, 1, 0]]], np.uint8),
        "coded": np.array([[[0, 1, 0], [0, 0, 0]]], np.uint8),
        "fwd": np.array([[[0, 0, 1], [1, 1, 0]]], np.uint8),
        "bwd": np.array([[[0, 0, 0], [1, 0, 0]]], np.uint8),
        "field": np.array([[[0, 0, 0], [1, 0, 0]]], np.uint8),
        "mv": np.zeros((1, 2, 3, 4), np.int16),
        "mvdiff": np.array([[[0, 0, 0], [15, 0, 0]]], np.int16),
        "bits": np.array([[[0, 100, 15], [32767, 0, 0]]], np.int16),
        "src_motion": np.array([[[13.37, 0, 0], [2, 0, 1000.3]]], f16),
        # Counts of sources: a B picture has two.
        "src_intra": np.array([[[0, 2, 1], [0, 0, 0]]], np.uint8),
        "src_lost": np.array([[[1, 0, 0], [0, 0, 2]]], np.uint8),
        "src_damage": np.array([[[1, 0, 0.5], [1, 0, 0.5]]], f16),
        "prop_value": np.array([[[0.6, 0, 1 / 3], [0.25, 0, 1]]], f16),
    }
    c["mv"][0, 0, 2] = [8, -6, 0, 0]
    c["mv"][0, 1, 0] = [3, 2, 0, -1]
    return c


def selftest() -> None:
    """selftest checks the features of the example of the Go tests against hand-computed values."""
    x, s, mask = features(_example(), recurrent=True)
    third, l101 = 0.333251953125, np.log2(101)
    want = {
        "lost": [1, 0, 0, 0, 0, 1], "reach_only": [0, 0, 1, 1, 0, 0], "frac": [1, 0, third, 0.5, 0, 1],
        "max": [1, 0, 0.7001953125, 0.5, 0, 1], "intra": [0, 1, 0, 0, 0, 0], "skipped": [0, 0, 0, 0, 1, 0],
        "coded": [0, 1, 0, 0, 0, 0], "fwd": [0, 0, 1, 1, 1, 0], "bwd": [0, 0, 0, 1, 0, 0], "field": [0, 0, 0, 1, 0, 0],
        "mvf_x": [0, 0, 4 / 12, 1.5 / 9.5, 0, 0], "mvf_y": [0, 0, -3 / 11, 1 / 9, 0, 0], "mvb_x": [0] * 6,
        "mvb_y": [0, 0, 0, -0.5 / 8.5, 0, 0], "mvdiff": [0, 0, 0, 7.5 / 15.5, 0, 0],
        "bits": [0, l101 / 16, 4 / 16, 15 / 16, 0, 0], "quant": [0, 6 / 31, 6 / 31, 0, 0, 0],
        "src_motion": [13.3671875 / 21.3671875, 0, 0, 0.2, 0, 1000.5 / 1008.5], "src_intra": [0, 1, 0.5, 0, 0, 0],
        "src_lost": [0.5, 0, 0, 0, 0, 1], "src_damage": [1, 0, 0.5, 1, 0, 0.5],
        "prop_value": [0.60009765625, 0, third, 0.25, 0, 1],
    }
    for i, name in enumerate(CHANNEL_NAMES):
        assert np.allclose(x[0, i].ravel(), want[name], rtol=0, atol=1e-7), (name, x[0, i].ravel())
    want_s = [0, 0, 1, 2 / 6, 4 / 6, 1, 0, 3 / 8, 2 / 8, 1, 1, 1 / 4, (l101 + 4 + 15) / 4 / 16, 6 / 31, 1, 0.5,
              (0.60009765625 + third + 0.25 + 1) / 6]
    assert np.allclose(s[0], want_s, rtol=0, atol=1e-7), s[0]
    assert mask[0].ravel().tolist() == [True, False, True, True, False, True]
    data = common.data_dir()
    assert inside_data(data / "scratch" / "x") and not inside_data(data / ".." / "elsewhere")
    x21, s16, _ = features(_example(), recurrent=False)
    assert x21.shape == (1, 21, 2, 3) and s16.shape == (1, 16) and np.array_equal(x21, x[:, :21])
    # Model B: the pixel features go between the base and the recurrent tail; without recurrence the tail is dropped.
    assert sizes(True, MODEL_B) == (35, 21) and sizes(False, MODEL_B) == (34, 20) and schema(MODEL_B) == 2
    assert CHANNEL_NAMES_B[20:22] == ("src_damage", "b_max") and CHANNEL_NAMES_B[-1] == "prop_value"
    assert SCALAR_NAMES_B[15:17] == ("src_damage_mean", "g_dA1") and SCALAR_NAMES_B[-1] == "prop_value_mean"
    pix = (np.arange(13 * 6, dtype=np.float32).reshape(1, 13, 2, 3) / 7).astype(np.float16)
    ps = np.array([[0.5, -1.25, 2, 3]], np.float32)
    xb, sb, mb = features_b(_example(), pix, ps, recurrent=True)
    assert xb.shape == (1, 35, 2, 3) and sb.shape == (1, 21) and np.array_equal(mb, mask)
    assert np.array_equal(xb[:, :21], x[:, :21]) and np.array_equal(xb[:, 21:34], pix.astype(np.float32))
    assert np.array_equal(xb[:, 34], x[:, 21]) and np.array_equal(sb[:, 16:20], ps) and sb[0, 20] == s[0, 16]
    xn, sn, _ = features_b(_example(), pix, ps, recurrent=False)
    assert np.array_equal(xn, xb[:, :34]) and np.array_equal(sn, sb[:, :20])
    try:
        sizes(True, "C")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown model kind accepted")
    checks = 6
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        tx, ts_, tm = features_torch({k: torch.from_numpy(v) for k, v in _example().items()}, recurrent=True)
        assert np.abs(tx.numpy() - x).max() <= 1e-6 and np.abs(ts_.numpy() - s).max() <= 1e-6
        assert np.array_equal(tm.numpy(), mask)
        tb, tsb, _ = features_b_torch({k: torch.from_numpy(v) for k, v in _example().items()}, torch.from_numpy(pix),
                                      torch.from_numpy(ps), recurrent=True)
        assert np.abs(tb.numpy() - xb).max() <= 1e-6 and np.abs(tsb.numpy() - sb).max() <= 1e-6
        checks += 1
    print(f"features selftest: {checks} checks passed")


def inside_data(path: Path) -> bool:
    """inside_data reports whether path, resolved, is inside the data directory."""
    return path.expanduser().resolve().is_relative_to(common.data_dir().expanduser().resolve())


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Features of model A from bits.npz, and their parity with Go.")
    parser.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    sub = parser.add_subparsers(dest="command")
    p = sub.add_parser("parity", help="compare with the Go features (m2vcfeat)")
    p.add_argument("--synthetic", action="store_true", help="use synthetic streams (needs Go)")
    p.add_argument("--ts", type=Path, help="trim.ts of a realisation")
    p.add_argument("--bits", type=Path, help=f"its bits.npz (archive schema {BITS_SCHEMA})")
    p.add_argument("--values", type=Path, help="the values archive bits.npz was made with, such as labels.npz")
    p.add_argument("--values-key", help="the key of the values, such as label:8")
    p.add_argument("--count", type=int, default=200, help="number of pictures to compare")
    p.add_argument("--seed", type=int, default=0, help="seed of the choice of pictures")
    p.add_argument("--keep", type=Path, help="directory for the tools and outputs (default: a temporary one, under "
                   "DATA/scratch for real data; with --ts it must be inside the data directory)")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    if args.command != "parity" or not (args.synthetic or (args.ts and args.bits)):
        parser.error("use --selftest, parity --synthetic or parity --ts TS --bits BITS")
    parent = None
    if not args.synthetic:
        if args.keep is not None and not inside_data(args.keep):
            parser.error(f"--keep {args.keep} is outside the data directory {common.data_dir()}; outputs derived "
                         "from a recording stay there")
        parent = common.data_dir() / "scratch"
        parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="m2vcfeat-", dir=parent) as tmp:
        work = args.keep or Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        if args.synthetic:
            for r in parity_synthetic(work):
                print(json.dumps({k: v for k, v in r.items() if k not in ("channels", "scalars")}))
            print("features parity (synthetic): passed")
            return 0
        r = parity_real(args.ts, args.bits, args.values, args.values_key, args.count, args.seed, work)
        print(json.dumps(r, indent=1))
        return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(_main())
