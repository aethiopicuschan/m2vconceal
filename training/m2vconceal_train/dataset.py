"""Fold-aware batches of whole pictures from the training cache (cache.py).

A fold names the recordings to train on:

- a fold of the registry (registry.folds(); the first is the default):
  registry.fold_train(fold), every labelled recording that the fold neither
  tests on nor excludes (a fold may exclude other-network recordings of its
  held-out series, which are the same programme, so it can train on fewer
  recordings than "everything outside the test series");
- ``all``: every labelled recording (the shipped model).

Within the training recordings, the inner validation is the tail of each
recording: the pictures whose PTS lies in the last ``val_fraction`` (15%) of
the clean trim in decode order. The cut is a position of the clean trim, so it
is the same for every realisation of a recording. The ``buffer`` (30)
pictures before the cut (2 GOPs) are dropped from training. With
``holdout=False`` nothing is held out and every cached picture trains (for
the final model, with an epoch count fixed in advance).

Batches are lists of whole pictures. Batches gathers them from the
memory-mapped planes on background threads (numpy releases the GIL while it
copies), and to_device moves a batch to the device and decodes it there into
the bits.npz columns that ``features.features_torch`` takes. ``inputs``
returns the model inputs x, s, the mask S = lost | reach and the labels y.
The recurrent flag selects the channel and scalar prefix (features.sizes);
for a recurrent model prop_value comes from the value source of the run
(``label``: teacher-forced labels of bits.npz; another name: a source added
with ``cache values``).

Model B (``model="B"``) also reads the pixel features of the cache (``cache
pix``) and trains and validates only on the pictures where the estimator
would run it (b_ok: displayed, non-empty S, the frames of the picture and of
its two anchors present and of the right size); its inputs are
features.features_b_torch (feature schema 2). Model A ignores the pixel
features and keeps every picture, as before.

Usage (from the training directory)::

    python -m m2vconceal_train.dataset --selftest
    python -m m2vconceal_train.dataset describe [--fold <fold>] [--model B]
    python -m m2vconceal_train.dataset check --fold <fold> --count 32   # torch on device vs numpy features
    python -m m2vconceal_train.dataset bench --fold <fold> --batch 32 --batches 100
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import cache, features, registry

# FOLD_ALL trains on every labelled recording.
FOLD_ALL = "all"
# VAL_FRACTION is the share of each training recording (decode order of the
# clean trim) held out at its end for inner validation.
VAL_FRACTION = 0.15
# BUFFER is the number of pictures before the cut dropped from training (2 GOPs).
BUFFER = 30


def folds() -> tuple[str, ...]:
    """folds returns the folds of train.py: the registry's folds and FOLD_ALL."""
    return (*registry.folds(), FOLD_ALL)


def check_fold(fold: str | None) -> str:
    """check_fold returns fold, or the registry's first fold for None; it raises KeyError for an unknown fold."""
    if fold is None:
        return registry.default_fold()
    names = folds()
    if fold not in names:
        raise KeyError(f"unknown fold {fold!r} (want one of {list(names)})")
    return fold


def fold_recordings(fold: str) -> list[str]:
    """fold_recordings returns the training recordings of a fold."""
    if fold == FOLD_ALL:
        return [r.rec_id for r in registry.training_recordings()]
    return [r.rec_id for r in registry.fold_train(fold)]


@dataclass
class Part:
    """Part is the cache of one realisation, memory-mapped."""

    # rec_id is the recording.
    rec_id: str
    # k is the realisation number.
    k: int
    # manifest is the cache manifest.
    manifest: dict[str, Any]
    # planes is planes.npy, int16 [M, P, H, W], memory-mapped.
    planes: np.ndarray
    # prop is prop_<values>.npy, float16 [M, H, W], memory-mapped (None if not needed).
    prop: np.ndarray | None
    # pictures holds the per-picture arrays of pictures.npz.
    pictures: dict[str, np.ndarray]
    # pix is pix.npy, float16 [M, 13, H, W], memory-mapped (None: not opened, model A).
    pix: np.ndarray | None = None
    # pix_pictures holds b_ok, has_frame [M] and pix_scalars [M, 4] of pix_pictures.npz (None: not opened).
    pix_pictures: dict[str, np.ndarray] | None = None

    @property
    def size(self) -> int:
        """size returns the number of cached pictures."""
        return int(self.planes.shape[0])


def open_part(rec_id: str, k: int, values: str | None, data: Path | None = None, pix: bool = False) -> Part:
    """open_part memory-maps the cache of a realisation; values names the prop source (None: none).

    pix also opens the pixel features of model B, which must be current
    (cache.pix_stale_reason).
    """
    why = cache.stale_reason(rec_id, k, data)
    if why:
        raise RuntimeError(f"cache of {rec_id} r{k} is not current ({why}); run python -m m2vconceal_train.cache build")
    d = cache.cache_dir(rec_id, k, data)
    m = cache.read_manifest(d)
    assert m is not None
    if m["planes"] != list(cache.PLANES):
        raise RuntimeError(f"{d}: planes {m['planes']} differ from {cache.PLANES}")
    prop = None
    if values is not None:
        if values not in m["values"]:
            raise RuntimeError(f"{d}: no value source {values!r} (have {sorted(m['values'])}); run cache values")
        prop = np.load(d / m["values"][values]["file"], mmap_mode="r")
    with np.load(d / "pictures.npz") as z:
        pictures = {key: z[key] for key in z.files}
    part = Part(rec_id, k, m, np.load(d / "planes.npy", mmap_mode="r"), prop, pictures)
    if pix:
        why = cache.pix_stale_reason(rec_id, k, data)
        if why:
            raise RuntimeError(f"pixel features of {rec_id} r{k} are not current ({why}); run the pipeline step pix "
                               "and python -m m2vconceal_train.cache pix")
        part.pix = np.load(d / m["pix"]["file"], mmap_mode="r")
        with np.load(d / m["pix"]["pictures"]) as z:
            part.pix_pictures = {key: z[key] for key in z.files}
    return part


def b_ok(part: Part) -> np.ndarray:
    """b_ok returns, per cached picture of a part opened with pix, whether model B runs for it."""
    if part.pix_pictures is None:
        raise RuntimeError(f"{part.rec_id} r{part.k}: the pixel features are not opened")
    return part.pix_pictures["b_ok"].astype(bool)


def inner_split(part: Part, val_fraction: float, buffer: int) -> tuple[np.ndarray, np.ndarray]:
    """inner_split returns the training and validation picture indices of a part (by clean-trim position)."""
    cut = int(np.floor((1 - val_fraction) * part.manifest["clean_pictures"]))
    pos = part.pictures["position"]
    return np.flatnonzero(pos < cut - buffer), np.flatnonzero(pos >= cut)


@dataclass
class Split:
    """Split is the training and validation pictures of a fold."""

    # fold is the fold name.
    fold: str
    # parts are the realisations of the fold's training recordings.
    parts: list[Part]
    # train holds (part, picture) pairs [n, 2] of the training pictures.
    train: np.ndarray
    # val holds (part, picture) pairs [n, 2] of the inner validation.
    val: np.ndarray
    # params are the split parameters (val_fraction, buffer, holdout, values, model).
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def model(self) -> str:
        """model returns the model kind the split is made for (A unless the params say B)."""
        return self.params.get("model", features.MODEL_A)

    @property
    def grid(self) -> tuple[int, int]:
        """grid returns the MB grid (H, W) shared by every part."""
        return tuple(self.parts[0].manifest["grid"])  # type: ignore[return-value]

    def describe(self) -> dict[str, Any]:
        """describe returns the recordings, sizes and cache manifests of the split, for the run's data manifest."""
        per = []
        for j, p in enumerate(self.parts):
            tr = self.train[self.train[:, 0] == j, 1]
            va = self.val[self.val[:, 0] == j, 1]
            per.append({
                "rec_id": p.rec_id, "k": p.k, "cached": p.size, "train": int(tr.size), "val": int(va.size),
                "train_mbs_s": int(p.pictures["n_s"][tr].sum()), "val_mbs_s": int(p.pictures["n_s"][va].sum()),
                "train_pos_s": int(p.pictures["n_pos_s"][tr].sum()), "val_pos_s": int(p.pictures["n_pos_s"][va].sum()),
                "cache_built": p.manifest["built"], "cache_sources": p.manifest["sources"],
                "values": p.manifest["values"].get(self.params.get("values") or "", None),
            })
            if self.model == features.MODEL_B:
                per[-1]["b_ok"] = int(b_ok(p).sum())
                per[-1]["pix"] = {key: v for key, v in p.manifest["pix"].items() if key != "transformed"}
        return {
            "fold": self.fold,
            "recordings": sorted({p.rec_id for p in self.parts}),
            "params": self.params,
            "grid": list(self.grid),
            "train_pictures": int(len(self.train)),
            "val_pictures": int(len(self.val)),
            "train_mbs_s": sum(x["train_mbs_s"] for x in per),
            "val_mbs_s": sum(x["val_mbs_s"] for x in per),
            "train_pos_s": sum(x["train_pos_s"] for x in per),
            "val_pos_s": sum(x["val_pos_s"] for x in per),
            "parts": per,
        }


def load_split(fold: str, values: str | None, val_fraction: float = VAL_FRACTION, buffer: int = BUFFER,
               holdout: bool = True, data: Path | None = None, recordings: list[str] | None = None,
               model: str = features.MODEL_A) -> Split:
    """load_split opens the caches of a fold and splits them.

    values names the prop source (None for non-recurrent models).
    recordings restricts the fold's recordings (for smoke runs). For model B
    the pixel features are opened and only b_ok pictures are kept.
    """
    if fold not in folds():
        raise KeyError(f"unknown fold {fold}")
    recs = fold_recordings(fold)
    if recordings:
        outside = set(recordings) - set(recs)
        if outside:
            raise ValueError(f"recordings {sorted(outside)} are not training recordings of fold {fold}")
        recs = [r for r in recs if r in recordings]
    pix = features.check_model(model) == features.MODEL_B
    parts = [open_part(rec, k, values, data, pix) for rec in recs for k in range(registry.REALISATIONS)]
    return make_split(fold, parts, values, val_fraction, buffer, holdout, model)


def value_weights(parts: list[Part], values: str | None) -> str | None:
    """value_weights returns the weights digest that every part's value source was made with.

    Sources added by predvalues.py record the SHA-256 of the weights that
    predicted them; all parts must agree, so that a run never mixes the
    predictions of two models. Returns None for the label source, without
    a source, or when no part records a digest (sources added by hand).
    """
    if values is None or values == cache.LABEL_VALUES:
        return None
    digests = {p.manifest["values"][values].get("weights_sha256") for p in parts}
    if len(digests) != 1:
        raise ValueError(f"value source {values!r} comes from different weights in different parts: "
                         f"{sorted(str(d) for d in digests)}; rerun predvalues")
    return digests.pop()


def make_split(fold: str, parts: list[Part], values: str | None, val_fraction: float = VAL_FRACTION,
               buffer: int = BUFFER, holdout: bool = True, model: str = features.MODEL_A) -> Split:
    """make_split splits opened parts into training and inner-validation pictures (see load_split).

    The split of model B keeps the b_ok pictures of the same cut (the cut
    and the buffer are positions of the clean trim, as for model A).
    """
    grids = {tuple(p.manifest["grid"]) for p in parts}
    if len(grids) != 1:
        raise ValueError(f"the caches have several MB grids {grids}; batches need one")
    train, val = [], []
    for j, p in enumerate(parts):
        if holdout:
            tr, va = inner_split(p, val_fraction, buffer)
        else:
            tr, va = np.arange(p.size), np.zeros(0, np.int64)
        if features.check_model(model) == features.MODEL_B:
            ok = b_ok(p)
            tr, va = tr[ok[tr]], va[ok[va]]
        train.append(np.stack([np.full(tr.size, j), tr], 1))
        val.append(np.stack([np.full(va.size, j), va], 1))
    params = {"val_fraction": val_fraction, "buffer": buffer, "holdout": holdout, "values": values,
              "values_weights_sha256": value_weights(parts, values),
              "recordings": list(dict.fromkeys(p.rec_id for p in parts))}
    if model != features.MODEL_A:
        # Model A's params stay as they were, so that its data manifests do not change.
        params["model"] = model
    return Split(fold, parts, np.concatenate(train).astype(np.int64), np.concatenate(val).astype(np.int64), params)


# --- host batches -------------------------------------------------------------------


@dataclass
class HostBatch:
    """HostBatch is a batch of pictures gathered into host memory."""

    # index holds the (part, picture) pairs [B, 2], in batch order.
    index: np.ndarray
    # planes is int16 [B, P, H, W].
    planes: np.ndarray
    # prop is float16 [B, H, W], or None.
    prop: np.ndarray | None
    # pictures holds the per-picture columns of features.PICTURE_COLUMNS (and the metadata), [B, ...].
    pictures: dict[str, np.ndarray]
    # pix is float16 [B, 13, H, W] and pix_scalars float32 [B, 4] (model B), or None.
    pix: np.ndarray | None = None
    pix_scalars: np.ndarray | None = None


# PICTURE_KEYS are the pictures.npz arrays carried in a batch.
PICTURE_KEYS = (*features.PICTURE_COLUMNS, "pts", "decode_index", "pattern", "position")


def gather(parts: list[Part], index: np.ndarray, with_prop: bool, with_pix: bool = False) -> HostBatch:
    """gather copies the pictures of index (pairs) from the memory maps; reads are sorted per part.

    with_pix also copies the pixel features (the parts must be opened with pix).
    """
    index = np.asarray(index, np.int64)
    order = np.lexsort((index[:, 1], index[:, 0]))
    index = index[order]
    p0 = parts[int(index[0, 0])]
    b = len(index)
    planes = np.empty((b, *p0.planes.shape[1:]), np.int16)
    prop = np.empty((b, *p0.planes.shape[2:]), np.float16) if with_prop else None
    pics = {key: np.empty((b, *p0.pictures[key].shape[1:]), p0.pictures[key].dtype) for key in PICTURE_KEYS}
    pix = pix_scalars = None
    if with_pix:
        if p0.pix is None or p0.pix_pictures is None:
            raise RuntimeError(f"{p0.rec_id} r{p0.k}: the pixel features are not opened")
        pix = np.empty((b, *p0.pix.shape[1:]), np.float16)
        pix_scalars = np.empty((b, p0.pix_pictures["pix_scalars"].shape[1]), np.float32)
    for j in np.unique(index[:, 0]).tolist():
        sel = np.flatnonzero(index[:, 0] == j)
        rows = index[sel, 1]
        part = parts[j]
        planes[sel] = np.take(part.planes, rows, axis=0)
        if prop is not None:
            assert part.prop is not None
            prop[sel] = np.take(part.prop, rows, axis=0)
        for key in PICTURE_KEYS:
            pics[key][sel] = part.pictures[key][rows]
        if pix is not None and pix_scalars is not None:
            assert part.pix is not None and part.pix_pictures is not None
            pix[sel] = np.take(part.pix, rows, axis=0)
            pix_scalars[sel] = part.pix_pictures["pix_scalars"][rows]
    return HostBatch(index, planes, prop, pics, pix, pix_scalars)


class Batches:
    """Batches iterates over host batches of whole pictures, prefetched on threads.

    With shuffle, the order is a permutation drawn from seed and epoch; the
    last partial batch is dropped (drop_last) or kept. limit caps the number
    of batches.
    """

    def __init__(self, split: Split, index: np.ndarray, batch: int, shuffle: bool, seed: int = 0, epoch: int = 0,
                 with_prop: bool = False, drop_last: bool = False, limit: int | None = None, threads: int = 4,
                 prefetch: int = 8) -> None:
        """__init__ plans the batches; nothing is read before iteration.

        The batches of a model B split carry the pixel features.
        """
        self.parts = split.parts
        self.with_prop = with_prop
        self.with_pix = split.model == features.MODEL_B
        self.threads = threads
        self.prefetch = prefetch
        order = np.arange(len(index))
        if shuffle:
            order = np.random.default_rng([seed, epoch]).permutation(len(index))
        n = len(order) // batch if drop_last else -(-len(order) // batch)
        if limit is not None:
            n = min(n, limit)
        self.batches = [index[order[i * batch:(i + 1) * batch]] for i in range(n)]

    def __len__(self) -> int:
        """__len__ returns the number of batches."""
        return len(self.batches)

    def __iter__(self) -> Iterator[HostBatch]:
        """__iter__ yields the batches in order while later ones are read on threads."""
        with ThreadPoolExecutor(self.threads) as pool:
            pending: list[Future] = []
            nxt = 0
            for _ in range(len(self.batches)):
                while nxt < len(self.batches) and len(pending) < self.prefetch:
                    pending.append(pool.submit(gather, self.parts, self.batches[nxt], self.with_prop, self.with_pix))
                    nxt += 1
                yield pending.pop(0).result()


# --- device decoding ----------------------------------------------------------------


def to_device(host: HostBatch, device: Any) -> dict[str, Any]:
    """to_device moves a host batch to the device and decodes it into torch columns.

    The result holds every column of features.COLUMNS (prop_value only when
    the batch has it; zeros otherwise), and y (bool), d, b3 [B,H,W]; with
    the pixel features also pix [B,13,H,W] and pix_scalars [B,4].
    """
    import torch

    planes = torch.from_numpy(host.planes).to(device)
    flags = planes[:, cache.PLANE["flags"]].to(torch.int32) & 0xFFFF
    cols: dict[str, Any] = {}
    for name, bit in cache.FLAG_BITS.items():
        cols[name] = (flags >> bit) & 1
    for name, shift in cache.COUNT_BITS.items():
        cols[name] = (flags >> shift) & 3
    for name in cache.F16_PLANES:
        cols[name] = planes[:, cache.PLANE[name]].view(torch.float16)
    cols["mv"] = planes[:, cache.PLANE["mv0"]:cache.PLANE["mv3"] + 1].permute(0, 2, 3, 1)
    cols["mvdiff"] = planes[:, cache.PLANE["mvdiff"]]
    cols["bits"] = planes[:, cache.PLANE["bits"]]
    if host.prop is not None:
        cols["prop_value"] = torch.from_numpy(host.prop).to(device)
    else:
        cols["prop_value"] = torch.zeros_like(cols["frac"])
    for name in features.PICTURE_COLUMNS:
        a = host.pictures[name]
        if a.dtype == np.int8:
            a = a.astype(np.int16)
        cols[name] = torch.from_numpy(np.ascontiguousarray(a)).to(device)
    cols["y"] = cols["y"] != 0
    if host.pix is not None and host.pix_scalars is not None:
        cols["pix"] = torch.from_numpy(host.pix).to(device)
        cols["pix_scalars"] = torch.from_numpy(host.pix_scalars).to(device)
    return cols


def inputs(cols: dict[str, Any], recurrent: bool, model: str = features.MODEL_A) -> tuple[Any, Any, Any, Any]:
    """inputs returns (x, s, mask, y) of decoded columns for a model of the kind with or without recurrence."""
    if features.check_model(model) == features.MODEL_B:
        x, s, mask = features.features_b_torch(cols, cols["pix"], cols["pix_scalars"], recurrent)
    else:
        x, s, mask = features.features_torch(cols, recurrent)
    return x, s, mask, cols["y"]


# --- checks ------------------------------------------------------------------------


def check(split: Split, count: int, recurrent: bool, device: str, seed: int = 0) -> dict[str, Any]:
    """check compares features_torch on decoded device batches with NumPy features of the same cached columns."""
    import torch

    rng = np.random.default_rng(seed)
    pool = split.val if len(split.val) else split.train
    idx = pool[rng.choice(len(pool), min(count, len(pool)), replace=False)]
    host = gather(split.parts, idx, recurrent, split.model == features.MODEL_B)
    cols = to_device(host, device)
    x, s, mask, y = inputs(cols, recurrent, split.model)
    ref = cache.decode_planes(host.planes)
    ref["prop_value"] = host.prop if host.prop is not None else np.zeros_like(ref["frac"])
    for c in features.PICTURE_COLUMNS:
        ref[c] = host.pictures[c]
    if split.model == features.MODEL_B:
        x0, s0, m0 = features.features_b({c: ref[c] for c in features.COLUMNS}, host.pix, host.pix_scalars, recurrent)
    else:
        x0, s0, m0 = features.features({c: ref[c] for c in features.COLUMNS}, recurrent)
    with torch.no_grad():
        out = {
            "pictures": int(len(idx)),
            "device": device,
            "max_abs_x": float(np.abs(x.cpu().numpy() - x0).max()),
            "max_abs_s": float(np.abs(s.cpu().numpy() - s0).max()),
            "mask_equal": bool(np.array_equal(mask.cpu().numpy(), m0)),
            "y_equal": bool(np.array_equal(y.cpu().numpy(), ref["y"] != 0)),
            "s_nonempty": bool(m0.reshape(len(idx), -1).any(1).all()),
        }
    out["ok"] = out["max_abs_x"] <= 1e-5 and out["max_abs_s"] <= 1e-5 and out["mask_equal"] and out["y_equal"]
    return out


def bench(split: Split, batch: int, batches: int, device: str, recurrent: bool, threads: int) -> dict[str, Any]:
    """bench measures host gathering and device decoding plus features (pictures per second)."""
    import torch

    it = Batches(split, split.train, batch, shuffle=True, seed=0, with_prop=recurrent, limit=batches, threads=threads)
    t0 = time.monotonic()
    n = 0
    for host in it:
        n += len(host.index)
    t_host = time.monotonic() - t0
    it = Batches(split, split.train, batch, shuffle=True, seed=1, with_prop=recurrent, limit=batches, threads=threads)
    t0 = time.monotonic()
    for host in it:
        x, s, mask, y = inputs(to_device(host, device), recurrent, split.model)
    if device == "mps":
        torch.mps.synchronize()
    t_dev = time.monotonic() - t0
    return {"pictures": n, "host_pictures_per_s": round(n / t_host, 1),
            "host_and_features_pictures_per_s": round(n / t_dev, 1)}


def selftest() -> None:
    """selftest checks the inner split and the device decoding on a synthetic part."""
    import torch

    rng = np.random.default_rng(5)
    n, h, w = 6, 3, 4
    cols = {c: rng.integers(0, 2, (n, h, w)).astype(np.uint8) for c in cache.BIT_COLUMNS}
    cols["lost"][:, 0, 0] = 1
    for c in ("src_intra", "src_lost"):
        cols[c] = rng.integers(0, 3, (n, h, w)).astype(np.uint8)
    for c in ("frac", "max", "src_damage", "b3"):
        cols[c] = rng.random((n, h, w)).astype(np.float16)
    cols["src_motion"] = (rng.random((n, h, w)) * 40).astype(np.float16)
    cols["mv"] = rng.integers(-300, 300, (n, h, w, 4)).astype(np.int16)
    cols["mvdiff"] = rng.integers(0, 600, (n, h, w)).astype(np.int16)
    cols["bits"] = rng.integers(0, 32767, (n, h, w)).astype(np.int16)
    d = (rng.random((n, h, w)) * 16).astype(np.float16)
    planes = cache.encode_planes(cols, d)
    pictures = {
        "coding_type": rng.integers(1, 4, n).astype(np.uint8),
        "misref": rng.integers(0, 2, (n, 2)).astype(bool),
        "distance": rng.integers(-5, 6, (n, 2)).astype(np.int8),
        "activity": rng.integers(0, 5000, n).astype(np.int32),
        "activity_known": rng.integers(0, 2, n).astype(bool),
        "quantiser": rng.integers(0, 32, (n, h)).astype(np.uint8),
        "src_unknown": rng.integers(0, 2, n).astype(bool),
        "pts": np.arange(n, dtype=np.int64) * 3003,
        "decode_index": np.arange(n, dtype=np.int32),
        "pattern": np.zeros(n, np.int16),
        "position": np.array([0, 1, 2, 3, 8, 9], np.int32),
    }
    prop = rng.random((n, h, w)).astype(np.float16)
    part = Part("synthetic", 0, {"clean_pictures": 10, "grid": [h, w]}, planes, prop, pictures)
    tr, va = inner_split(part, 0.2, 3)
    assert tr.tolist() == [0, 1, 2, 3] and va.tolist() == [4, 5], (tr, va)
    tr, va = inner_split(part, 0.2, 6)
    assert tr.tolist() == [0, 1] and va.tolist() == [4, 5], (tr, va)
    split = Split("synthetic", [part], np.stack([np.zeros(n, np.int64), np.arange(n)], 1), np.zeros((0, 2), np.int64))
    host = gather(split.parts, np.array([[0, 4], [0, 1], [0, 2]]), True)
    assert host.index[:, 1].tolist() == [1, 2, 4]
    ref = cache.decode_planes(host.planes)
    ref["prop_value"] = host.prop
    for c in features.PICTURE_COLUMNS:
        ref[c] = host.pictures[c]
    for recurrent in (False, True):
        x0, s0, m0 = features.features({c: ref[c] for c in features.COLUMNS}, recurrent)
        x, s, mask, y = inputs(to_device(host, "cpu"), recurrent)
        assert np.abs(x.numpy() - x0).max() <= 1e-6 and np.abs(s.numpy() - s0).max() <= 1e-6
        assert np.array_equal(mask.numpy(), m0) and np.array_equal(y.numpy(), d[[1, 2, 4]].astype(np.float32) > 8)
        assert x.shape[1] == features.sizes(recurrent)[0]
    got = [b.index[:, 1].tolist() for b in Batches(split, split.train, 4, shuffle=True, seed=1, threads=2)]
    again = [b.index[:, 1].tolist() for b in Batches(split, split.train, 4, shuffle=True, seed=1, threads=2)]
    assert got == again and sorted(sum(got, [])) == list(range(n)) and len(got) == 2
    assert len(Batches(split, split.train, 4, shuffle=False, drop_last=True)) == 1
    # A value source must come from one set of weights in every part.
    a = Part("a", 0, {"values": {"p": {"weights_sha256": "x"}}}, planes, prop, pictures)
    b = Part("b", 0, {"values": {"p": {"weights_sha256": "y"}}}, planes, prop, pictures)
    assert value_weights([a, a], "p") == "x" and value_weights([a, b], cache.LABEL_VALUES) is None
    try:
        value_weights([a, b], "p")
    except ValueError:
        pass
    else:
        raise AssertionError("value source of two weights accepted")
    if torch.backends.mps.is_available():
        x1, s1, _, _ = inputs(to_device(host, "mps"), True)
        assert np.abs(x1.cpu().numpy() - x.numpy()).max() <= 1e-5
    selftest_b()
    print("dataset selftest: passed")


def selftest_b() -> None:
    """selftest_b checks the model B split (b_ok pictures only), the gathered pixel features and the B inputs."""
    import tempfile

    with tempfile.TemporaryDirectory() as t:
        data = Path(t)
        cols = cache.write_synthetic(data, "synthetic", 0, n=40, empty_s=(2,))
        cache.build_one("synthetic", 0, data, budget_gb=1, reserve_gb=0)
        want = cache.write_synthetic_pix(data, "synthetic", 0, cols)
        cache.add_pix("synthetic", 0, data, budget_gb=1, reserve_gb=0)
        a = open_part("synthetic", 0, cache.LABEL_VALUES, data)
        b = open_part("synthetic", 0, cache.LABEL_VALUES, data, pix=True)
        assert a.pix is None and b.pix is not None
        sa = make_split("synthetic", [a], cache.LABEL_VALUES, 0.25, 2)
        sb = make_split("synthetic", [b], cache.LABEL_VALUES, 0.25, 2, model=features.MODEL_B)
        ok = b_ok(b)
        assert 0 < ok.sum() < ok.size and sb.model == "B" and sa.model == "A" and "model" not in sa.params
        assert sb.train[:, 1].tolist() == [i for i in sa.train[:, 1].tolist() if ok[i]]
        assert sb.val[:, 1].tolist() == [i for i in sa.val[:, 1].tolist() if ok[i]]
        assert sb.describe()["parts"][0]["b_ok"] == int(ok.sum())
        idx = sb.train[:5]
        host = gather(sb.parts, idx, True, True)
        rows = b.pictures["row"][host.index[:, 1]]
        assert host.pix is not None and host.pix_scalars is not None
        assert np.array_equal(host.pix.view(np.int16), want["pix"][rows].view(np.int16))
        assert np.array_equal(host.pix_scalars, want["pix_scalars"][rows])
        for recurrent in (False, True):
            x, s, mask, _ = inputs(to_device(host, "cpu"), recurrent, features.MODEL_B)
            ref = cache.decode_planes(host.planes)
            ref["prop_value"] = host.prop
            for c in features.PICTURE_COLUMNS:
                ref[c] = host.pictures[c]
            x0, s0, m0 = features.features_b({c: ref[c] for c in features.COLUMNS}, host.pix, host.pix_scalars,
                                             recurrent)
            assert x.shape[1:2] == (features.sizes(recurrent, "B")[0],) and s.shape[1] == features.sizes(recurrent, "B")[1]
            assert np.abs(x.numpy() - x0).max() <= 1e-6 and np.abs(s.numpy() - s0).max() <= 1e-6
            assert np.array_equal(mask.numpy(), m0)
        assert all(h.pix is not None for h in Batches(sb, sb.train, 4, shuffle=True, threads=1))
        assert all(h.pix is None for h in Batches(sa, sa.train, 4, shuffle=True, threads=1))
        assert check(sb, 8, True, "cpu")["ok"]
        try:
            gather(sa.parts, idx, False, True)
        except RuntimeError:
            pass
        else:
            raise AssertionError("pixel features gathered from a part without them")


def main(argv: list[str] | None = None) -> int:
    """main is the command-line entry point."""
    parser = argparse.ArgumentParser(description="Fold-aware batches of the training cache.")
    parser.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    sub = parser.add_subparsers(dest="command")
    for name in ("describe", "check", "bench"):
        p = sub.add_parser(name)
        p.add_argument("--fold", default=None, help="a registry fold or all (default: the registry's first fold)")
        p.add_argument("--values", default=None, help="value source (recurrent models), e.g. label")
        p.add_argument("--model", choices=features.MODELS, default=features.MODEL_A, help="model kind (default A)")
        p.add_argument("--recordings", nargs="*", help="restrict the fold's recordings")
        p.add_argument("--device", default="mps")
        p.add_argument("--count", type=int, default=32)
        p.add_argument("--batch", type=int, default=32)
        p.add_argument("--batches", type=int, default=50)
        p.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    if args.command is None:
        parser.print_help()
        return 2
    try:
        fold = check_fold(args.fold)
    except KeyError as e:
        parser.error(e.args[0])
    split = load_split(fold, args.values, recordings=args.recordings, model=args.model)
    if args.command == "describe":
        doc = split.describe()
        doc["parts"] = [{k: v for k, v in p.items() if k not in ("cache_sources", "values")} for p in doc["parts"]]
        print(json.dumps(doc, indent=1))
        return 0
    if args.command == "check":
        r = check(split, args.count, args.values is not None, args.device)
        print(json.dumps(r, indent=1))
        return 0 if r["ok"] else 1
    print(json.dumps(bench(split, args.batch, args.batches, args.device, args.values is not None, args.threads)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
