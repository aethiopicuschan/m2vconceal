"""Compact memory-mapped training cache of models A and B, one per realisation.

Training reads the raw bits.npz columns that features.py needs, many times
over. bits.npz is a Deflate-compressed zip that can only be streamed, so this
module writes, for every realisation, an uncompressed cache of the pictures
that training and validation use, which numpy memory-maps and gathers by
picture:

    DATA/cache/<rec_id>/r<k>/
        planes.npy        int16 [M, P, H, W], the per-MB planes of PLANES
        prop_<name>.npy   float16 [M, H, W], prop_value of a value source
        pix.npy           float16 [M, 13, H, W], the pixel features of model B (cache pix)
        pix_pictures.npz  b_ok, has_frame [M] and pix_scalars float32 [M, 4] (cache pix)
        pictures.npz      per-picture columns and metadata (loaded into memory)
        manifest.json     sources, schemas, counts, sizes, layout

Pictures (rows of bits.npz) are kept exactly as evaluate.py joins them
(``evaluate.join_pictures`` with ``evaluate.load_excluded``): eos, excluded,
not displayed, ambiguous and unlabelled pictures are dropped, and so are
pictures with an empty S = lost | reach. They stay in decode order.

Planes (every value is a 16-bit pattern, so one picture is one contiguous
block of P*H*W int16 and is decoded on the device):

- ``flags``: bit fields (FLAG_BITS) of lost, reach, intra, skipped, coded,
  fwd, bwd, field, src_intra (2 bits), src_lost (2 bits) and y = d_mean > 8;
- ``frac``, ``max``, ``src_motion``, ``src_damage``, ``b3``, ``d`` (d_mean
  of labels.npz): float16 bit patterns;
- ``mv0`` to ``mv3``, ``mvdiff``, ``bits``: int16.

b3 is not a feature; it is kept for the baseline on the inner validation.
prop_value is kept apart because it depends on the value source: ``label``
is the teacher-forced column of bits.npz (m2vcdata -values labels.npz
-values-key label:8), and ``cache values`` adds another source (for example
predictions of a previous model) from a bits archive made with other values.

``cache pix`` adds the pixel features of model B from pix.npz of the
realisation (the pipeline step pix: m2vcdata -frames, one row per bits.npz
row; Go computed, transformed and rounded them, so they are copied as they
are). pix.npy holds the 13 channels of every kept picture (zeros where model
B does not run) and pix_pictures.npz whether it runs (b_ok), whether the
picture got its frame and the 4 scalars. The rows are checked against the
cache (pts, decode_index) and the meta against the layout of features.py.
The entry stays valid when pix.npz is deleted afterwards (``--delete-source``,
about 3.7 GB per realisation) and is redone when pix.npz changes.

pictures.npz holds, per kept picture: the bits row, pts, decode_index,
coding_type, the picture columns of the features (misref, distance, activity,
activity_known, quantiser, src_unknown), the GOP and position of its PTS in
the clean trim (decode order; the inner-validation cut is a position), the
pattern index of the injection schedule (names in the manifest), and counts
of S, lost and positive MBs.

The build is idempotent: a realisation is rebuilt when its manifest is
missing, its cache schema differs, or a source file (bits, labels,
exclusion, clean trim, schedule) changed size or modification time, or
bits.npz has another archive or feature schema. Each realisation is written
to a temporary directory and renamed into place (a rebuild drops the value
sources and pixel features added later). Before writing, the build checks
that the whole cache stays within the disk budget (``--budget-gb``, 480 GB
by default: about 195 GB for model A, 155 GB for the pixel features and
12 GB per further value source) and that the disk keeps ``--reserve-gb``
free.

Usage (from the training directory)::

    python -m m2vconceal_train.cache build [--only REC_ID ...] [--workers 6] [--force]
    python -m m2vconceal_train.cache values --name pred_<fold> --bits-name bits_pred_<fold>.npz [--only ...]
    python -m m2vconceal_train.cache pix [--only ...] [--workers 4] [--delete-source]
    python -m m2vconceal_train.cache status
    python -m m2vconceal_train.cache verify --rec REC_ID --k 0 [--count 64]
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import logging
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from collections.abc import Iterator
from typing import Any

import numpy as np

from . import common, evaluate, features, frames, metrics, registry

log = logging.getLogger("m2vconceal_train.cache")

# CACHE_SCHEMA is the layout version of the cache; bump it when the layout or
# the selection of pictures changes.
CACHE_SCHEMA = 1
# LABEL_THRESHOLD is t of the labels: y = d_mean > t.
LABEL_THRESHOLD = 8.0
# PLANES are the per-MB planes of planes.npy, in order.
PLANES = (
    "flags", "frac", "max", "mv0", "mv1", "mv2", "mv3", "mvdiff", "bits", "src_motion", "src_damage", "b3", "d",
)
# PLANE maps a plane name to its index.
PLANE = {name: i for i, name in enumerate(PLANES)}
# F16_PLANES are the planes holding float16 bit patterns.
F16_PLANES = ("frac", "max", "src_motion", "src_damage", "b3", "d")
# FLAG_BITS gives the bit offset of every one-bit flag in the flags plane.
FLAG_BITS = {"lost": 0, "reach": 1, "intra": 2, "skipped": 3, "coded": 4, "fwd": 5, "bwd": 6, "field": 7, "y": 15}
# COUNT_BITS gives the bit offset of the 2-bit source counts (0 to 2).
COUNT_BITS = {"src_intra": 8, "src_lost": 10}
# BIT_COLUMNS are the bits.npz uint8 columns stored as one-bit flags.
BIT_COLUMNS = ("lost", "reach", "intra", "skipped", "coded", "fwd", "bwd", "field")
# PICTURE_COLUMNS are the per-picture bits columns kept in pictures.npz.
PICTURE_COLUMNS = ("pts", "decode_index", "coding_type", "misref", "distance", "activity", "activity_known",
                   "quantiser", "src_unknown")
# MB_SOURCE_COLUMNS are the per-MB bits columns read to build the planes.
MB_SOURCE_COLUMNS = (*BIT_COLUMNS, "frac", "max", "mv", "mvdiff", "bits", "src_motion", "src_intra", "src_lost",
                     "src_damage", "b3", "prop_value")
# LABEL_VALUES is the name of the teacher-forced value source of bits.npz.
LABEL_VALUES = "label"
# CHUNK is the number of bits rows read at a time.
CHUNK = 512
# DEFAULT_BUDGET_GB is the disk budget of the whole cache: 300 GB for model A
# (spec of stage 3), raised by about 150 GB for the pixel features of model B
# and two more value sources (spec of stage 4).
DEFAULT_BUDGET_GB = 480.0
# DEFAULT_RESERVE_GB is the free disk space that must remain after a build.
DEFAULT_RESERVE_GB = 100.0
# GB is 10^9 bytes.
GB = 1e9
# PIX_SOURCE is the pix.npz of a realisation; PIX_FILE and PIX_PICTURES are its cached copy.
PIX_SOURCE = "pix.npz"
PIX_FILE = "pix.npy"
PIX_PICTURES = "pix_pictures.npz"
# PIX_CHUNK is the number of pix.npz rows read at a time (about 20 MB at 90x68).
PIX_CHUNK = 128


def cache_root(data: Path | None = None) -> Path:
    """cache_root returns DATA/cache."""
    return (data or common.data_dir()) / "cache"


def cache_dir(rec_id: str, k: int, data: Path | None = None) -> Path:
    """cache_dir returns the cache directory of realisation k of a recording."""
    return cache_root(data) / rec_id / f"r{k}"


def _source(path: Path | None) -> dict[str, Any] | None:
    """_source describes an input file by path, size and modification time (ns), or None."""
    if path is None or not path.exists():
        return None
    st = path.stat()
    return {"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def sources(rec_id: str, k: int, data: Path | None = None) -> dict[str, dict[str, Any] | None]:
    """sources returns the input files of the cache of a realisation, described by _source."""
    wd = common.work_dir(rec_id, data)
    rd = common.realisation_dir(rec_id, k, data)
    return {
        "bits": _source(rd / "bits.npz"),
        "labels": _source(rd / "labels.npz"),
        "exclusion": _source(wd / "exclusion.npz"),
        "clean_trim": _source(wd / "clean_trim.npz"),
        "schedule": _source(rd / "schedule.json"),
    }


def read_manifest(d: Path) -> dict[str, Any] | None:
    """read_manifest returns the manifest of a cache directory, or None."""
    p = d / "manifest.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def write_json(path: Path, doc: dict[str, Any]) -> None:
    """write_json writes JSON atomically (temporary file and rename).

    The temporary name is unique to the process and thread, so that two
    writers cannot write into the same temporary file.
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.partial")
    try:
        tmp.write_text(json.dumps(doc, indent=1, sort_keys=True))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


MANIFEST_LOCK = "manifest.lock"


@contextlib.contextmanager
def manifest_update(d: Path) -> Iterator[dict[str, Any]]:
    """manifest_update yields the manifest of the cache directory d under an exclusive lock and writes it back.

    Two folds share training recordings, so jobs of both folds (processes or
    threads) may add entries to the same manifest at the same time; without
    the lock one would overwrite the other's entry. The manifest is written
    only if the block returns normally.
    """
    with open(d / MANIFEST_LOCK, "a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            m = read_manifest(d)
            if m is None:
                raise RuntimeError(f"{d}: no manifest")
            yield m
            write_json(d / "manifest.json", m)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def layout() -> dict[str, Any]:
    """layout returns the layout constants that the manifest records (in their JSON form).

    A manifest that records other values is stale, so a change of these
    constants rebuilds the cache even without a CACHE_SCHEMA bump. Changes of
    the code that fills the planes still need the bump.
    """
    return json.loads(json.dumps({
        "planes": list(PLANES),
        "flag_bits": FLAG_BITS,
        "count_bits": COUNT_BITS,
        "label_threshold": LABEL_THRESHOLD,
    }))


def stale_reason(rec_id: str, k: int, data: Path | None = None) -> str | None:
    """stale_reason returns why the cache of a realisation must be (re)built, or None if it is current."""
    m = read_manifest(cache_dir(rec_id, k, data))
    if m is None:
        return "no manifest"
    if m.get("cache_schema") != CACHE_SCHEMA:
        return f"cache schema {m.get('cache_schema')} != {CACHE_SCHEMA}"
    for key, want in layout().items():
        if m.get(key) != want:
            return f"layout {key} changed"
    now = sources(rec_id, k, data)
    for name, want in now.items():
        if m["sources"].get(name) != want:
            return f"source {name} changed"
    return None


# --- clean-trim positions ---------------------------------------------------------


def clean_positions(clean_trim: Path) -> tuple[dict[int, tuple[int, int]], int]:
    """clean_positions maps every PTS of the clean trim to (position in decode order, GOP); returns it and the count."""
    r = evaluate.NpzReader(clean_trim)
    try:
        pts = r.load("pts").astype(np.int64) & common.PTS_MASK
        ct = r.load("coding_type")
    finally:
        r.close()
    gop = metrics.gop_index(ct)
    out: dict[int, tuple[int, int]] = {}
    for i, (p, g) in enumerate(zip(pts.tolist(), gop.tolist(), strict=True)):
        out.setdefault(p, (i, g))
    return out, int(pts.size)


def picture_positions(pts: np.ndarray, clean: dict[int, tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """picture_positions returns the clean-trim position and GOP of every picture (decode order).

    A PTS that the clean trim does not have (a derived one) inherits the
    values of the previous picture, as evaluate.picture_gops does.
    """
    pos = np.empty(pts.shape, np.int64)
    gop = np.empty(pts.shape, np.int64)
    prev = (0, 0)
    for i, p in enumerate((pts & common.PTS_MASK).tolist()):
        prev = clean.get(p, prev)
        pos[i], gop[i] = prev
    return pos, gop


# --- build ------------------------------------------------------------------------


def _f16_bits(a: np.ndarray) -> np.ndarray:
    """_f16_bits returns the float16 values of a as int16 bit patterns."""
    return np.ascontiguousarray(a, dtype=np.float16).view(np.int16)


def encode_planes(cols: dict[str, np.ndarray], d: np.ndarray) -> np.ndarray:
    """encode_planes packs the per-MB bits columns of n pictures and their d_mean into int16 [n, P, H, W]."""
    lost = cols["lost"]
    n, h, w = lost.shape
    out = np.empty((n, len(PLANES), h, w), np.int16)
    flags = np.zeros((n, h, w), np.uint16)
    for name in BIT_COLUMNS:
        flags |= (cols[name] != 0).astype(np.uint16) << FLAG_BITS[name]
    for name, shift in COUNT_BITS.items():
        v = cols[name]
        if v.max(initial=0) > 3:
            raise ValueError(f"{name} {int(v.max())} does not fit 2 bits")
        flags |= v.astype(np.uint16) << shift
    df = d.astype(np.float16)
    flags |= (df.astype(np.float32) > LABEL_THRESHOLD).astype(np.uint16) << FLAG_BITS["y"]
    out[:, PLANE["flags"]] = flags.view(np.int16)
    for name in ("frac", "max", "src_motion", "src_damage", "b3"):
        out[:, PLANE[name]] = _f16_bits(cols[name])
    out[:, PLANE["d"]] = df.view(np.int16)
    mv = cols["mv"]
    for j in range(4):
        out[:, PLANE[f"mv{j}"]] = mv[..., j]
    out[:, PLANE["mvdiff"]] = cols["mvdiff"]
    out[:, PLANE["bits"]] = cols["bits"]
    return out


def decode_planes(planes: np.ndarray) -> dict[str, np.ndarray]:
    """decode_planes unpacks int16 [n, P, H, W] planes into bits.npz-like columns plus y and d (numpy).

    It is the reference of dataset.decode_torch.
    """
    flags = planes[:, PLANE["flags"]].view(np.uint16)
    out: dict[str, np.ndarray] = {}
    for name, bit in FLAG_BITS.items():
        out[name] = ((flags >> bit) & 1).astype(np.uint8)
    for name, shift in COUNT_BITS.items():
        out[name] = ((flags >> shift) & 3).astype(np.uint8)
    for name in F16_PLANES:
        out[name] = np.ascontiguousarray(planes[:, PLANE[name]]).view(np.float16)
    out["mv"] = np.stack([planes[:, PLANE[f"mv{j}"]] for j in range(4)], axis=-1)
    out["mvdiff"] = planes[:, PLANE["mvdiff"]]
    out["bits"] = planes[:, PLANE["bits"]]
    return out


def estimate_bytes(m: int, h: int, w: int, values: int = 1) -> int:
    """estimate_bytes returns the size of the planes of m pictures and of values prop files."""
    return m * h * w * 2 * (len(PLANES) + values)


def cache_usage(data: Path | None = None) -> int:
    """cache_usage returns the bytes of every file under the cache root."""
    root = cache_root(data)
    if not root.exists():
        return 0
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file())


def check_disk(need: int, budget_gb: float, reserve_gb: float, data: Path | None = None, replacing: int = 0) -> None:
    """check_disk raises when need more bytes exceed the cache budget or leave less than reserve_gb free.

    replacing is the size of the cache that the new one replaces.
    """
    used = cache_usage(data) - replacing
    if used + need > budget_gb * GB:
        raise RuntimeError(f"cache would grow to {(used + need) / GB:.1f} GB, over the budget of {budget_gb} GB")
    root = cache_root(data)
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    if free - need < reserve_gb * GB:
        raise RuntimeError(f"{free / GB:.1f} GB free; writing {need / GB:.1f} GB would leave less than {reserve_gb} GB")


def plan_bytes(rec_id: str, k: int, data: Path | None = None) -> tuple[int, int]:
    """plan_bytes returns an upper bound of the bytes a build of the realisation writes (every bits row
    kept) and the bytes of its current cache, which the build replaces."""
    r = evaluate.NpzReader(common.realisation_dir(rec_id, k, data) / "bits.npz")
    try:
        (n, h, w), _ = r.info("lost")
    finally:
        r.close()
    old = cache_dir(rec_id, k, data)
    replacing = sum(f.stat().st_size for f in old.rglob("*") if f.is_file()) if old.exists() else 0
    return estimate_bytes(n, h, w), replacing


def build_one(rec_id: str, k: int, data: Path | None = None, budget_gb: float = DEFAULT_BUDGET_GB,
              reserve_gb: float = DEFAULT_RESERVE_GB) -> dict[str, Any]:
    """build_one writes the cache of one realisation and returns its manifest."""
    t0 = time.monotonic()
    src = sources(rec_id, k, data)
    for name in ("bits", "labels", "clean_trim"):
        if src[name] is None:
            raise FileNotFoundError(f"{rec_id} r{k}: {name} missing")
    bits_path = Path(src["bits"]["path"])
    bmeta = features.bits_meta(bits_path)
    if bmeta.get("schema") != features.BITS_SCHEMA or bmeta.get("feature_schema") != features.SCHEMA:
        raise ValueError(f"{bits_path}: archive schema {bmeta.get('schema')} feature schema "
                         f"{bmeta.get('feature_schema')}, need {features.BITS_SCHEMA}/{features.SCHEMA}")
    values_key = (bmeta.get("values") or {}).get("key")
    if values_key != f"label:{LABEL_THRESHOLD:g}":
        raise ValueError(f"{bits_path}: values key {values_key!r}, need label:{LABEL_THRESHOLD:g}")

    bits = evaluate.NpzReader(bits_path)
    labels = evaluate.NpzReader(Path(src["labels"]["path"]))
    final = cache_dir(rec_id, k, data)
    tmp = final.with_name(final.name + ".partial")
    try:
        pic = {name: bits.load(name) for name in PICTURE_COLUMNS}
        pts = pic["pts"].astype(np.int64) & common.PTS_MASK
        n = pts.size
        derived = bits.load("pts_derived").astype(bool)
        displayed = bits.load("displayed").astype(bool)
        eos = bits.load("eos").astype(bool)
        lpts = labels.load("pts").astype(np.int64) & common.PTS_MASK
        excluded = evaluate.load_excluded(Path(src["exclusion"]["path"]) if src["exclusion"] else None)
        use, lab_row, join_counts = evaluate.join_pictures(pts, derived, displayed, eos, lpts, excluded)
        (bshape, _), (lshape, _) = bits.info("lost"), labels.info("d_mean")
        h, w = int(bshape[1]), int(bshape[2])
        if tuple(lshape[1:]) != (h, w):
            raise ValueError(f"{rec_id} r{k}: grid of bits {bshape[1:]} and labels {lshape[1:]} differ")

        # S of every picture.
        n_s = np.zeros(n, np.int64)
        n_lost = np.zeros(n, np.int64)
        for (start, lost), (_, reach) in zip(common.iter_npz_rows(bits_path, "lost", CHUNK),
                                             common.iter_npz_rows(bits_path, "reach", CHUNK), strict=True):
            m = len(lost)
            s = (lost != 0) | (reach != 0)
            n_s[start:start + m] = s.reshape(m, -1).sum(1)
            n_lost[start:start + m] = (lost != 0).reshape(m, -1).sum(1)
        keep = use & (n_s > 0)
        rows = np.flatnonzero(keep)
        mcount = int(rows.size)
        out_index = np.full(n, -1, np.int64)
        out_index[rows] = np.arange(mcount)

        old = final if final.exists() else None
        replacing = sum(f.stat().st_size for f in old.rglob("*") if f.is_file()) if old else 0
        check_disk(estimate_bytes(mcount, h, w), budget_gb, reserve_gb, data, replacing)
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        planes = np.lib.format.open_memmap(tmp / "planes.npy", "w+", np.int16, (mcount, len(PLANES), h, w))
        prop = np.lib.format.open_memmap(tmp / f"prop_{LABEL_VALUES}.npy", "w+", np.float16, (mcount, h, w))

        # Pass 1: d_mean of the kept pictures, scattered from the label rows.
        need = np.full(lshape[0], -1, np.int64)
        need[lab_row[rows]] = np.arange(mcount)
        dplane = PLANE["d"]
        for start, d in common.iter_npz_rows(Path(src["labels"]["path"]), "d_mean", CHUNK):
            sel = np.flatnonzero(need[start:start + len(d)] >= 0)
            if sel.size:
                o = need[start + sel]
                planes[o, dplane] = np.ascontiguousarray(d[sel], dtype=np.float16).view(np.int16)

        # Pass 2: the bits planes, in row order; y comes from the d plane of pass 1.
        n_pos_s = np.zeros(mcount, np.int64)
        n_pos = np.zeros(mcount, np.int64)
        streams = {name: bits.chunks(name, CHUNK) for name in MB_SOURCE_COLUMNS}
        start = 0
        while start < n:
            part = {name: next(it) for name, it in streams.items()}
            m = part["lost"].shape[0]
            sel = np.flatnonzero(keep[start:start + m])
            if sel.size:
                o0 = int(out_index[start + sel[0]])
                o1 = o0 + sel.size
                d = np.ascontiguousarray(planes[o0:o1, dplane]).view(np.float16)
                block = encode_planes({c: part[c][sel] for c in MB_SOURCE_COLUMNS if c != "prop_value"}, d)
                planes[o0:o1] = block
                prop[o0:o1] = part["prop_value"][sel]
                y = d.astype(np.float32) > LABEL_THRESHOLD
                s = (part["lost"][sel] != 0) | (part["reach"][sel] != 0)
                n_pos_s[o0:o1] = (y & s).reshape(sel.size, -1).sum(1)
                n_pos[o0:o1] = y.reshape(sel.size, -1).sum(1)
            start += m
        planes.flush()
        prop.flush()
        del planes, prop

        clean, n_clean = clean_positions(Path(src["clean_trim"]["path"]))
        position, gop = picture_positions(pts, clean)
        segments = evaluate.load_segments(Path(src["schedule"]["path"])) if src["schedule"] else []
        pattern_names = evaluate.assign_patterns(pts, segments)
        names = sorted(set(pattern_names[rows].tolist()))
        pattern = np.array([names.index(p) for p in pattern_names[rows].tolist()], np.int16)
        np.savez(
            tmp / "pictures.npz",
            row=rows.astype(np.int32),
            **{c: pic[c][rows] for c in PICTURE_COLUMNS},
            pts_derived=derived[rows],
            position=position[rows].astype(np.int32),
            gop=gop[rows].astype(np.int32),
            pattern=pattern,
            n_s=n_s[rows].astype(np.int32),
            n_lost=n_lost[rows].astype(np.int32),
            n_pos_s=n_pos_s.astype(np.int32),
            n_pos=n_pos.astype(np.int32),
        )
        size = sum(f.stat().st_size for f in tmp.iterdir())
        manifest = {
            "cache_schema": CACHE_SCHEMA,
            "rec_id": rec_id,
            "realisation": k,
            "sources": src,
            "bits_schema": bmeta.get("schema"),
            "feature_schema": bmeta.get("feature_schema"),
            "bits_go_sources": bmeta.get("go_sources"),
            **layout(),
            "grid": [h, w],
            "values": {LABEL_VALUES: {"file": f"prop_{LABEL_VALUES}.npy", "key": values_key, "source": src["bits"]}},
            "patterns": names,
            "clean_pictures": n_clean,
            "counts": {
                "bits_pictures": n,
                "join": join_counts,
                "used": int(use.sum()),
                "used_empty_s": int((use & (n_s == 0)).sum()),
                "kept": mcount,
                "mbs_s": int(n_s[rows].sum()),
                "mbs_lost": int(n_lost[rows].sum()),
                "mbs_pos_s": int(n_pos_s.sum()),
                "mbs_pos": int(n_pos.sum()),
            },
            "bytes": size,
            "seconds": round(time.monotonic() - t0, 1),
            "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "code": common.source_digest(Path(__file__).resolve().parent, common.PY_SOURCES)["sha256"],
        }
        write_json(tmp / "manifest.json", manifest)
        if old is not None:
            shutil.rmtree(old)
        os.replace(tmp, final)
    except BaseException:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    finally:
        bits.close()
        labels.close()
    return manifest


def compare_archive(path: Path, d: Path, m: dict[str, Any], pic: dict[str, np.ndarray]) -> tuple[int, ...]:
    """compare_archive checks that another bits archive matches the cache in everything but prop_value.

    For the cached pictures (pic["row"]), the picture columns must equal
    pictures.npz and every per-MB column must encode to exactly the cached
    planes (flags, float16 planes, vectors, bits; the d plane is the cache's
    own). So the archive must come from the same tracker and feature code as
    bits.npz; only the values of the reference pictures may differ. Returns
    the shape of its prop_value; raises ValueError on the first difference.
    """
    rows = pic["row"].astype(np.int64)
    r = evaluate.NpzReader(path)
    try:
        shape, _ = r.info("prop_value")
        h, w = m["grid"]
        if tuple(shape[1:]) != (h, w):
            raise ValueError(f"{path}: grid {shape[1:]}, cache {h}x{w}")
        if shape[0] <= int(rows.max(initial=-1)):
            raise ValueError(f"{path}: {shape[0]} pictures, the cache uses row {int(rows.max())}")
        for c in PICTURE_COLUMNS:
            if not np.array_equal(r.load(c)[rows], pic[c]):
                raise ValueError(f"{path}: picture column {c} differs from bits.npz")
        planes = np.load(d / "planes.npy", mmap_mode="r")
        pos = np.full(shape[0], -1, np.int64)
        pos[rows] = np.arange(rows.size)
        names = [c for c in MB_SOURCE_COLUMNS if c != "prop_value"]
        streams = {c: r.chunks(c, CHUNK) for c in names}
        start = 0
        while start < shape[0]:
            part = {c: next(it) for c, it in streams.items()}
            n = part["lost"].shape[0]
            o = pos[start:start + n]
            sel = np.flatnonzero(o >= 0)
            if sel.size:
                have = np.asarray(planes[o[sel]])
                d16 = np.ascontiguousarray(have[:, PLANE["d"]]).view(np.float16)
                want = encode_planes({c: part[c][sel] for c in names}, d16)
                bad = np.flatnonzero((want != have).reshape(sel.size, len(PLANES), -1).any(2).any(0))
                if bad.size:
                    raise ValueError(f"{path}: planes {[PLANES[i] for i in bad]} differ from bits.npz "
                                     f"(pictures from row {start})")
            start += n
    finally:
        r.close()
    return tuple(int(v) for v in shape)


def add_values(rec_id: str, k: int, name: str, bits_name: str, data: Path | None = None,
               budget_gb: float = DEFAULT_BUDGET_GB, reserve_gb: float = DEFAULT_RESERVE_GB,
               force: bool = False) -> dict[str, Any]:
    """add_values adds prop_<name>.npy from another bits archive of the realisation (other -values).

    The archive must match bits.npz in every column the cache holds except
    prop_value (compare_archive). Returns the values entry of the manifest.
    """
    d = cache_dir(rec_id, k, data)
    m = read_manifest(d)
    if m is None or stale_reason(rec_id, k, data):
        raise RuntimeError(f"{d}: cache missing or stale; run cache build first")
    path = common.realisation_dir(rec_id, k, data) / bits_name
    src = _source(path)
    if src is None:
        raise FileNotFoundError(path)
    have = m["values"].get(name)
    if have is not None and have["source"] == src and not force:
        return have
    if name == LABEL_VALUES:
        raise ValueError(f"values name {LABEL_VALUES!r} is reserved for bits.npz")
    bmeta = features.bits_meta(path)
    if bmeta.get("schema") != features.BITS_SCHEMA or bmeta.get("feature_schema") != features.SCHEMA:
        raise ValueError(f"{path}: archive schema {bmeta.get('schema')}/{bmeta.get('feature_schema')}")
    with np.load(d / "pictures.npz") as z:
        pic = {key: z[key] for key in z.files}
    rows = pic["row"].astype(np.int64)
    shape = compare_archive(path, d, m, pic)
    h, w = m["grid"]
    check_disk(rows.size * h * w * 2, budget_gb, reserve_gb, data)
    out = d / f"prop_{name}.npy"
    tmp = d / f"prop_{name}.npy.partial"
    prop = np.lib.format.open_memmap(tmp, "w+", np.float16, (rows.size, h, w))
    pos = np.full(shape[0], -1, np.int64)
    pos[rows] = np.arange(rows.size)
    for start, chunk in common.iter_npz_rows(path, "prop_value", CHUNK):
        o = pos[start:start + len(chunk)]
        sel = np.flatnonzero(o >= 0)
        if sel.size:
            prop[o[sel]] = chunk[sel]
    prop.flush()
    del prop
    os.replace(tmp, out)
    entry = {"file": out.name, "key": (bmeta.get("values") or {}).get("key"), "source": src,
             "checked": "every cached column but prop_value equals bits.npz", "values_meta": bmeta.get("values"),
             "counts": {k_: v for k_, v in bmeta.get("counts", {}).items() if k_.startswith("anchors")}}
    with manifest_update(d) as m:
        m["values"][name] = entry
        m["bytes"] = sum(f.stat().st_size for f in d.iterdir() if f.is_file())
    return entry


# --- pixel features of model B -------------------------------------------------------------


def pix_stale_reason(rec_id: str, k: int, data: Path | None = None) -> str | None:
    """pix_stale_reason returns why the pixel features of a realisation must be (re)added, or None.

    A pix.npz deleted after it was cached does not make the entry stale; a
    changed one does.
    """
    why = stale_reason(rec_id, k, data)
    if why:
        return f"cache: {why}"
    d = cache_dir(rec_id, k, data)
    m = read_manifest(d) or {}
    e = m.get("pix")
    if e is None:
        return "no pixel features"
    if not all((d / f).exists() for f in (e["file"], e["pictures"])):
        return "files missing"
    have = _source(common.realisation_dir(rec_id, k, data) / PIX_SOURCE)
    if have is not None and have != e["source"]:
        return "source pix.npz changed"
    want = {"pix_schema": features.PIX_SCHEMA, "pixel_schema": features.PIXEL_SCHEMA,
            "feature_schema_b": features.SCHEMA_B, "channels": list(features.PIX_CHANNEL_NAMES),
            "scalars": list(features.PIX_SCALAR_NAMES)}
    for key, v in want.items():
        if e.get(key) != v:
            return f"{key} changed"
    return None


def add_pix(rec_id: str, k: int, data: Path | None = None, budget_gb: float = DEFAULT_BUDGET_GB,
            reserve_gb: float = DEFAULT_RESERVE_GB, force: bool = False, delete_source: bool = False) -> dict[str, Any]:
    """add_pix copies the pixel features of the cached pictures from pix.npz into pix.npy and pix_pictures.npz.

    Returns the "pix" entry of the manifest. pix.npz must have the rows of
    bits.npz (checked on the cached rows by pts and decode_index) and the
    layout of features.py (frames.check_pix_meta).
    """
    d = cache_dir(rec_id, k, data)
    m = read_manifest(d)
    if m is None or stale_reason(rec_id, k, data):
        raise RuntimeError(f"{d}: cache missing or stale; run cache build first")
    if not force and pix_stale_reason(rec_id, k, data) is None:
        return m["pix"]
    path = common.realisation_dir(rec_id, k, data) / PIX_SOURCE
    src = _source(path)
    if src is None:
        raise FileNotFoundError(f"{path} (run the pipeline step pix)")
    meta = features.bits_meta(path)
    frames.check_pix_meta(meta)
    h, w = m["grid"]
    if (meta.get("height"), meta.get("width")) != (h, w):
        raise ValueError(f"{path}: grid {meta.get('height')}x{meta.get('width')}, cache {h}x{w}")
    with np.load(d / "pictures.npz") as z:
        pic = {key: z[key] for key in ("row", "pts", "decode_index")}
    rows = pic["row"].astype(np.int64)
    r = evaluate.NpzReader(path)
    try:
        pts, dec = r.load("pts"), r.load("decode_index")
        b_ok, has_frame, scalars = r.load("b_ok"), r.load("has_frame"), r.load("pix_scalars")
        (shape, _) = r.info("pix")
    finally:
        r.close()
    n = m["counts"]["bits_pictures"]
    if pts.size != n or tuple(shape) != (n, features.PIX_CHANNELS, h, w):
        raise ValueError(f"{path}: {pts.size} pictures, pix {tuple(shape)}; bits.npz has {n} of {h}x{w}")
    if not (np.array_equal(pts[rows], pic["pts"]) and np.array_equal(dec[rows], pic["decode_index"])):
        raise ValueError(f"{path}: the pictures differ from bits.npz")
    mcount = rows.size
    old = sum((d / f).stat().st_size for f in (PIX_FILE, PIX_PICTURES) if (d / f).exists())
    check_disk(mcount * features.PIX_CHANNELS * h * w * 2, budget_gb, reserve_gb, data, old)
    tmp = d / f"{PIX_FILE}.partial"
    out = np.lib.format.open_memmap(tmp, "w+", np.float16, (mcount, features.PIX_CHANNELS, h, w))
    pos = np.full(n, -1, np.int64)
    pos[rows] = np.arange(mcount)
    for start, chunk in common.iter_npz_rows(path, "pix", PIX_CHUNK):
        o = pos[start:start + len(chunk)]
        sel = np.flatnonzero(o >= 0)
        if sel.size:
            out[o[sel]] = chunk[sel]
    out.flush()
    del out
    ptmp = d / f"{PIX_PICTURES}.partial.npz"
    np.savez(ptmp, b_ok=b_ok[rows].astype(bool), has_frame=has_frame[rows].astype(bool),
             pix_scalars=scalars[rows].astype(np.float32))
    os.replace(tmp, d / PIX_FILE)
    os.replace(ptmp, d / PIX_PICTURES)
    entry = {
        "file": PIX_FILE, "pictures": PIX_PICTURES, "source": src,
        **{key: meta.get(key) for key in ("pix_schema", "pixel_schema", "feature_schema_b", "channels", "scalars",
                                          "transformed", "go_sources")},
        "checked": "pts and decode_index of the cached rows equal bits.npz",
        "counts": {"kept": int(mcount), "b_ok": int(b_ok[rows].sum()), "with_frame": int(has_frame[rows].sum()),
                   "pix_npz": meta.get("counts")},
    }
    with manifest_update(d) as m:
        m["pix"] = entry
        m["bytes"] = sum(f.stat().st_size for f in d.iterdir() if f.is_file())
    if delete_source:
        path.unlink()
    return entry


# --- driver -----------------------------------------------------------------------


def realisations(only: list[str] | None, data: Path | None = None) -> list[tuple[str, int]]:
    """realisations lists (rec_id, k) of the labelled recordings, or of the given ones, with a bits.npz."""
    recs = [r.rec_id for r in registry.training_recordings()]
    if only:
        unknown = set(only) - set(recs)
        if unknown:
            raise KeyError(f"unknown or unlabelled recordings {sorted(unknown)}")
        recs = [r for r in recs if r in only]
    out = []
    for rec in recs:
        for k in range(registry.REALISATIONS):
            if (common.realisation_dir(rec, k, data) / "bits.npz").exists():
                out.append((rec, k))
            else:
                log.warning("%s r%d: no bits.npz; skipped", rec, k)
    return out


def _init_worker(logfile: str | None) -> None:
    """_init_worker sets up logging in a worker process."""
    common.setup_logging(Path(logfile) if logfile else None)


def _build_task(rec_id: str, k: int, budget_gb: float, reserve_gb: float) -> dict[str, Any]:
    """_build_task builds one realisation in a worker and returns a summary."""
    m = build_one(rec_id, k, budget_gb=budget_gb, reserve_gb=reserve_gb)
    log.info("%s r%d: %d of %d pictures, %.2f GB, %.0f s", rec_id, k, m["counts"]["kept"],
             m["counts"]["bits_pictures"], m["bytes"] / GB, m["seconds"])
    return {"rec_id": rec_id, "k": k, "kept": m["counts"]["kept"], "bytes": m["bytes"], "seconds": m["seconds"]}


def _pix_task(rec_id: str, k: int, budget_gb: float, reserve_gb: float, force: bool,
              delete_source: bool) -> dict[str, Any]:
    """_pix_task adds the pixel features of one realisation in a worker."""
    t0 = time.monotonic()
    e = add_pix(rec_id, k, budget_gb=budget_gb, reserve_gb=reserve_gb, force=force, delete_source=delete_source)
    log.info("%s r%d: pixel features of %d pictures (%d with b_ok) in %.0f s", rec_id, k, e["counts"]["kept"],
             e["counts"]["b_ok"], time.monotonic() - t0)
    return {"rec_id": rec_id, "k": k, "b_ok": e["counts"]["b_ok"], "seconds": round(time.monotonic() - t0, 1)}


def _values_task(rec_id: str, k: int, name: str, bits_name: str, budget_gb: float, reserve_gb: float,
                 force: bool) -> dict[str, Any]:
    """_values_task adds one value source in a worker."""
    t0 = time.monotonic()
    e = add_values(rec_id, k, name, bits_name, budget_gb=budget_gb, reserve_gb=reserve_gb, force=force)
    return {"rec_id": rec_id, "k": k, "key": e["key"], "seconds": round(time.monotonic() - t0, 1)}


def _run(tasks: list[tuple], fn, workers: int, logfile: Path) -> list[dict[str, Any]]:
    """_run runs fn over tasks in a process pool and returns the results; errors are logged and re-raised at the end."""
    results, errors = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(logfile),)) as pool:
        futures = {pool.submit(fn, *t): t for t in tasks}
        for f in as_completed(futures):
            try:
                results.append(f.result())
            except Exception as e:  # noqa: BLE001 - reported below
                log.error("%s: %s", futures[f], e)
                errors.append((futures[f], e))
    if errors:
        raise RuntimeError(f"{len(errors)} task(s) failed: {[t for t, _ in errors]}")
    return results


def status(data: Path | None = None) -> list[dict[str, Any]]:
    """status describes the cache of every labelled realisation."""
    out = []
    for rec, k in realisations(None, data):
        m = read_manifest(cache_dir(rec, k, data))
        out.append({
            "rec_id": rec, "k": k, "stale": stale_reason(rec, k, data),
            "kept": m["counts"]["kept"] if m else None, "bytes": m["bytes"] if m else None,
            "values": sorted(m["values"]) if m else None,
            "pix": pix_stale_reason(rec, k, data) or "current",
        })
    return out


def verify(rec_id: str, k: int, count: int, seed: int, data: Path | None = None) -> dict[str, Any]:
    """verify compares random cached pictures with bits.npz and labels.npz (columns, features, d, y)."""
    d = cache_dir(rec_id, k, data)
    m = read_manifest(d)
    if m is None:
        raise RuntimeError(f"{d}: no cache")
    planes = np.load(d / "planes.npy", mmap_mode="r")
    prop = np.load(d / f"prop_{LABEL_VALUES}.npy", mmap_mode="r")
    with np.load(d / "pictures.npz") as z:
        pic = {key: z[key] for key in z.files}
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(pic["row"]), min(count, len(pic["row"])), replace=False))
    rows = pic["row"][idx].astype(np.int64)
    bits_path = Path(m["sources"]["bits"]["path"])
    ref = features.load_rows(bits_path, rows)
    got = decode_planes(np.asarray(planes[idx]))
    got["prop_value"] = np.asarray(prop[idx])
    for c in features.PICTURE_COLUMNS:
        got[c] = pic[c][idx]
    mismatched = [c for c in features.COLUMNS if not np.array_equal(np.asarray(ref[c]).astype(np.float64),
                                                                    np.asarray(got[c]).astype(np.float64))]
    x0, s0, m0 = features.features(ref, recurrent=True)
    x1, s1, m1 = features.features({c: got[c] for c in features.COLUMNS}, recurrent=True)
    # d and y against labels.npz through the join.
    lab = evaluate.NpzReader(Path(m["sources"]["labels"]["path"]))
    try:
        lpts = lab.load("pts").astype(np.int64) & common.PTS_MASK
    finally:
        lab.close()
    lrow = {p: i for i, p in enumerate(lpts.tolist())}
    want_rows = np.array([lrow[int(p) & common.PTS_MASK] for p in pic["pts"][idx]], np.int64)
    order = np.argsort(want_rows)
    dl = features.load_rows(Path(m["sources"]["labels"]["path"]), want_rows[order], ("d_mean",))["d_mean"]
    dref = np.empty_like(dl)
    dref[order] = dl
    return {
        "pictures": int(idx.size),
        "columns_mismatched": mismatched,
        "features_max_abs_x": float(np.abs(x0 - x1).max(initial=0)),
        "features_max_abs_s": float(np.abs(s0 - s1).max(initial=0)),
        "mask_equal": bool(np.array_equal(m0, m1)),
        "d_equal": bool(np.array_equal(dref.view(np.int16), got["d"].view(np.int16))),
        "y_equal": bool(np.array_equal(dref.astype(np.float32) > LABEL_THRESHOLD, got["y"] != 0)),
        "s_nonempty": bool(m1.reshape(len(idx), -1).any(1).all()),
    }


# --- synthetic data (tests) --------------------------------------------------------


def write_synthetic(data: Path, rec_id: str, k: int, n: int = 16, h: int = 3, w: int = 4, seed: int = 0,
                    empty_s: tuple[int, ...] = (), excluded: tuple[int, ...] = (), hidden: tuple[int, ...] = (),
                    name: str = "bits.npz", columns: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """write_synthetic writes a small synthetic realisation under data and returns its bits columns.

    It writes bits.npz (the columns that the cache reads, with a schema 3
    meta and values key label:8), labels.npz (d_mean), the clean trim (the
    same pictures), exclusion.npz (the PTS of the pictures excluded) and
    schedule.json (two patterns). Picture i has PTS 90000 + 3003 i in decode
    order; the last one is at the end of the stream, the pictures in hidden
    are not displayed and those in empty_s have an empty S. With columns, only
    the bits archive name is written, from these columns (another archive of
    the same realisation).
    """
    rd = common.realisation_dir(rec_id, k, data)
    wd = common.work_dir(rec_id, data)
    rd.mkdir(parents=True, exist_ok=True)
    meta = {"schema": features.BITS_SCHEMA, "feature_schema": features.SCHEMA,
            "values": {"key": f"label:{LABEL_THRESHOLD:g}"}, "counts": {"anchors_stored": n}}
    if columns is not None:
        np.savez(rd / name, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8), **columns)
        return columns
    rng = np.random.default_rng(seed)
    pts = 90000 + 3003 * np.arange(n, dtype=np.int64)
    ct = np.array([(1, 3, 3, 2)[i % 4] for i in range(n)], np.uint8)
    cols: dict[str, np.ndarray] = {
        "pts": pts, "decode_index": np.arange(n, dtype=np.int32), "coding_type": ct,
        "misref": rng.random((n, 2)) < 0.2, "distance": rng.integers(-4, 5, (n, 2)).astype(np.int8),
        "activity": rng.integers(0, 4000, n).astype(np.int32), "activity_known": rng.random(n) < 0.8,
        "quantiser": rng.integers(0, 32, (n, h)).astype(np.uint8), "src_unknown": rng.random(n) < 0.2,
        "pts_derived": np.zeros(n, bool), "displayed": ~np.isin(np.arange(n), hidden),
        "eos": np.arange(n) == n - 1,
    }
    for c in BIT_COLUMNS:
        cols[c] = (rng.random((n, h, w)) < (0.2 if c == "lost" else 0.5)).astype(np.uint8)
    cols["lost"][:, 0, 0] = 1
    for i in empty_s:
        cols["lost"][i] = cols["reach"][i] = 0
    for c in ("src_intra", "src_lost"):
        cols[c] = rng.integers(0, 3, (n, h, w)).astype(np.uint8)
    for c in ("frac", "max", "src_damage", "b3", "prop_value"):
        cols[c] = rng.random((n, h, w)).astype(np.float16)
    cols["src_motion"] = (rng.random((n, h, w)) * 40).astype(np.float16)
    cols["mv"] = rng.integers(-300, 300, (n, h, w, 4)).astype(np.int16)
    cols["mvdiff"] = rng.integers(0, 600, (n, h, w)).astype(np.int16)
    cols["bits"] = rng.integers(0, 32767, (n, h, w)).astype(np.int16)
    np.savez(rd / name, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8), **cols)
    np.savez(rd / "labels.npz", pts=pts, d_mean=(rng.random((n, h, w)) * 16).astype(np.float16))
    np.savez(wd / "clean_trim.npz", pts=pts, coding_type=ct)
    np.savez(wd / "exclusion.npz", excluded_pts=pts[list(excluded)].astype(np.int64))
    half = int(pts[n // 2])
    (rd / "schedule.json").write_text(json.dumps([
        {"pts_start": int(pts[0]), "pts_end": half, "pattern": "a"},
        {"pts_start": half, "pts_end": int(pts[-1]) + 3003, "pattern": "b"},
    ]))
    return cols


def write_synthetic_pix(data: Path, rec_id: str, k: int, columns: dict[str, np.ndarray], seed: int = 0,
                        pts_shift: int = 0) -> dict[str, np.ndarray]:
    """write_synthetic_pix writes a pix.npz for the bits columns of write_synthetic and returns its arrays.

    Model B runs (b_ok) for most displayed pictures with a non-empty S; the
    others get zeros, as m2vcdata writes them. pts_shift moves the time
    stamps (a pix.npz of other pictures).
    """
    rng = np.random.default_rng(seed + 100)
    n, h, w = columns["lost"].shape
    s_any = ((columns["lost"] != 0) | (columns["reach"] != 0)).reshape(n, -1).any(1)
    has = columns["displayed"].astype(bool) & (rng.random(n) < 0.9)
    ok = has & s_any & (rng.random(n) < 0.85)
    pix = (rng.normal(0, 2, (n, features.PIX_CHANNELS, h, w)) * ok[:, None, None, None]).astype(np.float16)
    sc = (rng.normal(0, 2, (n, features.PIX_SCALARS)) * ok[:, None]).astype(np.float16).astype(np.float32)
    meta = {"pix_schema": features.PIX_SCHEMA, "pixel_schema": features.PIXEL_SCHEMA,
            "feature_schema_b": features.SCHEMA_B, "channels": list(features.PIX_CHANNEL_NAMES),
            "scalars": list(features.PIX_SCALAR_NAMES), "width": w, "height": h, "counts": {"b_ok": int(ok.sum())}}
    arrays = {"decode_index": columns["decode_index"], "pts": columns["pts"] + pts_shift, "has_frame": has,
              "b_ok": ok, "pix": pix, "pix_scalars": sc}
    np.savez(common.realisation_dir(rec_id, k, data) / PIX_SOURCE, meta=common.meta_array(meta), **arrays)
    return arrays


def selftest_pix() -> None:
    """selftest_pix adds the pixel features of a synthetic realisation and checks rows, staleness and refusals."""
    import tempfile

    with tempfile.TemporaryDirectory() as t:
        data = Path(t)
        rec = "synthetic"
        cols = write_synthetic(data, rec, 0, empty_s=(2,), excluded=(5,), hidden=(7,))
        build_one(rec, 0, data, budget_gb=1, reserve_gb=0)
        assert pix_stale_reason(rec, 0, data) == "no pixel features"
        want = write_synthetic_pix(data, rec, 0, cols)
        e = add_pix(rec, 0, data, budget_gb=1, reserve_gb=0)
        d = cache_dir(rec, 0, data)
        with np.load(d / "pictures.npz") as z:
            rows = z["row"]
        got = np.load(d / PIX_FILE, mmap_mode="r")
        assert np.array_equal(np.asarray(got).view(np.int16), want["pix"][rows].view(np.int16))
        with np.load(d / PIX_PICTURES) as z:
            assert np.array_equal(z["b_ok"], want["b_ok"][rows]) and np.array_equal(z["pix_scalars"], want["pix_scalars"][rows])
            assert np.array_equal(z["has_frame"], want["has_frame"][rows])
        assert e["counts"]["b_ok"] == int(want["b_ok"][rows].sum()) > 0 and pix_stale_reason(rec, 0, data) is None
        assert add_pix(rec, 0, data, budget_gb=1, reserve_gb=0) == e
        # A changed pix.npz makes the entry stale; a deleted one does not.
        os.utime(common.realisation_dir(rec, 0, data) / PIX_SOURCE, (1, 1))
        assert pix_stale_reason(rec, 0, data) == "source pix.npz changed"
        add_pix(rec, 0, data, budget_gb=1, reserve_gb=0, delete_source=True)
        assert pix_stale_reason(rec, 0, data) is None
        assert not (common.realisation_dir(rec, 0, data) / PIX_SOURCE).exists()
        # Other pictures, another layout or another grid are refused.
        for kind in ("pts", "schema", "grid"):
            write_synthetic_pix(data, rec, 0, cols, pts_shift=1 if kind == "pts" else 0)
            path = common.realisation_dir(rec, 0, data) / PIX_SOURCE
            if kind != "pts":
                with np.load(path) as z:
                    arrays = {key: z[key] for key in z.files}
                meta = common.read_meta(arrays)
                meta.update({"pix_schema": 9} if kind == "schema" else {"width": 99})
                arrays["meta"] = common.meta_array(meta)
                np.savez(path, **arrays)
            try:
                add_pix(rec, 0, data, budget_gb=1, reserve_gb=0, force=True)
            except (ValueError, frames.FramesError):
                continue
            raise AssertionError(f"pix.npz with another {kind} accepted")


def selftest_build() -> None:
    """selftest_build builds the cache of a synthetic realisation and checks the picture selection, verify,
    the value sources and the staleness rules."""
    import tempfile

    with tempfile.TemporaryDirectory() as t:
        data = Path(t)
        rec = "synthetic"
        cols = write_synthetic(data, rec, 0, empty_s=(2,), excluded=(5,), hidden=(7,))
        # Picture 1 has an MB in reach and an untouched one (lost and reach 0) for the swap below.
        for c, v in (("lost", 0), ("reach", 1)):
            cols[c][1, 1, 1] = v
        for c in ("lost", "reach"):
            cols[c][1, 2, 2] = 0
        write_synthetic(data, rec, 0, columns=cols)
        build_one(rec, 0, data, budget_gb=1, reserve_gb=0)
        d = cache_dir(rec, 0, data)
        with np.load(d / "pictures.npz") as z:
            rows = z["row"].tolist()
            assert z["pattern"].tolist() == [0] * 5 + [1] * 7, z["pattern"]
        # Dropped: 2 (empty S), 5 (excluded), 7 (not displayed), 15 (end of stream).
        assert rows == [0, 1, 3, 4, 6, 8, 9, 10, 11, 12, 13, 14], rows
        assert stale_reason(rec, 0, data) is None
        v = verify(rec, 0, 100, 0, data)
        assert not v["columns_mismatched"] and v["features_max_abs_x"] == 0 and v["d_equal"] and v["y_equal"]
        assert v["s_nonempty"] and v["pictures"] == len(rows), v

        # Another archive that differs only in prop_value is accepted and copied.
        other = {c: a.copy() for c, a in cols.items()}
        other["prop_value"] = np.random.default_rng(9).random(other["prop_value"].shape).astype(np.float16)
        write_synthetic(data, rec, 0, name="bits_p.npz", columns=other)
        add_values(rec, 0, "p", "bits_p.npz", data, budget_gb=1, reserve_gb=0)
        prop = np.load(d / "prop_p.npy")
        assert np.array_equal(prop.view(np.int16), other["prop_value"][rows].view(np.int16))
        assert read_manifest(d)["values"]["p"]["file"] == "prop_p.npy"

        # Differences that keep |S| of every picture are refused: a moved reach MB, frac, a picture column.
        def moved(c: dict[str, np.ndarray]) -> None:
            """moved moves a reach MB of picture 1 to another position (|S| stays)."""
            c["reach"][1, 1, 1], c["reach"][1, 2, 2] = 0, 1

        def frac(c: dict[str, np.ndarray]) -> None:
            """frac changes one frac value of a kept picture."""
            c["frac"][3, 1, 2] += np.float16(0.25)

        def misref(c: dict[str, np.ndarray]) -> None:
            """misref flips a picture column of a kept picture."""
            c["misref"][4, 0] = ~c["misref"][4, 0]

        for change in (moved, frac, misref):
            bad = {c: a.copy() for c, a in other.items()}
            change(bad)
            write_synthetic(data, rec, 0, name="bits_bad.npz", columns=bad)
            try:
                add_values(rec, 0, "bad", "bits_bad.npz", data, budget_gb=1, reserve_gb=0, force=True)
            except ValueError:
                pass
            else:
                raise AssertionError(f"archive with a changed {change.__name__} accepted")
        # A change in a dropped picture does not matter.
        ok = {c: a.copy() for c, a in other.items()}
        ok["frac"][2] += np.float16(0.25)
        write_synthetic(data, rec, 0, name="bits_ok.npz", columns=ok)
        add_values(rec, 0, "ok", "bits_ok.npz", data, budget_gb=1, reserve_gb=0)

        # Concurrent manifest updates (threads here, processes in practice) keep every entry.
        def bump(i: int) -> None:
            for j in range(20):
                with manifest_update(d) as m_:
                    m_.setdefault("test_updates", {})[f"{i}-{j}"] = j
        threads = [threading.Thread(target=bump, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        m = read_manifest(d)
        assert len(m.pop("test_updates")) == 120
        assert not list(d.glob("*.partial"))
        write_json(d / "manifest.json", m)

        # A layout constant that differs from the manifest makes the cache stale.
        m = read_manifest(d)
        m["flag_bits"]["y"] = 14
        write_json(d / "manifest.json", m)
        assert (stale_reason(rec, 0, data) or "").startswith("layout"), stale_reason(rec, 0, data)
        try:
            check_disk(2 * 10**9, 1, 0, data)
        except RuntimeError:
            pass
        else:
            raise AssertionError("budget not enforced")


def selftest() -> None:
    """selftest checks the plane packing round trip on random columns and a synthetic build."""
    rng = np.random.default_rng(3)
    n, h, w = 3, 4, 5
    cols = {c: rng.integers(0, 2, (n, h, w)).astype(np.uint8) for c in BIT_COLUMNS}
    for c in ("src_intra", "src_lost"):
        cols[c] = rng.integers(0, 3, (n, h, w)).astype(np.uint8)
    for c in ("frac", "max", "src_damage", "b3"):
        cols[c] = rng.random((n, h, w)).astype(np.float16)
    cols["src_motion"] = (rng.random((n, h, w)) * 300).astype(np.float16)
    cols["mv"] = rng.integers(-2048, 2048, (n, h, w, 4)).astype(np.int16)
    cols["mvdiff"] = rng.integers(0, 4096, (n, h, w)).astype(np.int16)
    cols["bits"] = rng.integers(0, 32767, (n, h, w)).astype(np.int16)
    d = (rng.random((n, h, w)) * 20).astype(np.float16)
    d[0, 0, 0] = 8.0
    d[0, 0, 1] = np.nextafter(np.float16(8), np.float16(9))
    got = decode_planes(encode_planes(cols, d))
    for c, v in cols.items():
        assert np.array_equal(got[c], v), c
    assert np.array_equal(got["d"].view(np.int16), d.view(np.int16))
    assert np.array_equal(got["y"] != 0, d.astype(np.float32) > 8)
    assert got["y"][0, 0, 0] == 0 and got["y"][0, 0, 1] == 1
    pos, gop = picture_positions(np.array([5, 7, 99, 9]), {5: (0, 1), 7: (1, 1), 9: (2, 2)})
    assert pos.tolist() == [0, 1, 1, 2] and gop.tolist() == [1, 1, 1, 2]
    selftest_build()
    selftest_pix()
    print("cache selftest: passed")


def main(argv: list[str] | None = None) -> int:
    """main is the command-line entry point."""
    parser = argparse.ArgumentParser(description="Memory-mapped training cache of models A and B.")
    parser.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    sub = parser.add_subparsers(dest="command")
    b = sub.add_parser("build", help="build or refresh the caches")
    v = sub.add_parser("values", help="add a value source (prop_value of another bits archive)")
    x = sub.add_parser("pix", help="add the pixel features of model B (pix.npz of the pipeline step pix)")
    for p in (b, v, x):
        p.add_argument("--only", nargs="*", help="rec_ids (default: every labelled recording)")
        p.add_argument("--workers", type=int, default=4 if p is x else 6, help="parallel processes")
        p.add_argument("--force", action="store_true", help="rebuild even if current")
        p.add_argument("--budget-gb", type=float, default=DEFAULT_BUDGET_GB, help="disk budget of the whole cache")
        p.add_argument("--reserve-gb", type=float, default=DEFAULT_RESERVE_GB, help="free space to keep on the disk")
    v.add_argument("--name", required=True, help="name of the value source (prop_<name>.npy)")
    v.add_argument("--bits-name", required=True, help="the bits archive in each realisation directory")
    x.add_argument("--delete-source", action="store_true", help="delete pix.npz once cached")
    sub.add_parser("status", help="list the caches")
    q = sub.add_parser("verify", help="compare cached pictures with bits.npz and labels.npz")
    q.add_argument("--rec", required=True)
    q.add_argument("--k", type=int, default=0)
    q.add_argument("--count", type=int, default=64)
    q.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    if args.command is None:
        parser.print_help()
        return 2
    if args.command == "status":
        total = 0
        for s in status():
            total += s["bytes"] or 0
            print(json.dumps(s))
        print(f"total {total / GB:.1f} GB")
        return 0
    if args.command == "verify":
        r = verify(args.rec, args.k, args.count, args.seed)
        print(json.dumps(r, indent=1))
        ok = (not r["columns_mismatched"] and r["features_max_abs_x"] == 0 and r["features_max_abs_s"] == 0
              and r["mask_equal"] and r["d_equal"] and r["y_equal"] and r["s_nonempty"])
        return 0 if ok else 1
    logfile = common.logs_dir() / f"cache-{time.strftime('%Y%m%d-%H%M%S')}.log"
    logfile.parent.mkdir(parents=True, exist_ok=True)
    common.setup_logging(logfile)
    t0 = time.monotonic()
    if args.command == "build":
        tasks = []
        for rec, k in realisations(args.only):
            why = "forced" if args.force else stale_reason(rec, k)
            if why:
                log.info("%s r%d: build (%s)", rec, k, why)
                tasks.append((rec, k, args.budget_gb, args.reserve_gb))
        # The largest first, so the pool ends evenly.
        tasks.sort(key=lambda t: -(Path(sources(t[0], t[1])["bits"]["path"]).stat().st_size))
        # The workers check the disk one by one, before the others have written; check the sum here.
        need, replacing = 0, 0
        for rec, k, *_ in tasks:
            n, r = plan_bytes(rec, k)
            need, replacing = need + n, replacing + r
        check_disk(need, args.budget_gb, args.reserve_gb, replacing=replacing)
        results = _run(tasks, _build_task, args.workers, logfile)
    elif args.command == "pix":
        tasks = []
        for rec, k in realisations(args.only):
            why = "forced" if args.force else pix_stale_reason(rec, k)
            if why:
                log.info("%s r%d: pixel features (%s)", rec, k, why)
                tasks.append((rec, k, args.budget_gb, args.reserve_gb, args.force, args.delete_source))
        need = 0
        for rec, k, *_ in tasks:
            m = read_manifest(cache_dir(rec, k)) or {}
            h, w = m.get("grid", (0, 0))
            need += m.get("counts", {}).get("kept", 0) * features.PIX_CHANNELS * h * w * 2
        check_disk(need, args.budget_gb, args.reserve_gb)
        results = _run(tasks, _pix_task, args.workers, logfile)
    else:
        tasks = [(rec, k, args.name, args.bits_name, args.budget_gb, args.reserve_gb, args.force)
                 for rec, k in realisations(args.only)]
        results = _run(tasks, _values_task, args.workers, logfile)
    log.info("%d task(s) in %.0f s; cache %.1f GB", len(results), time.monotonic() - t0, cache_usage() / GB)
    return 0


if __name__ == "__main__":
    sys.exit(main())
