"""Visualisation: blind threshold-study sheets and full-frame triptychs.

Sub-commands (run from the training directory)::

    python -m m2vconceal_train.viz threshold-sheets
    python -m m2vconceal_train.viz frames --rec <rec_id> --realisation 0 --pts 123456 --overlay label reach

``threshold-sheets`` samples MBs inside reach from the study recordings of
the registry (registry.study_recordings(): the TRAINING recordings of one
fold minus the series that another fold tests on, so the threshold is
chosen on data that no fold tests on), stratified by d_mean
bins, 24 per bin and set. Each MB is shown as a 5x5-MB window (80x80 luma
samples) of the damaged decode, upscaled x3 (nearest) vertically and by
3 x SAR horizontally (x4 for 1440x1080 at 16:9), so tiles show the geometry
viewers see, with a 1-px outline just outside the centre MB. Tiles are shuffled with the set's seed and laid
out 6x4 per PNG, labelled only by an index number, so the rater sees neither
the d band nor anything about the source. The key (index -> recording, PTS,
MB, d) is written separately to DATA/viz/key_set<seed>.csv. A second sheet
set with the same crops from the clean decode is written for the report.
Sets with different seeds are disjoint. The sample depends only on the
seeds and the data: each candidate MB's random key is a hash of (seed,
rec_id, realisation, picture, row, column), not of the scan order.

``frames`` renders clean | damaged | |dY| heatmap triptychs (each panel
downscaled to 720 pixels wide, height by the display aspect, i.e. corrected
for the sample aspect ratio) with the MB grid and optional outlines of
baseline, label or model masks (``model[:t]`` reads ``--scores npz[:key]``,
for example the m2vcrun output). ``--scores`` is repeatable with names
(``--scores A=pattern --scores B=pattern --overlay A B``), so the maps of
model A and model B can be outlined side by side. A model mask is p > t at
``name:t`` or else at the npz meta operating point; an npz of m2vcrun with
frames has one per model (threshold, threshold_b) and its model column
picks the threshold of the model that ran on each picture (the legend
says which). ``--select FILE`` renders every picture of a selection file
instead of ``--pts``.

``select`` draws a seeded selection of test pictures of a fold, stratified
by coding type (I/P/B) and the picture's positive share (0-1%, 1-5%, 5-20%,
>= 20%), one per stratum by default (12 per fold), and writes
DATA/eval/select_<fold>.json. It reads only bits and labels, so it is made
before any model result exists, and it refuses to overwrite a selection.

``rank`` lists the k pictures with the largest and smallest per-picture F1
difference (inside S, at fixed thresholds) between two scores, for example
the model against B3, in the same file format. A model is thresholded at
its operating point (p > t, from the npz meta unless given; per picture
the threshold of the model that ran, for an npz with per-model
thresholds), a bits baseline at @t or its test-set best-F1 point
(score >= t).

Positive shares (select, rank's minimum) count y = d_mean > t over all MBs
of the picture, like evaluate.py. Selections store the bits row of each
picture; frames --select reads the maps of that row and fails if the bits
file no longer holds the stored PTS there. Model maps are joined to bits
rows by PTS and decode index (evaluate.join_scores); a picture the scores
file does not cover is an error unless --allow-missing-scores.

The sample aspect ratio (SAR) is read from the stream (``--sar auto``) or
given as ``--sar W:H`` (``1:1`` for square pixels).

Only numpy, PIL and PyAV are used (no cv2: it clashes with PyAV's libraries).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import common, registry
from .evaluate import (
    DEFAULT_SCORE_KEY,
    DEFAULT_THRESHOLD,
    NpzReader,
    ScoresJoinError,
    check_scores_join,
    join_pictures,
    join_scores,
    MODEL_B,
    load_excluded,
    meta_threshold,
    model_meta_thresholds,
    parse_score_spec,
    split_suffix,
)

log = logging.getLogger("m2vconceal_train.viz")

# D_EDGES are the d_mean bin edges of the threshold study (last bin open).
D_EDGES = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0, np.inf)
# PER_BIN is the number of MBs per d bin and set.
PER_BIN = 24
# WINDOW is the crop size in MBs (odd, centred on the sampled MB).
WINDOW = 5
# SCALE is the nearest-neighbour upscaling of a crop.
SCALE = 3
# GRID_COLS, GRID_ROWS lay out tiles on one sheet.
GRID_COLS, GRID_ROWS = 6, 4
# OUTLINE is the colour of the centre-MB outline on threshold tiles.
OUTLINE = (242, 166, 0)
# OVERLAY_COLOURS are the categorical colours (first three slots of the
# reference palette, dark-surface steps) for mask outlines on the heatmap.
OVERLAY_COLOURS = ((0x33, 0x8C, 0xED), (0xE7, 0x66, 0x24), (0x00, 0xA8, 0x88))
# HEAT_MAX is the |dY| shown as white in the heatmap (black is 0).
HEAT_MAX = 32.0
# PANEL_WIDTH is the width of one triptych panel.
PANEL_WIDTH = 720


# --- colour and drawing helpers ------------------------------------------------------


def yuv_to_rgb(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """yuv_to_rgb converts limited-range BT.709 4:2:0 planes to RGB uint8.

    Chroma is upsampled by sample repetition. y has shape (h, w); u, v
    (ceil(h/2), ceil(w/2)).
    """
    h, w = y.shape
    uu = np.repeat(np.repeat(u, 2, axis=0), 2, axis=1)[:h, :w].astype(np.float32) - 128.0
    vv = np.repeat(np.repeat(v, 2, axis=0), 2, axis=1)[:h, :w].astype(np.float32) - 128.0
    yy = (y.astype(np.float32) - 16.0) * (255.0 / 219.0)
    cb = uu * (255.0 / 224.0)
    cr = vv * (255.0 / 224.0)
    r = yy + 1.5748 * cr
    g = yy - 0.1873 * cb - 0.4681 * cr
    b = yy + 1.8556 * cb
    return np.clip(np.stack([r, g, b], axis=-1) + 0.5, 0, 255).astype(np.uint8)


def crop_window(frame_h: int, frame_w: int, row: int, col: int, size: int) -> tuple[int, int]:
    """crop_window returns the top-left luma corner of a size-MB window around an MB.

    The window is centred on the MB and shifted to stay inside the frame.
    """
    side = 16 * size
    y0 = 16 * row - 16 * (size // 2)
    x0 = 16 * col - 16 * (size // 2)
    y0 = min(max(y0, 0), max(frame_h - side, 0))
    x0 = min(max(x0, 0), max(frame_w - side, 0))
    return y0, x0


def crop_rgb(
    fr: common.DecodedFrame, row: int, col: int, size: int = WINDOW
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """crop_rgb returns an RGB crop around MB (row, col) and the MB box inside it.

    The box is (top, left, bottom, right) exclusive, clipped to the visible
    lines of the last MB row.
    """
    h, w = fr.y.shape
    y0, x0 = crop_window(h, w, row, col, size)
    side = 16 * size
    y1, x1 = min(y0 + side, h), min(x0 + side, w)
    cy0, cx0 = y0 // 2, x0 // 2
    cy1, cx1 = (y1 + 1) // 2, (x1 + 1) // 2
    rgb = yuv_to_rgb(fr.y[y0:y1, x0:x1], fr.u[cy0:cy1, cx0:cx1], fr.v[cy0:cy1, cx0:cx1])
    top, left = 16 * row - y0, 16 * col - x0
    box = (top, left, min(top + 16, y1 - y0), min(left + 16, x1 - x0))
    return rgb, box


def x_scale(scale: int, sar: Fraction) -> int:
    """x_scale returns the integer horizontal upscaling that matches scale and the SAR."""
    return max(1, round(scale * sar))


def tile_image(
    rgb: np.ndarray, box: tuple[int, int, int, int], scale: int = SCALE, sar: Fraction = Fraction(1)
) -> Image.Image:
    """tile_image upscales a crop (nearest) and outlines the MB box 1 px outside it.

    Rows are repeated scale times and columns x_scale(scale, sar) times, so
    non-square samples (SAR 4:3: x4) are shown with their display shape.
    """
    sx = x_scale(scale, sar)
    w, h = 16 * WINDOW * sx, 16 * WINDOW * scale
    canvas = Image.new("RGB", (w, h), (0, 0, 0))
    img = Image.fromarray(rgb).resize((rgb.shape[1] * sx, rgb.shape[0] * scale), Image.NEAREST)
    canvas.paste(img, (0, 0))
    top, left, bottom, right = box[0] * scale, box[1] * sx, box[2] * scale, box[3] * sx
    # Outside the MB, but kept on the canvas for MBs at the frame edge.
    rect = (max(left - 1, 0), max(top - 1, 0), min(right, w - 1), min(bottom, h - 1))
    ImageDraw.Draw(canvas).rectangle(rect, outline=OUTLINE, width=1)
    return canvas


def _font(size: int) -> ImageFont.ImageFont:
    """_font returns PIL's built-in font at a size."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old PIL
        return ImageFont.load_default()


def sheet(tiles: list[tuple[int, Image.Image]]) -> Image.Image:
    """sheet lays out up to GRID_COLS x GRID_ROWS tiles (of equal size), each under its index number."""
    tw = max((t.width for _, t in tiles), default=16 * WINDOW * SCALE)
    th = max((t.height for _, t in tiles), default=16 * WINDOW * SCALE)
    caption, gap = 26, 8
    width = GRID_COLS * tw + (GRID_COLS + 1) * gap
    height = GRID_ROWS * (th + caption) + (GRID_ROWS + 1) * gap
    out = Image.new("RGB", (width, height), (24, 24, 24))
    draw = ImageDraw.Draw(out)
    font = _font(20)
    for i, (index, tile) in enumerate(tiles):
        r, c = divmod(i, GRID_COLS)
        x = gap + c * (tw + gap)
        y = gap + r * (th + caption + gap)
        draw.text((x + 2, y + 2), f"{index}", fill=(230, 230, 230), font=font)
        out.paste(tile, (x, y + caption))
    return out


# --- decoding ------------------------------------------------------------------------


def parse_sar(spec: str) -> Fraction | None:
    """parse_sar parses "auto" (None) or "W:H" / "W/H" / a number."""
    if spec == "auto":
        return None
    try:
        v = Fraction(spec.replace(":", "/"))
    except (ValueError, ZeroDivisionError) as e:
        raise argparse.ArgumentTypeError(f"bad SAR {spec!r}") from e
    if v <= 0:
        raise argparse.ArgumentTypeError(f"bad SAR {spec!r}")
    return v


def sample_aspect(path: str | Path) -> Fraction:
    """sample_aspect returns the sample aspect ratio of a TS's video stream (1 if unknown).

    It is read from the stream parameters (sequence header and display
    extension as probed by libavformat), so one value per file is assumed.
    """
    import av

    with av.open(str(path)) as c:
        if not c.streams.video:
            return Fraction(1)
        s = c.streams.video[0]
        sar = s.sample_aspect_ratio or s.codec_context.sample_aspect_ratio
    if not sar or sar <= 0:
        log.warning("%s: unknown sample aspect ratio; assuming square samples", Path(path).name)
        return Fraction(1)
    return Fraction(sar.numerator, sar.denominator)


def collect_frames(path: str, want: list[int]) -> dict[int, common.DecodedFrame]:
    """collect_frames decodes a TS and returns the frames with the wanted PTS.

    Decoding stops as soon as every wanted PTS has been seen.
    """
    left = {int(p) & common.PTS_MASK for p in want}
    out: dict[int, common.DecodedFrame] = {}
    for fr in common.iter_frames_by_pts(path):
        if fr.pts in left:
            out[fr.pts] = fr
            left.discard(fr.pts)
            if not left:
                break
    return out


def collect_crops(path: str, items: list[tuple[int, int, int]]) -> dict[tuple[int, int, int], tuple[np.ndarray, tuple]]:
    """collect_crops decodes a TS and returns RGB crops for (pts, row, col) items."""
    frames = collect_frames(path, [p for p, _, _ in items])
    out = {}
    for p, r, c in items:
        fr = frames.get(p & common.PTS_MASK)
        if fr is not None:
            out[(p, r, c)] = crop_rgb(fr, r, c)
    return out


# --- threshold sheets ---------------------------------------------------------------------


def study_recordings() -> list[registry.Recording]:
    """study_recordings returns the recordings of the threshold study (the registry's "study")."""
    return registry.study_recordings()


@dataclass(frozen=True)
class Source:
    """Source is one realisation the threshold study samples from."""

    # rec_id is the recording.
    rec_id: str
    # k is the realisation number.
    k: int
    # bits, labels are the realisation's npz files.
    bits: Path
    labels: Path
    # trim is the damaged (trimmed) TS that was labelled.
    trim: Path
    # clean is the source recording.
    clean: Path
    # exclusion is the recording's exclusion.npz (optional).
    exclusion: Path | None


def find_sources(recs: list[str], data: Path) -> list[Source]:
    """find_sources lists the realisations of recs with every needed file present."""
    out = []
    for rec in recs:
        clean = registry.by_id(rec).path(data)
        wd = common.work_dir(rec, data)
        excl = wd / "exclusion.npz"
        for d in sorted(wd.glob("r[0-9]*")):
            bits, labels, trim = d / "bits.npz", d / "labels.npz", d / "trim.ts"
            if clean is None or not (bits.exists() and labels.exists() and trim.exists()):
                log.warning("%s: missing recording, bits.npz, labels.npz or trim.ts; skipped", d)
                continue
            out.append(Source(rec, int(d.name[1:]), bits, labels, trim, clean, excl if excl.exists() else None))
    return out


_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def _mix64(x: np.ndarray) -> np.ndarray:
    """_mix64 is the splitmix64 finaliser on uint64 arrays (wrapping arithmetic)."""
    x = np.asarray(x, dtype=np.uint64)
    x = (x + np.uint64(0x9E3779B97F4A7C15)) & _M64
    x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & _M64
    x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & _M64
    return x ^ (x >> np.uint64(31))


def source_salt(seed: int, rec_id: str, k: int) -> int:
    """source_salt returns a 64-bit value identifying (seed, recording, realisation)."""
    h = hashlib.blake2b(f"{seed}/{rec_id}/{k}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little")


def candidate_keys(salt: int, picture: np.ndarray, row: np.ndarray, col: np.ndarray) -> np.ndarray:
    """candidate_keys returns uniform [0, 1) keys of MBs, a pure function of salt and position.

    The key depends only on (seed, rec_id, realisation) through salt and on
    the MB's picture index (decode order in bits.npz), row and column, so the
    sample does not depend on the chunk size or the order of the scan.
    """
    pos = (
        (np.asarray(picture, dtype=np.uint64) << np.uint64(24))
        | (np.asarray(row, dtype=np.uint64) << np.uint64(12))
        | np.asarray(col, dtype=np.uint64)
    )
    h = _mix64(_mix64(pos) ^ np.uint64(salt))
    return (h >> np.uint64(11)).astype(np.float64) * 2.0**-53


class BinSampler:
    """BinSampler keeps, per d bin, the candidates with the smallest keys.

    Keeping the n smallest of i.i.d. uniform keys is a uniform sample without
    replacement, computed in one streaming pass. The keys are hashes of the
    candidates' identity (candidate_keys), so the sample is reproducible and
    independent of how the scan is chunked.
    """

    def __init__(self, seed: int, bins: int, keep: int) -> None:
        self.seed = seed
        self.keep = keep
        # Per bin: keys and candidate records (source, picture, row, col, d).
        self.keys = [np.zeros(0) for _ in range(bins)]
        self.recs = [np.zeros((0, 5)) for _ in range(bins)]

    def offer(self, b: int, rec: np.ndarray, keys: np.ndarray) -> None:
        """offer adds candidates (rows of rec, with their keys) of bin b."""
        if self.keys[b].size >= self.keep:
            # Only candidates that can enter the kept set (ties included).
            hit = keys <= self.keys[b].max()
            rec, keys = rec[hit], keys[hit]
        if rec.shape[0] == 0:
            return
        keys = np.concatenate([self.keys[b], keys])
        recs = np.concatenate([self.recs[b], rec])
        if keys.size > self.keep:
            # Equal keys are ordered by the record, so the kept set never
            # depends on the order candidates arrive in.
            idx = np.lexsort((recs[:, 3], recs[:, 2], recs[:, 1], recs[:, 0], keys))[: self.keep]
            keys, recs = keys[idx], recs[idx]
        self.keys[b], self.recs[b] = keys, recs

    def ordered(self, b: int) -> np.ndarray:
        """ordered returns the kept candidates of bin b by increasing key."""
        r = self.recs[b]
        return r[np.lexsort((r[:, 3], r[:, 2], r[:, 1], r[:, 0], self.keys[b]))]


def scan_candidates(sources: list[Source], seeds: list[int], per_bin: int, chunk: int) -> list[BinSampler]:
    """scan_candidates streams every source and samples MBs inside reach per d bin."""
    nb = len(D_EDGES) - 1
    samplers = [BinSampler(s, nb, per_bin * (i + 1)) for i, s in enumerate(seeds)]
    edges = np.asarray(D_EDGES[1:-1], dtype=np.float32)
    for si, src in enumerate(sources):
        log.info("scanning %s r%d", src.rec_id, src.k)
        salts = [source_salt(s.seed, src.rec_id, src.k) for s in samplers]
        bits, labels = NpzReader(src.bits), NpzReader(src.labels)
        try:
            pts = bits.load("pts").astype(np.int64) & common.PTS_MASK
            n = pts.size
            derived = bits.load("pts_derived").astype(bool) if "pts_derived" in bits else np.zeros(n, bool)
            eos = bits.load("eos").astype(bool) if "eos" in bits else np.zeros(n, bool)
            use, lab_row, _ = join_pictures(
                pts,
                derived,
                bits.load("displayed").astype(bool),
                eos,
                labels.load("pts").astype(np.int64) & common.PTS_MASK,
                load_excluded(src.exclusion),
            )
            d_mean = labels.load("d_mean")
            start = 0
            for lost, reach in zip(bits.chunks("lost", chunk), bits.chunks("reach", chunk)):
                m = lost.shape[0]
                sel = np.flatnonzero(use[start : start + m])
                if sel.size:
                    s_mask = (lost[sel] > 0) | (reach[sel] > 0)
                    d = d_mean[lab_row[start + sel]].astype(np.float32)
                    pic, row, col = np.nonzero(s_mask)
                    dv = d[pic, row, col]
                    b = np.searchsorted(edges, dv, side="right")
                    rec = np.stack(
                        [np.full(pic.size, si), start + sel[pic], row, col, dv], axis=1
                    ).astype(np.float64)
                    keys = [candidate_keys(salt, start + sel[pic], row, col) for salt in salts]
                    for bi in range(nb):
                        hit = b == bi
                        for smp, kk in zip(samplers, keys):
                            smp.offer(bi, rec[hit], kk[hit])
                start += m
        finally:
            bits.close()
            labels.close()
    return samplers


def pick_sets(samplers: list[BinSampler], per_bin: int) -> list[list[np.ndarray]]:
    """pick_sets returns per set and bin the chosen candidates, disjoint across sets."""
    taken: set[tuple[int, int, int, int]] = set()
    out = []
    for smp in samplers:
        per = []
        for b in range(len(D_EDGES) - 1):
            chosen = []
            for rec in smp.ordered(b):
                key = tuple(int(v) for v in rec[:4])
                if key in taken:
                    continue
                chosen.append(rec)
                taken.add(key)
                if len(chosen) == per_bin:
                    break
            if len(chosen) < per_bin:
                log.warning("bin %d: only %d candidates", b, len(chosen))
            per.append(np.array(chosen).reshape(-1, 5))
        out.append(per)
    return out


def threshold_sheets(opts: argparse.Namespace) -> None:
    """threshold_sheets writes the blind sheets, the clean sheets and the keys."""
    data = opts.data.expanduser() if opts.data else common.data_dir()
    recs = opts.recs or [r.rec_id for r in study_recordings()]
    sources = find_sources(recs, data)
    if not sources:
        raise SystemExit("no source realisation found")
    samplers = scan_candidates(sources, opts.seeds, opts.per_bin, opts.chunk)
    sets = pick_sets(samplers, opts.per_bin)

    # Picture pts per source, to translate picture indices to PTS.
    pts_of = []
    for src in sources:
        r = NpzReader(src.bits)
        try:
            pts_of.append(r.load("pts").astype(np.int64) & common.PTS_MASK)
        finally:
            r.close()
    # Decode each needed file once (in parallel) and crop every chosen MB.
    jobs: dict[str, list[tuple[int, int, int]]] = {}
    for per in sets:
        for recs_b in per:
            for rec in recs_b:
                si, pi, row, col = (int(v) for v in rec[:4])
                item = (int(pts_of[si][pi]), row, col)
                for path in (str(sources[si].trim), str(sources[si].clean)):
                    jobs.setdefault(path, []).append(item)
    crops: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=opts.workers) as ex:
        futs = {path: ex.submit(collect_crops, path, items) for path, items in jobs.items()}
        for path, f in futs.items():
            crops[path] = f.result()
            log.info("decoded %s: %d crops", Path(path).name, len(crops[path]))
    # One SAR per source (from the damaged stream), so both sheet sets match.
    sars = [opts.sar or sample_aspect(src.trim) for src in sources]

    out_root = (opts.out_dir.expanduser() if opts.out_dir else data / "viz")
    for seed, per in zip(opts.seeds, sets):
        rows = []
        for b, recs_b in enumerate(per):
            for rec in recs_b:
                si, pi, row, col = (int(v) for v in rec[:4])
                rows.append((si, pi, row, col, float(rec[4]), b))
        order = np.random.default_rng(seed).permutation(len(rows))
        rows = [rows[i] for i in order]
        damaged_dir = out_root / "threshold" / f"set{seed}"
        clean_dir = out_root / "threshold" / f"set{seed}_clean"
        damaged_dir.mkdir(parents=True, exist_ok=True)
        clean_dir.mkdir(parents=True, exist_ok=True)
        per_sheet = GRID_COLS * GRID_ROWS
        key_rows = []
        tiles: dict[str, list] = {"damaged": [], "clean": []}
        for index, (si, pi, row, col, d, b) in enumerate(rows, start=1):
            src = sources[si]
            p = int(pts_of[si][pi])
            for kind, path in (("damaged", src.trim), ("clean", src.clean)):
                got = crops[str(path)].get((p, row, col))
                if got is None:
                    raise RuntimeError(f"{path.name}: frame pts {p} not decoded")
                tiles[kind].append((index, tile_image(*got, sar=sars[si])))
            key_rows.append(
                {
                    "index": index,
                    "sheet": (index - 1) // per_sheet + 1,
                    "rec_id": src.rec_id,
                    "realisation": src.k,
                    "picture": pi,
                    "pts": p,
                    "mb_row": row,
                    "mb_col": col,
                    "d_mean": f"{d:.4f}",
                    "bin_lo": D_EDGES[b],
                    "bin_hi": D_EDGES[b + 1],
                    "sar": f"{sars[si].numerator}:{sars[si].denominator}",
                }
            )
        for kind, folder in (("damaged", damaged_dir), ("clean", clean_dir)):
            ts = tiles[kind]
            for s in range(0, len(ts), per_sheet):
                sheet(ts[s : s + per_sheet]).save(folder / f"sheet_{s // per_sheet + 1:02d}.png")
        key = out_root / f"key_set{seed}.csv"
        with key.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(key_rows[0].keys()) if key_rows else ["index"])
            w.writeheader()
            w.writerows(key_rows)
        log.info("set %d: %d tiles, sheets in %s, key %s", seed, len(rows), damaged_dir, key)


# --- frames ---------------------------------------------------------------------------------


# MASK_NAMES are the overlay sources: the label, the bits.npz maps and a model scores npz.
MASK_NAMES = ("label", "lost", "reach", "frac", "max", "b3", "model")
# MODEL_SCORES is the name of an unnamed --scores source (the "model" overlay).
MODEL_SCORES = "model"


@dataclass(frozen=True)
class Overlay:
    """Overlay is one MB mask drawn as cell outlines."""

    # name is the mask source: one of MASK_NAMES or the name of a --scores source.
    name: str
    # threshold applies to label (d_mean > t), scores (p > t) and the other continuous maps (>= t).
    threshold: float | None


def _score_name(name: str) -> bool:
    """_score_name tells whether a name can name a scores source."""
    return bool(name) and name.replace("_", "").isalnum()


def parse_overlay(spec: str) -> Overlay:
    """parse_overlay parses "name" or "name:threshold" (a name of MASK_NAMES or of a --scores source)."""
    name, _, t = spec.partition(":")
    if name not in MASK_NAMES and not _score_name(name):
        raise argparse.ArgumentTypeError(f"unknown overlay {name!r}")
    try:
        return Overlay(name, float(t) if t else None)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"bad overlay threshold in {spec!r}") from e


@dataclass(frozen=True)
class ScoreMap:
    """ScoreMap is the map of one scores source for one picture."""

    # values is the (H, W) p map.
    values: np.ndarray
    # threshold is the operating threshold of the picture: of the model that ran, from the npz meta (None: absent).
    threshold: float | None = None
    # model is the model that ran (0: A, 1: B; None: no model column).
    model: int | None = None


# DEFAULT_MAP_THRESHOLD applies to frac, max and b3 overlays without an
# explicit threshold. A model overlay needs ``model:t`` or the npz meta
# "threshold" (the model's operating point); it never falls back to this.
DEFAULT_MAP_THRESHOLD = 0.5


@dataclass(frozen=True)
class PictureMaps:
    """PictureMaps holds the MB maps of one picture available for overlays."""

    # bits are the bits.npz maps (None if absent).
    bits: dict[str, np.ndarray] | None
    # d is the label d_mean (None if absent).
    d: np.ndarray | None
    # scores are the maps of the scores sources by name (absent: no map).
    scores: dict[str, ScoreMap] = field(default_factory=dict)


def overlay_mask(ov: Overlay, maps: PictureMaps, t_label: float) -> tuple[np.ndarray, str] | None:
    """overlay_mask returns the (H, W) mask of an overlay and its legend text, or None if unavailable."""
    if ov.name == "label":
        if maps.d is None:
            return None
        t = ov.threshold if ov.threshold is not None else t_label
        return maps.d.astype(np.float32) > t, f"label (d>{t:g})"
    if ov.name not in BITS_MAPS:
        sm = maps.scores.get(ov.name)
        if sm is None:
            return None
        t = ov.threshold if ov.threshold is not None else sm.threshold
        if t is None:
            raise SystemExit(f"{ov.name} overlay: the scores npz meta has no threshold; give {ov.name}:<t>")
        ran = "" if sm.model is None else f", {'B' if sm.model == MODEL_B else 'A'} ran"
        return sm.values.astype(np.float32) > t, f"{ov.name} (p>{t:g}{ran})"
    if maps.bits is None or ov.name not in maps.bits:
        return None
    a = maps.bits[ov.name].astype(np.float32)
    if ov.name in ("lost", "reach"):
        return a > 0, ov.name
    t = ov.threshold if ov.threshold is not None else DEFAULT_MAP_THRESHOLD
    return a >= t, f"{ov.name}>={t:g}"


# BITS_MAPS are the bits.npz MB maps available as overlays.
BITS_MAPS = ("lost", "reach", "frac", "max", "b3")


def _read_rows(path: Path, names: tuple[str, ...], rows: list[int], chunk: int = 256) -> dict[int, dict[str, np.ndarray]]:
    """_read_rows returns, per wanted row index of an npz, the rows of the named arrays.

    Each array is streamed once in chunks and only the wanted rows are kept,
    so memory stays bounded however many rows are requested. Rows past the
    end are left out.
    """
    r = NpzReader(path)
    try:
        out: dict[int, dict[str, np.ndarray]] = {}
        idx = np.array(sorted(set(int(i) for i in rows if i >= 0)), dtype=np.int64)
        for name in names:
            if name not in r or not idx.size:
                continue
            start = 0
            for part in r.chunks(name, chunk):
                m = part.shape[0]
                lo, hi = np.searchsorted(idx, [start, start + m])
                for i in idx[lo:hi].tolist():
                    out.setdefault(i, {})[name] = part[i - start].copy()
                start += m
                if start > idx[-1]:
                    break
    finally:
        r.close()
    return out


def first_rows(path: Path, want: list[int]) -> dict[int, int]:
    """first_rows returns, per wanted PTS present in an npz, its first row."""
    r = NpzReader(path)
    try:
        pts = r.load("pts").astype(np.int64) & common.PTS_MASK
    finally:
        r.close()
    first: dict[int, int] = {}
    for i, p in enumerate(pts.tolist()):
        first.setdefault(p, i)
    return {p: first[p] for p in want if p in first}


def _rows_by_pts(
    path: Path, names: tuple[str, ...], want: list[int], chunk: int = 256
) -> dict[int, dict[str, np.ndarray]]:
    """_rows_by_pts returns, per wanted PTS present in an npz, the rows of the named arrays (first row of a PTS)."""
    rows = first_rows(path, want)
    got = _read_rows(path, names, list(rows.values()), chunk)
    return {p: got.get(i, {}) for p, i in rows.items()}


def check_rows(bits_path: Path, rows: dict[int, int]) -> None:
    """check_rows verifies that each stored bits row still holds its PTS (the bits file may have been rebuilt)."""
    r = NpzReader(bits_path)
    try:
        pts = r.load("pts").astype(np.int64) & common.PTS_MASK
    finally:
        r.close()
    bad = [(p, i) for p, i in rows.items() if not 0 <= i < pts.size or int(pts[i]) != p]
    if bad:
        raise SystemExit(f"{bits_path}: {len(bad)} stored rows no longer hold their PTS (for example {bad[:3]}); "
                         "the bits file changed since the selection was made")


def model_rows(
    scores_path: Path, bits_path: Path | None, bits_rows: dict[int, int], allow_missing: bool = False
) -> dict[int, int]:
    """model_rows maps wanted PTS to scores npz rows, joined to the given bits rows like evaluate.py.

    Without a bits file the first scores row with the PTS is used. A wanted
    picture that the scores file does not cover is an error unless
    allow_missing (then it has no model map).
    """
    if bits_path is None or not bits_path.exists():
        return first_rows(scores_path, list(bits_rows))
    b, r = NpzReader(bits_path), NpzReader(scores_path)
    try:
        pts = b.load("pts").astype(np.int64) & common.PTS_MASK
        dec = b.load("decode_index").astype(np.int64) if "decode_index" in b else np.arange(pts.size)
        s_pts = r.load("pts").astype(np.int64) & common.PTS_MASK
        s_dec = r.load("decode_index").astype(np.int64) if "decode_index" in r else None
    finally:
        b.close()
        r.close()
    use = np.zeros(pts.size, bool)
    use[[i for i in bits_rows.values() if 0 <= i < pts.size]] = True
    row, counts = join_scores(pts, dec, use, s_pts, s_dec)
    check_scores_join(f"{scores_path}", counts, int(use.sum()), allow_missing)
    return {p: int(row[i]) for p, i in bits_rows.items() if 0 <= i < pts.size and row[i] >= 0}


def parse_map_source(spec: str) -> tuple[str, str]:
    """parse_map_source splits "path[:key]" (key default "visible"; a key never contains "/"; a ":" inside braces never splits)."""
    head, tail = split_suffix(spec, ":")
    if tail and "/" not in tail:
        return head, tail
    return spec, DEFAULT_SCORE_KEY


# ScoresSources are named scores npz files and their keys; a bare (path, key) is the "model" source.
ScoresSources = dict[str, tuple[Path, str]] | tuple[Path, str] | None


def scores_sources(scores: ScoresSources) -> dict[str, tuple[Path, str]]:
    """scores_sources returns the named scores sources (a bare (path, key) is named MODEL_SCORES)."""
    if scores is None:
        return {}
    if isinstance(scores, tuple):
        return {MODEL_SCORES: scores}
    return dict(scores)


def _score_maps(
    path: Path, key: str, bits_path: Path | None, rows: dict[int, int], allow_missing: bool
) -> dict[int, ScoreMap]:
    """_score_maps returns per wanted PTS the map of one scores npz with its threshold and model (see picture_arrays)."""
    srows = model_rows(path, bits_path, rows, allow_missing)
    got = _read_rows(path, (key, "model"), list(srows.values()))
    r = NpzReader(path)
    try:
        meta = r.meta()
    finally:
        r.close()
    default, by_model = meta_threshold(meta), model_meta_thresholds(meta)
    out = {}
    for p, i in srows.items():
        e = got.get(i, {})
        if key not in e:
            continue
        model = int(e["model"]) if "model" in e else None
        t = by_model.get(model, default) if by_model is not None and model is not None else default
        out[p] = ScoreMap(e[key], t, model)
    return out


def picture_arrays(
    bits_path: Path | None,
    labels_path: Path | None,
    want: list[int],
    scores: ScoresSources = None,
    rows: dict[int, int] | None = None,
    allow_missing_scores: bool = False,
) -> dict[int, PictureMaps]:
    """picture_arrays returns per wanted PTS the bits maps, the label d_mean and the scores maps (None if absent).

    rows gives the bits row of each PTS (from a selection); without it the
    first bits row with the PTS is used. A scores map is joined to that
    bits row by PTS and decode index (see model_rows). Its threshold is the
    npz meta operating point; with per-model thresholds (threshold,
    threshold_b) and a model column, that of the model that ran.
    """
    have_bits = bits_path is not None and bits_path.exists()
    if rows is None:
        rows = first_rows(bits_path, want) if have_bits else {}
    else:
        rows = {p: rows[p] for p in want if p in rows}
        if have_bits:
            check_rows(bits_path, rows)
    bits: dict[int, dict[str, np.ndarray]] = {}
    if have_bits:
        got = _read_rows(bits_path, BITS_MAPS, list(rows.values()))
        bits = {p: got[i] for p, i in rows.items() if i in got}
    labels: dict[int, dict[str, np.ndarray]] = {}
    if labels_path is not None and labels_path.exists():
        labels = _rows_by_pts(labels_path, ("d_mean",), want)
    maps: dict[str, dict[int, ScoreMap]] = {}
    for name, (path, key) in scores_sources(scores).items():
        if path.exists():
            maps[name] = _score_maps(path, key, bits_path if have_bits else None, rows or {p: -1 for p in want},
                                     allow_missing_scores)
        else:
            log.warning("%s missing; no %s overlay", path, name)
    return {
        p: PictureMaps(bits.get(p), labels.get(p, {}).get("d_mean"), {n: m[p] for n, m in maps.items() if p in m})
        for p in want
    }


def panel_size(w: int, h: int, width: int, sar: Fraction) -> tuple[int, int]:
    """panel_size returns the panel size of a w x h frame scaled to a width at its display aspect."""
    return width, max(1, round(width * h / (w * sar)))


def _resize(img: Image.Image, width: int, sar: Fraction = Fraction(1)) -> Image.Image:
    """_resize scales an image to a width at the display aspect given by the SAR."""
    return img.resize(panel_size(img.width, img.height, width, sar), Image.BOX)


def heat_panel(
    dy: np.ndarray, width: int, masks: list[tuple[str, np.ndarray, tuple]], sar: Fraction = Fraction(1)
) -> Image.Image:
    """heat_panel renders |dY| (black 0 .. white HEAT_MAX), the MB grid and mask outlines."""
    g = np.clip(dy.astype(np.float32) / HEAT_MAX * 255.0 + 0.5, 0, 255).astype(np.uint8)
    img = _resize(Image.fromarray(g).convert("RGB"), width, sar)
    sx = img.width / dy.shape[1]
    sy = img.height / dy.shape[0]
    draw = ImageDraw.Draw(img)
    hm, wm = (dy.shape[0] + 15) // 16, (dy.shape[1] + 15) // 16
    for c in range(1, wm):
        x = round(16 * c * sx)
        draw.line((x, 0, x, img.height), fill=(56, 56, 56))
    for r in range(1, hm):
        y = round(16 * r * sy)
        draw.line((0, y, img.width, y), fill=(56, 56, 56))
    for i, (_, mask, colour) in enumerate(masks):
        for r, c in zip(*np.nonzero(mask)):
            x0, y0 = round(16 * c * sx) + i, round(16 * r * sy) + i
            x1, y1 = round(16 * (c + 1) * sx) - 1 - i, round(16 * (r + 1) * sy) - 1 - i
            if x1 > x0 and y1 > y0:
                draw.rectangle((x0, y0, x1, y1), outline=colour)
    return img


def triptych(
    clean: common.DecodedFrame | None,
    damaged: common.DecodedFrame,
    masks: list[tuple[str, np.ndarray, tuple]],
    title: str,
    width: int = PANEL_WIDTH,
    sar: Fraction = Fraction(1),
) -> Image.Image:
    """triptych renders clean | damaged | |dY| (or damaged | overlay without clean) at the display aspect."""
    panels = []
    names = []
    if clean is not None:
        panels.append(_resize(Image.fromarray(yuv_to_rgb(clean.y, clean.u, clean.v)), width, sar))
        names.append("clean")
    panels.append(_resize(Image.fromarray(yuv_to_rgb(damaged.y, damaged.u, damaged.v)), width, sar))
    names.append("damaged")
    if clean is not None:
        dy = np.abs(clean.y.astype(np.int16) - damaged.y.astype(np.int16))
        names.append(f"|dY| (white = {HEAT_MAX:g})")
    else:
        # Without a clean decode the outlines are drawn on the damaged luma,
        # dimmed to half brightness so the outlines stay visible.
        dy = damaged.y.astype(np.float32) * (HEAT_MAX / 255.0) * 0.5
        names.append("masks on damaged luma (dimmed; no clean decode)")
    panels.append(heat_panel(dy, width, masks, sar))
    head = 30
    h = max(p.height for p in panels)
    out = Image.new("RGB", (width * len(panels) + 8 * (len(panels) - 1), h + 2 * head), (24, 24, 24))
    draw = ImageDraw.Draw(out)
    font = _font(16)
    draw.text((6, 6), title, fill=(230, 230, 230), font=font)
    for i, (p, name) in enumerate(zip(panels, names)):
        x = i * (width + 8)
        out.paste(p, (x, head))
        draw.text((x + 6, head + h + 6), name, fill=(200, 200, 200), font=font)
    # Legend: a colour swatch next to each overlay name (identity is never colour alone).
    x = (len(panels) - 1) * (width + 8) + 6 + int(draw.textlength(names[-1], font=font)) + 24
    for name, _, colour in masks:
        draw.rectangle((x, head + h + 9, x + 12, head + h + 21), outline=colour, width=2)
        draw.text((x + 18, head + h + 6), name, fill=(200, 200, 200), font=font)
        x += 30 + int(draw.textlength(name, font=font))
    return out


@dataclass
class FrameJob:
    """FrameJob is a set of pictures of one damaged stream to render."""

    # stem names the output files and titles (rec_id or the damaged file's stem).
    stem: str
    # realisation is the realisation number (None for real damage or a free TS).
    realisation: int | None
    # damaged is the damaged TS.
    damaged: Path
    # clean is the clean TS (None: damaged | masks only).
    clean: Path | None
    # bits, labels are the npz files for overlays (None if absent).
    bits: Path | None
    labels: Path | None
    # scores are the named scores npz files and their keys (a bare (path, key) is the "model" source; None: none).
    scores: ScoresSources
    # pts are the pictures to render.
    pts: list[int]
    # notes are optional per-PTS title suffixes.
    notes: dict[int, str] = field(default_factory=dict)
    # rows are the bits rows of the pictures (from a selection; None: the first row with the PTS).
    rows: dict[int, int] | None = None
    # allow_missing_scores draws no model mask for pictures the scores file lacks instead of failing.
    allow_missing_scores: bool = False


def render_frames(
    job: FrameJob,
    overlays: list[Overlay],
    out_dir: Path,
    t_label: float = DEFAULT_THRESHOLD,
    width: int = PANEL_WIDTH,
    sar: Fraction | None = None,
) -> list[Path]:
    """render_frames writes one triptych PNG per picture of a job and returns the paths."""
    if len(overlays) > len(OVERLAY_COLOURS):
        raise SystemExit(f"at most {len(OVERLAY_COLOURS)} overlays")
    names = scores_sources(job.scores)
    for ov in overlays:
        if ov.name not in MASK_NAMES and ov.name not in names:
            raise SystemExit(f"overlay {ov.name}: not a mask or a --scores name ({sorted(names)})")
    want = [int(p) & common.PTS_MASK for p in job.pts]
    with ProcessPoolExecutor(max_workers=2) as ex:
        fd = ex.submit(collect_frames, str(job.damaged), want)
        fc = ex.submit(collect_frames, str(job.clean), want) if job.clean is not None else None
        dframes = fd.result()
        cframes = fc.result() if fc is not None else {}
    out_dir.mkdir(parents=True, exist_ok=True)
    sar = sar or sample_aspect(job.damaged)
    present = [p for p in want if p in dframes]
    arrays = (
        picture_arrays(job.bits, job.labels, present, job.scores, job.rows, job.allow_missing_scores) if overlays else {}
    )
    suffix = f"_r{job.realisation}" if job.realisation is not None else ""
    written = []
    for p in want:
        if p not in dframes:
            log.warning("%s: pts %d not in the damaged decode", job.stem, p)
            continue
        maps = arrays.get(p, PictureMaps(None, None))
        masks = []
        for ov, colour in zip(overlays, OVERLAY_COLOURS):
            got = overlay_mask(ov, maps, t_label)
            if got is None:
                log.warning("%s: pts %d: overlay %s unavailable", job.stem, p, ov.name)
                continue
            masks.append((got[1], got[0], colour))
        title = f"{job.stem}{' r' + str(job.realisation) if job.realisation is not None else ''} pts {p}"
        if job.notes.get(p):
            title += f"  {job.notes[p]}"
        img = triptych(cframes.get(p), dframes[p], masks, title, width, sar)
        path = out_dir / f"{job.stem}{suffix}_{p}.png"
        img.save(path)
        written.append(path)
        log.info("wrote %s", path)
    return written


def parse_named_source(spec: str) -> tuple[str, str]:
    """parse_named_source splits a --scores "[NAME=]pattern[:key]" into the name (default MODEL_SCORES) and the rest."""
    name, sep, rest = spec.partition("=")
    if sep and _score_name(name) and rest:
        return name, rest
    return MODEL_SCORES, spec


def _scores_source(
    specs: list[str] | str | None, rec: str | None, k: int | None, data: Path
) -> dict[str, tuple[Path, str]]:
    """_scores_source resolves --scores "[NAME=]pattern[:key]" values for one realisation ({rec}, {k}, {data})."""
    if not specs:
        return {}
    out = {}
    for spec in [specs] if isinstance(specs, str) else specs:
        name, rest = parse_named_source(spec)
        if name in out or name in BITS_MAPS or name == "label":
            raise SystemExit(f"--scores {spec}: duplicate or reserved name {name!r}")
        pattern, key = parse_map_source(rest)
        out[name] = (Path(pattern.format(rec=rec, k=k, data=data)).expanduser(), key)
    return out


def frames(opts: argparse.Namespace) -> None:
    """frames writes one triptych PNG per requested PTS or per entry of a selection file."""
    data = opts.data.expanduser() if opts.data else common.data_dir()
    if opts.select:
        sel = json.loads(Path(opts.select).expanduser().read_text())
        jobs: dict[tuple[str, int], FrameJob] = {}
        for e in sel["pictures"]:
            rec, k = e["rec_id"], int(e["realisation"])
            rdir = common.realisation_dir(rec, k, data)
            if (rec, k) not in jobs:
                jobs[(rec, k)] = FrameJob(
                    rec,
                    k,
                    rdir / "trim.ts",
                    None if opts.no_clean else registry.by_id(rec).path(data),
                    rdir / "bits.npz",
                    rdir / "labels.npz",
                    _scores_source(opts.scores, rec, k, data),
                    [],
                    rows={},
                    allow_missing_scores=opts.allow_missing_scores,
                )
            p = int(e["pts"]) & common.PTS_MASK
            jobs[(rec, k)].pts.append(p)
            jobs[(rec, k)].notes[p] = e.get("note", "")
            jobs[(rec, k)].rows[p] = int(e["picture"])
        out_dir = opts.out_dir.expanduser() if opts.out_dir else data / "viz" / "frames" / Path(opts.select).stem
        for job in jobs.values():
            render_frames(job, opts.overlay, out_dir, opts.threshold, opts.width, opts.sar)
        return
    if not opts.pts:
        raise SystemExit("give --pts or --select")
    rdir = common.realisation_dir(opts.rec, opts.realisation, data) if opts.rec else None
    damaged = opts.damaged or (rdir / "trim.ts" if rdir else None)
    if damaged is None:
        raise SystemExit("give --rec/--realisation or --damaged")
    if opts.no_clean:
        clean = None
    else:
        clean = opts.clean or (registry.by_id(opts.rec).path(data) if opts.rec else None)
    job = FrameJob(
        opts.rec or Path(damaged).stem,
        opts.realisation if opts.rec else None,
        Path(damaged),
        Path(clean) if clean else None,
        opts.bits or (rdir / "bits.npz" if rdir else None),
        opts.labels or (rdir / "labels.npz" if rdir else None),
        _scores_source(opts.scores, opts.rec, opts.realisation, data),
        list(opts.pts),
        allow_missing_scores=opts.allow_missing_scores,
    )
    out_dir = opts.out_dir.expanduser() if opts.out_dir else data / "viz" / "frames"
    render_frames(job, opts.overlay, out_dir, opts.threshold, opts.width, opts.sar)


# --- selections -----------------------------------------------------------------------------


# SELECT_TYPES are the coding types of the selection strata (I, P, B).
SELECT_TYPES = (1, 2, 3)
# SELECT_SHARE_EDGES are the positive-share bins of the selection strata (the
# stratified table's bins with 20-50% and >= 50% merged, so 3 x 4 = 12 strata).
SELECT_SHARE_EDGES = (0.0, 0.01, 0.05, 0.20, np.inf)
# CODING_NAMES are the letters of the MPEG-2 coding types.
CODING_NAMES = {1: "I", 2: "P", 3: "B"}


@dataclass
class PictureTable:
    """PictureTable holds per-picture data of one realisation (used pictures with S only)."""

    # rec_id, k identify the realisation.
    rec_id: str
    k: int
    # index is the picture's row in bits.npz (decode order).
    index: np.ndarray
    # pts, coding_type of the pictures.
    pts: np.ndarray
    coding_type: np.ndarray
    # positives counts MBs with y = 1 over all MBs (like evaluate.py's picture
    # targets and strata); s_mbs counts MBs in S; mbs is the grid size.
    positives: np.ndarray
    s_mbs: np.ndarray
    mbs: int
    # extra holds per-picture columns computed by a visitor (name -> array).
    extra: dict[str, np.ndarray] = field(default_factory=dict)


def scan_pictures(
    rec_id: str,
    k: int,
    data: Path,
    t_label: float,
    visitor=None,
    chunk: int = 256,
) -> PictureTable | None:
    """scan_pictures joins one realisation like evaluate.py and tabulates its used pictures with S.

    visitor(rows, y, s_mask, part) may return a dict of per-picture columns;
    rows are bits row indices, y (positives inside S) and s_mask (n, H, W)
    booleans, part the bits chunk rows (lost, reach and the maps
    visitor.columns lists). The table's positives count y over all MBs.
    """
    rdir = common.realisation_dir(rec_id, k, data)
    wd = common.work_dir(rec_id, data)
    bits_path, labels_path = rdir / "bits.npz", rdir / "labels.npz"
    if not (bits_path.exists() and labels_path.exists()):
        log.warning("%s: bits.npz or labels.npz missing; skipped", rdir)
        return None
    excl = wd / "exclusion.npz"
    bits, labels = NpzReader(bits_path), NpzReader(labels_path)
    try:
        pts = bits.load("pts").astype(np.int64) & common.PTS_MASK
        n = pts.size
        derived = bits.load("pts_derived").astype(bool) if "pts_derived" in bits else np.zeros(n, bool)
        eos = bits.load("eos").astype(bool) if "eos" in bits else np.zeros(n, bool)
        coding = bits.load("coding_type").astype(np.int64)
        use, lab_row, _ = join_pictures(
            pts,
            derived,
            bits.load("displayed").astype(bool),
            eos,
            labels.load("pts").astype(np.int64) & common.PTS_MASK,
            load_excluded(excl if excl.exists() else None),
        )
        d_mean = labels.load("d_mean")
        names = ("lost", "reach", *getattr(visitor, "columns", ()))
        streams = {nm: bits.chunks(nm, chunk) for nm in names}
        idx, pos, smb = [], [], []
        extra: dict[str, list[np.ndarray]] = {}
        mbs = 0
        start = 0
        while start < n:
            part = {nm: next(it) for nm, it in streams.items()}
            m = part["lost"].shape[0]
            sel = np.flatnonzero(use[start : start + m])
            if sel.size:
                s_mask = (part["lost"][sel] > 0) | (part["reach"][sel] > 0)
                y_all = d_mean[lab_row[start + sel]].astype(np.float32) > t_label
                y = y_all & s_mask
                mbs = s_mask.shape[1] * s_mask.shape[2]
                keep = s_mask.reshape(sel.size, -1).any(axis=1)
                if keep.any():
                    rows = start + sel[keep]
                    idx.append(rows)
                    pos.append(y_all[keep].reshape(keep.sum(), -1).sum(axis=1))
                    smb.append(s_mask[keep].reshape(keep.sum(), -1).sum(axis=1))
                    if visitor is not None:
                        got = visitor(rows, y[keep], s_mask[keep], {nm: a[sel[keep]] for nm, a in part.items()})
                        for nm, v in got.items():
                            extra.setdefault(nm, []).append(v)
            start += m
    finally:
        bits.close()
        labels.close()
    ix = np.concatenate(idx) if idx else np.zeros(0, np.int64)
    return PictureTable(
        rec_id,
        k,
        ix,
        pts[ix],
        coding[ix],
        np.concatenate(pos) if pos else np.zeros(0, np.int64),
        np.concatenate(smb) if smb else np.zeros(0, np.int64),
        mbs,
        {nm: np.concatenate(v) for nm, v in extra.items()},
    )


def fold_realisations(fold: str, data: Path) -> list[tuple[str, int]]:
    """fold_realisations lists the (rec_id, k) of a fold's test realisations present on disk."""
    out = []
    for r in registry.fold_test(fold):
        for d in sorted(common.work_dir(r.rec_id, data).glob("r[0-9]*")):
            out.append((r.rec_id, int(d.name[1:])))
    return out


def select(opts: argparse.Namespace) -> Path:
    """select writes a seeded selection of test pictures stratified by coding type and positive share.

    Candidates are the used (joined, displayed, not excluded) pictures with a
    non-empty S of every test realisation of the fold. Each candidate's key
    is a hash of (seed, rec_id, realisation, bits row), so the draw depends
    only on the seed and the data. The per_stratum smallest keys of every
    (type, share bin) stratum are chosen. Labels are used (for the share);
    model outputs are not.
    """
    data = opts.data.expanduser() if opts.data else common.data_dir()
    edges = np.asarray(SELECT_SHARE_EDGES[1:-1])
    cands = []
    for rec, k in fold_realisations(opts.fold, data):
        log.info("scanning %s r%d", rec, k)
        t = scan_pictures(rec, k, data, opts.threshold)
        if t is None or t.index.size == 0:
            continue
        share = t.positives / t.mbs
        sbin = np.searchsorted(edges, share + 1e-9, side="right")
        keys = candidate_keys(source_salt(opts.seed, rec, k), t.index, np.zeros_like(t.index), np.zeros_like(t.index))
        for i in range(t.index.size):
            cands.append((float(keys[i]), rec, k, int(t.index[i]), int(t.pts[i]), int(t.coding_type[i]),
                          int(sbin[i]), float(share[i]), int(t.positives[i]), int(t.s_mbs[i])))
    chosen = []
    strata = {}
    for ct in SELECT_TYPES:
        for b in range(len(SELECT_SHARE_EDGES) - 1):
            group = sorted(c for c in cands if c[5] == ct and c[6] == b)
            lo, hi = SELECT_SHARE_EDGES[b] * 100, SELECT_SHARE_EDGES[b + 1] * 100
            label = f"{CODING_NAMES[ct]} share " + (f">={lo:g}%" if np.isinf(hi) else f"{lo:g}-{hi:g}%")
            strata[label] = len(group)
            if len(group) < opts.per_stratum:
                log.warning("stratum %s: only %d candidates", label, len(group))
            for c in group[: opts.per_stratum]:
                chosen.append(
                    {
                        "rec_id": c[1],
                        "realisation": c[2],
                        "picture": c[3],
                        "pts": c[4],
                        "coding_type": CODING_NAMES[c[5]],
                        "share_bin": b,
                        "positive_share": round(c[7], 5),
                        "positives": c[8],
                        "s_mbs": c[9],
                        "key": c[0],
                        "note": f"[{label}; {c[8]} pos / {c[9]} in S]",
                    }
                )
    doc = {
        "meta": {
            "tool": "viz select",
            "fold": opts.fold,
            "seed": opts.seed,
            "threshold": opts.threshold,
            "per_stratum": opts.per_stratum,
            "share_edges": [e if np.isfinite(e) else None for e in SELECT_SHARE_EDGES],
            "candidates_per_stratum": strata,
            "candidates": len(cands),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "m2vconceal": common.git_info(common.REPO),
            "note": "chosen from labels and bits only, before any model result exists",
        },
        "pictures": chosen,
    }
    out = opts.out.expanduser() if opts.out else data / "eval" / f"select_{opts.fold}.json"
    if out.exists() and not opts.force:
        raise SystemExit(f"{out} exists; a selection is fixed once made (use --force to redraw)")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    log.info("wrote %s (%d pictures from %d candidates)", out, len(chosen), len(cands))
    return out


@dataclass(frozen=True)
class RankScore:
    """RankScore is one score of the rank tool: a bits.npz map or a scores npz pattern."""

    # name is the score name.
    name: str
    # pattern is "bits" or an npz path pattern ({rec}, {k}, {data}).
    pattern: str
    # key is the map inside the npz.
    key: str
    # threshold is the operating point (None: npz meta for a scores npz, best F1 for a bits map).
    threshold: float | None


def parse_rank_score(spec: str) -> RankScore:
    """parse_rank_score parses "name=bits:key[@threshold]" or "name=pattern[:key][@threshold]"."""
    s = parse_score_spec(spec, reserved=False)
    return RankScore(s.name, s.pattern, s.key, s.threshold)


def best_f1_threshold(eval_json: Path, name: str, group: str = "all") -> float:
    """best_f1_threshold returns a score's MB best-F1 threshold (reach subset) from an evaluate JSON."""
    doc = json.loads(eval_json.read_text())
    return float(doc["groups"][group]["mb"][name]["reach"]["best_f1_point"]["threshold"])


def picture_f1(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """picture_f1 returns per-picture F1 = 2TP / (2TP + FP + FN) of (n, H, W) masks (1 if both are empty)."""
    n = y.shape[0]
    tp = (y & pred).reshape(n, -1).sum(axis=1)
    fp = (~y & pred).reshape(n, -1).sum(axis=1)
    fn = (y & ~pred).reshape(n, -1).sum(axis=1)
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 1.0)


@dataclass(frozen=True)
class OperatingPoint:
    """OperatingPoint is how the rank tool thresholds one score."""

    # threshold is the threshold (of model A for a scores npz with per-model thresholds).
    threshold: float
    # strict predicts score > threshold, else score >= threshold.
    strict: bool
    # source tells where the threshold came from.
    source: str
    # by_model gives the threshold of every model value of the npz's model column (None: threshold for all).
    by_model: dict[int, float] | None = None


def _npz_meta(path: Path) -> dict[str, object]:
    """_npz_meta returns the meta of an npz."""
    r = NpzReader(path)
    try:
        return r.meta()
    finally:
        r.close()


def rank_operating_points(
    scores: list[RankScore], data: Path, realisations: list[tuple[str, int]], eval_json: Path | None
) -> dict[str, OperatingPoint]:
    """rank_operating_points returns the operating point of every score.

    A scores npz (the model) is thresholded like everywhere else, p > t, at
    @threshold or else its npz meta threshold (the operating point chosen
    on inner validation; every realisation must agree); with per-model
    thresholds (m2vcrun with frames: threshold, threshold_b) each picture
    uses that of the model that ran. It is never tuned on the test set. A
    bits map (a baseline without an operating point) uses @threshold or
    else the best-F1 point of the reach subset in eval_json, score >= t
    (the threshold semantics of metrics.best_f1_point).
    """
    out = {}
    for s in scores:
        model = s.pattern != "bits"
        if s.threshold is not None:
            out[s.name] = OperatingPoint(s.threshold, model, "spec")
        elif model:
            metas = {(rec, k): _npz_meta(Path(s.pattern.format(rec=rec, k=k, data=data)).expanduser())
                     for rec, k in realisations}
            found = {key: meta_threshold(m) for key, m in metas.items()}
            per_model = {key: model_meta_thresholds(m) for key, m in metas.items()}
            values = set(found.values())
            pm = {tuple(sorted(v.items())) if v else None for v in per_model.values()}
            if len(values) != 1 or None in values or len(pm) != 1:
                raise SystemExit(f"{s.name}: npz meta thresholds missing or disagreeing {found} {per_model}; "
                                 "give @threshold")
            by_model = pm.pop()
            if by_model is None:
                out[s.name] = OperatingPoint(values.pop(), True, "npz meta threshold")
            else:
                out[s.name] = OperatingPoint(values.pop(), True, "npz meta per-model thresholds", dict(by_model))
        elif eval_json is not None:
            out[s.name] = OperatingPoint(best_f1_threshold(eval_json.expanduser(), s.name), False,
                                         "best F1 (reach) in eval JSON")
        else:
            raise SystemExit(f"{s.name}: give @threshold or --eval-json")
    return out


def predict(v: np.ndarray, threshold: float | np.ndarray, strict: bool) -> np.ndarray:
    """predict thresholds a score map: v > t when strict, else v >= t (t broadcasts, e.g. (n, 1, 1) per picture)."""
    v = v.astype(np.float32)
    return v > threshold if strict else v >= threshold


def rank(opts: argparse.Namespace) -> Path:
    """rank lists the pictures with the largest per-picture F1 difference between two scores.

    Per used picture with S and at least min_positives positive MBs (over
    all MBs), F1 is computed inside S at each score's operating point (see
    rank_operating_points). The k pictures where a beats b most ("best")
    and least ("worst") are written in the selection format, so frames
    --select renders them.
    """
    data = opts.data.expanduser() if opts.data else common.data_dir()
    scores = [opts.a, opts.b]
    reals = fold_realisations(opts.fold, data)
    for s in scores:
        if s.pattern != "bits":
            for rec, k in reals:
                path = Path(s.pattern.format(rec=rec, k=k, data=data)).expanduser()
                if not path.exists():
                    raise SystemExit(f"{s.name}: {path} missing")
    ops = rank_operating_points(scores, data, reals, opts.eval_json)
    threshold = {name: op.threshold for name, op in ops.items()}
    rows = []
    for rec, k in reals:
        log.info("scanning %s r%d", rec, k)
        files = {}
        for s in scores:
            if s.pattern != "bits":
                path = Path(s.pattern.format(rec=rec, k=k, data=data)).expanduser()
                files[s.name] = _JoinedMap(
                    path, s.key, common.realisation_dir(rec, k, data) / "bits.npz", opts.allow_missing_scores
                )

        def visitor(idx, y, s_mask, part, files=files):
            out = {}
            for s in scores:
                op = ops[s.name]
                t: float | np.ndarray = op.threshold
                if s.pattern == "bits":
                    v = part[s.key]
                else:
                    v = files[s.name].rows(idx)
                    if op.by_model is not None:
                        t = files[s.name].thresholds(idx, op)[:, None, None]
                out[s.name] = picture_f1(y, predict(v, t, op.strict) & s_mask)
            return out

        visitor.columns = tuple(s.key for s in scores if s.pattern == "bits")
        t = scan_pictures(rec, k, data, opts.threshold, visitor)
        if t is None:
            continue
        for i in range(t.index.size):
            if t.positives[i] < opts.min_positives:
                continue
            fa, fb = float(t.extra[opts.a.name][i]), float(t.extra[opts.b.name][i])
            rows.append((fa - fb, rec, k, int(t.index[i]), int(t.pts[i]), int(t.coding_type[i]), fa, fb,
                         int(t.positives[i]), int(t.s_mbs[i])))
    # Ties are ordered by a seeded hash so the lists do not depend on scan order.
    def tie(r):
        return float(candidate_keys(source_salt(opts.seed, r[1], r[2]), np.array([r[3]]), np.zeros(1), np.zeros(1))[0])

    rows.sort(key=lambda r: (-r[0], tie(r)))
    pick = [("best", r) for r in rows[: opts.k]] + [("worst", r) for r in rows[::-1][: opts.k]]
    pictures = [
        {
            "rec_id": r[1],
            "realisation": r[2],
            "picture": r[3],
            "pts": r[4],
            "coding_type": CODING_NAMES.get(r[5], str(r[5])),
            "kind": kind,
            f"f1_{opts.a.name}": round(r[6], 4),
            f"f1_{opts.b.name}": round(r[7], 4),
            "positives": r[8],
            "s_mbs": r[9],
            "note": f"[{kind}: F1 {opts.a.name} {r[6]:.2f} vs {opts.b.name} {r[7]:.2f}; {r[8]} pos]",
        }
        for kind, r in pick
    ]
    doc = {
        "meta": {
            "tool": "viz rank",
            "fold": opts.fold,
            **{
                role: {"name": s.name, "pattern": s.pattern, "key": s.key, "threshold": threshold[s.name],
                       "predict": ">" if ops[s.name].strict else ">=", "threshold_source": ops[s.name].source,
                       **({"threshold_by_model": {"A" if m == 0 else "B": t for m, t in ops[s.name].by_model.items()}}
                          if ops[s.name].by_model else {})}
                for role, s in (("a", opts.a), ("b", opts.b))
            },
            "label_threshold": opts.threshold,
            "min_positives": opts.min_positives,
            "pictures_ranked": len(rows),
            "mean_f1_difference": float(np.mean([r[0] for r in rows])) if rows else None,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
        "pictures": pictures,
    }
    out = opts.out.expanduser() if opts.out else data / "eval" / f"rank_{opts.fold}_{opts.a.name}_vs_{opts.b.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    log.info("wrote %s (%d pictures ranked)", out, len(rows))
    return out


class _JoinedMap:
    """_JoinedMap reads a scores npz map and returns its rows for bits rows (joined like evaluate.py)."""

    def __init__(self, path: Path, key: str, bits_path: Path, allow_missing: bool = False) -> None:
        b = NpzReader(bits_path)
        try:
            pts = b.load("pts").astype(np.int64) & common.PTS_MASK
            dec = b.load("decode_index").astype(np.int64)
        finally:
            b.close()
        r = NpzReader(path)
        try:
            s_pts = r.load("pts").astype(np.int64) & common.PTS_MASK
            s_dec = r.load("decode_index").astype(np.int64) if "decode_index" in r else None
            self.values = r.load(key)
            self.model = r.load("model").astype(np.int64) if "model" in r else None
        finally:
            r.close()
        self.path = path
        self.allow_missing = allow_missing
        self.row, _ = join_scores(pts, dec, np.ones(pts.size, bool), s_pts, s_dec)

    def rows(self, idx: np.ndarray) -> np.ndarray:
        """rows returns the maps of bits rows idx; a row not joined is an error unless allow_missing (then zeros)."""
        r = self.row[idx]
        if (r < 0).any():
            n = int((r < 0).sum())
            if not self.allow_missing:
                raise SystemExit(f"{self.path}: {n} of {r.size} needed pictures not joined; "
                                 "use --allow-missing-scores to read them as 0")
            log.error("%s: %d of %d needed pictures not joined (read as 0)", self.path, n, r.size)
        out = self.values[np.maximum(r, 0)].copy()
        out[r < 0] = 0
        return out

    def thresholds(self, idx: np.ndarray, op: OperatingPoint) -> np.ndarray:
        """thresholds returns per bits row of idx the threshold of the model that ran (op.threshold if unknown)."""
        t = np.full(idx.size, op.threshold, np.float32)
        if self.model is None or op.by_model is None:
            return t
        r = self.row[idx]
        m = np.where(r >= 0, self.model[np.maximum(r, 0)], -1)
        for value, cut in op.by_model.items():
            t[m == value] = cut
        return t


# --- self-test ------------------------------------------------------------------------------


def selftest() -> None:
    """selftest checks key determinism, SAR geometry and row streaming on synthetic data."""
    import tempfile

    rng = np.random.default_rng(3)
    # Candidates (source, picture, row, col, d) offered in different chunkings
    # and orders must give the same kept set.
    i = np.arange(20000)
    pic, row, col = i // (68 * 90), (i // 90) % 68, i % 90
    rec = np.stack([np.zeros(i.size), pic, row, col, rng.random(i.size)], axis=1)
    keys = candidate_keys(source_salt(1, "202001011200", 0), pic, row, col)
    assert keys.min() >= 0 and keys.max() < 1 and np.unique(keys).size == keys.size
    assert abs(keys.mean() - 0.5) < 0.02, keys.mean()
    kept = []
    same = np.arange(rec.shape[0])
    for step, perm in ((16, same), (700, same), (97, rng.permutation(rec.shape[0]))):
        smp = BinSampler(1, 1, 24)
        for s in range(0, rec.shape[0], step):
            i = perm[s : s + step]
            smp.offer(0, rec[i], keys[i])
        kept.append(smp.ordered(0).tolist())
    assert kept[0] == kept[1] == kept[2], "sample depends on chunking"
    other = candidate_keys(source_salt(2, "202001011200", 0), pic, row, col)
    assert np.corrcoef(keys, other)[0, 1] < 0.05
    # SAR geometry: 1440x1080 coded at SAR 4:3 is shown 16:9.
    sar = Fraction(4, 3)
    assert panel_size(1440, 1080, 720, sar) == (720, 405)
    assert panel_size(1920, 1080, 720, Fraction(1)) == (720, 405)
    crop = np.zeros((80, 80, 3), np.uint8)
    tile = tile_image(crop, (32, 32, 48, 48), sar=sar)
    assert tile.size == (320, 240), tile.size
    px = np.asarray(tile)
    assert (px[32 * 3 - 1, 32 * 4 - 1] == OUTLINE).all() and (px[48 * 3, 48 * 4] == OUTLINE).all()
    assert (px[32 * 3, 32 * 4] == 0).all()
    assert parse_sar("4:3") == sar and parse_sar("auto") is None
    # Row streaming returns exactly the indexed rows (first row of a PTS).
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "x.npz"
        pts = np.arange(1000, dtype=np.int64) * 3003
        pts[500] = pts[10]
        frac = rng.random((1000, 3, 4)).astype(np.float16)
        np.savez(path, pts=pts, frac=frac)
        want = [int(pts[10]), int(pts[999]), int(pts[0]), 7, int(pts[257])]
        got = _rows_by_pts(path, ("frac", "lost"), want, chunk=64)
        assert sorted(got) == sorted([int(pts[10]), int(pts[999]), int(pts[0]), int(pts[257])])
        for p, i in ((pts[10], 10), (pts[999], 999), (pts[0], 0), (pts[257], 257)):
            assert np.array_equal(got[int(p)]["frac"], frac[i]) and "lost" not in got[int(p)]
    # Model overlay, map sources, rank specs and per-picture F1.
    assert parse_map_source("/a/b.npz") == ("/a/b.npz", DEFAULT_SCORE_KEY)
    assert parse_map_source("/a/b.npz:p") == ("/a/b.npz", "p")
    assert parse_map_source("{data}/x:y/b.npz") == ("{data}/x:y/b.npz", DEFAULT_SCORE_KEY)
    rs = parse_rank_score("B3=bits:b3@0.25")
    assert (rs.name, rs.pattern, rs.key, rs.threshold) == ("B3", "bits", "b3", 0.25)
    p_map = np.array([[0.1, 0.6], [0.5, 0.9]], np.float16)
    got = overlay_mask(parse_overlay("model"), PictureMaps(None, None, {"model": ScoreMap(p_map, 0.5)}), 8.0)
    assert got is not None and got[0].tolist() == [[False, True], [False, True]] and got[1] == "model (p>0.5)"
    got = overlay_mask(parse_overlay("model:0.05"), PictureMaps(None, None, {"model": ScoreMap(p_map)}), 8.0)
    assert got is not None and got[0].all()
    assert overlay_mask(parse_overlay("model"), PictureMaps(None, None), 8.0) is None
    got = overlay_mask(parse_overlay("B"), PictureMaps(None, None, {"B": ScoreMap(p_map, 0.55, MODEL_B)}), 8.0)
    assert got is not None and got[0].tolist() == [[False, True], [False, True]] and got[1] == "B (p>0.55, B ran)"
    for bad in ("x-y", "lost:z"):
        try:
            parse_overlay(bad)
        except argparse.ArgumentTypeError:
            continue
        raise AssertionError(f"accepted overlay {bad!r}")
    # Without model:t and without an npz meta threshold the model overlay fails (no silent 0.5).
    try:
        overlay_mask(parse_overlay("model"), PictureMaps(None, None, {"model": ScoreMap(p_map)}), 8.0)
    except SystemExit:
        pass
    else:
        raise AssertionError("model overlay without a threshold was drawn")
    assert parse_named_source("A={data}/a.npz:p") == ("A", "{data}/a.npz:p")
    assert parse_named_source("/x/a=b.npz") == (MODEL_SCORES, "/x/a=b.npz")
    src = _scores_source(["A=/d/{rec}.npz", "B=/d/b{k}.npz:q"], "r", 2, Path("/data"))
    assert src == {"A": (Path("/d/r.npz"), DEFAULT_SCORE_KEY), "B": (Path("/d/b2.npz"), "q")}, src
    assert _scores_source(["/d/x.npz"], "r", 0, Path("/data")) == {"model": (Path("/d/x.npz"), DEFAULT_SCORE_KEY)}
    for bad in (["A=/a.npz", "A=/b.npz"], ["reach=/a.npz"]):
        try:
            _scores_source(bad, "r", 0, Path("/data"))
        except SystemExit:
            continue
        raise AssertionError(f"accepted --scores {bad}")
    assert parse_map_source("{data}/r{k:02d}/pred.npz") == ("{data}/r{k:02d}/pred.npz", DEFAULT_SCORE_KEY)
    assert predict(np.array([0.5, 0.6]), 0.5, True).tolist() == [False, True]
    assert predict(np.array([0.5, 0.6]), 0.5, False).tolist() == [True, True]
    _selftest_rows()
    y = np.zeros((3, 2, 2), bool)
    pred = np.zeros((3, 2, 2), bool)
    y[0, 0] = True
    pred[0, :, 0] = True
    y[1, 0, 0] = True
    f1 = picture_f1(y, pred)
    assert np.allclose(f1, [0.5, 0.0, 1.0]), f1
    print("viz selftest: passed")


def _selftest_rows() -> None:
    """_selftest_rows checks row-based reads and the model join with a duplicated PTS."""
    import tempfile

    rng = np.random.default_rng(4)
    n = 6
    pts = np.array([0, 3003, 6006, 3003, 9009, 12012], np.int64)
    dec = np.array([0, 1, 2, 4, 5, 6], np.int64)
    reach = rng.random((n, 2, 3)) < 0.5
    with tempfile.TemporaryDirectory() as d:
        bits = Path(d) / "bits.npz"
        np.savez(bits, pts=pts, decode_index=dec, reach=reach.astype(np.uint8), lost=np.zeros((n, 2, 3), np.uint8))
        # Scores rows in another order; the second picture with PTS 3003 is row 0.
        order = np.array([3, 0, 1, 2, 4, 5])
        vis = rng.random((n, 2, 3)).astype(np.float16)
        sc = Path(d) / "pred.npz"
        np.savez(sc, pts=pts[order], decode_index=dec[order], visible=vis[order],
                 meta=np.frombuffer(json.dumps({"threshold": 0.25}).encode(), np.uint8))
        got = picture_arrays(bits, None, [3003, 9009], (sc, "visible"), rows={3003: 3, 9009: 4})
        assert np.array_equal(got[3003].bits["reach"], reach[3]) and np.array_equal(got[3003].scores["model"].values, vis[3])
        assert np.array_equal(got[9009].scores["model"].values, vis[4]) and got[3003].scores["model"].threshold == 0.25
        assert got[3003].scores["model"].model is None
        # Without rows the first bits row with the PTS is used.
        got = picture_arrays(bits, None, [3003], (sc, "visible"))
        assert np.array_equal(got[3003].bits["reach"], reach[1]) and np.array_equal(got[3003].scores["model"].values, vis[1])
        # A model B file: per picture the threshold of the model that ran; named sources side by side.
        models = np.array([0, 1, 1, 0, 1, 0], np.uint8)
        scb = Path(d) / "predb.npz"
        np.savez(scb, pts=pts, decode_index=dec, visible=vis, model=models,
                 meta=np.frombuffer(json.dumps({"threshold": 0.25, "threshold_b": 0.6}).encode(), np.uint8))
        got = picture_arrays(bits, None, [3003, 9009, 0], {"A": (sc, "visible"), "B": (scb, "visible")},
                             rows={3003: 3, 9009: 4, 0: 0})
        b = {p: got[p].scores["B"] for p in (3003, 9009, 0)}
        assert (b[3003].model, b[3003].threshold, b[9009].model, b[9009].threshold) == (0, 0.25, 1, 0.6), b
        assert b[0].model == 0 and np.array_equal(b[9009].values, vis[4]) and got[9009].scores["A"].threshold == 0.25
        # A scores file whose decode indices differ does not join (error unless allowed).
        bad = Path(d) / "bad.npz"
        np.savez(bad, pts=pts, decode_index=dec + 100, visible=vis)
        for allow in (False, True):
            try:
                got = picture_arrays(bits, None, [9009], (bad, "visible"), rows={9009: 4}, allow_missing_scores=allow)
            except ScoresJoinError:
                assert not allow
                continue
            assert allow and "model" not in got[9009].scores
        # rank: a model is thresholded at its npz meta operating point (p > t) and
        # never falls back to a test-set best-F1 point; a bits map needs @t or --eval-json.
        a = parse_rank_score(f"A={d}/pred.npz")
        assert rank_operating_points([a], Path(d), [("x", 0)], None) == {
            "A": OperatingPoint(0.25, True, "npz meta threshold")}
        ob = rank_operating_points([parse_rank_score(f"B={d}/predb.npz")], Path(d), [("x", 0)], None)["B"]
        assert ob == OperatingPoint(0.25, True, "npz meta per-model thresholds", {0: 0.25, MODEL_B: 0.6}), ob
        jm = _JoinedMap(scb, "visible", bits)
        assert np.array_equal(jm.thresholds(np.arange(n), ob), np.float32([0.25, 0.6, 0.6, 0.25, 0.6, 0.25]))
        assert np.array_equal(jm.thresholds(np.arange(n), OperatingPoint(0.3, True, "spec")), np.full(n, 0.3, np.float32))
        cut = jm.thresholds(np.arange(n), ob)[:, None, None]
        assert np.array_equal(predict(vis, cut, True), vis.astype(np.float32) > cut)
        for metas in (({"threshold": 0.25, "threshold_b": 0.6}, {"threshold": 0.25}),):
            for i, meta in enumerate(metas):
                np.savez(Path(d) / f"m{i}.npz", pts=pts, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8))
            try:
                rank_operating_points([parse_rank_score(f"M={d}/m{{k}}.npz")], Path(d), [("x", 0), ("x", 1)], None)
            except SystemExit:
                continue
            raise AssertionError("accepted per-model thresholds in part of the files")
        ev = Path(d) / "eval.json"
        ev.write_text(json.dumps({"groups": {"all": {"mb": {"A": {"reach": {"best_f1_point": {"threshold": 0.1}}},
                                                             "B3": {"reach": {"best_f1_point": {"threshold": 0.2}}}}}}}))
        assert rank_operating_points([parse_rank_score("B3=bits:b3")], Path(d), [("x", 0)], ev) == {
            "B3": OperatingPoint(0.2, False, "best F1 (reach) in eval JSON")
        }
        for spec, eval_json in ((f"A={d}/bad.npz", ev), ("B3=bits:b3", None)):
            try:
                rank_operating_points([parse_rank_score(spec)], Path(d), [("x", 0)], eval_json)
            except SystemExit:
                continue
            raise AssertionError(f"{spec}: no operating point expected")
        # A stored row that no longer holds its PTS is an error.
        try:
            picture_arrays(bits, None, [9009], None, rows={9009: 3})
        except SystemExit:
            pass
        else:
            raise AssertionError("a stale selection row was accepted")


# --- CLI ------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """parse_args parses the command line."""
    p = argparse.ArgumentParser(description="Threshold-study sheets and frame triptychs.")
    p.add_argument("--data", type=Path, default=None, help="data directory (default: common.data_dir())")
    p.add_argument("--out-dir", type=Path, default=None, help="output directory (default: DATA/viz[/frames])")
    p.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    sub = p.add_subparsers(dest="cmd")

    t = sub.add_parser("threshold-sheets", help="blind sheets of MB crops stratified by d_mean")
    t.add_argument("--recs", nargs="+", default=None, help="override the study recordings")
    t.add_argument("--seeds", type=int, nargs="+", default=[1, 2], help="one disjoint set per seed")
    t.add_argument("--per-bin", type=int, default=PER_BIN, help="MBs per d bin and set")
    t.add_argument("--chunk", type=int, default=256, help="pictures read per chunk")
    t.add_argument("--workers", type=int, default=6, help="parallel decodes")
    t.add_argument("--sar", type=parse_sar, default=None, help="sample aspect ratio W:H or auto (default: stream)")

    f = sub.add_parser("frames", help="clean | damaged | |dY| triptychs")
    f.add_argument("--rec", default=None, help="rec_id (sets default paths)")
    f.add_argument("--realisation", type=int, default=0, help="realisation number")
    f.add_argument("--pts", type=int, nargs="+", default=None, help="PTS values (90 kHz)")
    f.add_argument("--select", type=Path, default=None, help="selection JSON (viz select / rank) to render instead of --pts")
    f.add_argument(
        "--scores",
        action="append",
        default=[],
        help="[NAME=]scores npz[:key] for the NAME overlay (default name model; key default visible; "
             "{rec}, {k}, {data} expand; repeatable)",
    )
    f.add_argument("--damaged", type=Path, default=None, help="damaged TS (default: DATA/work/<rec>/r<k>/trim.ts)")
    f.add_argument("--clean", type=Path, default=None, help="clean TS (default: the registered recording)")
    f.add_argument("--no-clean", action="store_true", help="no clean decode (real damage)")
    f.add_argument("--bits", type=Path, default=None, help="bits.npz for overlays")
    f.add_argument("--labels", type=Path, default=None, help="labels.npz for the label overlay")
    f.add_argument(
        "--overlay",
        type=parse_overlay,
        nargs="*",
        default=[],
        help=(
            "masks to outline: label[:t] (d_mean > t), lost, reach, frac[:x], max[:x], b3[:x] "
            "(>= x, default 0.5), model[:x] or NAME[:x] of a --scores source (p > x, default: the npz meta "
            "threshold of the model that ran); at most 3"
        ),
    )
    f.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="label threshold t")
    f.add_argument(
        "--allow-missing-scores", action="store_true", help="draw no model mask for pictures missing from --scores"
    )
    f.add_argument("--width", type=int, default=PANEL_WIDTH, help="panel width in pixels")
    f.add_argument("--sar", type=parse_sar, default=None, help="sample aspect ratio W:H or auto (default: stream)")

    s = sub.add_parser("select", help="seeded stratified selection of test pictures (before model results)")
    s.add_argument("--fold", required=True, help="fold of the registry whose test realisations are drawn from")
    s.add_argument("--seed", type=int, default=1, help="selection seed")
    s.add_argument("--per-stratum", type=int, default=1, help="pictures per (coding type, share bin) stratum")
    s.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="label threshold t")
    s.add_argument("--out", type=Path, default=None, help="output JSON (default: DATA/eval/select_<fold>.json)")
    s.add_argument("--force", action="store_true", help="overwrite an existing selection")

    r = sub.add_parser("rank", help="k best and worst pictures by per-picture F1 difference of two scores")
    r.add_argument("--fold", required=True, help="fold of the registry whose test realisations are ranked")
    r.add_argument("--a", type=parse_rank_score, required=True, help="score a: name=pattern[:key][@threshold] or name=bits:key[@threshold]")
    r.add_argument("--b", type=parse_rank_score, required=True, help="score b, same form (for example B3=bits:b3)")
    r.add_argument(
        "--eval-json", type=Path, default=None, help="evaluate JSON giving a bits map's best-F1 threshold when @threshold is absent"
    )
    r.add_argument("--allow-missing-scores", action="store_true", help="read pictures missing from a scores npz as 0")
    r.add_argument("--k", type=int, default=5, help="pictures per list")
    r.add_argument("--min-positives", type=int, default=10, help="minimum positive MBs of a ranked picture")
    r.add_argument("--seed", type=int, default=1, help="tie-break seed")
    r.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="label threshold t")
    r.add_argument("--out", type=Path, default=None, help="output JSON (default: DATA/eval/rank_<fold>_<a>_vs_<b>.json)")
    opts = p.parse_args(argv)
    if not opts.selftest and opts.cmd is None:
        p.error("a sub-command is required")
    if getattr(opts, "fold", None) is not None and opts.fold not in registry.folds():
        p.error(f"unknown fold {opts.fold!r} (the registry has {list(registry.folds())})")
    return opts


def main(argv: list[str] | None = None) -> int:
    """main is the command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    opts = parse_args(argv)
    if opts.selftest:
        selftest()
        return 0
    if opts.cmd == "threshold-sheets":
        threshold_sheets(opts)
    elif opts.cmd == "select":
        select(opts)
    elif opts.cmd == "rank":
        rank(opts)
    else:
        frames(opts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
