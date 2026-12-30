"""Evaluation of the stage-2 baselines against decoder labels.

For every test recording of a fold and every realisation, the bitstream
features (``bits.npz`` from m2vcdata) and the labels (``labels.npz`` from
labels.py) are joined by PTS. Pictures are dropped from the MB and picture
metrics when they are excluded (clean-stream losses, ``exclusion.npz``), part
of the end-of-stream unit, not displayed according to the tracker, ambiguous
(duplicate PTS) or without a label; each reason is counted. Pictures that the
decoder output for the clean stream but not for the damaged one (labels'
``vanished_pts``) are classified (classify_vanished): those inside the
damaged stream are "vanished" events (not in bits, not displayed, or
displayed by the tracker but not output by the decoder); clean frames
outside the trimmed stream and excluded ones are only counted. The count
reasons overlap and are not a partition.

Labels: d = d_mean, y = d > t (``--threshold``), v = clip(d / 2t, 0, 1) (v is
the soft training target; it is not used by these metrics).

Baselines (computed by m2vcdata through internal/state and internal/baseline):

* B1 ``reach``: binary mask of MBs whose pixels can differ from the
  undamaged stream (precision/recall at its fixed operating point);
* B2 ``frac``: referenced-area-weighted damage fraction; B2max ``max``;
* B3 ``b3``: the tsfixer auto score carried along the propagation.

MB metrics are computed inside S = reach, split into (a) own-lost MBs,
(b) propagated-only MBs (reach and not lost) and (c) all reach MBs, per fold
test set, per injection pattern (by the realisation's schedule.json) and for
the primary recording of the fold. Picture-level metrics use "broken" := at
least k MBs with y = 1 (k fixed in advance) over pictures with non-empty
reach. Confidence intervals come from a block bootstrap over GOPs (I-picture-
delimited, in decode order of the clean trim, all realisations of a GOP
together). Every score of one MB subset (and every picture score of one
target) is resampled with the same draws, so the intervals are paired.

Model scores (``--scores name=pattern[:key][@threshold]``, repeatable): the pattern
is a path with ``{rec}``, ``{k}`` and ``{data}`` placeholders (for example
``{data}/work/{rec}/r{k}/pred_<fold>.npz``) of an npz with per-picture ``pts``,
``decode_index`` and ``displayed`` and an MB map under ``key`` (default
``visible``; float16 or float32 [N, H, W]). Its pictures are joined to the
used bits pictures (join_scores: row by row when the pts and decode_index
arrays equal those of bits, else by PTS and decode index), so the same drop
rules apply. A used picture that is not joined stops the run
(ScoresJoinError); with ``--allow-missing-scores`` it is counted
(``scores_<name>_<reason>``) and its map is taken as 0. The report header
gives joined / used pictures per score. Each score gets the MB metrics of
the baselines; its picture scores are ``<name>`` (mean p over all MBs) and
``<name>_count`` (share of MBs with p > threshold; threshold from
``@threshold``, else the npz meta "threshold", which every realisation must
agree on, else 0.5 with a warning). Score values are binned as float16 like
the baselines. Each extra score also gets paired differences (AP, ROC-AUC)
against B2 and B3 per subset, target and share bin, with the percentile
interval of the per-resample differences.

Model B score files (m2vcrun with frames) carry a per-picture ``model``
column (0: model A ran, 1: model B). Their ``<name>_count`` and operating
point use the threshold of the model that ran (model_thresholds: the npz
meta's per-model thresholds; ``@threshold`` overrides it for every
picture). ``--model-score NAME`` (default: the first extra score with
per-model thresholds) defines the subset of pictures where model B ran. Every
extra score also gets precision and recall at its operating point inside S
(``at_threshold``, with bootstrap CIs).

``--diff NAME:BASE`` (repeatable) adds paired differences NAME - BASE
between two extra scores (for example ``--diff B:A``: model B minus model
A), with the same GOP block bootstrap draws, for every MB subset, picture
target (also ``NAME_count - BASE_count``) and share bin.

Subsets (result groups ``subset:<name>`` over all test recordings, fixed
before the test):

* ``chain``: pictures in wrong-reference chains (reference_chains): a
  picture with a wrong reference (bits ``misref``: mostly a whole anchor was
  lost; also a reference unknown to the tracker, as at the start of the
  stream) and every picture predicted from it through displayed anchors, up
  to the next I picture and the B pictures that still reference the chain;
* ``no_lost``: pictures without lost MBs (only propagated damage);
* ``<ref>_confident_error`` (with ``--confident-ref REF``): the MBs in S
  where REF's score is confidently wrong, p <= lo on a positive or p >= hi
  on a negative (``--confident lo:hi``, default 0.1:0.9); picture metrics
  use the pictures with at least one such MB;
* ``b_ran``: pictures where the model score's model B ran.

Picture targets: besides "broken" (>= k positive MBs), a picture is a target
when the share of positive MBs among all its MBs is >= 1%, >= 5% or >= 20%.
Picture scores B1 = reach share, B2 = mean frac, B3 = b3_picture. The
stratified table gives the MB-level metrics inside S within bins of the
picture's positive share (0-1%, 1-5%, 5-20%, 20-50%, >= 50%).

Exact point estimates use one histogram bin per distinct float16 score (the
scores are stored as float16, whose bit patterns order like their values for
non-negative numbers). Bootstrap resamples use coarse bins (the float16
pattern >> COARSE_SHIFT, merged further into at most ``--max-bins`` quantile
bins). Coarse bins turn distinct scores into ties, which biases AP and P@R
downwards, sometimes by more than the CI width; the MB-level ranking CIs are
therefore shifted by the binning bias (exact - binned, assumed equal in
every resample). The JSON keeps the coarse-bin estimate ("binned"), the
uncorrected percentiles ("lo_binned", "hi_binned") and the "shift".

Usage (from the training directory)::

    python -m m2vconceal_train.evaluate --fold <fold>
    python -m m2vconceal_train.evaluate --fold <fold> \\
        --scores 'A={data}/work/{rec}/r{k}/pred_<fold>.npz:visible@0.4'
    python -m m2vconceal_train.evaluate --fold <fold> --scores 'A={data}/work/{rec}/r{k}/pred_<fold>.npz' \\
        --scores 'B={data}/work/{rec}/r{k}/predb_<fold>.npz' --diff B:A --confident-ref A
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import common, metrics, registry

log = logging.getLogger("m2vconceal_train.evaluate")

# DEFAULT_THRESHOLD is the label threshold t on d_mean, fixed by the stage-2
# threshold study (blind crop ratings plus full-frame band comparisons).
DEFAULT_THRESHOLD = 8.0
# BROKEN_K is the number of MBs with y = 1 that make a picture "broken"
# (fixed in advance; do not tune on results).
BROKEN_K = 10
# RECALL_POINTS are the recalls at which precision is reported.
RECALL_POINTS = (0.5, 0.8, 0.9)

# MB scores of the baselines: name -> bits.npz array.
MB_SCORES: dict[str, str] = {"B2": "frac", "B2max": "max", "B3": "b3"}
# Picture scores of the baselines.
PICTURE_SCORES = ("B1", "B2", "B3")
# MB subsets inside S.
SUBSETS = ("lost", "propagated", "reach")
# SHARE_TARGETS are the positive-share picture targets (share of positive MBs
# among all MBs of the picture), besides "broken" (>= k positive MBs).
SHARE_TARGETS = (0.01, 0.05, 0.20)
# SHARE_EDGES are the positive-share bin edges of the stratified table (last
# bin open; a share equal to an edge belongs to the bin above it).
SHARE_EDGES = (0.0, 0.01, 0.05, 0.20, 0.50, math.inf)
# SHARE_BINS is the number of positive-share bins.
SHARE_BINS = len(SHARE_EDGES) - 1
# DEFAULT_SCORE_KEY is the map name of a model scores npz.
DEFAULT_SCORE_KEY = "visible"
# DEFAULT_COUNT_THRESHOLD is the p threshold of <name>_count when neither the
# spec nor the npz meta gives one.
DEFAULT_COUNT_THRESHOLD = 0.5
# Columns of the per-picture records: block, pattern, has_reach, positives,
# MBs, class (CLASS_* bits), then the picture scores in
# Accumulator.picture_scores order.
PIC_BLOCK, PIC_PATTERN, PIC_REACH, PIC_POS, PIC_MBS, PIC_CLASS, PIC_SCORES = range(7)
# Class bits of pictures and MBs, which define the subsets. A cell of the
# accumulator holds the MBs of one (GOP block, pattern, class).
# CLASS_CHAIN: the picture is in a wrong-reference chain (reference_chains).
CLASS_CHAIN = 1
# CLASS_NO_LOST: the picture has no lost MB.
CLASS_NO_LOST = 2
# CLASS_CONFIDENT: the MB is a confident error of the reference score (its
# picture record: the picture has such an MB).
CLASS_CONFIDENT = 4
# CLASS_B_RAN: model B produced the model score's map of the picture.
CLASS_B_RAN = 8
# SUBSETS_BY_CLASS names the subset groups of the class bits.
SUBSETS_BY_CLASS = {"chain": CLASS_CHAIN, "no_lost": CLASS_NO_LOST, "confident_error": CLASS_CONFIDENT,
                    "b_ran": CLASS_B_RAN}
# DEFAULT_CONFIDENT are the (lo, hi) score bounds of a confident error.
DEFAULT_CONFIDENT = (0.1, 0.9)
# MODEL_B is the value of a score file's model column where model B ran.
MODEL_B = 1


@dataclass(frozen=True)
class ScoreSpec:
    """ScoreSpec names one extra MB score read from per-realisation npz files."""

    # name is the score name in the outputs.
    name: str
    # pattern is the npz path with {rec}, {k} and {data} placeholders.
    pattern: str
    # key is the MB map inside the npz.
    key: str = DEFAULT_SCORE_KEY
    # threshold is the p threshold of the count picture score (None: from the npz meta or the default).
    threshold: float | None = None

    def path(self, rec_id: str, k: int, data: Path) -> Path:
        """path returns the npz of one realisation."""
        return Path(self.pattern.format(rec=rec_id, k=k, data=data)).expanduser()


# RESERVED_NAMES cannot be used for extra scores.
RESERVED_NAMES = frozenset({"B1", *MB_SCORES, *PICTURE_SCORES})


def split_suffix(text: str, sep: str) -> tuple[str, str | None]:
    """split_suffix splits text at the last sep outside braces; the suffix is None without one."""
    depth = 0
    cut = -1
    for i, ch in enumerate(text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(depth - 1, 0)
        elif ch == sep and depth == 0:
            cut = i
    if cut < 0:
        return text, None
    return text[:cut], text[cut + 1 :]


def parse_score_spec(spec: str, reserved: bool = True) -> ScoreSpec:
    """parse_score_spec parses "name=pattern[:key][@threshold]".

    With reserved=False the baseline names are allowed (for tools that
    compare against them). The key is taken from the text after the last ":" when it contains no
    "/" (so a path never loses a component); the threshold from the text
    after the last "@". A ":" or "@" inside braces belongs to a placeholder's
    format spec (for example ``{k:02d}``) and never splits.
    """
    name, sep, rest = spec.partition("=")
    name = name.strip()
    if not sep or not name or not rest:
        raise argparse.ArgumentTypeError(f"bad score spec {spec!r}: want name=pattern[:key][@threshold]")
    if not name.replace("_", "").isalnum() or (reserved and (name in RESERVED_NAMES or name.endswith("_count"))):
        raise argparse.ArgumentTypeError(f"bad score name {name!r}")
    threshold = None
    head, tail = split_suffix(rest, "@")
    if tail is not None and "/" not in tail:
        try:
            threshold = float(tail)
        except ValueError as e:
            raise argparse.ArgumentTypeError(f"bad threshold in {spec!r}") from e
        rest = head
    key = DEFAULT_SCORE_KEY
    head, tail = split_suffix(rest, ":")
    if tail and "/" not in tail:
        key, rest = tail, head
    if not rest:
        raise argparse.ArgumentTypeError(f"bad score spec {spec!r}: empty pattern")
    return ScoreSpec(name, rest, key, threshold)


def share_bin(share: np.ndarray) -> np.ndarray:
    """share_bin returns the SHARE_EDGES bin of positive shares (an exact edge counts above, like the targets)."""
    return np.searchsorted(np.asarray(SHARE_EDGES[1:-1]), np.asarray(share) + 1e-9, side="right").astype(np.int64)


def share_label(b: int) -> str:
    """share_label returns the text of a share bin, for example "1-5%"."""
    lo, hi = SHARE_EDGES[b], SHARE_EDGES[b + 1]
    return f">={lo * 100:g}%" if math.isinf(hi) else f"{lo * 100:g}-{hi * 100:g}%"


def target_keys(k: int) -> list[str]:
    """target_keys returns the picture target names: broken (>= k MBs) and the share targets."""
    return [f"broken_k{k}", *(f"share_{round(x * 100)}pct" for x in SHARE_TARGETS)]


def picture_targets(pic: np.ndarray, k: int) -> dict[str, np.ndarray]:
    """picture_targets returns the target flags of picture records (see PIC_*)."""
    pos, mbs = pic[:, PIC_POS], pic[:, PIC_MBS]
    out = {target_keys(k)[0]: pos >= k}
    for key, x in zip(target_keys(k)[1:], SHARE_TARGETS):
        # pos / mbs >= x without rounding trouble at exact shares.
        out[key] = pos >= x * mbs - 1e-9
    return out

# F16_BINS is the number of float16 bit patterns of non-negative values up to
# +inf (0x0000..0x7C00); each is one fine bin.
F16_BINS = 0x7C01
# COARSE_SHIFT drops low mantissa bits of the float16 pattern for the
# bootstrap bins (3 bits: relative bin width 2^-7, under 1%).
COARSE_SHIFT = 3
# COARSE_BINS is the number of coarse bins.
COARSE_BINS = ((F16_BINS - 1) >> COARSE_SHIFT) + 1
# UNSCHEDULED is the pattern of pictures outside every schedule segment.
UNSCHEDULED = "unscheduled"


# --- npz access ----------------------------------------------------------------


class NpzReader:
    """NpzReader reads arrays of an .npz archive whole or in row chunks.

    np.load decompresses an array completely; the chunked reader streams
    rows of a C-ordered array so that several large arrays can be walked in
    lockstep with bounded memory.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.zip = zipfile.ZipFile(self.path)
        self._names = {n[:-4] for n in self.zip.namelist() if n.endswith(".npy")}

    def __contains__(self, name: str) -> bool:
        return name in self._names

    def close(self) -> None:
        """close closes the archive."""
        self.zip.close()

    def _open(self, name: str):
        """_open returns the member stream positioned after the header, the shape and dtype."""
        if name not in self._names:
            raise KeyError(f"{self.path}: no array {name!r}")
        f = self.zip.open(f"{name}.npy")
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        if fortran and len(shape) > 1:
            f.close()
            raise ValueError(f"{self.path}: {name} is Fortran ordered")
        return f, tuple(shape), dtype

    def info(self, name: str) -> tuple[tuple[int, ...], np.dtype]:
        """info returns the shape and dtype of an array."""
        f, shape, dtype = self._open(name)
        f.close()
        return shape, dtype

    def load(self, name: str) -> np.ndarray:
        """load returns a whole array."""
        f, shape, dtype = self._open(name)
        with f:
            n = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
            buf = _read_exact(f, n)
        return np.frombuffer(buf, dtype=dtype).reshape(shape)

    def chunks(self, name: str, rows: int) -> Iterator[np.ndarray]:
        """chunks yields consecutive blocks of at most rows rows along axis 0."""
        f, shape, dtype = self._open(name)
        with f:
            row = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
            left = shape[0]
            while left > 0:
                m = min(rows, left)
                buf = _read_exact(f, m * row)
                yield np.frombuffer(buf, dtype=dtype).reshape((m, *shape[1:]))
                left -= m

    def meta(self) -> dict[str, Any]:
        """meta returns the decoded "meta" JSON entry, or {}."""
        if "meta" not in self:
            return {}
        return json.loads(self.load("meta").astype(np.uint8).tobytes().decode())


def _read_exact(f, n: int) -> bytes:
    """_read_exact reads exactly n bytes or raises."""
    parts = []
    left = n
    while left > 0:
        b = f.read(min(left, 1 << 26))
        if not b:
            raise EOFError("truncated npz member")
        parts.append(b)
        left -= len(b)
    return b"".join(parts)


# --- schedule, GOPs, exclusion -------------------------------------------------


def load_segments(path: Path) -> list[dict[str, Any]]:
    """load_segments returns the pattern segments of a schedule.json.

    The schedule is either a list of segments or an object holding the list
    under "segments" (inject.py). Each segment has pts_start, pts_end (90 kHz,
    end exclusive, wrap-aware) and pattern.
    """
    doc = json.loads(path.read_text())
    segs = doc if isinstance(doc, list) else doc.get("segments")
    if segs is None and isinstance(doc, dict):
        for v in doc.values():
            if isinstance(v, list) and v and isinstance(v[0], dict) and "pts_start" in v[0]:
                segs = v
                break
    if segs is None:
        raise ValueError(f"{path}: no segment list")
    for s in segs:
        for k in ("pts_start", "pts_end", "pattern"):
            if k not in s:
                raise ValueError(f"{path}: segment without {k}")
    return segs


def assign_patterns(pts: np.ndarray, segments: list[dict[str, Any]]) -> np.ndarray:
    """assign_patterns returns the pattern name of every PTS (first segment wins).

    A PTS belongs to a segment if (pts - start) mod 2^33 < (end - start) mod 2^33.
    """
    out = np.full(pts.shape, UNSCHEDULED, dtype=object)
    free = np.ones(pts.shape, dtype=bool)
    p = pts.astype(np.int64) & common.PTS_MASK
    for s in segments:
        start = int(s["pts_start"]) & common.PTS_MASK
        length = (int(s["pts_end"]) - start) & common.PTS_MASK
        hit = free & (((p - start) & common.PTS_MASK) < length)
        out[hit] = str(s["pattern"])
        free &= ~hit
    return out


def gop_map(clean_trim: Path) -> dict[int, int]:
    """gop_map maps every PTS of the clean trim to its GOP index (decode order)."""
    r = NpzReader(clean_trim)
    try:
        pts = r.load("pts")
        ct = r.load("coding_type")
    finally:
        r.close()
    gop = metrics.gop_index(ct)
    return {int(p): int(g) for p, g in zip(pts & common.PTS_MASK, gop)}


def picture_gops(pts: np.ndarray, coding_type: np.ndarray, clean: dict[int, int] | None) -> np.ndarray:
    """picture_gops returns the GOP of each picture of a damaged stream (decode order).

    With the clean-trim map, a picture takes the GOP of its PTS in the clean
    stream, so the realisations of a recording share blocks; a picture whose
    PTS is unknown there inherits the GOP of the previous picture. Without the
    map the damaged stream's own I pictures delimit the GOPs.
    """
    if clean is None:
        return metrics.gop_index(coding_type)
    out = np.empty(pts.shape, dtype=np.int64)
    prev = 0
    for i, p in enumerate((pts & common.PTS_MASK).tolist()):
        prev = clean.get(p, prev)
        out[i] = prev
    return out


def join_pictures(
    pts: np.ndarray,
    derived: np.ndarray,
    displayed: np.ndarray,
    eos: np.ndarray,
    label_pts: np.ndarray,
    excluded: set[int],
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """join_pictures pairs bits pictures (decode order) with label rows by PTS.

    Each picture is counted under the first reason that drops it: eos,
    excluded, not_displayed, ambiguous_pts (a duplicate PTS that is not the
    single exact, non-derived one), derived_pts_unmatched / unlabelled (no
    label with that PTS). Returns the use mask, the label row of every used
    picture (-1 otherwise) and the counts.
    """
    counts: dict[str, int] = {}

    def count(k: str, n: int = 1) -> None:
        counts[k] = counts.get(k, 0) + n

    label_index: dict[int, int] = {}
    for i, p in enumerate(label_pts.tolist()):
        if p in label_index:
            count("duplicate_label_pts")
        label_index[p] = i
    owners: dict[int, list[int]] = {}
    for i, p in enumerate(pts.tolist()):
        owners.setdefault(p, []).append(i)
    n = pts.size
    use = np.zeros(n, dtype=bool)
    lab_row = np.full(n, -1, dtype=np.int64)
    joined: set[int] = set()
    for i, p in enumerate(pts.tolist()):
        if eos[i]:
            count("eos")
            continue
        if p in excluded:
            count("excluded")
            continue
        if not displayed[i]:
            count("not_displayed")
            if p in label_index:
                count("not_displayed_but_labelled")
            continue
        own = owners[p]
        if len(own) > 1:
            exact = [j for j in own if not derived[j]]
            if len(exact) != 1 or exact[0] != i:
                count("ambiguous_pts")
                continue
        if p not in label_index:
            count("derived_pts_unmatched" if derived[i] else "unlabelled")
            continue
        use[i] = True
        lab_row[i] = label_index[p]
        joined.add(p)
        count("used_derived_pts" if derived[i] else "used")
    count("labels_not_joined", sum(1 for p in label_index if p not in joined and p not in excluded))
    return use, lab_row, counts


# VANISHED_KINDS are the kinds of vanished pictures inside the damaged stream
# (counted as vanished events per group); outside_stream and excluded ones
# are counted only globally.
VANISHED_KINDS = ("not_in_bits", "not_displayed", "but_displayed")


def classify_vanished(
    vanished: np.ndarray, excluded: set[int], pts: np.ndarray, displayed: np.ndarray
) -> list[tuple[int, str]]:
    """classify_vanished returns the kind of every vanished PTS (labels' vanished_pts).

    labels.py reports every frame of the clean decode without a damaged
    partner, so the list mixes several cases:

    * excluded: the PTS is excluded (clean-stream loss);
    * outside_stream: before the first or after the last picture of the
      trimmed damaged stream (bits.npz), i.e. trimmed away, not lost;
    * not_in_bits: inside the stream but absent from bits.npz (the whole
      picture was lost);
    * not_displayed: in bits.npz with displayed = false (also counted by
      join_pictures under "not_displayed");
    * but_displayed: in bits.npz with displayed = true although the decoder
      output no frame (a tracker/decoder disagreement; join_pictures counts
      the picture as unlabelled).

    pts is the bits PTS in decode order (33-bit), displayed its flag.
    """
    shown = set(pts[displayed].tolist())
    present = set(pts.tolist())
    lo = hi = 0
    if pts.size:
        rel = (pts - int(pts[0])) & common.PTS_MASK
        rel = np.where(rel >= common.PTS_HALF, rel - (1 << common.PTS_BITS), rel)
        lo, hi = int(rel.min()), int(rel.max())
    out = []
    for p in vanished.tolist():
        if p in excluded:
            kind = "excluded"
        elif p in shown:
            kind = "but_displayed"
        elif p in present:
            kind = "not_displayed"
        else:
            r = (p - int(pts[0])) & common.PTS_MASK if pts.size else 0
            r = r - (1 << common.PTS_BITS) if r >= common.PTS_HALF else r
            kind = "not_in_bits" if pts.size and lo <= r <= hi else "outside_stream"
        out.append((p, kind))
    return out


def load_excluded(path: Path | None) -> set[int]:
    """load_excluded returns the excluded PTS set of an exclusion.npz (empty if None)."""
    if path is None:
        return set()
    r = NpzReader(path)
    try:
        return set((r.load("excluded_pts").astype(np.int64) & common.PTS_MASK).tolist())
    finally:
        r.close()


# --- accumulation -----------------------------------------------------------------


@dataclass
class Accumulator:
    """Accumulator collects the counts of one fold.

    For each MB score it keeps (1) an exact global histogram per
    (pattern, recording) over the fine float16 bins, split by lost flag and
    label, for the point estimates, and (2) sparse per-cell counts over
    coarse bins (fine bin >> COARSE_SHIFT) for the bootstrap. A cell is a
    (GOP block, pattern) pair; the bootstrap resamples blocks. The same two
    forms split by the picture's positive-share bin (instead of the lost
    flag) feed the stratified table.
    """

    # threshold is the label threshold t.
    threshold: float
    # k is the number of positive MBs that make a picture broken.
    k: int
    # extra maps the extra score names to their count thresholds.
    extra: dict[str, float] = field(default_factory=dict)
    # blocks maps (rec_id, gop) to a global block id.
    blocks: dict[tuple[str, int], int] = field(default_factory=dict)
    # block_rec is the rec_id of every block id.
    block_rec: list[str] = field(default_factory=list)
    # patterns maps pattern names to ids.
    patterns: dict[str, int] = field(default_factory=dict)
    # cells maps (block, pattern, class) to a cell id.
    cells: dict[tuple[int, int, int], int] = field(default_factory=dict)
    # cell_block, cell_pattern, cell_class give the block, pattern and class of every cell id.
    cell_block: list[int] = field(default_factory=list)
    cell_pattern: list[int] = field(default_factory=list)
    cell_class: list[int] = field(default_factory=list)
    # fine holds per score and (pattern, rec_id, class) the counts indexed by
    # (fine_bin * 2 + lost) * 2 + y.
    fine: dict[str, dict[tuple[int, str, int], np.ndarray]] = field(default_factory=dict)
    # coarse holds per score lists of int32 entry arrays (cell, (coarse_bin * 2 + lost) * 2 + y, count).
    coarse: dict[str, list[np.ndarray]] = field(default_factory=dict)
    # strata_fine holds per score and (pattern, rec_id, class) the counts indexed by
    # (fine_bin * 2 + y) * SHARE_BINS + share_bin.
    strata_fine: dict[str, dict[tuple[int, str, int], np.ndarray]] = field(default_factory=dict)
    # strata_coarse holds per score lists of int32 entry arrays
    # (cell, (coarse_bin * 2 + y) * SHARE_BINS + share_bin, count).
    strata_coarse: dict[str, list[np.ndarray]] = field(default_factory=dict)
    # strata_pictures holds int64 entries (cell, share_bin, pictures with S) per run.
    strata_pictures: list[np.ndarray] = field(default_factory=list)
    # b1all holds int64 entries (cell, in_reach, y, count) over every MB.
    b1all: list[np.ndarray] = field(default_factory=list)
    # pictures holds per used picture the PIC_* columns and the picture scores.
    pictures: list[np.ndarray] = field(default_factory=list)
    # vanished holds (rec_id, pattern id, kind) of every vanished picture
    # inside the damaged stream (kind in VANISHED_KINDS).
    vanished: list[tuple[str, int, str]] = field(default_factory=list)
    # counts holds event counts per reason.
    counts: dict[str, int] = field(default_factory=dict)
    # negative counts score values below zero (clipped to 0).
    negative: dict[str, int] = field(default_factory=dict)
    # op holds per extra score int64 entries (cell, (lost * 2 + y) * 2 + predicted, count) of the MBs in S,
    # predicted at the score's operating threshold.
    op: dict[str, list[np.ndarray]] = field(default_factory=dict)
    # pairs are the (name, base) extra-score pairs of paired differences name - base.
    pairs: list[tuple[str, str]] = field(default_factory=list)
    # confident_ref is the score whose confident errors form CLASS_CONFIDENT (None: no such subset).
    confident_ref: str | None = None
    # confident are the (lo, hi) bounds of a confident error.
    confident: tuple[float, float] = DEFAULT_CONFIDENT
    # model_thresholds gives, per extra score whose operating threshold depends on the model that ran
    # (score files with a model column), the threshold of every model value.
    model_thresholds: dict[str, dict[int, float]] = field(default_factory=dict)
    # model_score is the extra score whose model column defines CLASS_B_RAN (None: no such subset).
    model_score: str | None = None

    def __post_init__(self) -> None:
        for name in self.extra:
            self.op.setdefault(name, [])
        for s in self.mb_scores:
            self.fine.setdefault(s, {})
            self.coarse.setdefault(s, [])
            self.strata_fine.setdefault(s, {})
            self.strata_coarse.setdefault(s, [])
            self.negative.setdefault(s, 0)

    @property
    def mb_scores(self) -> list[str]:
        """mb_scores returns the MB score names: the baselines, then the extra scores."""
        return [*MB_SCORES, *self.extra]

    @property
    def picture_scores(self) -> list[str]:
        """picture_scores returns the picture score names in record column order."""
        out = list(PICTURE_SCORES)
        for name in self.extra:
            out += [name, f"{name}_count"]
        return out

    def block_id(self, rec_id: str, gop: int) -> int:
        """block_id returns the global id of a (recording, GOP) block."""
        key = (rec_id, gop)
        if key not in self.blocks:
            self.blocks[key] = len(self.blocks)
            self.block_rec.append(rec_id)
        return self.blocks[key]

    def pattern_id(self, name: str) -> int:
        """pattern_id returns the id of a pattern name."""
        if name not in self.patterns:
            self.patterns[name] = len(self.patterns)
        return self.patterns[name]

    def cell_id(self, block: int, pattern: int, cls: int = 0) -> int:
        """cell_id returns the id of a (block, pattern, class) cell."""
        key = (block, pattern, cls)
        if key not in self.cells:
            self.cells[key] = len(self.cells)
            self.cell_block.append(block)
            self.cell_pattern.append(pattern)
            self.cell_class.append(cls)
        return self.cells[key]

    def count(self, reason: str, n: int = 1) -> None:
        """count adds n events of a reason."""
        self.counts[reason] = self.counts.get(reason, 0) + int(n)


def f16_bins(x: np.ndarray) -> tuple[np.ndarray, int]:
    """f16_bins returns float16 bit patterns of non-negative values and the number clipped.

    For non-negative float16 the bit pattern orders like the value, so it is
    an exact, monotone bin index.
    """
    if np.isnan(x).any():
        raise ValueError("score contains NaN")
    neg = int(np.count_nonzero(x < 0))
    v = np.where(x > 0, x, 0).astype(np.float16)
    return v.view(np.uint16).astype(np.int64), neg


def _add_sparse(store: dict[tuple[int, str, int], np.ndarray], key: tuple[int, str, int], size: int,
                idx: np.ndarray) -> None:
    """_add_sparse adds the occurrences of idx to the dense histogram store[key] of length size."""
    u, c = np.unique(idx, return_counts=True)
    h = store.get(key)
    if h is None:
        h = store[key] = np.zeros(size, dtype=np.int64)
    h[u] += c


def _entries(cell: int, code: np.ndarray) -> np.ndarray:
    """_entries returns int32 (cell, code, count) entries of the distinct codes."""
    u, c = np.unique(code, return_counts=True)
    return np.stack([np.full(u.size, cell), u, c]).astype(np.int32)


def reference_chains(coding_type: np.ndarray, misref: np.ndarray, displayed: np.ndarray | None = None) -> np.ndarray:
    """reference_chains returns, per picture in decode order, whether it is in a wrong-reference chain.

    A picture with a wrong reference (misref [N, 2]: forward, backward) starts
    a chain. The tracker sets misref for a reference that is not the one the
    picture should be predicted from: mostly because a whole anchor before it
    was lost (the case the subset is about), but also where the reference is
    unknown, after a Skip or Reset and for the first pictures of the stream.
    A P picture is in a chain if it has a wrong reference or its reference
    (the newer anchor) is in one; a B picture if it has one or either of its
    anchors is in one; an I picture (and a D picture) never is. So the chain
    runs through the anchors up to the next I picture, and the B pictures
    after that I that still reference the last anchor of the chain belong to
    it too. As in the tracker, only displayed I and P pictures (displayed
    [N], default all) become anchors.
    """
    ct = np.asarray(coding_type).astype(np.int64)
    wrong = np.asarray(misref).reshape(ct.size, 2).astype(bool)
    shown = np.ones(ct.size, bool) if displayed is None else np.asarray(displayed).astype(bool)
    out = np.zeros(ct.size, bool)
    older = newer = False
    for i in range(ct.size):
        t = int(ct[i])
        if t == 2:
            out[i] = bool(wrong[i].any()) or newer
        elif t == 3:
            out[i] = bool(wrong[i].any()) or older or newer
        if t in (1, 2) and shown[i]:
            older, newer = newer, bool(out[i])
    return out


def accumulate_run(
    acc: Accumulator,
    rec_id: str,
    block: int,
    pattern: int,
    d: np.ndarray,
    lost: np.ndarray,
    reach: np.ndarray,
    scores: dict[str, np.ndarray],
    b3_picture: np.ndarray,
    pic_class: np.ndarray | None = None,
    thresholds: dict[str, np.ndarray] | None = None,
) -> None:
    """accumulate_run adds the pictures of one (block, pattern) run.

    d, lost, reach and every score (acc.mb_scores) have shape (n, H, W);
    b3_picture (n,). pic_class (n,) holds the CLASS_CHAIN and CLASS_B_RAN
    bits of the pictures (default 0); CLASS_NO_LOST is added here from lost
    and CLASS_CONFIDENT per MB from acc.confident_ref.
    thresholds gives per extra score the operating threshold of every
    picture (default: acc.extra for all).
    """
    y = d.astype(np.float32) > acc.threshold
    lostb = lost.astype(bool)
    reachb = reach.astype(bool)
    # Every lost MB is in S; enforce it so subsets nest even if inputs disagree.
    s_mask = reachb | lostb
    acc.count("lost_outside_reach_mbs", int(np.count_nonzero(lostb & ~reachb)))
    n = d.shape[0]
    mbs = d.shape[1] * d.shape[2]
    pic_class = np.zeros(n, np.int64) if pic_class is None else np.asarray(pic_class, np.int64)
    pic_class = (pic_class & ~(CLASS_NO_LOST | CLASS_CONFIDENT)) | (~lostb.reshape(n, -1).any(axis=1) * CLASS_NO_LOST)
    cut = {name: np.full(n, t, np.float32) for name, t in acc.extra.items()}
    cut.update({name: np.asarray(v, np.float32) for name, v in (thresholds or {}).items()})
    mb_class = np.broadcast_to(pic_class[:, None, None], d.shape)
    if acc.confident_ref is not None and acc.confident_ref in scores:
        ref = scores[acc.confident_ref].astype(np.float32)
        lo, hi = acc.confident
        conf = s_mask & ((y & (ref <= lo)) | (~y & (ref >= hi)))
        mb_class = mb_class | (conf * CLASS_CONFIDENT)
        pic_class = pic_class | (conf.reshape(n, -1).any(axis=1) * CLASS_CONFIDENT)
    pos = y.reshape(n, -1).sum(axis=1)
    sbin = share_bin(pos / mbs)
    sb_all = np.broadcast_to(sbin[:, None, None], d.shape)
    key0 = (pattern, rec_id)
    for cls in np.unique(mb_class).tolist():
        in_cls = mb_class == cls
        sm = s_mask & in_cls
        cell = acc.cell_id(block, pattern, cls)
        key = (*key0, cls)
        ys = y[sm].astype(np.int64)
        low = lostb[sm].astype(np.int64) * 2 + ys
        sb_mb = sb_all[sm]
        for name in acc.mb_scores:
            bins, neg = f16_bins(scores[name][sm].astype(np.float32))
            acc.negative[name] += neg
            _add_sparse(acc.fine[name], key, F16_BINS * 4, bins * 4 + low)
            acc.coarse[name].append(_entries(cell, (bins >> COARSE_SHIFT) * 4 + low))
            _add_sparse(acc.strata_fine[name], key, F16_BINS * 2 * SHARE_BINS, (bins * 2 + ys) * SHARE_BINS + sb_mb)
            acc.strata_coarse[name].append(_entries(cell, ((bins >> COARSE_SHIFT) * 2 + ys) * SHARE_BINS + sb_mb))
        for name in acc.extra:
            pred = scores[name].astype(np.float32) > cut[name][:, None, None]
            acc.op[name].append(_entries(cell, low * 2 + pred[sm]).astype(np.int64))
        c = np.bincount(s_mask[in_cls].astype(np.int64) * 2 + y[in_cls], minlength=4)
        nz = np.flatnonzero(c)
        acc.b1all.append(np.stack([np.full(nz.size, cell), nz >> 1, nz & 1, c[nz]]).astype(np.int64))
    has_reach = s_mask.reshape(n, -1).any(axis=1)
    for cls in np.unique(pic_class[has_reach]).tolist():
        cell = acc.cell_id(block, pattern, cls)
        sp = np.bincount(sbin[has_reach & (pic_class == cls)], minlength=SHARE_BINS)
        nz = np.flatnonzero(sp)
        acc.strata_pictures.append(np.stack([np.full(nz.size, cell), nz, sp[nz]]).astype(np.int64))
    cols = [
        np.full(n, block, dtype=np.float64),
        np.full(n, pattern, dtype=np.float64),
        has_reach.astype(np.float64),
        pos.astype(np.float64),
        np.full(n, mbs, dtype=np.float64),
        pic_class.astype(np.float64),
        s_mask.reshape(n, -1).sum(axis=1) / mbs,
        scores["B2"].reshape(n, -1).astype(np.float64).mean(axis=1),
        b3_picture.astype(np.float64),
    ]
    for name in acc.extra:
        a = scores[name].reshape(n, -1)
        cols.append(a.astype(np.float64).mean(axis=1))
        cols.append((a.astype(np.float32) > cut[name][:, None]).sum(axis=1) / mbs)
    acc.pictures.append(np.stack(cols, axis=1))


def _runs(keys: np.ndarray) -> list[tuple[int, int]]:
    """_runs returns [start, end) ranges of equal consecutive rows of keys (n, 2)."""
    if keys.shape[0] == 0:
        return []
    change = np.flatnonzero((keys[1:] != keys[:-1]).any(axis=1)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, keys.shape[0]]
    return list(zip(starts.tolist(), ends.tolist()))


@dataclass
class Realisation:
    """Realisation names the files of one evaluated realisation."""

    # rec_id is the recording.
    rec_id: str
    # k is the realisation number.
    k: int
    # bits is the m2vcdata output of the trimmed damaged stream.
    bits: Path
    # labels is the labels.py output.
    labels: Path
    # schedule is the injection schedule (optional).
    schedule: Path | None
    # exclusion is the recording's exclusion.npz (optional).
    exclusion: Path | None
    # clean_trim is the m2vcdata output of the clean trim (optional, for GOP blocks).
    clean_trim: Path | None
    # scores maps extra score names to their npz of this realisation.
    scores: dict[str, Path] = field(default_factory=dict)


def join_scores(
    pts: np.ndarray, decode_index: np.ndarray, use: np.ndarray, s_pts: np.ndarray, s_decode: np.ndarray | None
) -> tuple[np.ndarray, dict[str, int]]:
    """join_scores returns the scores row of every used bits picture (-1: not joined) and counts.

    When the scores file lists exactly the bits pictures (equal pts and
    decode_index arrays, as m2vcrun writes them), picture i takes row i.
    Otherwise a used picture takes the scores row with its PTS and, when
    s_decode is given, its decode_index: a row with the PTS but another
    decode index is never joined, so a map cannot attach to a different
    picture that shares the PTS. Without s_decode the PTS must be unique.
    Counts: joined, missing (no row with the PTS), ambiguous (several rows
    match) and decode_index_mismatch (rows with the PTS, none with the
    decode index). Every count but joined is a join failure.
    """
    out = np.full(pts.size, -1, dtype=np.int64)
    counts = {"joined": 0, "missing": 0, "ambiguous": 0, "decode_index_mismatch": 0}
    if (
        s_decode is not None
        and s_pts.size == pts.size
        and np.array_equal(s_pts, pts)
        and np.array_equal(s_decode, decode_index)
    ):
        out[use] = np.flatnonzero(use)
        counts["joined"] = int(np.count_nonzero(use))
        return out, counts
    rows: dict[int, list[int]] = {}
    for j, p in enumerate(s_pts.tolist()):
        rows.setdefault(p, []).append(j)
    for i in np.flatnonzero(use).tolist():
        cand = rows.get(int(pts[i]), [])
        if not cand:
            counts["missing"] += 1
            continue
        if s_decode is not None:
            match = [j for j in cand if s_decode[j] == decode_index[i]]
            if not match:
                counts["decode_index_mismatch"] += 1
                continue
            cand = match
        if len(cand) != 1:
            counts["ambiguous"] += 1
            continue
        out[i] = cand[0]
        counts["joined"] += 1
    return out, counts


# JOIN_FAILURES are the join counts that make a scores file unusable unless
# missing scores are explicitly allowed.
JOIN_FAILURES = ("missing", "ambiguous", "decode_index_mismatch")


class ScoresJoinError(ValueError):
    """ScoresJoinError reports used pictures that a scores file does not cover."""


def check_scores_join(where: str, counts: dict[str, int], used: int, allow: bool) -> dict[str, int]:
    """check_scores_join returns the join failures of a scores file; it raises ScoresJoinError unless allow."""
    failed = {k: counts[k] for k in JOIN_FAILURES if counts.get(k)}
    if failed and not allow:
        raise ScoresJoinError(
            f"{where} does not cover {sum(failed.values())} of {used} used pictures {failed}; "
            "use --allow-missing-scores to read them as 0"
        )
    if failed:
        log.error("%s: %s of %d used pictures not joined (read as 0)", where, failed, used)
    return failed


@dataclass
class ScoreFile:
    """ScoreFile is the joined map of one extra score in one realisation."""

    # values is the whole [N, H, W] map of the scores npz.
    values: np.ndarray
    # row is the scores row of every bits picture (-1: not joined, read as 0).
    row: np.ndarray
    # model is the model column of the scores npz (None: none).
    model: np.ndarray | None = None

    def take_model(self, rows: np.ndarray) -> np.ndarray:
        """take_model returns the model value of bits pictures rows (-1: not joined or no model column)."""
        r = self.row[rows]
        if self.model is None:
            return np.full(r.size, -1, np.int64)
        return np.where(r >= 0, self.model[np.maximum(r, 0)].astype(np.int64), -1)

    def take(self, rows: np.ndarray) -> np.ndarray:
        """take returns the maps of bits pictures rows (zeros where not joined)."""
        r = self.row[rows]
        out = self.values[np.maximum(r, 0)]
        if (r < 0).any():
            out = out.copy()
            out[r < 0] = 0
        return out


def load_score_file(
    path: Path, key: str, pts: np.ndarray, decode_index: np.ndarray, use: np.ndarray, grid: tuple[int, ...]
) -> tuple[ScoreFile, dict[str, int], dict[str, Any]]:
    """load_score_file reads and joins one scores npz; returns it, the join counts and its meta."""
    r = NpzReader(path)
    try:
        s_pts = r.load("pts").astype(np.int64) & common.PTS_MASK
        s_dec = r.load("decode_index").astype(np.int64) if "decode_index" in r else None
        s_disp = r.load("displayed").astype(bool) if "displayed" in r else None
        shape, _ = r.info(key)
        if tuple(shape[1:]) != tuple(grid) or shape[0] != s_pts.size:
            raise ValueError(f"{path}: {key} has shape {shape}, want ({s_pts.size}, {grid[0]}, {grid[1]})")
        values = r.load(key)
        model = r.load("model").astype(np.int64) if "model" in r else None
        meta = r.meta()
    finally:
        r.close()
    if model is not None and model.shape != s_pts.shape:
        raise ValueError(f"{path}: model has shape {model.shape}, want ({s_pts.size},)")
    row, counts = join_scores(pts, decode_index, use, s_pts, s_dec)
    if s_disp is not None:
        j = row[row >= 0]
        counts["not_displayed"] = int(np.count_nonzero(~s_disp[j]))
    if model is not None:
        j = row[row >= 0]
        counts["model_b"] = int(np.count_nonzero(model[j] == MODEL_B))
    return ScoreFile(values, row, model), counts, meta


def model_cuts(acc: Accumulator, extra: dict[str, ScoreFile], idx: np.ndarray) -> dict[str, np.ndarray]:
    """model_cuts returns, per extra score with per-model thresholds, the threshold of each picture idx.

    A picture takes the threshold of the model that ran on it; a model
    without its own threshold takes the score's default (acc.extra).
    """
    out: dict[str, np.ndarray] = {}
    for name, by_model in acc.model_thresholds.items():
        if name in extra:
            models = extra[name].take_model(idx)
            cuts = np.full(models.size, acc.extra[name], np.float32)
            for value, cut in by_model.items():
                cuts[models == value] = cut
            out[name] = cuts
    return out


def accumulate_realisation(
    acc: Accumulator,
    r: Realisation,
    chunk: int,
    score_keys: dict[str, str] | None = None,
    allow_missing_scores: bool = False,
) -> dict[str, Any]:
    """accumulate_realisation joins one realisation and adds it to acc.

    score_keys gives the map name of every extra score in r.scores (default
    DEFAULT_SCORE_KEY). A used picture that a scores file does not cover
    (JOIN_FAILURES) raises ScoresJoinError, unless allow_missing_scores is
    set: then its map is read as 0 and the failure is counted. Returns a
    description of the inputs and the per-reason counts of this realisation
    for the output metadata.
    """
    t0 = time.monotonic()
    before = dict(acc.counts)
    score_keys = {name: (score_keys or {}).get(name, DEFAULT_SCORE_KEY) for name in r.scores}
    bits = NpzReader(r.bits)
    labels = NpzReader(r.labels)
    try:
        pts = bits.load("pts").astype(np.int64) & common.PTS_MASK
        n = pts.size
        derived = bits.load("pts_derived").astype(bool) if "pts_derived" in bits else np.zeros(n, bool)
        displayed = bits.load("displayed").astype(bool)
        eos = bits.load("eos").astype(bool) if "eos" in bits else np.zeros(n, bool)
        coding = bits.load("coding_type")
        b3pic = bits.load("b3_picture").astype(np.float32)
        lpts = labels.load("pts").astype(np.int64) & common.PTS_MASK
        vanished = np.zeros(0, np.int64)
        if "vanished_pts" in labels:
            vanished = labels.load("vanished_pts").astype(np.int64) & common.PTS_MASK
        lshape, _ = labels.info("d_mean")
        bshape, _ = bits.info("lost")
        if tuple(lshape[1:]) != tuple(bshape[1:]):
            raise ValueError(f"MB grid mismatch: bits {bshape[1:]} labels {lshape[1:]}")
        excluded = load_excluded(r.exclusion)
        segments = load_segments(r.schedule) if r.schedule is not None else []
        pattern_names = assign_patterns(pts, segments)
        gops = picture_gops(pts, coding, gop_map(r.clean_trim) if r.clean_trim is not None else None)

        use, lab_row, jc = join_pictures(pts, derived, displayed, eos, lpts, excluded)
        for k, v in jc.items():
            acc.count(k, v)
        dec = bits.load("decode_index").astype(np.int64) if "decode_index" in bits else np.arange(n)
        extra: dict[str, ScoreFile] = {}
        score_info: dict[str, Any] = {}
        for name, path in r.scores.items():
            sf, sc, smeta = load_score_file(path, score_keys[name], pts, dec, use, tuple(bshape[1:]))
            check_scores_join(f"{r.rec_id} r{r.k}: scores {name} ({path})", sc, int(use.sum()), allow_missing_scores)
            extra[name] = sf
            score_info[name] = {"path": str(path), "join": sc, "used": int(use.sum()), "meta": smeta}
            for k, v in sc.items():
                if k not in ("joined", "model_b") and v:
                    acc.count(f"scores_{name}_{k}", v)
        for name in acc.model_thresholds:
            if name in extra and extra[name].model is None:
                raise ValueError(f"{r.rec_id} r{r.k}: scores {name} has per-model thresholds but no model column")
        if acc.model_score is not None and acc.model_score in extra and extra[acc.model_score].model is None:
            raise ValueError(f"{r.rec_id} r{r.k}: model score {acc.model_score} has no model column")
        misref = bits.load("misref") if "misref" in bits else np.zeros((n, 2), bool)
        chain = reference_chains(coding, misref, displayed)
        acc.count("chain_pictures", int(np.count_nonzero(chain & use)))

        kinds = classify_vanished(vanished, excluded, pts, displayed)
        for _, kind in kinds:
            acc.count(f"vanished_{kind}")
        inside = [(p, kind) for p, kind in kinds if kind in VANISHED_KINDS]
        names = assign_patterns(np.asarray([p for p, _ in inside], dtype=np.int64), segments)
        for (_, kind), name in zip(inside, names):
            acc.vanished.append((r.rec_id, acc.pattern_id(str(name)), kind))

        block_ids = np.array([acc.block_id(r.rec_id, int(g)) for g in gops], dtype=np.int64)
        pattern_ids = np.array([acc.pattern_id(str(p)) for p in pattern_names], dtype=np.int64)
        d_mean = labels.load("d_mean")

        streams = {name: bits.chunks(name, chunk) for name in ("lost", "reach", *MB_SCORES.values())}
        start = 0
        while start < n:
            part = {name: next(it) for name, it in streams.items()}
            m = part["lost"].shape[0]
            sel = np.flatnonzero(use[start : start + m])
            if sel.size:
                gi = start + sel
                keys = np.stack([block_ids[gi], pattern_ids[gi]], axis=1)
                for a, b in _runs(keys):
                    rows = sel[a:b]
                    cls = chain[start + rows] * CLASS_CHAIN
                    if acc.model_score is not None and acc.model_score in extra:
                        cls = cls | (extra[acc.model_score].take_model(start + rows) == MODEL_B) * CLASS_B_RAN
                    thresholds = model_cuts(acc, extra, start + rows)
                    accumulate_run(
                        acc,
                        r.rec_id,
                        int(keys[a, 0]),
                        int(keys[a, 1]),
                        d_mean[lab_row[start + rows]],
                        part["lost"][rows],
                        part["reach"][rows],
                        {
                            **{s: part[arr][rows] for s, arr in MB_SCORES.items()},
                            **{s: sf.take(start + rows) for s, sf in extra.items()},
                        },
                        b3pic[start + rows],
                        cls,
                        thresholds,
                    )
            start += m
        info = {
            "rec_id": r.rec_id,
            "realisation": r.k,
            "bits": str(r.bits),
            "labels": str(r.labels),
            "schedule": str(r.schedule) if r.schedule else None,
            "exclusion": str(r.exclusion) if r.exclusion else None,
            "clean_trim": str(r.clean_trim) if r.clean_trim else None,
            "scores": score_info,
            "bits_meta": bits.meta(),
            "labels_meta": labels.meta(),
            "pictures": int(n),
            "counts": {k: v - before.get(k, 0) for k, v in acc.counts.items() if v - before.get(k, 0)},
            "seconds": round(time.monotonic() - t0, 2),
        }
    finally:
        bits.close()
        labels.close()
    return info


# --- results ------------------------------------------------------------------------


def _finite(v: float) -> float | None:
    """_finite maps NaN and infinities to None for JSON."""
    return None if v is None or not math.isfinite(v) else float(v)


def _clean(obj: Any) -> Any:
    """_clean replaces non-finite floats by None recursively."""
    if isinstance(obj, float):
        return _finite(obj)
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return _clean(obj.item())
    return obj


@dataclass(frozen=True)
class Group:
    """Group selects the samples one result block is computed over."""

    # name is the group key in the output.
    name: str
    # patterns are the pattern ids included (None: all).
    patterns: frozenset[int] | None
    # recs are the recordings included (None: all).
    recs: frozenset[str] | None
    # need are the CLASS_* bits every included picture and MB has (0: all).
    need: int = 0

    def has(self, pattern: int, rec: str, cls: int) -> bool:
        """has tells whether the samples of a (pattern, recording, class) belong to the group."""
        return ((self.patterns is None or pattern in self.patterns) and (self.recs is None or rec in self.recs)
                and cls & self.need == self.need)


# SUBSET_LOST gives the lost-flag values of each MB subset inside S.
SUBSET_LOST: dict[str, tuple[int, ...]] = {"lost": (1,), "propagated": (0,), "reach": (0, 1)}


def _cells_in(acc: Accumulator, g: Group) -> np.ndarray:
    """_cells_in returns, per cell id, whether the cell belongs to a group."""
    cb = np.asarray(acc.cell_block, dtype=np.int64)
    ok = np.ones(cb.size, dtype=bool)
    if g.patterns is not None:
        ok &= np.isin(np.asarray(acc.cell_pattern, dtype=np.int64), list(g.patterns))
    if g.recs is not None:
        ok &= np.isin(np.asarray(acc.block_rec, dtype=object)[cb], list(g.recs))
    if g.need:
        ok &= (np.asarray(acc.cell_class, dtype=np.int64) & g.need) == g.need
    return ok


def _fine_hist(acc: Accumulator, score: str, g: Group) -> np.ndarray:
    """_fine_hist sums the exact histograms of a score over a group: shape (F16_BINS, 2 lost, 2 y)."""
    h = np.zeros(F16_BINS * 4, dtype=np.int64)
    for (pattern, rec, cls), c in acc.fine[score].items():
        if g.has(pattern, rec, cls):
            h += c
    return h.reshape(F16_BINS, 2, 2)


def _coarse_entries(acc: Accumulator, score: str, cells: np.ndarray) -> np.ndarray:
    """_coarse_entries returns the coarse entries (cell, code, count) of a score in the given cells."""
    if not acc.coarse[score]:
        return np.zeros((3, 0), dtype=np.int64)
    e = np.concatenate(acc.coarse[score], axis=1)
    return e[:, cells[e[0]]].astype(np.int64)


def _block_hist(block: np.ndarray, bins: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """_block_hist returns a dense (blocks, used bins) histogram and the used bin values."""
    ub, bi = np.unique(block, return_inverse=True)
    vb, vi = np.unique(bins, return_inverse=True)
    h = np.bincount(bi * vb.size + vi, weights=weight, minlength=ub.size * vb.size)
    return h.reshape(ub.size, vb.size), vb


def _f16_values() -> np.ndarray:
    """_f16_values returns the score value of every fine bin."""
    return np.arange(F16_BINS, dtype=np.uint16).view(np.float16).astype(np.float64)


def _hist_ranking(
    h: np.ndarray,
    block: np.ndarray,
    cbin: np.ndarray,
    y: np.ndarray,
    cnt: np.ndarray,
    opts: argparse.Namespace,
    seed: int,
    curve_points: bool = True,
) -> dict[str, Any]:
    """_hist_ranking computes exact metrics and bootstrap CIs of one MB score over a sample.

    h is the exact (F16_BINS, 2 y) histogram; (block, cbin, y, cnt) are the
    coarse entries of the same sample for the bootstrap.
    """
    curve = metrics.curve_from_hist(h[:, 1], h[:, 0], _f16_values())
    stats = metrics.ranking_statistics(RECALL_POINTS)
    exact = metrics.evaluate(curve, stats)
    res: dict[str, Any] = {
        "mbs": int(h.sum()),
        "positives": int(h[:, 1].sum()),
        "blocks": int(np.unique(block).size),
        **exact,
        "best_f1_point": metrics.best_f1_point(curve),
    }
    if curve_points:
        res["pr_curve"] = metrics.pr_points(curve)
    if opts.bootstrap > 0 and curve.positives > 0:
        hp, _ = _block_hist(block, cbin, cnt * y)
        hn, _ = _block_hist(block, cbin, cnt * (1 - y))
        # The resamples use coarse bins; shift the percentiles by the binning
        # bias (exact - binned) so the CI is centred like the exact estimate.
        vals: dict[str, np.ndarray] = {}
        res["ci"] = metrics.bootstrap_hist(
            hp, hn, stats, opts.bootstrap, seed, opts.alpha, opts.max_bins, exact=exact, values_out=vals
        )
        res["bootstrap_bins"] = int(min(hp.shape[1], opts.max_bins))
        shift = {k: res["ci"][k].get("shift", 0.0) for k in DIFF_STATS}
        res[BOOT_KEY] = _Resamples(seed, np.unique(block), {k: vals[k] for k in DIFF_STATS}, shift)
    return res


def _ranking_result(
    fine: np.ndarray,
    coarse: np.ndarray,
    cell_block: np.ndarray,
    lost_values: tuple[int, ...],
    opts: argparse.Namespace,
    seed: int,
) -> dict[str, Any]:
    """_ranking_result computes exact metrics, PR points and bootstrap CIs of one score and subset.

    fine is the (F16_BINS, 2, 2) exact histogram, coarse the (cell, code,
    count) entries of the group.
    """
    h = fine[:, list(lost_values), :].sum(axis=1)
    e = coarse[:, np.isin((coarse[1] >> 1) & 1, lost_values)]
    return _hist_ranking(h, cell_block[e[0]], e[1] >> 2, e[1] & 1, e[2], opts, seed)


def _binary_result(
    block: np.ndarray, pred: np.ndarray, y: np.ndarray, cnt: np.ndarray, opts: argparse.Namespace, seed: int
) -> dict[str, Any]:
    """_binary_result returns precision/recall of a 0/1 score with bootstrap CIs."""
    ub, bi = np.unique(block, return_inverse=True)
    g = max(ub.size, 1)
    hp = np.bincount(bi * 2 + pred, weights=cnt * y, minlength=g * 2).reshape(g, 2)
    hn = np.bincount(bi * 2 + pred, weights=cnt * (1 - y), minlength=g * 2).reshape(g, 2)
    stats = metrics.binary_statistics()
    curve = metrics.curve_from_hist(hp.sum(axis=0), hn.sum(axis=0), drop_empty=False)
    res: dict[str, Any] = {
        "mbs": int(cnt.sum()),
        "positives": int((cnt * y).sum()),
        "predicted": int((cnt * pred).sum()),
        "blocks": int(ub.size),
        **metrics.evaluate(curve, stats),
    }
    if opts.bootstrap > 0 and cnt.sum() > 0:
        ci = metrics.bootstrap_hist(hp, hn, stats, opts.bootstrap, seed, opts.alpha, drop_empty=False)
        res["ci"] = {k: {"lo": v["lo"], "hi": v["hi"]} for k, v in ci.items()}
    return res


# DIFF_STATS are the ranking statistics reported as paired differences
# between an extra score and each DIFF_BASES baseline.
DIFF_STATS = ("ap", "roc_auc")
# DIFF_BASES are the baselines extra scores are compared with.
DIFF_BASES = ("B2", "B3")
# BOOT_KEY holds a result's bootstrap resamples until the differences are taken.
BOOT_KEY = "_resamples"


@dataclass
class _Resamples:
    """_Resamples keeps one score's bootstrap values for paired differences."""

    # seed is the bootstrap seed; blocks the sorted block ids resampled.
    seed: int
    blocks: np.ndarray
    # values are the per-resample values of each DIFF_STATS statistic.
    values: dict[str, np.ndarray]
    # shift is the binning-bias shift of each statistic (0 for exact resamples).
    shift: dict[str, float]


def paired_differences(
    results: dict[str, dict[str, Any]], extra: list[str], alpha: float, pairs: Iterable[tuple[str, str]] = ()
) -> None:
    """paired_differences adds "diff" to the result of every extra score and drops the kept resamples.

    results maps score names to results of one subset, share bin or target.
    For each DIFF_BASES baseline present, and each base of a (name, base)
    pair of the score (another extra score), "diff" holds per DIFF_STATS
    statistic the point difference (extra - baseline) and, when both were
    resampled with the same seed and blocks (the same draws), the percentile
    interval of the per-resample differences, shifted by the difference of
    the binning shifts.
    """
    pairs = list(pairs)
    for name in extra:
        ra = results.get(name)
        if ra is None:
            continue
        diff: dict[str, Any] = {}
        for base in [*DIFF_BASES, *(b for a, b in pairs if a == name)]:
            rb = results.get(base)
            if rb is None:
                continue
            boot_a, boot_b = ra.get(BOOT_KEY), rb.get(BOOT_KEY)
            paired = (
                boot_a is not None
                and boot_b is not None
                and boot_a.seed == boot_b.seed
                and np.array_equal(boot_a.blocks, boot_b.blocks)
            )
            d: dict[str, Any] = {}
            for stat in DIFF_STATS:
                e: dict[str, Any] = {"diff": float(ra[stat]) - float(rb[stat])}
                if paired:
                    lo, hi = metrics.percentile_ci(boot_a.values[stat] - boot_b.values[stat], alpha)
                    sh = boot_a.shift.get(stat, 0.0) - boot_b.shift.get(stat, 0.0)
                    e["lo"], e["hi"] = lo + sh, hi + sh
                d[stat] = e
            diff[base] = d
        ra["diff"] = diff
    for r in results.values():
        r.pop(BOOT_KEY, None)


# Bootstrap seed offsets (added to --seed). Every score of one MB subset, one
# share bin or one picture target uses the same seed, so the resamples are
# paired across scores (and an extra score equal to a baseline reproduces its
# CI exactly).
SEED_SUBSET = 1  # + subset index
SEED_B1 = 10  # + subset index; all_mbs follows the subsets
SEED_STRATA = 20  # + share bin
SEED_PICTURE = 1000  # + 10 * target index


def mb_results(acc: Accumulator, g: Group, opts: argparse.Namespace) -> dict[str, Any]:
    """mb_results computes the MB-level metrics of one group."""
    cells = _cells_in(acc, g)
    cell_block = np.asarray(acc.cell_block, dtype=np.int64)
    out: dict[str, Any] = {}
    for score in acc.mb_scores:
        fine = _fine_hist(acc, score, g)
        coarse = _coarse_entries(acc, score, cells)
        for i, (subset, lv) in enumerate(SUBSET_LOST.items()):
            seed = opts.seed + SEED_SUBSET + i
            out.setdefault(score, {})[subset] = _ranking_result(fine, coarse, cell_block, lv, opts, seed)
    for subset in SUBSET_LOST:
        paired_differences({score: out[score][subset] for score in acc.mb_scores}, list(acc.extra), opts.alpha,
                           acc.pairs)
    # Every extra score at its operating threshold (per picture: of the model that ran).
    for name in acc.extra:
        x = np.concatenate(acc.op[name], axis=1) if acc.op[name] else np.zeros((3, 0), np.int64)
        x = x[:, cells[x[0]]]
        for i, (subset, lv) in enumerate(SUBSET_LOST.items()):
            xs = x[:, np.isin(x[1] >> 2, lv)]
            seed = opts.seed + SEED_B1 + i
            out[name][subset]["at_threshold"] = _binary_result(cell_block[xs[0]], xs[1] & 1, (xs[1] >> 1) & 1, xs[2],
                                                               opts, seed)
    # B1 inside S: precision only (recall is 1 by construction). Any score's
    # entries cover S, so per-block counts come from those of B2.
    e = _coarse_entries(acc, "B2", cells)
    b1: dict[str, Any] = {}
    for i, (subset, lv) in enumerate(SUBSET_LOST.items()):
        x = e[:, np.isin((e[1] >> 1) & 1, lv)]
        seed = opts.seed + SEED_B1 + i
        b1[subset] = _binary_result(cell_block[x[0]], np.ones(x.shape[1], np.int64), x[1] & 1, x[2], opts, seed)
    x = np.concatenate(acc.b1all, axis=1) if acc.b1all else np.zeros((4, 0), np.int64)
    x = x[:, cells[x[0]]]
    seed = opts.seed + SEED_B1 + len(SUBSET_LOST)
    b1["all_mbs"] = _binary_result(cell_block[x[0]], x[1], x[2], x[3], opts, seed)
    out["B1"] = b1
    return out


def stratified_results(acc: Accumulator, g: Group, opts: argparse.Namespace) -> list[dict[str, Any]]:
    """stratified_results computes the MB metrics inside S per positive-share bin of the pictures.

    Returns one entry per SHARE_EDGES bin: its label, the pictures with S,
    the MBs and positives in S (positives / MBs is the precision of B1) and
    the ranking metrics of every MB score (without PR curves).
    """
    cells = _cells_in(acc, g)
    cell_block = np.asarray(acc.cell_block, dtype=np.int64)
    sp = np.concatenate(acc.strata_pictures, axis=1) if acc.strata_pictures else np.zeros((3, 0), np.int64)
    sp = sp[:, cells[sp[0]]]
    out = []
    for b in range(SHARE_BINS):
        out.append(
            {
                "bin": share_label(b),
                "lo": SHARE_EDGES[b],
                "hi": SHARE_EDGES[b + 1],
                "pictures": int(sp[2][sp[1] == b].sum()),
                "scores": {},
            }
        )
    for score in acc.mb_scores:
        h = np.zeros(F16_BINS * 2 * SHARE_BINS, dtype=np.int64)
        for (pattern, rec, cls), c in acc.strata_fine[score].items():
            if g.has(pattern, rec, cls):
                h += c
        h = h.reshape(F16_BINS, 2, SHARE_BINS)
        e = np.concatenate(acc.strata_coarse[score], axis=1) if acc.strata_coarse[score] else np.zeros((3, 0), np.int32)
        e = e[:, cells[e[0]]].astype(np.int64)
        sb = e[1] % SHARE_BINS
        rest = e[1] // SHARE_BINS
        for b in range(SHARE_BINS):
            sel = sb == b
            r = _hist_ranking(
                h[:, :, b],
                cell_block[e[0][sel]],
                rest[sel] >> 1,
                rest[sel] & 1,
                e[2][sel],
                opts,
                opts.seed + SEED_STRATA + b,
                curve_points=False,
            )
            out[b]["mbs"] = r["mbs"]
            out[b]["positives"] = r["positives"]
            out[b]["positive_rate"] = r["positives"] / r["mbs"] if r["mbs"] else float("nan")
            out[b]["scores"][score] = r
    for b in range(SHARE_BINS):
        paired_differences(out[b]["scores"], list(acc.extra), opts.alpha, acc.pairs)
    return out


def picture_results(acc: Accumulator, g: Group, opts: argparse.Namespace) -> dict[str, Any]:
    """picture_results computes the picture-level metrics of one group.

    The top-level entry of each picture score holds the "broken" target
    (>= k positive MBs, with PR points); "targets" holds every target
    (broken and the positive-share ones) without PR points.
    """
    names = acc.picture_scores
    pic = np.concatenate(acc.pictures, axis=0) if acc.pictures else np.zeros((0, PIC_SCORES + len(names)))
    block_rec = np.asarray(acc.block_rec, dtype=object)
    ok = np.ones(pic.shape[0], dtype=bool)
    blocks = pic[:, PIC_BLOCK].astype(np.int64)
    if g.patterns is not None:
        ok &= np.isin(pic[:, PIC_PATTERN].astype(np.int64), list(g.patterns))
    if g.recs is not None:
        ok &= np.isin(block_rec[blocks], list(g.recs))
    if g.need:
        ok &= (pic[:, PIC_CLASS].astype(np.int64) & g.need) == g.need
    pic = pic[ok]
    has_reach = pic[:, PIC_REACH] > 0
    targets = picture_targets(pic, acc.k)
    broken = targets[target_keys(acc.k)[0]]
    vanished = {kind: 0 for kind in VANISHED_KINDS}
    for rec, p, kind in acc.vanished:
        # Vanished pictures have no class: they count in the groups without a class condition only.
        if not g.need and g.has(p, rec, 0):
            vanished[kind] += 1
    res: dict[str, Any] = {
        "pictures": int(pic.shape[0]),
        "pictures_with_reach": int(has_reach.sum()),
        "broken": int(broken.sum()),
        "broken_without_reach": int((broken & ~has_reach).sum()),
        # vanished: pictures inside the damaged stream that the decoder did
        # not output (outside_stream and excluded ones are not included).
        "vanished": sum(vanished.values()),
        "vanished_by_kind": vanished,
        "k": acc.k,
        "scores": names,
        "targets": {},
    }
    sel = pic[has_reach]
    stats = metrics.ranking_statistics(RECALL_POINTS)
    curves: dict[str, Any] = {}
    for ti, (tname, flag) in enumerate(targets.items()):
        yb = flag[has_reach]
        tres: dict[str, Any] = {
            "positives": int(yb.sum()),
            "positives_without_reach": int((flag & ~has_reach).sum()),
            "scores": {},
        }
        for i, name in enumerate(names):
            s = sel[:, PIC_SCORES + i]
            curve = metrics.curve_from_samples(yb, s)
            r: dict[str, Any] = {**metrics.evaluate(curve, stats), "best_f1_point": metrics.best_f1_point(curve)}
            if opts.bootstrap > 0 and yb.any():
                seed = opts.seed + SEED_PICTURE + 10 * ti
                block = sel[:, PIC_BLOCK].astype(np.int64)
                vals: dict[str, np.ndarray] = {}
                r["ci"] = metrics.bootstrap_samples(block, yb, s, stats, opts.bootstrap, seed, opts.alpha, values_out=vals)
                r[BOOT_KEY] = _Resamples(seed, np.unique(block), {k: vals[k] for k in DIFF_STATS}, {})
            tres["scores"][name] = r
            if ti == 0:
                curves[name] = metrics.pr_points(curve)
        # Paired differences for the extra scores' picture scores (<name> and <name>_count).
        extra_pic = [n for n in names if n not in PICTURE_SCORES]
        pairs = [*acc.pairs, *((f"{a}_count", f"{b}_count") for a, b in acc.pairs)]
        paired_differences(tres["scores"], extra_pic, opts.alpha, pairs)
        if ti == 0:
            for name in names:
                res[name] = {**tres["scores"][name], "pr_curve": curves[name]}
        res["targets"][tname] = tres
    return res


def subset_groups(acc: Accumulator) -> list[Group]:
    """subset_groups returns the subset groups (all recordings) that acc can have samples of."""
    out = [Group("subset:chain", None, None, CLASS_CHAIN), Group("subset:no_lost", None, None, CLASS_NO_LOST)]
    if acc.confident_ref is not None:
        out.append(Group(f"subset:{acc.confident_ref}_confident_error", None, None, CLASS_CONFIDENT))
    if acc.model_score is not None:
        out.append(Group("subset:b_ran", None, None, CLASS_B_RAN))
    return out


def groups(acc: Accumulator, primary: str | None) -> list[Group]:
    """groups returns the result groups: all, each pattern, the primary recording and the subsets."""
    out = [Group("all", None, None)]
    for name, pid in sorted(acc.patterns.items()):
        out.append(Group(f"pattern:{name}", frozenset([pid]), None))
    if primary is not None and primary in set(acc.block_rec):
        out.append(Group(f"primary:{primary}", None, frozenset([primary])))
        if "srcts" in acc.patterns:
            srcts = frozenset([acc.patterns["srcts"]])
            out.append(Group(f"primary:{primary}:pattern:srcts", srcts, frozenset([primary])))
    return out + subset_groups(acc)


# --- markdown ---------------------------------------------------------------------


def _fmt(v: float | None, ci: dict[str, float] | None = None) -> str:
    """_fmt formats a value with an optional CI; "*" marks a CI that excludes the value."""
    if v is None or not math.isfinite(v):
        return "n/a"
    s = f"{v:.3f}"
    lo, hi = (ci or {}).get("lo"), (ci or {}).get("hi")
    if lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi):
        s += f" [{lo:.3f}, {hi:.3f}]"
        if not lo - 1e-12 <= v <= hi + 1e-12:
            s += " *"
    return s


def _cells(r: dict[str, Any], keys: list[str]) -> list[str]:
    """_cells formats the given metrics of a result with their CIs."""
    ci = r.get("ci", {})
    return [_fmt(r[k], ci.get(k)) for k in keys]


def _row(cells: list[Any]) -> str:
    """_row renders one markdown table row."""
    return "| " + " | ".join(str(c) for c in cells) + " |"


def markdown(doc: dict[str, Any]) -> str:
    """markdown renders the result document as tables."""
    m = doc["meta"]
    mb_scores = m.get("mb_scores", list(MB_SCORES))
    extra = m.get("extra_scores", {})
    lines = [
        f"# {'Scores and baselines' if extra else 'Baselines'}, fold {m['fold']}",
        "",
        f"Threshold t = {m['threshold']} (y = d_mean > t); picture broken := >= {m['k']} MBs with y = 1; "
        f"95% CIs: GOP block bootstrap, {m['bootstrap']} resamples. MB-level ranking CIs are resampled on "
        "coarse score bins and shifted by the binning bias (exact - binned); \"*\" marks a CI that "
        "does not contain its point estimate.",
        f"Test recordings: {', '.join(m['test_recordings'])}; primary: {m.get('primary') or 'none'}.",
        "Bootstrap resamples are paired across scores (same draws for every score of a subset, share bin "
        "or picture target). Picture scores: B1 = reach share, B2 = mean frac, B3 = b3_picture.",
    ]
    if extra:
        lines += ["", "Extra scores (MB map joined by PTS and decode index; <name> = mean p over all MBs, "
                  "<name>_count = share of MBs with p > threshold; used pictures not joined are read as 0, "
                  "which is only possible with --allow-missing-scores):",
                  ""]
        for name, e in extra.items():
            used, joined = e.get("used"), e.get("joined")
            cover = ""
            if used is not None and joined is not None:
                # Rounded down, so only a complete join shows 100.00%.
                pct = math.floor(10000 * joined / max(used, 1)) / 100
                cover = f"; joined {joined} of {used} used pictures ({pct:.2f}%)"
                if joined < used:
                    cover += " **INCOMPLETE: the rest are read as 0**"
            shown = f"threshold {e['threshold']:g}"
            if e.get("threshold_b") is not None:
                shown = f"threshold A {e['threshold']:g}, B {e['threshold_b']:g}; model B ran on {e.get('model_b_pictures', 0)}"
            lines.append(f"- {name}: `{e['pattern']}` key {e['key']}, {shown} ({e['threshold_source']}){cover}")
        sub = m.get("subsets") or {}
        lines += ["", "Subsets: subset:chain = pictures in wrong-reference chains (a whole anchor lost); "
                  "subset:no_lost = pictures without lost MBs"
                  + (f"; subset:{sub['confident_ref']}_confident_error = MBs where {sub['confident_ref']} is "
                     f"confidently wrong (p <= {sub['confident'][0]:g} on y = 1 or p >= {sub['confident'][1]:g} "
                     "on y = 0), pictures with such an MB" if sub.get("confident_ref") else "")
                  + (f"; subset:b_ran = pictures where model B ran ({sub['model_score']})"
                     if sub.get("model_score") else "") + "."]
        if m.get("diff_pairs"):
            lines.append("Paired differences: " + ", ".join(f"{a} - {b}" for a, b in m["diff_pairs"]) + ".")
    lines += [
        "",
        "## Counts",
        "",
        "The reasons are not a partition: a picture can be counted under several "
        "(vanished_not_displayed pictures are also under not_displayed, vanished_but_displayed ones "
        "under unlabelled or another join reason, not_displayed_but_labelled is a subset of not_displayed). "
        "vanished_outside_stream are clean frames before or after the trimmed damaged stream.",
        "",
        "| reason | pictures |",
        "|---|---|",
    ]
    for k, v in sorted(m["counts"].items()):
        lines.append(_row([k, v]))
    ranking = ["ap", *(f"precision_at_recall_{round(rc * 100)}" for rc in RECALL_POINTS), "best_f1", "roc_auc"]
    recall_heads = [f"P@R{rc:g}" for rc in RECALL_POINTS]
    for gname, g in doc["groups"].items():
        lines += ["", f"## {gname}", "", "### MB level (inside S = reach)", ""]
        lines.append(_row(["score", "subset", "MBs", "pos", "GOPs", "AP", *recall_heads, "best F1", "ROC-AUC"]))
        lines.append(_row(["---"] * (8 + len(RECALL_POINTS))))
        for score in mb_scores:
            for subset in SUBSETS:
                r = g["mb"][score][subset]
                lines.append(_row([score, subset, r["mbs"], r["positives"], r["blocks"], *_cells(r, ranking)]))
        lines += ["", _row(["B1 (reach)", "MBs", "pos", "predicted", "precision", "recall"]), _row(["---"] * 6)]
        for subset, r in g["mb"]["B1"].items():
            lines.append(_row([subset, r["mbs"], r["positives"], r["predicted"], *_cells(r, ["precision", "recall"])]))
        p = g["picture"]
        lines += [
            "",
            f"### Picture level ({p['pictures_with_reach']} of {p['pictures']} pictures with reach; "
            f"{p['broken']} broken, {p['broken_without_reach']} broken without reach; {p['vanished']} vanished: "
            + ", ".join(f"{v} {k}" for k, v in p["vanished_by_kind"].items())
            + ")",
            "",
            _row(["score", "AP", *recall_heads, "best F1", "ROC-AUC"]),
            _row(["---"] * (4 + len(RECALL_POINTS))),
        ]
        for name in p.get("scores", PICTURE_SCORES):
            lines.append(_row([name, *_cells(p[name], ranking)]))
        if "targets" in p:
            lines += [
                "",
                "#### Picture targets (pictures with reach; share = positive MBs / all MBs of the picture)",
                "",
                _row(["target", "pos", "score", "AP", "best F1", "ROC-AUC"]),
                _row(["---"] * 6),
            ]
            for tname, t in p["targets"].items():
                for name, r in t["scores"].items():
                    lines.append(_row([tname, t["positives"], name, *_cells(r, ["ap", "best_f1", "roc_auc"])]))
        if "stratified" in g:
            st = g["stratified"]
            lines += [
                "",
                "### MB level inside S by the picture's positive share (AP; pos rate = precision of B1)",
                "",
                _row(["share", "pictures", "MBs", "pos rate", *mb_scores]),
                _row(["---"] * (4 + len(mb_scores))),
            ]
            for b in st:
                cells = [_cells(b["scores"][s], ["ap"])[0] if s in b["scores"] else "n/a" for s in mb_scores]
                lines.append(_row([b["bin"], b["pictures"], b.get("mbs", 0), _fmt(b.get("positive_rate")), *cells]))
        if extra:
            lines += _op_lines(g, list(extra))
            lines += _diff_lines(g, list(extra))
    return "\n".join(lines) + "\n"


def _op_lines(g: dict[str, Any], extra: list[str]) -> list[str]:
    """_op_lines renders the extra scores at their operating thresholds."""
    lines = ["", "### Extra scores at their operating threshold (inside S)", "",
             _row(["score", "subset", "MBs", "pos", "predicted", "precision", "recall"]), _row(["---"] * 7)]
    for name in extra:
        for subset in SUBSETS:
            r = g["mb"].get(name, {}).get(subset, {}).get("at_threshold")
            if r is not None:
                lines.append(_row([name, subset, r["mbs"], r["positives"], r["predicted"],
                                   *_cells(r, ["precision", "recall"])]))
    return lines


def _fmt_diff(e: dict[str, Any] | None) -> str:
    """_fmt_diff formats a paired difference with its CI; "*" marks a CI that excludes 0."""
    if e is None or e.get("diff") is None or not math.isfinite(e["diff"]):
        return "n/a"
    s = f"{e['diff']:+.3f}"
    lo, hi = e.get("lo"), e.get("hi")
    if lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi):
        s += f" [{lo:+.3f}, {hi:+.3f}]"
        if lo > 0 or hi < 0:
            s += " *"
    return s


def _diff_lines(g: dict[str, Any], extra: list[str]) -> list[str]:
    """_diff_lines renders the paired differences of the extra scores against the baselines and paired scores."""
    lines = [
        "",
        "### Paired differences (extra score - baseline or paired score; 95% CI of the per-resample differences, "
        "\"*\" marks a CI that excludes 0)",
        "",
        _row(["score", "vs", "level", *(f"d {st}" for st in DIFF_STATS)]),
        _row(["---"] * (3 + len(DIFF_STATS))),
    ]

    def add(name: str, level: str, r: dict[str, Any] | None) -> None:
        for base, d in ((r or {}).get("diff") or {}).items():
            lines.append(_row([name, base, level, *(_fmt_diff(d.get(st)) for st in DIFF_STATS)]))

    for name in extra:
        for subset in SUBSETS:
            add(name, f"MB {subset}", g["mb"].get(name, {}).get(subset))
        for tname, t in g["picture"].get("targets", {}).items():
            for pname in (name, f"{name}_count"):
                add(pname, f"picture {tname}", t["scores"].get(pname))
        for b in g.get("stratified", []):
            add(name, f"MB in share {b['bin']}", b["scores"].get(name))
    return lines


# --- driver -----------------------------------------------------------------------


def fold_recordings(fold: str) -> tuple[list[str], str | None]:
    """fold_recordings returns the test rec_ids of a fold and its primary recording."""
    recs = [r.rec_id for r in registry.fold_test(fold)]
    return recs, registry.primary(fold)


def find_realisations(
    rec_ids: list[str], ks: list[int] | None, data: Path, allow_missing: bool
) -> list[Realisation]:
    """find_realisations lists the realisations with bits and labels present."""
    out: list[Realisation] = []
    for rec in rec_ids:
        wd = common.work_dir(rec, data)
        dirs = sorted(wd.glob("r[0-9]*")) if ks is None else [common.realisation_dir(rec, k, data) for k in ks]
        present = []
        for d in dirs:
            if (d / "bits.npz").exists() and (d / "labels.npz").exists():
                present.append(d)
            else:
                log.warning("%s: bits.npz or labels.npz missing; skipped", d)
        if not present:
            log.warning("%s: no realisation with bits.npz and labels.npz; recording skipped", rec)
            continue
        excl = wd / "exclusion.npz"
        ctrim = wd / "clean_trim.npz"
        if not excl.exists():
            if not allow_missing:
                raise FileNotFoundError(f"{excl} missing (use --allow-missing-exclusion to evaluate without it)")
            log.warning("%s: no exclusion.npz; clean-stream losses are not masked", rec)
        if not ctrim.exists():
            log.warning("%s: no clean_trim.npz; GOP blocks come from each damaged stream", rec)
        for d in present:
            sched = d / "schedule.json"
            if not sched.exists():
                log.warning("%s: no schedule.json; its pictures count as pattern %s", d, UNSCHEDULED)
            out.append(
                Realisation(
                    rec,
                    int(d.name[1:]),
                    d / "bits.npz",
                    d / "labels.npz",
                    sched if sched.exists() else None,
                    excl if excl.exists() else None,
                    ctrim if ctrim.exists() else None,
                )
            )
    return out


# META_THRESHOLD_KEYS are the npz meta keys that give a model's operating threshold on p.
META_THRESHOLD_KEYS = ("threshold", "operating_threshold")


def meta_threshold(meta: dict[str, Any]) -> float | None:
    """meta_threshold returns the operating threshold of a scores npz meta, or None."""
    for key in META_THRESHOLD_KEYS:
        v = meta.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            return float(v)
    return None


def npz_meta_threshold(path: Path) -> float | None:
    """npz_meta_threshold returns the operating threshold in an npz's meta, or None."""
    r = NpzReader(path)
    try:
        return meta_threshold(r.meta())
    finally:
        r.close()


def resolve_count_threshold(spec: ScoreSpec, paths: list[Path]) -> tuple[float, str]:
    """resolve_count_threshold returns the p threshold of <name>_count and where it came from.

    Without @threshold every scores file must carry the same meta threshold
    (the fold model's operating point); files that disagree, or carry one
    only in part, are an error. Without any, DEFAULT_COUNT_THRESHOLD is used
    with a warning.
    """
    if spec.threshold is not None:
        return spec.threshold, "spec"
    found = {str(p): npz_meta_threshold(p) for p in paths}
    values = {v for v in found.values() if v is not None}
    if len(values) > 1 or (values and None in found.values()):
        raise SystemExit(f"scores {spec.name}: the npz meta thresholds disagree: {found}; give @threshold")
    if values:
        return values.pop(), "npz meta threshold"
    log.warning("scores %s: no npz meta threshold; %s_count uses %g", spec.name, spec.name, DEFAULT_COUNT_THRESHOLD)
    return DEFAULT_COUNT_THRESHOLD, "default (no npz meta threshold)"


# META_THRESHOLD_B is the npz meta key of model B's operating threshold (m2vcrun with frames).
META_THRESHOLD_B = "threshold_b"


def model_meta_thresholds(meta: dict[str, Any]) -> dict[int, float] | None:
    """model_meta_thresholds returns the per-model thresholds of a scores npz meta (model value: threshold), or None.

    An npz of m2vcrun with frames gives model A's threshold (threshold) and
    model B's (threshold_b); one without frames has none.
    """
    a, b = meta_threshold(meta), meta.get(META_THRESHOLD_B)
    if a is None or not isinstance(b, (int, float)) or isinstance(b, bool) or not math.isfinite(b):
        return None
    return {0: a, MODEL_B: float(b)}


def resolve_model_thresholds(spec: ScoreSpec, paths: list[Path]) -> dict[int, float] | None:
    """resolve_model_thresholds returns the per-model thresholds of an extra score, or None.

    None when @threshold fixes the threshold, or when no scores file has
    per-model thresholds. Files that disagree, or have them only in part,
    are an error.
    """
    if spec.threshold is not None:
        return None
    found = {}
    for p in paths:
        r = NpzReader(p)
        try:
            found[str(p)] = model_meta_thresholds(r.meta())
        finally:
            r.close()
    values = {tuple(sorted(v.items())) for v in found.values() if v is not None}
    if len(values) > 1 or (values and None in found.values()):
        raise SystemExit(f"scores {spec.name}: the npz meta per-model thresholds disagree: {found}; give @threshold")
    return dict(values.pop()) if values else None


def parse_pair(text: str) -> tuple[str, str]:
    """parse_pair parses "NAME:BASE" of --diff."""
    a, sep, b = text.partition(":")
    if not sep or not a or not b or a == b:
        raise argparse.ArgumentTypeError(f"bad pair {text!r}: want NAME:BASE of two extra scores")
    return a, b


def parse_bounds(text: str) -> tuple[float, float]:
    """parse_bounds parses "LO:HI" of --confident (0 <= LO < HI <= 1)."""
    try:
        lo, hi = (float(v) for v in text.split(":"))
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"bad bounds {text!r}: want LO:HI") from e
    if not 0 <= lo < hi <= 1:
        raise argparse.ArgumentTypeError(f"bad bounds {text!r}: want 0 <= LO < HI <= 1")
    return lo, hi


def run(opts: argparse.Namespace) -> dict[str, Any]:
    """run evaluates one fold and writes the JSON and markdown outputs."""
    data = opts.data.expanduser() if opts.data else common.data_dir()
    if opts.recs:
        recs, primary = list(opts.recs), opts.primary
    else:
        recs, primary = fold_recordings(opts.fold)
        primary = opts.primary or primary
    reals = find_realisations(recs, opts.realisations, data, opts.allow_missing_exclusion)
    if not reals:
        raise SystemExit("no realisation with bits.npz and labels.npz found")
    specs: list[ScoreSpec] = list(opts.scores or [])
    if len({s.name for s in specs}) != len(specs):
        raise SystemExit("duplicate --scores name")
    for r in reals:
        for spec in specs:
            path = spec.path(r.rec_id, r.k, data)
            if not path.exists():
                raise SystemExit(f"scores {spec.name}: {path} missing")
            r.scores[spec.name] = path
    names = {s.name for s in specs}
    for a, b in opts.diff:
        if a not in names or b not in names:
            raise SystemExit(f"--diff {a}:{b}: both must be --scores names")
    if opts.confident_ref is not None and opts.confident_ref not in names:
        raise SystemExit(f"--confident-ref {opts.confident_ref}: not a --scores name")
    if opts.model_score is not None and opts.model_score not in names:
        raise SystemExit(f"--model-score {opts.model_score}: not a --scores name")
    extra_meta = {}
    by_model: dict[str, dict[int, float]] = {}
    for spec in specs:
        paths = [r.scores[spec.name] for r in reals]
        threshold, source = resolve_count_threshold(spec, paths)
        extra_meta[spec.name] = {"pattern": spec.pattern, "key": spec.key, "threshold": threshold, "threshold_source": source}
        mt = resolve_model_thresholds(spec, paths)
        if mt is not None:
            by_model[spec.name] = mt
            extra_meta[spec.name]["threshold"] = mt[0]
            extra_meta[spec.name]["threshold_b"] = mt[MODEL_B]
            extra_meta[spec.name]["threshold_source"] = "npz meta per-model thresholds (threshold, threshold_b)"
    model_score = opts.model_score or next(iter(by_model), None)
    acc = Accumulator(
        opts.threshold,
        opts.k,
        extra={n: e["threshold"] for n, e in extra_meta.items()},
        pairs=list(opts.diff),
        confident_ref=opts.confident_ref,
        confident=opts.confident,
        model_thresholds=by_model,
        model_score=model_score,
    )
    keys = {s.name: s.key for s in specs}
    inputs = []
    for r in reals:
        log.info("accumulating %s r%d", r.rec_id, r.k)
        inputs.append(accumulate_realisation(acc, r, opts.chunk, keys, opts.allow_missing_scores))
    for name, e in extra_meta.items():
        e["used"] = sum(i["scores"][name]["used"] for i in inputs)
        e["joined"] = sum(i["scores"][name]["join"]["joined"] for i in inputs)
        e["model_b_pictures"] = sum(i["scores"][name]["join"].get("model_b", 0) for i in inputs)
    for name, n in acc.negative.items():
        if n:
            acc.count(f"negative_{name}_clipped_mbs", n)
    t0 = time.monotonic()
    res: dict[str, Any] = {}
    for g in groups(acc, primary):
        log.info("metrics for %s", g.name)
        res[g.name] = {
            "mb": mb_results(acc, g, opts),
            "picture": picture_results(acc, g, opts),
            "stratified": stratified_results(acc, g, opts),
        }
    doc = {
        "meta": {
            "fold": opts.fold,
            "test_recordings": recs,
            "primary": primary,
            "threshold": opts.threshold,
            "k": opts.k,
            "bootstrap": opts.bootstrap,
            "bootstrap_unit": "GOP (I-picture-delimited, decode order of the clean trim; all realisations together)",
            "alpha": opts.alpha,
            "seed": opts.seed,
            "max_bins": opts.max_bins,
            "patterns": sorted(acc.patterns),
            "mb_scores": acc.mb_scores,
            "picture_scores": acc.picture_scores,
            "picture_targets": target_keys(acc.k),
            "share_edges": list(SHARE_EDGES),
            "extra_scores": extra_meta,
            "diff_pairs": [list(x) for x in acc.pairs],
            "subsets": {
                "chain": "pictures in wrong-reference chains (reference_chains on bits misref)",
                "no_lost": "pictures without lost MBs",
                "confident_ref": acc.confident_ref,
                "confident": list(acc.confident),
                "model_score": acc.model_score,
            },
            "blocks_used": int(np.unique(np.concatenate(acc.pictures)[:, PIC_BLOCK]).size) if acc.pictures else 0,
            "counts": acc.counts,
            "m2vconceal": common.git_info(common.REPO),
            "inputs": inputs,
            "metrics_seconds": round(time.monotonic() - t0, 2),
        },
        "groups": res,
    }
    doc = _clean(doc)
    out_dir = (opts.out_dir.expanduser() if opts.out_dir else data / "eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = opts.stem or (("scores" if specs else "baselines") + f"_{opts.fold}" + (f"_{opts.tag}" if opts.tag else ""))
    (out_dir / f"{stem}.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    (out_dir / f"{stem}.md").write_text(markdown(doc))
    log.info("wrote %s/%s.{json,md}", out_dir, stem)
    return doc


def selftest() -> None:
    """selftest checks the vanished classification and the CI formatting on synthetic data."""
    t = 3003
    for base in (0, (1 << common.PTS_BITS) - 5 * t):
        pts = np.array([(base + i * t) & common.PTS_MASK for i in (0, 2, 1, 3, 5, 4, 6)], dtype=np.int64)
        displayed = np.array([True, True, False, True, True, True, True])
        # Decode order above; PTS 7 is missing (lost); 1 is not displayed;
        # 3 is displayed but vanished; -2 and 9 lie outside; 5 is excluded.
        van = np.array([(base + i * t) & common.PTS_MASK for i in (-2, 1, 3, 5, 9)], dtype=np.int64)
        van = np.r_[van, (base + 7 * t) & common.PTS_MASK]
        pts = np.r_[pts, (base + 8 * t) & common.PTS_MASK]
        displayed = np.r_[displayed, True]
        got = [k for _, k in classify_vanished(van, {int(van[3])}, pts, displayed)]
        want = ["outside_stream", "not_displayed", "but_displayed", "excluded", "outside_stream", "not_in_bits"]
        assert got == want, (base, got)
    assert classify_vanished(np.array([5]), set(), np.zeros(0, np.int64), np.zeros(0, bool)) == [(5, "outside_stream")]
    assert _fmt(0.5, {"lo": 0.4, "hi": 0.6}) == "0.500 [0.400, 0.600]"
    assert _fmt(0.5, {"lo": 0.51, "hi": 0.6}).endswith(" *")
    assert _fmt(float("nan"), None) == "n/a"
    _selftest_scores()
    _selftest_subsets()
    print("evaluate selftest: passed")


def _tp_fp(c: metrics.Curve) -> tuple[np.ndarray, np.ndarray]:
    """_tp_fp returns the cumulative counts of a curve."""
    return c.tp, c.fp


def _selftest_scores() -> None:
    """_selftest_scores checks score specs, the scores join, the targets and an extra score equal to B2."""
    sp = parse_score_spec("A=/d/{rec}/r{k}/pred.npz:visible@0.25")
    assert (sp.name, sp.pattern, sp.key, sp.threshold) == ("A", "/d/{rec}/r{k}/pred.npz", "visible", 0.25)
    sp = parse_score_spec("A2={data}/x.npz")
    assert (sp.pattern, sp.key, sp.threshold) == ("{data}/x.npz", DEFAULT_SCORE_KEY, None)
    assert sp.path("r", 1, Path("/data")) == Path("/data/x.npz")
    assert parse_score_spec("A=x.npz:p").key == "p"
    # A format spec inside braces is part of the pattern, not a key or threshold.
    sp = parse_score_spec("A={data}/r{k:02d}/pred_{rec}.npz")
    assert (sp.pattern, sp.key, sp.threshold) == ("{data}/r{k:02d}/pred_{rec}.npz", DEFAULT_SCORE_KEY, None), sp
    sp = parse_score_spec("A=/d/{k:02d}.npz:p@0.5")
    assert (sp.pattern, sp.key, sp.threshold) == ("/d/{k:02d}.npz", "p", 0.5), sp
    assert sp.path("r", 3, Path("/x")) == Path("/d/03.npz")
    for bad in ("A", "=x", "B2=x.npz", "A_count=x.npz", "A=x.npz@z"):
        try:
            parse_score_spec(bad)
        except argparse.ArgumentTypeError:
            continue
        raise AssertionError(f"accepted {bad!r}")
    # Join: PTS 30 is duplicated (resolved by decode index), 40 missing, 50 unused.
    pts = np.array([10, 30, 20, 30, 40, 50])
    dec = np.arange(6)
    use = np.array([True, True, True, True, True, False])
    row, c = join_scores(pts, dec, use, np.array([20, 10, 30, 30, 50]), np.array([2, 0, 3, 1, 5]))
    assert row.tolist() == [1, 3, 0, 2, -1, -1], row
    assert c == {"joined": 4, "missing": 1, "ambiguous": 0, "decode_index_mismatch": 0}, c
    row, c = join_scores(pts, dec, use, np.array([30, 30]), None)
    assert c["ambiguous"] == 2 and c["missing"] == 3 and (row == -1).all()
    # A row with the PTS but another decode index is never joined (it may be
    # a different picture sharing the PTS).
    row, c = join_scores(pts, dec, use, np.array([10, 20, 30, 40]), np.array([0, 9, 1, 4]))
    assert row.tolist() == [0, 2, -1, -1, 3, -1], row
    assert c == {"joined": 3, "missing": 0, "ambiguous": 0, "decode_index_mismatch": 2}, c
    # Identical pts and decode_index arrays join row by row.
    row, c = join_scores(pts, dec, use, pts.copy(), dec.copy())
    assert row.tolist() == [0, 1, 2, 3, 4, -1] and c["joined"] == 5 and sum(c.values()) == 5, (row, c)
    # Join failures stop the run unless explicitly allowed.
    try:
        check_scores_join("x", {"joined": 4, "missing": 1, "ambiguous": 0, "decode_index_mismatch": 0}, 5, False)
    except ScoresJoinError:
        pass
    else:
        raise AssertionError("a missing scores row was accepted")
    assert check_scores_join("x", {"joined": 3, "decode_index_mismatch": 2}, 5, True) == {"decode_index_mismatch": 2}
    assert check_scores_join("x", {"joined": 5, "missing": 0}, 5, False) == {}
    # The count threshold: spec, agreeing npz metas, disagreeing metas (error), none (default).
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, meta in enumerate(({"threshold": 0.4}, {"threshold": 0.4}, {"threshold": 0.3}, {})):
            paths.append(Path(tmp) / f"s{i}.npz")
            np.savez(paths[-1], pts=np.zeros(1), meta=np.frombuffer(json.dumps(meta).encode(), np.uint8))
        spec = ScoreSpec("A", "x")
        assert resolve_count_threshold(ScoreSpec("A", "x", threshold=0.7), paths) == (0.7, "spec")
        assert resolve_count_threshold(spec, paths[:2]) == (0.4, "npz meta threshold")
        assert resolve_count_threshold(spec, paths[3:])[0] == DEFAULT_COUNT_THRESHOLD
        for bad in (paths[:3], paths[1:2] + paths[3:]):
            try:
                resolve_count_threshold(spec, bad)
            except SystemExit:
                continue
            raise AssertionError(f"accepted disagreeing thresholds {bad}")
    # Targets and share bins at exact edges (6120 MBs: 1% = 61.2, 5% = 306).
    pic = np.zeros((4, PIC_SCORES))
    pic[:, PIC_MBS] = 6120
    pic[:, PIC_POS] = [9, 62, 306, 305]
    t = picture_targets(pic, 10)
    assert [v.tolist() for v in t.values()] == [
        [False, True, True, True],
        [False, True, True, True],
        [False, False, True, False],
        [False, False, False, False],
    ]
    assert share_bin(pic[:, PIC_POS] / 6120).tolist() == [0, 1, 2, 1]
    assert [share_label(b) for b in range(SHARE_BINS)] == ["0-1%", "1-5%", "5-20%", "20-50%", ">=50%"]
    # An extra score equal to frac must reproduce B2 exactly (points and CIs).
    rng = np.random.default_rng(5)
    acc = Accumulator(DEFAULT_THRESHOLD, 3, extra={"FAKE": 0.3})
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for blk in range(40):
        n, h, w = 4, 6, 7
        lost = rng.random((n, h, w)) < 0.1
        reach = lost | (rng.random((n, h, w)) < rng.uniform(0, 0.8))
        frac = np.where(reach, rng.random((n, h, w)), 0).astype(np.float16)
        d = np.where(reach, rng.gamma(1.0, 4 + 12 * frac.astype(np.float32)), 0).astype(np.float16)
        sc = {"B2": frac, "B2max": frac, "B3": (frac * 0.5).astype(np.float16), "FAKE": frac.copy()}
        accumulate_run(acc, "rec", acc.block_id("rec", blk), acc.pattern_id("p"), d, lost, reach, sc, rng.random(n))
        y = d.astype(np.float32) > DEFAULT_THRESHOLD
        sb = np.broadcast_to(share_bin(y.reshape(n, -1).sum(axis=1) / (h * w))[:, None, None], y.shape)
        samples.append((y[reach], frac[reach].astype(np.float64), sb[reach]))
    opts = argparse.Namespace(bootstrap=30, seed=0, alpha=0.05, max_bins=64)
    g = Group("all", None, None)
    mb = mb_results(acc, g, opts)
    pr = picture_results(acc, g, opts)
    st = stratified_results(acc, g, opts)
    def same(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return _clean({k: v for k, v in a.items() if k not in ("diff", "at_threshold")}) == _clean(b)

    def zero_diff(r: dict[str, Any]) -> bool:
        # A sample without positives has NaN statistics and no resamples.
        d = r["diff"]["B2"]
        if "ci" not in r:
            return all(math.isnan(d[st]["diff"]) and "lo" not in d[st] for st in DIFF_STATS)
        return all(d[st] == {"diff": 0.0, "lo": 0.0, "hi": 0.0} for st in DIFF_STATS)

    assert all(same(mb["FAKE"][k], mb["B2"][k]) and zero_diff(mb["FAKE"][k]) for k in SUBSETS)
    for t in pr["targets"].values():
        assert same(t["scores"]["FAKE"], t["scores"]["B2"]) and zero_diff(t["scores"]["FAKE"])
    for b in st:
        assert same(b["scores"]["FAKE"], b["scores"]["B2"]) and zero_diff(b["scores"]["FAKE"])
    # Against B3 the paired CI is narrower than the marginal ones would suggest
    # and contains the point difference.
    d = mb["FAKE"]["reach"]["diff"]["B3"]["ap"]
    assert d["lo"] <= d["diff"] <= d["hi"], d
    assert BOOT_KEY not in mb["B2"]["reach"] and BOOT_KEY not in pr["targets"]["broken_k3"]["scores"]["B2"]
    assert "FAKE" in "".join(_diff_lines({"mb": mb, "picture": pr, "stratified": st}, ["FAKE"]))
    # Stratified exact AP against a direct computation from the samples.
    pics = np.concatenate(acc.pictures)
    assert pics.shape[1] == PIC_SCORES + len(acc.picture_scores)
    assert sum(b["pictures"] for b in st) == int((pics[:, PIC_REACH] > 0).sum())
    assert sum(b["mbs"] for b in st) == mb["B2"]["reach"]["mbs"]
    ys, fs, sbs = (np.concatenate(v) for v in zip(*samples))
    for b in range(SHARE_BINS):
        sel = sbs == b
        want = metrics.average_precision(*_tp_fp(metrics.curve_from_samples(ys[sel], fs[sel])))
        got = st[b]["scores"]["B2"]["ap"]
        assert (np.isnan(want) and np.isnan(got)) or abs(float(want) - got) < 1e-12, (b, want, got)
    print("evaluate selftest (scores): passed")


def _direct_ap(y: np.ndarray, s: np.ndarray) -> float:
    """_direct_ap returns the AP of samples."""
    return float(metrics.average_precision(*_tp_fp(metrics.curve_from_samples(y, s.astype(np.float64)))))


def _selftest_subsets() -> None:
    """_selftest_subsets checks the reference chains, the subsets, per-model thresholds and paired score differences."""
    import tempfile

    # Decode order I P B B P B B I B B P; the second P lost its reference.
    ct = np.array([1, 2, 3, 3, 2, 3, 3, 1, 3, 3, 2])
    wrong = np.zeros((ct.size, 2), bool)
    wrong[4, 0] = True
    got = reference_chains(ct, wrong).tolist()
    assert got == [False, False, False, False, True, True, True, False, True, True, False], got
    wrong[:] = False
    wrong[2, 1] = True
    assert reference_chains(ct, wrong).nonzero()[0].tolist() == [2]
    assert not reference_chains(ct, np.zeros((ct.size, 2), bool)).any()
    # An I or P picture that is not displayed does not become an anchor: the
    # chain of the P at 4 skips the undisplayed I at 7 and reaches the B at 8
    # and 9 and the P at 10 through the P at 4.
    wrong[:] = False
    wrong[4, 0] = True
    shown = np.ones(ct.size, bool)
    shown[7] = False
    got = reference_chains(ct, wrong, shown).tolist()
    assert got == [False, False, False, False, True, True, True, False, True, True, True], got
    # Thresholds of the model that ran.
    assert model_meta_thresholds({"threshold": 0.4, "threshold_b": 0.6}) == {0: 0.4, MODEL_B: 0.6}
    assert model_meta_thresholds({"threshold": 0.4}) is None
    assert model_meta_thresholds({"threshold_b": 0.6}) is None
    assert parse_pair("B:A") == ("B", "A") and parse_bounds("0.2:0.7") == (0.2, 0.7)
    for f, bad in ((parse_pair, "A"), (parse_pair, "A:A"), (parse_bounds, "0.5:0.5"), (parse_bounds, "x")):
        try:
            f(bad)
        except argparse.ArgumentTypeError:
            continue
        raise AssertionError(f"accepted {bad!r}")
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        metas = ({"threshold": 0.4, "threshold_b": 0.6}, {"threshold": 0.4, "threshold_b": 0.6},
                 {"threshold": 0.4, "threshold_b": 0.5}, {"threshold": 0.4})
        for i, meta in enumerate(metas):
            paths.append(Path(tmp) / f"s{i}.npz")
            np.savez(paths[-1], pts=np.array([10, 20, 30]), decode_index=np.arange(3), model=np.array([0, 1, 1], np.uint8),
                     p=np.zeros((3, 2, 2), np.float16), meta=np.frombuffer(json.dumps(meta).encode(), np.uint8))
        spec = ScoreSpec("B", "x")
        assert resolve_model_thresholds(spec, paths[:2]) == {0: 0.4, MODEL_B: 0.6}
        assert resolve_model_thresholds(spec, paths[3:]) is None
        assert resolve_model_thresholds(ScoreSpec("B", "x", threshold=0.5), paths[:2]) is None
        for bad in (paths[:3], paths[1:2] + paths[3:]):
            try:
                resolve_model_thresholds(spec, bad)
            except SystemExit:
                continue
            raise AssertionError(f"accepted disagreeing per-model thresholds {bad}")
        sf, c, _ = load_score_file(paths[0], "p", np.array([30, 10, 40]), np.array([2, 0, 3]),
                                   np.array([True, True, False]), (2, 2))
        assert sf.take_model(np.arange(3)).tolist() == [1, 0, -1] and c["model_b"] == 1, (sf.row, c)
        # Per-picture thresholds follow the model that ran; a model without its own threshold takes the default.
        macc = Accumulator(DEFAULT_THRESHOLD, 3, extra={"B": 0.5}, model_thresholds={"B": {0: 0.4, MODEL_B: 0.6}})
        cuts = model_cuts(macc, {"B": sf, "A": sf}, np.array([1, 0, 2, 0]))
        assert set(cuts) == {"B"} and cuts["B"].tolist() == [np.float32(0.4), np.float32(0.6), 0.5, np.float32(0.6)], cuts
    # Classes: "all" is unchanged by them; each subset equals a direct computation.
    rng = np.random.default_rng(7)
    plain = Accumulator(DEFAULT_THRESHOLD, 3, extra={"A": 0.3, "B": 0.3})
    acc = Accumulator(DEFAULT_THRESHOLD, 3, extra={"A": 0.3, "B": 0.3}, pairs=[("B", "A")], confident_ref="A",
                      model_thresholds={"B": {0: 0.3, MODEL_B: 0.6}}, model_score="B")
    want: dict[str, list[tuple[np.ndarray, ...]]] = {"chain": [], "no_lost": [], "conf": [], "op": []}
    pic_rows = []
    for blk in range(40):
        n, h, w = 5, 6, 7
        lost = (rng.random((n, h, w)) < 0.1) & (rng.random((n, 1, 1)) < 0.6)
        reach = lost | (rng.random((n, h, w)) < rng.uniform(0, 0.8))
        frac = np.where(reach, rng.random((n, h, w)), 0).astype(np.float16)
        d = np.where(reach, rng.gamma(1.0, 4 + 12 * frac.astype(np.float32)), 0).astype(np.float16)
        a = np.clip(frac.astype(np.float32) + rng.normal(0, 0.3, frac.shape), 0, 1).astype(np.float16)
        sc = {"B2": frac, "B2max": frac, "B3": (frac * 0.5).astype(np.float16), "A": a, "B": a.copy()}
        chain = rng.random(n) < 0.4
        model = (rng.random(n) < 0.5).astype(np.int64)
        cls = chain * CLASS_CHAIN | (model == MODEL_B) * CLASS_B_RAN
        cut = np.where(model == MODEL_B, 0.6, 0.3).astype(np.float32)
        args = (acc.block_id("rec", blk), acc.pattern_id("p"), d, lost, reach, sc, rng.random(n))
        accumulate_run(acc, "rec", *args, cls, {"B": cut})
        plain.block_id("rec", blk)
        plain.pattern_id("p")
        accumulate_run(plain, "rec", *args)
        y = d.astype(np.float32) > DEFAULT_THRESHOLD
        s_mask = reach | lost
        no_lost = ~lost.reshape(n, -1).any(axis=1)
        conf = s_mask & ((y & (a <= 0.1)) | (~y & (a >= 0.9)))
        want["chain"].append((y[s_mask & chain[:, None, None]], frac[s_mask & chain[:, None, None]]))
        want["no_lost"].append((y[s_mask & no_lost[:, None, None]], frac[s_mask & no_lost[:, None, None]]))
        want["conf"].append((y[conf], frac[conf]))
        pred = a.astype(np.float32) > cut[:, None, None]
        want["op"].append((y[s_mask], pred[s_mask]))
        pic_rows.append((chain, conf.reshape(n, -1).any(axis=1)))
    opts = argparse.Namespace(bootstrap=20, seed=0, alpha=0.05, max_bins=64)
    gs = {g.name: g for g in groups(acc, None)}
    assert set(gs) == {"all", "pattern:p", "subset:chain", "subset:no_lost", "subset:A_confident_error",
                       "subset:b_ran"}, set(gs)
    res = {name: {"mb": mb_results(acc, g, opts), "picture": picture_results(acc, g, opts),
                  "stratified": stratified_results(acc, g, opts)} for name, g in gs.items()}
    g0 = Group("all", None, None)
    ref = {"mb": mb_results(plain, g0, opts), "picture": picture_results(plain, g0, opts),
           "stratified": stratified_results(plain, g0, opts)}

    def strip(x: Any) -> Any:
        """strip drops the paired differences against A and the operating points that depend on thresholds."""
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k not in ("at_threshold", "diff") and not k.startswith("B_")}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x

    assert _clean(strip(res["all"]["mb"])) == _clean(strip(ref["mb"]))
    assert _clean(strip(res["all"]["stratified"])) == _clean(strip(ref["stratified"]))
    ra, rb = _clean(res["all"]["picture"]), _clean(ref["picture"])
    for key in ("pictures", "pictures_with_reach", "broken"):
        assert ra[key] == rb[key]
    assert _clean(strip(ra["targets"]["broken_k3"]["scores"]["B2"])) == _clean(strip(rb["targets"]["broken_k3"]["scores"]["B2"]))
    for name, sub in (("subset:chain", "chain"), ("subset:no_lost", "no_lost"), ("subset:A_confident_error", "conf")):
        ys, fs = (np.concatenate(v) for v in zip(*want[sub]))
        got = res[name]["mb"]["B2"]["reach"]
        assert got["mbs"] == ys.size and abs(got["ap"] - _direct_ap(ys, fs)) < 1e-12, (name, got["ap"])
    assert res["subset:no_lost"]["mb"]["B2"]["lost"]["mbs"] == 0
    chains, confs = (np.concatenate(v) for v in zip(*pic_rows))
    assert res["subset:chain"]["picture"]["pictures"] == int(chains.sum())
    assert res["subset:A_confident_error"]["picture"]["pictures"] == int(confs.sum())
    # B at the per-picture thresholds of its model.
    ys, ps = (np.concatenate(v) for v in zip(*want["op"]))
    op = res["all"]["mb"]["B"]["reach"]["at_threshold"]
    tp = int((ys & ps).sum())
    assert op["predicted"] == int(ps.sum()) and abs(op["precision"] - tp / ps.sum()) < 1e-12
    assert abs(op["recall"] - tp / ys.sum()) < 1e-12 and "ci" in op
    assert res["all"]["mb"]["A"]["reach"]["at_threshold"]["predicted"] != op["predicted"]
    # B equal to A: zero paired differences with zero-width CIs, for MBs, pictures and share bins.
    for r in (res["all"]["mb"]["B"][k] for k in SUBSETS):
        if "ci" in r:
            assert all(r["diff"]["A"][st] == {"diff": 0.0, "lo": 0.0, "hi": 0.0} for st in DIFF_STATS), r["diff"]
    t = res["all"]["picture"]["targets"]["broken_k3"]["scores"]
    assert all(t["B"]["diff"]["A"][st] == {"diff": 0.0, "lo": 0.0, "hi": 0.0} for st in DIFF_STATS)
    assert "A_count" in t["B_count"]["diff"] and "A" not in res["all"]["mb"]["A"]["reach"]["diff"]
    assert any("A" in b["scores"]["B"]["diff"] for b in res["all"]["stratified"])
    doc = {"meta": {"fold": "f", "threshold": DEFAULT_THRESHOLD, "k": 3, "bootstrap": 20, "test_recordings": ["rec"],
                    "primary": None, "counts": {}, "mb_scores": acc.mb_scores, "diff_pairs": [["B", "A"]],
                    "extra_scores": {"A": {"pattern": "x", "key": "p", "threshold": 0.3, "threshold_source": "spec"},
                                     "B": {"pattern": "y", "key": "p", "threshold": 0.3, "threshold_b": 0.6,
                                           "threshold_source": "meta", "model_b_pictures": 3}},
                    "subsets": {"confident_ref": "A", "confident": [0.1, 0.9], "model_score": "B"}},
           "groups": _clean(res)}
    md = markdown(doc)
    assert "## subset:A_confident_error" in md and "| B | A | MB reach |" in md and "threshold A 0.3, B 0.6" in md
    assert "operating threshold" in md
    print("evaluate selftest (subsets): passed")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """parse_args parses the command line."""
    p = argparse.ArgumentParser(description="Evaluate the stage-2 baselines on a fold's test recordings.")
    p.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    p.add_argument("--fold", default=None, help="fold name (a fold of the registry), used for the output name; required")
    p.add_argument("--recs", nargs="+", default=None, help="override the fold's test rec_ids")
    p.add_argument("--primary", default=None, help="override the primary rec_id reported separately")
    p.add_argument(
        "--realisations", type=int, nargs="+", default=None, help="realisation numbers (default: all present)"
    )
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="label threshold t on d_mean")
    p.add_argument("--k", type=int, default=BROKEN_K, help="MBs with y=1 that make a picture broken")
    p.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples (0: none)")
    p.add_argument("--alpha", type=float, default=0.05, help="1 - CI level")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    p.add_argument("--max-bins", type=int, default=4096, help="score bins kept for bootstrap resamples")
    p.add_argument("--chunk", type=int, default=256, help="pictures read per chunk")
    p.add_argument("--data", type=Path, default=None, help="data directory (default: common.data_dir())")
    p.add_argument("--out-dir", type=Path, default=None, help="output directory (default: DATA/eval)")
    p.add_argument("--tag", default="", help="suffix of the output file names")
    p.add_argument("--allow-missing-exclusion", action="store_true", help="evaluate recordings without exclusion.npz")
    p.add_argument(
        "--scores",
        type=parse_score_spec,
        action="append",
        default=[],
        help="extra MB score name=pattern[:key][@threshold]; pattern with {rec}, {k}, {data} (repeatable)",
    )
    p.add_argument(
        "--allow-missing-scores",
        action="store_true",
        help="read used pictures that a scores file does not cover as 0 instead of failing",
    )
    p.add_argument(
        "--diff",
        type=parse_pair,
        action="append",
        default=[],
        help="paired differences NAME - BASE of two --scores names, e.g. B:A (repeatable)",
    )
    p.add_argument("--confident-ref", default=None, help="--scores name whose confident errors form a subset")
    p.add_argument(
        "--confident",
        type=parse_bounds,
        default=DEFAULT_CONFIDENT,
        help="LO:HI: a confident error is p <= LO on a positive MB or p >= HI on a negative (default 0.1:0.9)",
    )
    p.add_argument(
        "--model-score",
        default=None,
        help="--scores name whose model column defines subset:b_ran (default: the first with per-model thresholds)",
    )
    p.add_argument("--stem", default="", help="output file stem (default: baselines|scores_<fold>[_<tag>])")
    opts = p.parse_args(argv)
    if not opts.selftest and opts.fold is None:
        p.error("--fold is required")
    return opts


def main(argv: list[str] | None = None) -> int:
    """main is the command-line entry point."""
    opts = parse_args(argv)
    if opts.selftest:
        selftest()
        return 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(opts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
