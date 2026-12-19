"""Per-macroblock labels: how much a damaged decode differs from the clean one.

Usage::

    python -m m2vconceal_train.labels --clean rec.ts --damaged trim.ts --out labels.npz

Both files are decoded with the pinned decoder (common.open_decoder) and the
frames are paired strictly by 33-bit PTS. For every paired picture and every
16x16 macroblock (the last MB row covers only the visible lines, e.g. 8 lines
for 1080-line video) the output holds:

- ``d_mean``   f2[N,H,W]  mean |Y_clean - Y_damaged|
- ``d_p90``    f2[N,H,W]  90th percentile of |dY| (linear interpolation, as numpy)
- ``d_chroma`` f2[N,H,W]  mean of mean|dU| and mean|dV| over the 8x8 chroma block
- ``c_std``    f2[N,H,W]  population standard deviation of the clean Y in the MB
- ``pts`` i8[N], ``is_corrupt`` b1[N] (damaged frame flag),
  ``clean_corrupt`` b1[N] (clean frame flag),
  ``mb_nonzero`` i4[N] (MBs with d_mean > 0), ``d_mean_max`` f4[N]
- ``vanished_pts`` i8[M], ``vanished_corrupt`` b1[M]: frames the clean decode
  output and the damaged decode did not
- ``unmatched_pts`` i8[K]: damaged frames with no clean frame (should be empty)
- ``size_mismatch_pts`` i8[L]: pairs whose frame size differs from the first pair
- ``meta``: JSON (decoder, inputs, counts, provenance)

Pictures are written in pairing order (close to display order); join other
data by ``pts``.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import common

log = logging.getLogger("m2vconceal_train.labels")

# PAIR_WINDOW is how far (90 kHz ticks) one decode may run ahead of the other
# before an unpaired frame is declared vanished or unmatched. Decoder output
# reordering spans a few frames; 2 s is far beyond that.
PAIR_WINDOW = 2 * 90000

# CHUNK is the number of pictures accumulated before spooling to disk.
CHUNK = 256


@dataclass(frozen=True)
class Geometry:
    """Geometry is the macroblock layout of a frame size."""

    # width and height are the visible luma size.
    width: int
    height: int
    # mb_width and mb_height are the MB grid (ceil of size / 16).
    mb_width: int
    mb_height: int
    # last_rows is the number of visible luma lines in the last MB row.
    last_rows: int

    @staticmethod
    def of(y: np.ndarray) -> Geometry:
        """of returns the geometry of a luma plane."""
        h, w = y.shape
        if w % 16 or h % 2:
            raise ValueError(f"unsupported frame size {w}x{h}")
        mh = (h + 15) // 16
        return Geometry(w, h, w // 16, mh, h - 16 * (mh - 1))


def _blocks(a: np.ndarray, size: int, rows: int) -> tuple[np.ndarray, np.ndarray]:
    """_blocks splits a plane into full MB rows and the last (partial) MB row.

    It returns (full, last): full has shape (R, W, size*size) for the first R
    MB rows; last has shape (1, W, rows*size) for the visible lines of the
    last MB row.
    """
    h, w = a.shape
    nfull = (h - rows) // size
    wb = w // size
    full = a[: nfull * size].reshape(nfull, size, wb, size).transpose(0, 2, 1, 3).reshape(nfull, wb, size * size)
    last = a[nfull * size :].reshape(1, rows, wb, size).transpose(0, 2, 1, 3).reshape(1, wb, rows * size)
    return full, last


def _percentile90(blocks: np.ndarray) -> np.ndarray:
    """_percentile90 returns numpy's linear 90th percentile along the last axis."""
    n = blocks.shape[-1]
    pos = 0.9 * (n - 1)
    lo = int(np.floor(pos))
    frac = pos - lo
    hi = min(lo + 1, n - 1)
    part = np.partition(blocks, (lo, hi), axis=-1)
    a = part[..., lo].astype(np.float32)
    b = part[..., hi].astype(np.float32)
    return a + np.float32(frac) * (b - a)


def _absdiff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """_absdiff returns |a-b| for uint8 arrays without widening."""
    return np.maximum(a, b) - np.minimum(a, b)


def _mean_and_p90(d: np.ndarray, size: int, rows: int, want_p90: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """_mean_and_p90 returns per-MB mean (and optionally 90th percentile) of d."""
    full, last = _blocks(d, size, rows)
    mean = np.concatenate(
        [full.sum(axis=-1, dtype=np.uint32) / np.float32(full.shape[-1]),
         last.sum(axis=-1, dtype=np.uint32) / np.float32(last.shape[-1])],
        axis=0,
    ).astype(np.float32)
    if not want_p90:
        return mean, None
    p90 = np.zeros_like(mean)
    nfull = full.shape[0]
    nz = mean[:nfull] > 0
    if nz.any():
        p90[:nfull][nz] = _percentile90(full[nz])
    nzl = mean[nfull:] > 0
    if nzl.any():
        p90[nfull:][nzl] = _percentile90(last[nzl])
    return mean, p90


def clean_std(y: np.ndarray, g: Geometry) -> np.ndarray:
    """clean_std returns the population std of the luma samples of every MB."""
    full, last = _blocks(y, 16, g.last_rows)
    out = []
    for b in (full, last):
        n = b.shape[-1]
        s1 = b.sum(axis=-1, dtype=np.int64).astype(np.float64)
        sq = b.astype(np.uint16)
        s2 = (sq * sq).sum(axis=-1, dtype=np.int64).astype(np.float64)
        var = np.maximum(s2 / n - (s1 / n) ** 2, 0.0)
        out.append(np.sqrt(var))
    return np.concatenate(out, axis=0).astype(np.float32)


def mb_labels(c: common.DecodedFrame, d: common.DecodedFrame, g: Geometry) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """mb_labels returns (d_mean, d_p90, d_chroma, c_std), each float32 (H, W)."""
    cstd = clean_std(c.y, g)
    if np.array_equal(c.y, d.y) and np.array_equal(c.u, d.u) and np.array_equal(c.v, d.v):
        z = np.zeros((g.mb_height, g.mb_width), np.float32)
        return z, z, z, cstd
    dmean, dp90 = _mean_and_p90(_absdiff(c.y, d.y), 16, g.last_rows, True)
    crows = (g.last_rows + 1) // 2
    du, _ = _mean_and_p90(_absdiff(c.u, d.u), 8, crows, False)
    dv, _ = _mean_and_p90(_absdiff(c.v, d.v), 8, crows, False)
    return dmean, dp90, (du + dv) / np.float32(2), cstd


@dataclass
class PairStats:
    """PairStats counts the outcome of pairing two decodes by PTS."""

    # paired is the number of pictures present in both decodes.
    paired: int = 0
    # vanished is the number of clean frames absent from the damaged decode.
    vanished: int = 0
    # unmatched is the number of damaged frames absent from the clean decode.
    unmatched: int = 0
    # duplicate_clean and duplicate_damaged count repeated PTS within a decode.
    duplicate_clean: int = 0
    duplicate_damaged: int = 0


def pair_by_pts(
    clean: Iterator[common.DecodedFrame],
    damaged: Iterator[common.DecodedFrame],
    stats: PairStats,
    window: int = PAIR_WINDOW,
) -> Iterator[tuple[str, common.DecodedFrame, common.DecodedFrame | None]]:
    """pair_by_pts merges two decodes by PTS.

    It yields ("pair", clean, damaged), ("vanished", clean, None) and
    ("unmatched", damaged, None). The decode that is behind (wrap-aware PTS)
    is advanced; an unpaired frame is released once the other decode has
    moved more than window ticks past it, or at the end. A PTS that repeats
    within a decode is counted as a duplicate and dropped, whether its first
    copy is still buffered or was already paired (paired PTS are remembered
    for window ticks).
    """
    cbuf: dict[int, common.DecodedFrame] = {}
    dbuf: dict[int, common.DecodedFrame] = {}
    # paired remembers recently paired PTS, so a later repeat in either decode
    # is a duplicate rather than a vanished or unmatched frame.
    paired: set[int] = set()
    clast: int | None = None
    dlast: int | None = None
    cdone = ddone = False
    while not (cdone and ddone):
        take_clean = not cdone and (ddone or clast is None or (dlast is not None and common.pts_diff(clast, dlast) <= 0))
        if take_clean:
            f = next(clean, None)
            if f is None:
                cdone = True
                continue
            clast = f.pts
            if f.pts in dbuf:
                stats.paired += 1
                paired.add(f.pts)
                yield "pair", f, dbuf.pop(f.pts)
            elif f.pts in cbuf or f.pts in paired:
                stats.duplicate_clean += 1
            elif ddone:
                stats.vanished += 1
                yield "vanished", f, None
            else:
                cbuf[f.pts] = f
        else:
            f = next(damaged, None)
            if f is None:
                ddone = True
                continue
            dlast = f.pts
            if f.pts in cbuf:
                stats.paired += 1
                paired.add(f.pts)
                yield "pair", cbuf.pop(f.pts), f
            elif f.pts in dbuf or f.pts in paired:
                stats.duplicate_damaged += 1
            elif cdone:
                stats.unmatched += 1
                yield "unmatched", f, None
            else:
                dbuf[f.pts] = f
        # Release frames the other decode has left behind.
        if dlast is not None:
            for p in [p for p in cbuf if common.pts_diff(dlast, p) > window]:
                stats.vanished += 1
                yield "vanished", cbuf.pop(p), None
        if clast is not None:
            for p in [p for p in dbuf if common.pts_diff(clast, p) > window]:
                stats.unmatched += 1
                yield "unmatched", dbuf.pop(p), None
        # Forget paired PTS both decodes have left behind (bounds the set).
        if clast is not None and dlast is not None and len(paired) > 64:
            paired = {p for p in paired
                      if common.pts_diff(clast, p) <= window or common.pts_diff(dlast, p) <= window}
    for p in sorted(cbuf):
        stats.vanished += 1
        yield "vanished", cbuf.pop(p), None
    for p in sorted(dbuf):
        stats.unmatched += 1
        yield "unmatched", dbuf.pop(p), None


class _Chunk:
    """_Chunk accumulates per-picture rows before they are spooled."""

    def __init__(self) -> None:
        self.rows: dict[str, list] = {}

    def add(self, **kw) -> None:
        for k, v in kw.items():
            self.rows.setdefault(k, []).append(v)

    def __len__(self) -> int:
        return len(self.rows.get("pts", []))

    def flush(self, w: common.NpzStreamWriter, dtypes: dict[str, str]) -> None:
        for k, v in self.rows.items():
            w.append(k, np.asarray(v, dtype=dtypes[k]))
        self.rows.clear()


DTYPES = {
    "pts": "<i8",
    "is_corrupt": "?",
    "clean_corrupt": "?",
    "mb_nonzero": "<i4",
    "d_mean_max": "<f4",
    "d_mean": "<f2",
    "d_p90": "<f2",
    "d_chroma": "<f2",
    "c_std": "<f2",
}


def compute(clean: Path, damaged: Path, out: Path, limit: int | None = None) -> dict:
    """compute decodes both files, writes labels.npz and returns its metadata."""
    t0 = time.monotonic()
    cstats, dstats, pstats = common.DecodeStats(), common.DecodeStats(), PairStats()
    writer = common.NpzStreamWriter(out)
    geometry: Geometry | None = None
    chunk = _Chunk()
    vanished: list[tuple[int, bool]] = []
    unmatched: list[int] = []
    mismatch: list[int] = []
    try:
        pairs = pair_by_pts(
            common.iter_frames_by_pts(clean, cstats), common.iter_frames_by_pts(damaged, dstats), pstats
        )
        for kind, a, b in pairs:
            if kind == "vanished":
                vanished.append((a.pts, a.is_corrupt))
                continue
            if kind == "unmatched":
                unmatched.append(a.pts)
                continue
            if geometry is None:
                geometry = Geometry.of(a.y)
                for name in ("d_mean", "d_p90", "d_chroma", "c_std"):
                    writer.declare(name, DTYPES[name], (geometry.mb_height, geometry.mb_width))
            if a.y.shape != (geometry.height, geometry.width) or b.y.shape != a.y.shape:
                mismatch.append(a.pts)
                continue
            dmean, dp90, dchroma, cstd = mb_labels(a, b, geometry)
            chunk.add(
                pts=a.pts, is_corrupt=b.is_corrupt, clean_corrupt=a.is_corrupt,
                mb_nonzero=int(np.count_nonzero(dmean)), d_mean_max=float(dmean.max()),
                d_mean=dmean, d_p90=dp90, d_chroma=dchroma, c_std=cstd,
            )
            if len(chunk) >= CHUNK:
                chunk.flush(writer, DTYPES)
            if limit is not None and pstats.paired >= limit:
                break
        chunk.flush(writer, DTYPES)
        for name in ("pts", "is_corrupt", "clean_corrupt", "mb_nonzero", "d_mean_max"):
            writer.declare(name, DTYPES[name])
        writer.put("vanished_pts", np.array([p for p, _ in vanished], "<i8"))
        writer.put("vanished_corrupt", np.array([c for _, c in vanished], "?"))
        writer.put("unmatched_pts", np.array(unmatched, "<i8"))
        writer.put("size_mismatch_pts", np.array(mismatch, "<i8"))
        elapsed = time.monotonic() - t0
        meta = {
            "tool": "m2vconceal_train.labels",
            **common.provenance(),
            "clean": common.file_info(clean),
            "damaged": common.file_info(damaged),
            "geometry": asdict(geometry) if geometry else None,
            "p90": "numpy linear interpolation over the visible samples of the MB",
            "pairing": {"by": "pts33", "window_ticks": PAIR_WINDOW, **asdict(pstats)},
            "decode_clean": asdict(cstats),
            "decode_damaged": asdict(dstats),
            "size_mismatch": len(mismatch),
            "limit": limit,
            "elapsed_s": round(elapsed, 3),
            "pairs_per_s": round(pstats.paired / elapsed, 1) if elapsed > 0 else None,
        }
        writer.close(meta)
    except BaseException:
        writer.abort()
        raise
    return meta


def selftest() -> None:
    """selftest checks PTS pairing and the per-MB statistics on synthetic frames."""
    z = np.zeros((2, 2), np.uint8)

    def fr(p: int) -> common.DecodedFrame:
        return common.DecodedFrame(p & common.PTS_MASK, z, z, z, False)

    t = 3003
    cases = [
        # (name, clean pts, damaged pts, paired, vanished, unmatched)
        ("gap, out of order, bogus pts", [i * t for i in range(200)],
         [i * t for i in range(40) if not 10 <= i < 20] + [41 * t, 40 * t, 5] + [i * t for i in range(42, 200)],
         190, 10, 1),
        ("33-bit wrap", [(1 << 33) - 50 * t + i * t for i in range(100)],
         [(1 << 33) - 50 * t + i * t for i in range(100) if i != 60], 99, 1, 0),
        ("damaged ends early", [i * t for i in range(100)], [i * t for i in range(5)], 5, 95, 0),
        ("damaged repeats a paired pts", [i * t for i in range(100)],
         [i * t for i in range(50)] + [10 * t] + [i * t for i in range(50, 100)], 100, 0, 0, 0, 1),
        ("clean repeats a paired pts", [i * t for i in range(50)] + [10 * t] + [i * t for i in range(50, 100)],
         [i * t for i in range(100)], 100, 0, 0, 1, 0),
        ("damaged repeats a buffered pts", [i * t for i in range(100)],
         [0, t, 2 * t, 3 * t, 3 * t] + [i * t for i in range(4, 100)], 100, 0, 0, 0, 1),
    ]
    for name, c, d, paired, vanished, unmatched, *dup in cases:
        st = PairStats()
        out = list(pair_by_pts(iter(fr(p) for p in c), iter(fr(p) for p in d), st))
        assert (st.paired, st.vanished, st.unmatched) == (paired, vanished, unmatched), (name, st)
        if dup:
            assert [st.duplicate_clean, st.duplicate_damaged] == dup, (name, st)
        assert all(a.pts == b.pts for k, a, b in out if k == "pair"), name
    rng = np.random.default_rng(1)
    h, w = 40, 32  # 3 MB rows; the last one has 8 visible lines
    yc = rng.integers(0, 256, (h, w), dtype=np.uint8)
    yd = yc.copy()
    yd[20:30, 3:9] += 7
    uc = rng.integers(0, 256, (h // 2, w // 2), dtype=np.uint8)
    ud = uc.copy()
    ud[0:4, 0:4] ^= 1
    g = Geometry.of(yc)
    assert (g.mb_height, g.mb_width, g.last_rows) == (3, 2, 8), g
    dm, dp, dc, cs = mb_labels(common.DecodedFrame(0, yc, uc, uc, False), common.DecodedFrame(0, yd, ud, uc, True), g)
    for r in range(3):
        for q in range(2):
            ys = (slice(16 * r, min(16 * r + 16, h)), slice(16 * q, 16 * q + 16))
            cs8 = (slice(8 * r, min(8 * r + 8, h // 2)), slice(8 * q, 8 * q + 8))
            dd = np.abs(yc[ys].astype(int) - yd[ys]).ravel()
            assert np.isclose(dm[r, q], dd.mean()) and np.isclose(dp[r, q], np.percentile(dd, 90)), (r, q)
            assert np.isclose(dc[r, q], np.abs(uc[cs8].astype(int) - ud[cs8]).mean() / 2), (r, q)
            assert np.isclose(cs[r, q], yc[ys].astype(float).std(), atol=1e-4), (r, q)
    print(f"labels selftest: {len(cases) + 1} checks passed")


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute per-MB decoder labels (clean vs damaged decode).")
    parser.add_argument("--clean", type=Path, help="clean recording (TS)")
    parser.add_argument("--damaged", type=Path, help="damaged stream after tsfixer trim (TS)")
    parser.add_argument("--out", type=Path, help="output labels.npz")
    parser.add_argument("--limit", type=int, default=None, help="stop after this many paired pictures (testing)")
    parser.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    if not (args.clean and args.damaged and args.out):
        parser.error("--clean, --damaged and --out are required")
    common.setup_logging()
    meta = compute(args.clean, args.damaged, args.out, args.limit)
    p = meta["pairing"]
    log.info(
        "paired %d vanished %d unmatched %d corrupt(damaged) %d decode errors %d/%d in %.1f s (%.1f pairs/s)",
        p["paired"], p["vanished"], p["unmatched"], meta["decode_damaged"]["corrupt"],
        meta["decode_clean"]["decode_errors"], meta["decode_damaged"]["decode_errors"],
        meta["elapsed_s"], meta["pairs_per_s"] or 0,
    )
    return 0


if __name__ == "__main__":
    sys.exit(_main())
