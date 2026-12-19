"""Exclusion of pictures damaged in the clean recording itself.

Usage::

    python -m m2vconceal_train.exclusion --clean rec.ts --bits clean_trim.npz \\
        --labels clean_labels.npz --out exclusion.npz
    python -m m2vconceal_train.exclusion --selftest

The "clean" recordings contain a few real reception losses. Labels and
metrics around them are unreliable (the clean reference is itself concealed,
and slice-threaded or other FFmpeg versions decode it differently), so those
pictures are masked. They stay in the data: the Estimator still sees them, so
its reference state matches what it would be at run time.

Seeds (pictures known to be affected):

- ``d_mean > 0`` anywhere: the clean decode differs from the decode of the
  tsfixer trim of the clean recording (clean_labels.npz: ``mb_nonzero``)
- ``is_corrupt`` in the raw clean decode (``clean_corrupt``) or in the trim
  decode (``is_corrupt``)
- frames the raw clean decode outputs but the trim decode does not
  (``vanished_pts``), and the reverse (``unmatched_pts``)
- misreference or lost rows reported by m2vcdata on the clean trim
- a continuity-counter anomaly on the video PID inside the PES (a CC jump at a
  PES start also seeds the previous PES, whose tail may have been lost)

Expansion, in decode order over the video PES of the raw clean recording:
from each seed through the first P picture after the next I picture that is
not itself a seed. With open GOPs this covers the leading B pictures of the
next GOP, which still reference the damaged P.

Output: ``excluded_pts`` i8[], ``seed_pts`` i8[], ``seed_reason`` u1[] (bit
mask, see REASONS), ``ranges`` i4[R,2] (first and last PES index, decode
order), ``meta`` (JSON with counts).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import common

log = logging.getLogger("m2vconceal_train.exclusion")

PACKET = 188
SYNC = 0x47
STREAM_TYPE_MPEG2 = 0x02

# Picture coding types (picture_coding_type).
PIC_I, PIC_P, PIC_B = 1, 2, 3

# Seed reasons (bit mask in seed_reason).
R_DIFF = 1  # clean decode differs from the clean-trim decode
R_CLEAN_CORRUPT = 2  # raw clean frame has is_corrupt
R_TRIM_LOST = 4  # clean-trim frame has is_corrupt or m2vcdata lost rows
R_MISREF = 8  # m2vcdata flagged misreference on the clean trim
R_CC = 16  # CC anomaly on the video PID inside the PES
R_VANISHED = 32  # frame present in only one of the two decodes
REASONS = {
    "diff": R_DIFF,
    "clean_corrupt": R_CLEAN_CORRUPT,
    "trim_lost": R_TRIM_LOST,
    "misref": R_MISREF,
    "cc": R_CC,
    "vanished": R_VANISHED,
}


# --- TS scan -----------------------------------------------------------------


@dataclass
class PES:
    """PES lists the video PES of a TS in file (= decode) order."""

    # start is the packet index (in the file) of each PES start.
    start: np.ndarray
    # pts is the 33-bit PTS of each PES, -1 if absent.
    pts: np.ndarray
    # coding_type is the picture_coding_type of the first picture, 0 if not found.
    coding_type: np.ndarray
    # cc is True where a CC anomaly on the video PID falls inside the PES.
    cc: np.ndarray
    # anomalies is the number of CC anomalies found on the video PID.
    anomalies: int
    # duplicates is the number of identical repeated packets (not anomalies).
    duplicates: int
    # pid is the video PID.
    pid: int


def _section(pkts: np.ndarray, pid_col: np.ndarray, pid: int, limit: int = 200000) -> bytes | None:
    """_section returns the first complete PSI section carried on pid."""
    idx = np.nonzero(pid_col[:limit] == pid)[0]
    buf = b""
    for i in idx:
        p = pkts[i].tobytes()
        afc = (p[3] >> 4) & 3
        off = 4 + (1 + p[4] if afc & 2 else 0)
        if not afc & 1 or off >= PACKET:
            continue
        if p[1] & 0x40:
            buf = p[off + 1 + p[off] :]
        elif buf:
            buf += p[off:]
        else:
            continue
        if len(buf) >= 3:
            n = 3 + (((buf[1] & 0x0F) << 8) | buf[2])
            if len(buf) >= n:
                return buf[:n]
    return None


def video_pid(pkts: np.ndarray, pid_col: np.ndarray) -> int:
    """video_pid returns the PID of the first MPEG-2 video stream of the first program."""
    pat = _section(pkts, pid_col, 0)
    if pat is None:
        raise RuntimeError("no PAT")
    pmt_pid = None
    for o in range(8, len(pat) - 4, 4):
        prog = (pat[o] << 8) | pat[o + 1]
        if prog != 0:
            pmt_pid = ((pat[o + 2] & 0x1F) << 8) | pat[o + 3]
            break
    if pmt_pid is None:
        raise RuntimeError("no program in PAT")
    pmt = _section(pkts, pid_col, pmt_pid)
    if pmt is None:
        raise RuntimeError("no PMT")
    o = 12 + (((pmt[10] & 0x0F) << 8) | pmt[11])
    while o + 5 <= len(pmt) - 4:
        st = pmt[o]
        epid = ((pmt[o + 1] & 0x1F) << 8) | pmt[o + 2]
        if st == STREAM_TYPE_MPEG2:
            return epid
        o += 5 + (((pmt[o + 3] & 0x0F) << 8) | pmt[o + 4])
    raise RuntimeError("no MPEG-2 video stream in PMT")


def _pes_pts(p: bytes, off: int) -> int:
    """_pes_pts parses the PTS of a PES header at off, or returns -1."""
    h = p[off : off + 14]
    if len(h) < 14 or h[0:3] != b"\x00\x00\x01" or not h[7] & 0x80:
        return -1
    b = h[9:14]
    return ((b[0] >> 1) & 7) << 30 | b[1] << 22 | (b[2] >> 1) << 15 | b[3] << 7 | b[4] >> 1


def _picture_type(data: bytes) -> int:
    """_picture_type returns picture_coding_type of the first picture header in data."""
    i = data.find(b"\x00\x00\x01\x00")
    if i < 0 or i + 6 > len(data):
        return 0
    return (data[i + 5] >> 3) & 7


def scan_pes(path: Path, pid: int | None = None) -> PES:
    """scan_pes lists the video PES of a TS with PTS, picture type and CC anomalies.

    CC rules follow tsfixer's classify: a payload-carrying packet must have
    CC = previous+1 (mod 16); a repeat of the previous CC is a duplicate only
    if the packet is byte-identical (otherwise it is a loss of 15 packets);
    discontinuity_indicator excuses a jump. Packets with TEI or a bad sync
    byte are ignored.
    """
    raw = np.memmap(path, np.uint8, "r")
    n = raw.size // PACKET
    pkts = raw[: n * PACKET].reshape(n, PACKET)
    hdr = np.asarray(pkts[:, :6])
    ok = (hdr[:, 0] == SYNC) & ((hdr[:, 1] & 0x80) == 0)
    pid_col = np.where(ok, ((hdr[:, 1].astype(np.int32) & 0x1F) << 8) | hdr[:, 2], -1)
    vpid = pid if pid is not None else video_pid(pkts, pid_col)
    vi = np.nonzero(pid_col == vpid)[0]
    v = hdr[vi]
    afc = (v[:, 3] >> 4) & 3
    payload = (afc & 1) == 1
    vi, v, afc = vi[payload], v[payload], afc[payload]
    cc = (v[:, 3] & 0x0F).astype(np.int16)
    pusi = (v[:, 1] & 0x40) != 0
    disc = ((afc & 2) != 0) & (v[:, 4] > 0) & ((v[:, 5] & 0x80) != 0)
    prev = np.roll(cc, 1)
    same = np.zeros(len(cc), bool)
    jump = np.zeros(len(cc), bool)
    if len(cc) > 1:
        same[1:] = cc[1:] == prev[1:]
        jump[1:] = (cc[1:] != (prev[1:] + 1) % 16) & ~same[1:]
    dup = np.zeros(len(cc), bool)
    for j in np.nonzero(same)[0]:
        dup[j] = bool(np.array_equal(pkts[vi[j]], pkts[vi[j - 1]]))
    # Duplicates are recognised before discontinuity_indicator (as tsfixer).
    anomaly = (jump | (same & ~dup)) & ~disc
    keep = ~dup
    vi, v, afc, pusi, anomaly = vi[keep], v[keep], afc[keep], pusi[keep], anomaly[keep]
    starts = np.nonzero(pusi)[0]
    pts = np.full(len(starts), -1, np.int64)
    ctype = np.zeros(len(starts), np.uint8)
    for k, j in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(vi)
        chunk = b""
        for m in range(j, min(end, j + 8)):
            p = pkts[vi[m]].tobytes()
            a = (p[3] >> 4) & 3
            off = 4 + (1 + p[4] if a & 2 else 0)
            if m == j:
                pts[k] = _pes_pts(p, off)
                hl = p[off + 8] if off + 8 < PACKET else 0
                off = off + 9 + hl
            chunk += p[off:]
            t = _picture_type(chunk)
            if t:
                ctype[k] = t
                break
    # Assign anomalies to PES: the PES containing the packet, and the previous
    # PES too when the anomaly is detected on a PES start.
    hit = np.zeros(len(starts), bool)
    aj = np.nonzero(anomaly)[0]
    owner = np.searchsorted(starts, aj, side="right") - 1
    for j, o in zip(aj, owner):
        if o >= 0:
            hit[o] = True
            if pusi[j] and o > 0:
                hit[o - 1] = True
    return PES(vi[starts], pts, ctype, hit, int(anomaly.sum()), int(dup.sum()), int(vpid))


# --- expansion -----------------------------------------------------------------


def expand(coding_type: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """expand returns the excluded mask over pictures in decode order.

    From each seed the range runs through the first P picture after the next
    I picture that is not a seed (inclusive). If no such P exists the range
    runs to the end.
    """
    n = len(coding_type)
    out = np.zeros(n, bool)
    i = 0
    while i < n:
        if not seed[i]:
            i += 1
            continue
        j = i + 1
        while j < n and not (coding_type[j] == PIC_I and not seed[j]):
            j += 1
        while j < n and coding_type[j] != PIC_P:
            j += 1
        end = min(j, n - 1)
        out[i : end + 1] = True
        i = end + 1
    return out


def _ranges(mask: np.ndarray) -> np.ndarray:
    """_ranges returns [first, last] index pairs of the True runs of mask."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.stack([np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1], axis=1).astype(np.int32)


@dataclass
class Counts:
    """Counts summarises an exclusion run."""

    # pes is the number of video PES in the raw clean recording.
    pes: int = 0
    # seeds is the number of seeded PES; by_reason counts each reason.
    seeds: int = 0
    by_reason: dict | None = None
    # excluded is the number of excluded pictures (PTS values written).
    excluded: int = 0
    # ranges is the number of excluded runs.
    ranges: int = 0
    # unplaced counts seed PTS that match no PES of the raw recording.
    unplaced: int = 0
    # cc_anomalies and cc_duplicates are the CC scan results on the video PID.
    cc_anomalies: int = 0
    cc_duplicates: int = 0


def compute(clean: Path, bits: Path | None, labels: Path, out: Path) -> dict:
    """compute writes exclusion.npz for one recording and returns its metadata.

    bits may be None (no m2vcdata output); the misreference and lost-row
    seeds are then skipped and the metadata says so.
    """
    t0 = time.monotonic()
    pes = scan_pes(clean)
    index = {}
    for k, p in enumerate(pes.pts):
        if p >= 0:
            index.setdefault(int(p), k)
    reason = np.zeros(len(pes.pts), np.uint8)
    reason[pes.cc] |= R_CC
    unplaced = 0

    def seed(ptss, r: int) -> None:
        nonlocal unplaced
        for p in np.asarray(ptss, np.int64):
            k = index.get(int(p) & common.PTS_MASK)
            if k is None:
                unplaced += 1
            else:
                reason[k] |= r

    lab = np.load(labels)
    lp = lab["pts"]
    seed(lp[lab["mb_nonzero"] > 0], R_DIFF)
    seed(lp[lab["clean_corrupt"]], R_CLEAN_CORRUPT)
    seed(lp[lab["is_corrupt"]], R_TRIM_LOST)
    seed(lab["vanished_pts"], R_VANISHED)
    seed(lab["unmatched_pts"], R_VANISHED)
    # Later pictures of a multi-picture PES carry derived PTS; they are seeded
    # through the first picture of their unit and excluded with it.
    first_of_unit: dict[int, int] = {}
    derived_by_unit: dict[int, list[int]] = {}
    if bits is not None:
        b = np.load(bits)
        bp, derived, unit = b["pts"], b["pts_derived"].astype(bool), b["unit_index"]
        for p, d, u in zip(bp, derived, unit):
            if not d:
                first_of_unit.setdefault(int(u), int(p))
            else:
                derived_by_unit.setdefault(int(u), []).append(int(p))
        unit_pts = np.array([first_of_unit.get(int(u), int(p)) for p, u in zip(bp, unit)], np.int64)
        seed(unit_pts[b["misref"].reshape(len(bp), -1).any(axis=1)], R_MISREF)
        seed(unit_pts[b["lost_rows"] > 0], R_TRIM_LOST)
    mask = expand(pes.coding_type, reason > 0)
    excluded = [int(p) for p in pes.pts[mask] if p >= 0]
    ex = set(excluded)
    for u, ds in derived_by_unit.items():
        if first_of_unit.get(u) in ex:
            excluded.extend(ds)
    excluded_arr = np.array(sorted(set(excluded)), np.int64)
    seeds = reason > 0
    counts = Counts(
        pes=len(pes.pts),
        seeds=int(seeds.sum()),
        by_reason={k: int(((reason & r) != 0).sum()) for k, r in REASONS.items()},
        excluded=len(excluded_arr),
        ranges=int(len(_ranges(mask))),
        unplaced=unplaced,
        cc_anomalies=pes.anomalies,
        cc_duplicates=pes.duplicates,
    )
    meta = {
        "tool": "m2vconceal_train.exclusion",
        **common.provenance(),
        "clean": common.file_info(clean),
        "bits": common.file_info(bits) if bits is not None else None,
        "labels": common.file_info(labels),
        "video_pid": pes.pid,
        "rule": "seed through the first P after the next non-seed I, decode order, inclusive",
        "reasons": REASONS,
        "counts": asdict(counts),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    w = common.NpzStreamWriter(out)
    try:
        w.put("excluded_pts", excluded_arr)
        w.put("seed_pts", pes.pts[seeds].astype(np.int64))
        w.put("seed_reason", reason[seeds])
        w.put("ranges", _ranges(mask))
        w.close(meta)
    except BaseException:
        w.abort()
        raise
    return meta


def selftest() -> None:
    """selftest checks the expansion rule on synthetic picture sequences."""
    I, P, B = PIC_I, PIC_P, PIC_B
    # Decode order of two open GOPs: I B B P B B P B B | I B B P B B
    t = np.array([I, B, B, P, B, B, P, B, B, I, B, B, P, B, B])
    cases = [
        # (name, seeds, expected excluded indices)
        ("none", [], []),
        ("P in first GOP reaches next GOP's leading B and its first P", [3], list(range(3, 13))),
        ("B seed", [7], list(range(7, 13))),
        ("seed on the closing P extends to the next P after the next I", [12], [12, 13, 14]),
        ("seeded I is skipped as the closing I", [3, 9], list(range(3, 15))),
        ("first picture", [0], list(range(0, 13))),
    ]
    for name, seeds, want in cases:
        s = np.zeros(len(t), bool)
        s[seeds] = True
        got = list(np.nonzero(expand(t, s))[0])
        assert got == want, f"{name}: got {got}, want {want}"
    r = _ranges(np.array([0, 1, 1, 0, 1, 0, 0, 1], bool))
    assert r.tolist() == [[1, 2], [4, 4], [7, 7]], r.tolist()
    # Header parsing on synthetic bytes.
    assert _picture_type(b"\x00\x00\x01\x00\x00\x10") == 2
    assert _pes_pts(b"\x00\x00\x01\xe0\x00\x00\x80\x80\x05" + bytes([0x21, 0x00, 0x01, 0x00, 0x01]), 0) == 0
    print(f"exclusion selftest: {len(cases) + 3} checks passed")


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mask pictures damaged in a clean recording itself.")
    parser.add_argument("--clean", type=Path, help="raw clean recording (TS)")
    parser.add_argument("--bits", type=Path, help="m2vcdata output for the tsfixer trim of the clean recording")
    parser.add_argument("--labels", type=Path, help="labels.py output: clean recording vs its trim")
    parser.add_argument("--out", type=Path, help="output exclusion.npz")
    parser.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    if not (args.clean and args.labels and args.out):
        parser.error("--clean, --labels and --out are required")
    common.setup_logging()
    meta = compute(args.clean, args.bits, args.labels, args.out)
    log.info("exclusion %s", meta["counts"])
    return 0


if __name__ == "__main__":
    sys.exit(_main())
