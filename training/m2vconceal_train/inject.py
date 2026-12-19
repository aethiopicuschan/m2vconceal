"""Inject reception-like packet loss into a clean transport stream.

Usage:
    python -m m2vconceal_train.inject --input rec.ts --output damaged.ts \\
        --schedule schedule.json --seed S --realisation K [--limit-seconds 600]
    python -m m2vconceal_train.inject match --damaged damaged.ts \\
        --schedule schedule.json [--ref srcts.json] [--trimmed trim.ts]

Whole mux packets are dropped (all PIDs alike, as in real reception), except
the PAT, the PMT and a PCR-only PID (see below). The stream is cut into
segments of 3-15 s and every segment gets one loss pattern. Each cut lies
at the start of an anchor (I/P) PES where every PES decoded after the cut
is displayed after every PES decoded before it (true at every anchor of a
regular GOP), and the segment's [pts_start, pts_end) is the
presentation-time range of exactly the PES that lie in its packet range:
pts_start is the largest PTS before the cut plus 1. Assigning pictures to
segments by PTS (evaluate.py) therefore gives the same result as assigning
them by the packets that were dropped; inject checks this and reports
violations in the schedule (pts_mismatched_pes, expected 0). This is exact
for PES timestamps; the derived PTS of a second picture inside one PES is
not checked. dts_start/dts_end hold the same cut on the decode-time axis
(DTS, else PTS). The patterns:

- srcts: the quasi-periodic loss of src.ts: after K received packets
  (K ~ round(N(period_mean, period_std))) a run of consecutive mux packets
  (all PIDs) is lost that holds V video packets, V drawn from
  burst_probabilities (V = 16 is invisible to the video CC). V rather than
  the mux run length is drawn so that the video damage does not depend on
  the share of non-video packets of a network. Rarely a drop has an odd V
  (odd_probability) or a second drop follows within the period
  (double_probability), as in short episodes of src.ts. Matched to src.ts
  by `match`.
- random: independent single-packet drops with probability p per packet.
- burst: a Gilbert-Elliott style process: bad-state runs start as a Poisson
  process (segment-level rate); a run is short (geometric, mean 8 packets)
  or, with probability long_probability, long (log-uniform 200-3000).
- picture: every video packet of 1-3 chosen video PES (types I/P/B drawn
  uniformly among those present) is dropped.
- pusi: the first (PUSI) video packet of 1-3 chosen PES is dropped.
- header2: the second video packet of 1-3 chosen I/P PES is dropped (the I
  picture header sits there when the sequence header carries matrices).
- clean: nothing is dropped.

Pattern layout: segments form blocks of 13 slots (7 srcts, clean, random,
burst, picture, pusi, header2), permuted per block with a generator seeded
by `seed` only, so segment boundaries and slot order are shared by all
realisations. Realisation K takes the slot shifted by 6 (K odd; a
Latin-square style rotation, K >= 2 additionally rotates by K // 2): slot
0 is srcts in both K=0 and K=1, slots 1-6 are srcts in one realisation and
get the six other patterns in the other, slots 7-12 the reverse. So srcts
has 7 of 13 slots (about 54 % of the time) in every realisation, as asked
("at least half"), and no segment gets the same non-srcts pattern twice.
Which of slots 1-6 or 7-12 is srcts in K=0 is chosen per block, greedily
in order of decreasing block imbalance, so that the srcts time of K=0 and
K=1 stays balanced; the schedule records both shares
(srcts_time_fraction_by_realisation). If a realisation still has less
than half srcts time (only seen on short inputs with one or two blocks),
its longest non-srcts segments become srcts until it has half
(srcts_fixups lists them). Pattern parameters are drawn per segment from a
generator seeded by (seed, K).

PAT, PMT and PCR-only PIDs are never dropped: src.ts shows no CC anomaly
on them (0 of about 2,800 PAT, 2,800 PMT and 4,900 PCR packets of the
analysed chunks, against about 35-120 per 1000 packets on the other SI and
audio PIDs), consistent with the recorder rewriting them for the recorded
service. This also lets a demultiplexer always find the program.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from m2vconceal_train import srcstats, tsio

try:  # The shared DATA path lives in common.py when that module is present.
    from m2vconceal_train.common import DATA  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - standalone use
    DATA = Path.home() / "tmp" / "m2vconceal-data"

CLOCK = 90_000
OTHER_PATTERNS = ("clean", "random", "burst", "picture", "pusi", "header2")
SLOTS = ("srcts",) * 7 + OTHER_PATTERNS
# Rotation between realisations: slot s gets SLOTS[(s + shift) % 13].
SHIFT = len(OTHER_PATTERNS)
# Minimum share of srcts time per realisation (user decision: at least half).
MIN_SRCTS = 0.5
PATTERNS = ("srcts", "clean", "random", "burst", "picture", "pusi", "header2")
WRITE_BLOCK = 1 << 18


@dataclass
class Params:
    """Default pattern parameters (the srcts ones are tuned against src.ts with `match`)."""

    # mean number of received packets between two srcts drops
    period_mean: float = 183.5
    # standard deviation of that number
    period_std: float = 2.0
    # video packets V lost by one srcts drop; the drop removes every mux
    # packet (all PIDs) from its start up to the V-th video packet
    burst_lengths: tuple[int, ...] = (13, 14, 15, 16, 17, 18)
    # probabilities of burst_lengths
    burst_probabilities: tuple[float, ...] = (0.005, 0.056, 0.196, 0.382, 0.286, 0.075)
    # probability that a srcts drop loses a number of video packets drawn uniformly from odd_lengths
    odd_probability: float = 0.008
    # range of odd srcts video packet counts (inclusive)
    odd_lengths: tuple[int, int] = (3, 12)
    # probability that a second regular drop follows a srcts drop within the same period
    double_probability: float = 0.016
    # per-packet drop probabilities of the random pattern (one per segment)
    random_probabilities: tuple[float, ...] = (1e-4, 1e-3)
    # range of burst-pattern run starts per second (log-uniform per segment)
    burst_rate: tuple[float, float] = (0.2, 2.0)
    # mean length of a short burst (geometric)
    burst_short_mean: float = 8.0
    # probability that a burst is long
    burst_long_probability: float = 0.1
    # range of long burst lengths (log-uniform)
    burst_long: tuple[int, int] = (200, 3000)
    # number of PES hit per segment by picture, pusi and header2
    pes_count: tuple[int, int] = (1, 3)
    # segment duration range in seconds
    segment_seconds: tuple[float, float] = (3.0, 15.0)


@dataclass
class Segment:
    """One schedule segment."""

    # segment number
    index: int
    # presentation-time range [pts_start, pts_end) on the unwrapped axis (90 kHz)
    pts_start: int
    pts_end: int
    # decode-time range [dts_start, dts_end) on the unwrapped axis (90 kHz)
    dts_start: int
    dts_end: int
    # input packet range [packet_start, packet_end)
    packet_start: int
    packet_end: int
    # video PES range [pes_start, pes_end)
    pes_start: int
    pes_end: int
    # slot of the block permutation (pattern = SLOTS[(slot + shift) % 13])
    slot: int
    # pattern name
    pattern: str = "clean"
    # parameters drawn for this segment
    params: dict = field(default_factory=dict)
    # packets dropped in this segment
    dropped: int = 0
    # output packet range [out_start, out_end) in the damaged file
    out_start: int = 0
    out_end: int = 0


def decode_time(v: tsio.VideoPES) -> np.ndarray:
    """Return a non-decreasing unwrapped decode-time axis per PES (DTS, else PTS)."""
    t = tsio.unwrap(np.where(v.dts >= 0, v.dts, v.pts))
    known = t >= 0
    if not known.any():
        raise ValueError("no video timestamps")
    first = int(t[known][0])
    t = np.where(known, t, first)
    return np.maximum.accumulate(t)


def presentation_time(v: tsio.VideoPES, t: np.ndarray) -> np.ndarray:
    """Return the PTS of every PES on the unwrapped axis of `t` (-1 where unknown)."""
    half = tsio.TIMESTAMP_WRAP // 2
    d = (v.pts - t + half) % tsio.TIMESTAMP_WRAP - half
    return np.where(v.pts >= 0, t + d, -1)


def make_segments(t: np.ndarray, v: tsio.VideoPES, n: int, seed: int, p: Params) -> list[Segment]:
    """Cut the stream into segments of random duration (shared by all realisations).

    Durations are drawn on the decode-time axis; each cut is moved forward to
    the next anchor (I/P) PES before which every known PTS is smaller than
    every known PTS from it on, so that the PTS ranges are exact (module
    doc). The PTS condition holds at every anchor of a regular GOP; it
    skips the rare irregular spots of a broadcast (for example a B picture
    sent after an I picture but displayed before the preceding P).
    """
    rng = np.random.default_rng([seed, 0x5E6])
    m = len(v)
    pts = presentation_time(v, t)
    lo, hi = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    # Running maximum of the known PTS before each PES, minimum from it on.
    runmax = np.maximum.accumulate(np.where(pts >= 0, pts, lo))
    sufmin = np.minimum.accumulate(np.where(pts >= 0, pts, hi)[::-1])[::-1]
    before = np.concatenate([[lo], runmax[:-1]])
    anchor = np.flatnonzero(((v.ptype == tsio.PICTURE_I) | (v.ptype == tsio.PICTURE_P)) & (before < sufmin))
    t0, t1 = int(t[0]), int(t[-1])
    bound = t0
    cuts = [0]
    while True:
        bound += int(rng.uniform(*p.segment_seconds) * CLOCK)
        if bound >= t1:
            break
        k = int(np.searchsorted(t, bound))
        j = int(np.searchsorted(anchor, k))
        if j == len(anchor):
            break
        if int(anchor[j]) > cuts[-1]:
            cuts.append(int(anchor[j]))
    cuts.append(m)
    known = pts[pts >= 0]
    first_pts = int(known.min()) if len(known) else t0
    last_pts = int(known.max()) + 1 if len(known) else t1 + 1

    def pts_at(k: int) -> int:
        return first_pts if k == 0 else last_pts if k == m else max(first_pts, int(runmax[k - 1]) + 1)

    segs = []
    for j in range(len(cuts) - 1):
        a, b = cuts[j], cuts[j + 1]
        ps = 0 if j == 0 else int(v.start[a])
        pe = n if b == m else int(v.start[b])
        dts_end = int(t[b]) if b < m else t1 + 1
        segs.append(Segment(len(segs), pts_at(a), pts_at(b), int(t[a]), dts_end, ps, pe, a, b, 0))
    blocks = (len(segs) + len(SLOTS) - 1) // len(SLOTS)
    for b in range(blocks):
        perm = rng.permutation(len(SLOTS))
        for k, s in enumerate(segs[b * len(SLOTS) : (b + 1) * len(SLOTS)]):
            s.slot = int(perm[k])
    return segs


def _flips(segs: list[Segment]) -> list[int]:
    """Choose per block which half (slots 1-6 or 7-12) is srcts in K=0, balancing srcts time.

    Blocks are visited in order of decreasing imbalance (greedy number
    partitioning), ties by block number, so the choice is deterministic.
    """
    durs = []
    for b in range(0, len(segs), len(SLOTS)):
        block = segs[b : b + len(SLOTS)]
        durs.append(sum(s.pts_end - s.pts_start for s in block if 1 <= s.slot <= SHIFT)
                    - sum(s.pts_end - s.pts_start for s in block if s.slot > SHIFT))
    flips = [0] * len(durs)
    balance = 0
    for i in sorted(range(len(durs)), key=lambda i: (-abs(durs[i]), i)):
        flips[i] = 1 if balance * durs[i] > 0 else 0
        balance += -durs[i] if flips[i] else durs[i]
    return flips


def patterns_for(segs: list[Segment], realisation: int, min_srcts: float = MIN_SRCTS) -> list[str]:
    """Return the pattern of every segment for realisation K (see the module doc).

    If the rotation leaves srcts below `min_srcts` of the time (possible on
    short inputs with few blocks), the longest non-srcts segments of this
    realisation become srcts until the share is reached (see fixups()).
    """
    out = rotated(segs, realisation)
    for j in fixups(segs, out, min_srcts):
        out[j] = "srcts"
    return out


def rotated(segs: list[Segment], realisation: int) -> list[str]:
    """Return the pattern of every segment given by the slot rotation alone."""
    flips = _flips(segs)
    out = []
    for s in segs:
        flip = flips[s.index // len(SLOTS)]
        shift = SHIFT * ((realisation + flip) % 2) + realisation // 2
        out.append(SLOTS[(s.slot + shift) % len(SLOTS)])
    return out


def fixups(segs: list[Segment], names: list[str], min_srcts: float = MIN_SRCTS) -> list[int]:
    """Return the segments (longest first, ties by index) to turn into srcts to reach `min_srcts`."""
    total = sum(s.pts_end - s.pts_start for s in segs)
    have = sum(s.pts_end - s.pts_start for s, x in zip(segs, names) if x == "srcts")
    out = []
    order = sorted((j for j, x in enumerate(names) if x != "srcts"),
                   key=lambda j: (-(segs[j].pts_end - segs[j].pts_start), j))
    for j in order:
        if have >= min_srcts * total:
            break
        out.append(j)
        have += segs[j].pts_end - segs[j].pts_start
    return out


def assign_patterns(segs: list[Segment], realisation: int) -> None:
    """Assign the patterns of realisation K to the segments."""
    for s, name in zip(segs, patterns_for(segs, realisation), strict=True):
        s.pattern = name


def time_fraction(segs: list[Segment], names: list[str], pattern: str) -> float:
    """Return the share of presentation time of `pattern` given per-segment pattern names."""
    total = sum(s.pts_end - s.pts_start for s in segs)
    return sum(s.pts_end - s.pts_start for s, x in zip(segs, names) if x == pattern) / total if total else 0.0


def pts_mismatches(segs: list[Segment], v: tsio.VideoPES, t: np.ndarray) -> int:
    """Count PES whose PTS falls outside the PTS range of the segment that holds its packets."""
    pts = presentation_time(v, t)
    bad = 0
    for s in segs:
        x = pts[s.pes_start : s.pes_end]
        x = x[x >= 0]
        bad += int(np.sum((x < s.pts_start) | (x >= s.pts_end)))
    return bad


def _choose_pes(rng: np.random.Generator, v: tsio.VideoPES, s: Segment, count: int, types: tuple[int, ...]) -> list[int]:
    """Choose `count` distinct PES inside the segment, picture types drawn uniformly."""
    inside = np.arange(s.pes_start, s.pes_end)
    chosen: list[int] = []
    for _ in range(count):
        avail = [t for t in types if np.any(v.ptype[inside] == t)]
        if not avail:
            break
        t = avail[int(rng.integers(len(avail)))]
        cand = [int(k) for k in inside[v.ptype[inside] == t] if int(k) not in chosen]
        if cand:
            chosen.append(cand[int(rng.integers(len(cand)))])
    return chosen


def _video_packets(v: tsio.VideoPES, k: int) -> np.ndarray:
    """Return the mux indices of the video packets of PES k."""
    first = v.video_position(int(v.start[k]))
    return v.video_index[first : first + int(v.packets[k])]


def drop_segment(rng: np.random.Generator, s: Segment, v: tsio.VideoPES, drop: np.ndarray, p: Params, seconds: float) -> None:
    """Mark the packets of one segment to drop and record the drawn parameters."""
    a, b = s.packet_start, s.packet_end
    n = b - a
    if s.pattern == "srcts":
        lengths = np.asarray(p.burst_lengths)
        probs = np.asarray(p.burst_probabilities, dtype=float)
        probs = probs / probs.sum()
        vidx = v.video_index

        def window(start: int, video: int) -> int:
            """Return the end of the mux window from `start` that holds `video` video packets."""
            k = v.video_position(start) + video - 1
            return min(b, int(vidx[k]) + 1) if k < len(vidx) else b

        pos = a + int(rng.integers(0, int(p.period_mean) + 1))
        runs = odd = double = 0
        while pos < b:
            if rng.random() < p.odd_probability:
                length = int(rng.integers(p.odd_lengths[0], p.odd_lengths[1] + 1))
                odd += 1
            else:
                length = int(rng.choice(lengths, p=probs))
            end = window(pos, length)
            drop[pos:end] = True
            runs += 1
            gap = max(1, int(round(rng.normal(p.period_mean, p.period_std))))
            if rng.random() < p.double_probability:
                # src.ts shows short episodes with an extra drop inside a period.
                extra = end + int(rng.integers(1, gap))
                if extra < b:
                    drop[extra : window(extra, int(rng.choice(lengths, p=probs)))] = True
                double += 1
            pos = end + gap
        s.params = {"period_mean": p.period_mean, "period_std": p.period_std,
                    "burst_lengths": list(p.burst_lengths), "burst_probabilities": list(p.burst_probabilities),
                    "odd_probability": p.odd_probability, "double_probability": p.double_probability,
                    "runs": runs, "odd_runs": odd, "double_runs": double}
    elif s.pattern == "random":
        prob = float(rng.choice(p.random_probabilities))
        idx = a + rng.choice(n, size=rng.binomial(n, prob), replace=False)
        drop[idx] = True
        s.params = {"probability": prob}
    elif s.pattern == "burst":
        rate = float(np.exp(rng.uniform(np.log(p.burst_rate[0]), np.log(p.burst_rate[1]))))
        runs = rng.poisson(rate * seconds)
        starts = np.sort(rng.integers(a, b, size=runs))
        lengths = []
        for st in starts.tolist():
            if rng.random() < p.burst_long_probability:
                lo, hi = p.burst_long
                length = int(round(np.exp(rng.uniform(np.log(lo), np.log(hi)))))
            else:
                length = int(rng.geometric(1.0 / p.burst_short_mean))
            drop[st : min(b, st + length)] = True
            lengths.append(length)
        s.params = {"rate_per_second": rate, "lengths": lengths}
    elif s.pattern in ("picture", "pusi", "header2"):
        count = int(rng.integers(p.pes_count[0], p.pes_count[1] + 1))
        types = (tsio.PICTURE_I, tsio.PICTURE_P) if s.pattern == "header2" else (tsio.PICTURE_I, tsio.PICTURE_P, tsio.PICTURE_B)
        chosen = _choose_pes(rng, v, s, count, types)
        hit = []
        for k in chosen:
            pkts = _video_packets(v, k)
            sel = pkts if s.pattern == "picture" else pkts[:1] if s.pattern == "pusi" else pkts[1:2]
            drop[sel] = True
            hit.append({"pts": int(v.pts[k]), "type": tsio.PICTURE_TYPE_NAMES[int(v.ptype[k])], "packets": int(len(sel))})
        s.params = {"pes": hit}
    s.dropped = int(drop[a:b].sum())


def protected_pids(pk: np.ndarray, limit: int = 200_000) -> list[int]:
    """Return the PIDs that are never dropped: PAT, PMTs and PCR PIDs that carry no stream."""
    prog = tsio.find_program(pk, limit)
    streams = {pid for _, pid in prog.streams}
    pcr = [pid for pid in prog.pcr_pids if pid not in streams and pid != tsio.NULL_PID]
    return sorted({tsio.PAT_PID, *prog.pmt_pids, *pcr})


def unprotect(pk: np.ndarray, drop: np.ndarray, pids: list[int]) -> None:
    """Clear the drop mark of every packet on one of `pids`."""
    idx = np.flatnonzero(drop)
    for a in range(0, len(idx), WRITE_BLOCK):
        part = idx[a : a + WRITE_BLOCK]
        rows = pk[part]
        pid = ((rows[:, 1].astype(np.uint16) & 0x1F) << 8) | rows[:, 2]
        drop[part[np.isin(pid, pids)]] = False


def inject(input_path: Path, output: Path, schedule: Path, seed: int, realisation: int,
           limit_seconds: float | None = None, p: Params | None = None) -> dict:
    """Write a damaged copy of `input_path` and its schedule JSON; return the schedule."""
    p = p or Params()
    started = time.monotonic()
    pk = tsio.open_packets(input_path)
    n_total = len(pk)
    v = tsio.video_pes(pk)
    t = decode_time(v)
    n = n_total
    if limit_seconds is not None:
        cut = int(np.searchsorted(t, t[0] + int(limit_seconds * CLOCK)))
        if cut < len(v):
            n = int(v.start[cut])
            keep_pes = np.arange(len(v)) < cut
            v = tsio.VideoPES(v.pid, v.start[keep_pes], np.minimum(v.end[keep_pes], n), v.packets[keep_pes],
                              v.pts[keep_pes], v.dts[keep_pes], v.ptype[keep_pes],
                              v.video_index[: v.video_position(n)])
            # The last PES ends at the cut; recount its packets.
            if len(v):
                v.packets[-1] = int(np.sum(v.video_index >= v.start[-1]))
            t = t[:cut]
    segs = make_segments(t, v, n, seed, p)
    assign_patterns(segs, realisation)
    mismatched = pts_mismatches(segs, v, t)
    if mismatched:
        print(f"warning: {mismatched} video PES lie outside the PTS range of their segment", file=sys.stderr)
    srcts_share = {k: time_fraction(segs, patterns_for(segs, k), "srcts") for k in (0, 1)}
    fixed = fixups(segs, rotated(segs, realisation))
    rng = np.random.default_rng([seed, realisation, 0xD0])
    drop = np.zeros(n, dtype=bool)
    for s in segs:
        drop_segment(rng, s, v, drop, p, (s.pts_end - s.pts_start) / CLOCK)
    keep_pids = protected_pids(np.asarray(pk[: min(n, 200_000)]))
    unprotect(pk, drop, keep_pids)
    removed = 0
    for s in segs:
        s.dropped = int(drop[s.packet_start : s.packet_end].sum())
        # Segments are contiguous from packet 0, so the output range follows from the drops before.
        s.out_start = s.packet_start - removed
        removed += s.dropped
        s.out_end = s.packet_end - removed
    output.parent.mkdir(parents=True, exist_ok=True)
    per_pid: dict[int, int] = {}
    with open(output, "wb") as f:
        for a in range(0, n, WRITE_BLOCK):
            block = np.asarray(pk[a : min(n, a + WRITE_BLOCK)])
            d = drop[a : a + len(block)]
            f.write(block[~d].tobytes())
            if d.any():
                pid = ((block[d, 1].astype(np.uint16) & 0x1F) << 8) | block[d, 2]
                for q, c in zip(*np.unique(pid, return_counts=True)):
                    per_pid[int(q)] = per_pid.get(int(q), 0) + int(c)
    names = [s.pattern for s in segs]
    frac = {name: time_fraction(segs, names, name) for name in PATTERNS}
    out = {
        "input": input_path.name,
        "input_packets": n_total,
        "input_bytes": n_total * tsio.PACKET_SIZE,
        "used_packets": n,
        "output_packets": n - removed,
        "limit_seconds": limit_seconds,
        "seed": seed,
        "realisation": realisation,
        "video_pid": v.pid,
        "time_axis": ("pts_start/pts_end: video presentation time, exact per PES (cuts at anchor PES); "
                      "dts_start/dts_end: video decode time (DTS, else PTS); 90 kHz, 33-bit wrapped values, "
                      "end exclusive"),
        "pts_mismatched_pes": mismatched,
        "protected_pids": [hex(x) for x in keep_pids],
        "slots": list(SLOTS),
        "defaults": {k: (list(x) if isinstance(x, tuple) else x) for k, x in vars(p).items()},
        "dropped_total": removed,
        "dropped_per_pid": {hex(k): c for k, c in sorted(per_pid.items())},
        "time_fraction": frac,
        "srcts_time_fraction_by_realisation": {str(k): x for k, x in srcts_share.items()},
        "srcts_fixups": fixed,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "segments": [
            {
                "index": s.index,
                "pts_start": tsio.wrap(s.pts_start),
                "pts_end": tsio.wrap(s.pts_end),
                "dts_start": tsio.wrap(s.dts_start),
                "dts_end": tsio.wrap(s.dts_end),
                "packet_start": s.packet_start,
                "packet_end": s.packet_end,
                "out_packet_start": s.out_start,
                "out_packet_end": s.out_end,
                "pes_start": s.pes_start,
                "pes_end": s.pes_end,
                "pattern": s.pattern,
                "params": s.params,
                "dropped": s.dropped,
            }
            for s in segs
        ],
    }
    schedule.parent.mkdir(parents=True, exist_ok=True)
    schedule.write_text(json.dumps(out, indent=1) + "\n")
    return out


def match(damaged: list[Path], schedule: list[Path], ref: Path, pattern: str = "srcts",
          trimmed: list[Path] | None = None) -> dict:
    """Compare the CC statistics of the `pattern` segments of damaged files with src.ts.

    Statistics are pooled over all (damaged, schedule) pairs; `trimmed`, if
    given, holds the tsfixer trim output of each damaged file in the same order.
    """
    c = srcstats.empty_counts()
    nseg = 0
    for path, sched in zip(damaged, schedule, strict=True):
        sch = json.loads(sched.read_text())
        segs = [s for s in sch["segments"] if s["pattern"] == pattern]
        nseg += len(segs)
        for s in segs:
            pk = np.asarray(tsio.open_packets(path, s["out_packet_start"], s["out_packet_end"] - s["out_packet_start"]))
            if len(pk):
                srcstats.accumulate(c, pk, sch["video_pid"])
    got = srcstats.summarise(c)
    want = json.loads(ref.read_text())
    rows = []

    def add(name: str, a: float | None, b: float | None) -> None:
        rel = None if a in (None, 0) or b is None else (b - a) / a
        rows.append({"metric": name, "src": a, "injected": b, "relative": rel})

    for q in srcstats.PERCENTILES:
        add(f"spacing p{q}", want["spacing_percentiles"][f"p{q}"], got["spacing_percentiles"][f"p{q}"])
    for q in srcstats.PERCENTILES:
        add(f"video spacing p{q}", want["video_spacing_percentiles"][f"p{q}"], got["video_spacing_percentiles"][f"p{q}"])
    for k in range(4):
        add(f"video spacing x{k}", want["video_spacing_multiples"][k], got["video_spacing_multiples"][k])
    main = ("1", "2", "14", "15")
    for k in main:
        add(f"lost mod16 = {k}", want["video_lost_mod16_histogram"][k], got["video_lost_mod16_histogram"][k])
    other = [str(k) for k in range(1, 16) if str(k) not in main]
    add("lost mod16 other", sum(want["video_lost_mod16_histogram"][k] for k in other),
        sum(got["video_lost_mod16_histogram"][k] for k in other))
    add("events per 100k packets", want["events_per_100k_packets"], got["events_per_100k_packets"])
    add("video lost permille (mod 16)", want["video_lost_mod16_permille"], got["video_lost_mod16_permille"])
    for t in ("I", "P", "B"):
        add(f"PES hit {t}", want["pes_hit_fraction"][t], got["pes_hit_fraction"][t])
    out = {"pattern": pattern, "segments": nseg, "comparison": rows, "injected": got}
    if trimmed:
        lost: dict[str, list[int]] = {"I": [], "P": [], "B": []}
        for path, sched in zip(trimmed, schedule, strict=True):
            sch = json.loads(sched.read_text())
            # Older schedules had decode-time pts_* and no dts_*.
            ranges = [(s.get("dts_start", s["pts_start"]), s.get("dts_end", s["pts_end"]))
                      for s in sch["segments"] if s["pattern"] == pattern]
            for name, x in srcstats.lost_rows(path, time_ranges=ranges).items():
                lost[name].extend(x)
        out["rows_by_type"] = srcstats.summarise_rows(lost)
        if "rows_by_type" in want:
            for t in ("I", "P", "B"):
                add(f"pictures losing rows {t}", want["rows_by_type"][t]["losing_rows_fraction"],
                    out["rows_by_type"][t]["losing_rows_fraction"])
                add(f"mean lost rows {t} (when losing)", want["rows_by_type"][t]["mean_lost_rows_when_losing"],
                    out["rows_by_type"][t]["mean_lost_rows_when_losing"])
    return out


def _print_match(res: dict) -> None:
    """Print the match comparison as a table."""
    print(f"pattern {res['pattern']}: {res['segments']} segments")
    print(f"{'metric':32s} {'src.ts':>10s} {'injected':>10s} {'rel':>8s}")
    for r in res["comparison"]:
        a = "-" if r["src"] is None else f"{r['src']:.4g}"
        b = "-" if r["injected"] is None else f"{r['injected']:.4g}"
        rel = "-" if r["relative"] is None else f"{100 * r['relative']:+.1f}%"
        print(f"{r['metric']:32s} {a:>10s} {b:>10s} {rel:>8s}")
    if "rows_by_type" in res:
        print(json.dumps(res["rows_by_type"], indent=1))


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (`match` as first argument selects the comparison)."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["match"]:
        ap = argparse.ArgumentParser(prog="inject match", description="Compare injected loss with src.ts statistics.")
        ap.add_argument("--damaged", type=Path, nargs="+", required=True, help="damaged TS files written by inject")
        ap.add_argument("--schedule", type=Path, nargs="+", required=True, help="schedule JSON of each damaged file")
        ap.add_argument("--ref", type=Path, default=DATA / "srcstats" / "srcts.json", help="src.ts statistics JSON")
        ap.add_argument("--pattern", default="srcts", choices=PATTERNS, help="segments to analyse")
        ap.add_argument("--trimmed", type=Path, nargs="+", default=None,
                        help="optional tsfixer trim output of each damaged file, to count lost slice rows")
        ap.add_argument("--output", type=Path, default=None, help="optional JSON output")
        args = ap.parse_args(argv[1:])
        res = match(args.damaged, args.schedule, args.ref, args.pattern, args.trimmed)
        _print_match(res)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(res, indent=1) + "\n")
        return
    ap = argparse.ArgumentParser(prog="inject", description="Inject reception-like packet loss into a TS file.")
    ap.add_argument("--input", type=Path, required=True, help="clean TS file")
    ap.add_argument("--output", type=Path, required=True, help="damaged TS file to write")
    ap.add_argument("--schedule", type=Path, required=True, help="schedule JSON to write")
    ap.add_argument("--seed", type=int, required=True, help="seed (shared by all realisations of a recording)")
    ap.add_argument("--realisation", type=int, default=0, help="realisation number K")
    ap.add_argument("--limit-seconds", type=float, default=None, help="only use the first N seconds of video")
    args = ap.parse_args(argv)
    res = inject(args.input, args.output, args.schedule, args.seed, args.realisation, args.limit_seconds)
    print(json.dumps({k: res[k] for k in ("input_packets", "used_packets", "output_packets", "dropped_total",
                                          "time_fraction", "elapsed_seconds")}, indent=1))


if __name__ == "__main__":
    main()
