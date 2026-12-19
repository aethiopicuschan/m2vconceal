"""Continuity-counter loss statistics of a transport stream.

Used to characterise the real reception damage of src.ts and to check that
injected damage looks the same through the same lens.

Definitions
-----------
Anomaly: a packet on a PID (null PID excluded) whose continuity counter
breaks the rules, classified as tsfixer pkg/ts/continuity.go classify()
does with the bytes compared ("verified" duplicates): a repeated CC with
identical header and payload is a duplicate; a repeated CC with different
bytes is a loss of 15; otherwise a loss of (CC - last - 1) mod 16 (for
packets without payload, (CC - last) mod 16). A signalled
discontinuity_indicator excuses the jump. The counter state after any
packet equals that packet's CC, so the check is vectorised per PID.

Loss interval: an anomaly on packet b whose previous packet on the same
PID is a means packets were lost somewhere in the mux gap (a, b).

Event: one drop of consecutive mux packets produces an anomaly on every PID
that lost at least one packet, each at the first packet of that PID received
after the drop. Anomalies are clustered into events greedily in order of b:
an anomaly joins the current event if its loss interval overlaps the
event's common interval; otherwise it opens a new event. The event position
is the smallest b of its anomalies (the first packet received after the
drop on the densest PID), and spacing is the difference of consecutive
event positions within one analysed range.

PES hit: a video anomaly is charged to the PES that holds the last video
packet received before it (the PES the lost bytes are appended to by a
demultiplexer).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from m2vconceal_train import tsio

try:  # The shared DATA path lives in common.py when that module is present.
    from m2vconceal_train.common import DATA  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - standalone use
    DATA = Path.home() / "tmp" / "m2vconceal-data"

PERCENTILES = (5, 10, 25, 50, 75, 90, 95)
SRC_TS = Path.home() / "tmp" / "src.ts"
TSFIXER_BIN = DATA / "bin" / "tsfixer"
TRIM_COMMAND = "tsfixer --video trim --audio none -w -i <in> -o <out>"


@dataclass
class Anomalies:
    """CC anomalies of a packet range (one entry per anomaly, sorted by position)."""

    # mux packet index of the anomalous packet (first received after the loss)
    position: np.ndarray
    # mux packet index of the previous packet on the same PID
    previous: np.ndarray
    # PID
    pid: np.ndarray
    # lost packets modulo 16 (1..15); 0 for duplicates
    lost: np.ndarray
    # the packet is a byte-identical duplicate of the previous one
    duplicate: np.ndarray


def _same_packet(a: np.ndarray, b: np.ndarray) -> bool:
    """Port of tsfixer samePacket: header bytes, adaptation length and payload equal."""
    if not np.array_equal(a[:4], b[:4]):
        return False
    off = 4
    if a[3] & 0x20:
        if a[4] != b[4]:
            return False
        off = 5 + int(a[4])
    return off <= tsio.PACKET_SIZE and bool(np.array_equal(a[off:], b[off:]))


def anomalies(pk: np.ndarray) -> Anomalies:
    """Classify the continuity counters of every non-null PID in `pk`."""
    h = tsio.headers(pk)
    ok = h.sync & ~h.tei & (h.pid != tsio.NULL_PID)
    idx = np.flatnonzero(ok)
    pid = h.pid[idx]
    order = np.lexsort((idx, pid))
    idx, pid = idx[order], pid[order]
    cc = h.cc[idx].astype(np.int16)
    pay = h.has_payload[idx]
    disc = h.discontinuity[idx]
    same_pid = np.zeros(len(idx), dtype=bool)
    same_pid[1:] = pid[1:] == pid[:-1]
    prev_cc = np.zeros(len(idx), dtype=np.int16)
    prev_cc[1:] = cc[:-1]
    repeat = same_pid & (cc == prev_cc)
    dup = np.zeros(len(idx), dtype=bool)
    for k in np.flatnonzero(repeat & pay):
        dup[k] = _same_packet(pk[idx[k - 1]], pk[idx[k]])
    lost = np.where(pay, (cc - prev_cc - 1) & 0x0F, (cc - prev_cc) & 0x0F)
    lost = np.where(repeat & pay & ~dup, 15, lost)
    anomalous = same_pid & ~disc & ((lost != 0) | dup)
    lost = np.where(dup, 0, lost)
    k = np.flatnonzero(anomalous)
    prev_idx = np.zeros(len(idx), dtype=np.int64)
    prev_idx[1:] = idx[:-1]
    order = np.argsort(idx[k], kind="stable")
    k = k[order]
    return Anomalies(
        position=idx[k].astype(np.int64),
        previous=prev_idx[k],
        pid=pid[k].astype(np.int32),
        lost=lost[k].astype(np.int8),
        duplicate=dup[k],
    )


def events(a: Anomalies) -> np.ndarray:
    """Cluster loss anomalies (duplicates excluded) into drop events; return event positions."""
    keep = ~a.duplicate
    lo_all = a.previous[keep] + 1
    hi_all = a.position[keep]
    out: list[int] = []
    lo = hi = -1
    first = -1
    for l, h in zip(lo_all.tolist(), hi_all.tolist()):
        if out and l <= hi:
            lo = max(lo, l)
            hi = min(hi, h)
            continue
        first = h
        lo, hi = l, h
        out.append(first)
    return np.asarray(out, dtype=np.int64)


def ranges_mask(n: int, ranges: list[tuple[int, int]] | None) -> np.ndarray:
    """Return a boolean mask of length n that is true inside the given half-open ranges."""
    if ranges is None:
        return np.ones(n, dtype=bool)
    m = np.zeros(n, dtype=bool)
    for s, e in ranges:
        m[max(0, s) : max(0, min(n, e))] = True
    return m


@dataclass
class Counts:
    """Raw counts accumulated over analysed ranges (merged before summarising)."""

    # packets analysed
    packets: int
    # video packets analysed
    video_packets: int
    # event spacings (packets)
    spacing: list[np.ndarray]
    # spacings between consecutive video loss anomalies (packets)
    video_spacing: list[np.ndarray]
    # number of loss events
    events: int
    # histogram of video lost mod 16 (index 0 counts duplicates)
    video_lost: np.ndarray
    # anomalies per PID
    per_pid: dict[int, int]
    # duplicates over all PIDs
    duplicates: int
    # video PES counted per picture type name
    pes_total: dict[str, int]
    # video PES with at least one anomaly per picture type name
    pes_hit: dict[str, int]


def empty_counts() -> Counts:
    """Return zeroed counts."""
    names = list(tsio.PICTURE_TYPE_NAMES.values())
    return Counts(0, 0, [], [], 0, np.zeros(16, dtype=np.int64), {}, 0, dict.fromkeys(names, 0), dict.fromkeys(names, 0))


def accumulate(c: Counts, pk: np.ndarray, vpid: int, ranges: list[tuple[int, int]] | None = None) -> None:
    """Add the statistics of `pk` (optionally restricted to packet ranges) to `c`."""
    a = anomalies(pk)
    v = tsio.video_pes(pk, vpid)
    inside = ranges_mask(len(pk), ranges)
    # Anomalies count only if their whole loss interval lies inside a range.
    sel = inside[a.position] & inside[np.minimum(a.previous + 1, len(pk) - 1)]
    a = Anomalies(a.position[sel], a.previous[sel], a.pid[sel], a.lost[sel], a.duplicate[sel])
    c.packets += int(inside.sum())
    c.video_packets += int(inside[v.video_index].sum())
    ev = events(a)
    # Spacing only between events of the same contiguous range.
    rid = np.cumsum(np.diff(np.concatenate([[0], inside.astype(np.int8)])) == 1)
    if len(ev) > 1:
        same = rid[ev[1:]] == rid[ev[:-1]]
        c.spacing.append(np.diff(ev)[same])
    c.events += len(ev)
    video = a.pid == vpid
    vpos = a.position[video & ~a.duplicate]
    if len(vpos) > 1:
        c.video_spacing.append(np.diff(vpos)[rid[vpos[1:]] == rid[vpos[:-1]]])
    c.video_lost += np.bincount(a.lost[video].astype(np.int64), minlength=16)
    for p, n in zip(*np.unique(a.pid, return_counts=True)):
        c.per_pid[int(p)] = c.per_pid.get(int(p), 0) + int(n)
    c.duplicates += int(a.duplicate.sum())
    # PES are counted if they start inside a range and are complete in the chunk.
    complete = np.arange(len(v)) < len(v) - 1
    pes_in = inside[v.start] & complete
    hit = np.zeros(len(v), dtype=bool)
    owner = v.owner(a.previous[video & ~a.duplicate])
    hit[owner[owner >= 0]] = True
    for t, name in tsio.PICTURE_TYPE_NAMES.items():
        m = pes_in & (v.ptype == t)
        c.pes_total[name] += int(m.sum())
        c.pes_hit[name] += int((m & hit).sum())


def summarise(c: Counts) -> dict:
    """Turn accumulated counts into the JSON statistics record."""
    sp = np.concatenate(c.spacing) if c.spacing else np.zeros(0, dtype=np.int64)
    lost = c.video_lost.astype(float)
    nloss = lost[1:].sum()
    hist = {str(k): (lost[k] / nloss if nloss else 0.0) for k in range(1, 16)}
    frac = {
        name: (c.pes_hit[name] / c.pes_total[name] if c.pes_total[name] else None)
        for name in ("I", "P", "B")
    }
    vsp = np.concatenate(c.video_spacing) if c.video_spacing else np.zeros(0, dtype=np.int64)
    single = vsp[(vsp >= 160) & (vsp < 210)]
    period = float(np.median(single)) if len(single) else 0.0
    multiples = np.bincount(np.rint(vsp / period).astype(np.int64), minlength=8)[:8] if period else np.zeros(8)
    spacing_hist_edges = [0, 50, 100, 150, 170, 175, 180, 185, 190, 195, 200, 250, 300, 350, 400, 500, 600, 1000, 1 << 40]
    sh, _ = np.histogram(sp, bins=spacing_hist_edges)
    return {
        "packets": c.packets,
        "video_packets": c.video_packets,
        "events": c.events,
        "events_per_100k_packets": 1e5 * c.events / c.packets if c.packets else 0.0,
        "spacing_percentiles": {f"p{q}": float(np.percentile(sp, q)) if len(sp) else None for q in PERCENTILES},
        "spacing_mean": float(sp.mean()) if len(sp) else None,
        "spacing_histogram": {"edges": spacing_hist_edges[:-1], "fraction": (sh / max(1, len(sp))).tolist()},
        "video_spacing_percentiles": {f"p{q}": float(np.percentile(vsp, q)) if len(vsp) else None for q in PERCENTILES},
        "video_spacing_single_period": {
            "median": period,
            "mean": float(single.mean()) if len(single) else None,
            "std": float(single.std()) if len(single) else None,
        },
        "video_spacing_multiples": (multiples / max(1, len(vsp))).tolist(),
        "video_anomalies": int(nloss),
        "video_duplicates": int(lost[0]),
        "video_lost_mod16_histogram": hist,
        "video_lost_mod16_permille": 1000 * float((np.arange(16) * lost).sum()) / c.video_packets if c.video_packets else 0.0,
        "anomalies_per_pid": {hex(k): v for k, v in sorted(c.per_pid.items())},
        "duplicates": c.duplicates,
        "pes_total": c.pes_total,
        "pes_hit": c.pes_hit,
        "pes_hit_fraction": frac,
    }


def chunk_starts(total: int, chunks: int, size: int) -> list[int]:
    """Return evenly spread chunk start packets (head to tail) for a file of `total` packets."""
    if chunks <= 1 or total <= size:
        return [0]
    return [int(round(i * (total - size) / (chunks - 1))) for i in range(chunks)]


def file_stats(path: Path, chunks: int, chunk_mb: float) -> dict:
    """Compute statistics over `chunks` spread chunks of `chunk_mb` MB of a TS file."""
    total = tsio.packet_count(path)
    size = int(chunk_mb * 1e6) // tsio.PACKET_SIZE
    c = empty_counts()
    vpid = None
    starts = chunk_starts(total, chunks, size)
    for s in starts:
        pk = tsio.open_packets(path, s, size)
        if vpid is None:
            vpid = tsio.find_video_pid(pk)
        accumulate(c, np.asarray(pk), vpid)
    out = summarise(c)
    out["source"] = {"file": path.name, "packets": total, "chunk_starts": starts, "chunk_packets": size, "video_pid": hex(vpid or 0)}
    return out


def lost_rows_packets(pk: np.ndarray, time_ranges: list[tuple[int, int]] | None = None) -> dict[str, list[int]]:
    """Return the number of missing slice rows of every picture per type in a (trimmed) TS.

    A row counts as present if any slice with its start code survives. If
    `time_ranges` is given (33-bit video decode-time ranges [start, end),
    see the dts_start/dts_end keys of an inject.py schedule), only pictures
    whose PES decode time (DTS, else PTS) lies inside a range are counted
    (wrap-aware). The first and last picture are skipped (cut by the range
    boundaries). Pictures that vanished entirely (no slice left, so tsfixer
    trim also dropped the header) are not seen.
    """
    v = tsio.video_pes(pk)
    t_dec = np.where(v.dts >= 0, v.dts, v.pts)
    lost: dict[str, list[int]] = {"I": [], "P": [], "B": []}
    w = tsio.TIMESTAMP_WRAP
    held = None
    count = 0
    for pic in tsio.video_es_pictures(pk, v.pid):
        # Hold one picture back so that the last one is never counted.
        prev, held = held, pic
        count += 1
        if prev is None or count == 2:
            continue
        pes, t, vsize, rows, _ = prev
        name = tsio.PICTURE_TYPE_NAMES.get(t, "unknown")
        if name not in lost or vsize == 0 or pes < 0:
            continue
        if time_ranges is not None:
            td = int(t_dec[pes])
            if td < 0 or not any((td - s) % w < (e - s) % w for s, e in time_ranges):
                continue
        h = tsio.mb_height(vsize)
        lost[name].append(h - len([r for r in rows if r < h]))
    return lost


def lost_rows(path: Path, start: int = 0, count: int | None = None,
              time_ranges: list[tuple[int, int]] | None = None) -> dict[str, list[int]]:
    """Return missing slice rows per picture type of `count` packets of a TS file, see lost_rows_packets."""
    return lost_rows_packets(np.asarray(tsio.open_packets(path, start, count)), time_ranges)


def summarise_rows(lost: dict[str, list[int]]) -> dict:
    """Summarise missing rows per picture type."""
    out = {}
    for name, x in lost.items():
        a = np.asarray(x)
        hit = a[a > 0]
        out[name] = {
            "pictures": len(a),
            "losing_rows_fraction": float((a > 0).mean()) if len(a) else None,
            "mean_lost_rows_when_losing": float(hit.mean()) if len(hit) else None,
            "p90_lost_rows_when_losing": float(np.percentile(hit, 90)) if len(hit) else None,
            "mean_lost_rows_all": float(a.mean()) if len(a) else None,
        }
    return out


def rows_by_type(path: Path, start: int = 0, count: int | None = None,
                 time_ranges: list[tuple[int, int]] | None = None) -> dict:
    """Summary of missing slice rows per picture type of a (trimmed) TS, see lost_rows_packets."""
    return summarise_rows(lost_rows(path, start, count, time_ranges))


def tsfixer_info(binary: Path = TSFIXER_BIN) -> dict:
    """Return the build information embedded in the tsfixer binary and its SHA-256.

    The commit comes from the binary (`go version -m`), not from the source
    repository, whose HEAD may have moved since the binary was built.
    """
    out: dict = {"binary": str(binary), "commit": None, "version": None, "modified": None, "binary_sha256": None}
    if not binary.exists():
        return out
    h = hashlib.sha256()
    with open(binary, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    out["binary_sha256"] = h.hexdigest()
    try:
        info = subprocess.run(["go", "version", "-m", str(binary)], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return out
    for line in info.splitlines():
        f = line.split()
        if len(f) >= 3 and f[0] == "mod":
            out["version"] = f[2]
        elif len(f) >= 2 and f[0] == "build" and "=" in f[1]:
            key, _, value = f[1].partition("=")
            if key == "vcs.revision":
                out["commit"] = value
            elif key == "vcs.modified":
                out["modified"] = value == "true"
    return out


def main() -> None:
    """CLI: `scan` computes CC statistics; `rows` counts lost slice rows per picture type."""
    ap = argparse.ArgumentParser(description="Continuity-counter loss statistics of a transport stream.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="CC anomaly statistics over spread chunks of a TS file")
    s.add_argument("--input", type=Path, default=SRC_TS, help="TS file (default ~/tmp/src.ts)")
    s.add_argument("--chunks", type=int, default=8, help="number of spread chunks")
    s.add_argument("--chunk-mb", type=float, default=60.0, help="chunk size in MB")
    s.add_argument("--output", type=Path, default=DATA / "srcstats" / "srcts.json", help="output JSON")
    r = sub.add_parser("rows", help="pictures losing slice rows per type in a trimmed TS")
    r.add_argument("--input", type=Path, required=True, help="trimmed TS file")
    r.add_argument("--start", type=int, default=0, help="first packet")
    r.add_argument("--count", type=int, default=None, help="number of packets")
    r.add_argument("--output", type=Path, default=None, help="optional output JSON")
    r.add_argument("--merge-into", type=Path, default=None,
                   help="statistics JSON (e.g. srcts.json) to which the result is added as rows_by_type")
    r.add_argument("--source", type=Path, default=None,
                   help="with --merge-into: the file the trimmed input was cut from (e.g. ~/tmp/src.ts)")
    r.add_argument("--source-start", type=int, default=None,
                   help="with --merge-into: first packet of the cut of --source that was trimmed")
    r.add_argument("--source-count", type=int, default=None,
                   help="with --merge-into: number of packets of the cut of --source that was trimmed")
    args = ap.parse_args()
    if args.cmd == "scan":
        out = file_stats(args.input, args.chunks, args.chunk_mb)
        out["definitions"] = (
            "tsfixer classify() with byte-compared duplicates, all non-null PIDs; events cluster "
            "anomalies whose loss intervals overlap; PES hit = PES holding the last video packet "
            "before a video anomaly"
        )
    else:
        out = rows_by_type(args.input, args.start, args.count)
        if args.merge_into is not None:
            merged = json.loads(args.merge_into.read_text())
            merged["rows_by_type"] = out
            merged["rows_source"] = {
                "trimmed_file": args.input.name, "start": args.start, "count": args.count,
                "source_file": args.source.name if args.source else None,
                "source_start_packet": args.source_start, "source_packets": args.source_count,
                "trim_command": TRIM_COMMAND, "tsfixer": tsfixer_info(),
                "note": "tsfixer trim output of the source cut; missing slice rows per picture",
            }
            args.merge_into.write_text(json.dumps(merged, indent=2) + "\n")
    text = json.dumps(out, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
