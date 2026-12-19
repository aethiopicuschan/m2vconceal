"""Fast MPEG-2 transport stream access with numpy.

A TS file is mapped read-only as a (packets, 188) uint8 array. The helpers
here decode packet headers in bulk, find the video PID from PAT/PMT, locate
the video PES packets with their PTS/DTS and picture coding type, and
reassemble the video elementary stream when a full parse is needed.

Packet indices are always mux packet indices (counting every PID) relative
to the start of the mapped range.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

PACKET_SIZE = 188
SYNC_BYTE = 0x47
NULL_PID = 0x1FFF
PAT_PID = 0x0000
STREAM_TYPE_MPEG2_VIDEO = 0x02
NO_TIMESTAMP = -1
TIMESTAMP_WRAP = 1 << 33

# Picture coding types as in the MPEG-2 picture header.
PICTURE_I = 1
PICTURE_P = 2
PICTURE_B = 3
PICTURE_TYPE_NAMES = {0: "unknown", PICTURE_I: "I", PICTURE_P: "P", PICTURE_B: "B"}

# Number of video packets of a PES scanned for the picture header.
PICTURE_SCAN_PACKETS = 8

PICTURE_START = b"\x00\x00\x01\x00"


def open_packets(path: Path, start: int = 0, count: int | None = None) -> np.ndarray:
    """Map `count` packets of a TS file starting at packet `start` read-only.

    The file must be aligned to the 188-byte packet grid from offset 0.
    """
    size = Path(path).stat().st_size
    total = size // PACKET_SIZE
    start = max(0, min(start, total))
    if count is None or start + count > total:
        count = total - start
    if count <= 0:
        return np.zeros((0, PACKET_SIZE), dtype=np.uint8)
    return np.memmap(path, dtype=np.uint8, mode="r", offset=start * PACKET_SIZE, shape=(count, PACKET_SIZE))


def packet_count(path: Path) -> int:
    """Return the number of whole 188-byte packets in a file."""
    return Path(path).stat().st_size // PACKET_SIZE


@dataclass
class Headers:
    """Decoded transport packet headers of a block of packets (one entry per packet)."""

    # sync byte is 0x47
    sync: np.ndarray
    # transport_error_indicator
    tei: np.ndarray
    # payload_unit_start_indicator
    pusi: np.ndarray
    # 13-bit PID
    pid: np.ndarray
    # continuity_counter
    cc: np.ndarray
    # the packet carries a payload (adaptation_field_control bit 0)
    has_payload: np.ndarray
    # the adaptation field signals discontinuity_indicator
    discontinuity: np.ndarray
    # offset of the payload within the packet (188 if none)
    payload_offset: np.ndarray


def headers(pk: np.ndarray) -> Headers:
    """Decode the headers of a (n, 188) packet array in bulk."""
    b1 = pk[:, 1]
    b3 = pk[:, 3]
    afc = (b3 >> 4) & 3
    has_af = (afc & 2) != 0
    af_len = np.where(has_af, pk[:, 4], 0).astype(np.int32)
    discontinuity = has_af & (af_len > 0) & ((pk[:, 5] & 0x80) != 0)
    payload_offset = np.where(has_af, 5 + af_len, 4)
    has_payload = ((afc & 1) != 0) & (payload_offset < PACKET_SIZE)
    payload_offset = np.minimum(payload_offset, PACKET_SIZE).astype(np.int32)
    return Headers(
        sync=pk[:, 0] == SYNC_BYTE,
        tei=(b1 & 0x80) != 0,
        pusi=(b1 & 0x40) != 0,
        pid=((b1.astype(np.uint16) & 0x1F) << 8) | pk[:, 2],
        cc=(b3 & 0x0F).astype(np.uint8),
        has_payload=has_payload,
        discontinuity=discontinuity,
        payload_offset=payload_offset,
    )


def pids(pk: np.ndarray, block: int = 1 << 20) -> np.ndarray:
    """Return the PID of every packet, reading the mapping in blocks."""
    out = np.empty(len(pk), dtype=np.uint16)
    for s in range(0, len(pk), block):
        b = pk[s : s + block]
        out[s : s + len(b)] = ((b[:, 1].astype(np.uint16) & 0x1F) << 8) | b[:, 2]
    return out


def payload(packet: np.ndarray) -> bytes:
    """Return the payload bytes of one packet (empty if it carries none)."""
    afc = (packet[3] >> 4) & 3
    if not afc & 1:
        return b""
    off = 4
    if afc & 2:
        off = 5 + int(packet[4])
    if off >= PACKET_SIZE:
        return b""
    return packet[off:].tobytes()


def _section(pk: np.ndarray, index: int) -> bytes:
    """Return the PSI section that starts in packet `index` (pointer_field honoured)."""
    data = payload(pk[index])
    if not data:
        return b""
    pointer = data[0]
    return data[1 + pointer :]


def find_pmt_pids(pk: np.ndarray, limit: int = 200_000) -> list[int]:
    """Return the PMT PIDs listed in the first intact PAT within `limit` packets."""
    h = headers(pk[:limit])
    for i in np.flatnonzero((h.pid == PAT_PID) & h.pusi & h.has_payload):
        sec = _section(pk, int(i))
        if len(sec) < 8 or sec[0] != 0x00:
            continue
        length = ((sec[1] & 0x0F) << 8) | sec[2]
        body = sec[8 : 3 + length - 4]
        out = []
        for k in range(0, len(body) - 3, 4):
            program = (body[k] << 8) | body[k + 1]
            pid = ((body[k + 2] & 0x1F) << 8) | body[k + 3]
            if program != 0:
                out.append(pid)
        if out:
            return out
    return []


@dataclass
class Program:
    """Program structure from the first intact PAT/PMT."""

    # PMT PIDs listed in the PAT
    pmt_pids: list[int]
    # PCR_PID of each PMT
    pcr_pids: list[int]
    # (stream_type, elementary PID) of every stream of every PMT
    streams: list[tuple[int, int]]


def find_program(pk: np.ndarray, limit: int = 200_000) -> Program:
    """Parse the first intact PAT and the first intact section of each PMT in `limit` packets."""
    pmts = find_pmt_pids(pk, limit)
    h = headers(pk[:limit])
    pcrs: list[int] = []
    streams: list[tuple[int, int]] = []
    for pmt in pmts:
        for i in np.flatnonzero((h.pid == pmt) & h.pusi & h.has_payload):
            sec = _section(pk, int(i))
            if len(sec) < 12 or sec[0] != 0x02:
                continue
            length = ((sec[1] & 0x0F) << 8) | sec[2]
            end = min(len(sec), 3 + length - 4)
            pcrs.append(((sec[8] & 0x1F) << 8) | sec[9])
            info = ((sec[10] & 0x0F) << 8) | sec[11]
            k = 12 + info
            while k + 5 <= end:
                es_info = ((sec[k + 3] & 0x0F) << 8) | sec[k + 4]
                streams.append((sec[k], ((sec[k + 1] & 0x1F) << 8) | sec[k + 2]))
                k += 5 + es_info
            break
    return Program(pmt_pids=pmts, pcr_pids=pcrs, streams=streams)


def find_video_pid(pk: np.ndarray, limit: int = 200_000) -> int:
    """Return the PID of the first MPEG-2 video stream (stream_type 0x02) from PAT/PMT.

    Falls back to the most frequent PID carrying PES starts with a video
    stream_id if no PMT is found in the first `limit` packets.
    """
    for stype, pid in find_program(pk, limit).streams:
        if stype == STREAM_TYPE_MPEG2_VIDEO:
            return pid
    h = headers(pk[:limit])
    starts = np.flatnonzero(h.pusi & h.has_payload & (h.pid != NULL_PID))
    counts: dict[int, int] = {}
    for i in starts[:5000]:
        data = payload(pk[int(i)])
        if len(data) >= 4 and data[:3] == b"\x00\x00\x01" and 0xE0 <= data[3] <= 0xEF:
            pid = int(h.pid[i])
            counts[pid] = counts.get(pid, 0) + 1
    if not counts:
        raise ValueError("no MPEG-2 video stream found")
    return max(counts, key=counts.__getitem__)


def parse_timestamp(b: bytes) -> int:
    """Decode a 5-byte PES PTS/DTS field."""
    return (
        ((b[0] >> 1) & 0x07) << 30
        | b[1] << 22
        | (b[2] >> 1) << 15
        | b[3] << 7
        | (b[4] >> 1)
    )


def parse_pes_header(data: bytes) -> tuple[int, int, int]:
    """Return (pts, dts, header_length) of a PES packet start; -1 for absent fields.

    header_length is the number of bytes before the elementary stream data,
    or -1 if the header is not a valid PES header.
    """
    if len(data) < 9 or data[:3] != b"\x00\x00\x01":
        return NO_TIMESTAMP, NO_TIMESTAMP, -1
    flags = data[7]
    hlen = 9 + data[8]
    pts = dts = NO_TIMESTAMP
    if flags & 0x80 and len(data) >= 14:
        pts = parse_timestamp(data[9:14])
        dts = pts
        if flags & 0x40 and len(data) >= 19:
            dts = parse_timestamp(data[14:19])
    return pts, dts, hlen


def picture_type(es: bytes) -> int:
    """Return the picture_coding_type of the first picture header in `es` (0 if none)."""
    k = es.find(PICTURE_START)
    if k < 0 or k + 6 > len(es):
        return 0
    return (es[k + 5] >> 3) & 0x07


@dataclass
class VideoPES:
    """Video PES packets of a packet range (one entry per PES, in mux order)."""

    # video PID
    pid: int
    # mux packet index of the PUSI packet of each PES
    start: np.ndarray
    # mux packet index one past the last packet that belongs to the PES
    # (the next PES start, or the end of the range)
    end: np.ndarray
    # number of video packets of each PES
    packets: np.ndarray
    # PTS (90 kHz, -1 if absent)
    pts: np.ndarray
    # DTS (= PTS if absent, -1 if no PTS)
    dts: np.ndarray
    # picture_coding_type of the first picture (0 if not found)
    ptype: np.ndarray
    # mux packet indices of every video packet of the range (int32 when the
    # range has fewer than 2^31 packets, to halve the memory of large files)
    video_index: np.ndarray

    def __len__(self) -> int:
        return len(self.start)

    def video_position(self, index: int) -> int:
        """Return the number of video packets before mux packet `index`.

        The key is cast to the dtype of video_index: searchsorted with a key
        of another dtype converts the whole array on every call.
        """
        return int(np.searchsorted(self.video_index, self.video_index.dtype.type(index)))

    def owner(self, index: np.ndarray) -> np.ndarray:
        """Return the PES number that owns each video packet index (-1 before the first PES)."""
        return np.searchsorted(self.start, index, side="right") - 1


def video_pes(pk: np.ndarray, vpid: int | None = None, block: int = 1 << 20) -> VideoPES:
    """Locate every video PES start in `pk` with its PTS/DTS and picture type.

    A PES is delimited by received PUSI packets on the video PID, which is
    what a demultiplexer sees in a damaged stream: if the PUSI packet of a
    PES is lost, its remaining packets count towards the previous PES.
    """
    if vpid is None:
        vpid = find_video_pid(pk)
    index_type = np.int32 if len(pk) < (1 << 31) else np.int64
    vidx_parts = []
    start_parts = []
    for s in range(0, len(pk), block):
        b = pk[s : s + block]
        pid = ((b[:, 1].astype(np.uint16) & 0x1F) << 8) | b[:, 2]
        is_video = pid == vpid
        vidx_parts.append((np.flatnonzero(is_video) + s).astype(index_type))
        start_parts.append(np.flatnonzero(is_video & ((b[:, 1] & 0x40) != 0) & ((b[:, 3] & 0x10) != 0)) + s)
    vidx = np.concatenate(vidx_parts) if vidx_parts else np.zeros(0, index_type)
    del vidx_parts
    starts = np.concatenate(start_parts).astype(np.int64, copy=False) if start_parts else np.zeros(0, np.int64)
    n = len(starts)
    pts = np.full(n, NO_TIMESTAMP, dtype=np.int64)
    dts = np.full(n, NO_TIMESTAMP, dtype=np.int64)
    ptype = np.zeros(n, dtype=np.uint8)
    # Position of each PES start within the list of video packets.
    vpos = np.searchsorted(vidx, starts.astype(vidx.dtype))
    vcount = np.diff(np.append(vpos, len(vidx)))
    for k in range(n):
        first = payload(pk[int(starts[k])])
        p, d, hlen = parse_pes_header(first)
        pts[k], dts[k] = p, d
        if hlen < 0:
            continue
        chunks = [first[hlen:]] if hlen < len(first) else []
        stop = min(int(vcount[k]), PICTURE_SCAN_PACKETS)
        es = b"".join(chunks)
        t = picture_type(es)
        j = 1
        while t == 0 and j < stop:
            chunks.append(payload(pk[int(vidx[vpos[k] + j])]))
            j += 1
            es = b"".join(chunks)
            t = picture_type(es)
        ptype[k] = t
    end = np.append(starts[1:], len(pk)).astype(np.int64)
    return VideoPES(
        pid=int(vpid),
        start=starts,
        end=end,
        packets=vcount.astype(np.int64, copy=False),
        pts=pts,
        dts=dts,
        ptype=ptype,
        video_index=vidx,
    )


def unwrap(ts: np.ndarray) -> np.ndarray:
    """Unwrap 33-bit timestamps into a continuous int64 axis (unknown values stay -1).

    Each known value is placed nearest to the previous known value modulo
    2^33, so wraps and the small backward steps of B pictures are handled.
    """
    out = np.full(len(ts), NO_TIMESTAMP, dtype=np.int64)
    known = np.flatnonzero(ts >= 0)
    if len(known) == 0:
        return out
    v = ts[known].astype(np.int64)
    d = np.diff(v)
    d = (d + TIMESTAMP_WRAP // 2) % TIMESTAMP_WRAP - TIMESTAMP_WRAP // 2
    out[known] = v[0] + np.concatenate([[0], np.cumsum(d)])
    return out


def wrap(t: int) -> int:
    """Return a timestamp of the unwrapped axis as a 33-bit value."""
    return int(t) % TIMESTAMP_WRAP


# Video packets reassembled per block by video_es_pictures.
ES_BLOCK_PACKETS = 1 << 16
# Bytes kept back at the end of a block so that the header fields after a
# start code (at most 10 bytes) are always complete when it is parsed.
ES_TAIL = 16


def _es_blocks(pk: np.ndarray, v: VideoPES, block: int) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield the reassembled video elementary stream in blocks of `block` video packets.

    Each item is (es, pes_offsets, pes_numbers): the ES bytes of the block,
    and the offset within `es` where the ES data of each PES starting in the
    block begins, with its PES number. Packets without payload, packets
    before the first PES and PES starts with an invalid PES header are
    skipped, and the PES header is removed from each PES start.
    """
    cols = np.arange(PACKET_SIZE, dtype=np.int32)
    for s in range(0, len(v.video_index), block):
        idx = v.video_index[s : s + block]
        rows = np.asarray(pk[idx])
        owner = v.owner(idx)
        b3 = rows[:, 3]
        afc = (b3 >> 4) & 3
        off = np.where((afc & 2) != 0, 5 + rows[:, 4].astype(np.int32), 4)
        has = ((afc & 1) != 0) & (off < PACKET_SIZE)
        is_start = has & (owner >= 0) & (idx == v.start[np.maximum(owner, 0)])
        r = np.arange(len(rows))
        o = np.minimum(off, PACKET_SIZE - 9)
        valid = (
            (off <= PACKET_SIZE - 9)
            & (rows[r, o] == 0)
            & (rows[r, o + 1] == 0)
            & (rows[r, o + 2] == 1)
        )
        eff = np.where(is_start, np.minimum(off + 9 + rows[r, o + 8].astype(np.int32), PACKET_SIZE), off)
        keep = has & (owner >= 0) & ~(is_start & ~valid)
        mask = (cols[None, :] >= eff[:, None]) & keep[:, None]
        lens = mask.sum(axis=1)
        pos = np.cumsum(lens) - lens
        first = is_start & valid
        yield rows[mask], pos[first].astype(np.int64), owner[first].astype(np.int64)


def video_es_pictures(pk: np.ndarray, vpid: int | None = None,
                      block: int = ES_BLOCK_PACKETS) -> Iterator[tuple[int, int, int, set[int], int]]:
    """Reassemble the video elementary stream and yield one tuple per picture.

    Yields (pes_number, picture_coding_type, vertical_size, rows, pts) where
    rows is the set of 0-based slice rows (slice_start_code - 1) present and
    vertical_size the vertical size of the last sequence header seen (0 if
    none yet). pts is the PTS of the PES that holds the picture header (-1
    if absent). Only start codes are parsed, so this works on any stream,
    damaged or not. The stream is processed in blocks of `block` video
    packets, so memory does not grow with the file size.
    """
    v = video_pes(pk, vpid)
    pes_at: list[int] = []
    pes_no: list[int] = []
    ptr = -1
    carry = np.zeros(0, dtype=np.uint8)
    base = 0  # ES offset of carry[0]
    vsize = 0
    cur: list | None = None
    nblocks = (len(v.video_index) + block - 1) // block
    for bi, (es, offs, nums) in enumerate(_es_blocks(pk, v, block)):
        pes_at.extend((base + len(carry) + offs).tolist())
        pes_no.extend(nums.tolist())
        buf = np.concatenate([carry, es]) if len(carry) else es
        last = bi == nblocks - 1
        limit = len(buf) if last else max(0, len(buf) - ES_TAIL)
        if len(buf) >= 4:
            z = np.flatnonzero((buf[:-3] == 0) & (buf[1:-2] == 0) & (buf[2:-1] == 1))
            z = z[z < limit]
        else:
            z = np.zeros(0, dtype=np.int64)
        codes = buf[z + 3].astype(np.int32)
        slice_code = (codes >= 0x01) & (codes <= 0xAF)
        other = np.flatnonzero(~slice_code)
        # Slices before the first other start code of the block belong to cur.
        bounds = np.append(other, len(z))
        if cur is not None and bounds[0] > 0:
            cur[3].update((codes[: bounds[0]] - 1).tolist())
        n = len(buf)
        for j, q in enumerate(other.tolist()):
            pos = int(z[q])
            code = int(codes[q])
            if code == 0xB3 and pos + 7 <= n:
                vsize = ((int(buf[pos + 5]) & 0x0F) << 8) | int(buf[pos + 6])
            elif code == 0xB5 and pos + 10 <= n and (buf[pos + 4] >> 4) == 1:
                # sequence_extension: vertical_size_extension (2 bits).
                vsize = (vsize & 0xFFF) | (((int(buf[pos + 6]) >> 5) & 0x03) << 12)
            elif code == 0x00:
                if cur is not None:
                    yield tuple(cur)  # type: ignore[misc]
                t = (int(buf[pos + 5]) >> 3) & 7 if pos + 6 <= n else 0
                at = base + pos
                while ptr + 1 < len(pes_at) and pes_at[ptr + 1] <= at:
                    ptr += 1
                pes = pes_no[ptr] if ptr >= 0 else -1
                pts = int(v.pts[pes]) if pes >= 0 else NO_TIMESTAMP
                cur = [pes, t, vsize, set(), pts]
            # Slices up to the next other start code belong to the current picture.
            lo, hi = q + 1, int(bounds[j + 1])
            if cur is not None and hi > lo:
                cur[3].update((codes[lo:hi] - 1).tolist())
        carry = buf[limit:].copy()
        base += limit
    if cur is not None:
        yield tuple(cur)  # type: ignore[misc]


def mb_height(vertical_size: int, progressive: bool = False) -> int:
    """Return the number of macroblock rows of a frame picture."""
    if progressive:
        return (vertical_size + 15) // 16
    return 2 * ((vertical_size + 31) // 32)


def main() -> None:
    """Print a short summary of the video PES of a TS file."""
    ap = argparse.ArgumentParser(description="Summarise the video PES packets of a transport stream.")
    ap.add_argument("input", type=Path, help="TS file")
    ap.add_argument("--start", type=int, default=0, help="first packet to map")
    ap.add_argument("--count", type=int, default=None, help="number of packets to map")
    args = ap.parse_args()
    pk = open_packets(args.input, args.start, args.count)
    v = video_pes(pk)
    types = {PICTURE_TYPE_NAMES[t]: int(np.sum(v.ptype == t)) for t in PICTURE_TYPE_NAMES}
    print(json.dumps({"packets": len(pk), "video_pid": hex(v.pid), "pes": len(v), "types": types}, indent=2))


if __name__ == "__main__":
    main()
