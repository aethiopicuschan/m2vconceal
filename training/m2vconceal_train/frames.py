"""Decoded frames for the Go training tools: the writer side of the protocol M2VCFRM1.

Model B's pixel features are computed only in Go (internal/pixel), from the
frames that this module decodes. A TS is decoded exactly as labels.py does
it: common.open_decoder with the pinned options (thread_count 1,
``ec=guess_mvs+deblock``, ``err_detect=0``), every packet in order, then a
flush, and every plane copied with common._plane. So the frames are
bit-identical to those the labels were computed from. Every frame the
decoder outputs is written, in output order, damaged or not; a frame
without a time stamp is written with the PTS -1 (labels.py skips such
frames; the Go side counts and ignores them).

Protocol M2VCFRM1 (training/README.md, training/internal/frames), little
endian: the magic ``M2VCFRM1`` once, then per frame ``int64 pts`` (33-bit,
or -1), ``int32 width``, ``int32 height``, Y (width*height bytes), Cb and Cr
((width/2)*(height/2) bytes each), rows without padding. The end of the
stream is the end of the input.

``pipe_frames`` starts a consumer (m2vcdata -frames -, m2vcrun -frames -),
writes the frames to its stdin and waits for it. It is robust to a consumer
that stops reading: a broken pipe ends the decoding, and the exit status of
the consumer decides. A consumer that exits with an error raises
FramesError; one that exits with 0 before reading everything is reported
(``closed_early``). An error on the Python side (decoding, interrupt) kills
the consumer before its stdin is closed, so it never takes a truncated
stream for a complete one.

Prefer ``--exec`` (or pipe_frames) to a shell pipe: in a shell pipe a
failure of the writer reaches the consumer as a clean end of stream, and
only the consumer's pairing check (-min-paired of m2vcdata and m2vcrun:
most pictures must get a frame) stops a truncated stream; with ``--exec``
the consumer is killed first and the command fails.

Usage (from the training directory)::

    python -m m2vconceal_train.frames trim.ts --exec DATA/bin/m2vcdata -i trim.ts -frames - -pix pix.npz
    python -m m2vconceal_train.frames trim.ts -o frames.bin [--limit 100]
    python -m m2vconceal_train.frames trim.ts | DATA/bin/m2vcdata -i trim.ts -frames - -pix pix.npz
    python -m m2vconceal_train.frames --selftest     # needs Go: builds m2vcsynth and m2vcdata
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Any, NamedTuple

import numpy as np

from . import common

log = logging.getLogger("m2vconceal_train.frames")

# MAGIC starts a stream of frames.
MAGIC = b"M2VCFRM1"
# RECORD is the header of a frame record: pts, width, height.
RECORD = struct.Struct("<qii")
# NO_PTS is the time stamp of a frame without one.
NO_PTS = -1
# MAX_SIZE is the greatest width and height the Go reader accepts.
MAX_SIZE = 8192


class FramesError(RuntimeError):
    """FramesError reports a failed frame consumer or an invalid frame stream."""


class Frame(NamedTuple):
    """Frame is one decoded frame of the stream: its time stamp and its three planes."""

    # pts is the 33-bit presentation time stamp, or NO_PTS.
    pts: int
    # y, u, v are C-contiguous uint8 planes (height x width, and half that for Cb and Cr).
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray


@dataclass
class WriteStats:
    """WriteStats describes one written stream of frames."""

    # frames is the number of frames written; no_pts those without a time stamp.
    frames: int = 0
    no_pts: int = 0
    # corrupt counts frames that FFmpeg flagged as corrupt (concealment ran).
    corrupt: int = 0
    # packets and decode_errors are the demuxed video packets and those the decoder rejected.
    packets: int = 0
    decode_errors: int = 0
    # bytes is the size of the stream written, magic included.
    bytes: int = 0
    # width and height are the size of the first frame (0 without frames).
    width: int = 0
    height: int = 0
    # seconds is the wall time of decoding and writing.
    seconds: float = 0.0
    # closed_early reports that the consumer closed the pipe before the end of the stream.
    closed_early: bool = False
    # returncode is the exit status of the consumer (pipe_frames only).
    returncode: int | None = None


def check_frame(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> None:
    """check_frame raises FramesError if the planes do not form a frame the Go reader accepts."""
    if y.ndim != 2 or y.dtype != np.uint8:
        raise FramesError(f"luma plane of shape {y.shape} and type {y.dtype}")
    h, w = y.shape
    if not (2 <= w <= MAX_SIZE and 2 <= h <= MAX_SIZE) or w % 2 or h % 2:
        raise FramesError(f"frame of {w}x{h}: want even sizes from 2 to {MAX_SIZE}")
    for name, p in (("Cb", u), ("Cr", v)):
        if p.shape != (h // 2, w // 2) or p.dtype != np.uint8:
            raise FramesError(f"{name} plane of shape {p.shape} for a {w}x{h} frame")


def encode_record(pts: int, y: np.ndarray, u: np.ndarray, v: np.ndarray) -> list[bytes | memoryview]:
    """encode_record returns the parts of the record of a frame (header, Y, Cb, Cr)."""
    check_frame(y, u, v)
    if pts < NO_PTS:
        raise FramesError(f"time stamp {pts}")
    h, w = y.shape
    return [RECORD.pack(pts, w, h), *(memoryview(np.ascontiguousarray(p)).cast("B") for p in (y, u, v))]


def decoded_frames(path: Path | str, stats: WriteStats | None = None) -> Iterator[Frame]:
    """decoded_frames decodes a TS with the pinned decoder and yields every output frame in output order.

    It decodes as common.iter_frames_by_pts (labels.py) does, but keeps the
    frames without a time stamp (pts NO_PTS).
    """
    stats = stats if stats is not None else WriteStats()
    dstats = common.DecodeStats()
    container, stream = common.open_decoder(path)
    errors: list[int | None] = []
    try:
        for f in common._frames(container, stream, dstats, errors):
            planes = f.planes
            stats.corrupt += bool(f.is_corrupt)
            pts = NO_PTS if f.pts is None else common.wrap33(f.pts)
            yield Frame(pts, common._plane(planes[0]), common._plane(planes[1]), common._plane(planes[2]))
    finally:
        stats.packets, stats.decode_errors = dstats.packets, dstats.decode_errors
        container.close()


def write_stream(frames: Iterator[Frame], out: IO[bytes], stats: WriteStats | None = None,
                 limit: int | None = None) -> WriteStats:
    """write_stream writes the magic and the records of frames to out (at most limit frames).

    A BrokenPipeError of out propagates to the caller; stats holds what was
    written until then.
    """
    stats = stats if stats is not None else WriteStats()
    t0 = time.monotonic()
    try:
        out.write(MAGIC)
        stats.bytes += len(MAGIC)
        for fr in frames:
            if limit is not None and stats.frames >= limit:
                break
            parts = encode_record(fr.pts, fr.y, fr.u, fr.v)
            if stats.frames == 0:
                stats.height, stats.width = fr.y.shape
            for p in parts:
                out.write(p)
                stats.bytes += len(p)
            stats.frames += 1
            stats.no_pts += fr.pts == NO_PTS
        out.flush()
    finally:
        stats.seconds = round(time.monotonic() - t0, 3)
    return stats


def write_file(ts: Path | str, out: IO[bytes], limit: int | None = None) -> WriteStats:
    """write_file decodes ts and writes its frames to out."""
    stats = WriteStats()
    return write_stream(decoded_frames(ts, stats), out, stats, limit)


def read_stream(src: IO[bytes]) -> Iterator[Frame]:
    """read_stream parses a stream of frames (the reader side, for tests and checks)."""
    magic = src.read(len(MAGIC))
    if magic != MAGIC:
        raise FramesError("not a stream of frames (no M2VCFRM1 magic)")
    while True:
        head = src.read(RECORD.size)
        if not head:
            return
        if len(head) != RECORD.size:
            raise FramesError("truncated record header")
        pts, w, h = RECORD.unpack(head)
        if not (2 <= w <= MAX_SIZE and 2 <= h <= MAX_SIZE) or w % 2 or h % 2 or pts < NO_PTS:
            raise FramesError(f"frame of {w}x{h} with time stamp {pts}")
        planes = []
        for pw, ph in ((w, h), (w // 2, h // 2), (w // 2, h // 2)):
            b = src.read(pw * ph)
            if len(b) != pw * ph:
                raise FramesError(f"frame of {w}x{h} with time stamp {pts} is truncated")
            planes.append(np.frombuffer(b, np.uint8).reshape(ph, pw))
        yield Frame(pts, *planes)


def pipe_frames(ts: Path | str, cmd: list[str], stdout: IO | int | None = None, stderr: IO | int | None = None,
                cwd: Path | None = None, env: dict[str, str] | None = None, limit: int | None = None,
                frames: Iterator[Frame] | None = None) -> WriteStats:
    """pipe_frames runs cmd with the frames of ts on its stdin and returns the stats once it has exited.

    frames replaces the decoding of ts (tests). It raises FramesError when
    the consumer exits with an error, whether or not it read everything;
    a consumer that exits with 0 after closing its stdin early is logged and
    marked closed_early. On any other error the consumer is killed first.
    """
    stats = WriteStats()
    source = frames if frames is not None else decoded_frames(ts, stats)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, cwd=cwd,
                            env=None if env is None else dict(os.environ, **env))
    assert proc.stdin is not None
    try:
        try:
            write_stream(source, proc.stdin, stats, limit)
        except BrokenPipeError:
            stats.closed_early = True
        try:
            proc.stdin.close()
        except BrokenPipeError:
            stats.closed_early = True
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    finally:
        close = getattr(source, "close", None)
        if close is not None:
            close()
    stats.returncode = proc.wait()
    if stats.returncode != 0:
        raise FramesError(f"{Path(cmd[0]).name} exited with {stats.returncode} after {stats.frames} frames"
                          f"{' (it closed its input early)' if stats.closed_early else ''}")
    if stats.closed_early:
        log.warning("%s closed its input after %d frames and exited with 0", Path(cmd[0]).name, stats.frames)
    return stats


# --- self-test ---------------------------------------------------------------------------------


def _synthetic_frames(n: int, w: int, h: int, seed: int) -> list[Frame]:
    """_synthetic_frames returns n random frames of w x h; the second has no time stamp."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        y = rng.integers(0, 256, (h, w), dtype=np.uint8)
        u = rng.integers(0, 256, (h // 2, w // 2), dtype=np.uint8)
        v = rng.integers(0, 256, (h // 2, w // 2), dtype=np.uint8)
        out.append(Frame(NO_PTS if i == 1 else 90000 + 3003 * i, y, u, v))
    return out


def selftest_protocol() -> None:
    """selftest_protocol checks the encoding against the protocol, the round trip and the input checks."""
    frs = _synthetic_frames(3, 6, 4, 1)
    buf = io.BytesIO()
    st = write_stream(iter(frs), buf)
    data = buf.getvalue()
    assert data[:8] == b"M2VCFRM1" and st.frames == 3 and st.no_pts == 1 and st.bytes == len(data)
    assert len(data) == 8 + 3 * (16 + 24 + 2 * 6), len(data)
    assert data[8:24] == (90000).to_bytes(8, "little") + (6).to_bytes(4, "little") + (4).to_bytes(4, "little")
    assert data[24:48] == frs[0].y.tobytes() and data[48:54] == frs[0].u.tobytes()
    assert data[60:68] == b"\xff" * 8, "a frame without PTS is written as -1"
    back = list(read_stream(io.BytesIO(data)))
    assert [f.pts for f in back] == [f.pts for f in frs]
    assert all(np.array_equal(a.y, b.y) and np.array_equal(a.u, b.u) and np.array_equal(a.v, b.v)
               for a, b in zip(back, frs))
    assert write_stream(iter([]), io.BytesIO()).bytes == 8
    # Strided planes are packed.
    wide = np.arange(4 * 10, dtype=np.uint8).reshape(4, 10)
    parts = encode_record(5, wide[:, :6], frs[0].u, frs[0].v)
    assert bytes(parts[1]) == wide[:, :6].tobytes()
    for y, u, pts in ((frs[0].y[:, :5], frs[0].u, 0), (frs[0].y, frs[0].u[:1], 0), (frs[0].y, frs[0].u, -2)):
        try:
            encode_record(pts, y, u, frs[0].v)
        except FramesError:
            continue
        raise AssertionError(f"invalid frame {y.shape} {u.shape} {pts} accepted")
    for bad in (b"M2VCFRM2", data[:30], data[:-1]):
        try:
            list(read_stream(io.BytesIO(bad)))
        except FramesError:
            continue
        raise AssertionError("invalid stream accepted")


def selftest_pipe(work: Path) -> None:
    """selftest_pipe checks pipe_frames against consumers that fail, stop reading or are killed."""
    frs = _synthetic_frames(40, 256, 128, 2)  # 1.9 MB, far beyond a pipe buffer
    py = sys.executable
    out = work / "copy.bin"
    copy = [py, "-c", "import shutil, sys; shutil.copyfileobj(sys.stdin.buffer, open(sys.argv[1], 'wb'))", str(out)]
    st = pipe_frames("unused", copy, frames=iter(frs))
    assert st.returncode == 0 and not st.closed_early and st.frames == 40 and out.stat().st_size == st.bytes
    assert len(list(read_stream(out.open("rb")))) == 40
    for code, early in ((3, True), (0, True)):
        cmd = [py, "-c", f"import sys; sys.stdin.buffer.read(100); sys.exit({code})"]
        try:
            st = pipe_frames("unused", cmd, frames=iter(frs))
        except FramesError as e:
            assert code != 0 and "exited with 3" in str(e), e
            continue
        assert code == 0 and st.closed_early == early and st.frames < 40, st
    # An error of the writer kills the consumer, which would otherwise see a clean end of input.
    flag = work / "finished"

    def failing() -> Iterator[Frame]:
        """failing yields two frames and fails."""
        yield from frs[:2]
        raise ValueError("decoding failed")

    waiter = [py, "-c", "import sys; sys.stdin.buffer.read(); open(sys.argv[1], 'w').write('x')", str(flag)]
    try:
        pipe_frames("unused", waiter, frames=failing())
    except ValueError:
        pass
    else:
        raise AssertionError("the writer's error was lost")
    assert not flag.exists(), "the consumer finished on a truncated stream"


def selftest_synthetic(work: Path) -> dict[str, Any]:
    """selftest_synthetic decodes synthetic streams (m2vcsynth) and runs m2vcdata -frames on them.

    It checks that pix.npz has the rows of bits.npz, that every displayed
    picture whose frame the decoder output got it, and that model B runs
    for some pictures; and that m2vcsynth's own frame stream parses.
    """
    from . import features

    tools = features.build_tools(work, ("m2vcsynth", "m2vcdata"))
    out: dict[str, Any] = {}
    # Seed 5 codes 6 MB rows for 80 visible lines (an odd height of 5 rows codes one more): the frames do not
    # fit the grid (16 * rows - 15 <= height), so model B never runs there.
    for seed, extra in ((3, []), (4, ["-width", "11", "-height", "4", "-anchors", "5"]), (5, ["-height", "5"])):
        ts, own = work / f"synth{seed}.ts", work / f"own{seed}.bin"
        bits, pix = work / f"bits{seed}.npz", work / f"pix{seed}.npz"
        subprocess.run([str(tools["m2vcsynth"]), "-o", str(ts), "-frames", str(own), "-seed", str(seed), *extra],
                       check=True, capture_output=True)
        with own.open("rb") as f:
            assert len(list(read_stream(f))) > 0
        log_path = work / f"m2vcdata{seed}.log"
        with log_path.open("w") as lf:
            st = pipe_frames(ts, [str(tools["m2vcdata"]), "-i", str(ts), "-o", str(bits), "-frames", "-",
                                  "-pix", str(pix)], stdout=lf, stderr=subprocess.STDOUT)
        decoded = [f.pts for f in decoded_frames(ts)]
        assert st.frames == len(decoded) > 0 and not st.closed_early and st.corrupt > 0, st
        with np.load(bits) as b, np.load(pix) as p:
            meta = common.read_meta(p)
            assert np.array_equal(b["pts"], p["pts"]) and np.array_equal(b["decode_index"], p["decode_index"])
            assert p["pix"].shape == (len(b["pts"]), features.PIX_CHANNELS, *b["lost"].shape[1:])
            assert p["pix_scalars"].shape == (len(b["pts"]), features.PIX_SCALARS)
            check_pix_meta(meta)
            assert meta["counts"]["frames"]["read"] == st.frames, meta["counts"]
            shown = b["displayed"].astype(bool)
            ok, has = p["b_ok"].astype(bool), p["has_frame"].astype(bool)
            out_pts = set(decoded)
            want = shown & np.isin(b["pts"] & common.PTS_MASK, list(out_pts))
            # Pictures with a duplicate PTS may lose their frame (ambiguous); none in these streams.
            assert np.array_equal(has, want), (has, want)
            assert ok.any() == (seed != 5) and not (ok & ~has).any() and not (p["pix"][~ok] != 0).any()
            out[f"seed{seed}"] = {"pictures": int(len(ok)), "b_ok": int(ok.sum()), "frames": st.frames,
                                  "corrupt": st.corrupt}
    return out


def check_pix_meta(meta: dict[str, Any]) -> None:
    """check_pix_meta raises FramesError if a pix.npz meta does not describe the layout that features.py expects."""
    from . import features

    want = {"pix_schema": features.PIX_SCHEMA, "pixel_schema": features.PIXEL_SCHEMA,
            "feature_schema_b": features.SCHEMA_B, "channels": list(features.PIX_CHANNEL_NAMES),
            "scalars": list(features.PIX_SCALAR_NAMES)}
    bad = {k: meta.get(k) for k, v in want.items() if meta.get(k) != v}
    if bad:
        raise FramesError(f"pix.npz meta {bad}, want {want}")


def selftest() -> None:
    """selftest runs the protocol, pipe and synthetic-stream checks."""
    selftest_protocol()
    with tempfile.TemporaryDirectory(prefix="m2vcframes-") as t:
        selftest_pipe(Path(t))
        r = selftest_synthetic(Path(t))
    print(f"frames selftest: passed {json.dumps(r)}")


def main(argv: list[str] | None = None) -> int:
    """main is the command-line entry point."""
    parser = argparse.ArgumentParser(description="Write the decoded frames of a TS in the protocol M2VCFRM1.")
    parser.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit (needs Go)")
    parser.add_argument("ts", nargs="?", type=Path, help="the TS to decode")
    parser.add_argument("-o", "--output", default="-", help="output file, - for stdout (default)")
    parser.add_argument("--limit", type=int, default=None, help="write at most this many frames")
    parser.add_argument("--exec", nargs=argparse.REMAINDER, dest="command",
                        help="run this command with the frames on its stdin instead of writing them")
    args = parser.parse_args(argv)
    if args.selftest:
        common.setup_logging()
        selftest()
        return 0
    if args.ts is None:
        parser.error("the TS is required")
    common.setup_logging()
    if args.command:
        st = pipe_frames(args.ts, args.command, limit=args.limit)
        log.info("%s", json.dumps(asdict(st)))
        return 0
    if args.output != "-":
        with open(args.output, "wb") as f:
            st = write_file(args.ts, f, args.limit)
        log.info("%s", json.dumps(asdict(st)))
        return 0
    try:
        st = write_file(args.ts, sys.stdout.buffer, args.limit)
    except BrokenPipeError:
        # The reader went away; do not let the interpreter fail again flushing stdout.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        log.error("the reader closed the pipe")
        return 1
    log.info("%s", json.dumps(asdict(st)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
