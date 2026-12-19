"""Shared helpers: data paths, the pinned label decoder, npz output, git metadata.

The label decoder is pinned (see DECODER_OPTIONS and THREAD_COUNT). Labels
depend on how FFmpeg conceals trimmed rows, so every output records
``decoder_metadata()`` and the versions are checked when a decoder is opened.

Run ``python -m m2vconceal_train.common verify-decoder FILE`` to check that the
pinned codec options are accepted and give the same frames as the library
defaults on a sample.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

# DATA_ENV names the environment variable that overrides the data directory.
DATA_ENV = "M2VCONCEAL_DATA"
# DATA is the default data directory. Recordings and everything derived from
# them live here and never inside the repository.
DATA = Path("~/tmp/m2vconceal-data").expanduser()

# TRAINING is the training directory of the repository (holds go.mod of the
# training module and the m2vconceal_train package).
TRAINING = Path(__file__).resolve().parent.parent
# REPO is the repository root.
REPO = TRAINING.parent
# TSFIXER_SRC is the local tsfixer checkout used to build the trimming tool.
TSFIXER_SRC = Path("~/Project/tsfixer").expanduser()
# TSFIXER_COMMIT is the tsfixer commit the data is built with (tag v0.0.6).
TSFIXER_COMMIT = "a8c19596c131ddb466a67be7faa7923f8fb7283b"

# Pinned label decoder.
PINNED_AV = "19.1.0"
PINNED_LIBAVCODEC = (63, 24, 100)
CODEC_NAME = "mpeg2video"
# DECODER_OPTIONS are passed to avcodec_open2. They equal the library defaults
# and are written explicitly so a change of defaults cannot go unnoticed.
DECODER_OPTIONS: dict[str, str] = {"ec": "guess_mvs+deblock", "err_detect": "0"}
# THREAD_COUNT is 1: slice threading is nondeterministic on raw corruption.
THREAD_COUNT = 1

# PTS_BITS is the width of MPEG-TS time stamps.
PTS_BITS = 33
PTS_MASK = (1 << PTS_BITS) - 1
PTS_HALF = 1 << (PTS_BITS - 1)

log = logging.getLogger("m2vconceal_train")


def data_dir() -> Path:
    """data_dir returns the data directory, honouring $M2VCONCEAL_DATA."""
    v = os.environ.get(DATA_ENV)
    return Path(v).expanduser() if v else DATA


def bin_dir(data: Path | None = None) -> Path:
    """bin_dir returns the directory of the built tools (tsfixer, m2vcdata)."""
    return (data or data_dir()) / "bin"


def logs_dir(data: Path | None = None) -> Path:
    """logs_dir returns the log directory."""
    return (data or data_dir()) / "logs"


def work_dir(rec_id: str, data: Path | None = None) -> Path:
    """work_dir returns the per-recording working directory."""
    return (data or data_dir()) / "work" / rec_id


def realisation_dir(rec_id: str, k: int, data: Path | None = None) -> Path:
    """realisation_dir returns the directory of realisation k of a recording."""
    return work_dir(rec_id, data) / f"r{k}"


# --- time stamps -----------------------------------------------------------


def wrap33(v: int) -> int:
    """wrap33 reduces a time stamp to its 33-bit value."""
    return v & PTS_MASK


def pts_diff(a: int, b: int) -> int:
    """pts_diff returns the signed difference a-b modulo 2^33."""
    return ((a - b + PTS_HALF) & PTS_MASK) - PTS_HALF


# --- decoder ---------------------------------------------------------------


class DecodedFrame(NamedTuple):
    """DecodedFrame is one decoded picture.

    Planes are C-contiguous uint8 arrays cropped to the visible size.
    """

    # pts is the 33-bit presentation time stamp (90 kHz).
    pts: int
    # y is the luma plane, shape (height, width).
    y: np.ndarray
    # u is the Cb plane, shape (height/2, width/2).
    u: np.ndarray
    # v is the Cr plane, shape (height/2, width/2).
    v: np.ndarray
    # is_corrupt is FFmpeg's frame flag (set when error concealment ran).
    is_corrupt: bool


@dataclass
class DecodeStats:
    """DecodeStats counts decoder events of one iter_frames_by_pts run."""

    # packets is the number of demuxed video packets.
    packets: int = 0
    # frames is the number of frames yielded.
    frames: int = 0
    # corrupt is the number of yielded frames with is_corrupt set.
    corrupt: int = 0
    # decode_errors counts packets for which the decoder raised InvalidDataError.
    decode_errors: int = 0
    # no_pts counts decoded frames without a time stamp (not yielded).
    no_pts: int = 0


def check_versions() -> None:
    """check_versions raises if PyAV or libavcodec differ from the pinned versions."""
    import av

    lavc = tuple(av.library_versions["libavcodec"])
    if av.__version__ != PINNED_AV or lavc != PINNED_LIBAVCODEC:
        raise RuntimeError(
            f"label decoder mismatch: PyAV {av.__version__} libavcodec {lavc}, "
            f"pinned PyAV {PINNED_AV} libavcodec {PINNED_LIBAVCODEC}"
        )


def decoder_metadata() -> dict[str, Any]:
    """decoder_metadata describes the label decoder for output metadata."""
    import av

    return {
        "pyav": av.__version__,
        "libavcodec": ".".join(str(x) for x in av.library_versions["libavcodec"]),
        "libavformat": ".".join(str(x) for x in av.library_versions["libavformat"]),
        "codec": CODEC_NAME,
        "thread_count": THREAD_COUNT,
        "options": dict(DECODER_OPTIONS),
        "pairing": "pts",
    }


def open_decoder(path: Path | str, options: dict[str, str] | None = DECODER_OPTIONS, check: bool = True):
    """open_decoder opens the first video stream of a TS with the pinned decoder.

    It returns (container, stream). The codec context is opened explicitly so
    an option that libavcodec does not consume raises instead of being ignored.
    options=None opens with the library defaults (used only by the option
    check). With check=True the PyAV/libavcodec versions must match the pins.
    """
    import av

    if check:
        check_versions()
    container = av.open(str(path))
    try:
        if not container.streams.video:
            raise RuntimeError(f"{path}: no video stream")
        stream = container.streams.video[0]
        cc = stream.codec_context
        if cc.name != CODEC_NAME:
            raise RuntimeError(f"{path}: video codec is {cc.name}, want {CODEC_NAME}")
        cc.thread_count = THREAD_COUNT
        if options:
            cc.options = dict(options)
        with warnings.catch_warnings():
            warnings.simplefilter("error", av.error.UnusedOptionWarning)
            cc.open()
        if cc.options:
            raise RuntimeError(f"decoder did not consume options {cc.options}")
        if cc.thread_count != THREAD_COUNT:
            raise RuntimeError(f"decoder thread_count is {cc.thread_count}, want {THREAD_COUNT}")
    except BaseException:
        container.close()
        raise
    return container, stream


def _plane(p) -> np.ndarray:
    """_plane copies a decoded plane into a C-contiguous (height, width) array."""
    a = np.frombuffer(p, np.uint8)
    a = a[: p.line_size * p.height].reshape(p.height, p.line_size)
    return np.ascontiguousarray(a[:, : p.width])


def _frames(container, stream, stats: DecodeStats, decode_errors) -> Iterator:
    """_frames decodes every packet of the stream, then flushes the decoder."""
    import av

    for pkt in container.demux(stream):
        if pkt.size == 0 and pkt.dts is None:
            continue
        stats.packets += 1
        try:
            yield from pkt.decode()
        except av.error.InvalidDataError:
            stats.decode_errors += 1
            decode_errors.append(pkt.pts)
    try:
        yield from stream.codec_context.decode(None)
    except av.error.InvalidDataError:
        stats.decode_errors += 1


def iter_frames_by_pts(
    path: Path | str,
    stats: DecodeStats | None = None,
    options: dict[str, str] | None = DECODER_OPTIONS,
) -> Iterator[DecodedFrame]:
    """iter_frames_by_pts decodes a TS and yields its frames in output order.

    Each frame carries its 33-bit PTS; callers must pair frames by PTS and
    never by output order (a missing reference makes the decoder emit frames
    out of order). Packets the decoder rejects are counted and skipped.
    """
    stats = stats if stats is not None else DecodeStats()
    container, stream = open_decoder(path, options)
    errs: list[int | None] = []
    try:
        for f in _frames(container, stream, stats, errs):
            if f.pts is None:
                stats.no_pts += 1
                continue
            planes = f.planes
            stats.frames += 1
            corrupt = bool(f.is_corrupt)
            stats.corrupt += corrupt
            yield DecodedFrame(wrap33(f.pts), _plane(planes[0]), _plane(planes[1]), _plane(planes[2]), corrupt)
    finally:
        container.close()


def frame_hashes(path: Path | str, options: dict[str, str] | None, max_frames: int) -> list[tuple[int, bool, str]]:
    """frame_hashes returns (pts, is_corrupt, sha1 of Y|U|V) of the first frames."""
    out = []
    for fr in iter_frames_by_pts(path, options=options):
        h = hashlib.sha1(fr.y.tobytes())
        h.update(fr.u.tobytes())
        h.update(fr.v.tobytes())
        out.append((fr.pts, fr.is_corrupt, h.hexdigest()))
        if len(out) >= max_frames:
            break
    return out


def verify_decoder_options(path: Path | str, max_frames: int = 1000) -> dict[str, Any]:
    """verify_decoder_options compares the pinned options with the library defaults.

    It decodes the first max_frames frames three times: with the pinned
    options, with no options (library defaults) and with ec=0 (concealment
    off, to show that the options are effective on this sample). The result
    reports whether pinned equals default ("equal"), how many frames were
    corrupt (the comparison is only meaningful if some were), and how many
    frames ec=0 changed.
    """
    pinned = frame_hashes(path, DECODER_OPTIONS, max_frames)
    default = frame_hashes(path, None, max_frames)
    ec0 = frame_hashes(path, {"ec": "0"}, max_frames)
    d_ec0 = sum(a != b for a, b in zip(pinned, ec0)) + abs(len(pinned) - len(ec0))
    d_def = sum(a != b for a, b in zip(pinned, default)) + abs(len(pinned) - len(default))
    return {
        "file": Path(path).name,
        "frames": len(pinned),
        "corrupt_frames": sum(c for _, c, _ in pinned),
        "equal": d_def == 0,
        "differing_frames_default": d_def,
        "differing_frames_ec0": d_ec0,
        "decoder": decoder_metadata(),
    }


# --- npz output -------------------------------------------------------------


def meta_array(meta: dict[str, Any]) -> np.ndarray:
    """meta_array encodes metadata as a uint8 array of UTF-8 JSON (as m2vcdata does)."""
    return np.frombuffer(json.dumps(meta, sort_keys=True, ensure_ascii=False).encode(), np.uint8).copy()


def iter_npz_rows(path: Path | str, name: str, chunk: int = 512) -> Iterator[tuple[int, np.ndarray]]:
    """iter_npz_rows streams an npz member in chunks of rows along axis 0.

    It yields (first row index, rows) without loading the whole member, so
    large [N,H,W] arrays can be scanned with bounded memory.
    """
    with zipfile.ZipFile(path) as z, z.open(f"{name}.npy") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        if fortran:
            raise ValueError(f"{path}:{name}: Fortran order is not supported")
        row_shape = tuple(shape[1:])
        row_bytes = int(np.prod(row_shape, dtype=np.int64)) * dtype.itemsize
        start = 0
        while start < shape[0]:
            n = min(chunk, shape[0] - start)
            buf = f.read(n * row_bytes)
            if len(buf) != n * row_bytes:
                raise ValueError(f"{path}:{name}: truncated member")
            yield start, np.frombuffer(buf, dtype).reshape(n, *row_shape)
            start += n


def read_meta(npz) -> dict[str, Any]:
    """read_meta decodes the "meta" entry of a loaded npz, or returns {}."""
    if "meta" not in npz:
        return {}
    return json.loads(np.asarray(npz["meta"], np.uint8).tobytes().decode())


class NpzStreamWriter:
    """NpzStreamWriter writes a compressed .npz whose arrays grow along axis 0.

    Rows are spooled to temporary files next to the output so memory stays
    bounded; close() writes the zip (Deflate, .npy v1.0 members) to a
    temporary name and renames it into place, so a partial file is never left
    under the final name.
    """

    def __init__(self, path: Path | str, compresslevel: int = 1) -> None:
        self.path = Path(path)
        self.compresslevel = compresslevel
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._dir = Path(tempfile.mkdtemp(prefix=f".{self.path.name}.", dir=self.path.parent))
        # name -> (dtype, row shape, rows written, spool file)
        self._parts: dict[str, list[Any]] = {}
        self._whole: dict[str, np.ndarray] = {}

    def declare(self, name: str, dtype, row_shape: tuple[int, ...] = ()) -> None:
        """declare registers a growing array so it exists even with zero rows."""
        if name not in self._parts:
            f = open(self._dir / f"{name}.raw", "wb")
            self._parts[name] = [np.dtype(dtype).newbyteorder("<"), tuple(row_shape), 0, f]

    def append(self, name: str, rows: np.ndarray) -> None:
        """append adds rows (shape (n, *row_shape)) to a growing array."""
        rows = np.asarray(rows)
        if name not in self._parts:
            self.declare(name, rows.dtype, rows.shape[1:])
        dt, shape, n, f = self._parts[name]
        if tuple(rows.shape[1:]) != shape:
            raise ValueError(f"{name}: row shape {rows.shape[1:]}, want {shape}")
        f.write(np.ascontiguousarray(rows, dtype=dt).tobytes())
        self._parts[name][2] = n + rows.shape[0]

    def put(self, name: str, a: np.ndarray) -> None:
        """put stores a complete array."""
        self._whole[name] = np.asarray(a)

    def close(self, meta: dict[str, Any] | None = None) -> None:
        """close writes the archive and removes the spool directory."""
        if meta is not None:
            self.put("meta", meta_array(meta))
        tmp = self.path.with_name(f".{self.path.name}.partial")
        try:
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=self.compresslevel, allowZip64=True) as z:
                for name, (dt, shape, n, f) in self._parts.items():
                    f.close()
                    hdr = io.BytesIO()
                    np.lib.format.write_array_header_1_0(
                        hdr, {"descr": np.lib.format.dtype_to_descr(dt), "fortran_order": False, "shape": (n, *shape)}
                    )
                    with z.open(f"{name}.npy", "w", force_zip64=True) as w, open(self._dir / f"{name}.raw", "rb") as r:
                        w.write(hdr.getvalue())
                        shutil.copyfileobj(r, w, 1 << 24)
                for name, a in self._whole.items():
                    with z.open(f"{name}.npy", "w", force_zip64=True) as w:
                        np.lib.format.write_array(w, np.ascontiguousarray(a), version=(1, 0))
            os.replace(tmp, self.path)
        finally:
            self.abort()
            tmp.unlink(missing_ok=True)

    def abort(self) -> None:
        """abort discards everything written so far."""
        for _, _, _, f in self._parts.values():
            f.close()
        shutil.rmtree(self._dir, ignore_errors=True)


# --- provenance -------------------------------------------------------------


def git_info(repo: Path) -> dict[str, Any]:
    """git_info returns commit, describe string and dirty flags of a working tree.

    "dirty" is set by modified tracked files and by untracked (not ignored)
    files, so code that is not committed yet (e.g. a new package) cannot pass
    for the commit. "modified" counts tracked changes only. The commit alone
    does not identify the code of a dirty tree; outputs also record
    source_digest() of the sources that produced them.
    """

    def git(*args: str) -> str:
        r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
        return r.stdout.strip() if r.returncode == 0 else ""

    status = git("status", "--porcelain", "--untracked-files=normal").splitlines()
    untracked = sum(line.startswith("??") for line in status)
    return {
        "commit": git("rev-parse", "HEAD"),
        "describe": git("describe", "--always", "--dirty", "--tags"),
        "dirty": bool(status),
        "modified": len(status) - untracked,
        "untracked": untracked,
    }


# PY_SOURCES selects the Python sources of the training package.
PY_SOURCES = (".py",)
# GO_SOURCES selects the Go sources and module files (m2vcdata and the library).
GO_SOURCES = (".go", "go.mod", "go.sum")


def source_files(root: Path, suffixes: tuple[str, ...]) -> list[Path]:
    """source_files lists the files under root whose name ends with one of suffixes, sorted.

    Hidden directories and __pycache__ are skipped.
    """
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d != "__pycache__")
        out += [Path(dirpath) / f for f in filenames if f.endswith(suffixes)]
    return sorted(out)


def source_digest(root: Path, suffixes: tuple[str, ...]) -> dict[str, Any]:
    """source_digest returns a sha256 over the relative names and contents of the source files under root."""
    h = hashlib.sha256()
    files = source_files(root, suffixes)
    for f in files:
        h.update(f.relative_to(root).as_posix().encode() + b"\0")
        h.update(f.read_bytes())
        h.update(b"\0")
    return {"root": root.name, "files": len(files), "sha256": h.hexdigest()}


def code_files(*modules: str) -> list[Path]:
    """code_files returns the source files of the named modules of this package (staleness inputs)."""
    pkg = Path(__file__).resolve().parent
    return [pkg / f"{m}.py" for m in modules]


def file_info(path: Path) -> dict[str, Any]:
    """file_info returns name, size and modification time of an input file."""
    st = path.stat()
    return {"name": path.name, "size": st.st_size, "mtime": int(st.st_mtime)}


def provenance() -> dict[str, Any]:
    """provenance returns the version metadata common to all outputs."""
    return {
        "m2vconceal": git_info(REPO),
        "python_sources": source_digest(Path(__file__).resolve().parent, PY_SOURCES),
        "decoder": decoder_metadata(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def setup_logging(logfile: Path | None = None, level: int = logging.INFO) -> None:
    """setup_logging logs to stderr and, if given, appends to logfile."""
    root = logging.getLogger()
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(process)d %(levelname)s %(name)s: %(message)s")
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in root.handlers):
        h = logging.StreamHandler()
        h.setFormatter(fmt)
        root.addHandler(h)
    if logfile is not None:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        h = logging.FileHandler(logfile)
        h.setFormatter(fmt)
        root.addHandler(h)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Helpers of the m2vconceal training package.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify-decoder", help="compare the pinned decoder options with the library defaults")
    v.add_argument("file", type=Path, help="TS file to decode (a tsfixer trim output with damage is best)")
    v.add_argument("--frames", type=int, default=1000, help="frames to compare (default %(default)s)")
    args = parser.parse_args(argv)
    if args.cmd == "verify-decoder":
        r = verify_decoder_options(args.file, args.frames)
        print(json.dumps(r, indent=2))
        return 0 if r["equal"] else 1
    return 2


if __name__ == "__main__":
    sys.exit(_main())
