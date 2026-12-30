"""Weights files of models A and B ("M2VCNN", version 1), read by the Go package internal/nn.

Layout (little endian)::

    bytes 0-7   b"M2VCNN\\0\\0"
    uint32      version = 1
    uint32      header length L, then L bytes of UTF-8 JSON
    ...         the tensors in header order, float32, row-major, contiguous
    uint32      CRC-32 (IEEE, zlib.crc32) of everything before it

Header keys: model ("A" or "B", the kind of model.py), feature_schema (1 for
A, 2 for B by default), channels, scalars, width, dilations,
threshold (operating point on p), label_threshold, tensors ([{name, shape}] in
file order, fixed by the architecture, see model.py) and meta. meta is free
form but must hold the keys of REQUIRED_META; training_meta() fills them.

Weights files are published, so their meta must not name the private
recordings (see registry.py): it holds counts, digests and a fold index
("all" for the shipped model), never rec_ids, series, fold or network names,
run names or value-source names. encode() enforces this (check_public): it
refuses a meta with a run of 12 digits that starts with 19 or 20 (the shape
of a rec_id) or with a name of the registry in use, when there is one. The
local run directory keeps the full details (data.json, result.json).
``publish`` rewrites a weights file with the public form of its meta,
converting a meta written before this rule, and keeps its tensors and
threshold bit for bit.

Run ``python -m m2vconceal_train.export --selftest`` for the round-trip checks,
``python -m m2vconceal_train.export --show FILE`` to print a header, or
``python -m m2vconceal_train.export publish SRC DST [--git-commit C]`` to
rewrite a weights file for publication.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import struct
import sys
import time
import zlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import common, registry
from .model import FILM_HIDDEN, KIND_A, KIND_B, KINDS, Model, ModelA, ModelB, make

# MAGIC opens every weights file.
MAGIC = b"M2VCNN\x00\x00"
# VERSION is the format version written and read here.
VERSION = 1
# MODEL_NAME is the header value of "model" for model A; MODEL_NAMES are all
# values the Go loader accepts (the kinds of model.py).
MODEL_NAME = KIND_A.name
MODEL_NAMES = tuple(KINDS)
# FEATURE_SCHEMA is the feature schema version model A is trained on; that of
# a kind is KINDS[kind].feature_schema (2 for model B).
FEATURE_SCHEMA = KIND_A.feature_schema
# LABEL_THRESHOLD is the threshold on d_mean that defines the labels (t = 8).
LABEL_THRESHOLD = 8.0
# REQUIRED_META are the keys every header's meta must hold: a description of
# the training data, the label decoder, the tsfixer commit of the data, the
# fold, the m2vconceal git commit and the creation date.
REQUIRED_META = ("data", "decoder", "tsfixer_commit", "fold", "git_commit", "created")
# PREFIX is the size of the magic number, the version and the header length.
PREFIX = len(MAGIC) + 8
# HEADER_KEYS are the keys of the header; each must appear exactly once, and
# no other key may appear (headerKeys in internal/nn).
HEADER_KEYS = (
    "model",
    "feature_schema",
    "channels",
    "scalars",
    "width",
    "dilations",
    "threshold",
    "label_threshold",
    "tensors",
    "meta",
)
# TENSOR_KEYS are the keys a tensor entry of the header may hold.
TENSOR_KEYS = frozenset(("name", "shape"))
# The limits below are those of internal/nn.
# MAX_SIZE is the size limit of a weights file in bytes.
MAX_SIZE = 64 << 20
# MAX_CHANNELS limits the input channels, the scalars and the width.
MAX_CHANNELS = 4096
# MAX_BLOCKS limits the number of residual blocks.
MAX_BLOCKS = 256
# MAX_DILATION limits the dilation of a block.
MAX_DILATION = 1 << 16
# MAX_FEATURE_SCHEMA limits the feature schema version.
MAX_FEATURE_SCHEMA = 2**31 - 1
# MAX_VALUES limits the number of tensor values.
MAX_VALUES = MAX_SIZE // 4


# FOLD_ALL is the fold of the shipped model, trained on every labelled recording (dataset.FOLD_ALL).
FOLD_ALL = "all"
# DATE_ID matches a run of 12 digits that starts with 19 or 20: the shape of a rec_id.
DATE_ID = re.compile(r"(?:19|20)[0-9]{10}")
# HEX_DIGEST matches a whole git commit (optionally "-dirty") or SHA-256 digest, which check_public skips.
HEX_DIGEST = re.compile(r"[0-9a-f]{40}(?:-dirty)?|[0-9a-f]{64}")
# VALUE_KINDS describe the recurrent values of a model without naming their value source.
VALUE_KINDS = {
    "none": "none",
    "label": "teacher-forced labels",
    "pred": "predictions of an earlier model (its weights digest is values_weights_sha256)",
}


class FormatError(ValueError):
    """FormatError reports a weights file that does not follow the format."""


class PrivateMetaError(ValueError):
    """PrivateMetaError reports a weights meta that would publish private details of the recordings."""


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """_unique_keys builds a JSON object and rejects a repeated key, as Go's encoding/json/v2 does."""
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise FormatError(f"duplicate key {k!r}")
        obj[k] = v
    return obj


def _no_constant(name: str) -> Any:
    """_no_constant rejects the non-JSON constants NaN, Infinity and -Infinity."""
    raise FormatError(f"{name} is not JSON")


def _float(text: str) -> float:
    """_float parses a JSON number with a fraction or an exponent; it must fit a float64."""
    v = float(text)
    if not math.isfinite(v):
        raise FormatError(f"number {text} out of range")
    return v


def _int(text: str) -> int:
    """_int parses a JSON integer; it must fit a float64, as Go decodes meta numbers to float64."""
    if not math.isfinite(float(text)):
        raise FormatError(f"number {text[:20]}... out of range")
    return int(text)


def parse_header(raw: bytes) -> Any:
    """parse_header decodes the JSON header as strictly as Go's encoding/json/v2.

    The text must be UTF-8 holding a single JSON value; NaN and Infinity,
    repeated keys, numbers beyond float64 and unpaired surrogates are rejected.
    """
    try:
        header = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_keys,
            parse_constant=_no_constant,
            parse_float=_float,
            parse_int=_int,
        )
        # Unpaired surrogates (from \ud800 escapes) cannot be encoded.
        json.dumps(header, ensure_ascii=False).encode("utf-8")
    except (UnicodeError, ValueError) as e:
        if isinstance(e, FormatError):
            raise
        raise FormatError(f"bad header: {e}") from e
    return header


def _is_int(v: Any) -> bool:
    """_is_int reports whether v is a JSON integer (bool excluded)."""
    return type(v) is int


def _is_number(v: Any) -> bool:
    """_is_number reports whether v is a JSON number (bool excluded)."""
    return type(v) in (int, float)


def check_header(header: Any) -> list[tuple[str, list[int]]]:
    """check_header checks a decoded header as parseHeader and readTensors in internal/nn do.

    It returns the expected (name, shape) list and raises FormatError for a
    header that the Go loader rejects.
    """
    if not isinstance(header, dict):
        raise FormatError("header is not a JSON object")
    missing = [k for k in HEADER_KEYS if k not in header]
    if missing:
        raise FormatError(f"header lacks the keys {missing}")
    unknown = sorted(set(header) - set(HEADER_KEYS))
    if unknown:
        raise FormatError(f"unknown header keys {unknown}")
    if not isinstance(header["model"], str) or header["model"] not in MODEL_NAMES:
        raise FormatError(f"model {header['model']!r}, want one of {MODEL_NAMES}")
    fs = header["feature_schema"]
    if not _is_int(fs) or not 1 <= fs <= MAX_FEATURE_SCHEMA:
        raise FormatError(f"feature schema {fs!r}")
    for key in ("channels", "scalars", "width"):
        v = header[key]
        if not _is_int(v) or not 1 <= v <= MAX_CHANNELS:
            raise FormatError(f"{key} {v!r}")
    dilations = header["dilations"]
    if not isinstance(dilations, list) or not 1 <= len(dilations) <= MAX_BLOCKS:
        raise FormatError(f"dilations {dilations!r}")
    for i, d in enumerate(dilations):
        if not _is_int(d) or not 1 <= d <= MAX_DILATION:
            raise FormatError(f"dilation {d!r} of block {i}")
    t = header["threshold"]
    if not _is_number(t) or not 0.0 <= t <= 1.0:
        raise FormatError(f"threshold {t!r} outside [0, 1]")
    lt = header["label_threshold"]
    if not _is_number(lt) or not math.isfinite(lt) or lt < 0:
        raise FormatError(f"label threshold {lt!r}")
    if not isinstance(header["meta"], dict):
        raise FormatError("no meta object")
    entries = header["tensors"]
    if not isinstance(entries, list):
        raise FormatError("tensors is not a list")
    got: list[tuple[Any, Any]] = []
    for x in entries:
        if x is None:
            x = {}
        if not isinstance(x, dict) or not set(x) <= TENSOR_KEYS:
            raise FormatError(f"bad tensor entry {x!r}")
        name, shape = x.get("name", ""), x.get("shape")
        if not isinstance(name, str):
            raise FormatError(f"tensor name {name!r}")
        if shape is not None and (not isinstance(shape, list) or not all(_is_int(v) for v in shape)):
            raise FormatError(f"tensor shape {shape!r}")
        got.append((name, shape))
    tensors = expected_tensors(header["channels"], header["scalars"], header["width"], dilations)
    if got != tensors:
        raise FormatError(f"tensors {got} differ from the architecture {tensors}")
    total = sum(math.prod(s) for _, s in tensors)
    if total > MAX_VALUES:
        raise FormatError(f"{total} tensor values, more than {MAX_VALUES}")
    return tensors


def expected_tensors(channels: int, scalars: int, width: int, dilations: list[int]) -> list[tuple[str, list[int]]]:
    """expected_tensors returns the (name, shape) list that the architecture fixes, in file order."""
    c = width
    out: list[tuple[str, list[int]]] = [
        ("film.0.weight", [FILM_HIDDEN, scalars]),
        ("film.0.bias", [FILM_HIDDEN]),
        ("film.2.weight", [2 * c, FILM_HIDDEN]),
        ("film.2.bias", [2 * c]),
        ("stem.weight", [c, channels]),
        ("stem.bias", [c]),
    ]
    for i in range(len(dilations)):
        out += [
            (f"blocks.{i}.dw.weight", [c, 1, 3, 3]),
            (f"blocks.{i}.dw.bias", [c]),
            (f"blocks.{i}.pw.weight", [c, c]),
            (f"blocks.{i}.pw.bias", [c]),
        ]
    out += [("head.weight", [1, 2 * c]), ("head.bias", [1])]
    return out


def training_meta(data: str, fold: str, **extra: Any) -> dict[str, Any]:
    """training_meta returns a meta object with the required keys filled from the environment.

    data describes the training data (recordings, realisations, label rule),
    fold names the fold ("all" for the shipped model). extra keys are added.
    """
    git = common.git_info(common.REPO)
    meta: dict[str, Any] = {
        "data": data,
        "decoder": common.decoder_metadata(),
        "tsfixer_commit": common.TSFIXER_COMMIT,
        "fold": fold,
        "git_commit": git["commit"] + ("-dirty" if git["dirty"] else ""),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    meta.update(extra)
    return meta


def data_text(recordings: int, networks: int | None, realisations: int, train_pictures: int, holdout: str,
              recurrent: str, label_threshold: float = LABEL_THRESHOLD) -> str:
    """data_text returns the public description of the training data (meta "data"): counts only, no names."""
    nets = f" from {networks} networks" if networks is not None else ""
    return (f"m2vconceal injected-loss realisations of {recordings} broadcast recordings{nets}, {realisations} realisations each, "
            f"tsfixer trim, labels y = d_mean > {label_threshold:g} (FFmpeg concealment), MBs in S = lost | reach; "
            f"{train_pictures} training pictures; {holdout}; recurrent values: {VALUE_KINDS[recurrent]}")


def public_fold(fold: str, reg: registry.Registry | None = None) -> str | int:
    """public_fold returns the name-free form of a fold: "all", or the fold's position in the registry."""
    if fold == FOLD_ALL:
        return FOLD_ALL
    names = [f.name for f in (reg or registry.current()).folds]
    if fold not in names:
        raise KeyError(f"unknown fold {fold!r}")
    return names.index(fold)


def network_count(rec_ids: Iterable[str], reg: registry.Registry | None = None) -> int | None:
    """network_count returns the number of networks of the recordings, or None if one is not registered."""
    reg = reg or registry.available()
    if reg is None:
        return None
    by_id = {r.rec_id: r for r in reg.recordings}
    rec_ids = list(rec_ids)
    if not all(r in by_id for r in rec_ids):
        return None
    return len({by_id[r].network for r in rec_ids})


def public_fold_runs(runs: list[dict[str, Any]], reg: registry.Registry | None = None) -> list[dict[str, Any]]:
    """public_fold_runs returns the name-free entries of the fold runs of a final run (fold_consensus)."""
    return [{"fold": public_fold(r["fold"], reg), "seed": r["seed"], "best_epoch": r["best_epoch"],
             "threshold": r["threshold"]} for r in runs]


def public_split(split: dict[str, Any] | None) -> dict[str, Any] | None:
    """public_split returns the split parameters of a run without the recordings and the value source name."""
    if split is None:
        return None
    return {k: split[k] for k in ("val_fraction", "buffer", "holdout") if k in split}


def _strings(obj: Any, path: str = "meta") -> Iterable[tuple[str, str, bool]]:
    """_strings yields (where, text, is_number) for every key, string and integer in obj."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield f"{path} key", str(k), False
            yield from _strings(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _strings(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        yield path, obj, False
    elif type(obj) is int:
        yield path, str(obj), True


def private_findings(meta: Any, names: Iterable[str] = ()) -> list[str]:
    """private_findings lists what in meta looks private: rec_id-shaped digit runs and the given names.

    Whole commit and SHA-256 digests are skipped. Names are matched in keys
    and strings, case-insensitively; names made of digits (network IDs)
    only as whole numbers.
    """
    patterns = []
    for n in sorted(set(names)):
        if not n:
            continue
        if n.isdigit():
            patterns.append((n, re.compile(rf"(?<![0-9]){re.escape(n)}(?![0-9])")))
        else:
            patterns.append((n, re.compile(re.escape(n), re.IGNORECASE)))
    out = []
    for where, text, number in _strings(meta):
        if not number and HEX_DIGEST.fullmatch(text):
            continue
        if DATE_ID.search(text):
            out.append(f"{where}: a rec_id-shaped number")
        if number:
            continue
        for n, pat in patterns:
            if pat.search(text):
                out.append(f"{where}: the registry name {n!r}")
    return out


def check_public(meta: Any, names: Iterable[str] | None = None) -> None:
    """check_public raises PrivateMetaError if meta holds a private detail (private_findings).

    names default to the private names of the registry in use, if there is one.
    """
    if names is None:
        reg = registry.available()
        names = reg.private_names() if reg is not None else []
    found = private_findings(meta, names)
    if found:
        raise PrivateMetaError("the weights meta must not name the private recordings: " + "; ".join(found))


def encode(
    model: Model,
    threshold: float,
    meta: dict[str, Any],
    feature_schema: int | None = None,
    label_threshold: float = LABEL_THRESHOLD,
    private: Iterable[str] | None = None,
) -> bytes:
    """encode returns the weights file of model with the given header values.

    The header names the kind of the model ("model"); feature_schema
    defaults to that of the kind. The meta must hold REQUIRED_META and pass
    check_public with the names private (default: those of the registry in
    use, if any).
    """
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        raise ValueError(f"meta lacks {missing}")
    check_public(meta, private)
    hp = model.hyperparameters()
    tensors = expected_tensors(**hp)  # type: ignore[arg-type]
    state = model.state_dict()
    if list(state) != [name for name, _ in tensors]:
        raise ValueError(f"parameters {list(state)} differ from the format")
    if feature_schema is None:
        feature_schema = KINDS[model.kind].feature_schema
    header = {
        "model": model.kind,
        "feature_schema": feature_schema,
        **hp,
        "threshold": float(threshold),
        "label_threshold": float(label_threshold),
        "tensors": [{"name": n, "shape": s} for n, s in tensors],
        "meta": meta,
    }
    raw = json.dumps(header, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    # The Go loader must accept what is written here.
    check_header(parse_header(raw))
    buf = io.BytesIO()
    buf.write(MAGIC)
    buf.write(struct.pack("<II", VERSION, len(raw)))
    buf.write(raw)
    for name, shape in tensors:
        v = state[name].detach().to("cpu", torch.float32).numpy()
        if list(v.shape) != shape:
            raise ValueError(f"{name} has shape {list(v.shape)}, want {shape}")
        if not np.isfinite(v).all():
            raise ValueError(f"{name} has values that are not finite")
        buf.write(np.ascontiguousarray(v, dtype="<f4").tobytes())
    body = buf.getvalue()
    return body + struct.pack("<I", zlib.crc32(body))


def write(path: Path | str, model: Model, threshold: float, meta: dict[str, Any], **kwargs: Any) -> int:
    """write writes the weights file of model to path and returns its size."""
    data = encode(model, threshold, meta, **kwargs)
    Path(path).write_bytes(data)
    return len(data)


def decode(data: bytes) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """decode checks a weights file as the Go loader does and returns (header, tensors by name).

    A file decode accepts is one internal/nn accepts and the reverse; the
    shared cases of testdata/nn/headers.json check this.
    """
    if len(data) < PREFIX + 4:
        raise FormatError(f"file of {len(data)} bytes is too short")
    if data[: len(MAGIC)] != MAGIC:
        raise FormatError(f"bad magic number {data[:len(MAGIC)]!r}")
    version, length = struct.unpack_from("<II", data, len(MAGIC))
    if version != VERSION:
        raise FormatError(f"version {version}, want {VERSION}")
    end = len(data) - 4
    (want,) = struct.unpack_from("<I", data, end)
    if zlib.crc32(data[:end]) != want:
        raise FormatError("checksum mismatch")
    if length > end - PREFIX:
        raise FormatError(f"header length {length} exceeds the file")
    header = parse_header(data[PREFIX : PREFIX + length])
    tensors = check_header(header)
    payload = data[PREFIX + length : end]
    total = sum(math.prod(s) for _, s in tensors)
    if len(payload) != 4 * total:
        raise FormatError(f"{len(payload)} bytes of tensors, want {4 * total}")
    values = np.frombuffer(payload, dtype="<f4").astype(np.float32)
    if not np.isfinite(values).all():
        raise FormatError("values that are not finite")
    out: dict[str, np.ndarray] = {}
    off = 0
    for name, shape in tensors:
        n = math.prod(shape)
        out[name] = values[off : off + n].reshape(shape)
        off += n
    return header, out


def read(path: Path | str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """read reads and checks the weights file at path of at most MAX_SIZE bytes; see decode."""
    data = Path(path).read_bytes()
    if len(data) > MAX_SIZE:
        raise FormatError(f"file larger than {MAX_SIZE} bytes")
    return decode(data)


def from_bytes(data: bytes, device: str | torch.device = "cpu") -> tuple[Model, dict[str, Any]]:
    """from_bytes returns the model (ModelA or ModelB, by the header's "model") and the header of a weights file."""
    header, tensors = decode(data)
    model = make(header["model"], header["channels"], header["scalars"], header["width"], header["dilations"])
    model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in tensors.items()})
    return model.to(device).eval(), header


def load(path: Path | str, device: str | torch.device = "cpu") -> tuple[Model, dict[str, Any]]:
    """load returns the model and the header of the weights file at path."""
    return from_bytes(Path(path).read_bytes(), device)


# --- publication --------------------------------------------------------------------------


def _is_public(meta: dict[str, Any]) -> bool:
    """_is_public reports whether meta has the public form (counts and a fold index, no names)."""
    return "run" not in meta and "values" not in meta and (meta.get("fold") == FOLD_ALL or type(meta.get("fold")) is int)


def public_meta(meta: dict[str, Any], reg: registry.Registry | None = None) -> dict[str, Any]:
    """public_meta returns the public form of a training meta.

    A meta already in the public form is returned as it is. A meta written
    before the rule (with the recordings in data and split, the run and
    value-source names and fold names) is converted with the registry, as
    train.export_run would write it now: the same counts, decoder, commits,
    creation date, metrics and fold runs, without the names.
    """
    if _is_public(meta):
        return dict(meta)
    reg = reg or registry.current()
    text = meta["data"]
    recs = meta["split"]["recordings"]
    found = re.search(r"\) x (\d+), .*; (\d+) training pictures; (.*); value source ", text)
    if found is None:
        raise ValueError(f"cannot read the training data description {text!r}")
    networks = network_count(recs, reg)
    if networks is None:
        raise ValueError("the meta names recordings that the registry does not have")
    out: dict[str, Any] = {
        "data": data_text(len(recs), networks, int(found.group(1)), int(found.group(2)), found.group(3),
                          meta["recurrent"]),
        "decoder": meta["decoder"],
        "tsfixer_commit": meta["tsfixer_commit"],
        "fold": public_fold(meta["fold"], reg),
        "git_commit": meta["git_commit"],
        "created": meta["created"],
        "recordings": len(recs),
        "networks": networks,
        "train_pictures": int(found.group(2)),
    }
    dropped = {"data", "fold", "run", "values", "split", "fold_runs", *out}
    for k, v in meta.items():
        if k not in dropped:
            out[k] = v
    out["split"] = public_split(meta["split"])
    if "fold_runs" in meta:
        out["fold_runs"] = public_fold_runs(meta["fold_runs"], reg)
    return _reorder(out)


# PUBLIC_ORDER is the key order of a public training meta (train.export_run); other keys follow.
PUBLIC_ORDER = ("data", "decoder", "tsfixer_commit", "fold", "git_commit", "created", "recordings", "networks",
                "train_pictures", "recurrent", "values_weights_sha256", "best_epoch", "epochs", "schedule_epochs",
                "threshold_rule", "validation", "split", "seed", "lr", "batch")


def _reorder(meta: dict[str, Any]) -> dict[str, Any]:
    """_reorder puts the keys of a public meta in PUBLIC_ORDER, fold_runs last."""
    out = {k: meta[k] for k in PUBLIC_ORDER if k in meta}
    out.update({k: v for k, v in meta.items() if k not in out and k != "fold_runs"})
    if "fold_runs" in meta:
        out["fold_runs"] = meta["fold_runs"]
    return out


def publish(src: Path, dst: Path, git_commit: str | None = None, created: str | None = None) -> dict[str, Any]:
    """publish writes to dst the weights of src with the public form of its meta (public_meta).

    git_commit and created replace those of the meta when given. The
    tensors and the header values other than meta stay bit for bit; this is
    checked on the written bytes, which must also decode. Returns the new
    header.
    """
    raw = Path(src).read_bytes()
    model, header = from_bytes(raw)
    meta = public_meta(header["meta"])
    if git_commit is not None:
        meta["git_commit"] = git_commit
    if created is not None:
        meta["created"] = created
    data = encode(model, header["threshold"], meta, header["feature_schema"], header["label_threshold"])
    new, _ = decode(data)
    for k in HEADER_KEYS:
        if k != "meta":
            assert new[k] == header[k] and type(new[k]) is type(header[k]), k
    old_len = struct.unpack_from("<I", raw, len(MAGIC) + 4)[0]
    new_len = struct.unpack_from("<I", data, len(MAGIC) + 4)[0]
    if raw[PREFIX + old_len : -4] != data[PREFIX + new_len : -4]:
        raise AssertionError("the tensors changed")
    tmp = Path(dst).with_name(Path(dst).name + ".partial")
    tmp.write_bytes(data)
    os.replace(tmp, dst)
    return new


def selftest_public() -> None:
    """selftest_public checks the guard and publish on a synthetic registry and a meta of the old form."""
    import tempfile

    torch.manual_seed(2)
    model = ModelA(channels=4, scalars=3, width=5, dilations=(1,))
    reg = registry.synthetic()
    first, second = (f.name for f in reg.folds)
    with registry.using(reg):
        recs = [r.rec_id for r in reg.training()]
        old = {
            "data": f"m2vconceal injected-loss realisations of {len(recs)} broadcast recordings ({', '.join(recs)}) x 2, "
                    "tsfixer trim, labels y = d_mean > 8 (FFmpeg concealment), MBs in S = lost | reach; 1234 training "
                    "pictures; no holdout; value source pv1_all_c5",
            "decoder": {"pyav": "test"},
            "tsfixer_commit": "0" * 40,
            "fold": FOLD_ALL,
            "git_commit": "1" * 40 + "-dirty",
            "created": "2026-01-02T03:04:05+0900",
            "run": "v1-all-c5-pred",
            "recurrent": "pred",
            "values": "pv1_all_c5",
            "values_weights_sha256": "2" * 64,
            "best_epoch": 3,
            "split": {"val_fraction": 0.15, "buffer": 30, "holdout": False, "values": "pv1_all_c5",
                      "values_weights_sha256": "2" * 64, "recordings": recs},
            "seed": 0,
            "fold_runs": [{"run": f"v1-{first}-c5-pred", "fold": first, "seed": 0, "values": f"pv1_{first}_c5",
                           "best_epoch": 3, "threshold": 0.25},
                          {"run": f"v1-{second}-c5-pred", "fold": second, "seed": 0, "values": f"pv1_{second}_c5",
                           "best_epoch": 4, "threshold": 0.5}],
        }
        # The guard refuses rec_ids, series, fold and network names and network IDs, wherever they are.
        for bad in (old, {**old, "data": "x"}, {"fold": first}, {"data": "series Alpha"}, {"data": "network Network Two"}, {"x": [{"y": "network 102"}]},
                    {"x": {first: 1}}, {"x": 202001011200}, {"x": f"v1-{second}-c5"}):
            assert private_findings(bad, reg.private_names()), bad
            try:
                encode(model, 0.5, {**{k: "x" for k in REQUIRED_META}, **bad})
            except PrivateMetaError:
                pass
            else:
                raise AssertionError(f"private meta {bad} accepted")
        assert not private_findings({"a": "1" * 40, "b": "2" * 64, "c": 1020, "d": "0.1021", "e": "network 1021"},
                                    reg.private_names())
        new = public_meta(old)
        assert new["fold"] == FOLD_ALL and new["recordings"] == len(recs) and new["networks"] == 3, new
        assert new["train_pictures"] == 1234 and new["split"] == {"val_fraction": 0.15, "buffer": 30, "holdout": False}
        assert new["fold_runs"] == [{"fold": 0, "seed": 0, "best_epoch": 3, "threshold": 0.25},
                                    {"fold": 1, "seed": 0, "best_epoch": 4, "threshold": 0.5}]
        assert "run" not in new and "values" not in new and new["created"] == old["created"]
        assert new["data"] == data_text(len(recs), 3, 2, 1234, "no holdout", "pred")
        assert not private_findings(new, reg.private_names()) and public_meta(new) == new
        with tempfile.TemporaryDirectory() as t:
            src, dst = Path(t) / "old.m2vcnn", Path(t) / "new.m2vcnn"
            # The old file is written as before the rule, without the guard.
            src.write_bytes(encode(model, 0.375, {"data": "x"} | {k: "x" for k in REQUIRED_META}, private=[]))
            body = src.read_bytes()
            h, _ = decode(body)
            raw_header = json.dumps({**h, "meta": old}, ensure_ascii=False, separators=(",", ":")).encode()
            tensors = body[PREFIX + struct.unpack_from("<I", body, len(MAGIC) + 4)[0] : -4]
            body = MAGIC + struct.pack("<II", VERSION, len(raw_header)) + raw_header + tensors
            src.write_bytes(body + struct.pack("<I", zlib.crc32(body)))
            header = publish(src, dst, git_commit="3" * 40)
            assert header["meta"]["git_commit"] == "3" * 40 and header["threshold"] == 0.375
            got, want = read(dst), read(src)
            assert all(np.array_equal(got[1][k], want[1][k]) for k in want[1])
            assert dst.read_bytes().endswith(tensors + dst.read_bytes()[-4:])
            assert publish(dst, dst)["meta"] == header["meta"]
    print("export selftest (public meta): passed")


def selftest() -> None:
    """selftest checks the round trip and that corrupt files are rejected."""
    torch.manual_seed(1)
    model = ModelA(channels=4, scalars=3, width=5, dilations=(1, 3))
    meta = {k: f"test {k}" for k in REQUIRED_META}
    data = encode(model, 0.375, meta)
    header, tensors = decode(data)
    assert header["threshold"] == 0.375 and header["label_threshold"] == LABEL_THRESHOLD
    assert header["feature_schema"] == FEATURE_SCHEMA and header["meta"] == meta
    assert header["dilations"] == [1, 3] and header["width"] == 5
    for k, v in model.state_dict().items():
        assert np.array_equal(tensors[k], v.numpy()), k
    loaded, _ = from_bytes(data)
    x, s = torch.randn(2, 4, 6, 7), torch.rand(2, 3)
    mask = torch.rand(2, 6, 7) > 0.5
    with torch.no_grad():
        assert torch.equal(model(x, s, mask)[0], loaded(x, s, mask)[0])
    assert encode(loaded, 0.375, meta) == data
    # Corruptions.
    bad = {
        "short": data[:19],
        "magic": b"M2VCNM" + data[6:],
        "checksum": data[:-1] + bytes([data[-1] ^ 1]),
        "payload": data[:-8] + data[-4:],
    }
    for name, d in bad.items():
        try:
            decode(d)
        except FormatError:
            continue
        raise AssertionError(f"{name} accepted")
    for kwargs in (
        {"threshold": 1.5, "meta": meta},
        {"threshold": 0.5, "meta": {"data": "x"}},
        {"threshold": 0.5, "meta": meta, "feature_schema": 0},
        {"threshold": 0.5, "meta": meta, "label_threshold": -1.0},
        {"threshold": 0.5, "meta": {**meta, "n": 10**400}},
        {"threshold": 0.5, "meta": {**meta, "s": "\ud800"}},
    ):
        try:
            encode(model, **kwargs)  # type: ignore[arg-type]
        except ValueError:
            continue
        raise AssertionError(f"{kwargs} accepted")
    # A model of about 4.3e9 values passes every other check.
    huge = {"channels": 1, "scalars": 1, "width": MAX_CHANNELS, "dilations": [1] * MAX_BLOCKS}
    header = {
        "model": MODEL_NAME,
        "feature_schema": 1,
        **huge,
        "threshold": 0.5,
        "label_threshold": 8,
        "tensors": [{"name": n, "shape": sh} for n, sh in expected_tensors(**huge)],  # type: ignore[arg-type]
        "meta": {},
    }
    try:
        check_header(header)
    except FormatError as e:
        assert "more than" in str(e), e
    else:
        raise AssertionError("too many values accepted")
    check_header_cases()
    selftest_kind_b()
    selftest_public()
    print("export selftest: passed")


def selftest_kind_b() -> None:
    """selftest_kind_b checks the round trip of model B and that the kind and schema survive publish."""
    import tempfile

    torch.manual_seed(4)
    channels, scalars = KIND_B.sizes(False)
    model = ModelB(channels, scalars, width=6, dilations=(1, 2))
    meta = {k: f"test {k}" for k in REQUIRED_META} | {"fold": FOLD_ALL}
    data = encode(model, 0.625, meta)
    header, tensors = decode(data)
    assert header["model"] == KIND_B.name and header["feature_schema"] == KIND_B.feature_schema == 2, header
    assert (header["channels"], header["scalars"]) == (34, 20)
    loaded, _ = from_bytes(data)
    assert isinstance(loaded, ModelB) and loaded.kind == "B"
    assert encode(loaded, 0.625, meta) == data
    x, s = torch.randn(1, channels, 5, 6), torch.rand(1, scalars)
    with torch.no_grad():
        assert torch.equal(model(x, s)[0], loaded(x, s)[0])
    # An explicit schema is written as given; the kind of A stays A.
    assert decode(encode(model, 0.5, meta, feature_schema=7))[0]["feature_schema"] == 7
    a = ModelA(4, 3, 5, (1,))
    assert decode(encode(a, 0.5, meta))[0]["model"] == "A"
    # The guard stays on for model B.
    try:
        encode(model, 0.5, meta | {"data": "recorded 202001011200"})
    except PrivateMetaError:
        pass
    else:
        raise AssertionError("private meta of model B accepted")
    with tempfile.TemporaryDirectory() as t:
        src, dst = Path(t) / "b.m2vcnn", Path(t) / "b-public.m2vcnn"
        src.write_bytes(data)
        new = publish(src, dst, git_commit="4" * 40)
        assert new["model"] == "B" and new["feature_schema"] == 2 and new["meta"]["git_commit"] == "4" * 40
        assert isinstance(load(dst)[0], ModelB)


def header_file(header: bytes, values: int) -> bytes:
    """header_file returns a weights file of a raw header and values zero values."""
    body = MAGIC + struct.pack("<II", VERSION, len(header)) + header + bytes(4 * values)
    return body + struct.pack("<I", zlib.crc32(body))


def check_header_cases(path: Path = common.REPO / "testdata" / "nn" / "headers.json") -> None:
    """check_header_cases checks that decode accepts exactly the valid headers of headers.json.

    internal/nn/weights_test.go runs the same cases through the Go loader.
    """
    corpus = json.loads(path.read_text(encoding="utf-8"))
    assert corpus["format"] == "m2vconceal nn headers 1", corpus["format"]
    for case in corpus["cases"]:
        data = header_file(case["header"].encode("utf-8"), corpus["values"])
        try:
            decode(data)
            accepted = True
        except FormatError:
            accepted = False
        assert accepted == case["valid"], f"header case {case['name']!r}: accepted {accepted}"


def main(argv: list[str] | None = None) -> int:
    """main is the command-line entry point."""
    parser = argparse.ArgumentParser(description="Weights files of models A and B.")
    parser.add_argument("--selftest", action="store_true", help="run the round-trip checks and exit")
    parser.add_argument("--show", type=Path, default=None, help="print the header of a weights file")
    sub = parser.add_subparsers(dest="command")
    pub = sub.add_parser("publish", help="rewrite a weights file with the public form of its meta")
    pub.add_argument("src", type=Path, help="weights file to read")
    pub.add_argument("dst", type=Path, help="weights file to write (may be src)")
    pub.add_argument("--git-commit", default=None, help="git commit to record (default: keep the meta's)")
    pub.add_argument("--created", default=None, help="creation date to record (default: keep the meta's)")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    if args.command == "publish":
        header = publish(args.src, args.dst, args.git_commit, args.created)
        print(json.dumps(header["meta"], indent=1, ensure_ascii=False))
        return 0
    if args.show is not None:
        header, tensors = read(args.show)
        print(json.dumps(header, indent=1, ensure_ascii=False))
        print(f"{sum(v.size for v in tensors.values())} parameters")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
