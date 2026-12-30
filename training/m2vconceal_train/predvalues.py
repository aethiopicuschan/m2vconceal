"""Value source "pred" for the recurrent variant R-pred: predictions of a previous model as prop_value.

R-pred trains a recurrent model whose prop_value carries the predictions of
a non-recurrent model instead of the labels. For every realisation of the
given recordings this module runs, in order (each step is skipped when its
output is newer than its inputs and was made with the same weights):

1. ``m2vcrun -weights W -i trim.ts -o pred_<name>.npz``: the Go estimator
   with the non-recurrent model (per-picture ``visible`` maps, the same
   pictures and order as bits.npz);
2. ``m2vcdata -i trim.ts -o bits_<name>.npz -values pred_<name>.npz
   -values-key visible``: the bits archive with the predictions as the values
   of the reference pictures (only prop_value differs from bits.npz);
3. ``cache values --name <name> --bits-name bits_<name>.npz``: prop_<name>.npy
   in the training cache.

Weights of model B (header "model": "B") are run end to end with the
decoded frames: ``python -m m2vconceal_train.frames trim.ts | m2vcrun
-frame-weights W -frames - -weights A -i trim.ts -o pred_<name>.npz``
(frames.pipe_frames). Where model B does not run, the estimator falls back
to model A: ``--a-weights``, required, the fold's model A, as the evaluation
uses it (the model A embedded in m2vcrun was trained on all recordings).
The visible maps are then those of whichever model ran, as the estimator's
recurrence would store them. The stamp records the kind and the digest of
the model A weights. Each worker of a model B run is two processes (the
decoder and m2vcrun), so ``--workers`` defaults to half as many.

``--delete-bits`` removes bits_<name>.npz after step 3 to save disk space
(about 1-3 GB per realisation); later runs then skip steps 1-2 only while the
cache entry matches the weights. pred_<name>.json and the cache entry record
the SHA-256 of the weights and of the m2vcrun and m2vcdata binaries, so a
rebuilt binary redoes the steps it made; train.py refuses a value source
whose parts come from different weights. Then train with::

    python -m m2vconceal_train.train run --fold <fold> --recurrent pred --values <name>

All outputs stay in DATA/work/<rec_id>/r<k>/ and DATA/cache. The predictions
on the training recordings come from a model trained on them, so they are
in-sample (more confident than on new data); this is what the spec asks for.

Usage (from the training directory)::

    python -m m2vconceal_train.predvalues --weights DATA/train/<run>/model.m2vcnn --name pred_<fold> \\
        [--fold <fold> | --only REC_ID ...] [--workers 6 (model B: 3)] [--dry-run]
    python -m m2vconceal_train.predvalues --weights DATA/train/<B run>/model.m2vcnn --name predb_<fold> \\
        --a-weights DATA/train/<A run of the fold>/model.m2vcnn --fold <fold> [--workers 3]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from . import cache, common, dataset, export, frames, pipeline, registry

log = logging.getLogger("m2vconceal_train.predvalues")

# VALUES_KEY is the m2vcrun output map that m2vcdata takes as values.
VALUES_KEY = "visible"
# WORKERS are the default --workers per model kind: a model B worker is two processes (decoder and m2vcrun).
WORKERS = {"A": 6, "B": 3}


def weights_kind(path: Path) -> str:
    """weights_kind returns the model kind ("A" or "B") of a weights file (its header "model")."""
    header, _ = export.read(path)
    return str(header["model"])


def m2vcrun_cmd(m2vcrun: Path, weights: Path, kind: str, trim: Path, out: Path,
                a_weights: Path | None = None, parallelism: int | None = None) -> list[str]:
    """m2vcrun_cmd returns the m2vcrun command of a model of the kind on trim.ts.

    Model A: ``-weights W``. Model B: ``-frame-weights W -frames -`` (the
    frames come on stdin, frames.pipe_frames) and ``-weights A``, the model A
    of the fallback, which m2vcrun requires with -frame-weights.
    """
    if kind == "A":
        if a_weights is not None:
            raise ValueError("a model A run takes no --a-weights")
        cmd = [str(m2vcrun), "-weights", str(weights)]
    elif kind == "B":
        if a_weights is None:
            raise ValueError("a model B run needs the model A of its fold (--a-weights)")
        cmd = [str(m2vcrun), "-frame-weights", str(weights), "-frames", "-", "-weights", str(a_weights)]
    else:
        raise ValueError(f"model kind {kind!r}")
    cmd += ["-i", str(trim), "-o", str(out)]
    if parallelism is not None:
        cmd += ["-parallelism", str(parallelism)]
    return cmd


def sha256(path: Path) -> str:
    """sha256 returns the hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _fresh(out: Path, inputs: list[Path], stamp: Path, want: dict[str, str]) -> bool:
    """_fresh reports whether out exists, is newer than inputs and its stamp records the digests of want."""
    if not out.exists() or not stamp.exists():
        return False
    have = json.loads(stamp.read_text())
    if any(have.get(k) != v for k, v in want.items()):
        return False
    t = out.stat().st_mtime
    return all(t >= p.stat().st_mtime for p in inputs)


def _run(cmd: list[str], out: Path, logfile: Path, dry: bool, frames_from: Path | None = None) -> None:
    """_run runs a command that writes pipeline._partial(out), with its output appended to logfile, then renames
    it to out. With frames_from, the decoded frames of that TS go to the command's stdin (frames.pipe_frames)."""
    tmp = pipeline._partial(out)
    cmd = [str(tmp) if c == str(out) else c for c in cmd]
    shown = " ".join(cmd) if frames_from is None else f"{frames.__name__} {frames_from} | {' '.join(cmd)}"
    log.info("%s", shown)
    if dry:
        return
    try:
        with logfile.open("a") as f:
            f.write(f"$ {shown}\n")
            f.flush()
            if frames_from is None:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
            else:
                st = frames.pipe_frames(frames_from, cmd, stdout=f, stderr=subprocess.STDOUT)
                f.write(f"frames: {st.frames} ({st.no_pts} without PTS), {st.seconds} s\n")
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def cache_meta(weights: Path, run_want: dict[str, str], tools: dict[str, str]) -> dict[str, str]:
    """cache_meta returns what the cache entry of a value source records: the weights path, run_want and tools.

    run_want and tools share m2vcrun_sha256, so they are merged as dicts, not as keyword arguments.
    """
    return {"weights": str(weights), **run_want, **tools}


def one(rec_id: str, k: int, name: str, weights: Path, digest: str, m2vcrun: Path, m2vcdata: Path,
        delete_bits: bool, dry: bool, tools: dict[str, str] | None = None, kind: str = "A",
        a_weights: Path | None = None) -> dict[str, Any]:
    """one runs the three steps for one realisation and returns what was done.

    tools holds the SHA-256 of the m2vcrun and m2vcdata binaries
    (m2vcrun_sha256, m2vcdata_sha256); a step made with another binary or
    other weights is redone. kind is that of the weights; a model B run
    takes the frames and the model A weights of the fallback (a_weights,
    required), whose digest the stamp records too.
    """
    tools = tools if tools is not None else {"m2vcrun_sha256": sha256(m2vcrun), "m2vcdata_sha256": sha256(m2vcdata)}
    run_want = {"weights_sha256": digest, "m2vcrun_sha256": tools["m2vcrun_sha256"]}
    if kind != "A":
        if a_weights is None:
            raise ValueError("a model B run needs the model A of its fold (--a-weights)")
        run_want.update(model=kind, a_weights_sha256=sha256(a_weights))
    rd = common.realisation_dir(rec_id, k)
    trim = rd / "trim.ts"
    pred = rd / f"pred_{name}.npz"
    bits = rd / f"bits_{name}.npz"
    stamp = rd / f"pred_{name}.json"
    logfile = common.logs_dir() / f"predvalues-{rec_id}-r{k}-{name}.log"
    done: list[str] = []
    t0 = time.monotonic()
    m = cache.read_manifest(cache.cache_dir(rec_id, k))
    entry = (m or {}).get("values", {}).get(name)
    meta = cache_meta(weights, run_want, tools)
    if (entry is not None and all(entry.get(key) == v for key, v in meta.items() if key != "weights")
            and not cache.stale_reason(rec_id, k)):
        return {"rec_id": rec_id, "k": k, "done": [], "skipped": "cache current"}
    if not _fresh(pred, [trim, weights], stamp, run_want):
        _run(m2vcrun_cmd(m2vcrun, weights, kind, trim, pred, a_weights), pred, logfile, dry,
             trim if kind == "B" else None)
        done.append("m2vcrun")
        if not dry:
            stamp.write_text(json.dumps({"weights": str(weights), **run_want,
                                         "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1))
    if "m2vcrun" in done or not _fresh(bits, [pred], stamp, {**run_want, **tools}):
        _run([str(m2vcdata), "-i", str(trim), "-o", str(bits), "-values", str(pred), "-values-key", VALUES_KEY],
             bits, logfile, dry)
        done.append("m2vcdata")
        if not dry:
            st = json.loads(stamp.read_text())
            st["m2vcdata_sha256"] = tools["m2vcdata_sha256"]
            stamp.write_text(json.dumps(st, indent=1))
    if not dry:
        e = cache.add_values(rec_id, k, name, bits.name, force=True)
        # Record the weights and the binaries in the cache entry, so that later runs can skip.
        with cache.manifest_update(cache.cache_dir(rec_id, k)) as m:
            m["values"][name].update(meta)
        done.append(f"cache ({e['counts']})")
        if delete_bits:
            bits.unlink()
            done.append("deleted bits")
    return {"rec_id": rec_id, "k": k, "done": done, "seconds": round(time.monotonic() - t0, 1)}


def selftest() -> None:
    """selftest checks that an output is stale for other weights, another binary or a newer input."""
    import tempfile

    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        inp, out, stamp = d / "in", d / "out", d / "stamp.json"
        inp.write_text("a")
        out.write_text("b")
        os.utime(inp, (1, 1))
        want = {"weights_sha256": "w", "m2vcrun_sha256": "r"}
        assert not _fresh(out, [inp], stamp, want)
        stamp.write_text(json.dumps(want))
        assert _fresh(out, [inp], stamp, want)
        assert not _fresh(out, [inp], stamp, {**want, "m2vcrun_sha256": "other"})
        assert not _fresh(out, [inp], stamp, {**want, "m2vcdata_sha256": "d"})
        os.utime(inp, (2 * 10**9, 2 * 10**9))
        assert not _fresh(out, [inp], stamp, want)
        # The cache entry metadata merges run_want and tools, which share m2vcrun_sha256.
        tools_ = {"m2vcrun_sha256": "r", "m2vcdata_sha256": "d"}
        entry = {"x": "y"}
        entry.update(cache_meta(Path("/w"), {**want, "model": "B"}, tools_))
        assert entry == {"x": "y", "weights": "/w", "weights_sha256": "w", "m2vcrun_sha256": "r", "model": "B",
                         "m2vcdata_sha256": "d"}
        # The commands of the two kinds; model B reads the frames from stdin.
        r, w, a = Path("/b/m2vcrun"), Path("/w.m2vcnn"), Path("/a.m2vcnn")
        assert m2vcrun_cmd(r, w, "A", Path("t.ts"), Path("o.npz")) == [
            "/b/m2vcrun", "-weights", "/w.m2vcnn", "-i", "t.ts", "-o", "o.npz"]
        assert m2vcrun_cmd(r, w, "B", Path("t.ts"), Path("o.npz"), a, 1) == [
            "/b/m2vcrun", "-frame-weights", "/w.m2vcnn", "-frames", "-", "-weights", "/a.m2vcnn", "-i", "t.ts", "-o",
            "o.npz", "-parallelism", "1"]
        for bad in (lambda: m2vcrun_cmd(r, w, "A", Path("t"), Path("o"), a),
                    lambda: m2vcrun_cmd(r, w, "B", Path("t"), Path("o")),
                    lambda: m2vcrun_cmd(r, w, "C", Path("t"), Path("o"))):
            try:
                bad()
            except ValueError:
                continue
            raise AssertionError("invalid m2vcrun command accepted")
        # _run with frames: the frames of the TS reach the command's stdin; the output is renamed into place.
        from . import features

        tools = features.build_tools(d, ("m2vcsynth",))
        ts = d / "s.ts"
        subprocess.run([str(tools["m2vcsynth"]), "-o", str(ts), "-seed", "2"], check=True, capture_output=True)
        res = d / "res.txt"
        script = ("import sys; from m2vconceal_train import frames; "
                  "open(sys.argv[1], 'w').write(str(len(list(frames.read_stream(sys.stdin.buffer)))))")
        _run([sys.executable, "-c", script, str(res)], res, d / "log", False, ts)
        assert int(res.read_text()) == len(list(frames.decoded_frames(ts))) > 0
        assert not pipeline._partial(res).exists()
        # Model kinds come from the weights header.
        from .model import ModelB

        meta = {k_: "x" for k_ in export.REQUIRED_META} | {"fold": "all"}
        export.write(d / "b.m2vcnn", ModelB(4, 3, 2, (1,)), 0.5, meta, private=[])
        assert weights_kind(d / "b.m2vcnn") == "B"
    print("predvalues selftest: passed")


def main(argv: list[str] | None = None) -> int:
    """main is the command-line entry point."""
    parser = argparse.ArgumentParser(description="Predictions of a model as the value source of R-pred.")
    parser.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    parser.add_argument("--weights", type=Path, help="weights of the non-recurrent model (model A or B)")
    parser.add_argument("--a-weights", type=Path, default=None,
                        help="model B (required): the model A of the fold, for the fallback")
    parser.add_argument("--name", help="value source name, such as pred_<fold>")
    parser.add_argument("--fold", default=None, help="the training recordings of this fold (a registry fold or all)")
    parser.add_argument("--only", nargs="*", help="rec_ids instead of a fold")
    parser.add_argument("--workers", type=int, default=None,
                        help="realisations in parallel (default: 6, model B 3, as each is two processes)")
    parser.add_argument("--m2vcrun", type=Path, default=common.bin_dir() / "m2vcrun")
    parser.add_argument("--m2vcdata", type=Path, default=common.bin_dir() / "m2vcdata")
    parser.add_argument("--delete-bits", action="store_true", help="delete bits_<name>.npz once cached")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    if args.weights is None or args.name is None:
        parser.error("--weights and --name are required")
    if args.name == cache.LABEL_VALUES or not args.name.isidentifier():
        parser.error(f"invalid value source name {args.name!r}")
    if args.fold is None and not args.only:
        parser.error("give --fold or --only")
    if args.fold is not None:
        try:
            dataset.check_fold(args.fold)
        except KeyError as e:
            parser.error(e.args[0])
    for tool in (args.m2vcrun, args.m2vcdata):
        if not tool.exists():
            parser.error(f"{tool} not found (build it first)")
    recs = args.only or dataset.fold_recordings(args.fold)
    logfile = common.logs_dir() / f"predvalues-{time.strftime('%Y%m%d-%H%M%S')}.log"
    logfile.parent.mkdir(parents=True, exist_ok=True)
    common.setup_logging(logfile)
    tree = pipeline.go_sources()["sha256"]
    if pipeline.binary_digest(args.m2vcdata) != tree:
        log.warning("%s was not built from the current Go sources; bits_%s.npz may differ from bits.npz in more "
                    "than prop_value (run the pipeline build step)", args.m2vcdata, args.name)
    weights = args.weights.resolve()
    digest = sha256(weights)
    kind = weights_kind(weights)
    a_weights = args.a_weights.resolve() if args.a_weights else None
    if kind == "A" and a_weights is not None:
        parser.error("--a-weights is for model B weights")
    if a_weights is not None and weights_kind(a_weights) != "A":
        parser.error(f"{a_weights} is not a model A")
    if kind == "B" and a_weights is None:
        parser.error("model B needs --a-weights, the model A of the fold (the embedded one was trained on all "
                     "recordings)")
    workers = args.workers if args.workers is not None else WORKERS[kind]
    tools = {"m2vcrun_sha256": sha256(args.m2vcrun), "m2vcdata_sha256": sha256(args.m2vcdata)}
    tasks = [(rec, k) for rec in recs for k in range(registry.REALISATIONS)]
    failed = 0
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(one, rec, k, args.name, weights, digest, args.m2vcrun, args.m2vcdata,
                               args.delete_bits, args.dry_run, tools, kind, a_weights): (rec, k) for rec, k in tasks}
        for f in as_completed(futures):
            try:
                log.info("%s", json.dumps(f.result()))
            except Exception as e:  # noqa: BLE001 - counted and reported
                failed += 1
                log.error("%s: %s", futures[f], e)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
