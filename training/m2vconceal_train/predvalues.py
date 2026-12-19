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
        [--fold <fold> | --only REC_ID ...] [--workers 6] [--dry-run]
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

from . import cache, common, dataset, pipeline, registry

log = logging.getLogger("m2vconceal_train.predvalues")

# VALUES_KEY is the m2vcrun output map that m2vcdata takes as values.
VALUES_KEY = "visible"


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


def _run(cmd: list[str], out: Path, logfile: Path, dry: bool) -> None:
    """_run runs a command that writes pipeline._partial(out), with its output appended to logfile, then renames
    it to out."""
    tmp = pipeline._partial(out)
    cmd = [str(tmp) if c == str(out) else c for c in cmd]
    log.info("%s", " ".join(cmd))
    if dry:
        return
    try:
        with logfile.open("a") as f:
            f.write(f"$ {' '.join(cmd)}\n")
            f.flush()
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def one(rec_id: str, k: int, name: str, weights: Path, digest: str, m2vcrun: Path, m2vcdata: Path,
        delete_bits: bool, dry: bool, tools: dict[str, str] | None = None) -> dict[str, Any]:
    """one runs the three steps for one realisation and returns what was done.

    tools holds the SHA-256 of the m2vcrun and m2vcdata binaries
    (m2vcrun_sha256, m2vcdata_sha256); a step made with another binary or
    other weights is redone.
    """
    tools = tools if tools is not None else {"m2vcrun_sha256": sha256(m2vcrun), "m2vcdata_sha256": sha256(m2vcdata)}
    run_want = {"weights_sha256": digest, "m2vcrun_sha256": tools["m2vcrun_sha256"]}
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
    if (entry is not None and all(entry.get(key) == v for key, v in {"weights_sha256": digest, **tools}.items())
            and not cache.stale_reason(rec_id, k)):
        return {"rec_id": rec_id, "k": k, "done": [], "skipped": "cache current"}
    if not _fresh(pred, [trim, weights], stamp, run_want):
        _run([str(m2vcrun), "-weights", str(weights), "-i", str(trim), "-o", str(pred)], pred, logfile, dry)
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
        m = cache.read_manifest(cache.cache_dir(rec_id, k))
        assert m is not None
        m["values"][name].update(weights_sha256=digest, weights=str(weights), **tools)
        cache.write_json(cache.cache_dir(rec_id, k) / "manifest.json", m)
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
    print("predvalues selftest: passed")


def main(argv: list[str] | None = None) -> int:
    """main is the command-line entry point."""
    parser = argparse.ArgumentParser(description="Predictions of a model as the value source of R-pred.")
    parser.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    parser.add_argument("--weights", type=Path, help="weights of the non-recurrent model")
    parser.add_argument("--name", help="value source name, such as pred_<fold>")
    parser.add_argument("--fold", default=None, help="the training recordings of this fold (a registry fold or all)")
    parser.add_argument("--only", nargs="*", help="rec_ids instead of a fold")
    parser.add_argument("--workers", type=int, default=6, help="realisations in parallel")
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
    tools = {"m2vcrun_sha256": sha256(args.m2vcrun), "m2vcdata_sha256": sha256(args.m2vcdata)}
    tasks = [(rec, k) for rec in recs for k in range(registry.REALISATIONS)]
    failed = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(one, rec, k, args.name, weights, digest, args.m2vcrun, args.m2vcdata,
                               args.delete_bits, args.dry_run, tools): (rec, k) for rec, k in tasks}
        for f in as_completed(futures):
            try:
                log.info("%s", json.dumps(f.result()))
            except Exception as e:  # noqa: BLE001 - counted and reported
                failed += 1
                log.error("%s: %s", futures[f], e)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
