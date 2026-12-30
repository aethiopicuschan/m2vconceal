"""Go end-to-end inner validation of a run: m2vcrun with the model's own predictions as the recurrent values.

train.py validates in PyTorch on the cache, where prop_value of a recurrent
model comes from its value source: the labels (R-label, teacher forcing) or
the predictions of another model (R-pred). At inference the Estimator feeds
the model's own estimates back instead, so the PyTorch validation of a
recurrent model is shifted and must not choose its epoch or its threshold.

For candidate epochs of a run (the per-epoch checkpoints that train.py keeps
in ``epochs/``; ``best.pt`` for runs without them), this module:

1. exports the checkpoint to ``goval/epoch-<e>.m2vcnn``;
2. runs ``m2vcrun -weights`` on trim.ts of every realisation of the run's
   training recordings (``--workers`` in parallel; the output goes to
   ``goval/epoch-<e>/`` and is deleted once scored unless ``--keep``);
3. keeps the run's inner validation (the same pictures as train.py: the tail
   of the clean trim, ``val_limit`` ignored) and joins ``visible`` to the
   cache by bits row (pts and decode_index are checked);
4. fills the same float16 histograms as train.py (model, B2, B3) and writes
   ``goval/epoch-<e>.json`` (metrics as train.summarize, with the best-F1
   threshold) and ``goval/epoch-<e>-hist.npz``.

With selection (the default), the epoch with the best Go AP inside S among
the candidates becomes the run's model: ``model.m2vcnn`` is re-exported
with the Go best-F1 threshold, and result.json gets ``go_validated: true``,
the Go metrics, best epoch and threshold, and keeps the PyTorch ones under
``pytorch``. fold_consensus in train.py requires this for recurrent runs.

For a non-recurrent model the Go run and the PyTorch validation see the same
inputs, so their metrics agree up to float16 rounding; that makes a useful
end-to-end check of a non-recurrent run.

Model B runs (config model "B") go end to end with the decoded frames:
``frames.py trim.ts | m2vcrun -frame-weights W -frames - [-weights A]``
(predvalues.m2vcrun_cmd; two processes per worker). The validation keeps
the inner-validation pictures where model B runs (b_ok of the cache, as
train.py) and counts those where m2vcrun fell back to model A instead
(``fallback_a``, from its ``model`` column; it should be 0). ``--a-weights``
is required for them: the model A of the run's fold, which runs where model
B cannot and, for a recurrent model B, gives the values it propagates (the
recurrence stores whichever model's output). The model A embedded in
m2vcrun is never used, since it was trained on all recordings, the inner
validation included. Each worker of a model B run is two processes (the
decoder and m2vcrun), so ``--workers`` defaults to half as many.

An epoch is skipped when its JSON exists for the same model tensors, m2vcrun
binary and realisations (and, for model B, the same model A and cached pixel
features). Run time: m2vcrun estimates about 3.6 ms per picture
on one core, 2 to 6 minutes per realisation; the 20 realisations of a fold
of 10 training recordings took 11 minutes per epoch with 12 workers (the
longest streams start first).

Usage (from the training directory)::

    python -m m2vconceal_train.goval --run DATA/train/<run> [--epochs all | best | top:K | E ...]
        [--workers 12 (model B: 6)] [--keep] [--no-select] [--a-weights DATA/train/<A run of the fold>/model.m2vcnn]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import cache, common, dataset, evaluate, export, features, predvalues, registry, train

log = logging.getLogger("m2vconceal_train.goval")

# CHUNK is the number of rows of visible read at a time.
CHUNK = 512


def model_digest(state: dict[str, torch.Tensor]) -> str:
    """model_digest returns the SHA-256 of a state dict's names, shapes and float32 values."""
    h = hashlib.sha256()
    for k in sorted(state):
        v = state[k].detach().cpu().contiguous().float().numpy()
        h.update(k.encode())
        h.update(str(v.shape).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def candidates(run: Path, spec: list[str]) -> list[int]:
    """candidates returns the epochs to validate: all, best, top:K (best PyTorch AP inside S) or numbers."""
    have = sorted(int(p.stem.split("-")[1]) for p in (run / "epochs").glob("epoch-*.pt"))
    best = torch.load(run / "best.pt", map_location="cpu", weights_only=False)["epoch"]
    if not have:
        have = [best]
    if spec in ([], ["all"]):
        return have
    if spec == ["best"]:
        return [best]
    if len(spec) == 1 and spec[0].startswith("top:"):
        k = int(spec[0][4:])
        rows = [json.loads(ln) for ln in (run / "metrics.jsonl").read_text().splitlines() if ln.strip()]
        ap = {r["epoch"]: r.get(train.SELECT_KEY) or -1.0 for r in rows}
        return sorted(sorted(have, key=lambda e: -ap.get(e, -1.0))[:k])
    want = [int(v) for v in spec]
    missing = sorted(set(want) - set(have))
    if missing:
        raise ValueError(f"{run}: no checkpoints of epochs {missing} (have {have})")
    return sorted(want)


def load_epoch(run: Path, cfg: train.Config, epoch: int) -> tuple[train.Model, dict[str, Any]]:
    """load_epoch returns the model of an epoch (epochs/ or best.pt) on the CPU and its PyTorch metrics."""
    path = train.epoch_path(run, epoch)
    if not path.exists():
        path = run / "best.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["epoch"] != epoch:
        raise ValueError(f"{run}: no checkpoint of epoch {epoch}")
    model = train.make_model(cfg)
    model.load_state_dict(ck["model"])
    return model, ck.get("metrics") or {}


def score(part: dataset.Part, idx: np.ndarray, pred: Path, hist: train.Histograms) -> dict[str, Any]:
    """score adds the validation pictures idx (sorted) of a part, with p from an m2vcrun archive, to hist.

    With a ``model`` column (m2vcrun with frames), the result counts the
    pictures of idx where each model ran (fallback_a: model A).
    """
    rows = part.pictures["row"][idx].astype(np.int64)
    r = evaluate.NpzReader(pred)
    try:
        pts, dec = r.load("pts"), r.load("decode_index")
        model = r.load("model") if "model" in r else None
        meta = r.meta()
    finally:
        r.close()
    if pts.size <= int(rows.max(initial=-1)):
        raise ValueError(f"{pred}: {pts.size} pictures, the cache uses row {int(rows.max())}")
    if not (np.array_equal(pts[rows], part.pictures["pts"][idx])
            and np.array_equal(dec[rows], part.pictures["decode_index"][idx])):
        raise ValueError(f"{pred}: pictures differ from the cache of {part.rec_id} r{part.k}")
    pos = np.full(pts.size, -1, np.int64)
    pos[rows] = np.arange(rows.size)
    flags_plane, outside = cache.PLANE["flags"], 0
    for start, chunk in common.iter_npz_rows(pred, "visible", CHUNK):
        o = pos[start:start + len(chunk)]
        sel = np.flatnonzero(o >= 0)
        if not sel.size:
            continue
        vis = np.ascontiguousarray(chunk[sel], dtype=np.float16)
        planes = np.take(part.planes, idx[o[sel]], axis=0)
        flags = planes[:, flags_plane].view(np.uint16)
        lost = (flags >> cache.FLAG_BITS["lost"]) & 1
        mask = (lost | (flags >> cache.FLAG_BITS["reach"]) & 1) != 0
        y = ((flags >> cache.FLAG_BITS["y"]) & 1)[mask] != 0
        lm = torch.from_numpy(lost[mask] != 0)
        outside += int((vis[~mask] != 0).sum())
        hist.add("model", torch.from_numpy(vis.view(np.int16)[mask]), lm, torch.from_numpy(y))
        for name, plane in train.BASELINES.items():
            hist.add(name, torch.from_numpy(np.ascontiguousarray(planes[:, cache.PLANE[plane]])[mask]), lm,
                     torch.from_numpy(y))
    out = {"rec_id": part.rec_id, "k": part.k, "pictures": int(idx.size), "visible_outside_s": outside,
           "threshold": meta.get("threshold"), "ms_per_picture": (meta.get("timings") or {}).get("ms_per_picture")}
    if model is not None:
        out["fallback_a"] = int((model[rows] == 0).sum())
    if meta.get("threshold_b") is not None:
        out["threshold_b"] = meta["threshold_b"]
    return out


# WORKERS are the default --workers per model kind: a model B worker is two processes (decoder and m2vcrun).
WORKERS = {features.MODEL_A: 12, features.MODEL_B: 6}


def pix_stamp(parts: list[dataset.Part]) -> list[dict[str, Any]]:
    """pix_stamp returns what the staleness stamp of a model B run records of the cached pixel features of each part:
    the pix.npz they came from and the number of b_ok pictures."""
    return [{"part": f"{p.rec_id}-r{p.k}", "source": p.manifest["pix"]["source"],
             "b_ok": p.manifest["pix"]["counts"]["b_ok"]} for p in parts]


def m2vcrun_cmd(m2vcrun: Path, weights: Path, part: dataset.Part, out: Path, kind: str = "A",
                a_weights: Path | None = None) -> list[str]:
    """m2vcrun_cmd returns the m2vcrun command of a realisation for a model of the kind (see predvalues.m2vcrun_cmd)."""
    trim = common.realisation_dir(part.rec_id, part.k) / "trim.ts"
    return predvalues.m2vcrun_cmd(m2vcrun, weights, kind, trim, out, a_weights, parallelism=1)


def validation_pictures(part: dataset.Part, cfg: train.Config) -> np.ndarray:
    """validation_pictures returns the inner-validation pictures of a part as train.py validates them
    (b_ok only for model B)."""
    _, va = dataset.inner_split(part, cfg.val_fraction, cfg.buffer)
    if cfg.model == features.MODEL_B:
        va = va[dataset.b_ok(part)[va]]
    return va


def validate_epoch(run: Path, cfg: train.Config, data: dict[str, Any], parts: list[dataset.Part], epoch: int,
                   m2vcrun: Path, workers: int, keep: bool, a_weights: Path | None = None) -> dict[str, Any]:
    """validate_epoch runs the Go end-to-end inner validation of one epoch and returns its summary.

    a_weights is the model A of the fallback of a model B run, required for it.
    """
    gdir = run / "goval"
    gdir.mkdir(exist_ok=True)
    model, tf = load_epoch(run, cfg, epoch)
    stamp = {"model_sha256": model_digest(model.state_dict()), "m2vcrun_sha256": predvalues.sha256(m2vcrun),
             "parts": [f"{p.rec_id}-r{p.k}" for p in parts], "val_fraction": cfg.val_fraction, "buffer": cfg.buffer}
    if cfg.model != features.MODEL_A:
        if a_weights is None:
            raise ValueError("a model B run needs the model A of its fold (--a-weights)")
        stamp.update(model=cfg.model, a_weights_sha256=predvalues.sha256(a_weights), pix=pix_stamp(parts))
    jpath = gdir / f"epoch-{epoch:03d}.json"
    if jpath.exists():
        old = json.loads(jpath.read_text())
        if all(old.get(k) == v for k, v in stamp.items()):
            log.info("epoch %d: current (%s)", epoch, jpath)
            return old
    weights = gdir / f"epoch-{epoch:03d}.m2vcnn"
    pt_threshold = tf.get("threshold_reach")
    train.export_run(run, cfg, data, model, epoch, pt_threshold if pt_threshold is not None else 0.5,
                     "Go validation candidate (threshold of the PyTorch validation)", tf, weights)
    edir = gdir / f"epoch-{epoch:03d}"
    edir.mkdir(exist_ok=True)
    logfile = common.logs_dir() / f"goval-{run.name}-e{epoch}.log"
    logfile.parent.mkdir(parents=True, exist_ok=True)
    hist = train.Histograms()
    per: list[dict[str, Any]] = []
    t0 = time.monotonic()

    def one(part: dataset.Part) -> Path:
        """one runs m2vcrun on a part and returns its archive."""
        out = edir / f"{part.rec_id}-r{part.k}.npz"
        cmd = m2vcrun_cmd(m2vcrun, weights, part, out, cfg.model, a_weights)
        trim = common.realisation_dir(part.rec_id, part.k) / "trim.ts"
        predvalues._run(cmd, out, logfile, False, trim if cfg.model == features.MODEL_B else None)
        return out

    # The longest streams first, so the pool ends evenly.
    order = sorted(parts, key=lambda p: -(common.realisation_dir(p.rec_id, p.k) / "trim.ts").stat().st_size)
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(one, p): p for p in order}
        for f in as_completed(futures):
            part = futures[f]
            pred = f.result()
            va = validation_pictures(part, cfg)
            r = score(part, va, pred, hist)
            per.append(r)
            log.info("epoch %d: %s r%d scored (%d pictures, %.0f s)", epoch, part.rec_id, part.k, va.size,
                     time.monotonic() - t0)
            if not keep:
                pred.unlink()
    if not keep:
        shutil.rmtree(edir, ignore_errors=True)
    hists = hist.numpy()
    np.savez_compressed(gdir / f"epoch-{epoch:03d}-hist.npz", **hists)
    summary = train.summarize(hists)
    outside = sum(r["visible_outside_s"] for r in per)
    if outside:
        raise ValueError(f"epoch {epoch}: {outside} visible values outside S")
    fallback = sum(r.get("fallback_a", 0) for r in per)
    if cfg.model == features.MODEL_B and fallback:
        log.warning("epoch %d: m2vcrun ran model A on %d validation pictures where the cache says model B runs",
                    epoch, fallback)
    doc = {**stamp, "epoch": epoch, "run": run.name, "metrics": summary,
           "pytorch": {k: tf[k] for k in tf if k in (train.SELECT_KEY, "ap_lost", "ap_propagated", "best_f1_reach",
                                                      "threshold_reach", "val_pictures")},
           "pictures": sum(r["pictures"] for r in per), "fallback_a": fallback,
           "parts_detail": sorted(per, key=lambda r: (r["rec_id"], r["k"])),
           "seconds": round(time.monotonic() - t0, 1), "workers": workers, "weights": str(weights),
           "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    train._json(jpath, doc)
    log.info("epoch %d: Go AP inside S %.4f (PyTorch %s), best F1 %.4f at %.4f, %d pictures, %.0f s", epoch,
             summary[train.SELECT_KEY], tf.get(train.SELECT_KEY), summary["best_f1_reach"],
             summary["threshold_reach"], doc["pictures"], doc["seconds"])
    return json.loads(jpath.read_text())


def select(run: Path, cfg: train.Config, data: dict[str, Any], docs: list[dict[str, Any]]) -> dict[str, Any]:
    """select makes the epoch with the best Go AP inside S the run's model, with the Go threshold."""
    best = max(docs, key=lambda d: (d["metrics"][train.SELECT_KEY], -d["epoch"]))
    epoch, metrics = best["epoch"], best["metrics"]
    model, _ = load_epoch(run, cfg, epoch)
    threshold = metrics["threshold_reach"]
    rule = ("best MB-level F1 inside S on the inner validation of the Go end-to-end run (m2vcrun with the "
            "model's own predictions as recurrent values), as p > threshold")
    size = train.export_run(run, cfg, data, model, epoch, threshold, rule, metrics, run / "model.m2vcnn",
                            go_validation={"epochs": [d["epoch"] for d in docs], "pictures": best["pictures"]})
    _, header = export.load(run / "model.m2vcnn")
    path = run / "result.json"
    old = json.loads(path.read_text())
    pytorch = old.get("pytorch") or {k: old[k] for k in ("best_epoch", "threshold", "metrics") if k in old}
    result = {**old, "best_epoch": epoch, "threshold": threshold, "header_threshold": header["threshold"],
              "metrics": {"epoch": epoch, **metrics}, "weights_bytes": size, "go_validated": True,
              "selection": "Go end-to-end inner validation (m2vcrun)", "pytorch": pytorch,
              "go_epochs": {str(d["epoch"]): d["metrics"][train.SELECT_KEY] for d in docs}}
    train._json(path, result)
    log.info("selected epoch %d (Go AP inside S %.4f), threshold %.4f; %s re-exported", epoch,
             metrics[train.SELECT_KEY], threshold, run / "model.m2vcnn")
    return result


def validate_run(run: Path, epochs: list[str] | None = None, workers: int | None = None, m2vcrun: Path | None = None,
                 keep: bool = False, do_select: bool = True, a_weights: Path | None = None) -> dict[str, Any]:
    """validate_run validates the candidate epochs of a run in Go and, with do_select, selects among them.

    a_weights is the model A of the fallback of a model B run, required for it: the fold's model A, never the
    one embedded in m2vcrun, which saw the inner validation. workers defaults to WORKERS of the run's model.
    """
    m2vcrun = m2vcrun or common.bin_dir() / "m2vcrun"
    if not m2vcrun.exists():
        raise FileNotFoundError(f"{m2vcrun} (build m2vcrun first)")
    cfg = train.Config(**json.loads((run / "config.json").read_text()))
    if not cfg.holdout:
        raise ValueError(f"{run}: no inner validation")
    data = json.loads((run / "data.json").read_text())
    recs = data["params"]["recordings"]
    if a_weights is not None and cfg.model == features.MODEL_A:
        raise ValueError("--a-weights is for model B runs")
    if cfg.model == features.MODEL_B:
        if a_weights is None:
            raise ValueError(f"{run}: a model B run needs --a-weights, the model A of its fold (the embedded model A "
                             "was trained on all recordings, its inner validation included)")
        if predvalues.weights_kind(a_weights) != features.MODEL_A:
            raise ValueError(f"{a_weights} is not a model A")
    workers = workers if workers is not None else WORKERS[cfg.model]
    pix = cfg.model == features.MODEL_B
    parts = [dataset.open_part(rec, k, None, pix=pix) for rec in recs for k in range(registry.REALISATIONS)]
    docs = [validate_epoch(run, cfg, data, parts, e, m2vcrun, workers, keep, a_weights)
            for e in candidates(run, epochs or [])]
    out: dict[str, Any] = {"run": run.name, "epochs": {str(d["epoch"]): {
        "go": d["metrics"][train.SELECT_KEY], "pytorch": d["pytorch"].get(train.SELECT_KEY),
        "go_threshold": d["metrics"]["threshold_reach"], "go_best_f1": d["metrics"]["best_f1_reach"]} for d in docs}}
    if do_select:
        r = select(run, cfg, data, docs)
        out.update(best_epoch=r["best_epoch"], threshold=r["threshold"])
    return out


def selftest() -> None:
    """selftest checks score against train.validate's histograms on a synthetic cache and archive."""
    import tempfile

    with tempfile.TemporaryDirectory() as t:
        data = Path(t)
        cache.write_synthetic(data, "synthetic", 0, n=20, empty_s=(3,))
        cache.build_one("synthetic", 0, data, budget_gb=1, reserve_gb=0)
        part = dataset.open_part("synthetic", 0, None, data)
        idx = np.arange(part.size)
        rng = np.random.default_rng(4)
        with np.load(common.realisation_dir("synthetic", 0, data) / "bits.npz") as z:
            pts, dec = z["pts"], z["decode_index"]
            lost, reach = z["lost"], z["reach"]
        vis = (rng.random(lost.shape) * ((lost | reach) != 0)).astype(np.float16)
        pred = data / "pred.npz"
        np.savez(pred, pts=pts, decode_index=dec, visible=vis)
        hist = train.Histograms()
        r = score(part, idx[1:], pred, hist)
        assert r["visible_outside_s"] == 0 and r["pictures"] == part.size - 1
        # The same pictures through train.py's device path give the same histograms.
        ref = train.Histograms()
        host = dataset.gather([part], np.stack([np.zeros(idx.size - 1, np.int64), idx[1:]], 1), False)
        cols = dataset.to_device(host, "cpu")
        _, _, mask, y = dataset.inputs(cols, False)
        p = torch.from_numpy(vis[part.pictures["row"][idx[1:]].astype(np.int64)])
        ref.add("model", p[mask].view(torch.int16), cols["lost"][mask] != 0, y[mask])
        for name, plane in train.BASELINES.items():
            ref.add(name, cols[plane][mask].view(torch.int16), cols["lost"][mask] != 0, y[mask])
        got, want = hist.numpy(), ref.numpy()
        assert set(got) == set(want) and all(np.array_equal(got[k], want[k]) for k in got)
        # Other pictures, or a score outside S, are refused.
        np.savez(pred, pts=pts + 1, decode_index=dec, visible=vis)
        try:
            score(part, idx, pred, train.Histograms())
        except ValueError:
            pass
        else:
            raise AssertionError("archive of other pictures accepted")
        vis2 = vis.copy()
        vis2[(lost | reach) == 0] = 0.5
        np.savez(pred, pts=pts, decode_index=dec, visible=vis2)
        assert score(part, idx, pred, train.Histograms())["visible_outside_s"] > 0
        # The model column of m2vcrun with frames: pictures where model A ran instead are counted.
        model = np.ones(pts.size, np.uint8)
        model[part.pictures["row"][idx[:3]]] = 0
        np.savez(pred, pts=pts, decode_index=dec, visible=vis, model=model)
        assert score(part, idx, pred, train.Histograms())["fallback_a"] == 3
        # Model B validates the b_ok pictures of the inner validation only.
        with np.load(common.realisation_dir("synthetic", 0, data) / "bits.npz") as z:
            cols = {key: z[key] for key in z.files}
        cache.write_synthetic_pix(data, "synthetic", 0, cols)
        cache.add_pix("synthetic", 0, data, budget_gb=1, reserve_gb=0)
        pb = dataset.open_part("synthetic", 0, None, data, pix=True)
        cfg = train.Config(model=features.MODEL_B, val_fraction=0.5, buffer=0)
        va = validation_pictures(pb, cfg)
        _, va_a = dataset.inner_split(pb, 0.5, 0)
        assert va.tolist() == [i for i in va_a.tolist() if dataset.b_ok(pb)[i]] and 0 < va.size < va_a.size
        assert validation_pictures(pb, train.Config(val_fraction=0.5, buffer=0)).tolist() == va_a.tolist()
        weights = Path("/w.m2vcnn")
        assert m2vcrun_cmd(Path("m"), weights, pb, Path("o"), "B", Path("/a.m2vcnn"))[:7] == [
            "m", "-frame-weights", "/w.m2vcnn", "-frames", "-", "-weights", "/a.m2vcnn"]
        # The stamp of a model B run follows the cached pixel features.
        st = pix_stamp([pb])
        assert st == [{"part": "synthetic-r0", "source": pb.manifest["pix"]["source"],
                       "b_ok": int(dataset.b_ok(pb).sum())}] and st[0]["source"] is not None
    print("goval selftest: passed")


def main(argv: list[str] | None = None) -> int:
    """main is the command-line entry point."""
    parser = argparse.ArgumentParser(description="Go end-to-end inner validation of a training run.")
    parser.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    parser.add_argument("--run", type=Path, help="the run directory")
    parser.add_argument("--epochs", nargs="*", default=[], help="all (default), best, top:K or epoch numbers")
    parser.add_argument("--workers", type=int, default=None,
                        help="realisations in parallel (default: 12, model B 6, as each is two processes)")
    parser.add_argument("--m2vcrun", type=Path, default=common.bin_dir() / "m2vcrun")
    parser.add_argument("--keep", action="store_true", help="keep the m2vcrun archives")
    parser.add_argument("--no-select", action="store_true", help="only validate; keep the run's model")
    parser.add_argument("--a-weights", type=Path, default=None,
                        help="model B runs (required): the model A of the run's fold, for the fallback")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    if args.run is None:
        parser.error("--run is required")
    logfile = common.logs_dir() / f"goval-{time.strftime('%Y%m%d-%H%M%S')}.log"
    logfile.parent.mkdir(parents=True, exist_ok=True)
    common.setup_logging(logfile)
    r = validate_run(args.run, args.epochs, args.workers, args.m2vcrun, args.keep, not args.no_select, args.a_weights)
    print(json.dumps(train._clean(r), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
