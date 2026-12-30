"""Parity of a trained model between the training pipeline (PyTorch) and the Go estimator (m2vcrun).

For about 200 pictures of one realisation (drawn with a seed from the
cached pictures, by default from the inner validation of the run's fold),
this runs ``m2vcrun -weights model.m2vcnn -dump-pts`` and compares:

- ``model``: PyTorch (CPU, float32) on the Go network inputs of the dump
  against the Go p of the dump (the network alone);
- ``features``: the features that training computes on the device from the
  cache (dataset.to_device, features_torch) against the Go inputs;
- ``pipeline``: PyTorch on the training features (the device of the run)
  against the Go p (features and network together);
- ``visible``: the float16 ``visible`` maps of the m2vcrun output of the
  chosen pictures against float16 of the Go p of the dump, and the join of
  the m2vcrun output with bits.npz (equal pts and decode_index arrays).

For a recurrent run, m2vcrun feeds the model's own predictions back as
prop_value, while training takes it from the run's value source (labels or
another model's predictions), so the last channel and scalar (21 and 16 for
model A, 34 and 20 for model B) differ by design.
``features`` then compares the other channels and scalars, ``pipeline`` runs
PyTorch on the training features with Go's prop_value channel and scalar,
and ``value_drift_*`` reports the difference of the value channel, the value
scalar and of p with the training values (informational; goval.py measures
its effect on the metrics).

A run of model B (config model "B") is compared the same way on pictures
where model B runs (b_ok of the cache): m2vcrun gets the decoded frames of
trim.ts (frames.pipe_frames) and ``-frame-weights model.m2vcnn -weights A
-frames - -dump-model B``, where A (``--a-weights``, required) is the fold's
model A of the fallback; the training features are features_b_torch on the
cached pixel features. ``model_b_pictures`` counts the chosen pictures that
m2vcrun produced with model B; all of them must be.

Outputs (derived from a recording) go to DATA/scratch/goparity/<run>/<rec_id>-r<k>/.

Usage (from the training directory)::

    python -m m2vconceal_train.goparity --run DATA/train/<run> --rec <rec_id> --k 0 [--count 200]
        [--a-weights DATA/train/<A run of the fold>/model.m2vcnn]   # model B runs
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import common, dataset, evaluate, export, features, frames, train


def choose(part: dataset.Part, cfg: train.Config, count: int, seed: int, pool: str) -> np.ndarray:
    """choose draws cached picture indices of a part: from its inner validation (pool "val") or all; for model B
    only pictures where it runs (b_ok)."""
    if pool == "val":
        _, idx = dataset.inner_split(part, cfg.val_fraction, cfg.buffer)
    else:
        idx = np.arange(part.size)
    if cfg.model == features.MODEL_B:
        idx = idx[dataset.b_ok(part)[idx]]
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, min(count, idx.size), replace=False))


def forward(model: torch.nn.Module, x: torch.Tensor, s: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """forward returns p of the model on inputs in batches of 16, as a NumPy array."""
    return torch.cat([model(x[i:i + 16], s[i:i + 16], mask[i:i + 16])[0] for i in range(0, len(x), 16)]).cpu().numpy()


def m2vcrun_cmd(m2vcrun: Path, weights: Path, kind: str, trim: Path, pred: Path, dump: Path, pts_file: Path,
                parallelism: int, a_weights: Path | None = None) -> list[str]:
    """m2vcrun_cmd returns the m2vcrun command that dumps the inputs of the pictures of pts_file: for model B with
    the frames on stdin and the model A of the fallback, which it requires."""
    if kind == features.MODEL_B:
        if a_weights is None:
            raise ValueError("a model B run needs the model A of its fold (--a-weights)")
        cmd = [str(m2vcrun), "-frame-weights", str(weights), "-weights", str(a_weights), "-frames", "-",
               "-dump-model", "B"]
    elif a_weights is not None:
        raise ValueError("--a-weights is for model B runs")
    else:
        cmd = [str(m2vcrun), "-weights", str(weights)]
    return cmd + ["-i", str(trim), "-o", str(pred), "-parallelism", str(parallelism), "-dump-pts", f"@{pts_file}",
                  "-dump-o", str(dump)]


def run(run_dir: Path, rec_id: str, k: int, count: int, seed: int, pool: str, m2vcrun: Path,
        parallelism: int, a_weights: Path | None = None) -> dict[str, Any]:
    """run performs the comparisons of the module docstring and returns them (a_weights: see m2vcrun_cmd)."""
    cfg = train.Config(**json.loads((run_dir / "config.json").read_text()))
    recurrent = cfg.recurrent != "none"
    kind = features.check_model(cfg.model)
    pix = kind == features.MODEL_B
    weights = run_dir / "model.m2vcnn"
    part = dataset.open_part(rec_id, k, cfg.value_source(), pix=pix)
    idx = choose(part, cfg, count, seed, pool)
    if not idx.size:
        raise ValueError(f"{rec_id} r{k}: no pictures to compare in pool {pool}")
    out = common.data_dir() / "scratch" / "goparity" / run_dir.name / f"{rec_id}-r{k}"
    out.mkdir(parents=True, exist_ok=True)
    pts = part.pictures["pts"][idx]
    (out / "pts.txt").write_text("".join(f"{int(p)}\n" for p in pts))
    trim = common.realisation_dir(rec_id, k) / "trim.ts"
    pred, dump = out / f"{rec_id}-r{k}-pred.npz", out / f"{rec_id}-r{k}-dump.npz"
    cmd = m2vcrun_cmd(m2vcrun, weights, kind, trim, pred, dump, out / "pts.txt", parallelism, a_weights)
    t0 = time.monotonic()
    if pix:
        frames.pipe_frames(trim, cmd)
    else:
        subprocess.run(cmd, check=True)
    seconds = time.monotonic() - t0
    with np.load(dump) as z:
        d = {key: z[key] for key in z.files if key != "meta"}
    # The dump holds the chosen pictures in decode order; match them by decode index.
    dec = part.pictures["decode_index"][idx]
    pos = {int(v): i for i, v in enumerate(d["decode_index"].tolist())}
    missing = [int(v) for v in dec if int(v) not in pos]
    if missing:
        raise RuntimeError(f"m2vcrun dumped no inputs for decode indices {missing[:10]}")
    order = np.array([pos[int(v)] for v in dec])
    gx, gs, gm, gp = (d[key][order] for key in ("x", "s", "mask", "p"))

    model, header = export.load(weights)
    c, sc = header["channels"], header["scalars"]
    nc, ns = features.sizes(False, kind)
    with torch.no_grad():
        p_cpu = torch.cat([model(torch.from_numpy(gx[i:i + 16, :c]), torch.from_numpy(gs[i:i + 16, :sc]),
                                 torch.from_numpy(gm[i:i + 16]))[0] for i in range(0, len(gx), 16)]).numpy()
        host = dataset.gather([part], np.stack([np.zeros(idx.size, np.int64), idx], 1), recurrent, pix)
        cols = dataset.to_device(host, cfg.device)
        x, s, mask, _ = dataset.inputs(cols, recurrent, kind)
        dev_model = model.to(cfg.device)
        p_src = None
        if recurrent:
            # Go's own values in place of the value source; the source's p is the drift.
            p_src = forward(dev_model, x, s, mask)
            x, s = x.clone(), s.clone()
            x[:, nc:] = torch.from_numpy(gx[:, nc:c]).to(x.device)
            s[:, ns:] = torch.from_numpy(gs[:, ns:sc]).to(s.device)
        p_dev = forward(dev_model, x, s, mask)
        x, s, mask = x.cpu().numpy(), s.cpu().numpy(), mask.cpu().numpy()
    result: dict[str, Any] = {
        "run": run_dir.name, "model": kind, "rec_id": rec_id, "k": k, "pool": pool, "pictures": int(idx.size),
        "types": {str(t): int((part.pictures["coding_type"][idx] == t).sum()) for t in (1, 2, 3)},
        "m2vcrun_seconds": round(seconds, 1), "m2vcrun_parallelism": parallelism,
        "model_max_abs_p": float(np.abs(p_cpu - gp).max()),
        "model_mean_abs_p": float(np.abs(p_cpu - gp).mean()),
    }
    result.update({
        "features_max_abs_x": float(np.abs(x[:, :nc] - gx[:, :nc]).max()),
        "features_max_abs_s": float(np.abs(s[:, :ns] - gs[:, :ns]).max()),
        "features_mask_equal": bool(np.array_equal(mask, gm)),
        "pipeline_device": cfg.device,
        "pipeline_values": "Go's own" if recurrent else "none",
        "pipeline_max_abs_p": float(np.abs(p_dev - gp).max()),
        "pipeline_mean_abs_p": float(np.abs(p_dev - gp).mean()),
    })
    if p_src is not None:
        train_x = dataset.inputs(cols, recurrent, kind)
        result.update({
            "value_source": cfg.value_source(),
            "value_drift_max_abs_x": float(np.abs(train_x[0][:, nc:].cpu().numpy() - gx[:, nc:c]).max()),
            "value_drift_max_abs_s": float(np.abs(train_x[1][:, ns:].cpu().numpy() - gs[:, ns:sc]).max()),
            "value_drift_max_abs_p": float(np.abs(p_src - gp).max()),
            "value_drift_mean_abs_p": float(np.abs(p_src - gp).mean()),
        })
    r = evaluate.NpzReader(pred)
    try:
        vpts, vdec = r.load("pts"), r.load("decode_index")
        visible = r.load("visible")
        models = r.load("model") if pix else None
        meta = r.meta()
    finally:
        r.close()
    with np.load(common.realisation_dir(rec_id, k) / "bits.npz") as z:
        bpts, bdec = z["pts"], z["decode_index"]
    rows = part.pictures["row"][idx].astype(np.int64)
    vis = visible[rows]
    if models is not None:
        result["model_b_pictures"] = int((models[rows] == 1).sum())
    result.update({
        "join_equal": bool(np.array_equal(vpts, bpts) and np.array_equal(vdec, bdec)),
        "visible_vs_dump_f16_max_abs": float(np.abs(vis.astype(np.float32)
                                                    - gp.astype(np.float16).astype(np.float32)).max()),
        "m2vcrun_threshold": meta.get("threshold_b" if pix else "threshold"),
        "header_threshold": header["threshold"],
        "m2vcrun_ms_per_picture": (meta.get("timings") or {}).get("ms_per_picture"),
    })
    (out / "result.json").write_text(json.dumps(result, indent=1))
    return result


def selftest() -> None:
    """selftest checks the verdict: value drift alone passes, any other difference fails."""
    good = {"model_max_abs_p": 1e-7, "join_equal": True, "features_mask_equal": True, "features_max_abs_x": 6e-8,
            "features_max_abs_s": 1e-7, "pipeline_max_abs_p": 7e-7, "visible_vs_dump_f16_max_abs": 0.0,
            "value_drift_max_abs_x": 0.8, "value_drift_max_abs_s": 0.2, "value_drift_max_abs_p": 0.15}
    assert passed(good, 1e-5)
    for key, bad in (("model_max_abs_p", 1e-3), ("join_equal", False), ("features_mask_equal", False),
                     ("features_max_abs_x", 0.8), ("features_max_abs_s", 0.2), ("pipeline_max_abs_p", 0.15),
                     ("visible_vs_dump_f16_max_abs", 1e-3)):
        assert not passed({**good, key: bad}, 1e-5), key
    # Model B: every chosen picture must come from model B in m2vcrun.
    assert passed({**good, "pictures": 3, "model_b_pictures": 3}, 1e-5)
    assert not passed({**good, "pictures": 3, "model_b_pictures": 2}, 1e-5)
    # The commands: model B takes the frames on stdin and needs the fold's model A.
    r, w, a, t, p, d, f = (Path(v) for v in ("/m", "/w", "/a", "/t.ts", "/p.npz", "/d.npz", "/pts.txt"))
    assert m2vcrun_cmd(r, w, "A", t, p, d, f, 4) == ["/m", "-weights", "/w", "-i", "/t.ts", "-o", "/p.npz",
                                                     "-parallelism", "4", "-dump-pts", "@/pts.txt", "-dump-o", "/d.npz"]
    assert m2vcrun_cmd(r, w, "B", t, p, d, f, 1, a)[:8] == ["/m", "-frame-weights", "/w", "-weights", "/a", "-frames",
                                                            "-", "-dump-model"]
    for bad_cmd in (lambda: m2vcrun_cmd(r, w, "B", t, p, d, f, 1), lambda: m2vcrun_cmd(r, w, "A", t, p, d, f, 1, a)):
        try:
            bad_cmd()
        except ValueError:
            continue
        raise AssertionError("invalid m2vcrun command accepted")
    print("goparity selftest: passed")


def main(argv: list[str] | None = None) -> int:
    """main is the command-line entry point."""
    parser = argparse.ArgumentParser(description="Parity of a trained model between PyTorch and m2vcrun.")
    parser.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    parser.add_argument("--run", type=Path, help="the run directory (model.m2vcnn, config.json)")
    parser.add_argument("--rec", help="rec_id of the realisation")
    parser.add_argument("--k", type=int, default=0)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pool", choices=("val", "all"), default="val", help="draw from the inner validation or all")
    parser.add_argument("--m2vcrun", type=Path, default=common.bin_dir() / "m2vcrun")
    parser.add_argument("--parallelism", type=int, default=4)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--a-weights", type=Path, default=None,
                        help="model B runs (required): the model A of the run's fold, for the fallback")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    if args.run is None or args.rec is None:
        parser.error("--run and --rec are required")
    r = run(args.run, args.rec, args.k, args.count, args.seed, args.pool, args.m2vcrun, args.parallelism,
            args.a_weights)
    print(json.dumps(r, indent=1))
    return 0 if passed(r, args.tolerance) else 1


def passed(r: dict[str, Any], tolerance: float) -> bool:
    """passed judges a result: the network, the features (without the value channel and scalar), the whole
    pipeline with Go's values, the join and the visible maps, and for model B that it produced every picture; the
    value drift does not count."""
    if "model_b_pictures" in r and r["model_b_pictures"] != r["pictures"]:
        return False
    return (r["model_max_abs_p"] <= tolerance and r["join_equal"] and r["features_mask_equal"]
            and r["features_max_abs_x"] <= tolerance and r["features_max_abs_s"] <= tolerance
            and r["pipeline_max_abs_p"] <= 10 * tolerance and r["visible_vs_dump_f16_max_abs"] == 0)


if __name__ == "__main__":
    sys.exit(main())
