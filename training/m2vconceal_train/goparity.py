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
another model's predictions), so channel 21 and scalar 16 differ by design.
``features`` then compares the other channels and scalars, ``pipeline`` runs
PyTorch on the training features with Go's prop_value channel and scalar,
and ``value_drift_*`` reports the difference of the value channel, the value
scalar and of p with the training values (informational; goval.py measures
its effect on the metrics).

Outputs (derived from a recording) go to DATA/scratch/goparity/<run>/<rec_id>-r<k>/.

Usage (from the training directory)::

    python -m m2vconceal_train.goparity --run DATA/train/<run> --rec <rec_id> --k 0 [--count 200]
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

from . import common, dataset, evaluate, export, features, train


def choose(part: dataset.Part, cfg: train.Config, count: int, seed: int, pool: str) -> np.ndarray:
    """choose draws cached picture indices of a part: from its inner validation (pool "val") or all."""
    if pool == "val":
        _, idx = dataset.inner_split(part, cfg.val_fraction, cfg.buffer)
    else:
        idx = np.arange(part.size)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, min(count, idx.size), replace=False))


def forward(model: torch.nn.Module, x: torch.Tensor, s: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """forward returns p of the model on inputs in batches of 16, as a NumPy array."""
    return torch.cat([model(x[i:i + 16], s[i:i + 16], mask[i:i + 16])[0] for i in range(0, len(x), 16)]).cpu().numpy()


def run(run_dir: Path, rec_id: str, k: int, count: int, seed: int, pool: str, m2vcrun: Path,
        parallelism: int) -> dict[str, Any]:
    """run performs the comparisons of the module docstring and returns them."""
    cfg = train.Config(**json.loads((run_dir / "config.json").read_text()))
    recurrent = cfg.recurrent != "none"
    weights = run_dir / "model.m2vcnn"
    part = dataset.open_part(rec_id, k, cfg.value_source())
    idx = choose(part, cfg, count, seed, pool)
    out = common.data_dir() / "scratch" / "goparity" / run_dir.name / f"{rec_id}-r{k}"
    out.mkdir(parents=True, exist_ok=True)
    pts = part.pictures["pts"][idx]
    (out / "pts.txt").write_text("".join(f"{int(p)}\n" for p in pts))
    trim = common.realisation_dir(rec_id, k) / "trim.ts"
    pred, dump = out / f"{rec_id}-r{k}-pred.npz", out / f"{rec_id}-r{k}-dump.npz"
    t0 = time.monotonic()
    subprocess.run([str(m2vcrun), "-weights", str(weights), "-i", str(trim), "-o", str(pred), "-parallelism",
                    str(parallelism), "-dump-pts", f"@{out / 'pts.txt'}", "-dump-o", str(dump)], check=True)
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
    nc, ns = features.sizes(False)
    with torch.no_grad():
        p_cpu = torch.cat([model(torch.from_numpy(gx[i:i + 16, :c]), torch.from_numpy(gs[i:i + 16, :sc]),
                                 torch.from_numpy(gm[i:i + 16]))[0] for i in range(0, len(gx), 16)]).numpy()
        host = dataset.gather([part], np.stack([np.zeros(idx.size, np.int64), idx], 1), recurrent)
        cols = dataset.to_device(host, cfg.device)
        x, s, mask, _ = dataset.inputs(cols, recurrent)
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
        "run": run_dir.name, "rec_id": rec_id, "k": k, "pool": pool, "pictures": int(idx.size),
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
        train_x = dataset.inputs(cols, recurrent)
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
        meta = r.meta()
    finally:
        r.close()
    with np.load(common.realisation_dir(rec_id, k) / "bits.npz") as z:
        bpts, bdec = z["pts"], z["decode_index"]
    vis = visible[part.pictures["row"][idx].astype(np.int64)]
    result.update({
        "join_equal": bool(np.array_equal(vpts, bpts) and np.array_equal(vdec, bdec)),
        "visible_vs_dump_f16_max_abs": float(np.abs(vis.astype(np.float32)
                                                    - gp.astype(np.float16).astype(np.float32)).max()),
        "m2vcrun_threshold": meta.get("threshold"),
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
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    if args.run is None or args.rec is None:
        parser.error("--run and --rec are required")
    r = run(args.run, args.rec, args.k, args.count, args.seed, args.pool, args.m2vcrun, args.parallelism)
    print(json.dumps(r, indent=1))
    return 0 if passed(r, args.tolerance) else 1


def passed(r: dict[str, Any], tolerance: float) -> bool:
    """passed judges a result: the network, the features (without the value channel and scalar), the whole
    pipeline with Go's values, the join and the visible maps; the value drift does not count."""
    return (r["model_max_abs_p"] <= tolerance and r["join_equal"] and r["features_mask_equal"]
            and r["features_max_abs_x"] <= tolerance and r["features_max_abs_s"] <= tolerance
            and r["pipeline_max_abs_p"] <= 10 * tolerance and r["visible_vs_dump_f16_max_abs"] == 0)


if __name__ == "__main__":
    sys.exit(main())
