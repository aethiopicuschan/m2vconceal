"""Training of models A and B on the cache (cache.py, dataset.py), with inner validation and export.

One run trains one configuration (model kind, fold, width C, recurrence,
epochs, lr, batch, seed) and writes everything to DATA/train/<run>/:

- ``config.json``: the configuration;
- ``env.json``: git state, source digests, versions, device;
- ``data.json``: the data manifest (recordings, realisations, split sizes,
  cache manifests and their sources);
- ``metrics.jsonl``: one line per epoch (training loss, validation loss, MB
  AP / ROC-AUC / best F1 inside S, split into lost / propagated / all of S,
  the baselines B2 and B3 on the same pictures, throughput, learning rate);
- ``last.pt`` and ``best.pt``: checkpoints (model, optimiser, scheduler,
  epoch); ``--resume`` continues from last.pt;
- ``model.m2vcnn``: the export of the best epoch (export.py); the header
  threshold is the best-F1 point of MB-level F1 inside S on the inner
  validation, as p > threshold. Its meta is public (counts, digests and a
  fold index, no rec_ids or names; export.check_public); data.json and
  result.json keep the details;
- ``result.json``: best epoch, its metrics and the threshold;
- ``train.log``.

Training: AdamW (lr 3e-3, weight decay 1e-4) with cosine decay to 0 over the
planned steps (optionally after a linear warm-up), BCE with logits over the
MBs in S = lost | reach (mean over the MBs in S of the batch; ``--pos-weight``
off by default), batches of whole pictures drawn in a seeded permutation per
epoch, features computed on the device from the raw cache columns. Early
stopping on the validation MB AP inside S with a patience in epochs.

Validation metrics come from exact float16 histograms of p (the same binning
as evaluate.py) and the metrics.py implementations. For a recurrent model
this validation uses prop_value of the value source (teacher-forced labels
or another model's predictions), not the model's own; goval.py then
validates the epochs in Go end to end (m2vcrun with its own predictions),
selects the epoch and threshold there and re-exports the model. ``run``
does this by default for recurrent runs (``--go-validate``).

Recurrence: ``none`` (21 channels, 16 scalars), ``label`` (prop_value from
the teacher-forced labels of bits.npz, value source ``label``) and ``pred``
(prop_value from predictions of a previous non-recurrent model, value source
``--values NAME``; see predvalues.py for how to produce it).

Model kind (``--model``): ``A`` (default; feature schema 1, everything as
before) or ``B`` (feature schema 2: also the pixel features of the decoded
frames from the cache, 34 channels and 20 scalars without recurrence, 35
and 21 with it). A run of model B trains and validates only on the pictures
where the estimator runs model B (b_ok; dataset.py), and its weights file
says "model": "B". For model B, predvalues.py and goval.py run m2vcrun with
the frames (-frames, -frame-weights) and the fold's model A for the
pictures where model B cannot run (--a-weights; ``--go-a-weights`` here).

The cosine schedule spans ``schedule_epochs`` (default: ``epochs``); every
epoch's model is kept in ``epochs/epoch-<e>.pt``. Fold ``all`` with
``--no-holdout`` trains on every cached picture without validation; with
``--from-runs RUN_DIR ...`` it takes from the fold runs (fold_consensus) the
threshold (their mean), the epoch count (mean best epoch + 1) and the
schedule length, so it stops at the same point of the same schedule, and it
checks that their hyperparameters match.

Determinism: on the CPU, runs with the same seed are deterministic. On MPS
a rerun of the same seed gave a bit-identical first epoch in a test, but
MPS kernels do not promise determinism (the order of reductions in the
backward pass may vary), so expect close rather than identical results.

Usage (from the training directory)::

    python -m m2vconceal_train.train run --fold <fold> --width 24 --epochs 30
    python -m m2vconceal_train.train run --model B --fold <fold> --width 24
    python -m m2vconceal_train.train run --fold <fold> --recurrent label --width 24
    python -m m2vconceal_train.train run --fold <fold> --recurrent pred --values pred_<fold>
    python -m m2vconceal_train.train run --fold all --no-holdout --from-runs DATA/train/<run of each fold> ...
    python -m m2vconceal_train.train bench --fold <fold> --width 24
    python -m m2vconceal_train.train validate --run DATA/train/<run>
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import platform
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import cache, common, dataset, export, features, metrics, registry
from .model import DEFAULT_DILATIONS, Model, ModelA, ModelB, make

log = logging.getLogger("m2vconceal_train.train")

# RECURRENCE are the recurrence variants: none, label (teacher forcing), pred.
RECURRENCE = ("none", "label", "pred")
# SUBSETS are the MB subsets of S of the validation metrics.
SUBSETS = ("lost", "propagated", "reach")
# F16_BINS is the number of float16 patterns of non-negative values (evaluate.F16_BINS).
F16_BINS = 0x7C01
# F16_VALUES are the values of the float16 bins.
F16_VALUES = np.arange(F16_BINS, dtype=np.uint16).view(np.float16).astype(np.float64)
# BASELINES are the cache planes scored as baselines on the validation pictures.
BASELINES = {"B2": "frac", "B3": "b3"}
# SELECT_KEY is the validation metric of early stopping and model selection.
SELECT_KEY = "ap_reach"


@dataclass
class Config:
    """Config is the configuration of a run."""

    # fold is a fold of the registry or all (default: the registry's first fold).
    fold: str = field(default_factory=registry.default_fold)
    # model is the model kind, A or B (features.MODELS); configurations written before model B are A.
    model: str = features.MODEL_A
    # width is C.
    width: int = 24
    # dilations are the dilations of the residual blocks.
    dilations: list[int] = field(default_factory=lambda: list(DEFAULT_DILATIONS))
    # recurrent is none, label or pred.
    recurrent: str = "none"
    # values is the value source of prop_value (label for recurrent=label; required for pred).
    values: str | None = None
    # epochs is the maximum number of epochs (the run stops after them).
    epochs: int = 30
    # schedule_epochs is the length of the cosine schedule in epochs (None: epochs). A final run that stops
    # after the best epoch of the fold runs keeps their schedule, so its learning rate follows the same path.
    schedule_epochs: int | None = None
    # lr is the peak learning rate.
    lr: float = 3e-3
    # weight_decay is AdamW's weight decay.
    weight_decay: float = 1e-4
    # warmup_steps is the length of a linear warm-up before the cosine decay.
    warmup_steps: int = 0
    # batch is the number of pictures per training batch.
    batch: int = 32
    # val_batch is the number of pictures per validation batch.
    val_batch: int = 64
    # seed seeds the initialisation and the order of the pictures.
    seed: int = 0
    # device is the torch device.
    device: str = "mps"
    # patience is the number of epochs without a better validation AP before stopping (0: never).
    patience: int = 4
    # pos_weight is BCE's weight of positives (None: off).
    pos_weight: float | None = None
    # grad_clip is the gradient norm limit (None: off).
    grad_clip: float | None = None
    # val_fraction is the tail share of each training recording held out.
    val_fraction: float = dataset.VAL_FRACTION
    # buffer is the number of pictures before the cut dropped from training.
    buffer: int = dataset.BUFFER
    # holdout keeps the inner validation (False: train on everything, fixed epochs).
    holdout: bool = True
    # threshold is the operating point when there is no validation (holdout False).
    threshold: float | None = None
    # max_steps caps the training batches per epoch (smoke runs; None: all).
    max_steps: int | None = None
    # val_limit caps the validation batches (smoke runs; None: all).
    val_limit: int | None = None
    # recordings restricts the fold's training recordings (smoke runs).
    recordings: list[str] | None = None
    # threads are the reader threads.
    threads: int = 4
    # fold_runs describes the fold runs that a final run took its epochs and threshold from (fold_consensus).
    fold_runs: dict[str, Any] | None = None

    def horizon(self) -> int:
        """horizon returns the length of the cosine schedule in epochs."""
        return self.schedule_epochs or self.epochs

    def value_source(self) -> str | None:
        """value_source returns the prop_value source, or None for a non-recurrent model."""
        if self.recurrent == "none":
            if self.values:
                raise ValueError("--values needs a recurrent model")
            return None
        if self.recurrent == "label":
            if self.values not in (None, cache.LABEL_VALUES):
                raise ValueError(f"recurrent=label takes the label values, not {self.values!r} (use recurrent=pred)")
            return cache.LABEL_VALUES
        if not self.values or self.values == cache.LABEL_VALUES:
            raise ValueError("recurrent=pred needs --values NAME of a prediction value source")
        return self.values


# --- validation histograms --------------------------------------------------------


class Histograms:
    """Histograms counts MBs inside S by float16 score bin, lost flag and label, per score.

    The bin codes are computed on the device and counted with NumPy on the
    CPU: the scores pile up on a few values (0, 1, B2's fractions), and
    bincount's atomic adds on MPS slow down badly on such inputs.
    """

    def __init__(self) -> None:
        """__init__ starts empty histograms."""
        self.hist: dict[str, np.ndarray] = {}

    def add(self, name: str, pattern: torch.Tensor, lost: torch.Tensor, y: torch.Tensor) -> None:
        """add counts MBs; pattern holds float16 bit patterns (int) of the scores, all three are 1-D.

        Negative scores count as 0; a non-finite score (a diverged model)
        raises ValueError instead of passing as a low score.
        """
        pattern = pattern.to(torch.int32) & 0xFFFF
        bad = int(((pattern & 0x7C00) == 0x7C00).sum())
        if bad:
            raise ValueError(f"{bad} non-finite {name} scores")
        pattern = torch.where(pattern >= F16_BINS, torch.zeros_like(pattern), pattern)  # negatives to 0
        idx = (pattern * 4 + lost.to(torch.int32) * 2 + y.to(torch.int32)).cpu().numpy()
        h = np.bincount(idx, minlength=F16_BINS * 4)
        self.hist[name] = self.hist[name] + h if name in self.hist else h

    def numpy(self) -> dict[str, np.ndarray]:
        """numpy returns the histograms as [F16_BINS, 2 (lost), 2 (y)] arrays."""
        return {k: v.reshape(F16_BINS, 2, 2) for k, v in self.hist.items()}


def curve(hist: np.ndarray, subset: str) -> metrics.Curve:
    """curve returns the ranking curve of one MB subset of a [F16_BINS, 2, 2] histogram."""
    sel = {"lost": [1], "propagated": [0], "reach": [0, 1]}[subset]
    pos = hist[:, sel, 1].sum(1)
    neg = hist[:, sel, 0].sum(1)
    return metrics.curve_from_hist(pos, neg, F16_VALUES)


def operating_threshold(c: metrics.Curve) -> dict[str, float]:
    """operating_threshold returns the best-F1 point of a curve as a threshold for p > threshold.

    The curve predicts score >= t at its distinct float16 values; the
    threshold is the midpoint between the best t and the next lower value
    (0 below the lowest), so p > threshold selects the same MBs.
    """
    if c.positives <= 0:
        return {"threshold": float("nan"), "f1": float("nan"), "precision": float("nan"), "recall": float("nan")}
    f1 = metrics.f1_scores(c.tp, c.fp)
    i = int(np.argmax(f1))
    p, r = metrics.precision_recall(c.tp, c.fp)
    lower = float(c.thresholds[i + 1]) if i + 1 < c.thresholds.size else 0.0
    t = (float(c.thresholds[i]) + lower) / 2
    return {"threshold": t, "f1": float(f1[i]), "precision": float(p[i]), "recall": float(r[i]),
            "score_at": float(c.thresholds[i])}


def summarize(hists: dict[str, np.ndarray]) -> dict[str, Any]:
    """summarize computes AP, ROC-AUC and the best-F1 point per score and subset."""
    out: dict[str, Any] = {}
    for name, h in hists.items():
        for subset in SUBSETS:
            c = curve(h, subset)
            key = "" if name == "model" else f"{name}_"
            out[f"{key}ap_{subset}"] = float(metrics.average_precision(c.tp, c.fp))
            out[f"{key}roc_auc_{subset}"] = float(metrics.roc_auc(c.tp, c.fp))
            pt = operating_threshold(c)
            out[f"{key}best_f1_{subset}"] = pt["f1"]
            if name == "model":
                out[f"threshold_{subset}"] = pt["threshold"]
                out[f"precision_{subset}"] = pt["precision"]
                out[f"recall_{subset}"] = pt["recall"]
            if subset == "reach":
                out[f"{key}mbs"] = int(c.positives + c.negatives)
                out[f"{key}positives"] = int(c.positives)
    return out


# --- training ---------------------------------------------------------------------


def make_model(cfg: Config) -> Model:
    """make_model returns a freshly initialised model of the configuration's kind (seeded).

    Model A is initialised exactly as before model B existed (ModelA, the
    same seed and sizes), so A runs reproduce.
    """
    torch.manual_seed(cfg.seed)
    c, s = features.sizes(cfg.recurrent != "none", cfg.model)
    return make(cfg.model, c, s, cfg.width, cfg.dilations)


def lr_lambda(warmup: int, total: int):
    """lr_lambda returns the factor of the peak learning rate at a step: linear warm-up, then cosine to 0."""

    def f(step: int) -> float:
        """f returns the factor at step."""
        if warmup and step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    return f


def loss_fn(z: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, pos_weight: float | None) -> torch.Tensor:
    """loss_fn returns the BCE with logits averaged over the MBs in S of the batch."""
    pw = None if pos_weight is None else torch.tensor(pos_weight, device=z.device)
    return F.binary_cross_entropy_with_logits(z[mask], y[mask].to(z.dtype), pos_weight=pw)


def validate(model: Model, split: dataset.Split, cfg: Config, baselines: bool) -> tuple[dict[str, Any], dict]:
    """validate runs the model over the inner validation; returns the summary and the histograms."""
    model.eval()
    recurrent = cfg.recurrent != "none"
    hist = Histograms()
    loss_sum = torch.zeros((), device=cfg.device)
    n_s = torch.zeros((), dtype=torch.int64, device=cfg.device)
    pictures = 0
    t0 = time.monotonic()
    with torch.no_grad():
        for host in dataset.Batches(split, split.val, cfg.val_batch, shuffle=False, with_prop=recurrent,
                                    limit=cfg.val_limit, threads=cfg.threads):
            cols = dataset.to_device(host, cfg.device)
            x, s, mask, y = dataset.inputs(cols, recurrent, cfg.model)
            p, z = model(x, s, mask)
            loss_sum += F.binary_cross_entropy_with_logits(z[mask], y[mask].float(), reduction="sum")
            n_s += mask.sum()
            lost = cols["lost"][mask] != 0
            ym = y[mask]
            hist.add("model", p[mask].half().view(torch.int16), lost, ym)
            if baselines:
                for name, plane in BASELINES.items():
                    hist.add(name, cols[plane][mask].view(torch.int16), lost, ym)
            pictures += len(host.index)
    if cfg.device == "mps":
        torch.mps.synchronize()
    seconds = time.monotonic() - t0
    hists = hist.numpy()
    out = summarize(hists)
    out.update(val_loss=float(loss_sum) / max(int(n_s), 1), val_pictures=pictures, val_seconds=round(seconds, 1),
               val_pictures_per_s=round(pictures / max(seconds, 1e-9), 1))
    return out, hists


def train_epoch(model: Model, opt, sched, split: dataset.Split, cfg: Config, epoch: int) -> dict[str, Any]:
    """train_epoch runs one epoch (or max_steps batches) and returns loss and throughput."""
    model.train()
    recurrent = cfg.recurrent != "none"
    batches = dataset.Batches(split, split.train, cfg.batch, shuffle=True, seed=cfg.seed, epoch=epoch,
                              with_prop=recurrent, drop_last=True, limit=cfg.max_steps, threads=cfg.threads)
    loss_sum = torch.zeros((), device=cfg.device)
    first: list[float] = []
    n = pictures = 0
    t0 = time.monotonic()
    log_every = max(1, len(batches) // 20)
    for i, host in enumerate(batches):
        cols = dataset.to_device(host, cfg.device)
        x, s, mask, y = dataset.inputs(cols, recurrent, cfg.model)
        _, z = model(x, s, mask)
        loss = loss_fn(z, y, mask, cfg.pos_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()
        loss_sum += loss.detach()
        n += 1
        pictures += len(host.index)
        if i < 20:
            first.append(float(loss))
        if (i + 1) % log_every == 0:
            el = time.monotonic() - t0
            log.info("epoch %d: %d/%d batches, loss %.4f, %.0f pictures/s", epoch, i + 1, len(batches),
                     float(loss_sum) / n, pictures / el)
    if cfg.device == "mps":
        torch.mps.synchronize()
    seconds = time.monotonic() - t0
    return {"train_loss": float(loss_sum) / max(n, 1), "train_loss_first20": float(np.mean(first)) if first else None,
            "train_batches": n, "train_pictures": pictures, "train_seconds": round(seconds, 1),
            "train_pictures_per_s": round(pictures / max(seconds, 1e-9), 1), "lr": sched.get_last_lr()[0]}


def environment(cfg: Config) -> dict[str, Any]:
    """environment describes the code and the software of a run."""
    return {
        "git": common.git_info(common.REPO),
        "python_sources": common.source_digest(Path(__file__).resolve().parent, common.PY_SOURCES),
        "go_sources": common.source_digest(common.REPO, common.GO_SOURCES),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": cfg.device,
        "mps_available": torch.backends.mps.is_available(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def data_description(d: dict[str, Any], cfg: Config) -> str:
    """data_description returns the public training data text of the weights meta from a split description.

    It gives counts only (export.data_text); the recordings stay in data.json.
    """
    holdout = (f"inner validation = last {cfg.val_fraction:.0%} of each recording (decode order), "
               f"{cfg.buffer}-picture buffer dropped" if cfg.holdout else "no holdout")
    text = export.data_text(len(d["recordings"]), export.network_count(d["recordings"]), registry.REALISATIONS,
                            d["train_pictures"], holdout, cfg.recurrent, cache.LABEL_THRESHOLD)
    if cfg.model == features.MODEL_B:
        text += ("; model B: also the pixel features of the frames decoded by FFmpeg (pinned decoder), "
                 "trained only on pictures where model B runs")
    return text


def run_dir(cfg: Config, name: str | None) -> Path:
    """run_dir returns the directory of a run under DATA/train."""
    if name is None:
        kind = "" if cfg.model == features.MODEL_A else f"{cfg.model}-"
        name = f"{cfg.fold}-{kind}c{cfg.width}-{cfg.recurrent}-s{cfg.seed}-{time.strftime('%Y%m%d-%H%M%S')}"
    return common.data_dir() / "train" / name


def _save(path: Path, obj: dict[str, Any]) -> None:
    """_save writes a checkpoint atomically."""
    tmp = path.with_name(path.name + ".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def _json(path: Path, doc: Any) -> None:
    """_json writes JSON with NaN as null."""
    path.write_text(json.dumps(_clean(doc), indent=1, sort_keys=True))


def _clean(obj: Any) -> Any:
    """_clean replaces non-finite floats with None for JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


# AGREE are the Config fields that the fold runs and the final run must share (besides the schedule).
AGREE = ("model", "width", "dilations", "recurrent", "lr", "weight_decay", "warmup_steps", "batch", "pos_weight",
         "grad_clip", "max_steps")


def fold_consensus(runs: list[Path]) -> dict[str, Any]:
    """fold_consensus returns what a final run takes from the fold runs: threshold, epochs and schedule.

    The runs must be inner-validated runs of distinct folds with the same
    hyperparameters (AGREE) and schedule length; recurrent runs must carry
    the Go end-to-end validation (goval.py), whose threshold and best epoch
    their result.json then holds. The threshold is the mean of the runs'
    thresholds and the epoch count the rounded mean of best epoch + 1.
    """
    if not runs:
        raise ValueError("no fold runs")
    docs = []
    for r in runs:
        cfg = Config(**json.loads((r / "config.json").read_text()))
        res = json.loads((r / "result.json").read_text())
        if not cfg.holdout or cfg.fold == dataset.FOLD_ALL:
            raise ValueError(f"{r}: not a fold run with an inner validation")
        if cfg.recurrent != "none" and not res.get("go_validated"):
            raise ValueError(f"{r}: recurrent run without the Go end-to-end validation (run goval)")
        docs.append((r, cfg, res))
    first = docs[0][1]
    for r, cfg, _ in docs[1:]:
        diff = [k for k in AGREE if getattr(cfg, k) != getattr(first, k)]
        if cfg.horizon() != first.horizon():
            diff.append("schedule_epochs")
        if diff:
            raise ValueError(f"{r} differs from {docs[0][0]} in {diff}")
    folds = [cfg.fold for _, cfg, _ in docs]
    for f in folds:
        # The weights meta names folds by their registry position, so an unknown fold would fail only after training.
        dataset.check_fold(f)
    if len(set(folds)) != len(folds):
        raise ValueError(f"several runs of one fold: {folds}")
    return {
        "runs": [{"run": str(r), "fold": cfg.fold, "seed": cfg.seed, "values": cfg.value_source(),
                  "best_epoch": res["best_epoch"], "threshold": res["threshold"]} for r, cfg, res in docs],
        "threshold": float(np.mean([res["threshold"] for _, _, res in docs])),
        "epochs": int(round(float(np.mean([res["best_epoch"] + 1 for _, _, res in docs])))),
        "schedule_epochs": first.horizon(),
        "config": {k: getattr(first, k) for k in AGREE},
    }


def epoch_path(out: Path, epoch: int) -> Path:
    """epoch_path returns the model checkpoint of an epoch of a run."""
    return out / "epochs" / f"epoch-{epoch:03d}.pt"


def _truncate_metrics(path: Path, last: int) -> None:
    """_truncate_metrics drops the metrics lines of epochs after last (a run killed before its checkpoint)."""
    if not path.exists():
        return
    lines = [ln for ln in path.read_text().splitlines() if ln.strip() and json.loads(ln)["epoch"] <= last]
    path.write_text("".join(ln + "\n" for ln in lines))


def train(cfg: Config, name: str | None = None, resume: Path | None = None, out: Path | None = None,
          split: dataset.Split | None = None) -> Path:
    """train runs a configuration and returns its run directory.

    out overrides the run directory and split the fold's split (tests).
    """
    if cfg.recurrent not in RECURRENCE:
        raise ValueError(f"recurrent {cfg.recurrent!r}")
    if not cfg.holdout and cfg.threshold is None:
        raise ValueError("without holdout the threshold must be given (--threshold or --from-runs)")
    out = resume or out or run_dir(cfg, name)
    out.mkdir(parents=True, exist_ok=True)
    common.setup_logging(out / "train.log")
    if resume is not None:
        cfg = Config(**json.loads((out / "config.json").read_text()))
    if cfg.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available")
    if split is None:
        split = dataset.load_split(cfg.fold, cfg.value_source(), cfg.val_fraction, cfg.buffer, cfg.holdout,
                                   recordings=cfg.recordings, model=cfg.model)
    if resume is None:
        _json(out / "config.json", dataclasses.asdict(cfg))
        _json(out / "env.json", environment(cfg))
        _json(out / "data.json", split.describe())
    log.info("run %s: %d training and %d validation pictures", out.name, len(split.train), len(split.val))

    model = make_model(cfg).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = len(split.train) // cfg.batch
    if cfg.max_steps is not None:
        steps = min(steps, cfg.max_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg.warmup_steps, steps * cfg.horizon()))
    start, best, stale = 0, {SELECT_KEY: -1.0, "epoch": -1}, 0
    if resume is not None:
        ck = torch.load(out / "last.pt", map_location=cfg.device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start, best, stale = ck["epoch"] + 1, ck["best"], ck["stale"]
        _truncate_metrics(out / "metrics.jsonl", ck["epoch"])
        log.info("resumed after epoch %d", ck["epoch"])
    baselines: dict[str, Any] | None = None
    for epoch in range(start, cfg.epochs):
        if cfg.holdout and cfg.patience and stale >= cfg.patience:
            break  # a resumed run that had already stopped
        torch.manual_seed(cfg.seed * 1000 + epoch)
        row: dict[str, Any] = {"epoch": epoch}
        row.update(train_epoch(model, opt, sched, split, cfg, epoch))
        if cfg.holdout:
            v, _ = validate(model, split, cfg, baselines is None)
            if baselines is None:
                baselines = {k: v[k] for k in v if k.startswith(tuple(f"{b}_" for b in BASELINES))}
                _json(out / "baselines.json", baselines)
            row.update({k: v[k] for k in v if not k.startswith(tuple(f"{b}_" for b in BASELINES))})
            row.update(baselines)
        row["time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(_clean(row), sort_keys=True) + "\n")
        log.info("epoch %d: %s", epoch, json.dumps({k: row[k] for k in row if k in (
            "train_loss", "val_loss", "ap_reach", "ap_lost", "ap_propagated", "B2_ap_reach", "B3_ap_reach",
            "best_f1_reach", "threshold_reach", "train_pictures_per_s", "val_pictures_per_s")}))
        epoch_path(out, epoch).parent.mkdir(exist_ok=True)
        _save(epoch_path(out, epoch), {"model": model.state_dict(), "epoch": epoch,
                                       "metrics": {k: row[k] for k in row if not isinstance(row[k], (dict, list))}})
        improved = not cfg.holdout or row[SELECT_KEY] > best[SELECT_KEY]
        if improved:
            best = {"epoch": epoch, **{k: row[k] for k in row if not isinstance(row[k], (dict, list))}}
            stale = 0
            _save(out / "best.pt", {"model": model.state_dict(), "epoch": epoch, "metrics": best})
        else:
            stale += 1
        _save(out / "last.pt", {"model": model.state_dict(), "optimizer": opt.state_dict(),
                                "scheduler": sched.state_dict(), "epoch": epoch, "best": best, "stale": stale})
        if cfg.holdout and cfg.patience and stale >= cfg.patience:
            log.info("early stop after epoch %d (best %d)", epoch, best["epoch"])
            break
    finish(out, cfg, split.describe(), steps)
    return out


def export_run(out: Path, cfg: Config, data: dict[str, Any], model: Model, epoch: int, threshold: float,
               rule: str, validation: dict[str, Any], path: Path, **extra: Any) -> int:
    """export_run writes the weights file of a model of a run with its meta and checks that it loads back.

    data is the split description (data.json); returns the file size. The
    meta is public (export.check_public): counts, digests and the fold as
    an index of the registry or "all"; no rec_ids, run, value-source, fold,
    series or network names, which stay in the run directory.
    """
    meta = export.training_meta(
        data_description(data, cfg), export.public_fold(cfg.fold),
        recordings=len(data["recordings"]),
        networks=export.network_count(data["recordings"]),
        train_pictures=data["train_pictures"],
        recurrent=cfg.recurrent,
        values_weights_sha256=data.get("params", {}).get("values_weights_sha256"),
        best_epoch=epoch,
        epochs=cfg.epochs,
        schedule_epochs=cfg.horizon(),
        threshold_rule=rule,
        validation={k: validation[k] for k in validation
                    if k.startswith(("ap_", "roc_auc_", "best_f1_", "B2_ap", "B3_ap"))},
        split=export.public_split(data.get("params")),
        seed=cfg.seed,
        lr=cfg.lr,
        batch=cfg.batch,
        **extra,
    )
    if cfg.fold_runs:
        meta["fold_runs"] = export.public_fold_runs(cfg.fold_runs["runs"])
    size = export.write(path, model, threshold, meta)
    loaded, _ = export.load(path)
    for k, v in model.state_dict().items():
        assert torch.equal(v.cpu(), loaded.state_dict()[k]), k
    return size


def finish(out: Path, cfg: Config, data: dict[str, Any], steps_per_epoch: int) -> dict[str, Any]:
    """finish exports the best checkpoint with its threshold and writes result.json.

    For a recurrent run with an inner validation, the selection and the
    threshold come from teacher-forced (R-label) or other-model (R-pred)
    values; result.json marks them with go_validated False until goval.py
    replaces them with the Go end-to-end validation.
    """
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    model = make_model(cfg)
    model.load_state_dict(ck["model"])
    best = ck["metrics"]
    threshold = cfg.threshold if cfg.threshold is not None else best["threshold_reach"]
    if cfg.threshold is not None:
        rule = "given" if not cfg.fold_runs else "mean of the fold runs' thresholds"
    elif cfg.recurrent == "none":
        rule = "best MB-level F1 inside S on the inner validation, as p > threshold"
    else:
        rule = (f"provisional: best MB-level F1 inside S on the inner validation with prop_value from "
                f"{export.VALUE_KINDS[cfg.recurrent]} (not the Go end-to-end run), as p > threshold")
    size = export_run(out, cfg, data, model, ck["epoch"], threshold, rule, best, out / "model.m2vcnn")
    _, header = export.load(out / "model.m2vcnn")
    result = {"run": out.name, "best_epoch": ck["epoch"], "threshold": threshold, "metrics": best,
              "weights": str(out / "model.m2vcnn"), "weights_bytes": size, "header_threshold": header["threshold"],
              "planned_epochs": cfg.epochs, "schedule_epochs": cfg.horizon(), "steps_per_epoch": steps_per_epoch,
              "selection": "inner validation (PyTorch)" if cfg.holdout else "none (fixed epochs)",
              "go_validated": False}
    if cfg.fold_runs:
        result["fold_runs"] = cfg.fold_runs
    _json(out / "result.json", result)
    log.info("exported %s (%d bytes), threshold %.4f, best epoch %d", out / "model.m2vcnn", size, threshold,
             ck["epoch"])
    return result


# --- benchmark --------------------------------------------------------------------


def bench(cfg: Config, steps: int, val_batches: int) -> dict[str, Any]:
    """bench measures training and validation throughput (pictures/s) and estimates the epoch time."""
    split = dataset.load_split(cfg.fold, cfg.value_source(), cfg.val_fraction, cfg.buffer, cfg.holdout,
                               recordings=cfg.recordings, model=cfg.model)
    model = make_model(cfg).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(0, 10**6))
    warm = dataclasses.replace(cfg, max_steps=5)
    train_epoch(model, opt, sched, split, warm, 99)
    r = train_epoch(model, opt, sched, split, dataclasses.replace(cfg, max_steps=steps), 98)
    v, _ = validate(model, split, dataclasses.replace(cfg, val_limit=val_batches), baselines=False)
    train_s = len(split.train) / r["train_pictures_per_s"]
    val_s = len(split.val) / v["val_pictures_per_s"] if len(split.val) else 0.0
    return {"width": cfg.width, "batch": cfg.batch, "val_batch": cfg.val_batch, "device": cfg.device,
            "train_pictures_per_s": r["train_pictures_per_s"], "val_pictures_per_s": v["val_pictures_per_s"],
            "train_pictures": int(len(split.train)), "val_pictures": int(len(split.val)),
            "epoch_minutes": round((train_s + val_s) / 60, 1), "train_minutes": round(train_s / 60, 1),
            "val_minutes": round(val_s / 60, 1)}


def revalidate(out: Path) -> dict[str, Any]:
    """revalidate recomputes the validation metrics of a run's best checkpoint and writes val.json."""
    cfg = Config(**json.loads((out / "config.json").read_text()))
    split = dataset.load_split(cfg.fold, cfg.value_source(), cfg.val_fraction, cfg.buffer, cfg.holdout,
                               recordings=cfg.recordings, model=cfg.model)
    ck = torch.load(out / "best.pt", map_location=cfg.device, weights_only=False)
    model = make_model(cfg).to(cfg.device)
    model.load_state_dict(ck["model"])
    v, _ = validate(model, split, dataclasses.replace(cfg, val_limit=None), baselines=True)
    v["epoch"] = ck["epoch"]
    _json(out / "val.json", v)
    return v


def selftest_metrics() -> None:
    """selftest_metrics checks the histogram metrics and the threshold rule against metrics.py on samples."""
    rng = np.random.default_rng(2)
    n = 5000
    y = rng.random(n) < 0.3
    lost = rng.random(n) < 0.4
    score = np.clip(rng.normal(0.4 + 0.3 * y, 0.2), 0, 1).astype(np.float16)
    h = Histograms()
    h.add("model", torch.from_numpy(score.view(np.int16)), torch.from_numpy(lost), torch.from_numpy(y))
    hist = h.numpy()["model"]
    s = summarize({"model": hist})
    for subset, sel in (("lost", lost), ("propagated", ~lost), ("reach", np.ones(n, bool))):
        c = metrics.curve_from_samples(y[sel], score[sel].astype(np.float64))
        assert abs(s[f"ap_{subset}"] - float(metrics.average_precision(c.tp, c.fp))) < 1e-12
        assert abs(s[f"roc_auc_{subset}"] - float(metrics.roc_auc(c.tp, c.fp))) < 1e-12
        t = s[f"threshold_{subset}"]
        pred = score[sel].astype(np.float32) > t
        tp = (pred & y[sel]).sum()
        f1 = 2 * tp / (pred.sum() + y[sel].sum())
        assert abs(f1 - s[f"best_f1_{subset}"]) < 1e-12, (subset, f1, s[f"best_f1_{subset}"])
    for bad in (np.nan, np.inf):
        try:
            no = torch.zeros(2, dtype=torch.bool)
            Histograms().add("model", torch.tensor([bad, 0.5]).half().view(torch.int16), no, no)
        except ValueError:
            pass
        else:
            raise AssertionError(f"score {bad} accepted")


def selftest_config() -> None:
    """selftest_config checks the schedule, the loss mask and the value sources."""
    f = lr_lambda(10, 110)
    assert abs(f(0) - 0.1) < 1e-12 and f(9) == 1.0 and abs(f(60) - 0.5) < 1e-12 and f(110) == 0.0
    assert Config(epochs=8).horizon() == 8 and Config(epochs=8, schedule_epochs=30).horizon() == 30
    assert Config(recurrent="label").value_source() == "label" and Config().value_source() is None
    assert Config(recurrent="pred", values="p").value_source() == "p"
    for bad in (Config(recurrent="pred"), Config(recurrent="label", values="p"), Config(values="p")):
        try:
            bad.value_source()
        except ValueError:
            pass
        else:
            raise AssertionError(f"value source of {bad.recurrent}/{bad.values} accepted")
    # The loss is the mean over the MBs in S only; the MB outside S would dominate it.
    z = torch.tensor([[[2.0, -1.0], [0.5, 9.0]]])
    y = torch.tensor([[[True, False], [False, False]]])
    mask = torch.tensor([[[True, True], [True, False]]])
    want = (math.log1p(math.exp(-2.0)) + math.log1p(math.exp(-1.0)) + math.log1p(math.exp(0.5))) / 3
    assert abs(float(loss_fn(z, y, mask, None)) - want) < 1e-6, float(loss_fn(z, y, mask, None))


def _synthetic_split(data: Path, values: str | None, n: int = 40, buffer: int = 4) -> dataset.Split:
    """_synthetic_split builds the caches of two synthetic realisations and returns their split."""
    for k in (0, 1):  # the realisations share the clean trim and the exclusion: write both, then build
        cache.write_synthetic(data, "synthetic", k, n=n, h=4, w=5, seed=k, empty_s=(2,))
    for k in (0, 1):
        cache.build_one("synthetic", k, data, budget_gb=1, reserve_gb=0)
    parts = [dataset.open_part("synthetic", k, values, data) for k in (0, 1)]
    return dataset.make_split(registry.default_fold(), parts, values, dataset.VAL_FRACTION, buffer, True)


def selftest_runs() -> None:
    """selftest_runs trains on a synthetic cache: a real CPU run, then scripted runs for the selection,
    the schedule, resume, Go selection and the fold consensus."""
    import tempfile

    from . import goval

    global train_epoch, validate, _save
    with tempfile.TemporaryDirectory() as t:
        data = Path(t)
        split = _synthetic_split(data, cache.LABEL_VALUES)
        assert len(split.val) and len(split.train)
        base = Config(width=4, dilations=[1], device="cpu", batch=4, val_batch=8, epochs=2, threads=1, buffer=4,
                      recurrent="label", patience=0)
        # A real run: two epochs on the CPU, exported and loadable.
        out = train(base, out=data / "real", split=split)
        res = json.loads((out / "result.json").read_text())
        rows = [json.loads(ln) for ln in (out / "metrics.jsonl").read_text().splitlines()]
        assert [r["epoch"] for r in rows] == [0, 1] and all(math.isfinite(r["train_loss"]) for r in rows)
        assert res["go_validated"] is False and res["steps_per_epoch"] == len(split.train) // 4
        _, header = export.load(out / "model.m2vcnn")
        assert header["threshold"] == res["threshold"] and header["channels"] == features.sizes(True)[0]
        # The weights meta is public: the fold as an index, counts instead of the recordings, no run name.
        meta = header["meta"]
        assert meta["fold"] == 0 and meta["recordings"] == 1 and "run" not in meta and "values" not in meta, meta
        assert "recordings" not in meta["split"] and not export.private_findings(meta, ["synthetic"])
        assert train_epoch_files(out) == [0, 1]

        real_epoch, real_validate, real_save = train_epoch, validate, _save
        aps = [0.5, 0.7, 0.6, 0.65, 0.4, 0.9]
        steps = len(split.train) // base.batch

        def fake_epoch(model, opt, sched, split_, cfg, epoch):
            """fake_epoch steps the schedule of an epoch and marks the model with the epoch number."""
            for _ in range(steps):
                opt.step()
                sched.step()
            with torch.no_grad():
                model.head.bias.fill_(epoch)
            return {"train_loss": 0.0, "lr": sched.get_last_lr()[0]}

        def fake_validate(model, split_, cfg, baselines):
            """fake_validate returns the scripted metrics of the epoch that the model is marked with."""
            e = int(model.head.bias.item())
            return {SELECT_KEY: aps[e], "threshold_reach": 0.1 * (e + 1), "best_f1_reach": aps[e] / 2,
                    "B2_ap_reach": 0.1}, {}

        class Killed(Exception):
            """Killed stands for a process killed between two writes."""

        def killing_save(path, obj):
            """killing_save saves like _save but stops the run before last.pt of epoch 1."""
            if path.name == "last.pt" and obj["epoch"] == 1:
                raise Killed
            real_save(path, obj)

        try:
            train_epoch, validate = fake_epoch, fake_validate
            # Early stopping keeps the best epoch: 0.5, 0.7 (best), 0.6, 0.65 -> stop after 2 stale epochs.
            cfg = dataclasses.replace(base, epochs=6, patience=2)
            out = train(cfg, out=data / "select", split=split)
            res = json.loads((out / "result.json").read_text())
            rows = [json.loads(ln) for ln in (out / "metrics.jsonl").read_text().splitlines()]
            assert [r["epoch"] for r in rows] == [0, 1, 2, 3], rows
            assert res["best_epoch"] == 1 and abs(res["threshold"] - 0.2) < 1e-12, res
            loaded, header = export.load(out / "model.m2vcnn")
            assert float(loaded.head.bias) == 1.0 and abs(header["threshold"] - 0.2) < 1e-7
            # The schedule spans schedule_epochs: after 2 of 6 epochs the lr is that of the cosine at 1/3.
            cfg = dataclasses.replace(base, epochs=2, schedule_epochs=6)
            rows_lr = []
            out = train(cfg, out=data / "schedule", split=split)
            rows_lr = [json.loads(ln)["lr"] for ln in (out / "metrics.jsonl").read_text().splitlines()]
            want = base.lr * lr_lambda(0, steps * 6)(2 * steps)
            assert abs(rows_lr[-1] - want) < 1e-12 and want > 0.5 * base.lr, (rows_lr, want)
            assert json.loads((out / "result.json").read_text())["schedule_epochs"] == 6
            # A run killed after writing the metrics of epoch 1 but before last.pt resumes without a duplicate.
            cfg = dataclasses.replace(base, epochs=3)
            _save = killing_save
            try:
                train(cfg, out=data / "resume", split=split)
            except Killed:
                pass
            else:
                raise AssertionError("not killed")
            _save = real_save
            out = train(cfg, resume=data / "resume", split=split)
            rows = [json.loads(ln) for ln in (out / "metrics.jsonl").read_text().splitlines()]
            assert [r["epoch"] for r in rows] == [0, 1, 2], rows
        finally:
            train_epoch, validate, _save = real_epoch, real_validate, real_save

        # Go selection: the epoch with the best Go AP becomes the model, with the Go threshold.
        run = data / "select"
        cfg = Config(**json.loads((run / "config.json").read_text()))
        dj = json.loads((run / "data.json").read_text())
        docs = [{"epoch": e, "metrics": {SELECT_KEY: ap, "threshold_reach": cut, "best_f1_reach": 0.5},
                 "pictures": 10} for e, ap, cut in ((0, 0.61, 0.25), (2, 0.64, 0.35), (3, 0.60, 0.45))]
        try:
            fold_consensus([run])
        except ValueError:
            pass
        else:
            raise AssertionError("recurrent run without the Go validation accepted")
        res = goval.select(run, cfg, dj, docs)
        loaded, header = export.load(run / "model.m2vcnn")
        assert res["go_validated"] and res["best_epoch"] == 2 and float(loaded.head.bias) == 2.0
        assert abs(header["threshold"] - 0.35) < 1e-7 and res["pytorch"]["best_epoch"] == 1, res

        # Fold consensus: distinct folds, equal hyperparameters.
        second = registry.folds()[1]
        other = data / second
        shutil.copytree(run, other)
        oc = json.loads((other / "config.json").read_text())
        oc["fold"] = second
        (other / "config.json").write_text(json.dumps(oc))
        orr = json.loads((other / "result.json").read_text())
        orr.update(best_epoch=4, threshold=0.25)
        (other / "result.json").write_text(json.dumps(orr))
        c = fold_consensus([run, other])
        assert abs(c["threshold"] - 0.3) < 1e-12 and c["epochs"] == 4 and c["schedule_epochs"] == 6, c
        args = build_parser().parse_args(["run", "--fold", "all", "--no-holdout", "--width", "4", "--dilations", "1",
                                          "--batch", "4", "--recurrent", "label", "--from-runs", str(run), str(other)])
        final = config_from_args(args)
        assert final.epochs == 4 and final.horizon() == 6 and abs(final.threshold - 0.3) < 1e-12
        assert len(final.fold_runs["runs"]) == 2
        # The final run's meta lists its fold runs by index only.
        export_run(data / "final", final, dj, loaded, 3, final.threshold, "mean of the fold runs' thresholds", {},
                   data / "final.m2vcnn")
        _, header = export.load(data / "final.m2vcnn")
        meta = header["meta"]
        assert meta["fold"] == "all" and meta["fold_runs"] == [
            {"fold": 0, "seed": 0, "best_epoch": 2, "threshold": 0.35},
            {"fold": 1, "seed": 0, "best_epoch": 4, "threshold": 0.25}], meta["fold_runs"]
        assert not export.private_findings(meta, [*registry.current().private_names(), "synthetic"])
        for bad in (["--width", "8"], ["--batch", "8"]):
            args = build_parser().parse_args(["run", "--fold", "all", "--no-holdout", "--width", "4", "--dilations",
                                              "1", "--batch", "4", "--recurrent", "label", *bad, "--from-runs",
                                              str(run), str(other)])
            try:
                config_from_args(args)
            except ValueError:
                pass
            else:
                raise AssertionError(f"final run with {bad} accepted")
        oc["width"] = 8
        (other / "config.json").write_text(json.dumps(oc))
        for runs in ([run, other], [run, run]):
            try:
                fold_consensus(runs)
            except ValueError:
                pass
            else:
                raise AssertionError(f"inconsistent fold runs {runs} accepted")


def selftest_b() -> None:
    """selftest_b trains model B on a synthetic cache with pixel features and checks its split, export and kind,
    and that model A is initialised as before."""
    import tempfile

    cfg_a = Config(width=4, dilations=[1, 2], seed=3)
    torch.manual_seed(3)
    ref = ModelA(*features.sizes(False), 4, [1, 2])
    got = make_model(cfg_a)
    assert type(got) is ModelA and all(torch.equal(v, ref.state_dict()[k]) for k, v in got.state_dict().items())
    with tempfile.TemporaryDirectory() as t:
        data = Path(t)
        cols = [cache.write_synthetic(data, "synthetic", k, n=40, h=4, w=5, seed=k, empty_s=(2,)) for k in (0, 1)]
        parts = []
        for k in (0, 1):
            cache.build_one("synthetic", k, data, budget_gb=1, reserve_gb=0)
            cache.write_synthetic_pix(data, "synthetic", k, cols[k], seed=k)
            cache.add_pix("synthetic", k, data, budget_gb=1, reserve_gb=0)
            parts.append(dataset.open_part("synthetic", k, None, data, pix=True))
        split = dataset.make_split(registry.default_fold(), parts, None, dataset.VAL_FRACTION, 4, True, features.MODEL_B)
        ok = np.concatenate([dataset.b_ok(p) for p in parts])
        assert len(split.train) + len(split.val) <= ok.sum() and len(split.val) and len(split.train)
        cfg = Config(model=features.MODEL_B, width=4, dilations=[1], device="cpu", batch=4, val_batch=8, epochs=1,
                     threads=1, buffer=4, patience=0)
        out = train(cfg, out=data / "b", split=split)
        model, header = export.load(out / "model.m2vcnn")
        assert isinstance(model, ModelB) and header["model"] == "B" and header["feature_schema"] == features.SCHEMA_B
        assert (header["channels"], header["scalars"]) == features.sizes(False, features.MODEL_B) == (34, 20)
        assert "model B" in header["meta"]["data"] and json.loads((out / "data.json").read_text())["params"]["model"] == "B"
        res = json.loads((out / "result.json").read_text())
        assert res["metrics"]["val_pictures"] == len(split.val), res["metrics"]
        assert Config(**json.loads((out / "config.json").read_text())).model == "B"


def train_epoch_files(out: Path) -> list[int]:
    """train_epoch_files returns the epochs with a checkpoint in a run directory."""
    return sorted(int(p.stem.split("-")[1]) for p in (out / "epochs").glob("epoch-*.pt"))


def selftest() -> None:
    """selftest runs the synthetic checks on the fictional registry (registry.synthetic)."""
    with registry.using(registry.synthetic()):
        selftest_metrics()
        selftest_config()
        selftest_runs()
        selftest_b()
    print("train selftest: passed")


def config_from_args(args: argparse.Namespace) -> Config:
    """config_from_args builds a Config from the command line.

    With --from-runs, the threshold, the epoch count and the schedule length
    come from the fold runs (fold_consensus) unless given, and the
    hyperparameters of AGREE must match theirs.
    """
    threshold, epochs, schedule, fold_runs = args.threshold, args.epochs, args.schedule_epochs, None
    fold = dataset.check_fold(args.fold)
    if args.from_runs:
        if fold != dataset.FOLD_ALL or not args.no_holdout:
            raise ValueError("--from-runs is for the final run: --fold all --no-holdout")
        fold_runs = fold_consensus(args.from_runs)
        threshold = threshold if threshold is not None else fold_runs["threshold"]
        epochs = epochs if epochs is not None else fold_runs["epochs"]
        schedule = schedule if schedule is not None else fold_runs["schedule_epochs"]
    cfg = Config(
        fold=fold, model=args.model, width=args.width, dilations=args.dilations, recurrent=args.recurrent, values=args.values,
        epochs=epochs if epochs is not None else 30, schedule_epochs=schedule, lr=args.lr,
        weight_decay=args.weight_decay, warmup_steps=args.warmup_steps, batch=args.batch, val_batch=args.val_batch,
        seed=args.seed, device=args.device, patience=args.patience, pos_weight=args.pos_weight,
        grad_clip=args.grad_clip, val_fraction=args.val_fraction, buffer=args.buffer, holdout=not args.no_holdout,
        threshold=threshold, max_steps=args.max_steps, val_limit=args.val_limit, recordings=args.recordings,
        threads=args.threads, fold_runs=fold_runs,
    )
    if fold_runs:
        diff = [k for k in AGREE if getattr(cfg, k) != fold_runs["config"][k]]
        if diff:
            raise ValueError(f"the final run differs from the fold runs in {diff}: {fold_runs['config']}")
    cfg.value_source()
    return cfg


def build_parser() -> argparse.ArgumentParser:
    """build_parser returns the command-line parser."""
    parser = argparse.ArgumentParser(description="Train model A or B.")
    parser.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    sub = parser.add_subparsers(dest="command")
    r = sub.add_parser("run", help="train a configuration")
    b = sub.add_parser("bench", help="measure throughput and estimate the epoch time")
    for p in (r, b):
        p.add_argument("--fold", default=None, help="a fold of the registry or all (default: its first fold)")
        p.add_argument("--model", choices=features.MODELS, default=features.MODEL_A,
                       help="model kind: A (bitstream) or B (bitstream and decoded frames)")
        p.add_argument("--width", type=int, default=24, help="C")
        p.add_argument("--dilations", type=int, nargs="+", default=list(DEFAULT_DILATIONS))
        p.add_argument("--recurrent", choices=RECURRENCE, default="none")
        p.add_argument("--values", default=None, help="value source of prop_value (pred: required)")
        p.add_argument("--epochs", type=int, default=None, help="epochs to run (default 30, or from --from-runs)")
        p.add_argument("--schedule-epochs", type=int, default=None,
                       help="length of the cosine schedule in epochs (default: --epochs, or from --from-runs)")
        p.add_argument("--lr", type=float, default=3e-3)
        p.add_argument("--weight-decay", type=float, default=1e-4)
        p.add_argument("--warmup-steps", type=int, default=0)
        p.add_argument("--batch", type=int, default=32)
        p.add_argument("--val-batch", type=int, default=64)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="mps")
        p.add_argument("--patience", type=int, default=4)
        p.add_argument("--pos-weight", type=float, default=None)
        p.add_argument("--grad-clip", type=float, default=None)
        p.add_argument("--val-fraction", type=float, default=dataset.VAL_FRACTION)
        p.add_argument("--buffer", type=int, default=dataset.BUFFER)
        p.add_argument("--no-holdout", action="store_true", help="train on everything (fold all, fixed epochs)")
        p.add_argument("--threshold", type=float, default=None, help="operating point without holdout")
        p.add_argument("--from-runs", type=Path, nargs="*",
                       help="fold runs that give the final run its threshold, epochs and schedule")
        p.add_argument("--max-steps", type=int, default=None, help="cap of training batches per epoch")
        p.add_argument("--val-limit", type=int, default=None, help="cap of validation batches")
        p.add_argument("--recordings", nargs="*", help="restrict the fold's training recordings")
        p.add_argument("--threads", type=int, default=4)
    r.add_argument("--name", default=None, help="run name (default: fold-c<C>-<recurrent>-s<seed>-<time>)")
    r.add_argument("--resume", type=Path, default=None, help="continue the run in this directory")
    r.add_argument("--go-validate", action=argparse.BooleanOptionalAction, default=None,
                   help="run goval.py on every epoch after training (default: for recurrent runs with holdout)")
    r.add_argument("--go-workers", type=int, default=None,
                   help="realisations in parallel in the Go validation (default: 12, model B 6)")
    r.add_argument("--go-a-weights", type=Path, default=None,
                   help="model B with --go-validate (required): the model A of the fold, for the fallback")
    b.add_argument("--steps", type=int, default=100, help="training batches to time")
    b.add_argument("--val-batches", type=int, default=50, help="validation batches to time")
    v = sub.add_parser("validate", help="recompute the validation metrics of a run's best checkpoint")
    v.add_argument("--run", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """main is the command-line entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    if args.command is None:
        parser.print_help()
        return 2
    if args.command == "validate":
        common.setup_logging()
        print(json.dumps(_clean(revalidate(args.run)), indent=1, sort_keys=True))
        return 0
    try:
        dataset.check_fold(args.fold)
    except KeyError as e:
        parser.error(e.args[0])
    cfg = config_from_args(args)
    if args.command == "bench":
        common.setup_logging()
        print(json.dumps(bench(cfg, args.steps, args.val_batches)))
        return 0
    go = args.go_validate
    if go is None:
        run_cfg = Config(**json.loads((args.resume / "config.json").read_text())) if args.resume else cfg
        go = run_cfg.recurrent != "none" and run_cfg.holdout
    if go and not (common.bin_dir() / "m2vcrun").exists():
        raise FileNotFoundError(f"{common.bin_dir() / 'm2vcrun'} is needed for the Go validation (or --no-go-validate)")
    if go and args.go_a_weights is None:
        run_model = Config(**json.loads((args.resume / "config.json").read_text())).model if args.resume else cfg.model
        if run_model == features.MODEL_B:
            parser.error("the Go validation of a model B run needs --go-a-weights, the model A of the fold")
    out = train(cfg, args.name, args.resume)
    if go:
        from . import goval

        print(json.dumps(_clean(goval.validate_run(out, workers=args.go_workers, a_weights=args.go_a_weights)), indent=1))
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
