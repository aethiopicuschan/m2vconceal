"""Ranking metrics and the GOP block bootstrap (numpy only).

Every metric is computed from cumulative counts at the distinct score
thresholds, taken from the highest score down. Tied scores form one operating
point (the same convention as scikit-learn), so a classifier cannot gain from
the arbitrary order of tied samples.

Two input forms are supported:

* samples: labels ``y``, scores ``score`` and optional non-negative weights
  (``curve_from_samples``);
* histograms: positive and negative counts per score bin, bins in ascending
  score order (``curve_from_hist``). A leading batch axis is allowed, which is
  how the bootstrap evaluates many resamples at once.

The functions taking ``tp``/``fp`` accept arrays of shape ``(..., T)``: the
cumulative true and false positives at the T operating points, highest
threshold first, with the last point including every sample. Empty operating
points (zero weight) are allowed and do not change any metric.

The bootstrap resamples blocks (GOPs) with replacement, keeping every sample
of a block together, because pictures, macroblocks and realisations of one GOP
are not independent.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

# MPEG-2 picture_coding_type of an intra-coded picture.
CODING_I = 1

# Statistic is a vectorised metric: it maps cumulative (tp, fp) of shape
# (..., T) to values of shape (...).
Statistic = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Curve:
    """Curve holds cumulative counts at the distinct thresholds of one score."""

    # thresholds are the distinct scores, descending; predicting score >= t.
    thresholds: np.ndarray
    # tp is the cumulative (weighted) number of positives with score >= t.
    tp: np.ndarray
    # fp is the cumulative (weighted) number of negatives with score >= t.
    fp: np.ndarray

    @property
    def positives(self) -> float:
        """positives returns the total positive weight."""
        return float(self.tp[-1]) if self.tp.size else 0.0

    @property
    def negatives(self) -> float:
        """negatives returns the total negative weight."""
        return float(self.fp[-1]) if self.fp.size else 0.0


def curve_from_samples(y: np.ndarray, score: np.ndarray, weight: np.ndarray | None = None) -> Curve:
    """curve_from_samples builds the cumulative counts from per-sample data."""
    y = np.asarray(y).astype(bool).ravel()
    score = np.asarray(score, dtype=np.float64).ravel()
    if y.shape != score.shape:
        raise ValueError("y and score must have the same length")
    w = np.ones(y.shape, dtype=np.float64) if weight is None else np.asarray(weight, dtype=np.float64).ravel()
    if w.shape != y.shape:
        raise ValueError("weight must have the same length as y")
    if np.isnan(score).any():
        raise ValueError("score contains NaN")
    order = np.argsort(-score, kind="stable")
    s = score[order]
    yw = y[order]
    ww = w[order]
    tp = np.cumsum(ww * yw)
    fp = np.cumsum(ww * ~yw)
    if s.size == 0:
        return Curve(s, tp, fp)
    # The last index of every run of equal scores is one operating point.
    last = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    return Curve(s[last], tp[last], fp[last])


def curve_from_hist(
    pos: np.ndarray, neg: np.ndarray, values: np.ndarray | None = None, drop_empty: bool = True
) -> Curve:
    """curve_from_hist builds cumulative counts from per-bin counts.

    pos and neg have shape (..., B) with bins in ascending score order;
    values (length B) are the bin scores used as thresholds (bin indices if
    omitted). Bins that are empty in every batch element are dropped unless
    drop_empty is false (needed by binary_statistics).
    """
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if pos.shape != neg.shape:
        raise ValueError("pos and neg must have the same shape")
    b = pos.shape[-1]
    vals = np.arange(b, dtype=np.float64) if values is None else np.asarray(values, dtype=np.float64)
    used = (pos + neg).reshape(-1, b).sum(axis=0) > 0 if drop_empty else np.ones(b, dtype=bool)
    pos = pos[..., used][..., ::-1]
    neg = neg[..., used][..., ::-1]
    return Curve(vals[used][::-1], np.cumsum(pos, axis=-1), np.cumsum(neg, axis=-1))


def _div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """_div divides elementwise, returning 0 where the denominator is 0."""
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    out = np.zeros(np.broadcast(num, den).shape, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _total(tp: np.ndarray) -> np.ndarray:
    """_total returns the total positives (last cumulative count) with a kept axis."""
    return tp[..., -1:]


def precision_recall(tp: np.ndarray, fp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """precision_recall returns precision and recall at every operating point."""
    tp = np.asarray(tp, dtype=np.float64)
    fp = np.asarray(fp, dtype=np.float64)
    return _div(tp, tp + fp), _div(tp, _total(tp))


def _nan_if_no_positives(value: np.ndarray, tp: np.ndarray) -> np.ndarray:
    """_nan_if_no_positives marks metrics of batches without positives as NaN."""
    if tp.shape[-1] == 0:
        return np.full(tp.shape[:-1], np.nan)
    return np.where(tp[..., -1] > 0, value, np.nan)


def average_precision(tp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """average_precision returns sum over operating points of (R_i - R_{i-1}) * P_i.

    This is the step-wise (non-interpolated) AP of scikit-learn. NaN without
    positives.
    """
    tp = np.asarray(tp, dtype=np.float64)
    fp = np.asarray(fp, dtype=np.float64)
    if tp.shape[-1] == 0:
        return np.full(tp.shape[:-1], np.nan)
    p, r = precision_recall(tp, fp)
    dr = np.diff(r, axis=-1, prepend=0.0)
    return _nan_if_no_positives((dr * p).sum(axis=-1), tp)


def roc_auc(tp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """roc_auc returns the area under the ROC curve (ties count one half).

    NaN without positives or without negatives.
    """
    tp = np.asarray(tp, dtype=np.float64)
    fp = np.asarray(fp, dtype=np.float64)
    if tp.shape[-1] == 0:
        return np.full(tp.shape[:-1], np.nan)
    hit_rate = _div(tp, _total(tp))
    fall_out = _div(fp, _total(fp))
    hit_rate0 = np.concatenate([np.zeros(hit_rate.shape[:-1] + (1,)), hit_rate], axis=-1)
    fall_out0 = np.concatenate([np.zeros(fall_out.shape[:-1] + (1,)), fall_out], axis=-1)
    area = (np.diff(fall_out0, axis=-1) * (hit_rate0[..., 1:] + hit_rate0[..., :-1]) / 2).sum(axis=-1)
    ok = (tp[..., -1] > 0) & (fp[..., -1] > 0)
    return np.where(ok, area, np.nan)


def f1_scores(tp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """f1_scores returns F1 = 2TP / (2TP + FP + FN) at every operating point."""
    tp = np.asarray(tp, dtype=np.float64)
    fp = np.asarray(fp, dtype=np.float64)
    return _div(2 * tp, tp + fp + _total(tp))


def best_f1(tp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """best_f1 returns the maximum F1 over operating points (NaN without positives)."""
    tp = np.asarray(tp, dtype=np.float64)
    if tp.shape[-1] == 0:
        return np.full(tp.shape[:-1], np.nan)
    return _nan_if_no_positives(f1_scores(tp, fp).max(axis=-1), tp)


def best_f1_point(curve: Curve) -> dict[str, float]:
    """best_f1_point returns the best F1 with its threshold, precision and recall."""
    if curve.positives <= 0:
        return {"f1": float("nan"), "threshold": float("nan"), "precision": float("nan"), "recall": float("nan")}
    f1 = f1_scores(curve.tp, curve.fp)
    i = int(np.argmax(f1))
    p, r = precision_recall(curve.tp, curve.fp)
    return {
        "f1": float(f1[i]),
        "threshold": float(curve.thresholds[i]),
        "precision": float(p[i]),
        "recall": float(r[i]),
    }


def precision_at_recall(tp: np.ndarray, fp: np.ndarray, recall: float) -> np.ndarray:
    """precision_at_recall returns the highest precision among points with recall >= recall.

    NaN without positives. Every curve reaches recall 1 at its last point, so
    the value always exists when there are positives.
    """
    tp = np.asarray(tp, dtype=np.float64)
    fp = np.asarray(fp, dtype=np.float64)
    if tp.shape[-1] == 0:
        return np.full(tp.shape[:-1], np.nan)
    p, r = precision_recall(tp, fp)
    # A tiny tolerance keeps recall exactly at the target despite rounding.
    ok = r >= recall - 1e-12
    return _nan_if_no_positives(np.where(ok, p, -np.inf).max(axis=-1), tp)


def pr_points(curve: Curve, max_points: int = 200) -> dict[str, list[float]]:
    """pr_points returns up to max_points PR curve points (all if fewer).

    The points are spread evenly over the operating points and always include
    the first and the last one.
    """
    p, r = precision_recall(curve.tp, curve.fp)
    n = p.size
    idx = np.arange(n) if n <= max_points else np.unique(np.linspace(0, n - 1, max_points).round().astype(np.int64))
    return {
        "threshold": [float(v) for v in curve.thresholds[idx]],
        "precision": [float(v) for v in p[idx]],
        "recall": [float(v) for v in r[idx]],
    }


def ranking_statistics(recalls: tuple[float, ...] = (0.5, 0.8, 0.9)) -> dict[str, Statistic]:
    """ranking_statistics returns the standard set of vectorised ranking metrics."""
    stats: dict[str, Statistic] = {
        "ap": average_precision,
        "roc_auc": roc_auc,
        "best_f1": best_f1,
    }
    for rc in recalls:
        stats[f"precision_at_recall_{round(rc * 100):d}"] = lambda tp, fp, rc=rc: precision_at_recall(tp, fp, rc)
    return stats


def binary_statistics() -> dict[str, Statistic]:
    """binary_statistics returns precision and recall of a 0/1 score at threshold 1.

    The curve must come from exactly two histogram bins (score 0, score 1)
    built with drop_empty=False, so the first operating point is always
    "score >= 1" even when no sample has score 1.
    """

    def precision(tp: np.ndarray, fp: np.ndarray) -> np.ndarray:
        return _div(tp[..., 0], tp[..., 0] + fp[..., 0])

    def recall(tp: np.ndarray, fp: np.ndarray) -> np.ndarray:
        return _nan_if_no_positives(_div(tp[..., 0], tp[..., -1]), tp)

    return {"precision": precision, "recall": recall}


def evaluate(curve: Curve, stats: Mapping[str, Statistic]) -> dict[str, float]:
    """evaluate applies every statistic to one curve."""
    return {name: float(fn(curve.tp, curve.fp)) for name, fn in stats.items()}


def gop_index(coding_type: np.ndarray) -> np.ndarray:
    """gop_index returns, per picture in decode order, its I-picture-delimited GOP.

    Pictures before the first I picture get GOP 0, the first I and the
    pictures decoded after it up to the next I get GOP 1, and so on. Leading
    B pictures of an open GOP are decoded after their I picture and therefore
    belong to its GOP.
    """
    return np.cumsum(np.asarray(coding_type) == CODING_I).astype(np.int64)


def resample_weights(n_blocks: int, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    """resample_weights returns (n_resamples, n_blocks) multiplicities of a block bootstrap."""
    out = np.empty((n_resamples, n_blocks), dtype=np.float32)
    for i in range(n_resamples):
        out[i] = np.bincount(rng.integers(0, n_blocks, size=n_blocks), minlength=n_blocks)
    return out


def _percentile_ci(values: np.ndarray, alpha: float) -> tuple[float, float]:
    """_percentile_ci returns the percentile interval ignoring NaN resamples."""
    v = values[~np.isnan(values)]
    if v.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.quantile(v, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def merge_bins(pos: np.ndarray, neg: np.ndarray, max_bins: int) -> np.ndarray:
    """merge_bins maps fine bins (ascending) to at most max_bins coarse bins.

    Columns of pos/neg (shape (G, B)) are fine bins in ascending score order.
    Non-empty bins are grouped into contiguous runs of roughly equal total
    count (quantile bins). A fine bin is never split, so ties stay together.
    Returns the coarse index of each fine bin.
    """
    total = (pos.sum(axis=0) + neg.sum(axis=0)).astype(np.float64)
    b = total.size
    if np.count_nonzero(total) <= max_bins:
        return np.arange(b)
    cum = np.cumsum(total)
    # Coarse bin of a fine bin: by the cumulative count at its start.
    start = cum - total
    coarse = np.floor(start / cum[-1] * max_bins).astype(np.int64)
    return np.minimum(coarse, max_bins - 1)


def bootstrap_hist(
    pos: np.ndarray,
    neg: np.ndarray,
    stats: Mapping[str, Statistic],
    n_resamples: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
    max_bins: int = 4096,
    chunk: int = 50,
    drop_empty: bool = True,
    exact: Mapping[str, float] | None = None,
    values_out: dict[str, np.ndarray] | None = None,
) -> dict[str, dict[str, float]]:
    """bootstrap_hist returns percentile CIs from per-block histograms.

    pos and neg have shape (G, B): counts per block (GOP) and score bin, bins
    ascending. Blocks are resampled with replacement (G draws per resample).
    If more than max_bins bins are non-empty they are merged into quantile
    bins first (ties are never split). Every result reports ``binned``, the
    statistic of the original sample on the bins the resamples use.
    drop_empty=False keeps every bin (no merging); use it for binary scores.

    When the bins are coarser than the scores (merged here, or already
    coarse in the caller), the binned statistic is biased: merging bins turns
    distinct scores into ties, which lowers AP and P@R systematically, and
    the bias can exceed the CI width. Pass the exact point estimates as
    ``exact`` to get bias-corrected intervals: lo and hi are shifted by
    ``exact - binned`` (the binning bias is assumed to be the same in every
    resample) and clipped to [0, 1] (every statistic here is a proportion).
    The uncorrected percentiles are kept as ``lo_binned``/``hi_binned`` and
    the shift as ``shift``.
    Returns {stat: {"lo", "hi", "binned"[, "lo_binned", "hi_binned", "shift"]}}.
    values_out, when given, receives the per-resample values of every
    statistic (before any shift), for paired differences between scores
    resampled with the same seed and blocks.
    """
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    g, b = pos.shape
    coarse = merge_bins(pos, neg, max_bins) if drop_empty else np.arange(b)
    nb = int(coarse.max()) + 1 if b else 0
    cp = np.zeros((g, nb), dtype=np.float64)
    cn = np.zeros((g, nb), dtype=np.float64)
    if b:
        np.add.at(cp.T, coarse, pos.T)
        np.add.at(cn.T, coarse, neg.T)
    if drop_empty:
        keep = (cp.sum(axis=0) + cn.sum(axis=0)) > 0
        cp = cp[:, keep]
        cn = cn[:, keep]
    cp = cp.astype(np.float32)
    cn = cn.astype(np.float32)
    base = curve_from_hist(cp.sum(axis=0, dtype=np.float64), cn.sum(axis=0, dtype=np.float64), drop_empty=drop_empty)
    rng = np.random.default_rng(seed)
    vals = {name: np.empty(n_resamples) for name in stats}
    done = 0
    while done < n_resamples:
        m = min(chunk, n_resamples - done)
        w = resample_weights(g, m, rng)
        rp = (w @ cp).astype(np.float64)
        rn = (w @ cn).astype(np.float64)
        tp = np.cumsum(rp[:, ::-1], axis=1)
        fp = np.cumsum(rn[:, ::-1], axis=1)
        for name, fn in stats.items():
            vals[name][done : done + m] = fn(tp, fp)
        done += m
    if values_out is not None:
        values_out.update(vals)
    out: dict[str, dict[str, float]] = {}
    for name, fn in stats.items():
        lo, hi = _percentile_ci(vals[name], alpha)
        binned = float(fn(base.tp, base.fp))
        out[name] = {"lo": lo, "hi": hi, "binned": binned}
        if exact is not None and name in exact:
            shift = float(exact[name]) - binned
            if not np.isfinite(shift):
                shift = 0.0
            out[name] = {
                "lo": float(np.clip(lo + shift, 0.0, 1.0)) if np.isfinite(lo) else lo,
                "hi": float(np.clip(hi + shift, 0.0, 1.0)) if np.isfinite(hi) else hi,
                "binned": binned,
                "lo_binned": lo,
                "hi_binned": hi,
                "shift": shift,
            }
    return out


def bootstrap_samples(
    block: np.ndarray,
    y: np.ndarray,
    score: np.ndarray,
    stats: Mapping[str, Statistic],
    n_resamples: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
    chunk: int = 50,
    values_out: dict[str, np.ndarray] | None = None,
) -> dict[str, dict[str, float]]:
    """bootstrap_samples returns exact percentile CIs from per-sample data.

    block gives the block (GOP) of each sample as any integer label; samples
    of a block are resampled together. Suitable for up to a few million
    samples (picture-level metrics). Returns {stat: {"lo", "hi"}}.
    values_out, when given, receives the per-resample values (see bootstrap_hist).
    """
    y = np.asarray(y).astype(bool).ravel()
    score = np.asarray(score, dtype=np.float64).ravel()
    _, blk = np.unique(np.asarray(block).ravel(), return_inverse=True)
    g = int(blk.max()) + 1 if blk.size else 0
    order = np.argsort(-score, kind="stable")
    s = score[order]
    yo = y[order]
    bo = blk[order]
    last = np.flatnonzero(np.r_[s[1:] != s[:-1], True]) if s.size else np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    vals = {name: np.empty(n_resamples) for name in stats}
    done = 0
    while done < n_resamples:
        m = min(chunk, n_resamples - done)
        w = resample_weights(max(g, 1), m, rng)[:, bo].astype(np.float64)
        tp = np.cumsum(w * yo, axis=1)[:, last]
        fp = np.cumsum(w * ~yo, axis=1)[:, last]
        for name, fn in stats.items():
            vals[name][done : done + m] = fn(tp, fp)
        done += m
    if values_out is not None:
        values_out.update(vals)
    return {name: dict(zip(("lo", "hi"), _percentile_ci(vals[name], alpha))) for name in stats}


def percentile_ci(values: np.ndarray, alpha: float) -> tuple[float, float]:
    """percentile_ci returns the (alpha/2, 1 - alpha/2) percentile interval, ignoring NaN values."""
    return _percentile_ci(np.asarray(values, dtype=np.float64), alpha)


# --- Self-check against brute-force definitions -------------------------------


def _brute_curve(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> list[tuple[float, float, float]]:
    """_brute_curve returns (threshold, tp, fp) for every distinct threshold, by direct counting."""
    out = []
    for t in sorted(set(s.tolist()), reverse=True):
        sel = s >= t
        out.append((t, float((w * (sel & y)).sum()), float((w * (sel & ~y)).sum())))
    return out


def _brute_metrics(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """_brute_metrics computes every metric with loops straight from the definitions."""
    pts = _brute_curve(y, s, w)
    npos = float((w * y).sum())
    nneg = float((w * ~y).sum())
    ap = 0.0
    prev_r = 0.0
    best = 0.0
    par = {0.5: -np.inf, 0.8: -np.inf, 0.9: -np.inf}
    for _, tp, fp in pts:
        prec = tp / (tp + fp) if tp + fp > 0 else 0.0
        rec = tp / npos
        ap += (rec - prev_r) * prec
        prev_r = rec
        fn = npos - tp
        best = max(best, 2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0)
        for rc in par:
            if rec >= rc - 1e-12:
                par[rc] = max(par[rc], prec)
    # Mann-Whitney: P(score_pos > score_neg) + 0.5 P(tie), weighted pairs.
    sp, wp = s[y], w[y]
    sn, wn = s[~y], w[~y]
    gt = (sp[:, None] > sn[None, :]).astype(np.float64)
    eq = (sp[:, None] == sn[None, :]).astype(np.float64)
    auc = float((wp[:, None] * wn[None, :] * (gt + 0.5 * eq)).sum() / (npos * nneg))
    return {
        "ap": ap,
        "roc_auc": auc,
        "best_f1": best,
        "precision_at_recall_50": par[0.5],
        "precision_at_recall_80": par[0.8],
        "precision_at_recall_90": par[0.9],
    }


def selfcheck(trials: int = 200, seed: int = 1) -> int:
    """selfcheck compares the vectorised metrics with brute force on random data.

    Returns the number of failed comparisons (0 means every check passed).
    """
    rng = np.random.default_rng(seed)
    stats = ranking_statistics()
    failures = 0

    def check(name: str, got: float, want: float, tol: float = 1e-9) -> None:
        nonlocal failures
        if not (abs(got - want) <= tol or (np.isnan(got) and np.isnan(want))):
            failures += 1
            print(f"FAIL {name}: got {got!r} want {want!r}")

    for trial in range(trials):
        n = int(rng.integers(2, 300))
        # Few distinct values in some trials to force ties.
        levels = int(rng.choice([2, 5, 20, 10**6]))
        s = rng.integers(0, levels, size=n).astype(np.float64) / levels
        y = rng.random(n) < rng.uniform(0.05, 0.9)
        y[0], y[1] = True, False
        w = rng.integers(1, 4, size=n).astype(np.float64) if trial % 2 else np.ones(n)
        want = _brute_metrics(y, s, w)
        c = curve_from_samples(y, s, w)
        got = evaluate(c, stats)
        for k in want:
            check(f"trial {trial} samples {k}", got[k], want[k])
        # The histogram form with bins = distinct values must agree.
        vals, inv = np.unique(s, return_inverse=True)
        pos = np.bincount(inv, weights=w * y, minlength=vals.size)
        neg = np.bincount(inv, weights=w * ~y, minlength=vals.size)
        got_h = evaluate(curve_from_hist(pos, neg, vals), stats)
        for k in want:
            check(f"trial {trial} hist {k}", got_h[k], want[k])
        bf = best_f1_point(c)
        check(f"trial {trial} best_f1_point", bf["f1"], want["best_f1"])

    # Binary score: precision and recall at score >= 1.
    for trial in range(50):
        n = int(rng.integers(1, 200))
        pred = rng.random(n) < rng.uniform(0, 1)
        y = rng.random(n) < 0.4
        pos = np.bincount(pred.astype(np.int64), weights=y.astype(float), minlength=2)
        neg = np.bincount(pred.astype(np.int64), weights=(~y).astype(float), minlength=2)
        got = evaluate(curve_from_hist(pos, neg, drop_empty=False), binary_statistics())
        tp = float((pred & y).sum())
        want_p = tp / pred.sum() if pred.sum() else 0.0
        want_r = tp / y.sum() if y.sum() else float("nan")
        check(f"binary {trial} precision", got["precision"], want_p)
        check(f"binary {trial} recall", got["recall"], want_r)

    # Bootstrap: compare with an explicit resample-and-recompute loop.
    for trial in range(3):
        g = int(rng.integers(5, 40))
        sizes = rng.integers(1, 30, size=g)
        block = np.repeat(np.arange(g), sizes)
        n = block.size
        s = rng.integers(0, 50, size=n).astype(np.float64)
        y = rng.random(n) < 0.3 + 0.01 * s
        nres = 200
        r1 = bootstrap_samples(block, y, s, stats, n_resamples=nres, seed=trial)
        vals, inv = np.unique(s, return_inverse=True)
        pos = np.zeros((g, vals.size))
        neg = np.zeros((g, vals.size))
        np.add.at(pos, (block, inv), y.astype(float))
        np.add.at(neg, (block, inv), (~y).astype(float))
        r2 = bootstrap_hist(pos, neg, stats, n_resamples=nres, seed=trial)
        brng = np.random.default_rng(trial)
        brute = {k: [] for k in stats}
        for _ in range(nres):
            pick = brng.integers(0, g, size=g)
            idx = np.concatenate([np.flatnonzero(block == b) for b in pick])
            m = _brute_metrics(y[idx], s[idx], np.ones(idx.size)) if y[idx].any() and (~y[idx]).any() else None
            for k in stats:
                brute[k].append(np.nan if m is None else m[k])
        for k in stats:
            lo, hi = _percentile_ci(np.array(brute[k]), 0.05)
            check(f"bootstrap {trial} samples {k} lo", r1[k]["lo"], lo, 1e-6)
            check(f"bootstrap {trial} samples {k} hi", r1[k]["hi"], hi, 1e-6)
            check(f"bootstrap {trial} hist {k} lo", r2[k]["lo"], lo, 1e-6)
            check(f"bootstrap {trial} hist {k} hi", r2[k]["hi"], hi, 1e-6)
    # Coarse bins: the bias-corrected CI must track the exact-score bootstrap
    # (same resample draws) and contain the exact point estimate, while the
    # uncorrected AP interval is visibly shifted (so the check is sensitive).
    for trial in range(3):
        crng = np.random.default_rng(100 + trial)
        g = 200
        block = np.repeat(np.arange(g), crng.integers(20, 120, size=g))
        s = crng.random(block.size)
        logit = 6 * (s - 0.5) + crng.normal(0, 0.5, g)[block]
        y = crng.random(block.size) < 1 / (1 + np.exp(-logit))
        exact = evaluate(curve_from_samples(y, s), stats)
        want = bootstrap_samples(block, y, s, stats, n_resamples=400, seed=trial)
        nb = 16
        cb = np.minimum((s * nb).astype(np.int64), nb - 1)
        pos = np.zeros((g, nb))
        neg = np.zeros((g, nb))
        np.add.at(pos, (block, cb), y.astype(float))
        np.add.at(neg, (block, cb), (~y).astype(float))
        got = bootstrap_hist(pos, neg, stats, n_resamples=400, seed=trial, exact=exact)
        for k in stats:
            width = want[k]["hi"] - want[k]["lo"]
            ok = got[k]["lo"] <= exact[k] <= got[k]["hi"]
            ok &= abs(got[k]["lo"] - want[k]["lo"]) <= 0.2 * width
            ok &= abs(got[k]["hi"] - want[k]["hi"]) <= 0.2 * width
            if not ok:
                failures += 1
                print(f"FAIL coarse {trial} {k}: exact {exact[k]} want {want[k]} got {got[k]}")
        raw_off = max(abs(got["ap"]["lo_binned"] - want["ap"]["lo"]), abs(got["ap"]["hi_binned"] - want["ap"]["hi"]))
        if raw_off <= 0.4 * (want["ap"]["hi"] - want["ap"]["lo"]):
            failures += 1
            print(f"FAIL coarse {trial}: uncorrected AP interval unexpectedly close ({raw_off})")
    # Without binning error the correction is a no-op.
    vals, inv = np.unique(s, return_inverse=True)
    pos = np.zeros((g, vals.size))
    neg = np.zeros((g, vals.size))
    np.add.at(pos, (block, inv), y.astype(float))
    np.add.at(neg, (block, inv), (~y).astype(float))
    got = bootstrap_hist(pos, neg, stats, n_resamples=50, seed=0, max_bins=vals.size, exact=exact)
    for k in stats:
        check(f"no-binning shift {k}", got[k]["shift"], 0.0, 1e-9)
    # GOP index on a decode-order coding-type sequence.
    got = gop_index(np.array([3, 3, 1, 3, 3, 2, 1, 3, 2]))
    if got.tolist() != [0, 0, 1, 1, 1, 1, 2, 2, 2]:
        failures += 1
        print(f"FAIL gop_index: {got.tolist()}")
    print(f"metrics selfcheck: {failures} failures")
    return failures


if __name__ == "__main__":
    import sys

    sys.exit(1 if selfcheck() else 0)
