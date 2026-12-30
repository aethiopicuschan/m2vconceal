"""Auxiliary check: inpaint damaged clips with ProPainter under different masks.

A mask that misses broken MBs leaves visible damage; one that covers too
much makes the inpainter replace good content. This tool inpaints the
damaged decode of short test clips with several MB masks and compares the
results with the clean decode. The numbers are auxiliary; the side-by-side
frames are what matter.

Sub-commands (run from the training directory)::

    python -m m2vconceal_train.propainter_eval clips
    python -m m2vconceal_train.propainter_eval run --clip 0 --masks truth B1 B3

``clips`` draws N clips of F consecutive frames (default 6 x 60) from the
test realisations of a fold (``--fold``, default the registry's first fold)
and writes DATA/eval/propainter_clips.json.
A candidate clip is a window of F used pictures (joined as in evaluate.py)
whose PTS are consecutive frame periods, with at least one picture with
>= k positive MBs. Windows start at multiples of F/2 pictures; each
window's key is a hash of (seed, rec_id, realisation, start), and the
lowest keys win, at most one clip per realisation while realisations are
left. The draw depends only on the seed and the data. Because every
picture of a window must be used, a clip never contains a picture that
vanished, was excluded or was not displayed; whole-picture losses (the
heaviest events) are therefore not represented.

``run`` inpaints the clips with each mask (every mask is dilated by 1 MB):

* ``truth``: y & S with y = d_mean > t (labels); positives outside S
  (about 0.02% of them) are neither inpainted nor measured;
* ``B1``: S = lost | reach (bits);
* ``B3`` or ``B3:<target>``: S of the pictures whose b3_picture reaches the
  picture-level best-F1 threshold of B3 for the target (default the
  "broken" target, from DATA/eval/baselines_<fold>_t8.json of the clips'
  fold, group all), or
  ``--b3-threshold``;
* ``NAME=pattern[:key][@threshold]``: a model scores npz, joined to the
  clip's bits rows by PTS and decode index (a missing picture is an
  error), p > threshold. Without @threshold the threshold comes from the
  npz meta, per picture that of the model that produced it: an npz of
  ``m2vcrun -frames`` has a ``model`` column and the operating points of
  model A ("threshold") and model B ("threshold_b"), as in viz.py and
  evaluate.py; without a meta threshold the run fails.

Bits maps and b3_picture are read from the clip pictures' used bits rows
(PTS are unique among used pictures).

ProPainter (code and weights under ~/tmp/aiexp-propainter/ProPainter) runs
on the MPS device per field (540 x 1440, padded to 544): flows and the
transformer at half resolution, image propagation at full resolution
(the known-good invocation of ~/tmp/aiexp-propainter/run.py). Its only
einops use (one rearrange) is provided by a shim when einops is absent, and
cv2 (imported but unused by RAFT's utilities) is replaced by a stub so
OpenCV never shares the process with PyAV.

Metrics against the clean decode, over the frames with a non-empty S:
PSNR of the RGB frames (pooled MSE) inside S (undilated) and over the full
frame, and LPIPS (AlexNet, spatial map averaged inside S and over the
frame) when its weights are available offline (the torchvision AlexNet
checkpoint in the torch hub cache); nothing is downloaded. The row
"damaged" is the damaged decode itself. Side-by-side frames clean |
damaged | inpainted per mask (with the dilated mask outlined) are written to
DATA/eval/propainter/. The transformer fills most masked pixels at half
field resolution, so PSNR and LPIPS largely penalise mask area; the
results list each mask's share of the MBs next to them.
"""

from __future__ import annotations

import os

# MPS lacks some ProPainter ops; fall back to the CPU for those. Must be set
# before torch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from . import common, registry, viz  # noqa: E402
from .evaluate import (  # noqa: E402
    BROKEN_K,
    DEFAULT_THRESHOLD,
    MODEL_B,
    NpzReader,
    join_pictures,
    load_excluded,
    parse_score_spec,
)

log = logging.getLogger("m2vconceal_train.propainter_eval")

# PROPAINTER is the ProPainter checkout with its weights.
PROPAINTER = Path("~/tmp/aiexp-propainter/ProPainter").expanduser()
# ALEXNET_CHECKPOINT is the torchvision AlexNet file LPIPS loads (never downloaded here).
ALEXNET_CHECKPOINT = "alexnet-owt-7be5be79.pth"
# FRAME_PERIOD is the 90 kHz frame period of the test recordings (29.97 Hz).
FRAME_PERIOD = 3003
# PANEL_WIDTH is the width of one side-by-side panel.
PANEL_WIDTH = 640
# MASK_OUTLINE is the colour of the dilated mask outline on inpainted panels.
MASK_OUTLINE = (0xE7, 0x66, 0x24)
# ROW_PAD is the row multiple a field is padded to (540 -> 544).
ROW_PAD = 16


# --- clips -------------------------------------------------------------------------------


def _used_pictures(rec: str, k: int, data: Path) -> dict[str, np.ndarray] | None:
    """_used_pictures returns PTS, bits row and positives of the used pictures of a realisation."""
    rdir = common.realisation_dir(rec, k, data)
    excl = common.work_dir(rec, data) / "exclusion.npz"
    bits_p, labels_p = rdir / "bits.npz", rdir / "labels.npz"
    if not (bits_p.exists() and labels_p.exists() and (rdir / "trim.ts").exists()):
        return None
    bits, labels = NpzReader(bits_p), NpzReader(labels_p)
    try:
        pts = bits.load("pts").astype(np.int64) & common.PTS_MASK
        n = pts.size
        use, lab_row, _ = join_pictures(
            pts,
            bits.load("pts_derived").astype(bool) if "pts_derived" in bits else np.zeros(n, bool),
            bits.load("displayed").astype(bool),
            bits.load("eos").astype(bool) if "eos" in bits else np.zeros(n, bool),
            labels.load("pts").astype(np.int64) & common.PTS_MASK,
            load_excluded(excl if excl.exists() else None),
        )
        d = labels.load("d_mean")
    finally:
        bits.close()
        labels.close()
    rows = np.flatnonzero(use)
    pos = np.zeros(rows.size, np.int64)
    for a in range(0, rows.size, 2048):
        r = rows[a : a + 2048]
        pos[a : a + 2048] = (d[lab_row[r]].astype(np.float32) > DEFAULT_THRESHOLD).reshape(r.size, -1).sum(axis=1)
    # Display order: PTS relative to the first picture (wrap-aware).
    rel = (pts[rows] - int(pts[0])) & common.PTS_MASK
    rel = np.where(rel >= common.PTS_HALF, rel - (1 << common.PTS_BITS), rel)
    order = np.argsort(rel, kind="stable")
    return {"pts": pts[rows][order], "rel": rel[order], "row": rows[order], "positives": pos[order]}


def clip_rows(rec: str, k: int, want: list[int], data: Path) -> dict[int, int]:
    """clip_rows returns the used bits row of every clip PTS (used PTS are unique); a PTS that is not used is an error."""
    t = _used_pictures(rec, k, data)
    if t is None:
        raise SystemExit(f"{rec} r{k}: bits, labels or trim missing")
    by_pts = dict(zip(t["pts"].tolist(), t["row"].tolist()))
    missing = [p for p in want if p not in by_pts]
    if missing:
        raise SystemExit(f"{rec} r{k}: {len(missing)} clip pictures are no longer used pictures (for example {missing[:3]})")
    return {p: int(by_pts[p]) for p in want}


def draw_clips(opts: argparse.Namespace) -> Path:
    """draw_clips writes the seeded clip list (see the module doc)."""
    data = opts.data.expanduser() if opts.data else common.data_dir()
    fold = opts.fold or registry.default_fold()
    if fold not in registry.folds():
        raise SystemExit(f"unknown fold {fold!r} (the registry has {list(registry.folds())})")
    cands = []
    for rec, k in viz.fold_realisations(fold, data):
        t = _used_pictures(rec, k, data)
        if t is None:
            log.warning("%s r%d: files missing; skipped", rec, k)
            continue
        n = t["pts"].size
        steps = np.diff(t["rel"])
        f = opts.frames
        for s in range(0, n - f + 1, max(1, f // 2)):
            if not (steps[s : s + f - 1] == FRAME_PERIOD).all():
                continue
            pos = t["positives"][s : s + f]
            if (pos >= BROKEN_K).sum() < 1:
                continue
            key = float(viz.candidate_keys(viz.source_salt(opts.seed, rec, k), np.array([s]), np.zeros(1), np.zeros(1))[0])
            cands.append((key, rec, k, s, [int(p) for p in t["pts"][s : s + f]], int((pos >= BROKEN_K).sum())))
        log.info("%s r%d: %d candidate windows so far", rec, k, len(cands))
    cands.sort()
    # Lowest keys first; at most cap clips per realisation, cap growing only
    # when every realisation's quota is used; clips of one realisation never overlap.
    chosen: list[tuple] = []
    count: dict[tuple[str, int], int] = {}
    cap = 1
    while len(chosen) < opts.n and cap <= opts.n:
        for c in cands:
            if len(chosen) >= opts.n:
                break
            rk = (c[1], c[2])
            if c in chosen or count.get(rk, 0) >= cap:
                continue
            if any(rk == o[1:3] and abs(c[3] - o[3]) < opts.frames for o in chosen):
                continue
            chosen.append(c)
            count[rk] = count.get(rk, 0) + 1
        cap += 1
    doc = {
        "meta": {
            "tool": "propainter_eval clips",
            "fold": fold,
            "seed": opts.seed,
            "frames": opts.frames,
            "min_broken_pictures": 1,
            "k": BROKEN_K,
            "note": "every clip picture is a used picture, so clips contain no vanished, excluded or "
            "not-displayed picture (whole-picture losses are not represented)",
            "candidates": len(cands),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
        "clips": [
            {"index": i, "rec_id": c[1], "realisation": c[2], "start": c[3], "pts": c[4], "broken_pictures": c[5],
             "key": c[0]}
            for i, c in enumerate(chosen)
        ],
    }
    out = opts.out.expanduser() if opts.out else data / "eval" / "propainter_clips.json"
    if out.exists() and not opts.force:
        raise SystemExit(f"{out} exists; the clip list is fixed once drawn (use --force to redraw)")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    log.info("wrote %s (%d clips from %d candidates)", out, len(chosen), len(cands))
    return out


# --- masks -------------------------------------------------------------------------------


@dataclass(frozen=True)
class MaskSpec:
    """MaskSpec is one inpainting mask source."""

    # name labels the mask in outputs.
    name: str
    # kind is truth, B1, B3 or model.
    kind: str
    # target is the B3 picture target.
    target: str = ""
    # pattern, key, threshold describe a model scores npz.
    pattern: str = ""
    key: str = ""
    threshold: float | None = None


def parse_mask(spec: str) -> MaskSpec:
    """parse_mask parses truth, B1, B3[:target] or NAME=pattern[:key][@threshold]."""
    if spec in ("truth", "B1"):
        return MaskSpec(spec, spec)
    if spec == "B3" or spec.startswith("B3:"):
        target = spec.partition(":")[2] or f"broken_k{BROKEN_K}"
        return MaskSpec(spec, "B3", target=target)
    s = parse_score_spec(spec)
    return MaskSpec(s.name, "model", pattern=s.pattern, key=s.key, threshold=s.threshold)


def b3_threshold(path: Path, target: str) -> float:
    """b3_threshold returns B3's picture-level best-F1 threshold for a target from an evaluate JSON."""
    doc = json.loads(path.read_text())
    pic = doc["groups"]["all"]["picture"]
    t = pic.get("targets", {}).get(target)
    r = t["scores"]["B3"] if t is not None else (pic["B3"] if target == f"broken_k{BROKEN_K}" else None)
    if r is None:
        raise SystemExit(f"{path}: no picture target {target!r}")
    return float(r["best_f1_point"]["threshold"])


def dilate(mask: np.ndarray, r: int = 1) -> np.ndarray:
    """dilate grows (..., H, W) MB masks by r MBs in every direction (3x3 for r = 1)."""
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            sh = np.zeros_like(mask)
            ys = slice(max(dy, 0), mask.shape[-2] + min(dy, 0))
            yd = slice(max(-dy, 0), mask.shape[-2] + min(-dy, 0))
            xs = slice(max(dx, 0), mask.shape[-1] + min(dx, 0))
            xd = slice(max(-dx, 0), mask.shape[-1] + min(-dx, 0))
            sh[..., yd, xd] = mask[..., ys, xs]
            out |= sh
    return out


def pixel_mask(mb: np.ndarray, height: int, width: int) -> np.ndarray:
    """pixel_mask expands (T, H, W) MB masks to (T, height, width) pixel masks."""
    return np.repeat(np.repeat(mb, 16, axis=-2), 16, axis=-1)[..., :height, :width]


def clip_masks(clip: dict[str, Any], specs: list[MaskSpec], data: Path, opts: argparse.Namespace) -> dict[str, Any]:
    """clip_masks returns the S mask, the truth and every requested MB mask (undilated) of a clip."""
    rec, k = clip["rec_id"], int(clip["realisation"])
    rdir = common.realisation_dir(rec, k, data)
    want = [int(p) for p in clip["pts"]]
    rows = clip_rows(rec, k, want, data)
    got = viz._read_rows(rdir / "bits.npz", ("lost", "reach"), list(rows.values()))
    bits = {p: got[i] for p, i in rows.items()}
    lab = viz._rows_by_pts(rdir / "labels.npz", ("d_mean",), want)
    r = NpzReader(rdir / "bits.npz")
    try:
        b3_all = r.load("b3_picture").astype(np.float64)
    finally:
        r.close()
    b3pic = {p: float(b3_all[i]) for p, i in rows.items()}
    s_mask = np.stack([(bits[p]["lost"] > 0) | (bits[p]["reach"] > 0) for p in want])
    truth = np.stack([lab[p]["d_mean"].astype(np.float32) > opts.threshold for p in want]) & s_mask
    out: dict[str, Any] = {"S": s_mask, "truth": truth, "masks": {}, "info": {}}
    for m in specs:
        if m.kind == "truth":
            out["masks"][m.name] = truth
        elif m.kind == "B1":
            out["masks"][m.name] = s_mask
        elif m.kind == "B3":
            threshold = opts.b3_threshold if opts.b3_threshold is not None else b3_threshold(opts.baselines.expanduser(), m.target)
            pick = np.array([b3pic.get(p, -np.inf) >= threshold for p in want])
            out["masks"][m.name] = s_mask & pick[:, None, None]
            out["info"][m.name] = {"target": m.target, "threshold": threshold, "pictures_chosen": int((pick & s_mask.any(axis=(1, 2))).sum())}
        else:
            path = Path(m.pattern.format(rec=rec, k=k, data=data)).expanduser()
            out["masks"][m.name], out["info"][m.name] = model_mask(m, path, rdir / "bits.npz", rows, want)
    return out


def model_mask(m: MaskSpec, path: Path, bits_path: Path, rows: dict[int, int],
               want: list[int]) -> tuple[np.ndarray, dict[str, Any]]:
    """model_mask returns the MB mask p > threshold of a model scores npz for the wanted pictures, and its info.

    The threshold is that of @threshold, else per picture that of the model
    that produced it from the npz meta (viz._score_maps: threshold for
    model A, threshold_b for model B where the npz has a model column).
    """
    maps = viz._score_maps(path, m.key, bits_path, rows, allow_missing=False)
    thresholds = [m.threshold if m.threshold is not None else maps[p].threshold for p in want]
    if any(t is None for t in thresholds):
        raise SystemExit(f"{m.name}: {path} has no meta threshold; give @threshold")
    mask = np.stack([maps[p].values.astype(np.float32) > t for p, t in zip(want, thresholds)])
    info: dict[str, Any] = {"path": str(path), "key": m.key}
    by_model: dict[int, float] = {}
    counts: dict[int, int] = {}
    for p, t in zip(want, thresholds):
        model = maps[p].model if maps[p].model is not None else 0
        by_model.setdefault(model, float(t))
        counts[model] = counts.get(model, 0) + 1
    info["threshold"] = by_model.get(0, next(iter(by_model.values())))
    if MODEL_B in counts:
        info["threshold_b"] = by_model[MODEL_B]
        info["pictures_b"] = counts[MODEL_B]
    return mask, info


# --- ProPainter ----------------------------------------------------------------------------


def _einops_shim() -> None:
    """_einops_shim provides einops.rearrange for the one pattern ProPainter uses, if einops is absent."""
    try:
        import einops  # noqa: F401

        return
    except ImportError:
        pass
    mod = types.ModuleType("einops")

    def rearrange(t, pattern: str):
        if pattern.replace(" ", "") != "btchw->bthwc":
            raise NotImplementedError(f"einops shim: {pattern}")
        return t.permute(0, 1, 3, 4, 2)

    mod.rearrange = rearrange
    sys.modules["einops"] = mod


def _cv2_stub() -> None:
    """_cv2_stub keeps OpenCV out of the process (it clashes with PyAV's FFmpeg libraries).

    ProPainter's RAFT/utils/frame_utils.py imports cv2 and calls
    setNumThreads and ocl.setUseOpenCL at import time, but the code paths
    used here never touch cv2. The stub accepts those two calls and raises
    on anything else.
    """
    if "cv2" in sys.modules and not getattr(sys.modules["cv2"], "_m2vconceal_stub", False):
        raise RuntimeError("cv2 is already imported; it must not share a process with PyAV")
    mod = types.ModuleType("cv2")
    mod._m2vconceal_stub = True
    mod.setNumThreads = lambda n: None
    mod.ocl = types.SimpleNamespace(setUseOpenCL=lambda flag: None)

    def missing(name: str):
        raise AttributeError(f"cv2 is stubbed out in this process (cv2.{name} used)")

    mod.__getattr__ = missing
    sys.modules["cv2"] = mod


def load_propainter(root: Path, device: str):
    """load_propainter imports ProPainter from its checkout and loads the three networks."""
    import torch

    _einops_shim()
    _cv2_stub()
    for k in [k for k in sys.modules if k in ("model", "RAFT") or k.startswith(("model.", "RAFT."))]:
        del sys.modules[k]
    sys.path.insert(0, str(root))
    try:
        from model.modules.flow_comp_raft import RAFT_bi
        from model.propainter import InpaintGenerator
        from model.recurrent_flow_completion import RecurrentFlowCompleteNet
    finally:
        sys.path.remove(str(root))
    w = root / "weights"
    raft = RAFT_bi(str(w / "raft-things.pth"), device)
    fc = RecurrentFlowCompleteNet(str(w / "recurrent_flow_completion.pth")).to(device).eval()
    gen = InpaintGenerator(model_path=str(w / "ProPainter.pth")).to(device).eval()
    torch.set_grad_enabled(False)
    return raft, fc, gen


def inpaint_field(nets, fr: np.ndarray, mk: np.ndarray, device: str) -> tuple[np.ndarray, float]:
    """inpaint_field inpaints one field sequence (T, H, W, 3) uint8 under masks (T, H, W).

    Returns the result (unmasked pixels unchanged) and the share of masked
    pixels filled by the transformer rather than by propagation.
    """
    import torch
    import torch.nn.functional as F

    raft, fc, gen = nets
    t, h0, w0 = mk.shape
    pad = (-h0) % ROW_PAD
    hh, ww = (h0 + pad) // 2, w0 // 2
    x_full = torch.from_numpy(np.pad(fr, ((0, 0), (0, pad), (0, 0), (0, 0)), mode="edge")).permute(0, 3, 1, 2)
    x_full = x_full.float().to(device) / 127.5 - 1
    k_full = torch.from_numpy(np.pad(mk, ((0, 0), (0, pad), (0, 0)), mode="edge")).float()[:, None].to(device)
    x_full = x_full * (1 - k_full)
    k = F.max_pool2d(k_full, 2)
    x = (F.avg_pool2d(x_full, 2) * (1 - k))[None]
    k = k[None]
    with torch.no_grad():
        q = [raft(x[:, i : i + 2], iters=20) for i in range(t - 1)]
        flows = (torch.cat([a for a, _ in q], 1), torch.cat([b for _, b in q], 1))
        pr = fc.combine_flow(flows, fc.forward_bidirect_flow(flows, k)[0], k)
        pi, um = gen.img_propagation(x, pr, k, "nearest")
        up = x + pi.view(1, t, 3, hh, ww) * k
        um = um.view(1, t, 1, hh, ww)
        big = [F.interpolate(g[0], scale_factor=2, mode="bilinear")[None] * 2 for g in pr]
        pi_full, um_full = gen.img_propagation(x_full[None], big, k_full[None], "nearest")
        pi_full = pi_full.view(t, 3, h0 + pad, w0)
        um_full = um_full.view(t, 1, h0 + pad, w0)
        out: list[Any] = [None] * t
        for c in range(0, t, 4):
            nb = list(range(max(0, c - 4), min(t, c + 5)))
            rf = [i for i in range(0, t, 10) if i not in nb]
            sel = nb + rf
            y = gen(up[:, sel], (pr[0][:, nb[:-1]], pr[1][:, nb[:-1]]), k[:, sel], um[:, sel], len(nb)).view(-1, 3, hh, ww)
            for j, i in enumerate(nb):
                out[i] = y[j] if out[i] is None else (out[i] + y[j]) / 2
        y_full = F.interpolate(torch.stack(out), scale_factor=2, mode="bicubic")
        res = pi_full * (1 - um_full) + y_full * um_full
        img = ((torch.where(k_full > 0, res, x_full) + 1) * 127.5).clamp(0, 255).round().byte()
        img = img.permute(0, 2, 3, 1).cpu().numpy()[:, :h0]
        share = float((um_full * k_full).sum() / k_full.sum().clamp(min=1))
    if device == "mps":
        torch.mps.empty_cache()
    # Pixels outside the mask must be the input exactly.
    img = np.where(mk[..., None], img, fr)
    return img, share


def inpaint(nets, frames: np.ndarray, mask: np.ndarray, device: str) -> tuple[np.ndarray, float]:
    """inpaint inpaints (T, H, W, 3) frames under (T, H, W) pixel masks, each field on its own."""
    out = frames.copy()
    shares = []
    for parity in (0, 1):
        o, s = inpaint_field(nets, np.ascontiguousarray(frames[:, parity::2]), np.ascontiguousarray(mask[:, parity::2]), device)
        out[:, parity::2] = o
        shares.append(s)
    return out, float(np.mean(shares))


# --- metrics -----------------------------------------------------------------------------


def lpips_model(device: str):
    """lpips_model returns an LPIPS (AlexNet, spatial) model, or None if its weights are not cached locally."""
    import torch

    hub = Path(torch.hub.get_dir()) / "checkpoints" / ALEXNET_CHECKPOINT
    if not hub.exists():
        log.warning("LPIPS skipped: %s not cached (nothing is downloaded)", hub)
        return None
    try:
        import lpips
    except ImportError:
        log.warning("LPIPS skipped: the lpips package is not installed")
        return None
    return lpips.LPIPS(net="alex", spatial=True, verbose=False).to(device).eval()


def lpips_maps(model, a: np.ndarray, b: np.ndarray, device: str) -> np.ndarray:
    """lpips_maps returns per-pixel LPIPS maps (T, H, W) between two (T, H, W, 3) uint8 sequences."""
    import torch

    out = []
    with torch.no_grad():
        for i in range(a.shape[0]):
            ta = torch.from_numpy(a[i].copy()).permute(2, 0, 1)[None].float().to(device) / 127.5 - 1
            tb = torch.from_numpy(b[i].copy()).permute(2, 0, 1)[None].float().to(device) / 127.5 - 1
            out.append(model(ta, tb)[0, 0].float().cpu().numpy())
    return np.stack(out)


def psnr(mse: float) -> float:
    """psnr returns 10 log10(255^2 / mse) (inf for mse 0)."""
    return float("inf") if mse <= 0 else float(10 * np.log10(255.0**2 / mse))


def score(out: np.ndarray, clean: np.ndarray, s_px: np.ndarray, frames: np.ndarray, lp, device: str) -> dict[str, Any]:
    """score compares out with clean over the given frames: PSNR and LPIPS inside S and full frame."""
    o = out[frames].astype(np.float64)
    c = clean[frames].astype(np.float64)
    s = s_px[frames]
    se = ((o - c) ** 2).mean(axis=-1)
    res = {"psnr_s": psnr(float(se[s].mean())) if s.any() else None, "psnr_full": psnr(float(se.mean()))}
    if lp is not None:
        m = lpips_maps(lp, out[frames], clean[frames], device)
        res["lpips_s"] = float(m[s].mean()) if s.any() else None
        res["lpips_full"] = float(m.mean())
    return res


# --- frames ------------------------------------------------------------------------------


def _outline(img: np.ndarray, mask: np.ndarray, width: int = 3) -> np.ndarray:
    """_outline paints the inner border (width pixels) of a pixel mask on an RGB image."""
    inner = mask.copy()
    for _ in range(width):
        e = inner.copy()
        e[1:] &= inner[:-1]
        e[:-1] &= inner[1:]
        e[:, 1:] &= inner[:, :-1]
        e[:, :-1] &= inner[:, 1:]
        inner = e
    out = img.copy()
    out[mask & ~inner] = MASK_OUTLINE
    return out


def side_by_side(panels: list[tuple[str, np.ndarray]], title: str, sar: Fraction, width: int = PANEL_WIDTH) -> Image.Image:
    """side_by_side lays out labelled RGB panels in one row at the display aspect."""
    imgs = [viz._resize(Image.fromarray(p), width, sar) for _, p in panels]
    head = 28
    h = max(i.height for i in imgs)
    out = Image.new("RGB", (len(imgs) * width + 8 * (len(imgs) - 1), h + 2 * head), (24, 24, 24))
    draw = ImageDraw.Draw(out)
    font = viz._font(16)
    draw.text((6, 5), title, fill=(230, 230, 230), font=font)
    for i, ((name, _), img) in enumerate(zip(panels, imgs)):
        x = i * (width + 8)
        out.paste(img, (x, head))
        draw.text((x + 6, head + h + 5), name, fill=(200, 200, 200), font=font)
    return out


# --- run ---------------------------------------------------------------------------------


def run_clip(clip: dict[str, Any], specs: list[MaskSpec], nets, lp, data: Path, opts: argparse.Namespace) -> dict[str, Any]:
    """run_clip inpaints one clip with every mask and returns its metrics."""
    rec, k = clip["rec_id"], int(clip["realisation"])
    rdir = common.realisation_dir(rec, k, data)
    want = [int(p) for p in clip["pts"]]
    t0 = time.monotonic()
    clean_path = registry.by_id(rec).path(data)
    with ProcessPoolExecutor(max_workers=2) as ex:
        fd = ex.submit(viz.collect_frames, str(rdir / "trim.ts"), want)
        fc = ex.submit(viz.collect_frames, str(clean_path), want)
        dfr, cfr = fd.result(), fc.result()
    missing = [p for p in want if p not in dfr or p not in cfr]
    if missing:
        raise RuntimeError(f"clip {clip['index']}: {len(missing)} frames not decoded")
    decode_s = time.monotonic() - t0
    damaged = np.stack([viz.yuv_to_rgb(dfr[p].y, dfr[p].u, dfr[p].v) for p in want])
    clean = np.stack([viz.yuv_to_rgb(cfr[p].y, cfr[p].u, cfr[p].v) for p in want])
    h, w = damaged.shape[1:3]
    sar = viz.sample_aspect(rdir / "trim.ts")
    mk = clip_masks(clip, specs, data, opts)
    s_px = pixel_mask(mk["S"], h, w)
    frames = np.flatnonzero(mk["S"].any(axis=(1, 2)))
    res: dict[str, Any] = {
        "clip": clip["index"],
        "rec_id": rec,
        "realisation": k,
        "frames": len(want),
        "frames_with_s": int(frames.size),
        "decode_seconds": round(decode_s, 1),
        "methods": {"damaged": score(damaged, clean, s_px, frames, lp, opts.device)},
    }
    outputs: dict[str, np.ndarray] = {}
    dil_px: dict[str, np.ndarray] = {}
    done: dict[bytes, str] = {}
    truth = mk["truth"]
    for m in specs:
        mb = dilate(mk["masks"][m.name])
        px = pixel_mask(mb, h, w)
        dil_px[m.name] = px
        info = {
            **mk["info"].get(m.name, {}),
            "mask_mbs": int(mb.sum()),
            "mask_share": float(mb[frames].mean()) if frames.size else 0.0,
            "truth_covered": float((mb & truth).sum() / max(truth.sum(), 1)),
        }
        key = np.packbits(mb).tobytes()
        if key in done:
            outputs[m.name] = outputs[done[key]]
            info["same_mask_as"] = done[key]
            log.warning("clip %d: mask %s equals mask %s; its row carries no extra information",
                        clip["index"], m.name, done[key])
            info["seconds"] = 0.0
        elif not mb.any():
            outputs[m.name] = damaged
            info["seconds"] = 0.0
        else:
            t1 = time.monotonic()
            outputs[m.name], info["transformer_share"] = inpaint(nets, damaged, px, opts.device)
            info["seconds"] = round(time.monotonic() - t1, 1)
            done[key] = m.name
        log.info("clip %d %s: %s", clip["index"], m.name, info)
        res["methods"][m.name] = {**score(outputs[m.name], clean, s_px, frames, lp, opts.device), **info}
    # Side-by-side frames: the frame with the most truth MBs and two others spread over the damaged frames.
    out_dir = opts.out_dir.expanduser() if opts.out_dir else data / "eval" / "propainter"
    out_dir.mkdir(parents=True, exist_ok=True)
    pick = []
    if frames.size:
        pick.append(int(frames[np.argmax(truth[frames].sum(axis=(1, 2)))]))
        for q in (0.25, 0.75):
            f = int(frames[min(int(q * frames.size), frames.size - 1)])
            if f not in pick:
                pick.append(f)
    res["side_by_side"] = []
    for f in sorted(pick):
        panels = [("clean", clean[f]), ("damaged", _outline(damaged[f], s_px[f]))]
        panels += [(f"inpainted: {m.name}", _outline(outputs[m.name][f], dil_px[m.name][f])) for m in specs]
        title = (f"{rec} r{k} pts {want[f]} (clip {clip['index']} frame {f}); outline: S on damaged, "
                 "the dilated mask on inpainted panels")
        path = out_dir / f"clip{clip['index']}_{want[f]}.png"
        side_by_side(panels, title, sar).save(path)
        res["side_by_side"].append(str(path))
    res["seconds"] = round(time.monotonic() - t0, 1)
    return res


def markdown(results: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    """markdown renders the per-clip metrics."""
    lines = [
        "# ProPainter with different masks (auxiliary)",
        "",
        f"Fold {meta.get('fold', '?')} test clips; label t = {meta['threshold']}; masks dilated by 1 MB; "
        f"device {meta['device']}. "
        "PSNR (RGB, pooled MSE) and LPIPS (AlexNet; lower is better) against the clean decode, over the frames "
        "with a non-empty S; S = lost | reach (undilated). 'damaged' is the damaged decode without inpainting. "
        f"LPIPS: {'yes' if meta['lpips'] else 'skipped (weights not cached)'}. "
        "truth = y & S. The transformer fills most masked pixels at half field resolution, so the numbers "
        "largely penalise mask area: compare them only together with the mask share (dilated mask MBs / all "
        "MBs of the frames with S).",
        "",
        "| clip | method | PSNR S | PSNR full | LPIPS S | LPIPS full | mask share | mask MBs | truth covered | seconds | note |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def f(v, d=2):
        return "n/a" if v is None else f"{v:.{d}f}"

    for r in results:
        for name, m in r["methods"].items():
            lines.append(
                f"| {r['clip']} ({r['rec_id']} r{r['realisation']}) | {name} | {f(m.get('psnr_s'))} | "
                f"{f(m.get('psnr_full'))} | {f(m.get('lpips_s'), 3)} | {f(m.get('lpips_full'), 3)} | "
                f"{f(m.get('mask_share'), 3) if 'mask_share' in m else ''} | "
                f"{m.get('mask_mbs', '')} | {f(m.get('truth_covered'), 3) if 'truth_covered' in m else ''} | "
                f"{m.get('seconds', '')} | {_method_note(m)} |"
            )
    return "\n".join(lines) + "\n"


def _method_note(m: dict[str, Any]) -> str:
    """_method_note describes a mask's source (B3 target and threshold, model threshold, shared masks)."""
    parts = []
    if "target" in m:
        parts.append(f"target {m['target']}, picture threshold {m['threshold']:.3f}")
    elif "path" in m and "threshold_b" in m:
        parts.append(f"p > {m['threshold']:g} (model A), > {m['threshold_b']:g} (model B, {m['pictures_b']} pictures)")
    elif "path" in m:
        parts.append(f"p > {m['threshold']:g}")
    if "same_mask_as" in m:
        parts.append(f"same mask as {m['same_mask_as']}")
    return "; ".join(parts)


def run(opts: argparse.Namespace) -> None:
    """run inpaints the chosen clips with every mask and writes metrics and frames."""
    import torch

    data = opts.data.expanduser() if opts.data else common.data_dir()
    clips = json.loads((opts.clips.expanduser() if opts.clips else data / "eval" / "propainter_clips.json").read_text())
    chosen = [c for c in clips["clips"] if opts.clip is None or c["index"] in opts.clip]
    if not chosen:
        raise SystemExit("no clip selected")
    fold = clips["meta"].get("fold") or registry.default_fold()
    if opts.baselines is None:
        opts.baselines = common.data_dir() / "eval" / f"baselines_{fold}_t8.json"
    specs = [parse_mask(m) for m in opts.masks]
    torch.manual_seed(0)
    t0 = time.monotonic()
    nets = load_propainter(opts.propainter.expanduser(), opts.device)
    lp = lpips_model(opts.device)
    log.info("models loaded in %.1f s", time.monotonic() - t0)
    out_dir = opts.out_dir.expanduser() if opts.out_dir else data / "eval" / "propainter"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "fold": fold,
        "threshold": opts.threshold,
        "device": opts.device,
        "lpips": lp is not None,
        "masks": opts.masks,
        "propainter": str(opts.propainter),
        "torch": torch.__version__,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "m2vconceal": common.git_info(common.REPO),
    }
    for c in chosen:
        res = run_clip(c, specs, nets, lp, data, opts)
        (out_dir / f"clip{c['index']}.json").write_text(json.dumps({"meta": meta, "result": res}, indent=1) + "\n")
        log.info("clip %d done in %.1f s", c["index"], res["seconds"])
    # The summary covers every clip result present (each file keeps its own meta).
    results = []
    for p in sorted(out_dir.glob("clip*.json")):
        results.append(json.loads(p.read_text())["result"])
    (out_dir / "results.md").write_text(markdown(results, meta))
    log.info("wrote %s", out_dir / "results.md")


def selftest() -> None:
    """selftest checks the mask helpers and the einops shim (no ProPainter run)."""
    m = np.zeros((1, 5, 6), bool)
    m[0, 2, 3] = True
    d = dilate(m)
    assert d.sum() == 9 and d[0, 1:4, 2:5].all()
    m[0, 0, 0] = True
    assert dilate(m)[0, :2, :2].all()
    px = pixel_mask(d, 70, 90)
    assert px.shape == (1, 70, 90) and px[0, 16:64, 32:80].all() and not px[0, :16].any()
    assert parse_mask("B3").target == f"broken_k{BROKEN_K}" and parse_mask("B3:share_5pct").target == "share_5pct"
    a = parse_mask("A={data}/x/{rec}.npz@0.3")
    assert (a.kind, a.key, a.threshold) == ("model", "visible", 0.3)
    img = np.zeros((10, 10, 3), np.uint8)
    mk = np.zeros((10, 10), bool)
    mk[2:8, 2:8] = True
    o = _outline(img, mk, 1)
    assert (o[2, 2] == MASK_OUTLINE).all() and (o[4, 4] == 0).all() and (o[0, 0] == 0).all()
    assert psnr(0) == float("inf") and abs(psnr(255.0**2) - 0) < 1e-12
    assert _method_note({"target": "share_5pct", "threshold": 0.4744, "same_mask_as": "B1"}) == (
        "target share_5pct, picture threshold 0.474; same mask as B1"
    )
    # A model B scores npz of m2vcrun -frames: each picture at the threshold of the model that produced it.
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        pts = np.array([0, 3003, 6006], np.int64)
        dec = np.array([0, 1, 2], np.int32)
        bits = d / "bits.npz"
        np.savez(bits, pts=pts, decode_index=dec)
        vis = np.full((3, 1, 2), 0.5, np.float16)
        meta = np.frombuffer(json.dumps({"threshold": 0.3, "threshold_b": 0.6}).encode(), np.uint8)
        np.savez(d / "b.npz", pts=pts, decode_index=dec, visible=vis, model=np.array([0, 1, 1], np.uint8), meta=meta)
        rows = {int(p): i for i, p in enumerate(pts)}
        mb, info = model_mask(parse_mask(f"B={d}/b.npz"), d / "b.npz", bits, rows, [0, 3003, 6006])
        assert mb[:, 0, 0].tolist() == [True, False, False], mb
        assert info == {"path": str(d / "b.npz"), "key": "visible", "threshold": 0.3, "threshold_b": 0.6,
                        "pictures_b": 2}, info
        assert _method_note(info) == "p > 0.3 (model A), > 0.6 (model B, 2 pictures)"
        # @threshold fixes one threshold; a file without a model column has the meta threshold only.
        mb, info = model_mask(parse_mask(f"B={d}/b.npz@0.4"), d / "b.npz", bits, rows, [0, 3003])
        assert mb[:, 0, 0].tolist() == [True, True] and info["threshold"] == 0.4 and info["threshold_b"] == 0.4
        np.savez(d / "a.npz", pts=pts, decode_index=dec, visible=vis, meta=meta)
        mb, info = model_mask(parse_mask(f"A={d}/a.npz"), d / "a.npz", bits, rows, [3003])
        assert mb[:, 0, 0].tolist() == [True] and info == {"path": str(d / "a.npz"), "key": "visible", "threshold": 0.3}
        np.savez(d / "n.npz", pts=pts, decode_index=dec, visible=vis)
        try:
            model_mask(parse_mask(f"N={d}/n.npz"), d / "n.npz", bits, rows, [0])
        except SystemExit:
            pass
        else:
            raise AssertionError("scores without a threshold accepted")
    had_cv2 = "cv2" in sys.modules
    if not had_cv2:
        _cv2_stub()
        import cv2

        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)
        try:
            cv2.imread("x")
        except AttributeError:
            pass
        else:
            raise AssertionError("cv2 stub allowed imread")
        del sys.modules["cv2"]
    saved = sys.modules.pop("einops", None)
    try:
        import importlib.util

        if importlib.util.find_spec("einops") is None:
            _einops_shim()
            import torch

            t = torch.zeros(1, 2, 3, 4, 5)
            assert tuple(sys.modules["einops"].rearrange(t, "b t c h w -> b t h w c").shape) == (1, 2, 4, 5, 3)
            del sys.modules["einops"]
    finally:
        if saved is not None:
            sys.modules["einops"] = saved
    print("propainter_eval selftest: passed")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """parse_args parses the command line."""
    p = argparse.ArgumentParser(description="Inpaint damaged test clips with ProPainter under different masks.")
    p.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    p.add_argument("--data", type=Path, default=None, help="data directory (default: common.data_dir())")
    sub = p.add_subparsers(dest="cmd")
    c = sub.add_parser("clips", help="draw the seeded clip list")
    c.add_argument("--fold", default=None, help="fold of the registry to draw from (default: its first fold)")
    c.add_argument("--n", type=int, default=6, help="number of clips")
    c.add_argument("--frames", type=int, default=60, help="frames per clip")
    c.add_argument("--seed", type=int, default=1, help="draw seed")
    c.add_argument("--out", type=Path, default=None, help="output JSON (default: DATA/eval/propainter_clips.json)")
    c.add_argument("--force", action="store_true", help="overwrite an existing clip list")
    r = sub.add_parser("run", help="inpaint clips and compare with the clean decode")
    r.add_argument("--clips", type=Path, default=None, help="clip list (default: DATA/eval/propainter_clips.json)")
    r.add_argument("--clip", type=int, nargs="+", default=None, help="clip indices (default: all)")
    r.add_argument(
        "--masks",
        nargs="+",
        default=["truth", "B1", "B3"],
        help="truth, B1, B3[:target], NAME=pattern[:key][@threshold] (pattern with {rec}, {k}, {data})",
    )
    r.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="label threshold t")
    r.add_argument("--b3-threshold", type=float, default=None, help="B3 picture threshold (default: best F1 from --baselines)")
    r.add_argument(
        "--baselines",
        type=Path,
        default=None,
        help="evaluate JSON with the B3 picture-level best-F1 thresholds (default: "
        "DATA/eval/baselines_<fold>_t8.json of the clips' fold)",
    )
    r.add_argument("--propainter", type=Path, default=PROPAINTER, help="ProPainter checkout with weights/")
    r.add_argument("--device", default="mps", help="torch device")
    r.add_argument("--out-dir", type=Path, default=None, help="output directory (default: DATA/eval/propainter)")
    opts = p.parse_args(argv)
    if not opts.selftest and opts.cmd is None:
        p.error("a sub-command is required")
    return opts


def main(argv: list[str] | None = None) -> int:
    """main is the command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    opts = parse_args(argv)
    if opts.selftest:
        selftest()
        return 0
    if opts.cmd == "clips":
        draw_clips(opts)
    else:
        run(opts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
