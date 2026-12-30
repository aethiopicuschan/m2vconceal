"""Visual checks on recordings with real (not injected) damage.

The real-damage recordings (registry role "real": src.ts and DATA/rec-real/*)
have no clean partner, so they are never labelled. For each of them this tool

1. trims the recording with the pinned tsfixer (the invocation of
   pipeline.py's trim step) into DATA/work-real/<rec>/trim.ts;
2. runs m2vcdata on the trim (bits.npz, for reach and the selection);
3. runs m2vcrun with the given weights (pred.npz), when DATA/bin/m2vcrun
   exists and weights are given; otherwise the step is skipped with a
   message and only the reach overlays are drawn. With ``--frame-weights``
   (model B, which needs ``--weights``, the model A of the same fold) it
   also runs m2vcrun with the decoded frames of the trim (frames.pipe_frames,
   ``-frames - -frame-weights``) into pred_b.npz; the overlays are then A
   (pred.npz) and B (pred_b.npz, each picture at the threshold of the model
   that produced it: model B's where it ran, model A's elsewhere);
4. selects pictures: a seeded draw of candidate pictures with a non-empty
   S = lost | reach (the draw depends only on the seed and the bits), plus
   the 3 largest damage events. Candidates are displayed, not end-of-stream,
   not derived-PTS pictures whose PTS is unique in the bits (so a PTS
   always names one picture). An event is a GOP (I-picture-delimited, in
   decode order) with a candidate; its size is its total lost MBs, in
   pictures (the sum of the lost shares; ties: the total S; real damage is
   so frequent that runs of consecutive damaged pictures merge into one, S
   saturates at 1 in many GOPs, and a mean would favour 1-2 picture
   fragments), and it is represented by its candidate with the largest
   lost share (ties: S share, then decode order);
5. renders damaged | masks (model, reach; the damaged luma dimmed under the
   outlines) with viz.render_frames into DATA/eval/realdamage/<rec>/, reading
   the maps of the stored bits rows.

Every step is skipped when its output is newer than its inputs. The
selection is written once to DATA/eval/realdamage/select_<rec>.json and
then reused, so it stays fixed while bits.npz is rebuilt (the stored rows
must still hold their PTS, else the run fails); ``--reselect`` redraws it.
The run description (tool versions, wall times) goes to
DATA/work-real/<rec>/run.json.

Usage (from the training directory)::

    python -m m2vconceal_train.realdamage
    python -m m2vconceal_train.realdamage --weights ../internal/weights/data/model-a.m2vcnn
    python -m m2vconceal_train.realdamage --weights A.m2vcnn --frame-weights B.m2vcnn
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
from pathlib import Path
from typing import Any

import numpy as np

from . import common, frames, metrics, registry, viz
from .evaluate import NpzReader

log = logging.getLogger("m2vconceal_train.realdamage")

# DEFAULT_PICTURES is the size of the seeded draw per recording.
DEFAULT_PICTURES = 10
# DEFAULT_EVENTS is the number of largest damage events shown per recording.
DEFAULT_EVENTS = 3


def work_real_dir(rec_id: str, data: Path) -> Path:
    """work_real_dir returns the working directory of a real-damage recording."""
    return data / "work-real" / rec_id


def _fresh(out: Path, inputs: list[Path]) -> bool:
    """_fresh reports whether out exists and is newer than every input."""
    if not out.exists():
        return False
    t = out.stat().st_mtime
    return all(not p.exists() or p.stat().st_mtime <= t for p in inputs)


def run_step(cmd: list[str], out: Path, logfile: Path, frames_from: Path | None = None) -> float:
    """run_step runs cmd (which writes out's .partial file), renames it to out and returns the wall time.

    The command's output goes to logfile; a failure raises with the log path.
    With frames_from, the decoded frames of that TS go to the command's
    stdin (frames.pipe_frames).
    """
    partial = out.with_name(out.name + ".partial")
    cmd = [str(partial) if c == "{out}" else c for c in cmd]
    logfile.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with logfile.open("a") as f:
        shown = " ".join(cmd) if frames_from is None else f"{frames.__name__} {frames_from} | {' '.join(cmd)}"
        f.write(f"\n$ {shown}\n")
        f.flush()
        try:
            if frames_from is None:
                returncode = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
            else:
                returncode = frames.pipe_frames(frames_from, cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        except frames.FramesError as e:
            partial.unlink(missing_ok=True)
            raise RuntimeError(f"{e}; see {logfile}") from e
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
    dt = time.monotonic() - t0
    if returncode != 0:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"{cmd[0]} failed with status {returncode}; see {logfile}")
    os.replace(partial, out)
    return dt


def tsfixer_ok(binary: Path) -> dict[str, Any] | None:
    """tsfixer_ok returns the provenance of the pinned tsfixer binary (pipeline's check) or None."""
    from .pipeline import tsfixer_binary_ok

    return tsfixer_binary_ok(binary)


def select_pictures(bits: Path, seed: int, rec_id: str, n: int, events: int) -> list[dict[str, Any]]:
    """select_pictures returns the seeded draw and the largest damage events of a bits.npz.

    Candidates are displayed, non-eos, non-derived pictures with a unique
    PTS and a non-empty S. The draw takes the n smallest
    viz.candidate_keys of (seed, rec_id, bits row) among the candidates
    that are not events; the events are the GOPs with the most lost MBs,
    ties by the larger total S, then decode order, each shown by its
    candidate with the largest lost share.
    """
    r = NpzReader(bits)
    try:
        pts = r.load("pts").astype(np.int64) & common.PTS_MASK
        num = pts.size
        displayed = r.load("displayed").astype(bool)
        eos = r.load("eos").astype(bool) if "eos" in r else np.zeros(num, bool)
        derived = r.load("pts_derived").astype(bool) if "pts_derived" in r else np.zeros(num, bool)
        coding = r.load("coding_type").astype(np.int64)
        share = np.zeros(num)
        lost_share = np.zeros(num)
        start = 0
        for lost, reach in zip(r.chunks("lost", 512), r.chunks("reach", 512)):
            m = lost.shape[0]
            s = (lost > 0) | (reach > 0)
            share[start : start + m] = s.reshape(m, -1).mean(axis=1)
            lost_share[start : start + m] = (lost > 0).reshape(m, -1).mean(axis=1)
            start += m
    finally:
        r.close()
    _, inv, cnt = np.unique(pts, return_inverse=True, return_counts=True)
    cand = displayed & ~eos & ~derived & (cnt[inv] == 1) & (share > 0)
    idx = np.flatnonzero(cand)
    out: list[dict[str, Any]] = []
    seen: set[int] = set()

    def entry(i: int, kind: str, note: str) -> dict[str, Any]:
        return {
            "rec_id": rec_id,
            "picture": int(i),
            "pts": int(pts[i]),
            "coding_type": viz.CODING_NAMES.get(int(coding[i]), str(int(coding[i]))),
            "reach_share": round(float(share[i]), 5),
            "lost_share": round(float(lost_share[i]), 5),
            "kind": kind,
            "note": note,
        }

    # Events: GOPs (decode order) with a candidate picture, by total lost MBs.
    gop = metrics.gop_index(coding)
    bounds = np.flatnonzero(np.diff(np.r_[-1, gop, -2]))
    sized = []
    for a, b in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
        rows = np.arange(a, b)
        ok = rows[cand[a:b]]
        if ok.size:
            # Largest lost share, then S share, then the first in decode order.
            best = int(ok[np.lexsort((ok, -share[ok], -lost_share[ok]))[0]])
            sized.append((-float(lost_share[a:b].sum()), -float(share[a:b].sum()), a, b, best))
    sized.sort()
    for rank_i, (neg_lost, neg, a, b, best) in enumerate(sized[:events]):
        seen.add(best)
        note = f"[event {rank_i + 1}: GOP of {b - a} pictures, lost {-neg_lost:.2f} pictures' MBs, S {-neg:.2f}]"
        out.append({**entry(best, "event", note), "event_rows": [a, b]})
    keys = viz.candidate_keys(viz.source_salt(seed, rec_id, 0), idx, np.zeros_like(idx), np.zeros_like(idx))
    order = idx[np.lexsort((idx, keys))]
    drawn = 0
    for i in order.tolist():
        if drawn >= n:
            break
        if i in seen:
            continue
        seen.add(i)
        out.append(entry(i, "draw", f"[draw: S share {share[i]:.2f}, lost {lost_share[i]:.2f}]"))
        drawn += 1
    return out


def bits_fingerprint(bits: Path) -> str:
    """bits_fingerprint returns a SHA-256 over the pts and decode_index columns of a bits.npz (its picture list)."""
    r = NpzReader(bits)
    try:
        h = hashlib.sha256()
        for name in ("pts", "decode_index"):
            if name in r:
                h.update(np.ascontiguousarray(r.load(name).astype(np.int64)).tobytes())
    finally:
        r.close()
    return h.hexdigest()


def load_or_select(sel_path: Path, bits: Path, rec_id: str, opts: argparse.Namespace) -> list[dict[str, Any]]:
    """load_or_select returns the stored selection, or draws and writes it (first run or --reselect).

    A stored selection is checked against the current bits.npz: every
    stored row must still hold its PTS (viz.check_rows); a changed picture
    list is reported.
    """
    fp = bits_fingerprint(bits)
    if sel_path.exists() and not opts.reselect:
        doc = json.loads(sel_path.read_text())
        pictures = doc["pictures"]
        viz.check_rows(bits, {int(p["pts"]): int(p["picture"]) for p in pictures})
        if doc["meta"].get("bits_pictures_sha256") != fp:
            log.warning("%s: bits.npz picture list changed since the selection; stored rows still match", rec_id)
        log.info("%s: using the stored selection %s (--reselect redraws it)", rec_id, sel_path)
        return pictures
    pictures = select_pictures(bits, opts.seed, rec_id, opts.pictures, opts.events)
    doc = {
        "meta": {
            "tool": "realdamage",
            "seed": opts.seed,
            "pictures": opts.pictures,
            "events": opts.events,
            "bits": str(bits),
            "bits_pictures_sha256": fp,
            "bits_mtime": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(bits.stat().st_mtime)),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "note": "chosen from bits only (no model output); fixed once written",
        },
        "pictures": pictures,
    }
    sel_path.write_text(json.dumps(doc, indent=1) + "\n")
    log.info("%s: wrote the selection %s", rec_id, sel_path)
    return pictures


def process(rec: registry.Recording, opts: argparse.Namespace, data: Path) -> dict[str, Any]:
    """process runs every step for one real-damage recording and returns its run description."""
    src = rec.path(data)
    if src is None:
        raise FileNotFoundError(f"{rec.rec_id}: recording not found ({rec.location})")
    wd = work_real_dir(rec.rec_id, data)
    wd.mkdir(parents=True, exist_ok=True)
    bindir = common.bin_dir(data)
    tsfixer, m2vcdata, m2vcrun = bindir / "tsfixer", bindir / "m2vcdata", bindir / "m2vcrun"
    logs = common.logs_dir(data)
    trim, bits, pred, pred_b = wd / "trim.ts", wd / "bits.npz", wd / "pred.npz", wd / "pred_b.npz"
    info: dict[str, Any] = {"rec_id": rec.rec_id, "source": str(src), "steps": {}}
    prov = tsfixer_ok(tsfixer)
    if prov is None:
        raise RuntimeError(f"{tsfixer} is missing or not the pinned tsfixer {common.TSFIXER_COMMIT}; run the pipeline build step")
    info["tsfixer"] = {"commit": common.TSFIXER_COMMIT, "binary": str(tsfixer)}
    if opts.force or not _fresh(trim, [src, tsfixer]):
        log.info("%s: tsfixer trim -> %s", rec.rec_id, trim)
        dt = run_step(
            [str(tsfixer), "--video", "trim", "--audio", "none", "-w", "-i", str(src), "-o", "{out}"],
            trim,
            logs / f"realdamage-{rec.rec_id}-trim.log",
        )
        info["steps"]["trim"] = {"seconds": round(dt, 1)}
    if not m2vcdata.exists():
        raise RuntimeError(f"{m2vcdata} missing; run the pipeline build step")
    if opts.force or not _fresh(bits, [trim, m2vcdata]):
        log.info("%s: m2vcdata -> %s", rec.rec_id, bits)
        dt = run_step([str(m2vcdata), "-i", str(trim), "-o", "{out}"], bits, logs / f"realdamage-{rec.rec_id}-bits.log")
        info["steps"]["bits"] = {"seconds": round(dt, 1)}
    scores: viz.ScoresSources = None
    frame_weights = opts.frame_weights
    if frame_weights is not None and opts.weights is None:
        raise SystemExit("--frame-weights (model B) needs --weights, the model A of the same fold")
    if opts.skip_model:
        log.info("%s: model step skipped (--skip-model)", rec.rec_id)
    elif opts.weights is None:
        log.warning("%s: no --weights given; model step skipped (reach overlays only)", rec.rec_id)
    elif not m2vcrun.exists():
        log.warning("%s: %s not built yet (training/cmd/m2vcrun); model step skipped", rec.rec_id, m2vcrun)
    else:
        weights = opts.weights.expanduser()
        if opts.force or not _fresh(pred, [trim, m2vcrun, weights]):
            log.info("%s: m2vcrun -> %s", rec.rec_id, pred)
            dt = run_step(
                [str(m2vcrun), "-weights", str(weights), "-i", str(trim), "-o", "{out}"],
                pred,
                logs / f"realdamage-{rec.rec_id}-m2vcrun.log",
            )
            info["steps"]["m2vcrun"] = {"seconds": round(dt, 1), "weights": str(weights)}
        scores = (pred, "visible")
        if frame_weights is not None:
            fw = frame_weights.expanduser()
            if opts.force or not _fresh(pred_b, [trim, m2vcrun, weights, fw]):
                log.info("%s: m2vcrun -frames -> %s", rec.rec_id, pred_b)
                dt = run_step(
                    [str(m2vcrun), "-weights", str(weights), "-frame-weights", str(fw), "-frames", "-", "-i",
                     str(trim), "-o", "{out}"],
                    pred_b,
                    logs / f"realdamage-{rec.rec_id}-m2vcrun-b.log",
                    trim,
                )
                info["steps"]["m2vcrun_b"] = {"seconds": round(dt, 1), "weights": str(weights),
                                              "frame_weights": str(fw)}
            scores = {"A": (pred, "visible"), "B": (pred_b, "visible")}
    if scores is None and pred.exists() and not opts.skip_model:
        log.warning("%s: %s exists from an earlier run but is not used now", rec.rec_id, pred)
    out_root = (opts.out_dir.expanduser() if opts.out_dir else data / "eval" / "realdamage")
    out_root.mkdir(parents=True, exist_ok=True)
    sel_path = out_root / f"select_{rec.rec_id}.json"
    pictures = load_or_select(sel_path, bits, rec.rec_id, opts)
    info["selection"] = str(sel_path)
    if not opts.no_render:
        overlays = render_overlays(scores, opts.model_threshold)
        job = viz.FrameJob(
            rec.rec_id, None, trim, None, bits, None, scores, [p["pts"] for p in pictures],
            {p["pts"]: p["note"] for p in pictures}, rows={p["pts"]: p["picture"] for p in pictures},
        )
        t0 = time.monotonic()
        # A redrawn selection must not mix with old frames.
        for old_png in (out_root / rec.rec_id).glob("*.png"):
            old_png.unlink()
        written = viz.render_frames(job, overlays, out_root / rec.rec_id, width=opts.width)
        info["steps"]["render"] = {"seconds": round(time.monotonic() - t0, 1), "frames": len(written)}
    info["created"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    info["m2vconceal"] = common.git_info(common.REPO)
    old = json.loads((wd / "run.json").read_text()) if (wd / "run.json").exists() else {}
    # Keep the wall times of steps that were fresh this time.
    info["steps"] = {**old.get("steps", {}), **info["steps"]}
    (wd / "run.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


def render_overlays(scores: Any, model_threshold: float | None) -> list[viz.Overlay]:
    """render_overlays returns the overlays of the renders (viz draws at most len(viz.OVERLAY_COLOURS)).

    With models A and B (scores a dict): A, B and reach; model B's overlay
    takes per picture the threshold of the model that produced it (npz meta).
    With model A only: the model, reach and lost; without scores: reach and lost.
    """
    if isinstance(scores, dict):
        return [viz.Overlay("A", model_threshold), viz.Overlay("B", None), viz.Overlay("reach", None)]
    model = [viz.Overlay("model", model_threshold)] if scores else []
    return model + [viz.Overlay("reach", None), viz.Overlay("lost", None)]


def selftest() -> None:
    """selftest checks the selection and the frozen selection file on a synthetic bits.npz."""
    import tempfile

    rng = np.random.default_rng(2)
    n, h, w = 300, 4, 5
    lost = np.zeros((n, h, w), np.uint8)
    reach = np.zeros((n, h, w), np.uint8)
    # GOPs are rows [15 j, 15 j + 15). S saturates in GOPs 1, 7 and 14; the
    # lost MBs decide: GOP 7 has the most, then GOP 14, then GOP 1.
    for a, b in ((15, 30), (105, 120), (210, 225)):
        reach[a:b] = 1
    lost[108, :2] = 1  # GOP 7: the shown picture is 108, not the first with S = 1
    lost[110, 0, :3] = 1
    lost[212, 0, :4] = 1  # GOP 14
    lost[20, 0, 0] = 1  # GOP 1
    # A 2-picture GOP (rows 150-151): the highest mean lost share (0.1), but
    # 4 lost MBs, fewer than GOP 7 (13) and tied with GOP 14 (4, larger S).
    coding_extra = 150
    lost[150:152, 0, :2] = 1
    reach[150:152] = 1
    for i in (50, 60, 70, 250, 260, 270, 280, 290):
        reach[i, 1, 1] = 1
    pts = np.arange(n, dtype=np.int64) * 3003
    displayed = np.ones(n, bool)
    displayed[107] = False
    derived = np.zeros(n, bool)
    derived[250] = True
    pts[260] = pts[261]  # duplicated PTS: neither picture is a candidate
    coding = np.full(n, 3, np.uint8)
    coding[::15] = 1
    coding[coding_extra + 2] = 1
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "bits.npz"
        np.savez(path, pts=pts, decode_index=np.arange(n), displayed=displayed, pts_derived=derived,
                 coding_type=coding, lost=lost, reach=reach)
        got = select_pictures(path, 1, "x", 5, 3)
        again = select_pictures(path, 1, "x", 5, 3)
        assert got == again, "selection is not deterministic"
        ev = [p for p in got if p["kind"] == "event"]
        assert [p["event_rows"] for p in ev] == [[105, 120], [210, 225], [150, 152]], ev
        assert [p["picture"] for p in ev] == [108, 212, 150], ev
        assert not {107, 250, 260, 261} & {p["picture"] for p in got}
        draws = [p for p in got if p["kind"] == "draw"]
        assert len(draws) == 5 and len({p["picture"] for p in got}) == len(got)
        # The selection is written once and reused; a stale row fails; --reselect redraws.
        sel = Path(d) / "select_x.json"
        opts = argparse.Namespace(seed=1, pictures=5, events=3, reselect=False)
        first = load_or_select(sel, path, "x", opts)
        opts.seed = 2
        assert load_or_select(sel, path, "x", opts) == first, "stored selection was redrawn"
        np.savez(path, pts=np.roll(pts, 1), decode_index=np.arange(n), displayed=displayed, pts_derived=derived,
                 coding_type=coding, lost=lost, reach=reach)
        try:
            load_or_select(sel, path, "x", opts)
        except SystemExit:
            pass
        else:
            raise AssertionError("a stale selection was accepted")
        opts.reselect = True
        assert load_or_select(sel, path, "x", opts) != first
        # run_step with frames: the decoded frames of the TS reach the command's stdin, the output is renamed into
        # place; a failing command leaves no partial file.
        from .features import build_tools

        tools = build_tools(Path(d), ("m2vcsynth",))
        ts = Path(d) / "s.ts"
        subprocess.run([str(tools["m2vcsynth"]), "-o", str(ts), "-seed", "2"], check=True, capture_output=True)
        res = Path(d) / "res.txt"
        script = ("import sys; from m2vconceal_train import frames; "
                  "open(sys.argv[1], 'w').write(str(len(list(frames.read_stream(sys.stdin.buffer)))))")
        run_step([sys.executable, "-c", script, "{out}"], res, Path(d) / "log", ts)
        assert int(res.read_text()) == len(list(frames.decoded_frames(ts))) > 0
        fail = ("import sys; from m2vconceal_train import frames; open(sys.argv[1], 'w').write('x'); "
                "sys.stdin.buffer.read(); sys.exit(3)")
        try:
            run_step([sys.executable, "-c", fail, "{out}"], Path(d) / "bad.txt", Path(d) / "log", ts)
        except RuntimeError:
            pass
        else:
            raise AssertionError("a failing command was accepted")
        assert not (Path(d) / "bad.txt").exists() and not (Path(d) / "bad.txt.partial").exists()
    # The overlays fit viz's colours in every configuration (A and B, A only, none).
    for sc, want in (({"A": 1, "B": 2}, ["A", "B", "reach"]), ((Path("p"), "visible"), ["model", "reach", "lost"]),
                     (None, ["reach", "lost"])):
        ovs = render_overlays(sc, None)
        assert [o.name for o in ovs] == want and len(ovs) <= len(viz.OVERLAY_COLOURS), ovs
    print("realdamage selftest: passed")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """parse_args parses the command line."""
    p = argparse.ArgumentParser(description="Trim, analyse and render the real-damage recordings.")
    p.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    p.add_argument("--data", type=Path, default=None, help="data directory (default: common.data_dir())")
    p.add_argument("--recs", nargs="+", default=None, help="rec_ids (default: every registry role 'real' recording)")
    p.add_argument("--weights", type=Path, default=None, help="model weights for m2vcrun (no model step without)")
    p.add_argument("--frame-weights", type=Path, default=None,
                   help="model B weights: also run m2vcrun with the decoded frames (needs --weights of the same fold)")
    p.add_argument("--skip-model", action="store_true", help="do not run m2vcrun")
    p.add_argument("--model-threshold", type=float, default=None,
                   help="model (A) overlay threshold (default: npz meta; model B always takes the npz meta)")
    p.add_argument("--pictures", type=int, default=DEFAULT_PICTURES, help="seeded draw size per recording")
    p.add_argument("--events", type=int, default=DEFAULT_EVENTS, help="largest damage events per recording")
    p.add_argument("--seed", type=int, default=1, help="selection seed")
    p.add_argument("--width", type=int, default=viz.PANEL_WIDTH, help="panel width in pixels")
    p.add_argument("--out-dir", type=Path, default=None, help="output directory (default: DATA/eval/realdamage)")
    p.add_argument("--no-render", action="store_true", help="prepare the data and the selection only")
    p.add_argument("--force", action="store_true", help="rerun every step (the stored selection is kept)")
    p.add_argument("--reselect", action="store_true", help="redraw the picture selection (only before any model result)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """main is the command-line entry point."""
    opts = parse_args(argv)
    if opts.selftest:
        selftest()
        return 0
    data = opts.data.expanduser() if opts.data else common.data_dir()
    common.setup_logging(common.logs_dir(data) / f"realdamage-{time.strftime('%Y%m%d-%H%M%S')}.log")
    recs = [registry.by_id(r) for r in opts.recs] if opts.recs else registry.real_recordings()
    for rec in recs:
        info = process(rec, opts, data)
        log.info("%s: %s", rec.rec_id, json.dumps(info["steps"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
