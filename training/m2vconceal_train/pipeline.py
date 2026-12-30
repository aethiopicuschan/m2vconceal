"""Idempotent orchestration of the stage-2 data pipeline.

Usage::

    python -m m2vconceal_train.pipeline [--only REC_ID ...] [--steps a,b,...]
        [--workers 12] [--keep-damaged] [--dry-run] [--force] [--data DIR]

Steps (run in this order; each one is skipped when its outputs exist and are
newer than its inputs; the bitstream steps also check the archive schema):

- ``build``: DATA/bin/tsfixer (go build from ~/Project/tsfixer at the pinned
  commit) and DATA/bin/m2vcdata (go build of training/cmd/m2vcdata, GOWORK=off,
  with the digest of the Go sources linked in, which m2vcdata writes to the
  meta of its archives as go_sources; rebuilt when a source is newer or the
  digest differs), and DATA/bin/m2vcrun (go build of training/cmd/m2vcrun,
  rebuilt when a source is newer)
- per recording (DATA/work/<rec_id>/):
  ``clean-trim`` (tsfixer trim of the clean recording -> clean_trim.ts),
  ``clean-bits`` (m2vcdata -> clean_trim.npz; any archive schema from 1 on
  is kept, since exclusion and check only read schema-1 columns),
  ``clean-labels`` (labels: clean vs clean_trim -> clean_labels.npz),
  ``exclusion`` (-> exclusion.npz)
- per realisation k (DATA/work/<rec_id>/r<k>/):
  ``inject`` (-> damaged.ts, schedule.json), ``trim`` (-> trim.ts; damaged.ts
  is deleted afterwards unless --keep-damaged), ``labels`` (clean recording
  vs trim -> labels.npz), ``bits`` (m2vcdata -values labels.npz -values-key
  label:8 -> bits.npz of archive schema BITS_SCHEMA and feature schema
  features.SCHEMA: the labels of the realisation are fed back as the values
  of the reference pictures, for the teacher-forced prop_value column of
  recurrent models)
- ``check``: self-checks joining bits and labels (-> check.json next to the
  labels); violations are logged with counts, never raised. MBs with
  d_mean > 0 outside lost|reach are counted by class (see OUTSIDE_CLASSES):
  slices spliced across a video loss of a multiple of 16 packets, which
  leaves no CC gap, made most of them up to tsfixer v0.0.5, whose trim kept
  such slices; v0.0.6 drops them, and the few that remain are logged

Python code is an input of the steps it computes (labels.py and common.py of
the label steps, exclusion.py, inject.py with tsio.py and srcstats.py,
pipeline.py of the check), so editing it makes those outputs stale. Go
source changes rebuild m2vcdata but do not make bits stale: the bitstream
steps are idempotent by the archive schema (extract.Schema, recorded in the
meta of the archive; bump it when the output changes, or use --force), and
bits also by the feature schema. The manifest records the digest of the Go
sources of the tree and of the binary on every run.
tsfixer and m2vcdata must be built with CGO_ENABLED=0; other binaries in
DATA/bin are rebuilt.
- ``decoder-check``: once, compare the pinned decoder options with the
  library defaults on a damaged trim output (stored in the manifest)
- ``pix`` (not run unless selected): per realisation, the pixel features of
  model B: frames.py decodes trim.ts with the pinned decoder and streams the
  frames to ``m2vcdata -i trim.ts -frames - -pix pix.npz`` (pix.npz, one
  row per row of bits.npz; checked against bits.npz, and m2vcdata must have
  read every frame written, before it is renamed into place). It is
  idempotent by the pix.npz meta (PIX_SCHEMA, features.PIXEL_SCHEMA,
  features.SCHEMA_B) and by trim.ts, bits.npz and the frame writer's code.
  Like bits, it is not stale when only the Go sources change: bump
  pixel.Schema (internal/pixel) when the features change, or use --force.
  A realisation whose pix.npz was deleted after ``cache pix`` stored it
  (``--delete-source``) is skipped as "cached" while that cache entry is
  current. At most PIX_WORKERS realisations run at once (each is a
  decoder and an m2vcdata process; ``--pix-bands`` row bands per m2vcdata).
  pix.npz is large (about 3.7 GB per realisation, and as much again in
  temporary files while it is written); delete it once the cache holds it
  (cache.py pix)

DATA/manifest.json records tool versions, seeds, inputs and check results.
Logs go to DATA/logs/ (one file per run, one per subprocess step).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import common, exclusion, features, frames, labels, registry

log = logging.getLogger("m2vconceal_train.pipeline")

# Code inputs: a step is stale when the Python code that computes it is newer
# than its outputs (as Go source changes rebuild m2vcdata and so make bits
# stale). Edit-only changes (comments) therefore also rerun the step.
CODE_LABELS = common.code_files("labels", "common")
CODE_EXCLUSION = common.code_files("exclusion", "common")
CODE_INJECT = common.code_files("inject", "tsio", "srcstats")
CODE_CHECK = common.code_files("pipeline", "common")
CODE_FRAMES = common.code_files("frames", "common")

STEP_BUILD = "build"
CLEAN_STEPS = ("clean-trim", "clean-bits", "clean-labels", "exclusion")
REAL_STEPS = ("inject", "trim", "labels", "bits")
STEP_CHECK = "check"
STEP_DECODER = "decoder-check"
STEP_PIX = "pix"
ALL_STEPS = (STEP_BUILD, *CLEAN_STEPS, *REAL_STEPS, STEP_CHECK, STEP_DECODER, STEP_PIX)
# DEFAULT_STEPS are the steps run without --steps: all but pix, which writes
# about 100 GB and is only needed for model B.
DEFAULT_STEPS = tuple(s for s in ALL_STEPS if s != STEP_PIX)
# PIX_WORKERS is the greatest number of realisations of the pix step at once.
PIX_WORKERS = 5
# PIX_FILE is the output of the pix step in a realisation directory.
PIX_FILE = "pix.npz"

DEFAULT_WORKERS = 12
# DEFAULT_MIN_AGE is how long (seconds) a recording must be unmodified before
# it is used; files still being copied in are skipped.
DEFAULT_MIN_AGE = 300.0
DECODER_CHECK_FRAMES = 3000

# BITS_SCHEMA is the m2vcdata archive schema of the bits step; CLEAN_BITS_SCHEMAS
# are the schemas that clean-bits accepts. VALUES_KEY selects the values that
# bits feeds back: the labels at the threshold t = 8 of the stage-2 study.
BITS_SCHEMA = features.BITS_SCHEMA
CLEAN_BITS_SCHEMAS = tuple(range(1, BITS_SCHEMA + 1))
VALUES_KEY = "label:8"


@dataclass(frozen=True)
class Config:
    """Config holds the options of one pipeline run."""

    # data is the data directory.
    data: Path
    # steps is the set of steps to run.
    steps: frozenset[str]
    # dry_run prints what would run without running or writing anything.
    dry_run: bool = False
    # keep_damaged keeps damaged.ts after trimming.
    keep_damaged: bool = False
    # force reruns the selected steps even when their outputs are fresh.
    force: bool = False
    # realisations is the number of injected realisations per recording.
    realisations: int = registry.REALISATIONS
    # run_log is the log file of this run (None in dry-run mode).
    run_log: Path | None = None
    # pix_bands is the number of row bands m2vcdata computes the pixel features in.
    pix_bands: int = 1

    @property
    def tsfixer(self) -> Path:
        """tsfixer is the trimming tool binary."""
        return common.bin_dir(self.data) / "tsfixer"

    @property
    def m2vcdata(self) -> Path:
        """m2vcdata is the bitstream feature tool binary."""
        return common.bin_dir(self.data) / "m2vcdata"


class StepError(RuntimeError):
    """StepError reports a failed pipeline step."""


@dataclass
class Plan:
    """Plan tracks outputs that a dry run would (re)write, so downstream steps count as stale."""

    # pending holds paths that would be rewritten by an earlier step.
    pending: set[Path] = field(default_factory=set)


def _mtime(p: Path) -> float | None:
    try:
        return p.stat().st_mtime
    except FileNotFoundError:
        return None


def fresh(outputs: list[Path], inputs: list[Path], plan: Plan) -> bool:
    """fresh reports whether every output exists and is newer than every input."""
    if any(p in plan.pending for p in inputs):
        return False
    outs = [_mtime(p) for p in outputs]
    if any(t is None for t in outs):
        return False
    ins = [_mtime(p) for p in inputs]
    if any(t is None for t in ins):
        # A missing input whose output exists (damaged.ts deleted after trim)
        # does not make the output stale.
        ins = [t for t in ins if t is not None]
    return not ins or min(outs) >= max(ins)


def _step_log(cfg: Config, rec_id: str, name: str) -> Path:
    return common.logs_dir(cfg.data) / rec_id / f"{name}.log"


def run_cmd(cfg: Config, cmd: list[str], logfile: Path, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    """run_cmd runs a subprocess, appending its output to logfile; raises StepError on failure."""
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with open(logfile, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}  (cwd={cwd or os.getcwd()})  {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
        f.flush()
        e = dict(os.environ, **(env or {}))
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=e, check=False)
    if r.returncode != 0:
        raise StepError(f"{cmd[0]} exited with {r.returncode}; see {logfile}")


def _partial(p: Path) -> Path:
    """_partial returns the temporary name a step writes before renaming to p."""
    return p.with_name(f"{p.stem}.partial{p.suffix}")


def run_to(cfg: Config, cmd: list[str], logfile: Path, outputs: list[Path], cwd: Path | None = None,
           env: dict[str, str] | None = None) -> None:
    """run_to runs cmd, which writes _partial(o) for every o in outputs, then renames them into place.

    The partial files are removed when the command fails or a rename does not
    happen, so a failed step leaves nothing behind (a damaged.ts is 2-8 GB).
    """
    tmps = [_partial(o) for o in outputs]
    try:
        run_cmd(cfg, cmd, logfile, cwd, env)
        for t, o in zip(tmps, outputs):
            os.replace(t, o)
    finally:
        for t in tmps:
            t.unlink(missing_ok=True)


class Steps:
    """Steps runs the steps of one recording (or realisation) in order."""

    def __init__(self, cfg: Config, rec_id: str, label: str) -> None:
        self.cfg = cfg
        self.rec_id = rec_id
        self.label = label
        self.plan = Plan()
        self.status: dict[str, str] = {}

    def run(self, name: str, outputs: list[Path], inputs: list[Path], action, describe: str,
            current=None) -> bool:
        """run executes action unless the step is deselected or fresh; returns True if it ran (or would).

        current, if given, is called when the outputs are fresh by time and
        must also return True for the step to be skipped (a schema check).
        """
        if name not in self.cfg.steps:
            self.status[name] = "not selected"
            return False
        if not self.cfg.force and fresh(outputs, inputs, self.plan) and (current is None or current()):
            self.status[name] = "fresh"
            return False
        if self.cfg.dry_run:
            log.info("[dry-run] %s %s: %s", self.label, name, describe)
            self.plan.pending.update(outputs)
            self.status[name] = "would run"
            return True
        missing = [p for p in inputs if not p.exists()]
        if missing:
            raise StepError(f"{self.label} {name}: missing inputs {[str(p) for p in missing]}")
        log.info("%s %s: %s", self.label, name, describe)
        t0 = time.monotonic()
        for p in outputs:
            p.parent.mkdir(parents=True, exist_ok=True)
        action()
        self.status[name] = f"ran in {time.monotonic() - t0:.1f} s"
        log.info("%s %s done in %.1f s", self.label, name, time.monotonic() - t0)
        return True


# --- build ------------------------------------------------------------------


def _newest_source(root: Path) -> float:
    """_newest_source returns the newest mtime of Go sources and module files under root."""
    return max((f.stat().st_mtime for f in common.source_files(root, common.GO_SOURCES)), default=0.0)


def go_build_info(binary: Path) -> dict[str, str]:
    """go_build_info returns the build settings embedded in a Go binary (empty if absent)."""
    if not binary.exists():
        return {}
    r = subprocess.run(["go", "version", "-m", str(binary)], capture_output=True, text=True, check=False)
    out: dict[str, str] = {}
    for line in r.stdout.splitlines():
        f = line.split("\t")
        if len(f) >= 3 and f[1] == "build" and "=" in f[2]:
            k, v = f[2].split("=", 1)
            out[k] = v
        elif len(f) >= 4 and f[1] == "mod":
            out["module"] = f"{f[2]} {f[3]}"
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# DIGEST_VAR is the variable of m2vcdata that the linker sets to the digest of
# the Go sources.
DIGEST_VAR = "main.sourceDigest"


def go_sources() -> dict[str, Any]:
    """go_sources returns the digest of the Go sources of the repository (common.source_digest)."""
    return common.source_digest(common.REPO, common.GO_SOURCES)


def parse_version(out: str) -> str | None:
    """parse_version returns the source digest of the output of m2vcdata -version, None if absent or empty."""
    try:
        v = json.loads(out)
    except json.JSONDecodeError:
        return None
    return (v.get("go_sources") or None) if isinstance(v, dict) else None


def binary_digest(binary: Path) -> str | None:
    """binary_digest returns the source digest linked into m2vcdata (go build -trimpath leaves -ldflags out of
    the build info, so the binary prints it with -version); None if absent or the binary cannot tell."""
    if not binary.exists():
        return None
    r = subprocess.run([str(binary), "-version"], capture_output=True, text=True, check=False)
    return parse_version(r.stdout) if r.returncode == 0 else None


def m2vcdata_info(cfg: Config, tree: dict[str, Any]) -> dict[str, Any]:
    """m2vcdata_info describes the m2vcdata binary for the manifest, with the source digests of the tree and the binary."""
    built = go_build_info(cfg.m2vcdata)
    digest = binary_digest(cfg.m2vcdata)
    return {"binary": str(cfg.m2vcdata), "build": built, "cgo_free": cgo_free(built), "go_sources": tree,
            "binary_go_sources": digest, "binary_matches_sources": digest == tree["sha256"]}


def cgo_free(built: dict[str, str]) -> bool:
    """cgo_free reports whether go_build_info shows a build with CGO_ENABLED=0 (the no-CGO rule)."""
    return built.get("CGO_ENABLED") == "0"


def tsfixer_binary_ok(binary: Path) -> dict[str, Any] | None:
    """tsfixer_binary_ok returns provenance of binary if it was built from the pinned commit, else None.

    The binary must be built with CGO_ENABLED=0. A binary built in a clean
    checkout at the pinned commit carries vcs.revision/vcs.modified build
    settings; one built by this pipeline from a git archive export has a
    sidecar <binary>.source.json with its sha256.
    """
    if not binary.exists():
        return None
    built = go_build_info(binary)
    if not cgo_free(built):
        return None
    if built.get("vcs.revision") == common.TSFIXER_COMMIT and built.get("vcs.modified") == "false":
        return {"method": "go build in a clean checkout", "build": built}
    side = binary.with_name(binary.name + ".source.json")
    if side.exists():
        meta = json.loads(side.read_text())
        if meta.get("commit") == common.TSFIXER_COMMIT and meta.get("sha256") == _sha256(binary):
            return {**meta, "build": built}
    return None


def _build_tsfixer(cfg: Config, logfile: Path, env: dict[str, str]) -> None:
    """_build_tsfixer builds tsfixer from a git archive export of the pinned commit.

    Exporting (read-only on the tsfixer repository) makes the build
    independent of uncommitted changes in the checkout.
    """
    cfg.tsfixer.parent.mkdir(parents=True, exist_ok=True)
    src = Path(tempfile.mkdtemp(prefix=".tsfixer-src-", dir=cfg.tsfixer.parent))
    try:
        tar = subprocess.run(["git", "-C", str(common.TSFIXER_SRC), "archive", "--format=tar", common.TSFIXER_COMMIT],
                             capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(src)], input=tar, check=True)
        tmp = _partial(cfg.tsfixer)
        run_to(cfg, ["go", "build", "-trimpath", "-buildvcs=false", "-o", str(tmp), "."], logfile, [cfg.tsfixer],
               src, env)
    finally:
        shutil.rmtree(src, ignore_errors=True)
    side = cfg.tsfixer.with_name(cfg.tsfixer.name + ".source.json")
    side.write_text(json.dumps({"method": "git archive + go build", "commit": common.TSFIXER_COMMIT,
                                "sha256": _sha256(cfg.tsfixer)}, indent=1) + "\n")


def build(cfg: Config) -> dict[str, Any]:
    """build builds tsfixer and m2vcdata into DATA/bin when missing or stale."""
    info: dict[str, Any] = {}
    ts = common.git_info(common.TSFIXER_SRC)
    info["tsfixer"] = {"checkout": ts, "commit": common.TSFIXER_COMMIT, "binary": str(cfg.tsfixer)}
    if ts["commit"] != common.TSFIXER_COMMIT or ts["dirty"]:
        log.warning("tsfixer checkout is at %s (dirty=%s); building from the pinned commit %s instead",
                    ts["describe"], ts["dirty"], common.TSFIXER_COMMIT)
    env = {"GOWORK": "off", "CGO_ENABLED": "0"}
    logfile = common.logs_dir(cfg.data) / "build.log"
    tree = go_sources()
    if STEP_BUILD not in cfg.steps:
        info["tsfixer"]["provenance"] = tsfixer_binary_ok(cfg.tsfixer)
        info["m2vcdata"] = m2vcdata_info(cfg, tree)
        built = info["m2vcdata"]["build"]
        if not info["m2vcdata"]["binary_matches_sources"] and cfg.steps & {"clean-bits", "bits", STEP_PIX}:
            log.warning("%s was not built from the current Go sources; run the build step", cfg.m2vcdata)
        bad = []
        if info["tsfixer"]["provenance"] is None and cfg.steps & {"clean-trim", "trim"}:
            bad.append(f"{cfg.tsfixer} is missing, not the pinned commit or not built with CGO_ENABLED=0")
        if not cgo_free(built) and cfg.steps & {"clean-bits", "bits", STEP_PIX}:
            bad.append(f"{cfg.m2vcdata} is missing or not built with CGO_ENABLED=0")
        for b in bad:
            if not cfg.dry_run:
                raise StepError(f"{b}; run the build step")
            log.warning("[dry-run] %s; the build step is not selected", b)
        return info
    if cfg.force or tsfixer_binary_ok(cfg.tsfixer) is None:
        if cfg.dry_run:
            log.info("[dry-run] build tsfixer %s from git archive -> %s", common.TSFIXER_COMMIT[:7], cfg.tsfixer)
        else:
            _build_tsfixer(cfg, logfile, env)
            log.info("built %s", cfg.tsfixer)
    prov = tsfixer_binary_ok(cfg.tsfixer)
    if prov is None and not cfg.dry_run:
        raise StepError(f"{cfg.tsfixer} is not a build of the pinned commit {common.TSFIXER_COMMIT}")
    info["tsfixer"]["provenance"] = prov
    src = common.TRAINING / "cmd" / "m2vcdata"
    if not src.is_dir():
        if cfg.dry_run or not cfg.steps & {"clean-bits", "bits", STEP_PIX}:
            log.warning("m2vcdata sources not found at %s; not building it", src)
            return info
        raise StepError(f"m2vcdata sources not found at {src}")
    newest = max(_newest_source(common.REPO), 0.0)
    have = _mtime(cfg.m2vcdata)
    cgo_ok = have is not None and cgo_free(go_build_info(cfg.m2vcdata))
    if have is not None and not cgo_ok:
        log.warning("%s was not built with CGO_ENABLED=0; rebuilding it", cfg.m2vcdata)
    same = have is not None and binary_digest(cfg.m2vcdata) == tree["sha256"]
    if cfg.force or have is None or have < newest or not cgo_ok or not same:
        ldflags = f"-X {DIGEST_VAR}={tree['sha256']}"
        if cfg.dry_run:
            log.info("[dry-run] build m2vcdata: go build -ldflags '%s' -o %s ./cmd/m2vcdata (cwd %s)", ldflags,
                     cfg.m2vcdata, common.TRAINING)
        else:
            tmp = _partial(cfg.m2vcdata)
            run_to(cfg, ["go", "build", "-trimpath", "-ldflags", ldflags, "-o", str(tmp), "./cmd/m2vcdata"], logfile,
                   [cfg.m2vcdata], common.TRAINING, env)
            log.info("built %s", cfg.m2vcdata)
    # m2vcrun (used by goval, predvalues and realdamage) is rebuilt alongside
    # m2vcdata, so that a binary older than the sources is never left in DATA/bin.
    m2vcrun = cfg.m2vcdata.with_name("m2vcrun")
    have_run = _mtime(m2vcrun)
    if cfg.force or have_run is None or have_run < newest or not cgo_free(go_build_info(m2vcrun)):
        if cfg.dry_run:
            log.info("[dry-run] build m2vcrun: go build -o %s ./cmd/m2vcrun (cwd %s)", m2vcrun, common.TRAINING)
        else:
            tmp = _partial(m2vcrun)
            run_to(cfg, ["go", "build", "-trimpath", "-o", str(tmp), "./cmd/m2vcrun"], logfile, [m2vcrun],
                   common.TRAINING, env)
            log.info("built %s", m2vcrun)
    info["m2vcdata"] = m2vcdata_info(cfg, tree)
    built = info["m2vcdata"]["build"]
    if built and not cgo_free(built) and not cfg.dry_run:
        raise StepError(f"{cfg.m2vcdata} was not built with CGO_ENABLED=0")
    return info


# --- per-recording chains ------------------------------------------------------


def _trim(cfg: Config, rec_id: str, name: str, src: Path, out: Path) -> None:
    run_to(cfg, [str(cfg.tsfixer), "--video", "trim", "--audio", "none", "-w", "-i", str(src), "-o", str(_partial(out))],
           _step_log(cfg, rec_id, name), [out])


def _bits(cfg: Config, rec_id: str, name: str, src: Path, out: Path, values: Path | None = None) -> None:
    extra = ["-values", str(values), "-values-key", VALUES_KEY] if values else []
    run_to(cfg, [str(cfg.m2vcdata), "-i", str(src), "-o", str(_partial(out)), *extra], _step_log(cfg, rec_id, name), [out])


def bits_current(path: Path, schemas: tuple[int, ...], values_key: str | None,
                 feature_schema: int | None = None) -> bool:
    """bits_current reports whether an m2vcdata archive has one of the schemas and, if given, the values key and feature schema."""
    try:
        meta = features.bits_meta(path)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return False
    if meta.get("schema") not in schemas:
        return False
    if feature_schema is not None and meta.get("feature_schema") != feature_schema:
        return False
    return values_key is None or (meta.get("values") or {}).get("key") == values_key


def clean_chain(cfg: Config, rec_id: str, rec_path: Path) -> dict[str, str]:
    """clean_chain runs clean-trim, clean-bits, clean-labels and exclusion for one recording."""
    w = common.work_dir(rec_id, cfg.data)
    trim, bits, lab, excl = w / "clean_trim.ts", w / "clean_trim.npz", w / "clean_labels.npz", w / "exclusion.npz"
    s = Steps(cfg, rec_id, rec_id)
    s.run("clean-trim", [trim], [rec_path, cfg.tsfixer], lambda: _trim(cfg, rec_id, "clean-trim", rec_path, trim),
          f"tsfixer trim -> {trim}")
    s.run("clean-bits", [bits], [trim], lambda: _bits(cfg, rec_id, "clean-bits", trim, bits),
          f"m2vcdata -> {bits}", lambda: bits_current(bits, CLEAN_BITS_SCHEMAS, None))
    s.run("clean-labels", [lab], [rec_path, trim, *CODE_LABELS], lambda: labels.compute(rec_path, trim, lab),
          f"labels clean vs clean_trim -> {lab}")
    s.run("exclusion", [excl], [rec_path, bits, lab, *CODE_EXCLUSION], lambda: exclusion.compute(rec_path, bits, lab, excl),
          f"exclusion -> {excl}")
    return s.status


def realisation_chain(cfg: Config, rec_id: str, rec_path: Path, k: int) -> dict[str, str]:
    """realisation_chain runs inject, trim, bits and labels for realisation k."""
    r = common.realisation_dir(rec_id, k, cfg.data)
    damaged, schedule, trim = r / "damaged.ts", r / "schedule.json", r / "trim.ts"
    bits, lab = r / "bits.npz", r / "labels.npz"
    label = f"{rec_id}/r{k}"
    s = Steps(cfg, rec_id, label)
    # damaged.ts is deleted after trimming; fresh() ignores a missing input,
    # and Steps.run reports it only when the trim has to be redone.
    trim_inputs = [damaged, schedule, rec_path, cfg.tsfixer]
    trim_stale = cfg.force or not fresh([trim], trim_inputs, s.plan)
    inject_inputs = [rec_path, *CODE_INJECT]
    need_inject = not fresh([schedule], inject_inputs, s.plan) or (
        "trim" in cfg.steps and trim_stale and not fresh([damaged], inject_inputs, s.plan)
    )

    def inject() -> None:
        run_to(cfg, [sys.executable, "-m", "m2vconceal_train.inject", "--input", str(rec_path),
                     "--output", str(_partial(damaged)), "--schedule", str(_partial(schedule)),
                     "--seed", str(registry.seed(rec_id)), "--realisation", str(k)],
               _step_log(cfg, rec_id, f"inject-r{k}"), [damaged, schedule], cwd=common.TRAINING)

    if "inject" in cfg.steps and not (cfg.force or need_inject):
        s.status["inject"] = "fresh"
    else:
        s.run("inject", [damaged, schedule], inject_inputs, inject,
              f"inject seed={registry.seed(rec_id)} realisation={k} -> {damaged}")
    s.run("trim", [trim], trim_inputs, lambda: _trim(cfg, rec_id, f"trim-r{k}", damaged, trim),
          f"tsfixer trim -> {trim}")
    if not cfg.keep_damaged:
        trimmed = damaged.exists() and fresh([trim], [damaged], Plan())
        if cfg.dry_run and (trimmed or trim in s.plan.pending):
            log.info("[dry-run] %s: delete %s after trimming", label, damaged)
        elif not cfg.dry_run and trimmed:
            damaged.unlink()
            log.info("%s: deleted %s", label, damaged)
    s.run("labels", [lab], [rec_path, trim, *CODE_LABELS], lambda: labels.compute(rec_path, trim, lab),
          f"labels clean vs trim -> {lab}")
    s.run("bits", [bits], [trim, lab], lambda: _bits(cfg, rec_id, f"bits-r{k}", trim, bits, lab),
          f"m2vcdata -values {lab.name} -values-key {VALUES_KEY} -> {bits}",
          lambda: bits_current(bits, (BITS_SCHEMA,), VALUES_KEY, features.SCHEMA))
    return s.status


# --- pixel features (model B) -------------------------------------------------------


def pix_current(path: Path) -> bool:
    """pix_current reports whether a pix.npz has the layout, pixel and feature schemas that training expects."""
    try:
        meta = features.bits_meta(path)
        frames.check_pix_meta(meta)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, frames.FramesError):
        return False
    return True


def check_pix_rows(pix: Path, bits: Path) -> dict[str, Any]:
    """check_pix_rows raises StepError unless pix.npz has the rows of bits.npz (pts and decode_index); returns counts."""
    with zipfile.ZipFile(pix) as zp, zipfile.ZipFile(bits) as zb:
        def load(z: zipfile.ZipFile, name: str) -> np.ndarray:
            with z.open(f"{name}.npy") as f:
                return np.lib.format.read_array(f)

        same = all(np.array_equal(load(zp, c), load(zb, c)) for c in ("pts", "decode_index"))
        ok, has = load(zp, "b_ok").astype(bool), load(zp, "has_frame").astype(bool)
        displayed = load(zb, "displayed").astype(bool)
    if not same:
        raise StepError(f"{pix}: its pictures differ from those of {bits}")
    return {"pictures": int(ok.size), "b_ok": int(ok.sum()), "with_frame": int(has.sum()),
            "displayed": int(displayed.sum()), "displayed_without_frame": int((displayed & ~has).sum())}


def check_pix_frames(pix: Path, st: frames.WriteStats) -> None:
    """check_pix_frames raises StepError unless m2vcdata read every frame that was written to it."""
    if st.closed_early:
        raise StepError(f"{pix}: m2vcdata closed its input after {st.frames} frames")
    read = ((features.bits_meta(pix).get("counts") or {}).get("frames") or {}).get("read")
    if read != st.frames:
        raise StepError(f"{pix}: m2vcdata read {read} frames, {st.frames} were written")


def _pix(cfg: Config, rec_id: str, k: int, trim: Path, out: Path, bits: Path) -> None:
    """_pix decodes trim.ts into m2vcdata -frames, checks that every frame was read and that the rows are those of
    bits.npz, and renames pix.npz into place."""
    tmp = _partial(out)
    logfile = _step_log(cfg, rec_id, f"pix-r{k}")
    logfile.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(cfg.m2vcdata), "-i", str(trim), "-frames", "-", "-pix", str(tmp), "-bands", str(cfg.pix_bands)]
    try:
        with open(logfile, "a") as f:
            f.write(f"\n$ {frames.__name__} {trim} | {' '.join(cmd)}  {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
            f.flush()
            try:
                st = frames.pipe_frames(trim, cmd, stdout=f, stderr=subprocess.STDOUT)
            except frames.FramesError as e:
                raise StepError(f"{e}; see {logfile}") from e
            f.write(f"frames: {json.dumps(asdict(st))}\n")
            check_pix_frames(tmp, st)
            f.write(f"rows of bits.npz: {json.dumps(check_pix_rows(tmp, bits))}\n")
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def pix_chain(cfg: Config, rec_id: str, k: int) -> dict[str, str]:
    """pix_chain runs the pix step of realisation k, unless its pix.npz was deleted after the cache stored it."""
    r = common.realisation_dir(rec_id, k, cfg.data)
    trim, bits, out = r / "trim.ts", r / "bits.npz", r / PIX_FILE
    s = Steps(cfg, rec_id, f"{rec_id}/r{k}")
    if STEP_PIX in cfg.steps and not cfg.force and not out.exists():
        from . import cache

        if cache.pix_stale_reason(rec_id, k, cfg.data) is None:
            s.status[STEP_PIX] = "cached"
            return s.status
    s.run(STEP_PIX, [out], [trim, bits, *CODE_FRAMES], lambda: _pix(cfg, rec_id, k, trim, out, bits),
          f"{frames.__name__} {trim.name} | m2vcdata -frames - -pix {out.name} -bands {cfg.pix_bands}",
          lambda: pix_current(out))
    return s.status


# --- self-checks ---------------------------------------------------------------


def _picture_any(path: Path, name: str) -> np.ndarray:
    """_picture_any returns, per picture, whether any MB of an [N,H,W] member is non-zero."""
    out = []
    for _, rows in common.iter_npz_rows(path, name):
        out.append(rows.reshape(rows.shape[0], -1).any(axis=1))
    return np.concatenate(out) if out else np.zeros(0, bool)


@dataclass
class _Coverage:
    """_Coverage is the part of a bits.npz picture the MB-level self-check needs (packed to bound memory)."""

    # covered is np.packbits of lost | reach, row-major over the MB grid.
    covered: np.ndarray
    # above_lost marks MB rows directly above a row with a lost MB (all False
    # for a picture without lost rows).
    above_lost: np.ndarray


def _coverage(bits: Path, wanted: set[int], has_loss: np.ndarray) -> tuple[dict[int, _Coverage], tuple[int, int]]:
    """_coverage streams lost and reach of bits.npz and keeps the packed coverage of the wanted pictures."""
    out: dict[int, _Coverage] = {}
    shape = (0, 0)
    for (start, lost), (start2, reach) in zip(common.iter_npz_rows(bits, "lost"), common.iter_npz_rows(bits, "reach")):
        if start != start2 or lost.shape != reach.shape:
            raise ValueError(f"{bits}: lost and reach do not line up")
        shape = lost.shape[1:]
        for r in range(lost.shape[0]):
            i = start + r
            if i not in wanted:
                continue
            lo = lost[r] != 0
            row_lost = lo.any(axis=1) if has_loss[i] else np.zeros(shape[0], bool)
            out[i] = _Coverage(np.packbits(lo | (reach[r] != 0)), np.append(row_lost[1:], False))
    return out, shape


# OUTSIDE_CLASSES name the classes of d_mean > 0 MBs outside lost | reach.
# "above_lost": the MB row directly above a row with lost MBs in a picture
# with its own loss. A video loss of a multiple of 16 packets leaves no CC
# gap; the tail of one slice is then joined to the tail of a later one, the
# joined slice can still parse to the row end, and m2vcdata marks it intact,
# but it decodes to garbage. tsfixer trim kept such slices up to v0.0.5;
# v0.0.6 tells them by what follows them and drops them. "own_other": other
# rows of a picture with its own loss. "no_own_loss": pictures without lost
# rows, typically referencing such garbage (reach cannot follow damage it
# never saw). The classes are by position only; propagated damage that lands
# in a picture with its own loss is counted there.
OUTSIDE_CLASSES = ("above_lost", "own_other", "no_own_loss")


def _outside_reach(lab: Path, joined: list[tuple[int, int]], cov: dict[int, _Coverage], shape: tuple[int, int],
                   has_loss: np.ndarray) -> dict[str, int]:
    """_outside_reach streams d_mean of labels.npz and counts d_mean > 0 MBs outside lost | reach by class."""
    by_label = {j: i for i, j in joined}
    c = {f"mb_outside_reach_{k}": 0 for k in OUTSIDE_CLASSES} | {f"pictures_outside_reach_{k}": 0 for k in OUTSIDE_CLASSES}
    mbs = pics = 0
    n = shape[0] * shape[1]
    for start, rows in common.iter_npz_rows(lab, "d_mean"):
        for r in range(rows.shape[0]):
            i = by_label.get(start + r)
            if i is None:
                continue
            if rows.shape[1:] != shape:
                raise ValueError(f"{lab}: MB grid {rows.shape[1:]} differs from bits {shape}")
            cv = cov.pop(i)
            covered = np.unpackbits(cv.covered, count=n).reshape(shape).astype(bool)
            outside = (rows[r] > 0) & ~covered
            total = int(np.count_nonzero(outside))
            if not total:
                continue
            mbs += total
            pics += 1
            if has_loss[i]:
                above = int(np.count_nonzero(outside[cv.above_lost]))
                parts = {"above_lost": above, "own_other": total - above}
            else:
                parts = {"no_own_loss": total}
            for k, v in parts.items():
                c[f"mb_outside_reach_{k}"] += v
                c[f"pictures_outside_reach_{k}"] += v > 0
    return {"mb_nonzero_outside_reach": mbs, "pictures_nonzero_outside_reach": pics, **c}


def self_check(bits: Path, lab: Path, excl: Path | None) -> dict[str, Any]:
    """self_check tests the decoder model against the labels.

    - every displayed picture with lost rows must be is_corrupt in the decode
    - a picture with no lost rows and an all-zero reach map must have d_mean
      exactly 0 (outside excluded pictures)
    - per MB: d_mean > 0 outside lost | reach, split by OUTSIDE_CLASSES. These
      MBs are not a decoder-model error: they come from damage the bitstream
      side cannot see, such as slices spliced across a video loss the CC
      counter cannot see (a multiple of 16 packets; tsfixer trim drops those
      from v0.0.6 on), plus their propagation
    Violations are counted and returned; nothing is raised. The per-MB maps
    are streamed; memory is about 0.8 KB per labelled picture.
    """
    b = np.load(bits)
    lz = np.load(lab)
    bp, displayed, lost_rows = b["pts"], b["displayed"].astype(bool), b["lost_rows"]
    lp, corrupt, nonzero = lz["pts"], lz["is_corrupt"], lz["mb_nonzero"]
    excluded = set(int(p) for p in np.load(excl)["excluded_pts"]) if excl is not None and excl.exists() else set()
    lindex = {int(p): i for i, p in enumerate(lp)}
    reach_any = _picture_any(bits, "reach")
    out: dict[str, Any] = {"bits_pictures": int(len(bp)), "label_pictures": int(len(lp)), "excluded": len(excluded)}
    joined = []
    c = dict.fromkeys(("joined", "joined_derived", "displayed_unlabelled", "undisplayed_labelled", "lost_not_corrupt",
                       "lost_not_corrupt_excluded", "corrupt_without_lost", "nonzero_without_reach",
                       "nonzero_without_reach_excluded"), 0)
    derived = b["pts_derived"].astype(bool)
    for i, p in enumerate(bp):
        j = lindex.get(int(p))
        ex = int(p) in excluded
        if j is None:
            if displayed[i] and not ex:
                c["displayed_unlabelled"] += 1
            continue
        c["joined"] += 1
        c["joined_derived"] += int(derived[i])
        if not displayed[i]:
            c["undisplayed_labelled"] += 1
        if lost_rows[i] > 0 and displayed[i] and not corrupt[j]:
            c["lost_not_corrupt_excluded" if ex else "lost_not_corrupt"] += 1
        if corrupt[j] and lost_rows[i] == 0 and not ex:
            c["corrupt_without_lost"] += 1
        if lost_rows[i] == 0 and not reach_any[i] and nonzero[j] > 0:
            c["nonzero_without_reach_excluded" if ex else "nonzero_without_reach"] += 1
        if nonzero[j] > 0 and not ex:
            joined.append((i, j))
    out.update(c)
    # MB level, for non-excluded pictures with a nonzero label.
    has_loss = np.asarray(lost_rows) > 0
    cov, shape = _coverage(bits, {i for i, _ in joined}, has_loss)
    out.update(_outside_reach(lab, joined, cov, shape, has_loss))
    out["unlabelled_pts_in_bits"] = int(len(bp)) - c["joined"]
    out["vanished"] = int(len(lz["vanished_pts"]))
    out["unmatched"] = int(len(lz["unmatched_pts"]))
    return out


def check_one(cfg: Config, rec_id: str, k: int | None) -> dict[str, Any] | None:
    """check_one runs the self-check of the clean chain (k=None) or of realisation k."""
    w = common.work_dir(rec_id, cfg.data)
    if k is None:
        bits, lab, out = w / "clean_trim.npz", w / "clean_labels.npz", w / "check.json"
    else:
        r = common.realisation_dir(rec_id, k, cfg.data)
        bits, lab, out = r / "bits.npz", r / "labels.npz", r / "check.json"
    excl = w / "exclusion.npz"
    label = rec_id if k is None else f"{rec_id}/r{k}"
    s = Steps(cfg, rec_id, label)
    result: dict[str, Any] = {}

    def run() -> None:
        result.update(self_check(bits, lab, excl))
        tmp = _partial(out)
        tmp.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, out)

    s.run(STEP_CHECK, [out], [bits, lab, excl, *CODE_CHECK], run, f"self-check -> {out}")
    if not result and out.exists():
        result = json.loads(out.read_text())
    bad = {key: result.get(key, 0) for key in ("lost_not_corrupt", "nonzero_without_reach", "displayed_unlabelled",
                                                "unmatched")}
    if any(bad.values()):
        log.warning("%s self-check violations: %s", label, bad)
    elif result:
        log.info("%s self-check clean (%d joined pictures)", label, result.get("joined", 0))
    if result.get("mb_nonzero_outside_reach"):
        # Not a decoder-model violation: damage the bitstream side cannot see
        # (such as slices spliced across a CC-invisible 16-packet loss).
        log.warning("%s: %d MBs in %d pictures have d_mean > 0 outside lost|reach (%s)", label,
                    result["mb_nonzero_outside_reach"], result.get("pictures_nonzero_outside_reach", 0),
                    ", ".join(f"{k} {result.get('mb_outside_reach_' + k, 0)}" for k in OUTSIDE_CLASSES))
    return result or None


# --- workers -----------------------------------------------------------------------


def _init_worker(run_log: Path | None) -> None:
    common.setup_logging(run_log)


def _task(cfg: Config, kind: str, rec_id: str, rec_path: Path, k: int | None) -> dict[str, Any]:
    """_task runs one chain in a worker and returns its status (never raises)."""
    res: dict[str, Any] = {"kind": kind, "rec_id": rec_id, "k": k}
    try:
        if kind == "clean":
            res["status"] = clean_chain(cfg, rec_id, rec_path)
        elif kind == "real":
            res["status"] = realisation_chain(cfg, rec_id, rec_path, k)
        elif kind == "check":
            res["check"] = check_one(cfg, rec_id, k)
        elif kind == "pix":
            res["status"] = pix_chain(cfg, rec_id, k)
    except Exception as e:  # noqa: BLE001 - reported to the main process
        log.exception("%s %s r%s failed", kind, rec_id, k)
        res["error"] = f"{type(e).__name__}: {e}"
    return res


def _run_tasks(cfg: Config, tasks: list[tuple], workers: int) -> list[dict[str, Any]]:
    if workers <= 1 or cfg.dry_run or len(tasks) <= 1:
        return [_task(cfg, *t) for t in tasks]
    out = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(cfg.run_log,)) as ex:
        futs = [ex.submit(_task, cfg, *t) for t in tasks]
        for f in as_completed(futs):
            out.append(f.result())
    return out


# --- manifest -----------------------------------------------------------------------


def _load_manifest(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def _write_manifest(path: Path, m: dict[str, Any]) -> None:
    tmp = _partial(path)
    tmp.write_text(json.dumps(m, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def decoder_check(cfg: Config, recs: list[tuple[str, Path]], manifest: dict[str, Any], frames: int) -> dict[str, Any] | None:
    """decoder_check runs common.verify_decoder_options once on a damaged trim output."""
    prev = manifest.get("decoder_check")
    if not cfg.force and prev and prev.get("decoder") == common.decoder_metadata() and prev.get("equal"):
        return prev
    candidates = [common.realisation_dir(r, 0, cfg.data) / "trim.ts" for r, _ in recs]
    candidates += [common.work_dir(r, cfg.data) / "clean_trim.ts" for r, _ in recs]
    sample = next((p for p in candidates if p.exists()), None)
    if cfg.dry_run:
        log.info("[dry-run] decoder-check on %s (%d frames)", sample or candidates[:1], frames)
        return prev
    if sample is None:
        log.warning("decoder-check: no trim output available yet")
        return prev
    r = common.verify_decoder_options(sample, frames)
    r["sample"] = str(sample)
    if not r["equal"]:
        log.error("decoder-check FAILED: pinned options differ from defaults on %d frames", r["differing_frames_default"])
    elif r["corrupt_frames"] == 0:
        log.warning("decoder-check: the sample had no corrupt frames, the comparison is weak")
    else:
        log.info("decoder-check ok: %d frames, %d corrupt, ec=0 changes %d", r["frames"], r["corrupt_frames"],
                 r["differing_frames_ec0"])
    return r


def selftest() -> None:
    """selftest checks self_check, run_to and cgo_free on synthetic inputs (no recordings)."""
    t = 3003
    h, w = 4, 3
    n = 4
    lost = np.zeros((n, h, w), np.uint8)
    reach = np.zeros((n, h, w), np.uint8)
    lost[0, 2] = 1  # picture 0 (I) loses row 2
    reach[0, 2] = 1
    reach[1, 0] = 1  # picture 1 propagates into row 0
    d = np.zeros((n, h, w), np.float16)
    d[0, 2] = 9  # covered (lost)
    d[0, 1, 1:] = 5  # row above the lost row: above_lost = 2
    d[0, 0, 0] = 1  # own_other = 1
    d[1, 0] = 3  # covered (reach)
    d[1, 3, 0] = 2  # no_own_loss = 1
    d[3, 1, 1] = 4  # picture 3 is excluded: not counted per MB
    bpts = np.arange(n, dtype=np.int64) * t
    order = np.array([1, 0, 2, 3])  # labels in pairing order, not decode order
    with tempfile.TemporaryDirectory() as tmp:
        bits, lab, excl = Path(tmp) / "bits.npz", Path(tmp) / "labels.npz", Path(tmp) / "exclusion.npz"
        np.savez_compressed(bits, pts=bpts, displayed=np.ones(n, bool), lost_rows=np.array([1, 0, 0, 0], np.int16),
                            pts_derived=np.zeros(n, bool), lost=lost, reach=reach)
        np.savez_compressed(lab, pts=bpts[order], is_corrupt=np.array([True, False, False, False])[order],
                            mb_nonzero=np.count_nonzero(d.reshape(n, -1), axis=1)[order].astype(np.int32),
                            d_mean=d[order], vanished_pts=np.zeros(0, np.int64), unmatched_pts=np.zeros(0, np.int64))
        np.savez_compressed(excl, excluded_pts=np.array([3 * t], np.int64))
        r = self_check(bits, lab, excl)
        want = {"joined": 4, "lost_not_corrupt": 0, "corrupt_without_lost": 0, "nonzero_without_reach": 0,
                "nonzero_without_reach_excluded": 1, "mb_nonzero_outside_reach": 4, "pictures_nonzero_outside_reach": 2,
                "mb_outside_reach_above_lost": 2, "mb_outside_reach_own_other": 1, "mb_outside_reach_no_own_loss": 1,
                "pictures_outside_reach_above_lost": 1, "pictures_outside_reach_own_other": 1,
                "pictures_outside_reach_no_own_loss": 1}
        got = {k: r[k] for k in want}
        assert got == want, got
        cfg = Config(data=Path(tmp), steps=frozenset())
        out = Path(tmp) / "x.ts"
        script = "import sys; open(sys.argv[1], 'w').write('partial'); sys.exit(sys.argv[2] == 'fail')"
        try:
            run_to(cfg, [sys.executable, "-c", script, str(_partial(out)), "fail"], Path(tmp) / "x.log", [out])
            raise AssertionError("run_to did not raise")
        except StepError:
            pass
        assert not _partial(out).exists() and not out.exists(), "partial output left after a failure"
        run_to(cfg, [sys.executable, "-c", script, str(_partial(out)), "ok"], Path(tmp) / "x.log", [out])
        assert out.read_text() == "partial" and not _partial(out).exists()
    assert cgo_free({"CGO_ENABLED": "0"}) and not cgo_free({"CGO_ENABLED": "1"}) and not cgo_free({})
    with tempfile.TemporaryDirectory() as tmp:
        fs = features.SCHEMA
        cases = [({"schema": 3, "feature_schema": fs, "values": {"key": VALUES_KEY}}, (3,), VALUES_KEY, fs, True),
                 ({"schema": 3, "feature_schema": fs + 1, "values": {"key": VALUES_KEY}}, (3,), VALUES_KEY, fs, False),
                 ({"schema": 3, "values": {"key": VALUES_KEY}}, (3,), VALUES_KEY, fs, False),
                 ({"schema": 2, "feature_schema": fs, "values": {"key": VALUES_KEY}}, (3,), VALUES_KEY, fs, False),
                 ({"schema": 3, "feature_schema": fs}, (3,), VALUES_KEY, fs, False),
                 ({"schema": 1}, (3,), None, None, False),
                 ({"schema": 1}, CLEAN_BITS_SCHEMAS, None, None, True),
                 ({"schema": 2}, CLEAN_BITS_SCHEMAS, None, None, True)]
        for i, (meta, schemas, key, fschema, want) in enumerate(cases):
            path = Path(tmp) / f"bits{i}.npz"
            np.savez_compressed(path, meta=common.meta_array(meta))
            assert bits_current(path, schemas, key, fschema) == want, (meta, schemas, key, fschema)
        assert not bits_current(Path(tmp) / "none.npz", (2,), None)
    selftest_pix()
    assert parse_version('{"tool": "m2vcdata", "go_sources": "0123abcd"}') == "0123abcd"
    assert parse_version('{"go_sources": ""}') is None and parse_version("usage") is None
    assert parse_version("[]") is None and binary_digest(Path("/nonexistent/m2vcdata")) is None
    print("pipeline selftest: 6 checks passed")


def selftest_pix() -> None:
    """selftest_pix checks the pix step's schema test, row check and dry run on synthetic files."""
    good = {"pix_schema": features.PIX_SCHEMA, "pixel_schema": features.PIXEL_SCHEMA,
            "feature_schema_b": features.SCHEMA_B, "channels": list(features.PIX_CHANNEL_NAMES),
            "scalars": list(features.PIX_SCALAR_NAMES)}
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for i, (change, want) in enumerate((({}, True), ({"pix_schema": 2}, False), ({"pixel_schema": 0}, False),
                                            ({"feature_schema_b": 1}, False), ({"channels": ["b_max"]}, False))):
            path = d / f"pix{i}.npz"
            np.savez(path, meta=common.meta_array({**good, **change}))
            assert pix_current(path) == want, change
        assert not pix_current(d / "none.npz")
        pts = np.array([5, 9, 9, 12], np.int64)
        dec = np.arange(4, dtype=np.int32)
        bits, pix = d / "bits.npz", d / "pix.npz"
        np.savez(bits, pts=pts, decode_index=dec, displayed=np.array([1, 1, 0, 1], bool))
        np.savez(pix, pts=pts, decode_index=dec, b_ok=np.array([1, 0, 0, 0], bool),
                 has_frame=np.array([1, 1, 0, 0], bool))
        assert check_pix_rows(pix, bits) == {"pictures": 4, "b_ok": 1, "with_frame": 2, "displayed": 3,
                                             "displayed_without_frame": 1}
        np.savez(pix, pts=pts, decode_index=dec + 1, b_ok=np.zeros(4, bool), has_frame=np.zeros(4, bool))
        try:
            check_pix_rows(pix, bits)
        except StepError:
            pass
        else:
            raise AssertionError("pix.npz of other pictures accepted")
        # Dry run: stale without pix.npz, fresh with a current one newer than trim.ts.
        # Every frame written must have been read.
        st = frames.WriteStats(frames=7)
        np.savez(pix, meta=common.meta_array({"counts": {"frames": {"read": 7}}}))
        check_pix_frames(pix, st)
        for bad_stats, bad_meta in ((frames.WriteStats(frames=8), {"counts": {"frames": {"read": 7}}}),
                                    (frames.WriteStats(frames=7, closed_early=True), {"counts": {"frames": {"read": 7}}}),
                                    (st, {})):
            np.savez(pix, meta=common.meta_array(bad_meta))
            try:
                check_pix_frames(pix, bad_stats)
            except StepError:
                continue
            raise AssertionError(f"frames not all read accepted: {bad_stats}, {bad_meta}")
        # Dry run: stale without pix.npz, fresh with a current one newer than trim.ts and bits.npz.
        rd = common.realisation_dir("synthetic", 0, d)
        rd.mkdir(parents=True)
        (rd / "trim.ts").write_bytes(b"")
        os.utime(rd / "trim.ts", (1, 1))
        cfg = Config(data=d, steps=frozenset({STEP_PIX}), dry_run=True)
        assert pix_chain(cfg, "synthetic", 0) == {STEP_PIX: "would run"}
        np.savez(rd / PIX_FILE, meta=common.meta_array(good))
        assert pix_chain(cfg, "synthetic", 0) == {STEP_PIX: "fresh"}
        # A newer bits.npz makes it stale.
        np.savez(rd / "bits.npz", pts=pts)
        os.utime(rd / "bits.npz", (4 * 10**9, 4 * 10**9))
        assert pix_chain(cfg, "synthetic", 0) == {STEP_PIX: "would run"}
        os.utime(rd / "bits.npz", (1, 1))
        assert pix_chain(cfg, "synthetic", 0) == {STEP_PIX: "fresh"}
        np.savez(rd / PIX_FILE, meta=common.meta_array({**good, "pix_schema": 0}))
        assert pix_chain(cfg, "synthetic", 0) == {STEP_PIX: "would run"}
        assert pix_chain(Config(data=d, steps=frozenset()), "synthetic", 0) == {STEP_PIX: "not selected"}
    # A pix.npz deleted after the cache stored it is not recomputed while the cache entry is current.
    from . import cache

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        cache.write_synthetic(d, "synthetic", 0, n=12)
        cache.build_one("synthetic", 0, d, budget_gb=1, reserve_gb=0)
        rd = common.realisation_dir("synthetic", 0, d)
        with np.load(rd / "bits.npz") as z:
            cols = {key: z[key] for key in z.files}
        cache.write_synthetic_pix(d, "synthetic", 0, cols)
        cfg = Config(data=d, steps=frozenset({STEP_PIX}), dry_run=True)
        assert pix_chain(cfg, "synthetic", 0) != {STEP_PIX: "cached"}
        cache.add_pix("synthetic", 0, d, budget_gb=1, reserve_gb=0, delete_source=True)
        assert not (rd / PIX_FILE).exists()
        assert pix_chain(cfg, "synthetic", 0) == {STEP_PIX: "cached"}
        assert pix_chain(Config(data=d, steps=frozenset({STEP_PIX}), dry_run=True, force=True), "synthetic", 0) == {
            STEP_PIX: "would run"}
    assert STEP_PIX in ALL_STEPS and STEP_PIX not in DEFAULT_STEPS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the m2vconceal stage-2 data pipeline (idempotent).")
    parser.add_argument("--data", type=Path, default=None, help="data directory (default $M2VCONCEAL_DATA or ~/tmp/m2vconceal-data)")
    parser.add_argument("--only", action="append", default=[], help="rec_id to process (repeatable or comma-separated)")
    parser.add_argument("--steps", default=",".join(DEFAULT_STEPS),
                        help=f"comma-separated subset of {','.join(ALL_STEPS)} (default: all but {STEP_PIX})")
    parser.add_argument("--roles", default=",".join(registry.TRAINING_ROLES), help="recording roles to process")
    parser.add_argument("--realisations", type=int, default=registry.REALISATIONS, help="realisations per recording")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="worker processes (default %(default)s)")
    parser.add_argument("--pix-bands", type=int, default=1, help="row bands of m2vcdata in the pix step (default 1)")
    parser.add_argument("--keep-damaged", action="store_true", help="keep damaged.ts after trimming")
    parser.add_argument("--dry-run", action="store_true", help="show what would run; write nothing")
    parser.add_argument("--force", action="store_true", help="rerun the selected steps even if outputs are fresh")
    parser.add_argument("--min-age", type=float, default=DEFAULT_MIN_AGE, help="skip recordings modified within this many seconds")
    parser.add_argument("--decoder-check-frames", type=int, default=DECODER_CHECK_FRAMES, help="frames for decoder-check")
    parser.add_argument("--selftest", action="store_true", help="run the synthetic checks and exit")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0

    data = (args.data or common.data_dir()).expanduser().resolve()
    steps = frozenset(s.strip() for s in args.steps.split(",") if s.strip())
    unknown = steps - set(ALL_STEPS)
    if unknown:
        parser.error(f"unknown steps {sorted(unknown)}")
    if args.realisations < 0:
        parser.error("--realisations must be >= 0")
    if args.pix_bands < 1:
        parser.error("--pix-bands must be >= 1")
    run_log = None
    if not args.dry_run:
        run_log = common.logs_dir(data) / f"pipeline-{time.strftime('%Y%m%d-%H%M%S')}.log"
    common.setup_logging(run_log)
    cfg = Config(data=data, steps=steps, dry_run=args.dry_run, keep_damaged=args.keep_damaged, force=args.force,
                 realisations=args.realisations, run_log=run_log, pix_bands=args.pix_bands)
    log.info("data %s, steps %s%s", data, ",".join(s for s in ALL_STEPS if s in steps), " (dry run)" if cfg.dry_run else "")
    common.check_versions()

    only = {x.strip() for v in args.only for x in v.split(",") if x.strip()}
    roles = {x.strip() for x in args.roles.split(",") if x.strip()}
    for o in only:
        registry.by_id(o)  # raises on unknown rec_id
    recs: list[tuple[str, Path]] = []
    now = time.time()
    for r in registry.recordings():
        if r.role not in roles or (only and r.rec_id not in only):
            continue
        p = r.path(data)
        if p is None:
            log.warning("%s: recording not present under %s, skipped", r.rec_id, data / r.location)
            continue
        age = now - p.stat().st_mtime
        if age < args.min_age:
            log.warning("%s: modified %.0f s ago (still being copied?), skipped", r.rec_id, age)
            continue
        recs.append((r.rec_id, p))
    log.info("recordings: %s", " ".join(r for r, _ in recs) or "(none)")

    manifest_path = data / "manifest.json"
    manifest = _load_manifest(manifest_path)
    errors: list[str] = []
    try:
        manifest["tools"] = build(cfg)
    except StepError as e:
        log.error("build: %s", e)
        return 1

    tasks: list[tuple] = []
    for rec_id, p in recs:
        tasks.append(("clean", rec_id, p, None))
        for k in range(cfg.realisations):
            tasks.append(("real", rec_id, p, k))
    results = _run_tasks(cfg, tasks, args.workers)
    if STEP_CHECK in steps:
        checks = [("check", rec_id, p, k) for rec_id, p in recs for k in (None, *range(cfg.realisations))]
        results += _run_tasks(cfg, checks, args.workers)
    if STEP_PIX in steps:
        pix = [("pix", rec_id, p, k) for rec_id, p in recs for k in range(cfg.realisations)]
        results += _run_tasks(cfg, pix, min(args.workers, PIX_WORKERS))
    for res in results:
        if "error" in res:
            errors.append(f"{res['kind']} {res['rec_id']} r{res['k']}: {res['error']}")

    if STEP_DECODER in steps:
        manifest["decoder_check"] = decoder_check(cfg, recs, manifest, args.decoder_check_frames)
        if manifest["decoder_check"] and not manifest["decoder_check"].get("equal"):
            errors.append("decoder-check: pinned options differ from the library defaults")

    if cfg.dry_run:
        for res in results:
            log.info("[dry-run] %s %s r%s: %s", res["kind"], res["rec_id"], res["k"], res.get("status") or res.get("error"))
        return 1 if errors else 0

    manifest["provenance"] = common.provenance()
    manifest["data"] = str(data)
    recm = manifest.setdefault("recordings", {})
    for rec_id, p in recs:
        r = registry.by_id(rec_id)
        e = recm.setdefault(rec_id, {})
        e.update({"file": common.file_info(p), "series": r.series, "network": r.network, "role": r.role,
                  "seed": registry.seed(rec_id), "realisations": list(range(cfg.realisations))})
    for res in results:
        e = recm.setdefault(res["rec_id"], {})
        key = "clean" if res["k"] is None else f"r{res['k']}"
        if res["kind"] in ("clean", "real", "pix"):
            # Keep the record of the last real run of a step when it is now fresh.
            prev = e.setdefault("steps", {}).get(key) or {}
            status = dict(prev.get("status") or {})
            ran = {n: v for n, v in (res.get("status") or {}).items() if v not in ("fresh", "not selected")}
            for n, v in (res.get("status") or {}).items():
                status.setdefault(n, v)
            stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
            status.update({n: f"{v} at {stamp}" for n, v in ran.items()})
            e["steps"][key] = {"status": status, "error": res.get("error")}
        elif res.get("check") is not None:
            e.setdefault("checks", {})[key] = res["check"]
    _write_manifest(manifest_path, manifest)
    for err in errors:
        log.error("%s", err)
    log.info("done: %d tasks, %d errors; manifest %s", len(results), len(errors), manifest_path)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
