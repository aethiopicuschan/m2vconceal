# Training tools

This directory holds the tools that build training and evaluation data for M2V Conceal, evaluate the baselines and (later) train the models.

> [!IMPORTANT]
> Broadcast recordings are copyrighted. Recordings and everything derived from them (decoded frames, crops, features, labels, statistics, plots) stay in the data directory outside the repository. Never commit them, never attach them to issues or pull requests, and never upload them anywhere. Tests use synthetic bitstreams generated in the test code only. The one exception is a few aggregate loss-pattern parameters in `m2vconceal_train/inject.py` (burst periods and lengths, packet-loss rates), which describe reception quality, not content.

## Layout

- `go.mod`: a separate Go module, `github.com/aethiopicuschan/m2vconceal/training`. It uses the root module through `replace ../` and tsfixer's public `pkg/ts`. The requirement is tsfixer v0.0.4; `pkg/ts` is the same in v0.0.6, whose `trim` builds the data (see below).
- `cmd/m2vcdata`: reads a TS file and writes the per-picture and per-macroblock bitstream data, the reference tracking results and the baselines as `.npz`.
- `cmd/m2vcfeat`: writes the features of model A (the Go package `internal/feature`) for chosen pictures of a TS file, for parity checks.
- `cmd/m2vcsynth`: writes a small synthetic TS file with damage, and labels and decoded frames for it, for the feature parity tests.
- `internal/extract`: the stream reader behind `m2vcdata` and `m2vcfeat`.
- `internal/frames`: the stream of decoded frames (protocol `M2VCFRM1`) that `m2vcdata -frames` reads, and the pairing of frames with coded pictures.
- `internal/es`: splits the video elementary stream into start-code elements and parses the sequence, GOP and picture headers.
- `internal/npz`: a minimal `.npz` writer and reader.
- `m2vconceal_train/`: the Python package with the recording registry, TS access, loss statistics, loss injection, labels, exclusion, pipeline, evaluation and plots.
- `requirements.txt`: pinned Python dependencies.

The root module never depends on tsfixer; only this module does. Always build and test it with `GOWORK=off`; the repository has no `go.work` file.

## Environment

- Go 1.27.4 (as in `go.mod`).
- Python 3.12 in a virtual environment outside the repository:

  ```sh
  python3.12 -m venv ~/tmp/m2vconceal-venv
  ~/tmp/m2vconceal-venv/bin/python -m pip install -r training/requirements.txt
  ```

  The pre-commit hook in `.lefthook.yaml` compiles the package with this interpreter, as CI does with Python 3.12. To use another Python 3.12 interpreter, set `M2VCONCEAL_PYTHON` to its path.

  Do not install or import OpenCV (`cv2`) in a process that also imports PyAV. Both ship FFmpeg libraries, and on macOS the duplicate libavdevice classes clash. The tools use NumPy and Pillow instead.

Python modules are run from this directory:

```sh
cd training
~/tmp/m2vconceal-venv/bin/python -m m2vconceal_train.<module> --help
```

## Where the data lives

All data lives under `DATA = ~/tmp/m2vconceal-data`. It is not under `/tmp`, because macOS deletes files there that have not been accessed for three days.

```text
DATA/rec/*.ts               source recordings
DATA/rec-real/*.ts          heavily damaged real recordings (visual checks only)
DATA/meta/                  recording metadata
DATA/bin/                   tsfixer and m2vcdata builds
DATA/srcstats/              loss statistics of a real damaged recording and of injected streams
DATA/work/<rec_id>/         clean_trim.ts, clean_trim.npz, clean_labels.npz, exclusion.npz
DATA/work/<rec_id>/r<k>/    schedule.json, trim.ts, bits.npz, labels.npz of realisation k
DATA/cache/<rec_id>/r<k>/   training cache of realisation k (cache.py)
DATA/train/<run>/           training runs: config, metrics per epoch, checkpoints, model.m2vcnn, goval/ (Go validation)
DATA/eval/                  metrics (JSON and Markdown)
DATA/viz/                   PNG sheets
DATA/logs/                  logs
DATA/manifest.json          tool versions, decoder, seeds
DATA/registry.json          the registry: recordings, networks, folds (private, see below)
```

A recording is identified by `rec_id`, the 12-digit date and time at the start of its file name. Each recording has a role:

- **clean**: the recorder reported no drop,
- **slight**: a few tiny drops (their effect is excluded, see below),
- **real**: heavily damaged; used for visual checks only and never labelled.

### Registry

The list of recordings is private, so it is not part of the repository. `m2vconceal_train/registry.py` reads it from `DATA/registry.json` (`$M2VCONCEAL_DATA/registry.json` when that variable is set) the first time it is needed, and every tool that names recordings or folds fails with an error naming that path when the file is missing. The self-tests do not need it: they install a fictional registry (`registry.synthetic()`). The export self-test also runs the publication guard against `DATA/registry.json` when that file exists, so a malformed file makes it fail.

The file is a JSON object:

- `format`: `"m2vconceal registry 1"`;
- `networks`: broadcaster names keyed by `original_network_id` (decimal strings);
- `recordings`: in order, objects with `rec_id` (12 digits, unique), `series` (a short ASCII tag of the programme series), `network` (an `original_network_id` of `networks`), `role` (`clean`, `slight` or `real`) and optionally `location` (the directory under `DATA` that holds the file, `rec` by default, or an absolute or `~` path to the file itself);
- `folds`: the evaluation folds in order; the first is the default of every `--fold` option. A fold has a `name` (letters, digits, `_`, `.` and `-`; `all` is reserved for training on every recording), `test` (selectors of its test recordings), optionally `exclude` (selectors of recordings kept out of its training in addition to the test recordings) and optionally `primary` (a test `rec_id` that `evaluate` also reports on its own);
- `study` (optional): the recordings of the blind threshold study (`viz threshold-sheets`), the training recordings of `fold` minus those selected by `exclude`.

A selector is `{"series": <tag>}` or `{"series": <tag>, "network": <id>}` and selects the labelled (clean and slight) recordings of that series, on that network only if given. A fold tests on the recordings that a `test` selector selects and trains on those that neither a `test` nor an `exclude` selector selects. `exclude` keeps related content out of training, such as the recordings of a held-out series on another network, which show the same programme. Folds hold out whole series, so that no content of a test series is seen in training.

The registry is checked on load: unknown keys, a `rec_id` that is not 12 digits or appears twice, an unknown role or network, a selector of a series without recordings, an unknown or duplicate fold name, the name `all`, a fold without test or training recordings, a `primary` outside the fold's test recordings and a study of an unknown fold are errors.

A fictional example:

```json
{
 "format": "m2vconceal registry 1",
 "networks": {"101": "Network One", "102": "Network Two"},
 "recordings": [
  {"rec_id": "202001011200", "series": "alpha", "network": 101, "role": "clean"},
  {"rec_id": "202001021200", "series": "alpha", "network": 101, "role": "slight"},
  {"rec_id": "202001031200", "series": "bravo", "network": 101, "role": "clean"},
  {"rec_id": "202001041200", "series": "bravo", "network": 102, "role": "slight"},
  {"rec_id": "202001051200", "series": "charlie", "network": 102, "role": "clean"},
  {"rec_id": "202001061200", "series": "alpha", "network": 101, "role": "real", "location": "rec-real"}
 ],
 "folds": [
  {"name": "north", "test": [{"series": "alpha"}], "primary": "202001011200"},
  {"name": "south", "test": [{"series": "bravo", "network": 102}], "exclude": [{"series": "bravo"}]}
 ],
 "study": {"fold": "north", "exclude": [{"series": "bravo", "network": 102}]}
}
```

Here fold `north` tests on the two `alpha` recordings and trains on the other three labelled ones; fold `south` tests on `bravo` of network 102 and trains on `alpha` and `charlie`, since the `bravo` recording of network 101 is excluded; the study uses 202001031200 and 202001051200.

The repository's `.gitignore` also ignores `*.ts`, `*.npz` and similar files as a safety net, but the data must never be placed inside the repository in the first place.

## Pinned tools

The labels depend on how the decoder conceals errors, so the decoder is pinned and recorded in the metadata of every output:

- PyAV 19.1.0 with libavcodec 63.24.100, codec `mpeg2video`,
- `thread_count = 1`,
- codec options `ec=guess_mvs+deblock` and `err_detect=0`,
- frames are paired strictly by PTS, never by output order.

Damaged streams are repaired with tsfixer v0.0.6 (commit `a8c1959`) in `trim` mode, built from source into `DATA/bin/tsfixer`:

```sh
DATA/bin/tsfixer --video trim --audio none -w -i <in> -o <out>
```

The tsfixer commit is recorded as well.

## How the pipeline works

For every recording:

1. **Clean trim.** The clean recording is passed through tsfixer `trim`. Even recordings without reported drops can contain losses, so this shows which pictures tsfixer or the decoder treat as damaged.
2. **Bitstream data.** `m2vcdata` reads the trimmed stream and writes, per picture in decode order, the time stamps, picture type, lost rows and the reference tracking results, and per macroblock the loss, syntax, motion vectors, coded size and the three baselines.
3. **Clean labels.** The clean recording and its trim output are decoded and compared.
4. **Exclusion.** Pictures that are damaged in the clean recording itself are found from the clean labels, the decoder's corruption flag, reference errors reported by `m2vcdata` and continuity counter anomalies. The exclusion extends in decode order up to and including the first P picture after the next intact I picture, so it also covers the leading B pictures of the next open GOP. Excluded pictures stay in the data, because the estimator has to see them, but they are masked from labels and metrics.

For every realisation `k` of a recording:

1. **Injection.** Whole transport packets (all PIDs, as in real reception) are dropped according to a schedule of segments of 3 to 15 seconds. The patterns are periodic short bursts matched to the statistics of a real damaged recording (at least half of the time), independent single packets, short and long bursts (Gilbert-Elliott), whole pictures, the first packet of a picture, the second packet of an I or P picture, and no loss. Realisations rotate the pattern assignment so that the same content gets different patterns. All randomness uses explicit seeds.
2. **Trim** with tsfixer. The damaged stream is deleted afterwards unless `--keep-damaged` is given.
3. **Labels.** The clean recording and the trimmed damaged stream are decoded and paired by PTS. For every macroblock the labels are the mean absolute luma difference (`d_mean`), its 90th percentile, the mean chroma difference and the standard deviation of the clean luma. The last macroblock row uses only its visible lines. Pictures that the decoder no longer outputs are recorded as vanished.
4. **Bitstream data** with `m2vcdata -values labels.npz -values-key label:8`: the labels of the realisation are fed back as the values of the reference pictures, so that `prop_value` holds what a recurrent model sees under teacher forcing (see "Bitstream data" below).

Evaluation joins the bitstream data and the labels by PTS and drops excluded, end-of-stream, undisplayed and vanished pictures (vanished pictures are counted separately). A macroblock is broken when `d_mean > t`; the continuous label is `clip(d_mean / (2t), 0, 1)`. The threshold `t` is fixed by a visual study on training recordings only. Evaluation sets (the folds of the registry) hold out whole programme series, so that no content of a test series is seen in training.

### Self-checks

The pipeline logs counts for two checks of our understanding of the decoder:

- every displayed picture with lost rows must be flagged as corrupt by the decoder,
- a picture without lost rows and without reachable damage must decode exactly like the clean one (outside excluded pictures).

Violations are reported with counts instead of stopping the run.

## Running each step

The pipeline runs every step for every registered recording. It is idempotent: a step is skipped when its output exists and is newer than its inputs. The bitstream steps are idempotent by the archive schema instead of the build of `m2vcdata`: `bits` reruns when `bits.npz` is not of the current archive schema and feature schema or was not made with the values `label:8`, and `clean-bits` keeps any schema from 1 on, since exclusion and the self-checks only read schema-1 columns. Changes of the Go code that change the archive bump `extract.Schema`; otherwise use `--force --steps bits`. The build step links the digest of the Go sources into `m2vcdata` (`m2vcdata -version` prints it), which writes it to the meta of every archive as `go_sources`; the manifest records the digest of the tree and of the binary on every run, and the build step rebuilds `m2vcdata` when they differ. It uses a process pool (12 workers by default) and logs to `DATA/logs`.

```sh
cd training
PY=~/tmp/m2vconceal-venv/bin/python

$PY -m m2vconceal_train.registry             # list recordings, file presence and folds
$PY -m m2vconceal_train.pipeline --dry-run   # show what would run
$PY -m m2vconceal_train.pipeline             # run everything
$PY -m m2vconceal_train.pipeline --only <rec_id> --steps <steps>
```

The `pix` step (model B, not in the default steps) writes `DATA/work/<rec_id>/r<k>/pix.npz` for every realisation: it pipes the frames of `trim.ts` (`m2vconceal_train.frames`) into `m2vcdata -frames - -pix`, checks that `m2vcdata` read every frame written and that the rows match `bits.npz` (`pts`, `decode_index`; `has_frame` only where `displayed`) and moves the archive into place. It is idempotent by the pix schema, the pixel schema and feature schema B, and stale when `trim.ts`, `bits.npz` or the frame writer's code is newer. Like `bits`, it does not follow the Go sources: bump `pixel.Schema` when the features change, or use `--force`. A realisation whose `pix.npz` was deleted by `cache pix --delete-source` is reported as `cached` and not recomputed while its cache entry is current. It runs at most 5 realisations at a time (`--workers` caps it further) and logs to `DATA/logs/<rec_id>/pix-r<k>.log`. One realisation of 39,500 pictures takes about 5 minutes (Go-bound, one core) and 2.9 GB.

```sh
$PY -m m2vconceal_train.pipeline --steps build,pix --dry-run
$PY -m m2vconceal_train.pipeline --steps build,pix --workers 4 [--pix-bands 1]
```

The pipeline builds `DATA/bin/tsfixer` and `DATA/bin/m2vcdata` itself. To build `m2vcdata` by hand:

```sh
cd training
GOWORK=off go build -o ~/tmp/m2vconceal-data/bin/m2vcdata ./cmd/m2vcdata
```

The individual steps can also be run directly:

```sh
# Bitstream data of a trimmed stream, with the labels as values of the reference pictures.
DATA/bin/m2vcdata -i trim.ts -o bits.npz [-pid 0x0111] [-values labels.npz -values-key label:8]

# Loss statistics of a real damaged recording, and comparison with an injected stream.
$PY -m m2vconceal_train.srcstats --help
$PY -m m2vconceal_train.inject match --help  # compare injected loss with those statistics

# Loss injection.
$PY -m m2vconceal_train.inject --input rec.ts --output damaged.ts \
    --schedule schedule.json --seed <seed> --realisation <k>

# Labels of a trimmed damaged stream against the clean recording.
$PY -m m2vconceal_train.labels --clean rec.ts --damaged trim.ts --out labels.npz

# Exclusion of the pictures damaged in the clean recording.
$PY -m m2vconceal_train.exclusion --help

# Baseline (and model) metrics per evaluation set; see "Evaluation" below.
$PY -m m2vconceal_train.evaluate --fold <fold> --threshold 8.0

# Contact sheets for the threshold study, full-frame comparisons, picture selections.
$PY -m m2vconceal_train.viz threshold-sheets
$PY -m m2vconceal_train.viz frames
$PY -m m2vconceal_train.viz select --fold <fold>
```

All outputs go to `DATA`. Keep them there.

## Bitstream data

`m2vcdata` writes one row per picture in decode order; the meta JSON (`meta`) holds the schema, the size, the versions and the counts. Archive schema 2 has the columns of schema 1 unchanged, plus what the concealment and a recurrent model need; schema 3 has the same columns and leaves out the values of reference pictures with an ambiguous PTS (see below):

| column | type | meaning |
|---|---|---|
| `src_motion` | f2[N,H,W] | motion in pixels, (\|x\|+\|y\|)/2 of the frame vectors, of the MB at the same position of the concealment sources (mean over them) |
| `src_intra` | u1[N,H,W] | number of concealment sources whose MB there is intra coded |
| `src_lost` | u1[N,H,W] | number of concealment sources whose MB there is lost |
| `src_damage` | f2[N,H,W] | mean over the sources of their reach there (an unknown source or one of another size counts 1) |
| `prop_value` | f2[N,H,W] | the values of the reference pictures carried along the predictions, as `frac` carries the damage (lost MBs: the mean source value; wrong references count 1) |
| `src_unknown` | b1[N] | a concealment source is unknown or of another size |

The concealment sources are the reference pictures that FFmpeg conceals a lost MB from: the newer one for I and P pictures, both for B pictures (so `src_intra` and `src_lost` count up to 2 for B pictures and up to 1 otherwise). The values of a reference picture are its reach (0 or 1) unless `-values` gives a map for its PTS; `-values-key label:T` takes `d_mean > T` of a labels archive, any other key a float array of maps such as `visible` of predictions. The values are set to 0 outside the reach of the picture. Since the maps are found by PTS, `m2vcdata` first reads the stream once to find the pictures whose PTS is ambiguous by the rule of `evaluate.join_pictures` (another written picture has the same PTS, and the picture is not the only one among them whose PTS is not derived); their values are not looked up. Pictures of another size than the first written one have none either. The meta counts `anchors_stored`, `anchors_with_values` and `anchors_without_values` (stored reference pictures whose values were not set, which keep their reach), and among these `anchors_ambiguous_pts`.

## Features of model A

The features of model A (feature schema 1: 22 per-MB channels, 17 scalars; the non-recurrent model uses the first 21 and 16) are defined by the Go package `internal/feature`, which the estimator uses. `m2vconceal_train/features.py` computes the same from the columns of `bits.npz`: `features(columns, recurrent)` with NumPy and `features_torch(columns, recurrent)` with torch tensors of the raw columns on any device (float32 only, so within about 1e-6 instead of bit for bit). `load_rows(bits, rows)` reads the needed columns of chosen pictures.

The two sides are checked against each other:

```sh
$PY -m m2vconceal_train.features --selftest            # the example of the Go tests, without Go
$PY -m m2vconceal_train.features parity --synthetic    # needs Go: builds m2vcsynth, m2vcdata, m2vcfeat
$PY -m m2vconceal_train.features parity --ts DATA/work/<rec>/r<k>/trim.ts --bits DATA/work/<rec>/r<k>/bits.npz \
    --values DATA/work/<rec>/r<k>/labels.npz --values-key label:8 --count 200
```

`parity --synthetic` writes synthetic streams with damage (`m2vcsynth`), runs `m2vcdata` and `m2vcfeat` on them, with and without values, and requires a maximum absolute difference of at most 1e-6 for every picture. `parity --ts` does the same for about 200 pictures of a realisation (a third of each type, half of them with damage, drawn with a seed). `m2vcfeat` can also be run by hand:

```sh
GOWORK=off go build -o /tmp/m2vcfeat ./cmd/m2vcfeat
R=DATA/work/<rec>/r<k>
/tmp/m2vcfeat -i $R/trim.ts -o DATA/scratch/features.npz -index 10,20,30 [-values $R/labels.npz -values-key label:8]
```

Its output is derived from a recording, so write it under `DATA` (`parity --ts` rejects a `--keep` directory outside it).

## Pixel features of model B

Model B takes, besides the features of model A, per-MB features of the decoded frames: the frame of the picture and those of its two anchors A1 and A2 (the last and the second-last I or P picture before it in decode order). They are computed **only in Go**, by the package `internal/pixel` with the anchor frames held by `internal/state`, the same code that the estimator runs. Python never recomputes them: it reads what `m2vcdata -frames` writes to `pix.npz`. The definitions (13 channels, 4 scalars, the transform and the rounding) are in the package documentation of `internal/pixel`; the reference implementation of the probe that they were ported from agrees with them to within 4e-6 on real frames before the transform.

### Frame stream protocol `M2VCFRM1`

The decoded frames go from Python to Go through a pipe (or a file), in the output order of the decoder. Python decodes the stream exactly as `labels.py` does, with `common.open_decoder` and its pinned options (thread_count 1, `ec=guess_mvs+deblock`, `err_detect=0`), from the start of the stream, and writes every frame the decoder outputs, damaged or not:

- once at the start: the 8 bytes `M2VCFRM1`;
- per output frame, all integers little endian:
  - `int64 pts`: `common.wrap33(frame.pts)`, or -1 if the frame has no PTS;
  - `int32 width`, `int32 height`: the luma size (both even, at most 8192);
  - `Y`: `width*height` bytes, row by row without padding (`common._plane(planes[0])`);
  - `Cb`, `Cr`: `(width/2)*(height/2)` bytes each (`_plane(planes[1])`, `_plane(planes[2])`).
- the end of the stream is the end of the input (close the pipe).

Go reads the frames ahead into a small buffer keyed by PTS and hands each coded picture its frame when the picture is processed in decode order (`internal/frames.Pairer`):

- `m2vcdata` asks for the frame of every picture that the tracking says is displayed, and of every picture it passes to `Tracker.Skip` (unsupported or invalid pictures), if its PTS is known. Frames with the same PTS go to the pictures in the order read. A picture whose PTS is ambiguous (the rule of `extract.Ambiguous`) uses up a frame but gets none.
- A picture gets no frame if the input ends first or if 8 frames presented after it (33-bit wrap-aware) were read first: the decoder has passed it. Around a lost reference picture, FFmpeg outputs the frame of a picture after frames presented after it: mostly up to 6, rarely more than 10. Frames already handed to pictures do not count, so 8 missed none on whole realisations.
- A buffered frame presented more than 0.3 s (27000 ticks) before the picture asked for is dropped: no later picture in decode order asks for it. These are frames of pictures that `m2vcdata` does not ask for, such as pictures that the tracking does not take as displayed, or pictures in front of the first sequence header that `m2vcdata` leaves out but FFmpeg decodes (seen at the start of some realisations).
- At most 24 frames are buffered (without frames of the same PTS at most 15 are needed at 29.97 frames per second: 8 within 0.3 s before the picture and 7 after it; whole realisations needed at most 11); more is an error (`frames: too many frames buffered`), which means the frames do not belong to the stream or the PID.
- On whole realisations, every picture whose frame the decoder output got it, except the second of two pictures with the same PTS (those are ambiguous and get no frame anyway).
- After the last picture, `m2vcdata` reads the rest of the input, so the writer is never left blocked. Python must still check the exit status of `m2vcdata` and must not write after it has exited.

The writer side in Go is `frames.Writer`; `m2vcsynth -frames` writes a synthetic stream of frames for a synthetic TS file (`m2vtest.Frames`).

### pix.npz

```sh
python -m m2vconceal_train.frames trim.ts --exec DATA/bin/m2vcdata -i trim.ts -frames - -pix pix.npz [-pid 0x0111] [-bands 1] [-min-paired 0.9]
python -m m2vconceal_train.frames trim.ts | DATA/bin/m2vcdata -i trim.ts -frames - -pix pix.npz
DATA/bin/m2vcdata -i trim.ts -o bits.npz -frames - < frames.bin   # also writes pix.npz next to bits.npz
```

`m2vconceal_train.frames` is the Python side of the pipe (the frame writer described above). `pix.npz` is large: about 3.7 GB for a realisation of 51,000 pictures at the default Deflate level, and as much again in temporary files under `-tmp` while it is written.

Without `-o`, only `pix.npz` is written; with `-o`, `bits.npz` is the same as without `-frames` (its meta gains `frames` and the counts `frames_paired`, `frames_missing`, `frames_ambiguous_pts`, `anchors_with_frames`). `-frames` reads the input TS twice (once for the ambiguous PTS). `-bands` computes each picture in parallel row bands (the results are identical). If fewer than `-min-paired` (default 0.9; 0 turns the check off) of the pictures whose frames were asked for got one, `m2vcdata` fails and writes nothing: the frames do not belong to the input (for example their time stamps never match), or their stream ended early. In a shell pipe a crash of the writer looks like a clean end of the stream, so this check is what stops it there; `--exec` (or `frames.pipe_frames`, as the pipeline uses) kills `m2vcdata` first and is the safer form. On whole realisations all but about 0.1% of the pictures got their frame. `pix.npz` has one row per row of `bits.npz` of the same input and PID, in the same order:

| array | type | meaning |
|---|---|---|
| `decode_index` | i4[N] | as in `bits.npz` (check that they are equal) |
| `pts` | i8[N] | as in `bits.npz` |
| `has_frame` | b1[N] | the picture got its own frame |
| `b_ok` | b1[N] | model B runs for the picture: it is displayed, has lost MBs or MBs the damage reaches (non-empty S), and its frame and the frames of A1 and A2 are present and fit the grid; otherwise the estimator falls back to model A |
| `pix` | f2[N,13,H,W] | the 13 per-MB channels, 0 where `b_ok` is false |
| `pix_scalars` | f4[N,4] | the 4 scalars, 0 where `b_ok` is false |
| `meta` | JSON | `pix_schema` (layout of this archive, 1), `pixel_schema` (definitions of the features, `pixel.Schema`, 1), `feature_schema_b` (2), `channels`, `scalars`, `transformed`, `width`, `height`, `counts` (pictures, `b_ok`, `with_frame`, and `frames`: read, without PTS, paired, missing, dropped, left, max buffered), and the versions and input as in `bits.npz` |

Channels, in order: `b_max`, `b_rel`, `bc_max`, `v_logvar`, `v_gx`, `v_gy`, `c_dA1`, `c_dA2`, `c_dA1c`, `aa`, `aa_c`, `comb`, `comb_rel`. Scalars: `g_dA1`, `g_aa`, `g_hist`, `g_hist_aa`. Every value is already transformed with `sign(x)*log1p(|x|)` (all but `v_logvar`, which is a logarithm already; `transformed` in meta) and rounded to float16, exactly as the estimator feeds them to the network; the scalars are stored as float32 but hold float16 values. Python uses them as they are.

### Input of model B (feature schema 2)

`internal/feature.LayoutB` defines it; `LayoutA` is that of model A:

- channels (35): the 21 non-recurrent channels of schema 1 (`lost` … `src_damage`), then the 13 pixel channels, then `prop_value`;
- scalars (21): the 16 non-recurrent scalars of schema 1 (`type_i` … `src_damage_mean`), then the 4 pixel scalars, then `prop_value_mean`;
- a non-recurrent model drops the recurrent tail (the last channel and the last scalar): 34 and 20.

### Running model B: `m2vcrun -frames`

`m2vcrun -frames - [-weights model-a.m2vcnn -frame-weights model-b.m2vcnn] [-min-paired 0.9]` reads the decoded frames of the stream from stdin (or a file) in the protocol above, pairs them with the pictures exactly as `m2vcdata -frames` does, and passes every picture to `Estimator.EstimateFrame` (and `SkipFrame`) with its frame. Without `-frame-weights`, model B must be embedded in the module. `-frame-weights` needs `-weights`: a model B of a fold goes with the model A of that fold (which runs where B cannot and gives a recurrent B its propagated values), never with the embedded model A, which was trained on all recordings. Like `m2vcdata`, it fails if fewer than `-min-paired` of the pictures got a frame. The output is the archive described under "Evaluation" plus `model` u1[N]: 0 where model A produced `visible` (the fallback: no frame, a reference picture without a frame, not displayed), 1 where model B did. As a check, `m2vcrun` fails unless model B ran for exactly the written pictures that are displayed and whose frame and anchor frames are present and fit, as `m2vcdata` finds them from the same frames (so `b_ok` of `pix.npz` implies `model == 1`; `model == 1` also covers displayed pictures without damage, for which no network runs and `visible` is 0). The meta adds `threshold_b` (the operating point of model B), `model_b` (its header without the tensors), `frame_weights`, `frame_weights_sha256`, `recurrent_b` and `frame_counts` (the counts of the pairing). Where `model == 1`, use `threshold_b`; elsewhere `threshold`.

`-dump-features N` or `-dump-pts LIST` dump the inputs of model B with `-frames` (x [M,35,H,W] and s [M,21] in the order of `LayoutB`, whatever prefix the model uses; `meta.channels` and `meta.scalars` name them), and those of model A otherwise; `-dump-model A|B` chooses. Pictures that the other model estimated are not dumped and are counted in `meta.other_model`.

The frame stream comes from the decoder on the Python side (`m2vconceal_train.frames`, with the pinned decoder options of the labels), piped into `m2vcrun -i trim.ts -o pred.npz -weights model-a.m2vcnn -frames - -frame-weights model-b.m2vcnn`.

## Evaluation

All evaluation tools read only files under `DATA` and write there. Every random choice uses an explicit seed and depends only on the seed and the data.

**Metrics.** `evaluate` joins bits and labels by PTS (see above) and reports, per fold, per injection pattern and for the primary recording:

- MB level inside S = lost | reach, split into lost, propagated and all S MBs: AP, precision at recall 0.5/0.8/0.9, best F1 and ROC-AUC per score, and the precision of B1 (reach);
- picture level over the pictures with reach, for four targets: "broken" (at least k = 10 positive MBs) and a positive share of at least 1%, 5% and 20% of all MBs of the picture. The picture scores are B1 = reach share, B2 = mean `frac`, B3 = `b3_picture`;
- a stratified table: the MB-level AP of every score inside S, within bins of the picture's positive share (0-1%, 1-5%, 5-20%, 20-50%, at least 50%).

The 95% confidence intervals come from a block bootstrap over GOPs with 1000 resamples. All scores of one table row group use the same resamples, so the intervals are paired. For every extra score, the reports add a table of paired differences against B2 and B3: the difference in AP and ROC-AUC per MB subset, picture target and share bin, with the percentile interval of the per-resample differences. Use this table, not overlapping marginal intervals, to compare a model with a baseline.

Model scores are added with `--scores name=pattern[:key][@threshold]` (repeatable). The pattern is an npz path with the placeholders `{rec}`, `{k}` and `{data}`; a format spec such as `{k:02d}` is allowed. The npz holds per-picture `pts`, `decode_index` and `displayed`, an MB map under `key` (default `visible`) and a JSON `meta` with the model's operating `threshold`.

`m2vcrun` must write the same pictures in the same order as `m2vcdata`, with `decode_index` copied from it, and put the weights header's `threshold` into `meta.threshold`.

- **Join.** When the `pts` and `decode_index` arrays equal those of bits, the rows are joined one to one. Otherwise each used bits picture takes the scores row with both its PTS and its decode index. A row with the PTS but a different decode index is never joined.
- **Join failures.** A used picture that is not joined (missing, ambiguous or with a decode-index mismatch) stops the run. With `--allow-missing-scores` such a picture is counted as `scores_<name>_<reason>` and read as 0 instead. The report header gives joined / used pictures per score, and marks an incomplete join.
- **Metrics.** Every extra score gets the same MB metrics as the baselines and two picture scores: `<name>`, the mean p, and `<name>_count`, the share of MBs with p > threshold.
- **Threshold.** It comes from `@threshold`, else from the npz meta `threshold`, which must be the same in every realisation. Without either, 0.5 is used with a warning. An npz of `m2vcrun -frames` has two (`threshold`, `threshold_b`) and a `model` column: each picture then uses the threshold of the model that ran.
- **Operating point.** Every extra score also gets precision and recall inside S at its threshold (`at_threshold`, with bootstrap intervals).
- **Paired scores.** `--diff NAME:BASE` (repeatable, for example `--diff B:A`) adds the paired differences NAME - BASE, with the same resamples, for every MB subset, picture target (also `NAME_count - BASE_count`) and share bin.
- **Subsets.** Groups over all test recordings: `subset:chain`, the pictures in wrong-reference chains (`misref` in `bits.npz`: mostly a whole anchor was lost, also a reference unknown to the tracker, as at the start of the stream; followed through the displayed anchors up to the next I picture, and the B pictures that still reference the chain); `subset:no_lost`, the pictures without lost MBs; `subset:<REF>_confident_error` with `--confident-ref REF`, the MBs in S where REF is confidently wrong (p <= 0.1 on a positive or p >= 0.9 on a negative; `--confident LO:HI`), and for picture metrics the pictures with such an MB; `subset:b_ran`, the pictures where model B ran (from the `model` column of `--model-score NAME`, default the first score with per-model thresholds).

With `--scores` the outputs are named `scores_<fold>[_<tag>]`.

```sh
$PY -m m2vconceal_train.evaluate --fold <fold> --tag t8
$PY -m m2vconceal_train.evaluate --fold <fold> --tag t8 --scores 'A={data}/work/{rec}/r{k}/pred_<fold>.npz@0.4'
$PY -m m2vconceal_train.evaluate --fold <fold> --tag ab --scores 'A={data}/work/{rec}/r{k}/pred_<fold>.npz' \
    --scores 'B={data}/work/{rec}/r{k}/predb_<fold>.npz' --diff B:A --confident-ref A
```

**Frames.** `viz frames` draws clean | damaged | |dY| with outlined masks: `label[:t]`, `lost`, `reach`, `frac`, `max`, `b3` and `model[:t]`, at most three.

- The model mask reads `--scores npz[:key]`, which also takes the placeholders. It is joined to the bits rows like `evaluate`, and a missing picture is an error unless `--allow-missing-scores` is given.
- The model mask is p > t, where t comes from `model:t` or the npz meta threshold (with per-model thresholds, that of the model that ran on the picture; the legend says which). Without either the run fails.
- `--scores NAME=npz[:key]` (repeatable) names sources, and `--overlay NAME[:t]` outlines them, for example the maps of model A and model B side by side.
- `--select FILE` renders every picture of a selection file. It reads the maps of the stored bits row, and fails if that row no longer holds the stored PTS.
- `--no-clean` draws the masks on the dimmed damaged luma.

```sh
$PY -m m2vconceal_train.viz frames --select DATA/eval/select_<fold>.json \
    --scores '{data}/work/{rec}/r{k}/pred_<fold>.npz' --overlay label:8 model reach
```

**Fixed picture selections.**

- `viz select --fold <fold>` draws one picture per stratum of coding type (I/P/B) and positive share (0-1%, 1-5%, 5-20%, at least 20%; positives counted over all MBs, as in `evaluate`). That is 12 pictures per fold, from the used pictures with a non-empty S. It writes `DATA/eval/select_<fold>.json`. It reads only bits and labels, so the selection is made before any model result exists. It refuses to overwrite an existing selection unless `--force` is given.
- `viz rank --fold <fold> --a 'A=<pattern>' --b B3=bits:b3 --eval-json DATA/eval/baselines_<fold>_t8.json` lists the k best and k worst pictures by the per-picture F1 difference inside S, a minus b, in the same format. It uses pictures with at least 10 positive MBs.
  - A model score is predicted as p > t at `@threshold`, else at its npz meta threshold (its operating point from inner validation; per picture that of the model that ran, for an npz of `m2vcrun -frames`, so `--a B=<pattern> --b A=<pattern>` ranks model B against model A). It is never tuned on the test set.
  - A bits baseline is predicted as score >= t at `@threshold`, else at its best-F1 point in `--eval-json`. B3 has no other operating point.

**Real damage.** `realdamage` handles the registry role `real` recordings (`src.ts` and `DATA/rec-real/*`), which have no labels:

1. it trims them with the pinned tsfixer into `DATA/work-real/<rec_id>/trim.ts`;
2. it runs `m2vcdata` (`bits.npz`);
3. with `--weights` and a built `DATA/bin/m2vcrun`, it runs the model (`pred.npz`); otherwise this step is skipped with a message. With `--frame-weights` (model B, which needs `--weights`, the model A of the same fold) it also runs `m2vcrun` with the decoded frames of the trim (`pred_b.npz`), and the overlays are A and B (each picture of B at the threshold of the model that produced it);
4. it selects pictures:
   - the candidates are displayed pictures with a non-empty S whose PTS is unique and not derived;
   - it draws 10 of them (seeded) and adds the 3 largest damage events;
   - an event is a GOP with a candidate. Its size is its total number of lost MBs, with ties broken by the total S. S alone saturates at 1 in many GOPs, and a mean would favour fragments of 1-2 pictures;
   - each event is shown by its candidate with the largest lost share;
5. it renders damaged | masks (model, reach, lost) into `DATA/eval/realdamage/<rec_id>/`, from the stored bits rows.

The selection is written once to `DATA/eval/realdamage/select_<rec_id>.json` and reused afterwards, also by `--force` and when `bits.npz` is rebuilt. Its stored rows must still hold their PTS, otherwise the run fails. `--reselect` redraws it; use it only before any model result exists. Steps whose outputs are newer than their inputs are skipped. Wall times are kept in `DATA/work-real/<rec_id>/run.json`.

```sh
$PY -m m2vconceal_train.realdamage --skip-model
$PY -m m2vconceal_train.realdamage --weights ../internal/weights/data/model-a.m2vcnn
$PY -m m2vconceal_train.realdamage --weights <model A of the fold>.m2vcnn --frame-weights <model B of the fold>.m2vcnn
```

**ProPainter (auxiliary).** `propainter_eval clips` draws 6 clips of 60 consecutive frames from the test realisations of a fold (`--fold`, default the registry's first fold), each with at least one broken picture, and writes `DATA/eval/propainter_clips.json`. `propainter_eval run` inpaints the damaged decode of each clip with ProPainter (`~/tmp/aiexp-propainter/ProPainter`, MPS, each field separately). The masks are dilated by 1 MB:

- `truth`: y & S with y = d_mean > 8 (positives outside S, about 0.00014% of all positives on the tsfixer v0.0.6 data, are neither inpainted nor measured);
- `B1`: S;
- `B3[:target]`: S of the pictures whose `b3_picture` reaches B3's picture-level best-F1 threshold for the target, read from `baselines_<fold>_t8.json` of the clips' fold (or `--baselines`). The default target is broken_k10. Its threshold is 0, so this mask equals B1. The target that defines the B3 mask is still to be decided, before the remaining clips are run;
- `NAME=pattern[:key][@threshold]`: a model scores npz, joined like `evaluate` (a missing picture is an error), p > t at `@threshold` or else at the npz meta threshold of the model that produced the picture: for an `m2vcrun -frames` file (with a `model` column), `threshold_b` where model B ran and `threshold` (model A's) elsewhere, as in `viz` and `evaluate`.

Clips contain only used pictures, so whole-picture losses are not represented.

It compares the results with the clean decode by PSNR and LPIPS, inside S and over the full frame. LPIPS runs only if the AlexNet weights are already in the torch hub cache; nothing is downloaded. The transformer fills most masked pixels at half field resolution, so the numbers mostly penalise mask area. `results.md` therefore lists each mask's share next to them. It writes side-by-side frames, `clip<i>.json` and `results.md` to `DATA/eval/propainter/`. The numbers are auxiliary; the frames are what matter.

```sh
$PY -m m2vconceal_train.propainter_eval clips
$PY -m m2vconceal_train.propainter_eval run --clip 0 --masks truth B1 B3 'A={data}/work/{rec}/r{k}/pred_<fold>.npz@0.4'
```

## Models A and B and their weights files

`m2vconceal_train/model.py` holds the models in PyTorch: `Model(channels, scalars, width, dilations, kind)` with `kind` "A" or "B", and the subclasses `ModelA` and `ModelB`; `make(kind, ...)` picks the class. Both kinds have the same architecture, which is fixed and matches the Go inference in `internal/nn`; they differ in their input. `KINDS` (`KIND_A`, `KIND_B`) gives the feature schema of each kind and its input sizes with and without recurrence (`Kind.sizes(recurrent)`): A 22/17 or 21/16 (schema 1), B 35/21 or 34/20 (schema 2, see "Input of model B"). The hyperparameters (input channels Cin, scalars S, width C, dilations) are stored in the weights file. `forward(x, s, mask)` takes x [N,Cin,H,W], s [N,S] and mask [N,H,W] and returns `(p, z)`: the logits z for training with BCE-with-logits, and p = sigmoid(z), set to 0 outside the mask. Inputs with more channels or scalars than the model uses are cut to the first Cin and S (prefix semantics of the feature schema); the Go side expects exactly Cin and S.

`m2vconceal_train/export.py` writes and reads the weights file, format `M2VCNN` version 1 (little endian):

```text
bytes 0-7   "M2VCNN\0\0"
uint32      version = 1
uint32      header length L, then L bytes of UTF-8 JSON
...         the tensors in header order, float32, row-major, contiguous
uint32      CRC-32 (IEEE) of everything before it
```

The JSON header has the keys `model` ("A" or "B", the kind of the model), `feature_schema` (1 for A and 2 for B; `export.encode` takes it from the kind unless given), `channels`, `scalars`, `width`, `dilations`, `threshold` (the operating point on p), `label_threshold` (8), `tensors` and `meta`. `tensors` lists name and shape in file order; the architecture fixes them:

```text
film.0.weight [32,S]   film.0.bias [32]   film.2.weight [2C,32]   film.2.bias [2C]
stem.weight [C,Cin]    stem.bias [C]
blocks.i.dw.weight [C,1,3,3]   blocks.i.dw.bias [C]   blocks.i.pw.weight [C,C]   blocks.i.pw.bias [C]
head.weight [1,2C]     head.bias [1]
```

`meta` is free form, but `export.encode` requires the keys `data` (a description of the training data), `decoder`, `tsfixer_commit`, `fold`, `git_commit` and `created`; `export.training_meta(data, fold)` fills them. Weights files are published, so `meta` must not name the private recordings: `export.encode` refuses (`check_public`) a meta with a run of 12 digits that starts with 19 or 20 (the shape of a `rec_id`), or, when a registry is available, with one of its series, fold or network names or network IDs, in any key or string (whole commit and SHA-256 digests are not scanned). The Go loader checks the magic number, the version, the checksum, the header, the tensor names and shapes against the hyperparameters, and that all values are finite. The header must be a single JSON object with exactly these keys (matched with their case, none null), and no object in it may repeat a key; NaN, Infinity, numbers beyond float64 and unpaired surrogates are not JSON. `export.decode` applies the same rules (`check_header`), and `export.encode` runs them on what it writes, so a file one side accepts is accepted by the other. `testdata/nn/headers.json` holds the shared cases that the Go test and `export --selftest` both run.

```sh
$PY -m m2vconceal_train.model --selftest
$PY -m m2vconceal_train.export --selftest
$PY -m m2vconceal_train.export --show model.m2vcnn    # print a header
$PY -m m2vconceal_train.export publish SRC DST [--git-commit <commit>]   # rewrite with the public meta
```

`export publish` rewrites a weights file with the public form of its meta and keeps the tensors and the other header values bit for bit (it checks this on the written bytes). A meta written before the rule, which listed the recordings and named the run, the value source and the folds, is converted with the registry into the form that `train` writes now. `--git-commit` and `--created` replace the recorded commit and date, for example to record the commit that publishes the file.

The parity fixtures in `testdata/nn` (random weights and inputs, PyTorch outputs) are written by `m2vconceal_train.gen_nn_fixtures` with fixed seeds; `--check` compares a fresh run with the committed files. `internal/nn/fixture_test.go` requires Go to match them within 1e-5 absolute (logits and p). See `testdata/nn/README.md`.

## Training model A

Training reads a compact cache instead of `bits.npz`, computes the features on the device and writes every run to `DATA/train/<run>/`.

### Cache

`m2vconceal_train/cache.py` writes, per realisation, an uncompressed cache that numpy memory-maps (`DATA/cache/<rec_id>/r<k>/`):

- `planes.npy`, int16 [M, 13, H, W]: per MB a flags plane (lost, reach, the six syntax flags, `src_intra` and `src_lost` as 2-bit counts, y = d_mean > 8), the float16 bit patterns of `frac`, `max`, `src_motion`, `src_damage`, `b3` and `d_mean`, and `mv` (4 planes), `mvdiff` and `bits`. One picture is one contiguous block of 159 KB at 90x68 MBs;
- `prop_<name>.npy`, float16 [M, H, W]: `prop_value` of a value source. `label` is the teacher-forced column of `bits.npz`; others are added with `cache values`;
- `pictures.npz`: per picture the bits row, `pts`, `decode_index`, the picture columns of the features, the position and GOP of its PTS in the clean trim (decode order), the injection pattern, and counts of S, lost and positive MBs;
- `manifest.json`: sources with size and modification time, schemas, counts, size and build time.

The cache holds exactly the pictures that `evaluate.py` uses (`join_pictures` and `load_excluded`), without the pictures whose S = lost | reach is empty. `b3` is kept only as the B3 baseline of the inner validation. A realisation is rebuilt when a source changes, the cache schema changes or the layout constants (planes, flag bits, label threshold) differ from its manifest; a change of the code that fills the planes needs a `CACHE_SCHEMA` bump. The build runs in a process pool and refuses to grow the cache beyond `--budget-gb` (480 GB) or to leave less than `--reserve-gb` (100 GB) free; the parent checks the sum of all planned builds (an upper bound) before it starts them, and each worker checks again. All 28 realisations take about 166 GB and about 2 minutes with 6 workers.

```sh
$PY -m m2vconceal_train.cache build [--only <rec_id> ...] [--workers 6]
$PY -m m2vconceal_train.cache status
$PY -m m2vconceal_train.cache verify --rec <rec_id> --k 0     # columns, features, d and y against bits.npz and labels.npz
$PY -m m2vconceal_train.cache pix [--only <rec_id> ...] [--workers 4] [--delete-source]
```

`cache pix` adds the pixel features of model B from `pix.npz` to a built cache: `pix.npy`, float16 [M, 13, H, W] (the cached pictures only, in cache order) and `pix_pictures.npz` (`b_ok`, `has_frame`, `pix_scalars` [M, 4]). It checks the schemas, the channel and scalar names, the grid, and the PTS and decode index of every cached row. A realisation of 23,800 cached pictures takes about 4 GB. With `--delete-source` it deletes `pix.npz` after a successful add; a deleted source does not make the entry stale, a changed one does.

### Folds and inner validation

`m2vconceal_train/dataset.py` opens the caches of a fold:

- a fold of the registry trains on `registry.fold_train(fold)`: the labelled recordings that the fold neither tests on nor excludes. A fold can therefore train on fewer recordings than "everything outside its test series": when it holds out a series on one network, it excludes the recordings of that series on other networks, which show the same programme;
- `all` trains on every labelled recording.

`--fold` defaults to the first fold of the registry.

The inner validation of each training recording is its tail: the pictures whose PTS lies in the last 15% of the clean trim in decode order. The cut is the same for both realisations. The 30 pictures (2 GOPs) before the cut are dropped. The test recordings of a fold are never opened.

Batches are whole pictures in a seeded permutation per epoch, gathered from the memory maps on threads. `to_device` moves the int16 planes to the device and decodes them there into the columns that `features.features_torch` takes. A non-recurrent model uses the first 21 channels and 16 scalars; a recurrent one also uses `prop_value` from its value source.

```sh
$PY -m m2vconceal_train.dataset describe --fold <fold>          # recordings and split sizes
$PY -m m2vconceal_train.dataset check --fold <fold> [--values label]   # device features vs NumPy features
```

### Runs

`m2vconceal_train/train.py run` trains one configuration:

- options: fold, width C, recurrence `none` / `label` / `pred`, epochs, schedule length, lr, batch size, seed, device (default `mps`);
- optimiser: AdamW (lr 3e-3, weight decay 1e-4) with cosine decay over `--schedule-epochs` (default: `--epochs`);
- loss: BCE with logits over the MBs in S (mean over the MBs in S of the batch; `--pos-weight` is off by default).

After each epoch it computes, on the inner validation, the MB-level AP, ROC-AUC and best F1 inside S, split into lost, propagated and all of S. It uses the float16 binning of `evaluate.py` and the `metrics.py` implementations, and computes the baselines B2 and B3 on the same pictures. Early stopping watches the AP inside S (`--patience` epochs).

The best epoch is exported to `model.m2vcnn`:

- the header threshold is the best-F1 point of the MB-level F1 inside S on the inner validation, stored as `p > threshold`;
- `meta` holds the fold (its index in the registry, or `all`), a description of the training data with counts only (recordings, networks, training pictures), the decoder, the tsfixer commit, the git commit, the creation date, the hyperparameters and the validation metrics. It names no recording, series, network, fold, run or value source (see "Models A and B and their weights files"); `data.json` and `result.json` in the run directory keep those details.

The run directory holds `config.json`, `env.json` (git state, source digests, versions), `data.json` (recordings, split sizes, cache manifests), `metrics.jsonl`, `baselines.json`, `best.pt`, `last.pt` (`--resume DIR` continues; metrics lines of epochs after `last.pt` are dropped first), `epochs/epoch-<e>.pt` (the model of every epoch), `model.m2vcnn`, `result.json` (best epoch, threshold, metrics, planned and schedule epochs, steps per epoch, `go_validated`) and `train.log`. A non-finite score in the validation stops the run with an error.

```sh
$PY -m m2vconceal_train.train run --fold <fold> --width 24 --epochs 30
$PY -m m2vconceal_train.train run --fold <fold> --width 24 --recurrent label
$PY -m m2vconceal_train.train bench --fold <fold> --width 24      # pictures/s and epoch time
$PY -m m2vconceal_train.train validate --run DATA/train/<run>   # recompute the validation of best.pt
```

`--max-steps`, `--val-limit` and `--recordings` shorten a run for smoke tests.

The final model trains on fold `all` without a holdout. `--from-runs` takes from the fold runs (`fold_consensus`):

- the threshold: the mean of their thresholds (the Go-validated ones for recurrent runs);
- the epoch count: the rounded mean of best epoch + 1;
- the schedule length, so the final run stops at the same point of the same cosine schedule instead of annealing to 0 over fewer epochs.

It refuses runs that are not inner-validated fold runs, two runs of one fold, runs whose hyperparameters (width, dilations, recurrence, lr, weight decay, warm-up, batch, pos-weight, gradient clip, step cap) or schedule differ, recurrent runs without the Go validation, and a final configuration that differs from them. The runs and their thresholds and epochs go to `config.json` and `result.json`; the weights meta lists them by fold index with their seed, best epoch and threshold. `--epochs`, `--schedule-epochs` and `--threshold` override the values taken.

```sh
$PY -m m2vconceal_train.train run --fold all --no-holdout --width 24 --from-runs DATA/train/<run of fold 1> DATA/train/<run of fold 2>
```

With C = 24 and batches of 32, training runs at about 1300 pictures/s on the MPS device of an M5 Max, and validation at about 3000 pictures/s. An epoch of a fold with 10 training recordings takes about 7.5 minutes. On the CPU, runs with the same seed are deterministic. On MPS a rerun of the same seed gave a bit-identical first epoch in a test, but MPS kernels do not promise determinism.

### Recurrent variants

- **R-label** (`--recurrent label`) uses the teacher-forced labels as `prop_value`, so its PyTorch validation is optimistic.
- **R-pred** uses the predictions of a non-recurrent model as `prop_value`. `m2vconceal_train/predvalues.py` prepares them for every realisation of the fold's training recordings:
  1. `m2vcrun -weights W` writes `pred_<name>.npz`;
  2. `m2vcdata -values pred_<name>.npz -values-key visible` writes `bits_<name>.npz`;
  3. `cache values` adds `prop_<name>.npy`. It requires the same pictures and the same S as `bits.npz`.

  `cache values` requires that every column the cache holds, except `prop_value`, equals `bits.npz` exactly for the cached pictures (flags, float16 planes, vectors, bits and the picture columns). So an archive from an `m2vcdata` with other tracker or feature code is refused.

  Each step is skipped when it is current for the same weights and the same `m2vcrun` and `m2vcdata` binaries (SHA-256 in `pred_<name>.json` and in the cache entry). A run refuses a value source whose realisations come from different weights.

```sh
$PY -m m2vconceal_train.predvalues --weights DATA/train/<run>/model.m2vcnn --name pred_<fold> --fold <fold>
$PY -m m2vconceal_train.train run --fold <fold> --width 24 --recurrent pred --values pred_<fold>
```

The PyTorch validation of a recurrent model uses `prop_value` from its value source, not from the model's own estimates as the Estimator does. So the epoch and the threshold of a recurrent run come from the Go end-to-end validation of `m2vconceal_train/goval.py`:

1. it exports candidate epochs (every `epochs/epoch-<e>.pt` by default; `best`, `top:K` or numbers);
2. it runs `m2vcrun` on every realisation of the run's training recordings;
3. it scores the inner validation (the same pictures as `train.py`, joined by bits row with pts and decode_index checked) with the same histograms and metrics, B2 and B3 included.

The epoch with the best Go AP inside S then becomes `model.m2vcnn`, with the Go best-F1 threshold. `result.json` gets `go_validated: true` and the Go metrics, and keeps the PyTorch ones under `pytorch`. `train run` does this after training for recurrent runs with a holdout (`--go-validate` / `--no-go-validate`). Early stopping of a recurrent run still follows its PyTorch AP, so it only bounds the candidate epochs; `--patience 0` makes every epoch of the schedule a candidate. One epoch of a fold with 10 training recordings (20 realisations, 12 `m2vcrun` processes of about 30 MB each) took 11 minutes. On a non-recurrent run, `--no-select` makes it an end-to-end check that should reproduce the PyTorch metrics.

```sh
$PY -m m2vconceal_train.goval --run DATA/train/<run> [--epochs all | best | top:K | <e> ...] [--workers 12] [--no-select]
```

### Model B

`train run --model B` trains model B on the input of feature schema 2 (34/20 without recurrence, 35/21 with it; see "Input of model B"). It needs the `pix` cache entries (`cache pix`) of the fold's training recordings, and trains and validates only on the pictures with `b_ok` (where the Estimator runs model B; elsewhere it falls back to model A). The run directory name starts with `B-`, `config.json` has `model: "B"`, and the weights header has `"model": "B"`. Without `--model`, or with `--model A`, a run is exactly as before (same initialisation, same batches); old configs without the field are model A. `dataset describe --model B` and `dataset check --model B` show the b_ok counts and compare the device features with NumPy.

`predvalues` and `goval` run weights of model B end to end: `m2vcrun -frame-weights W -frames - -weights A`, with the frames of `trim.ts` piped in by `m2vconceal_train.frames`. Model A, for the pictures where model B cannot run, is the fold's model A, which `--a-weights` must give (`--go-a-weights` for `train run --go-validate`): the embedded model A was trained on all recordings, the inner validation and the test included. Its digest is part of the staleness stamp, and for `goval` so are the cached pixel features of each realisation (the source `pix.npz` and the b_ok count). Each worker of a model B run is two processes (the decoder and `m2vcrun`), so `--workers` defaults to half that of model A (predvalues 3, goval 6). `goval` scores the b_ok pictures of the inner validation and reports `fallback_a`, the validation pictures that model A estimated (it should be 0).

```sh
$PY -m m2vconceal_train.train run --fold <fold> --model B --width 24 --epochs 30
$PY -m m2vconceal_train.goval --run DATA/train/B-<run> --no-select --a-weights DATA/train/<A run of the fold>/model.m2vcnn
```

### Parity with Go

`m2vconceal_train/goparity.py` runs `m2vcrun` with a run's `model.m2vcnn` on one realisation, dumping the network inputs and outputs of about 200 inner-validation pictures. It compares:

- PyTorch on the Go inputs against the Go p;
- the training features on the device against the Go inputs;
- the whole training pipeline against the Go p;
- the `visible` maps of `m2vcrun` against the dump, and its pictures against `bits.npz`.

For a recurrent run, the value channel and scalar differ by design: `m2vcrun` feeds back the model's own estimates. The features are then compared without them, and the pipeline runs with Go's values. The difference that the value source makes is reported as `value_drift_*` and does not fail the check. A model B run is compared on pictures with `b_ok`: `m2vcrun` gets the decoded frames (`-frames - -frame-weights`, `-dump-model B`) and `--a-weights`, the fold's model A, which is required; the training features come from the cached pixel features, and every chosen picture must have been produced by model B (`model_b_pictures`). Outputs go to `DATA/scratch/goparity/<run>/<rec_id>-r<k>/`.

```sh
$PY -m m2vconceal_train.goparity --run DATA/train/<run> --rec <rec_id> --k 0
$PY -m m2vconceal_train.goparity --run DATA/train/B-<run> --rec <rec_id> --k 0 --a-weights DATA/train/<A run of the fold>/model.m2vcnn
```

### Self-checks of the training tools

Each module has synthetic checks (temporary directories only, no recordings). They work without `DATA/registry.json`; those that need a registry install the fictional one of `registry.synthetic()`. When the file exists, the guard of `export.encode` reads it, so a malformed file fails the export self-test:

- `registry` checks the fold rules on the fictional registry and the validation of registry files;
- `export` checks the round trip, the guard against private details in the meta and `publish`;
- `cache` builds a synthetic realisation (picture selection, `verify`, value sources and the column guard, staleness);
- `train` runs real CPU training on a synthetic cache plus scripted runs (early stopping, best-epoch export with a public meta, schedule length, resume, Go selection, fold consensus, loss mask);
- `goval` checks scoring against the training histograms.

```sh
for m in registry export cache dataset train goval goparity predvalues frames features pipeline evaluate viz; do $PY -m m2vconceal_train.$m --selftest; done
```
