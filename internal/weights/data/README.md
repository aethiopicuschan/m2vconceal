# Embedded weights

This directory is embedded into the module by `internal/weights` (`//go:embed data`).

`model-a.m2vcnn`, when present, holds the weights of model A in the `M2VCNN` version 1 format (see `internal/nn` and the "Models A and B and their weights files" section of `training/README.md`). `m2vconceal.New` loads it when no weights are given with `WithWeights`. Without it, `New` returns `ErrNoModel`.

`model-b.m2vcnn`, when present, holds the weights of model B (header `"model": "B"`, feature schema 2), which takes the decoded frames besides the bitstream. `m2vconceal.New` loads it when no weights are given with `WithFrameWeights`; `Estimator.EstimateFrame` uses it. It is optional: without it, `EstimateFrame` gives the results of model A.

The files are written by the training tools (`training/m2vconceal_train/export.py`, `export publish`). They hold model parameters only, no recording data. The JSON header of each records the feature schema, the numbers of input channels and scalars, the operating threshold and, under `meta`, how it was trained: a description of the training data with counts only (recordings, networks, training pictures), the decoder version, the tsfixer commit, the fold (`all`, and the fold runs by index), the hyperparameters, the git commit and the creation date. It names no recording, programme, broadcaster, fold or run; the export refuses a meta that would.

This README is always present, so that the embed pattern matches even when no model is published.
