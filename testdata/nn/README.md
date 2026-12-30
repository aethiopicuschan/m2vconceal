# Parity fixtures of models A and B

Synthetic fixtures that check that the Go inference (`internal/nn`) computes the same outputs as the PyTorch models (`training/m2vconceal_train/model.py`). Models A and B have the same architecture; the cases of kind B have the header `"model": "B"`, feature schema 2 and the input sizes of model B (34 channels and 20 scalars without recurrence, 35 and 21 with it). The weights are random and the inputs are random numbers; nothing here comes from a recording.

`training/m2vconceal_train/gen_nn_fixtures.py` writes every file with fixed seeds. Run it from `training/`:

```sh
~/tmp/m2vconceal-venv/bin/python -m m2vconceal_train.gen_nn_fixtures          # rewrite the files
~/tmp/m2vconceal-venv/bin/python -m m2vconceal_train.gen_nn_fixtures --check  # compare with them
```

`internal/nn/fixture_test.go` reads them and requires the Go output (the logits z and p) to match within 1e-5 absolute.

## Files

- `fixtures.json`: the manifest. Per case: `name`, the model kind `model` (`A` or `B`), the weights file `weights`, the data file `data`, the grid size `height` and `grid_width` in macroblocks, the number of `samples`, and `arrays`, the arrays of the data file with `name`, NumPy `dtype`, `shape` (samples first) and byte `offset`.
- `<case>.m2vcnn`: the weights file in the `M2VCNN` version 1 format (see `internal/nn` and `training/m2vconceal_train/export.py`).
- `headers.json`: JSON headers that the Go loader (`internal/nn/weights_test.go`) and `export.decode` (`export --selftest`) must both accept or both reject. `values` is the number of float32 values of the model of the headers (Cin 3, S 2, C 5, dilations 1, 2); each case has a `name`, the raw `header` text and `valid`. Each invalid case changes one thing of the valid header.
- `<case>.bin`: the arrays concatenated without padding, little endian, in this order:
  - `x` `<f2` [N,Cin,H,W]: the input channels, drawn as float16 values to keep the files small;
  - `s` `<f4` [N,S]: the scalars;
  - `mask` `|u1` [N,H,W]: 1 where the output is kept;
  - `z` `<f4` [N,H,W]: the logits;
  - `p` `<f4` [N,H,W]: sigmoid(z) * mask.

## Cases

| case | model | Cin | S | C | dilations | grid (W x H) | samples |
|------|-------|-----|---|---|-----------|--------------|---------|
| c8-9x7 | A | 21 | 16 | 8 | 1, 2 | 9 x 7 | 3 |
| c24-9x7 | A | 22 | 17 | 24 | 1, 2, 4, 8, 16, 1 | 9 x 7 | 2 |
| c10-5x13 | A | 22 | 17 | 10 | 1, 3, 1 | 5 x 13 | 2 |
| c24-90x68 | A | 21 | 16 | 24 | 1, 2, 4, 8, 16, 1 | 90 x 68 | 1 |
| b8-9x7 | B | 34 | 20 | 8 | 1, 2 | 9 x 7 | 2 |
| b24-9x7 | B | 35 | 21 | 24 | 1, 2, 4, 8, 16, 1 | 9 x 7 | 2 |

The weights are uniform within ±1.6/sqrt(fan-in) (biases ±1/sqrt(fan-in)), and the head bias is shifted so that the mean logit of each case is 0, which spreads the logits over a few units.

The weights of the B cases are also the random model B weights of the tests and benchmarks of `Estimator.EstimateFrame` in the root package and of `training/cmd/m2vcrun`.
