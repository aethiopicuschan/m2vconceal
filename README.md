# M2V Conceal

[![License: MIT](https://img.shields.io/badge/License-MIT-brightgreen?style=flat-square)](/LICENSE)
[![CI](https://github.com/aethiopicuschan/m2vconceal/actions/workflows/ci.yaml/badge.svg)](https://github.com/aethiopicuschan/m2vconceal/actions/workflows/ci.yaml)
[![codecov](https://codecov.io/gh/aethiopicuschan/m2vconceal/graph/badge.svg?token=MWZpiKG0k3)](https://codecov.io/gh/aethiopicuschan/m2vconceal)

M2V Conceal is a pure Go library that estimates, for every macroblock of a damaged MPEG-2 video picture, how visibly broken it will look after decoding. It is meant for tools that repair broadcast TS recordings with reception drops, such as [tsfixer](https://github.com/aethiopicuschan/tsfixer), so that they can decide where a repair is needed and how strong it must be.

It does not restore lost data. It only predicts where the decoder's error concealment, and the damage that motion compensation carries into later pictures, will be visible.

## Status

Under development. The API is not stable. The module embeds trained weights of model A (bitstream only, `internal/weights/data/model-a.m2vcnn`) and model B (bitstream and decoded frames, `internal/weights/data/model-b.m2vcnn`), so `New` needs no weights; `WithWeights` and `WithFrameWeights` replace them. The code contains the estimator with both models, the deterministic machinery (macroblock grids, reference tracking and damage propagation, baselines) and the tools that build training data and train the models.

## Usage

```sh
go get github.com/aethiopicuschan/m2vconceal
```

Create one `Estimator` per video stream and give it every picture in decode order. For each coded frame picture, pass the picture header syntax as [m2vsyntax](https://github.com/aethiopicuschan/m2vsyntax) takes it, the macroblock height, the time stamps and the slices with your verdict whether each arrived intact:

```go
e, err := m2vconceal.New() // or m2vconceal.New(m2vconceal.WithWeights(f))
if err != nil {
	return err // ErrNoModel or ErrInvalidWeights
}
for _, pic := range picturesInDecodeOrder {
	r, err := e.Estimate(&m2vconceal.Picture{
		Syntax:            pic.Syntax, // picture_coding_type, f_code, structure, flags, chroma format, mb_width
		MBHeight:          pic.MBHeight, // 68 for 1080 lines
		Height:            pic.VerticalSize,
		TopFieldFirst:     pic.TopFieldFirst,
		TemporalReference: pic.TemporalReference,
		FramePeriod:       3003, // 90 kHz ticks per frame at 29.97 frames per second
		PTS:               pic.PTS, // -1 if unknown
		DTS:               pic.DTS,
		Slices:            pic.Slices, // []m2vconceal.Slice{{Row, Data, Intact}}
	})
	if errors.Is(err, m2vconceal.ErrUnsupported) || errors.Is(err, m2vconceal.ErrInvalidPicture) {
		anchor := m2vconceal.AnchorUnknown
		switch pic.Syntax.CodingType {
		case m2vsyntax.PictureI, m2vsyntax.PictureP:
			anchor = m2vconceal.AnchorYes
		case m2vsyntax.PictureB:
			anchor = m2vconceal.AnchorNo
		}
		e.Skip(pic.PTS, pic.DTS, anchor) // the decoder still decodes it
		continue
	}
	broken := r.Visible.Mask(e.Threshold()) // one flag per macroblock, row by row
	share := r.Visible.Coverage(e.Threshold())
	_, _ = broken, share
}
```

- `Result.Visible` is the estimated probability, per macroblock, that it looks visibly broken after FFmpeg's concealment (mean absolute luminance difference from the undamaged stream above 8). It is 0 outside `Result.Reach`, the macroblocks the damage can reach at all; `Result.Lost` marks the macroblocks no intact slice covers. The maps are fresh for every picture. A picture without damage gets maps without values (`Values` is nil); `At`, `Mask` and `Coverage` treat them as zeros.
- `Estimate` leaves the estimator unchanged when it returns `ErrUnsupported` (field pictures, 4:2:2 and so on) or `ErrInvalidPicture`. Pass such pictures, and pictures whose picture header cannot be parsed, to `Skip` with `AnchorYes`, `AnchorNo` or `AnchorUnknown`, so that a reference picture of unknown content is tracked as broken. Do not pass pictures the decoder never decodes, such as those before the first sequence header or those lost entirely: the estimator notices a lost reference picture from the time stamps of the pictures after it. Call `Reset` once at a real discontinuity, before the first picture after it: after a splice, or after a part of the stream you do not pass because you cannot assess it. Start a new stream with a new `Estimator`, so that the leading B pictures of an open group of pictures at its start are treated as not displayed.
- `WithParallelism(n)` runs the network in `n` row bands on worker goroutines. An `Estimator` is not safe for concurrent use; use one per stream.
- `Result.Model` tells which model produced `Visible` and `Result.Threshold` its operating point; use `r.Visible.Mask(r.Threshold)` when you mix models. `Estimator.Threshold()` is that of model A.
- Pass pictures you know to be intact (no slice lost or cut out) to `EstimateIntact`. It gives the same results as `Estimate`, but while no damage can reach the picture (`Tracking()` is false) it does not parse it: in `BenchmarkUndamaged`, an undamaged picture of 1440x1080 takes about 0.02 ms, against 0.26 ms with `Estimate` and 0.97 ms with v0.1.0.
- If you repair a damaged reference picture otherwise than by trimming it (freezing it, or filling its lost macroblocks with copies), call `Repaired` right after it, so that the pictures predicted from it are estimated as predicted from the repaired picture. To decide after looking ahead, `Save` a checkpoint right after the picture and `Restore` it once you have decided.
- Model A sees only the bitstream, so it cannot tell when FFmpeg conceals a heavily damaged I picture from the surrounding pixels (after a change of scene), which looks broken. Do not rely on an estimate of no visible damage for an I picture that lost more than half of its macroblocks; see the package documentation.

### With decoded frames (model B)

If you also decode the stream with FFmpeg, pass each picture's decoded frame to `EstimateFrame` (and `SkipFrame` instead of `Skip`). Model B then looks at the frames of the picture and of its two reference pictures as well, for example the steps that concealment leaves at macroblock edges:

```go
e, err := m2vconceal.New() // model B from the module, or m2vconceal.WithFrameWeights(f)
// ...
if e.TakesFrames() {
	// Pictures still go in decode order: hold each one back until the decoder
	// has output its frame (pair them by PTS), about one anchor period.
	r, err := e.EstimateFrame(picture, &m2vconceal.Frame{
		Width: 1440, Height: 1080, // the visible size
		Y: y, Cb: cb, Cr: cr, // 8-bit 4:2:0, both fields interleaved, as FFmpeg outputs it
		YStride: yStride, CStride: cStride,
	})
	broken := r.Visible.Mask(r.Threshold) // r.Model is ModelA or ModelB
	_, _ = broken, err
}
```

- Model B runs for a displayed picture whose frame fits it and whose two reference pictures got frames too. Otherwise, with a nil frame, without model B weights, or after a reference picture passed to `Estimate`, `Skip` or `Reset`, the result is model A's, without an error. `Estimate` and `EstimateFrame` can be mixed.
- The estimator copies the frames of reference pictures (about 7 MB at 1440x1080) and never keeps yours.
- Model B learned FFmpeg's concealment (libavcodec MPEG-2, default error concealment); frames from other decoders are out of its training distribution.

The package documentation describes in detail what to pass in each case, including how a repair tool such as tsfixer maps its assessment of a stream to `Picture`, `Skip`, `Reset`, `EstimateIntact` and `Repaired`.

## Design overview

This section describes the intended design. Parts of it are not implemented yet.

### Input

Pictures are given one at a time in decode order. For each coded frame picture the caller passes:

- the picture header syntax (as used by [m2vsyntax](https://github.com/aethiopicuschan/m2vsyntax)), the macroblock height and the time stamps,
- the coded slices, each with the caller's verdict whether it arrived intact.

A macroblock is lost when no intact slice that parses without error covers it. Field pictures and chroma formats other than 4:2:0 are reported as unsupported. The caller passes such pictures with `Skip`, so that a skipped reference picture is tracked as one of unknown content, and uses `Reset` only for real discontinuities in the stream.

### State

The estimator keeps the state of the two most recent reference pictures (I or P), as the decoder does. From it, it derives how damage travels along motion vectors: which reference area each macroblock predicts from, how much of that area is damaged, and whether a picture refers to a reference that was lost or replaced.

### Models

- **Model A** uses the bitstream only. Its inputs are per-macroblock features (own loss, macroblock type and motion vectors, coded size, quantiser, damage propagated from the references) and per-picture scalars (picture type, fraction of lost rows, distance to the references, overall motion). A small fully convolutional network on the macroblock grid turns them into a map.
- **Model B** additionally uses the decoded frames of the picture and of its two reference pictures, for example steps at macroblock borders, texture, and differences between the picture and its reference pictures. It has the architecture of model A, takes model A's features plus these, and produces the result instead of model A wherever the frames are available (`EstimateFrame`); elsewhere model A's result is used.

Both models are small. They are evaluated in pure Go without CGO, and their weights are embedded in the module.

### Output

For every picture the estimator returns a map with one value per macroblock:

- an estimate of visible breakage between 0 and 1, which a threshold turns into a mask,
- the macroblocks lost in the picture itself.

Pictures without own loss and without propagated damage are skipped and return zero (maps without values).

### What "visible" means

The training labels are the difference between decoding the undamaged recording and decoding the damaged one after tsfixer's `trim` mode, with FFmpeg's (libavcodec) default error concealment at a pinned version. The estimate therefore describes how damage looks with that decoder and that repair. Other decoders conceal differently. Other repair modes (for example motion vector repair or freezing) change the picture again; `Repaired` lets the estimator follow them as far as the tracking of the damage goes, but the model has not seen what they look like.

### Baselines

Every model is compared against three deterministic baselines that use the same reference tracking:

1. every lost macroblock and every macroblock that predicts from a damaged area,
2. the area-weighted fraction of damaged reference samples,
3. the picture score of tsfixer's `auto` rule, carried along the propagation.

## Data policy

Broadcast recordings are copyrighted. This repository never contains recordings or anything derived from them, such as frames, crops, features, labels or statistics. Tests use synthetic bitstreams generated in the test code only. The trained weights contain model parameters only, no recording data.

The training pipeline reads recordings from a directory outside the repository. See [training/README.md](training/README.md).

Please do not attach recordings, or frames and screenshots taken from them, to issues or pull requests.

## Related packages

- [tsfixer](https://github.com/aethiopicuschan/tsfixer): repairs drops in TS recordings. It is the intended user of this library. M2V Conceal does not depend on it; only the training tools use its public `pkg/ts` package.
- [m2vsyntax](https://github.com/aethiopicuschan/m2vsyntax): parses MPEG-2 video slices into macroblocks.
