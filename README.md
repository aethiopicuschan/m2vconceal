# M2V Conceal

[![License: MIT](https://img.shields.io/badge/License-MIT-brightgreen?style=flat-square)](/LICENSE)
[![CI](https://github.com/aethiopicuschan/m2vconceal/actions/workflows/ci.yaml/badge.svg)](https://github.com/aethiopicuschan/m2vconceal/actions/workflows/ci.yaml)
[![codecov](https://codecov.io/gh/aethiopicuschan/m2vconceal/graph/badge.svg?token=MWZpiKG0k3)](https://codecov.io/gh/aethiopicuschan/m2vconceal)

M2V Conceal is a pure Go library that estimates, for every macroblock of a damaged MPEG-2 video picture, how visibly broken it will look after decoding. It is meant for tools that repair broadcast TS recordings with reception drops, such as [tsfixer](https://github.com/aethiopicuschan/tsfixer), so that they can decide where a repair is needed and how strong it must be.

It does not restore lost data. It only predicts where the decoder's error concealment, and the damage that motion compensation carries into later pictures, will be visible.

## Status

Under development. The API is not stable and no trained model is published yet: until one is embedded, `New` returns `ErrNoModel` unless weights are given with `WithWeights`. The code contains the estimator with model A (bitstream only), the deterministic machinery (macroblock grids, reference tracking and damage propagation, baselines) and the tools that build training data and train the model.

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

- `Result.Visible` is the estimated probability, per macroblock, that it looks visibly broken after FFmpeg's concealment (mean absolute luminance difference from the undamaged stream above 8). It is 0 outside `Result.Reach`, the macroblocks the damage can reach at all; `Result.Lost` marks the macroblocks no intact slice covers. The maps are fresh for every picture.
- `Estimate` leaves the estimator unchanged when it returns `ErrUnsupported` (field pictures, 4:2:2 and so on) or `ErrInvalidPicture`. Pass such pictures, and pictures whose picture header cannot be parsed, to `Skip` with `AnchorYes`, `AnchorNo` or `AnchorUnknown`, so that a reference picture of unknown content is tracked as broken. Do not pass pictures the decoder never decodes, such as those before the first sequence header or those lost entirely: the estimator notices a lost reference picture from the time stamps of the pictures after it. Call `Reset` once at a real discontinuity, before the first picture after it: after a splice, or after a part of the stream you do not pass because you cannot assess it. Start a new stream with a new `Estimator`, so that the leading B pictures of an open group of pictures at its start are treated as not displayed.
- `WithParallelism(n)` runs the network in `n` row bands on worker goroutines. An `Estimator` is not safe for concurrent use; use one per stream.

The package documentation describes in detail what to pass in each case, including how a repair tool such as tsfixer maps its assessment of a stream to `Picture`, `Skip` and `Reset`.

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
- **Model B** additionally uses the decoded picture, for example discontinuities at macroblock borders and differences between the reference pictures, and refines the result of Model A.

Both models are small. They are evaluated in pure Go without CGO, and their weights will be embedded in the module.

### Output

For every picture the estimator returns a map with one value per macroblock:

- an estimate of visible breakage between 0 and 1, which a threshold turns into a mask,
- the macroblocks lost in the picture itself.

Pictures without own loss and without propagated damage are skipped and return zero.

### What "visible" means

The training labels are the difference between decoding the undamaged recording and decoding the damaged one after tsfixer's `trim` mode, with FFmpeg's (libavcodec) default error concealment at a pinned version. The estimate therefore describes how damage looks with that decoder and that repair. Other decoders conceal differently, and other repair modes (for example motion vector repair or freezing) change the picture again.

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
