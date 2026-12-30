// Package feature computes the input of the estimator's network for a
// picture: per-macroblock channels and per-picture scalars, from what the
// bitstream tells (internal/grid), the reference tracking (internal/state)
// and the activity of baseline 3 (internal/baseline).
//
// This package is the source of truth of feature schema 1. The training
// tools reproduce it in Python from the columns of m2vcdata's archive
// (training/m2vconceal_train/features.py). Values that the archive stores as
// half precision numbers (Frac, Max, the Src fields and PropValue) are
// rounded to half precision here too, and the means of the scalars are
// computed in float64 and rounded to float32 once, so that both sides agree
// up to float32 rounding.
//
// The activity scalar needs baseline.Auto, which follows the reference
// pictures in its own way: the caller holds an Auto beside its
// state.Tracker, passes every picture that it passes to Tracker.Step to
// Auto.Score first, in decode order, and resets both together. Pictures
// passed to Tracker.Skip are not scored, as m2vcdata does not score them.
//
// The input of a model is laid out by a Layout: LayoutA is schema 1 as
// Compute writes it; LayoutB (feature schema 2, model B) inserts the pixel
// features of internal/pixel before the recurrent tail (Layout.Assemble).
// Schema 1 itself does not change.
package feature

import (
	"errors"
	"fmt"
	"math"

	"github.com/aethiopicuschan/m2vsyntax"

	"github.com/aethiopicuschan/m2vconceal/internal/f16"
	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/internal/state"
)

const (
	// Schema is the version of the features. A model is trained for one
	// schema.
	Schema = 1
	// Channels is the number of per-macroblock channels. A model without
	// recurrence uses the first Channels-1 of them.
	Channels = 22
	// Scalars is the number of per-picture scalars. A model without
	// recurrence uses the first Scalars-1 of them.
	Scalars = 17
)

// The per-macroblock channels, in the order of the input.
const (
	// ChannelLost is 1 for a lost macroblock (Output.Lost).
	ChannelLost = iota
	// ChannelReachOnly is 1 for a macroblock that the damage reaches and
	// that is not lost.
	ChannelReachOnly
	// ChannelFrac is Output.Frac, rounded to half precision.
	ChannelFrac
	// ChannelMax is Output.Max, rounded to half precision.
	ChannelMax
	// ChannelIntra is 1 for an intra coded macroblock.
	ChannelIntra
	// ChannelSkipped is 1 for a skipped macroblock.
	ChannelSkipped
	// ChannelCoded is 1 for a macroblock with coded blocks.
	ChannelCoded
	// ChannelForward is 1 for forward prediction.
	ChannelForward
	// ChannelBackward is 1 for backward prediction.
	ChannelBackward
	// ChannelField is 1 for field or dual prime prediction.
	ChannelField
	// ChannelForwardX and ChannelForwardY are ssign of the forward frame
	// vector (grid.FrameVectors) in pixels; ChannelBackwardX and
	// ChannelBackwardY that of the backward one. ssign(u) is u/(|u|+8).
	ChannelForwardX
	ChannelForwardY
	ChannelBackwardX
	ChannelBackwardY
	// ChannelVectorDiff is ssign of the difference between the vectors of
	// the two fields (grid.FrameVectors) in pixels.
	ChannelVectorDiff
	// ChannelBits is log2(1+Bits)/16, with Bits capped at 32767 as the
	// archive stores it.
	ChannelBits
	// ChannelQuantiser is the quantiser_scale_code of the row of the
	// macroblock (grid.Grid.Quantiser) / 31.
	ChannelQuantiser
	// ChannelSrcMotion is r/(r+8) of Output.SrcMotion rounded to half
	// precision, r.
	ChannelSrcMotion
	// ChannelSrcIntra is Output.SrcIntra.
	ChannelSrcIntra
	// ChannelSrcLost is Output.SrcLost.
	ChannelSrcLost
	// ChannelSrcDamage is Output.SrcDamage, rounded to half precision.
	ChannelSrcDamage
	// ChannelPropValue is Output.PropValue, rounded to half precision. Only
	// recurrent models use it.
	ChannelPropValue
)

// The per-picture scalars, in the order of the input.
const (
	// ScalarI, ScalarP and ScalarB are the picture coding type, one-hot.
	ScalarI = iota
	ScalarP
	ScalarB
	// ScalarLost is the share of lost macroblocks.
	ScalarLost
	// ScalarReach is the share of macroblocks that the damage reaches, lost
	// ones included (Output.Reach).
	ScalarReach
	// ScalarMisrefForward and ScalarMisrefBackward are Output.Misref.
	ScalarMisrefForward
	ScalarMisrefBackward
	// ScalarDistanceForward and ScalarDistanceBackward are
	// min(|Output.Distance|, 127)/8.
	ScalarDistanceForward
	ScalarDistanceBackward
	// ScalarActivity is log2(1+activity)/8 of the baseline 3 activity.
	ScalarActivity
	// ScalarActivityKnown is 1 if the activity is known.
	ScalarActivityKnown
	// ScalarIntra is the share of intra coded macroblocks among the intact
	// ones, 0 if there are none.
	ScalarIntra
	// ScalarBits is the mean of log2(1+Bits) over the intact macroblocks,
	// divided by 16; 0 if there are none.
	ScalarBits
	// ScalarQuantiser is the mean quantiser_scale_code of the rows that have
	// one, divided by 31; 0 if there are none.
	ScalarQuantiser
	// ScalarSrcUnknown is 1 if Output.SrcUnknown.
	ScalarSrcUnknown
	// ScalarSrcDamage is the mean of ChannelSrcDamage over the picture.
	ScalarSrcDamage
	// ScalarPropValue is the mean of ChannelPropValue over the picture. Only
	// recurrent models use it.
	ScalarPropValue
)

// ChannelNames are the names of the channels, as the Python side names
// them.
var ChannelNames = [Channels]string{
	"lost", "reach_only", "frac", "max", "intra", "skipped", "coded", "fwd", "bwd", "field",
	"mvf_x", "mvf_y", "mvb_x", "mvb_y", "mvdiff", "bits", "quant",
	"src_motion", "src_intra", "src_lost", "src_damage", "prop_value",
}

// ScalarNames are the names of the scalars, as the Python side names them.
var ScalarNames = [Scalars]string{
	"type_i", "type_p", "type_b", "lost_share", "reach_share", "misref_fwd", "misref_bwd",
	"distance_fwd", "distance_bwd", "activity", "activity_known", "intra_share", "bits_mean",
	"quant_mean", "src_unknown", "src_damage_mean", "prop_value_mean",
}

// ErrSize reports buffers or an Output whose size does not match the grid.
var ErrSize = errors.New("feature: size does not match the grid")

// Picture is what Compute needs to know about a picture besides its grid and
// what the tracker tells about it.
type Picture struct {
	// CodingType is picture_coding_type.
	CodingType m2vsyntax.PictureCodingType
	// Activity and ActivityKnown are those that baseline.Auto.Score returns
	// for the picture.
	Activity      int64
	ActivityKnown bool
}

// MaxBits is the greatest size of a macroblock that the features count, the
// cap of the archive's int16 column.
const MaxBits = 1<<15 - 1

// Compute fills x with the channels of the picture, channel by channel and
// row by row within a channel (x[(c*Height+row)*Width+column]), and s with
// its scalars. g is the grid of the picture and o what Tracker.Step returned
// for it. x must hold Channels*Width*Height values and s Scalars values;
// every value is written. It returns an error that wraps ErrSize if a
// buffer or a slice of o does not match the grid.
func Compute(g *grid.Grid, o *state.Output, p Picture, x []float32, s []float32) (err error) {
	n := g.Width * g.Height
	if err = check(g, o, n, len(x), len(s)); err != nil {
		return
	}
	plane := func(c int) (v []float32) {
		v = x[c*n : (c+1)*n]
		return
	}
	lost, reachOnly, frac, maxs := plane(ChannelLost), plane(ChannelReachOnly), plane(ChannelFrac), plane(ChannelMax)
	srcMotion, srcIntra, srcLost := plane(ChannelSrcMotion), plane(ChannelSrcIntra), plane(ChannelSrcLost)
	srcDamage, propValue := plane(ChannelSrcDamage), plane(ChannelPropValue)
	var lostCount, reachCount, intact, intra int
	var bits, damage, value float64
	for i := range g.MBs {
		mb := &g.MBs[i]
		row := i / g.Width
		lost[i] = flag(o.Lost[i])
		reachOnly[i] = flag(o.Reach[i] && !o.Lost[i])
		frac[i] = f16.Round(o.Frac[i])
		maxs[i] = f16.Round(o.Max[i])
		r := f16.Round(o.SrcMotion[i])
		srcMotion[i] = r / (r + 8)
		srcIntra[i] = o.SrcIntra[i]
		srcLost[i] = o.SrcLost[i]
		srcDamage[i] = f16.Round(o.SrcDamage[i])
		propValue[i] = f16.Round(o.PropValue[i])
		damage += float64(srcDamage[i])
		value += float64(propValue[i])
		if o.Lost[i] {
			lostCount++
		}
		if o.Reach[i] {
			reachCount++
		}
		syntax(x, n, i, mb, o.Lost[i], g.Quantiser[row])
		if o.Lost[i] {
			continue
		}
		intact++
		if mb.Intra {
			intra++
		}
		bits += math.Log2(1 + float64(min(mb.Bits, MaxBits)))
	}
	quantiser, rows := 0, 0
	for _, q := range g.Quantiser {
		if q != 0 {
			quantiser += int(q)
			rows++
		}
	}
	clear(s)
	switch p.CodingType {
	case m2vsyntax.PictureI:
		s[ScalarI] = 1
	case m2vsyntax.PictureP:
		s[ScalarP] = 1
	case m2vsyntax.PictureB:
		s[ScalarB] = 1
	}
	s[ScalarLost] = share(lostCount, n)
	s[ScalarReach] = share(reachCount, n)
	s[ScalarMisrefForward] = flag(o.Misref[m2vsyntax.Forward])
	s[ScalarMisrefBackward] = flag(o.Misref[m2vsyntax.Backward])
	s[ScalarDistanceForward] = float32(min(abs(o.Distance[m2vsyntax.Forward]), state.MaxDistance)) / 8
	s[ScalarDistanceBackward] = float32(min(abs(o.Distance[m2vsyntax.Backward]), state.MaxDistance)) / 8
	s[ScalarActivity] = float32(math.Log2(1+float64(max(p.Activity, 0))) / 8)
	s[ScalarActivityKnown] = flag(p.ActivityKnown)
	s[ScalarIntra] = share(intra, intact)
	if intact > 0 {
		s[ScalarBits] = float32(bits / float64(intact) / 16)
	}
	if rows > 0 {
		s[ScalarQuantiser] = float32(float64(quantiser) / float64(rows) / 31)
	}
	s[ScalarSrcUnknown] = flag(o.SrcUnknown)
	if n > 0 {
		s[ScalarSrcDamage] = float32(damage / float64(n))
		s[ScalarPropValue] = float32(value / float64(n))
	}
	return
}

// syntax fills the syntax channels of macroblock i, all 0 for a lost one.
func syntax(x []float32, n int, i int, mb *grid.MB, lost bool, quantiser uint8) {
	var v [ChannelQuantiser - ChannelIntra + 1]float32
	if !lost {
		mv, diff := grid.FrameVectors(mb)
		v = [...]float32{
			flag(mb.Intra), flag(mb.Skipped), flag(mb.Coded), flag(mb.Forward), flag(mb.Backward),
			flag(mb.Prediction == m2vsyntax.FieldPrediction || mb.Prediction == m2vsyntax.DualPrime),
			ssign(float32(mv[0]) / 2), ssign(float32(mv[1]) / 2), ssign(float32(mv[2]) / 2), ssign(float32(mv[3]) / 2),
			ssign(float32(diff) / 2),
			float32(math.Log2(1+float64(min(mb.Bits, MaxBits))) / 16),
			float32(quantiser) / 31,
		}
	}
	for j, value := range v {
		x[(ChannelIntra+j)*n+i] = value
	}
}

// check returns an error if the sizes do not match the grid of n
// macroblocks.
func check(g *grid.Grid, o *state.Output, n int, xLen int, sLen int) (err error) {
	var detail string
	switch {
	case len(g.MBs) != n || len(g.Quantiser) != g.Height:
		detail = fmt.Sprintf("grid of %d macroblocks and %d rows for %dx%d", len(g.MBs), len(g.Quantiser), g.Width, g.Height)
	case xLen != Channels*n:
		detail = fmt.Sprintf("%d channel values for %d macroblocks", xLen, n)
	case sLen != Scalars:
		detail = fmt.Sprintf("%d scalars", sLen)
	default:
		for _, l := range []int{len(o.Lost), len(o.Reach), len(o.Frac), len(o.Max), len(o.SrcMotion), len(o.SrcIntra), len(o.SrcLost), len(o.SrcDamage), len(o.PropValue)} {
			if l != n {
				detail = fmt.Sprintf("output of %d values for %d macroblocks", l, n)
				break
			}
		}
		if detail == "" {
			return
		}
	}
	err = errors.Join(ErrSize, errors.New(detail))
	return
}

// ssign maps u to (-1, 1): u/(|u|+8).
func ssign(u float32) (v float32) {
	v = u / (float32(math.Abs(float64(u))) + 8)
	return
}

// share returns count/total in float64, rounded to float32, or 0 if total
// is 0.
func share(count int, total int) (v float32) {
	if total > 0 {
		v = float32(float64(count) / float64(total))
	}
	return
}

// flag returns 1 if set and 0 else.
func flag(set bool) (v float32) {
	if set {
		v = 1
	}
	return
}

// abs returns the magnitude of v.
func abs(v int) (m int) {
	m = max(v, -v)
	return
}
