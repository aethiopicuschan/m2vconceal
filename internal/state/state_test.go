package state_test

import (
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/internal/state"
)

// period is the frame period at 29.97 frames per second.
const period = 3003

// at returns the time stamp of frame n, counted from an arbitrary origin.
func at(n int64) (ts int64) {
	ts = (1000 + n) * period
	return
}

// mv returns a motion vector.
func mv(x int16, y int16) (v m2vsyntax.MotionVector) {
	v = m2vsyntax.MotionVector{X: x, Y: y}
	return
}

// still is a macroblock predicted forward with a zero vector.
var still = grid.MB{Forward: true, Prediction: m2vsyntax.FramePrediction}

// stillBoth is a macroblock predicted from both directions with zero vectors.
var stillBoth = grid.MB{Forward: true, Backward: true, Prediction: m2vsyntax.FramePrediction}

// lost is a lost macroblock.
var lost = grid.MB{Lost: true}

// frameMB returns a frame predicted macroblock with one vector.
func frameMB(s int, v m2vsyntax.MotionVector) (mb grid.MB) {
	mb.Prediction = m2vsyntax.FramePrediction
	mb.Forward, mb.Backward = s == m2vsyntax.Forward, s == m2vsyntax.Backward
	mb.Vectors[0][s] = v
	return
}

// fieldMB returns a field predicted macroblock of one direction.
func fieldMB(s int, top m2vsyntax.MotionVector, topSelect uint8, bottom m2vsyntax.MotionVector, bottomSelect uint8) (mb grid.MB) {
	mb.Prediction = m2vsyntax.FieldPrediction
	mb.Forward, mb.Backward = s == m2vsyntax.Forward, s == m2vsyntax.Backward
	mb.Vectors[0][s], mb.Vectors[1][s] = top, bottom
	mb.FieldSelect[0][s], mb.FieldSelect[1][s] = topSelect, bottomSelect
	return
}

// newGrid returns a grid of the given macroblocks, row by row, with its
// counts filled in.
func newGrid(width int, height int, mbs ...grid.MB) (g *grid.Grid) {
	g = &grid.Grid{Width: width, Height: height, MBs: mbs, Quantiser: make([]uint8, height)}
	for row := range height {
		rowLost := false
		for _, mb := range mbs[row*width : (row+1)*width] {
			if mb.Lost {
				rowLost = true
			} else {
				g.Intact++
			}
		}
		if rowLost {
			g.LostRows++
		}
	}
	return
}

// uniform returns a grid of width by height copies of mb.
func uniform(width int, height int, mb grid.MB) (g *grid.Grid) {
	mbs := make([]grid.MB, width*height)
	for i := range mbs {
		mbs[i] = mb
	}
	g = newGrid(width, height, mbs...)
	return
}

func TestFootprint(t *testing.T) {
	t.Parallel()

	const width, height = 4, 3
	f, b := m2vsyntax.Forward, m2vsyntax.Backward
	dualPrime := grid.MB{Forward: true, Prediction: m2vsyntax.DualPrime}
	dualPrime.Vectors[0][f] = mv(2, -2)
	testcases := []struct {
		name        string
		mb          grid.MB
		column, row int
		s, half     int
		want        []state.Cell
	}{
		{
			name: "zero vector", mb: still, column: 1, row: 1, s: f,
			want: []state.Cell{{1, 1, 1}},
		},
		{
			name: "half sample to the right reads 17 columns", mb: frameMB(f, mv(1, 0)), column: 1, row: 1, s: f,
			want: []state.Cell{{1, 1, 16.0 / 17}, {2, 1, 1.0 / 17}},
		},
		{
			name: "half sample up and left rounds down", mb: frameMB(b, mv(-1, -1)), column: 1, row: 1, s: b,
			want: []state.Cell{{0, 0, 1.0 / 289}, {1, 0, 16.0 / 289}, {0, 1, 16.0 / 289}, {1, 1, 256.0 / 289}},
		},
		{
			name: "whole samples", mb: frameMB(f, mv(8, -6)), column: 2, row: 1, s: f,
			want: []state.Cell{{2, 0, 36.0 / 256}, {3, 0, 12.0 / 256}, {2, 1, 156.0 / 256}, {3, 1, 52.0 / 256}},
		},
		{
			name: "clamped at the bottom right", mb: frameMB(f, mv(10, 7)), column: 3, row: 2, s: f,
			want: []state.Cell{{3, 2, 1}},
		},
		{
			name: "clamped at the left", mb: frameMB(f, mv(-40, -20)), column: 0, row: 1, s: f,
			want: []state.Cell{{0, 0, 10.0 / 16}, {0, 1, 6.0 / 16}},
		},
		{
			name: "clamped beyond the top", mb: frameMB(f, mv(0, -100)), column: 2, row: 1, s: f,
			want: []state.Cell{{2, 0, 1}},
		},
		{
			name: "field, top, same parity", mb: fieldMB(f, mv(0, 0), 0, mv(0, 0), 1), column: 1, row: 1, s: f, half: 0,
			want: []state.Cell{{1, 1, 1}},
		},
		{
			name: "field, top from bottom field, half line up", mb: fieldMB(f, mv(0, -3), 1, mv(0, 0), 0), column: 1, row: 1, s: f, half: 0,
			want: []state.Cell{{1, 0, 2.0 / 9}, {1, 1, 7.0 / 9}},
		},
		{
			name: "field, bottom from top field, half line down", mb: fieldMB(b, mv(0, 0), 0, mv(0, 5), 0), column: 1, row: 1, s: b, half: 1,
			want: []state.Cell{{1, 1, 6.0 / 9}, {1, 2, 3.0 / 9}},
		},
		{
			name: "field, bottom, clamped to the last field line", mb: fieldMB(f, mv(0, 0), 0, mv(0, 6), 1), column: 0, row: 2, s: f, half: 1,
			want: []state.Cell{{0, 2, 1}},
		},
		{
			name: "field, top, clamped to the first field line", mb: fieldMB(f, mv(3, -4), 0, mv(0, 0), 0), column: 0, row: 0, s: f, half: 0,
			want: []state.Cell{{0, 0, 15.0 / 17}, {1, 0, 2.0 / 17}},
		},
		{
			name: "dual prime, top field from top field", mb: dualPrime, column: 1, row: 1, s: f, half: 0,
			want: []state.Cell{{1, 0, 15.0 / 128}, {2, 0, 1.0 / 128}, {1, 1, 105.0 / 128}, {2, 1, 7.0 / 128}},
		},
		{
			name: "dual prime, bottom field from bottom field", mb: dualPrime, column: 1, row: 1, s: f, half: 1,
			want: []state.Cell{{1, 0, 15.0 / 128}, {2, 0, 1.0 / 128}, {1, 1, 105.0 / 128}, {2, 1, 7.0 / 128}},
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			got := state.Footprint(tc.mb, tc.column, tc.row, tc.s, tc.half, width, height)
			assert.Len(t, got, len(tc.want))
			sum := 0.0
			for i := range min(len(got), len(tc.want)) {
				assert.Equal(t, tc.want[i].Column, got[i].Column)
				assert.Equal(t, tc.want[i].Row, got[i].Row)
				assert.InDelta(t, tc.want[i].Weight, got[i].Weight, 1e-12)
				sum += got[i].Weight
			}
			assert.InDelta(t, 1, sum, 1e-12)
		})
	}
}

func TestHalves(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name       string
		prediction m2vsyntax.Prediction
		want       int
	}{
		{name: "frame", prediction: m2vsyntax.FramePrediction, want: 1},
		{name: "field", prediction: m2vsyntax.FieldPrediction, want: 2},
		{name: "dual prime", prediction: m2vsyntax.DualPrime, want: 2},
		{name: "none", prediction: m2vsyntax.NoPrediction, want: 1},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			assert.Equal(t, tc.want, state.Halves(grid.MB{Prediction: tc.prediction}))
		})
	}
}

// The damage of the reference picture of TestStep_Propagation, 4 by 3
// macroblocks. The score of the macroblock at the top left does not count, as
// the damage does not reach it.
var (
	refReach = []bool{
		false, true, true, false,
		true, false, false, true,
		false, false, false, false,
	}
	refFrac = []float32{
		0, 0.5, 1, 0,
		0.25, 0, 0, 0.75,
		0, 0, 0, 0,
	}
	refScore = []float32{
		9, 3, 5, 0,
		2, 0, 0, 7,
		0, 0, 0, 0,
	}
)

func TestStep_Propagation(t *testing.T) {
	t.Parallel()

	field := fieldMB(m2vsyntax.Forward, mv(0, 0), 0, mv(-32, 0), 1)
	g := newGrid(4, 3,
		lost, grid.MB{Intra: true, Coded: true}, frameMB(m2vsyntax.Forward, mv(-1, -1)), still,
		frameMB(m2vsyntax.Forward, mv(0, -8)), field, grid.MB{Skipped: true, Forward: true, Prediction: m2vsyntax.FramePrediction}, still,
		frameMB(m2vsyntax.Forward, mv(0, -16)), grid.MB{Intra: true, Coded: true}, lost, still,
	)
	tracker := state.New()
	tracker.Push(at(2), at(-1), 4, 3, refReach, refFrac, refScore)
	o := tracker.Step(state.Picture{Grid: g, CodingType: m2vsyntax.PictureP, PTS: at(5), DTS: at(2), FramePeriod: period, Score: 2.5})
	assert.True(t, o.Displayed)
	assert.Equal(t, [2]bool{}, o.Misref)
	assert.Equal(t, [2]int{3, 0}, o.Distance)
	testcases := []struct {
		name        string
		column, row int
		reach       bool
		frac, max   float32
		score       float32
	}{
		{name: "lost", column: 0, row: 0, reach: true, frac: 1, max: 1, score: 2.5},
		{name: "intra", column: 1, row: 0},
		{name: "half sample up and left, clamped at the top", column: 2, row: 0, reach: true, frac: (0.5 + 16) / 17, max: 1, score: 5},
		{name: "undamaged reference", column: 3, row: 0},
		{name: "score only where the damage reaches", column: 0, row: 1, reach: true, frac: 0.75 * 0.25, max: 0.25, score: 2},
		{name: "field halves are averaged", column: 1, row: 1, reach: true, frac: 0.25 / 2, max: 0.25, score: 2},
		{name: "skipped", column: 2, row: 1},
		{name: "zero vector on damage", column: 3, row: 1, reach: true, frac: 0.75, max: 0.75, score: 7},
		{name: "half a macroblock up", column: 0, row: 2, reach: true, frac: 0.125, max: 0.25, score: 2},
		{name: "intra in the last row", column: 1, row: 2},
		{name: "lost in the last row", column: 2, row: 2, reach: true, frac: 1, max: 1, score: 2.5},
		{name: "undamaged in the last row", column: 3, row: 2},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			i := tc.row*4 + tc.column
			assert.Equal(t, g.MBs[i].Lost, o.Lost[i])
			assert.Equal(t, tc.reach, o.Reach[i])
			assert.InDelta(t, tc.frac, o.Frac[i], 1e-6)
			assert.InDelta(t, tc.max, o.Max[i], 1e-6)
			assert.InDelta(t, tc.score, o.Score[i], 1e-6)
		})
	}
}

func TestStep_Bidirectional(t *testing.T) {
	t.Parallel()

	// The older reference is damaged everywhere with a score of 4, the
	// newer one only in its right half with a score of 6.
	older := func() (reach []bool, frac []float32, score []float32) {
		reach, frac, score = []bool{true, true}, []float32{1, 1}, []float32{4, 4}
		return
	}
	newer := func() (reach []bool, frac []float32, score []float32) {
		reach, frac, score = []bool{false, true}, []float32{0, 0.5}, []float32{0, 6}
		return
	}
	testcases := []struct {
		name   string
		mb     grid.MB
		pts    int64
		misref [2]bool
		reach  bool
		frac   float32
		max    float32
		score  float32
	}{
		{name: "both directions", mb: stillBoth, pts: at(3), reach: true, frac: 0.5, max: 1, score: 4},
		{name: "forward", mb: frameMB(m2vsyntax.Forward, mv(0, 0)), pts: at(3), reach: true, frac: 1, max: 1, score: 4},
		{name: "backward", mb: frameMB(m2vsyntax.Backward, mv(0, 0)), pts: at(3), reach: false, frac: 0, max: 0, score: 0},
		{name: "backward, half sample right", mb: frameMB(m2vsyntax.Backward, mv(1, 0)), pts: at(3), reach: true, frac: 0.5 / 17, max: 0.5, score: 6},
		{
			name: "after the newer reference: both wrong", mb: frameMB(m2vsyntax.Backward, mv(0, 0)), pts: at(7),
			misref: [2]bool{true, true}, reach: true, frac: 1, max: 1, score: state.UnknownScore,
		},
		{
			name: "both directions, after the newer reference", mb: stillBoth, pts: at(7),
			misref: [2]bool{true, true}, reach: true, frac: 1, max: 1, score: state.UnknownScore,
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			tracker := state.New()
			reach, frac, score := older()
			tracker.Push(at(2), at(-1), 2, 1, reach, frac, score)
			reach, frac, score = newer()
			tracker.Push(at(5), at(2), 2, 1, reach, frac, score)
			o := tracker.Step(state.Picture{Grid: newGrid(2, 1, tc.mb, tc.mb), CodingType: m2vsyntax.PictureB, PTS: tc.pts, DTS: tc.pts, FramePeriod: period})
			assert.True(t, o.Displayed)
			assert.Equal(t, tc.misref, o.Misref)
			assert.Equal(t, tc.reach, o.Reach[0])
			assert.InDelta(t, tc.frac, o.Frac[0], 1e-6)
			assert.InDelta(t, tc.max, o.Max[0], 1e-6)
			assert.InDelta(t, tc.score, o.Score[0], 1e-6)
		})
	}
}

// event is a call to a Tracker and what Step should return.
type event struct {
	// reset calls Reset, skip calls Skip with anchor; otherwise Step.
	reset bool
	skip  bool
	// anchor is passed to Skip.
	anchor state.Anchor
	// codingType, pts and dts describe the picture of Step.
	codingType m2vsyntax.PictureCodingType
	pts, dts   int64
	// g is the grid of the picture, a 1 by 1 grid of an intact macroblock
	// predicted from all directions of its type if nil.
	g *grid.Grid
	// period is the frame period, 3003 if 0 and unknown if negative.
	period int64
	// displayed, misref and distance are what Step should return.
	displayed bool
	misref    [2]bool
	distance  [2]int
}

// Shorthands for the events of the tests.
func iPic(pts int64, dts int64) (e event) {
	e = event{codingType: m2vsyntax.PictureI, pts: pts, dts: dts, displayed: true}
	return
}

func pPic(pts int64, dts int64) (e event) {
	e = event{codingType: m2vsyntax.PictureP, pts: pts, dts: dts, displayed: true}
	return
}

func bPic(pts int64) (e event) {
	e = event{codingType: m2vsyntax.PictureB, pts: pts, dts: pts, displayed: true}
	return
}

// with sets what Step should return.
func (e event) with(misref [2]bool, distance [2]int) (out event) {
	out = e
	out.misref, out.distance = misref, distance
	return
}

// hidden marks a picture that is not displayed.
func (e event) hidden() (out event) {
	out = e
	out.displayed = false
	return
}

// on gives the picture a grid.
func (e event) on(g *grid.Grid) (out event) {
	out = e
	out.g = g
	return
}

var (
	none = [2]bool{}
	fwd  = [2]bool{true, false}
	bwd  = [2]bool{false, true}
	both = [2]bool{true, true}
)

func TestStep_References(t *testing.T) {
	t.Parallel()

	allLost := uniform(1, 1, lost)
	wide := uniform(2, 1, still)
	wrap := int64(1) << 33
	testcases := []struct {
		name   string
		events []event
	}{
		{
			name: "worked example: lost P between anchors",
			events: []event{
				pPic(at(-1), at(-4)).with(fwd, [2]int{}),
				iPic(at(2), at(-1)),
				bPic(at(0)).with(none, [2]int{1, -2}),
				bPic(at(1)).with(none, [2]int{2, -1}),
				// P5 is lost.
				bPic(at(3)).with(both, [2]int{4, 1}),
				bPic(at(4)).with(both, [2]int{5, 2}),
				pPic(at(8), at(5)).with(fwd, [2]int{6, 0}),
				bPic(at(6)).with(fwd, [2]int{4, -2}),
				bPic(at(7)).with(fwd, [2]int{5, -1}),
				pPic(at(11), at(8)).with(none, [2]int{3, 0}),
				bPic(at(9)).with(none, [2]int{1, -2}),
			},
		},
		{
			name: "lost I picture",
			events: []event{
				iPic(at(2), at(-1)),
				pPic(at(5), at(2)).with(none, [2]int{3, 0}),
				bPic(at(3)).with(none, [2]int{1, -2}),
				// I8 is lost, its pictures are decoded from P5.
				bPic(at(6)).with(both, [2]int{4, 1}),
				bPic(at(7)).with(both, [2]int{5, 2}),
				pPic(at(11), at(8)).with(fwd, [2]int{6, 0}),
				bPic(at(9)).with(fwd, [2]int{4, -2}),
				pPic(at(14), at(11)).with(none, [2]int{3, 0}),
				bPic(at(12)).with(none, [2]int{1, -2}),
			},
		},
		{
			name: "leading B pictures at the start are not displayed",
			events: []event{
				iPic(at(2), at(-1)),
				bPic(at(0)).hidden(),
				bPic(at(1)).hidden(),
				pPic(at(5), at(2)).with(none, [2]int{3, 0}),
				bPic(at(3)).with(none, [2]int{1, -2}),
			},
		},
		{
			name: "B picture before any reference picture",
			events: []event{
				bPic(at(0)).hidden(),
				pPic(at(5), at(2)).with(fwd, [2]int{}),
				bPic(at(3)).hidden(),
				pPic(at(8), at(5)).with(none, [2]int{3, 0}),
				bPic(at(6)).with(none, [2]int{1, -2}),
			},
		},
		{
			name: "Reset: unknown references up to the next I picture",
			events: []event{
				iPic(at(2), at(-1)),
				pPic(at(5), at(2)).with(none, [2]int{3, 0}),
				{reset: true},
				pPic(at(8), at(5)).with(fwd, [2]int{}),
				bPic(at(6)).with(fwd, [2]int{0, -2}),
				bPic(at(7)).with(fwd, [2]int{0, -1}),
				iPic(at(11), at(8)),
				// P8 is the right reference, but damaged everywhere.
				bPic(at(9)).with(none, [2]int{1, -2}),
				pPic(at(14), at(11)).with(none, [2]int{3, 0}),
				bPic(at(12)).with(none, [2]int{1, -2}),
			},
		},
		{
			name: "Reset at the start keeps leading B pictures",
			events: []event{
				{reset: true},
				iPic(at(2), at(-1)),
				bPic(at(0)).with(fwd, [2]int{0, -2}),
				pPic(at(5), at(2)).with(none, [2]int{3, 0}),
			},
		},
		{
			name: "Skip of a reference picture",
			events: []event{
				iPic(at(2), at(-1)),
				pPic(at(5), at(2)).with(none, [2]int{3, 0}),
				{skip: true, anchor: state.AnchorYes, pts: at(8), dts: at(5)},
				bPic(at(6)).with(bwd, [2]int{1, -2}),
				pPic(at(11), at(8)).with(fwd, [2]int{3, 0}),
				bPic(at(9)).with(fwd, [2]int{1, -2}),
				pPic(at(14), at(11)).with(none, [2]int{3, 0}),
			},
		},
		{
			name: "Skip of a picture that may be a reference picture",
			events: []event{
				iPic(at(2), at(-1)),
				{skip: true, anchor: state.AnchorUnknown, pts: -1, dts: -1},
				bPic(at(0)).with(both, [2]int{-2, 0}),
				pPic(at(5), at(2)).with(fwd, [2]int{}),
			},
		},
		{
			name: "Skip of a B picture changes nothing",
			events: []event{
				iPic(at(2), at(-1)),
				pPic(at(5), at(2)).with(none, [2]int{3, 0}),
				{skip: true, anchor: state.AnchorNo, pts: at(3), dts: at(3)},
				bPic(at(4)).with(none, [2]int{2, -1}),
			},
		},
		{
			name: "Skip at the start: leading B pictures stay hidden",
			events: []event{
				{skip: true, anchor: state.AnchorYes, pts: at(2), dts: at(-1)},
				bPic(at(0)).hidden(),
				pPic(at(5), at(2)).with(fwd, [2]int{3, 0}),
				bPic(at(3)).with(fwd, [2]int{1, -2}),
			},
		},
		{
			// This is why a picture the decoder does not decode must not be
			// passed to Skip.
			name: "Skip before the first reference picture ends the leading B picture rule",
			events: []event{
				{skip: true, anchor: state.AnchorUnknown, pts: -1, dts: -1},
				iPic(at(2), at(-1)),
				bPic(at(0)).with(fwd, [2]int{0, -2}),
			},
		},
		{
			name: "picture without intact macroblocks",
			events: []event{
				iPic(at(-1), at(-4)),
				iPic(at(2), at(-1)),
				pPic(at(5), at(2)).on(allLost).hidden(),
				bPic(at(3)).on(allLost).hidden(),
				bPic(at(4)).with(both, [2]int{5, 2}),
				pPic(at(8), at(5)).with(fwd, [2]int{6, 0}),
			},
		},
		{
			name: "B pictures are never references",
			events: []event{
				iPic(at(2), at(-1)),
				pPic(at(5), at(2)).with(none, [2]int{3, 0}),
				bPic(at(3)).with(none, [2]int{1, -2}),
				bPic(at(4)).with(none, [2]int{2, -1}),
				pPic(at(8), at(5)).with(none, [2]int{3, 0}),
				bPic(at(6)).with(none, [2]int{1, -2}),
			},
		},
		{
			name: "unknown time stamps skip the checks",
			events: []event{
				iPic(-1, -1),
				pPic(at(5), -1).with(none, [2]int{}),
				bPic(-1).with(none, [2]int{}),
				pPic(at(8), at(5)).with(none, [2]int{3, 0}),
				bPic(at(6)).with(none, [2]int{1, -2}),
			},
		},
		{
			name: "unknown frame period",
			events: []event{
				iPic(at(2), at(-1)),
				func() (e event) { e = pPic(at(5), at(2)); e.period = -1; return }(),
			},
		},
		{
			name: "time stamps wrap around",
			events: []event{
				iPic(wrap-2*period, wrap-5*period),
				pPic(period, wrap-2*period).with(none, [2]int{3, 0}),
				bPic(wrap-period).with(none, [2]int{1, -2}),
				bPic(0).with(none, [2]int{2, -1}),
				pPic(4*period, period).with(none, [2]int{3, 0}),
			},
		},
		{
			name: "low delay stream without B pictures",
			events: []event{
				iPic(at(0), at(0)),
				pPic(at(1), at(1)).with(none, [2]int{1, 0}),
				pPic(at(2), at(2)).with(none, [2]int{1, 0}),
			},
		},
		{
			name: "distances saturate",
			events: []event{
				iPic(at(2), at(-1)),
				pPic(at(400), at(2)).with(none, [2]int{state.MaxDistance, 0}),
				bPic(at(3)).with(none, [2]int{1, -state.MaxDistance}),
				// Distances within the limit are kept.
				pPic(at(526), at(526)).with(none, [2]int{126, 0}),
			},
		},
		{
			name: "a reference picture of another size is the wrong one",
			events: []event{
				iPic(at(2), at(-1)),
				pPic(at(5), at(2)).on(wide).with(fwd, [2]int{3, 0}),
				pPic(at(8), at(5)).with(fwd, [2]int{3, 0}),
				bPic(at(6)).with(fwd, [2]int{1, -2}),
			},
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			tracker := state.New()
			for i, e := range tc.events {
				switch {
				case e.reset:
					tracker.Reset()
					continue
				case e.skip:
					tracker.Skip(e.pts, e.dts, e.anchor)
					continue
				}
				g := e.g
				if g == nil {
					mb := still
					switch e.codingType {
					case m2vsyntax.PictureI:
						mb = grid.MB{Intra: true, Coded: true}
					case m2vsyntax.PictureB:
						mb = stillBoth
					}
					g = uniform(1, 1, mb)
				}
				p := state.Picture{Grid: g, CodingType: e.codingType, PTS: e.pts, DTS: e.dts, FramePeriod: period}
				if e.period != 0 {
					p.FramePeriod = max(e.period, 0)
				}
				o := tracker.Step(p)
				assert.Equal(t, e.displayed, o.Displayed, "event %d", i)
				assert.Equal(t, e.misref, o.Misref, "event %d", i)
				assert.Equal(t, e.distance, o.Distance, "event %d", i)
			}
		})
	}
}

func TestStep_Hidden(t *testing.T) {
	t.Parallel()

	partly := newGrid(2, 1, lost, stillBoth)
	testcases := []struct {
		name  string
		setup func(tracker *state.Tracker)
		p     state.Picture
		want  state.Output
	}{
		{
			name:  "no intact macroblock",
			setup: func(tracker *state.Tracker) {},
			p:     state.Picture{Grid: uniform(2, 1, lost), CodingType: m2vsyntax.PictureI, PTS: at(2), DTS: at(-1), Score: 3},
			// The concealment source is unknown.
			want: state.Output{
				Lost: []bool{true, true}, Reach: []bool{false, false},
				Frac: []float32{0, 0}, Max: []float32{0, 0}, Score: []float32{0, 0},
				SrcMotion: []float32{0, 0}, SrcIntra: []float32{0, 0}, SrcLost: []float32{0, 0}, SrcDamage: []float32{1, 1},
				SrcUnknown: true, PropValue: []float32{1, 1},
			},
		},
		{
			name: "leading B picture",
			setup: func(tracker *state.Tracker) {
				tracker.Step(state.Picture{Grid: uniform(2, 1, grid.MB{Intra: true}), CodingType: m2vsyntax.PictureI, PTS: at(2), DTS: at(-1)})
			},
			p: state.Picture{Grid: partly, CodingType: m2vsyntax.PictureB, PTS: at(0), DTS: at(0), Score: 3},
			// The sources are the unknown older reference picture and the
			// intact intra coded newer one.
			want: state.Output{
				Lost: []bool{true, false}, Reach: []bool{false, false},
				Frac: []float32{0, 0}, Max: []float32{0, 0}, Score: []float32{0, 0},
				SrcMotion: []float32{0, 0}, SrcIntra: []float32{0.5, 0.5}, SrcLost: []float32{0, 0}, SrcDamage: []float32{0.5, 0.5},
				SrcUnknown: true, PropValue: []float32{0.5, 0},
			},
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			tracker := state.New()
			tc.setup(tracker)
			assert.Equal(t, tc.want, tracker.Step(tc.p))
		})
	}
}

func TestStep_AfterReset(t *testing.T) {
	t.Parallel()

	// Only the pictures predicted from a reference picture that Reset made
	// unknown are flagged. Those predicted from the reference pictures since
	// Reset are not, but the damage reaches them through their maps, except
	// where those reference pictures are intra coded.
	tracker := state.New()
	intra := grid.MB{Intra: true, Coded: true}
	steps := []struct {
		name   string
		reset  bool
		p      state.Picture
		misref [2]bool
		reach  []bool
		score  []float32
	}{
		{
			name:   "I",
			p:      state.Picture{Grid: uniform(2, 1, intra), CodingType: m2vsyntax.PictureI, PTS: at(2), DTS: at(-1)},
			misref: none, reach: []bool{false, false}, score: []float32{0, 0},
		},
		{
			name:   "P after Reset",
			reset:  true,
			p:      state.Picture{Grid: newGrid(2, 1, intra, still), CodingType: m2vsyntax.PictureP, PTS: at(5), DTS: at(2)},
			misref: fwd, reach: []bool{false, true}, score: []float32{0, state.UnknownScore},
		},
		{
			name:   "B between the unknown reference and the P",
			p:      state.Picture{Grid: uniform(2, 1, stillBoth), CodingType: m2vsyntax.PictureB, PTS: at(3), DTS: at(3)},
			misref: fwd, reach: []bool{true, true}, score: []float32{state.UnknownScore, state.UnknownScore},
		},
		{
			name:   "second P",
			p:      state.Picture{Grid: uniform(2, 1, still), CodingType: m2vsyntax.PictureP, PTS: at(8), DTS: at(5)},
			misref: none, reach: []bool{false, true}, score: []float32{0, state.UnknownScore},
		},
		{
			name:   "B between the two P pictures",
			p:      state.Picture{Grid: uniform(2, 1, stillBoth), CodingType: m2vsyntax.PictureB, PTS: at(6), DTS: at(6)},
			misref: none, reach: []bool{false, true}, score: []float32{0, state.UnknownScore},
		},
	}
	for _, step := range steps {
		if step.reset {
			tracker.Reset()
		}
		step.p.FramePeriod = period
		o := tracker.Step(step.p)
		assert.True(t, o.Displayed, step.name)
		assert.Equal(t, step.misref, o.Misref, step.name)
		assert.Equal(t, step.reach, o.Reach, step.name)
		assert.InDeltaSlice(t, step.score, o.Score, 1e-6, step.name)
	}
}

func TestStep_Chain(t *testing.T) {
	t.Parallel()

	// A P picture loses its second row; the damage and its score travel
	// down with the motion of the following pictures, through a B picture
	// that is never a reference, until an intact I picture ends it.
	tracker := state.New()
	steps := []struct {
		name  string
		p     state.Picture
		reach []bool
		frac  []float32
		score []float32
	}{
		{
			name:  "I",
			p:     state.Picture{Grid: uniform(1, 3, grid.MB{Intra: true}), CodingType: m2vsyntax.PictureI, PTS: at(2), DTS: at(-1)},
			reach: []bool{false, false, false}, frac: []float32{0, 0, 0}, score: []float32{0, 0, 0},
		},
		{
			name:  "P with a lost row",
			p:     state.Picture{Grid: newGrid(1, 3, still, lost, still), CodingType: m2vsyntax.PictureP, PTS: at(5), DTS: at(2), Score: 3},
			reach: []bool{false, true, false}, frac: []float32{0, 1, 0}, score: []float32{0, 3, 0},
		},
		{
			name:  "B, lost everywhere but predicted backward",
			p:     state.Picture{Grid: newGrid(1, 3, lost, frameMB(m2vsyntax.Backward, mv(0, 0)), lost), CodingType: m2vsyntax.PictureB, PTS: at(3), DTS: at(3), Score: 9},
			reach: []bool{true, true, true}, frac: []float32{1, 1, 1}, score: []float32{9, 3, 9},
		},
		{
			name:  "P moving down by half a macroblock",
			p:     state.Picture{Grid: uniform(1, 3, frameMB(m2vsyntax.Forward, mv(0, -16))), CodingType: m2vsyntax.PictureP, PTS: at(8), DTS: at(5)},
			reach: []bool{false, true, true}, frac: []float32{0, 0.5, 0.5}, score: []float32{0, 3, 3},
		},
		{
			name:  "P standing still",
			p:     state.Picture{Grid: uniform(1, 3, still), CodingType: m2vsyntax.PictureP, PTS: at(11), DTS: at(8)},
			reach: []bool{false, true, true}, frac: []float32{0, 0.5, 0.5}, score: []float32{0, 3, 3},
		},
		{
			name:  "B between them",
			p:     state.Picture{Grid: uniform(1, 3, stillBoth), CodingType: m2vsyntax.PictureB, PTS: at(9), DTS: at(9)},
			reach: []bool{false, true, true}, frac: []float32{0, 0.5, 0.5}, score: []float32{0, 3, 3},
		},
		{
			name:  "intact I",
			p:     state.Picture{Grid: uniform(1, 3, grid.MB{Intra: true}), CodingType: m2vsyntax.PictureI, PTS: at(14), DTS: at(11)},
			reach: []bool{false, false, false}, frac: []float32{0, 0, 0}, score: []float32{0, 0, 0},
		},
		{
			name:  "P after it",
			p:     state.Picture{Grid: uniform(1, 3, still), CodingType: m2vsyntax.PictureP, PTS: at(17), DTS: at(14)},
			reach: []bool{false, false, false}, frac: []float32{0, 0, 0}, score: []float32{0, 0, 0},
		},
	}
	for _, step := range steps {
		step.p.FramePeriod = period
		o := tracker.Step(step.p)
		assert.True(t, o.Displayed, step.name)
		assert.Equal(t, [2]bool{}, o.Misref, step.name)
		assert.Equal(t, step.reach, o.Reach, step.name)
		assert.InDeltaSlice(t, step.frac, o.Frac, 1e-6, step.name)
		assert.InDeltaSlice(t, step.score, o.Score, 1e-6, step.name)
		// The output belongs to the caller: changing it changes nothing.
		for i := range o.Reach {
			o.Reach[i], o.Frac[i], o.Score[i] = true, 1, 100
		}
	}
}

func TestStep_UnknownReference(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name string
		mb   grid.MB
		want state.Output
	}{
		{
			name: "inter",
			mb:   still,
			want: state.Output{
				Displayed: true, Misref: [2]bool{true, false},
				Lost: []bool{false}, Reach: []bool{true}, Frac: []float32{1}, Max: []float32{1}, Score: []float32{state.UnknownScore},
				SrcMotion: []float32{0}, SrcIntra: []float32{0}, SrcLost: []float32{0}, SrcDamage: []float32{1}, SrcUnknown: true,
				PropValue: []float32{1},
			},
		},
		{
			name: "intra",
			mb:   grid.MB{Intra: true, Coded: true},
			want: state.Output{
				Displayed: true, Misref: [2]bool{true, false},
				Lost: []bool{false}, Reach: []bool{false}, Frac: []float32{0}, Max: []float32{0}, Score: []float32{0},
				SrcMotion: []float32{0}, SrcIntra: []float32{0}, SrcLost: []float32{0}, SrcDamage: []float32{1}, SrcUnknown: true,
				PropValue: []float32{0},
			},
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			tracker := state.New()
			o := tracker.Step(state.Picture{Grid: uniform(1, 1, tc.mb), CodingType: m2vsyntax.PictureP, PTS: at(5), DTS: at(2), FramePeriod: period})
			assert.Equal(t, tc.want, o)
		})
	}
}

func TestMotion(t *testing.T) {
	t.Parallel()

	f, b := m2vsyntax.Forward, m2vsyntax.Backward
	both := grid.MB{Forward: true, Backward: true, Prediction: m2vsyntax.FramePrediction}
	both.Vectors[0][f], both.Vectors[0][b] = mv(7, -9), mv(-1, 2)
	testcases := []struct {
		name string
		mb   grid.MB
		want float32
	}{
		// (8+6)/2 half samples is 7/2 pixels.
		{name: "frame", mb: frameMB(f, mv(8, -6)), want: 3.5},
		// The frame vector of the field prediction is (3, 2): 5/4 pixels.
		{name: "field", mb: fieldMB(f, mv(5, 3), 1, mv(2, -1), 0), want: 1.25},
		// (16 + 3) / 8.
		{name: "bidirectional", mb: both, want: 2.375},
		{name: "backward", mb: frameMB(b, mv(-2, 0)), want: 0.5},
		{name: "skipped", mb: grid.MB{Skipped: true, Forward: true, Prediction: m2vsyntax.FramePrediction}},
		{name: "intra", mb: grid.MB{Intra: true, Coded: true}},
		{name: "lost", mb: lost},
		{name: "no direction", mb: grid.MB{Prediction: m2vsyntax.FramePrediction}},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			assert.Equal(t, tc.want, state.Motion(tc.mb))
		})
	}
}

func TestStep_Sources(t *testing.T) {
	t.Parallel()

	// Two reference pictures of 2 by 1 macroblocks. The older one is
	// damaged and lost on the left and intra coded on the right; the newer
	// one moves and is damaged on the right.
	push := func(tracker *state.Tracker, newerSize int) {
		tracker.Push(at(2), at(-1), 2, 1, []bool{true, false}, []float32{1, 0}, []float32{3, 0})
		tracker.Detail([]float32{2, 0}, []bool{false, true}, []bool{true, false}, []float32{0.25, 0})
		reach, frac, score := []bool{false, true}, []float32{0, 0.5}, []float32{0, 4}
		if newerSize == 1 {
			reach, frac, score = reach[:1], frac[:1], score[:1]
		}
		tracker.Push(at(5), at(2), newerSize, 1, reach, frac, score)
		if newerSize == 2 {
			tracker.Detail([]float32{1.5, 3}, nil, nil, []float32{0.5, 1})
		}
	}
	testcases := []struct {
		name       string
		newerSize  int
		codingType m2vsyntax.PictureCodingType
		pts, dts   int64
		mb         grid.MB
		want       state.Output
	}{
		{
			// The left macroblock is lost and carries the value of the
			// newer reference picture; the right one is predicted from
			// its damaged macroblock with the value 1.
			name: "P conceals from the newer reference", newerSize: 2, codingType: m2vsyntax.PictureP, pts: at(8), dts: at(5), mb: still,
			want: state.Output{
				SrcMotion: []float32{1.5, 3}, SrcIntra: []float32{0, 0}, SrcLost: []float32{0, 0}, SrcDamage: []float32{0, 1},
				PropValue: []float32{0.5, 1},
			},
		},
		{
			name: "I conceals from the newer reference", newerSize: 2, codingType: m2vsyntax.PictureI, pts: at(8), dts: at(5), mb: grid.MB{Intra: true, Coded: true},
			want: state.Output{
				SrcMotion: []float32{1.5, 3}, SrcIntra: []float32{0, 0}, SrcLost: []float32{0, 0}, SrcDamage: []float32{0, 1},
				PropValue: []float32{0.5, 0},
			},
		},
		{
			// The right macroblock is the mean of 0 (older) and 1 (newer).
			name: "B averages both", newerSize: 2, codingType: m2vsyntax.PictureB, pts: at(3), dts: at(3), mb: stillBoth,
			want: state.Output{
				SrcMotion: []float32{1.75, 1.5}, SrcIntra: []float32{0, 0.5}, SrcLost: []float32{0.5, 0}, SrcDamage: []float32{0.5, 0.5},
				PropValue: []float32{0.375, 0.5},
			},
		},
		{
			name: "source of another size", newerSize: 1, codingType: m2vsyntax.PictureP, pts: at(8), dts: at(5), mb: still,
			want: state.Output{
				SrcMotion: []float32{0, 0}, SrcIntra: []float32{0, 0}, SrcLost: []float32{0, 0}, SrcDamage: []float32{1, 1}, SrcUnknown: true,
				PropValue: []float32{1, 1},
			},
		},
		{
			// The older reference is the right one, but the newer one is
			// unusable: its half counts as damage and value 1.
			name: "B with one unusable source", newerSize: 1, codingType: m2vsyntax.PictureB, pts: at(3), dts: at(3), mb: frameMB(m2vsyntax.Forward, mv(0, 0)),
			want: state.Output{
				SrcMotion: []float32{1, 0}, SrcIntra: []float32{0, 0.5}, SrcLost: []float32{0.5, 0}, SrcDamage: []float32{1, 0.5}, SrcUnknown: true,
				PropValue: []float32{0.625, 0},
			},
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			tracker := state.New()
			push(tracker, tc.newerSize)
			o := tracker.Step(state.Picture{Grid: newGrid(2, 1, lost, tc.mb), CodingType: tc.codingType, PTS: tc.pts, DTS: tc.dts, FramePeriod: period})
			assert.Equal(t, tc.want.SrcMotion, o.SrcMotion)
			assert.Equal(t, tc.want.SrcIntra, o.SrcIntra)
			assert.Equal(t, tc.want.SrcLost, o.SrcLost)
			assert.Equal(t, tc.want.SrcDamage, o.SrcDamage)
			assert.Equal(t, tc.want.SrcUnknown, o.SrcUnknown)
			assert.Equal(t, tc.want.PropValue, o.PropValue)
		})
	}
}

func TestStep_PropValue(t *testing.T) {
	t.Parallel()

	// The grid and the reference picture of TestStep_Propagation, with
	// values. Values outside the reach of the reference picture still
	// count where the damage reaches the macroblock.
	value := []float32{
		0.5, 0.25, 1, 0.75,
		0.5, 0, 0, 0.25,
		0, 0, 0.375, 0.125,
	}
	field := fieldMB(m2vsyntax.Forward, mv(0, 0), 0, mv(-32, 0), 1)
	g := newGrid(4, 3,
		lost, grid.MB{Intra: true, Coded: true}, frameMB(m2vsyntax.Forward, mv(-1, -1)), still,
		frameMB(m2vsyntax.Forward, mv(0, -8)), field, grid.MB{Skipped: true, Forward: true, Prediction: m2vsyntax.FramePrediction}, still,
		frameMB(m2vsyntax.Forward, mv(0, -16)), grid.MB{Intra: true, Coded: true}, lost, still,
	)
	tracker := state.New()
	tracker.Push(at(2), at(-1), 4, 3, refReach, refFrac, refScore)
	tracker.Detail(nil, nil, nil, value)
	o := tracker.Step(state.Picture{Grid: g, CodingType: m2vsyntax.PictureP, PTS: at(5), DTS: at(2), FramePeriod: period, Score: 2.5})
	want := []float32{
		// Lost: the source value; intra: 0; 1/17 of 0.25 and 16/17 of 1;
		// a reference macroblock outside the reach gives 0.
		0.5, 0, 16.25 / 17, 0,
		// A quarter and three quarters of 0.5; the mean of the fields (0
		// and 0.5); skipped outside the reach; the value 0.25 in place.
		0.5, 0.25, 0, 0.25,
		// Half of 0.5 and half of 0; intra; lost; outside the reach.
		0.25, 0, 0.375, 0,
	}
	assert.InDeltaSlice(t, want, o.PropValue, 1e-6)
}

func TestStep_PropValueMisref(t *testing.T) {
	t.Parallel()

	// The P picture between the two reference pictures was lost, so the
	// forward reference of the B picture is the wrong one and counts as
	// value 1; the backward one is right.
	tracker := state.New()
	tracker.Push(at(2), at(-1), 2, 1, []bool{false, false}, []float32{0, 0}, []float32{0, 0})
	tracker.Detail(nil, nil, nil, []float32{0.25, 0})
	tracker.Push(at(8), at(5), 2, 1, []bool{false, true}, []float32{0, 1}, []float32{0, 5})
	tracker.Detail(nil, nil, nil, []float32{0.5, 0.5})
	o := tracker.Step(state.Picture{Grid: newGrid(2, 1, lost, stillBoth), CodingType: m2vsyntax.PictureB, PTS: at(6), DTS: at(6), FramePeriod: period})
	assert.Equal(t, [2]bool{true, false}, o.Misref)
	// The lost macroblock conceals from the slots as they are: the mean of
	// 0.25 and 0.5. The other one is (1 + 0.5) / 2.
	assert.Equal(t, []float32{0.375, 0.75}, o.PropValue)
}

func TestSetValues(t *testing.T) {
	t.Parallel()

	tracker := state.New()
	intra := grid.MB{Intra: true, Coded: true}
	// An I picture is stored; values of the wrong length are refused.
	o := tracker.Step(state.Picture{Grid: uniform(2, 1, intra), CodingType: m2vsyntax.PictureI, PTS: at(2), DTS: at(-1), FramePeriod: period})
	assert.True(t, o.Displayed)
	motion, intraFlags, lostFlags, value := tracker.Newer()
	assert.Equal(t, []float32{0, 0}, motion)
	assert.Equal(t, []bool{true, true}, intraFlags)
	assert.Equal(t, []bool{false, false}, lostFlags)
	assert.Equal(t, []float32{0, 0}, value)
	assert.False(t, tracker.SetValues([]float32{1}))
	assert.True(t, tracker.SetValues([]float32{0.25, 0.5}))
	_, _, _, value = tracker.Newer()
	assert.Equal(t, []float32{0.25, 0.5}, value)

	// A leading B picture is not stored.
	tracker.Step(state.Picture{Grid: newGrid(2, 1, lost, stillBoth), CodingType: m2vsyntax.PictureB, PTS: at(0), DTS: at(0), FramePeriod: period})
	assert.False(t, tracker.SetValues([]float32{1, 1}))

	// A P picture carries the value of the I picture on its lost
	// macroblock; the other one is predicted from outside the reach. Its
	// values default to its reach.
	o = tracker.Step(state.Picture{Grid: newGrid(2, 1, lost, frameMB(m2vsyntax.Forward, mv(8, -6))), CodingType: m2vsyntax.PictureP, PTS: at(5), DTS: at(2), FramePeriod: period})
	assert.Equal(t, []bool{true, false}, o.Reach)
	assert.Equal(t, []float32{0.25, 0}, o.PropValue)
	motion, intraFlags, lostFlags, value = tracker.Newer()
	assert.Equal(t, []float32{0, 3.5}, motion)
	assert.Equal(t, []bool{false, false}, intraFlags)
	assert.Equal(t, []bool{true, false}, lostFlags)
	assert.Equal(t, []float32{1, 0}, value)

	// A B picture between them takes the values of both and is never
	// stored.
	o = tracker.Step(state.Picture{Grid: newGrid(2, 1, stillBoth, lost), CodingType: m2vsyntax.PictureB, PTS: at(3), DTS: at(3), FramePeriod: period})
	assert.Equal(t, []float32{0.625, 0.25}, o.PropValue)
	assert.Equal(t, []float32{0, 1.75}, o.SrcMotion)
	assert.Equal(t, []float32{0.5, 0.5}, o.SrcIntra)
	assert.Equal(t, []float32{0.5, 0}, o.SrcLost)
	assert.Equal(t, []float32{0.5, 0}, o.SrcDamage)
	assert.False(t, o.SrcUnknown)
	assert.False(t, tracker.SetValues([]float32{1, 1}))

	// Neither a picture without intact macroblocks nor Skip or Reset
	// leaves a picture to set the values of.
	tracker.Step(state.Picture{Grid: uniform(2, 1, lost), CodingType: m2vsyntax.PictureP, PTS: at(8), DTS: at(5), FramePeriod: period})
	assert.False(t, tracker.SetValues([]float32{1, 1}))
	tracker.Step(state.Picture{Grid: uniform(2, 1, still), CodingType: m2vsyntax.PictureP, PTS: at(8), DTS: at(5), FramePeriod: period})
	tracker.Skip(at(11), at(8), state.AnchorNo)
	assert.False(t, tracker.SetValues([]float32{1, 1}))
	tracker.Step(state.Picture{Grid: uniform(2, 1, still), CodingType: m2vsyntax.PictureP, PTS: at(11), DTS: at(8), FramePeriod: period})
	tracker.Reset()
	assert.False(t, tracker.SetValues([]float32{1, 1}))
}

func TestSources(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name       string
		codingType m2vsyntax.PictureCodingType
		want       int
	}{
		{name: "I", codingType: m2vsyntax.PictureI, want: 1},
		{name: "P", codingType: m2vsyntax.PictureP, want: 1},
		{name: "B", codingType: m2vsyntax.PictureB, want: 2},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			assert.Equal(t, tc.want, state.Sources(tc.codingType))
		})
	}
}
