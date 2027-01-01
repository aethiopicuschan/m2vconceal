package baseline_test

import (
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/internal/baseline"
	"github.com/aethiopicuschan/m2vconceal/internal/grid"
)

// period is the frame period at 29.97 frames per second.
const period = 3003

// mv returns a motion vector.
func mv(x int16, y int16) (v m2vsyntax.MotionVector) {
	v = m2vsyntax.MotionVector{X: x, Y: y}
	return
}

// frameMB returns a frame predicted macroblock; a nil vector leaves its
// direction unused.
func frameMB(forward *m2vsyntax.MotionVector, backward *m2vsyntax.MotionVector) (mb grid.MB) {
	mb.Prediction = m2vsyntax.FramePrediction
	if forward != nil {
		mb.Forward = true
		mb.Vectors[0][m2vsyntax.Forward] = *forward
	}
	if backward != nil {
		mb.Backward = true
		mb.Vectors[0][m2vsyntax.Backward] = *backward
	}
	return
}

// intra is an intra macroblock.
var intra = grid.MB{Intra: true, Coded: true}

// lost is a lost macroblock.
var lost = grid.MB{Lost: true}

// newGrid returns a grid of the given rows; a row of one macroblock is
// repeated to the width.
func newGrid(width int, rows ...[]grid.MB) (g *grid.Grid) {
	g = &grid.Grid{Width: width, Height: len(rows)}
	for _, row := range rows {
		if len(row) == 1 {
			for range width - 1 {
				row = append(row, row[0])
			}
		}
		rowLost := false
		for _, mb := range row {
			if mb.Lost {
				rowLost = true
			} else {
				g.Intact++
			}
		}
		if rowLost {
			g.LostRows++
		}
		g.MBs = append(g.MBs, row...)
	}
	return
}

func TestMotion(t *testing.T) {
	t.Parallel()

	f, b := m2vsyntax.Forward, m2vsyntax.Backward
	field := grid.MB{Forward: true, Prediction: m2vsyntax.FieldPrediction}
	field.Vectors[0][f], field.Vectors[1][f] = mv(5, 3), mv(2, -1)
	field.FieldSelect[0][f] = 1
	dualPrime := grid.MB{Forward: true, Prediction: m2vsyntax.DualPrime, DMVector: [2]int8{1, -1}}
	dualPrime.Vectors[0][f] = mv(3, -5)
	bField := grid.MB{Backward: true, Prediction: m2vsyntax.FieldPrediction}
	bField.Vectors[0][b], bField.Vectors[1][b] = mv(-3, 2), mv(-2, 2)
	testcases := []struct {
		name       string
		mb         grid.MB
		codingType m2vsyntax.PictureCodingType
		distances  [2]int64
		x, y       int64
		valid      bool
	}{
		{name: "P frame", mb: frameMB(new(mv(6, -4)), nil), codingType: m2vsyntax.PictureP, x: 96, y: -64, valid: true},
		{name: "P frame ignores distances", mb: frameMB(new(mv(6, -4)), nil), codingType: m2vsyntax.PictureP, distances: [2]int64{1, 2}, x: 96, y: -64, valid: true},
		{name: "P skipped", mb: grid.MB{Skipped: true, Forward: true, Prediction: m2vsyntax.FramePrediction}, codingType: m2vsyntax.PictureP, valid: true},
		{name: "P field: mean across, sum down", mb: field, codingType: m2vsyntax.PictureP, x: 56, y: 32, valid: true},
		{name: "P dual prime", mb: dualPrime, codingType: m2vsyntax.PictureP, x: 48, y: -160, valid: true},
		{name: "intra", mb: intra, codingType: m2vsyntax.PictureP},
		{name: "lost", mb: lost, codingType: m2vsyntax.PictureP},
		{name: "no direction", mb: grid.MB{Prediction: m2vsyntax.FramePrediction}, codingType: m2vsyntax.PictureB},
		{name: "B forward", mb: frameMB(new(mv(3, 0)), nil), codingType: m2vsyntax.PictureB, distances: [2]int64{1, 2}, x: 144, valid: true},
		{name: "B backward", mb: frameMB(nil, new(mv(-6, 2))), codingType: m2vsyntax.PictureB, distances: [2]int64{1, 2}, x: 144, y: -48, valid: true},
		{name: "B both", mb: frameMB(new(mv(3, 0)), new(mv(-6, 2))), codingType: m2vsyntax.PictureB, distances: [2]int64{1, 2}, x: 144, y: -24, valid: true},
		{name: "B equal distances", mb: frameMB(new(mv(2, 1)), nil), codingType: m2vsyntax.PictureB, distances: [2]int64{1, 1}, x: 64, y: 32, valid: true},
		{name: "B forward truncates", mb: frameMB(new(mv(1, -1)), nil), codingType: m2vsyntax.PictureB, distances: [2]int64{7, 3}, x: 22, y: -22, valid: true},
		{name: "B backward truncates", mb: frameMB(nil, new(mv(1, 0))), codingType: m2vsyntax.PictureB, distances: [2]int64{7, 3}, x: -53, valid: true},
		{name: "B mean truncates", mb: frameMB(new(mv(1, 0)), new(mv(1, 0))), codingType: m2vsyntax.PictureB, distances: [2]int64{7, 3}, x: -15, valid: true},
		{name: "B field backward", mb: bField, codingType: m2vsyntax.PictureB, distances: [2]int64{3003, 6006}, x: 60, y: -96, valid: true},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			x, y, valid := baseline.Motion(&tc.mb, tc.codingType, tc.distances)
			assert.Equal(t, tc.x, x)
			assert.Equal(t, tc.y, y)
			assert.Equal(t, tc.valid, valid)
		})
	}
}

func TestActivity(t *testing.T) {
	t.Parallel()

	moving := frameMB(new(mv(6, -4)), nil)
	testcases := []struct {
		name       string
		g          *grid.Grid
		codingType m2vsyntax.PictureCodingType
		distances  [2]int64
		mean       int64
		known      bool
	}{
		{
			name: "uniform", g: newGrid(4, []grid.MB{moving}, []grid.MB{moving}),
			codingType: m2vsyntax.PictureP, mean: 160, known: true,
		},
		{
			name: "rows with a lost macroblock do not count",
			g: newGrid(4,
				[]grid.MB{moving},
				[]grid.MB{frameMB(new(mv(60, 0)), nil), frameMB(new(mv(60, 0)), nil), lost, intra},
				[]grid.MB{moving}),
			codingType: m2vsyntax.PictureP, mean: 160, known: true,
		},
		{
			name: "intra counts the limit", g: newGrid(4, []grid.MB{intra, moving, moving, moving}),
			codingType: m2vsyntax.PictureP, mean: (1024 + 3*160) / 4, known: true,
		},
		{
			name: "motion is capped", g: newGrid(2, []grid.MB{frameMB(new(mv(50, 20)), nil), frameMB(new(mv(1, 0)), nil)}),
			codingType: m2vsyntax.PictureP, mean: (1024 + 16) / 2, known: true,
		},
		{
			name: "mean truncates", g: newGrid(3, []grid.MB{frameMB(new(mv(0, 0)), nil), frameMB(new(mv(0, 0)), nil), frameMB(new(mv(1, 0)), nil)}),
			codingType: m2vsyntax.PictureP, mean: 5, known: true,
		},
		{
			name: "B scaled", g: newGrid(2, []grid.MB{frameMB(new(mv(3, 0)), nil)}),
			codingType: m2vsyntax.PictureB, distances: [2]int64{period, 2 * period}, mean: 144, known: true,
		},
		{
			name: "every row lost", g: newGrid(2, []grid.MB{moving, lost}, []grid.MB{lost}),
			codingType: m2vsyntax.PictureP, mean: 0, known: false,
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			mean, known := baseline.Activity(tc.g, tc.codingType, tc.distances)
			assert.Equal(t, tc.mean, mean)
			assert.Equal(t, tc.known, known)
		})
	}
}

// picture is a call to Auto.Score and its expected result.
type picture struct {
	// codingType, pts and g are passed to Auto.Score.
	codingType m2vsyntax.PictureCodingType
	pts        int64
	g          *grid.Grid
	// score, activity and known are what Auto.Score should return.
	score    float32
	activity int64
	known    bool
	// reset calls Reset instead.
	reset bool
}

// at returns the time stamp of frame n.
func at(n int64) (ts int64) {
	ts = (500 + n) * period
	return
}

// rows returns a grid of 4 rows of 4 copies of mb of which the first lost
// are lost.
func rows(mb grid.MB, lostRows int) (g *grid.Grid) {
	all := make([][]grid.MB, 4)
	for i := range all {
		all[i] = []grid.MB{mb}
		if i < lostRows {
			all[i] = []grid.MB{lost}
		}
	}
	g = newGrid(4, all...)
	return
}

func TestAuto_Score(t *testing.T) {
	t.Parallel()

	p := frameMB(new(mv(6, -4)), nil)    // 160 units, 10 half samples
	bf := frameMB(new(mv(3, 0)), nil)    // 48 units, 144 at distances 1 and 2
	bb := frameMB(nil, new(mv(-3, 0)))   // 48 units, 144 at distances 2 and 1
	still := frameMB(new(mv(0, 0)), nil) // 0
	testcases := []struct {
		name     string
		pictures []picture
	}{
		{
			name: "tsfixer sequence",
			pictures: []picture{
				{codingType: m2vsyntax.PictureI, pts: at(0), g: rows(intra, 0), score: 0},
				{codingType: m2vsyntax.PictureP, pts: at(3), g: rows(p, 1), score: 10 * 1.0 / 4, activity: 160, known: true},
				{codingType: m2vsyntax.PictureB, pts: at(1), g: rows(bf, 2), score: 9 * 2.0 / 4, activity: 144, known: true},
				{codingType: m2vsyntax.PictureB, pts: at(2), g: rows(bb, 2), score: 9 * 2.0 / 4, activity: 144, known: true},
				{codingType: m2vsyntax.PictureI, pts: at(6), g: rows(intra, 1), score: 10 * 1.0 / 4, activity: 160, known: true},
				{codingType: m2vsyntax.PictureP, pts: at(9), g: rows(intra, 2), score: 64 * 2.0 / 4, activity: 1024, known: true},
				{codingType: m2vsyntax.PictureI, pts: at(12), g: rows(intra, 4), score: 64, activity: 1024, known: true},
				// I12 had no intact macroblock: the references are I6 and P9.
				{codingType: m2vsyntax.PictureB, pts: at(7), g: rows(bf, 1), score: 9 * 1.0 / 4, activity: 144, known: true},
			},
		},
		{
			name: "I picture after an I picture has no motion",
			pictures: []picture{
				{codingType: m2vsyntax.PictureI, pts: at(0), g: rows(intra, 0), score: 0},
				{codingType: m2vsyntax.PictureI, pts: at(3), g: rows(intra, 1), score: 64 * 1.0 / 4},
			},
		},
		{
			name: "B pictures do not change the motion of I pictures",
			pictures: []picture{
				{codingType: m2vsyntax.PictureP, pts: at(0), g: rows(still, 3), score: 0, activity: 0, known: true},
				{codingType: m2vsyntax.PictureB, pts: at(-2), g: rows(p, 0), score: 0, activity: 320, known: true},
				{codingType: m2vsyntax.PictureI, pts: at(3), g: rows(intra, 2), score: 0, activity: 0, known: true},
			},
		},
		{
			name: "P picture without an intact row",
			pictures: []picture{
				{codingType: m2vsyntax.PictureP, pts: at(0), g: rows(p, 0), score: 0, activity: 160, known: true},
				{codingType: m2vsyntax.PictureP, pts: at(3), g: rows(p, 4), score: 64},
				// The lost P picture is no reference: the motion is that of
				// the first.
				{codingType: m2vsyntax.PictureI, pts: at(6), g: rows(intra, 2), score: 10 * 2.0 / 4, activity: 160, known: true},
			},
		},
		{
			name: "B picture with one reference counts equal distances",
			pictures: []picture{
				{codingType: m2vsyntax.PictureI, pts: at(2), g: rows(intra, 0), score: 0},
				{codingType: m2vsyntax.PictureB, pts: at(0), g: rows(bf, 1), score: 6 * 1.0 / 4, activity: 96, known: true},
			},
		},
		{
			name: "B picture outside its references counts equal distances",
			pictures: []picture{
				{codingType: m2vsyntax.PictureI, pts: at(2), g: rows(intra, 0), score: 0},
				{codingType: m2vsyntax.PictureP, pts: at(5), g: rows(still, 0), score: 0, known: true},
				{codingType: m2vsyntax.PictureB, pts: at(6), g: rows(bf, 1), score: 6 * 1.0 / 4, activity: 96, known: true},
				{codingType: m2vsyntax.PictureB, pts: -1, g: rows(bf, 1), score: 6 * 1.0 / 4, activity: 96, known: true},
			},
		},
		{
			name: "time stamps wrap around",
			pictures: []picture{
				{codingType: m2vsyntax.PictureI, pts: 1<<33 - period, g: rows(intra, 0), score: 0},
				{codingType: m2vsyntax.PictureP, pts: 2 * period, g: rows(still, 0), score: 0, known: true},
				{codingType: m2vsyntax.PictureB, pts: 0, g: rows(bf, 1), score: 9 * 1.0 / 4, activity: 144, known: true},
			},
		},
		{
			name: "empty grid",
			pictures: []picture{
				{codingType: m2vsyntax.PictureP, pts: at(0), g: &grid.Grid{}, score: 0},
			},
		},
		{
			name: "Reset forgets the references",
			pictures: []picture{
				{codingType: m2vsyntax.PictureI, pts: at(0), g: rows(intra, 0), score: 0},
				{codingType: m2vsyntax.PictureP, pts: at(3), g: rows(p, 0), score: 0, activity: 160, known: true},
				{reset: true},
				{codingType: m2vsyntax.PictureB, pts: at(1), g: rows(bf, 1), score: 6 * 1.0 / 4, activity: 96, known: true},
				{codingType: m2vsyntax.PictureI, pts: at(6), g: rows(intra, 1), score: 64 * 1.0 / 4},
			},
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			var a baseline.Auto
			for i, pic := range tc.pictures {
				if pic.reset {
					a.Reset()
					continue
				}
				score, activity, known := a.Score(pic.g, pic.codingType, pic.pts)
				assert.InDelta(t, pic.score, score, 1e-6, "picture %d", i)
				assert.Equal(t, pic.activity, activity, "picture %d", i)
				assert.Equal(t, pic.known, known, "picture %d", i)
				if pic.codingType != m2vsyntax.PictureB && known {
					// The rule of tsfixer (auto.go:115) freezes exactly the
					// pictures whose score exceeds the limit.
					missing, height := int64(pic.g.LostRows), int64(pic.g.Height)
					freeze := activity*missing > baseline.RepairLimit*baseline.MotionUnit*height
					assert.Equal(t, freeze, score > baseline.RepairLimit, "picture %d", i)
				}
			}
		})
	}
}

func TestAuto_Defer(t *testing.T) {
	t.Parallel()

	zero, far := mv(0, 0), mv(40, -12)
	still := frameMB(&zero, nil)
	fast := frameMB(&far, nil)
	small, back := mv(2, 2), mv(-2, 0)
	pGrid := &grid.Grid{Width: 2, Height: 1, MBs: []grid.MB{still, fast}, Intact: 2}
	iGrid := &grid.Grid{Width: 2, Height: 2, MBs: []grid.MB{intra, intra, lost, lost}, LostRows: 1, Intact: 2}
	bGrid := &grid.Grid{Width: 2, Height: 1, MBs: []grid.MB{frameMB(&small, &back), still}, Intact: 2}
	testcases := []struct {
		name string
		// deferred is the picture that is deferred, or scored.
		deferred m2vsyntax.PictureCodingType
		g        *grid.Grid
		// calls is the number of calls of the flow function expected.
		calls int
	}{
		{name: "P picture, then an I picture that needs its activity", deferred: m2vsyntax.PictureP, g: pGrid, calls: 1},
		{name: "I picture", deferred: m2vsyntax.PictureI, g: iGrid},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			var scored, deferred baseline.Auto
			scored.Score(&grid.Grid{Width: 2, Height: 1, MBs: []grid.MB{intra, intra}, Intact: 2}, m2vsyntax.PictureI, 0)
			deferred = scored
			scored.Score(tc.g, tc.deferred, 3*period)
			calls := 0
			deferred.Defer(tc.deferred, 3*period, func() (activity int64, known bool) {
				calls++
				activity, known = baseline.Activity(tc.g, tc.deferred, [2]int64{1, 1})
				return
			})
			// A B picture neither needs nor changes the activity.
			deferred.Defer(m2vsyntax.PictureB, period, nil)
			for _, p := range []struct {
				g   *grid.Grid
				t   m2vsyntax.PictureCodingType
				pts int64
			}{
				{g: bGrid, t: m2vsyntax.PictureB, pts: period},
				{g: iGrid, t: m2vsyntax.PictureI, pts: 6 * period},
				{g: bGrid, t: m2vsyntax.PictureB, pts: 4 * period},
			} {
				score, activity, known := scored.Score(p.g, p.t, p.pts)
				dScore, dActivity, dKnown := deferred.Score(p.g, p.t, p.pts)
				assert.Equal(t, []any{score, activity, known}, []any{dScore, dActivity, dKnown})
			}
			assert.Equal(t, tc.calls, calls)
		})
	}
}
