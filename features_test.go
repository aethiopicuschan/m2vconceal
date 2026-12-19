package m2vconceal_test

import (
	"strconv"
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/aethiopicuschan/m2vconceal"
	"github.com/aethiopicuschan/m2vconceal/internal/baseline"
	"github.com/aethiopicuschan/m2vconceal/internal/f16"
	"github.com/aethiopicuschan/m2vconceal/internal/feature"
	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/internal/inspect"
	"github.com/aethiopicuschan/m2vconceal/internal/state"
)

// pipeline computes the network inputs of pictures as the training data
// does (training/internal/extract), from the internal packages, so that the
// test does not depend on how the Estimator wires them.
type pipeline struct {
	// auto computes the activity and the score.
	auto baseline.Auto
	// tracker follows the reference pictures.
	tracker *state.Tracker
}

// features returns the channels and scalars of p and whether the network
// runs for it, and steps the tracking.
func (q *pipeline) features(t *testing.T, p *m2vconceal.Picture) (x []float32, s []float32, runs bool, anchor bool) {
	t.Helper()
	var slices []grid.Slice
	for _, slice := range p.Slices {
		slices = append(slices, grid.Slice{Row: slice.Row, Data: slice.Data, Intact: slice.Intact})
	}
	g, err := grid.Build(grid.Input{Syntax: p.Syntax, MBHeight: p.MBHeight, Slices: slices})
	require.NoError(t, err)
	c := p.Syntax.CodingType
	score, activity, known := q.auto.Score(&g, c, p.PTS)
	o := q.tracker.Step(state.Picture{
		Grid: &g, CodingType: c, TopFieldFirst: p.TopFieldFirst, PTS: p.PTS, DTS: p.DTS,
		FramePeriod: p.FramePeriod, Score: score,
	})
	for i := range o.Reach {
		runs = runs || o.Lost[i] || o.Reach[i]
	}
	runs = runs && o.Displayed
	anchor = o.Displayed && c != m2vsyntax.PictureB
	if !runs {
		return
	}
	x, s = make([]float32, feature.Channels*g.Width*g.Height), make([]float32, feature.Scalars)
	require.NoError(t, feature.Compute(&g, &o, feature.Picture{CodingType: c, Activity: activity, ActivityKnown: known}, x, s))
	return
}

// TestEstimate_Features checks the network inputs of the Estimator against
// those computed from the internal packages as the training data computes
// them, with the values of a recurrent model taken from the estimates
// rounded to half precision, as training/cmd/m2vcdata -values reads them
// from the archive of training/cmd/m2vcrun.
func TestEstimate_Features(t *testing.T) {
	t.Parallel()

	const width, height = 6, 4
	// moving gives the macroblocks vectors that are not multiples of a
	// macroblock, so that a macroblock predicts from up to four, and field
	// vectors; B pictures predict in both directions.
	moving := func(c m2vsyntax.PictureCodingType) func(int, int) mb {
		return func(column int, row int) (m mb) {
			x, y := int16(column%5*7-13), int16(row%3*5-4)
			m = frame(mv(x, y), nil)
			if c == m2vsyntax.PictureB {
				m = frame(mv(x, y), mv(-y, x))
			}
			if column%4 == 1 {
				m = field(*mv(y, x), 1, *mv(5, -3), 0)
			}
			return
		}
	}
	p, b := moving(m2vsyntax.PictureP), moving(m2vsyntax.PictureB)
	type item struct {
		shot  shot
		reset bool
	}
	items := []item{
		{shot: shot{t: m2vsyntax.PictureI, frame: 0, dts: -1, lost: []int{2}}},
		{shot: shot{t: m2vsyntax.PictureP, frame: 3, dts: 0, lost: []int{3}, mb: p}},
		{shot: shot{t: m2vsyntax.PictureB, frame: 1, dts: -1, mb: b}},
		{shot: shot{t: m2vsyntax.PictureB, frame: 2, dts: -1, lost: []int{0}, mb: b}},
		{shot: shot{t: m2vsyntax.PictureP, frame: 6, dts: 3, mb: p}},
		{shot: shot{t: m2vsyntax.PictureB, frame: 4, dts: -1, mb: b}},
		{shot: shot{t: m2vsyntax.PictureP, frame: 9, dts: 6, mb: p}},
		{shot: shot{t: m2vsyntax.PictureB, frame: 7, dts: -1, lost: []int{1}, mb: b}},
		// After Reset the I picture has no P picture in front of it, so its
		// activity is unknown.
		{reset: true},
		{shot: shot{t: m2vsyntax.PictureI, frame: 12, dts: 9, lost: []int{1}}},
		{shot: shot{t: m2vsyntax.PictureP, frame: 15, dts: 12, lost: []int{0}, mb: p}},
		{shot: shot{t: m2vsyntax.PictureB, frame: 13, dts: -1, mb: b}},
	}
	for _, m := range []model{plain, recurrent} {
		t.Run(strconv.Itoa(m.channels), func(t *testing.T) {
			t.Parallel()

			e := m.estimator()
			var got *inspect.Input
			inspect.Attach(e, func(in *inspect.Input) {
				c := *in
				c.X, c.S = append([]float32(nil), in.X...), append([]float32(nil), in.S...)
				got = &c
			})
			q := pipeline{tracker: state.New()}
			network, afterReset := 0, false
			for i, it := range items {
				if it.reset {
					e.Reset()
					q.tracker.Reset()
					q.auto.Reset()
					afterReset = true
					continue
				}
				got = nil
				picture := it.shot.picture(width, height)
				r, err := e.Estimate(picture)
				require.NoError(t, err)
				x, s, runs, anchor := q.features(t, picture)
				require.Equal(t, runs, got != nil, "picture %d", i)
				if !runs {
					continue
				}
				network++
				assert.Equal(t, x, got.X, "channels of picture %d", i)
				assert.Equal(t, s, got.S, "scalars of picture %d", i)
				if afterReset && it.shot.t == m2vsyntax.PictureI {
					assert.Zero(t, got.S[feature.ScalarActivityKnown], "picture %d", i)
				}
				if m.channels == feature.Channels && anchor {
					// The values as the archive of the estimates holds them.
					values := make([]float32, len(r.Visible.Values))
					for j, v := range r.Visible.Values {
						values[j] = f16.Round(v)
					}
					q.tracker.SetValues(values)
				}
			}
			assert.Equal(t, 11, network)
		})
	}
}
