package feature_test

import (
	"math"
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/internal/feature"
	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/internal/state"
)

// example returns a grid of 3 by 2 macroblocks and an output for it. The
// output is made up to test the mapping; it is not what a tracker would
// return for the grid.
func example() (g *grid.Grid, o *state.Output) {
	f, b := m2vsyntax.Forward, m2vsyntax.Backward
	frame := grid.MB{Forward: true, Prediction: m2vsyntax.FramePrediction, Bits: 15}
	frame.Vectors[0][f] = m2vsyntax.MotionVector{X: 8, Y: -6}
	field := grid.MB{Forward: true, Backward: true, Prediction: m2vsyntax.FieldPrediction, Bits: 40000}
	field.Vectors[0][f] = m2vsyntax.MotionVector{X: 5, Y: 3}
	field.Vectors[1][f] = m2vsyntax.MotionVector{X: 2, Y: -1}
	field.FieldSelect[0][f] = 1
	field.Vectors[1][b] = m2vsyntax.MotionVector{X: 0, Y: 0}
	g = &grid.Grid{
		Width:  3,
		Height: 2,
		MBs: []grid.MB{
			{Lost: true}, {Intra: true, Coded: true, Bits: 100}, frame,
			field, {Skipped: true, Forward: true, Prediction: m2vsyntax.FramePrediction}, {Lost: true},
		},
		Quantiser: []uint8{6, 0},
		LostRows:  2,
		Intact:    4,
	}
	o = &state.Output{
		Displayed:  true,
		Misref:     [2]bool{true, false},
		Distance:   [2]int{3, -2},
		Lost:       []bool{true, false, false, false, false, true},
		Reach:      []bool{true, false, true, true, false, true},
		Frac:       []float32{1, 0, 1.0 / 3, 0.5, 0, 1},
		Max:        []float32{1, 0, 0.7, 0.5, 0, 1},
		Score:      make([]float32, 6),
		SrcMotion:  []float32{13.37, 0, 0, 2, 0, 1000.3},
		SrcIntra:   []float32{0, 1, 0.5, 0, 0, 0},
		SrcLost:    []float32{0.5, 0, 0, 0, 0, 1},
		SrcDamage:  []float32{1, 0, 0.5, 1, 0, 0.5},
		SrcUnknown: true,
		PropValue:  []float32{0.6, 0, 1.0 / 3, 0.25, 0, 1},
	}
	return
}

func TestCompute(t *testing.T) {
	t.Parallel()

	g, o := example()
	x := make([]float32, feature.Channels*6)
	s := make([]float32, feature.Scalars)
	for i := range x {
		x[i] = -1
	}
	for i := range s {
		s[i] = -1
	}
	assert.NoError(t, feature.Compute(g, o, feature.Picture{CodingType: m2vsyntax.PictureB, Activity: 255, ActivityKnown: true}, x, s))
	third := 0.333251953125 // 1/3 in half precision
	log101 := math.Log2(101)
	want := [feature.Channels][6]float64{
		feature.ChannelLost:      {1, 0, 0, 0, 0, 1},
		feature.ChannelReachOnly: {0, 0, 1, 1, 0, 0},
		feature.ChannelFrac:      {1, 0, third, 0.5, 0, 1},
		feature.ChannelMax:       {1, 0, 0.7001953125, 0.5, 0, 1},
		feature.ChannelIntra:     {0, 1, 0, 0, 0, 0},
		feature.ChannelSkipped:   {0, 0, 0, 0, 1, 0},
		feature.ChannelCoded:     {0, 1, 0, 0, 0, 0},
		feature.ChannelForward:   {0, 0, 1, 1, 1, 0},
		feature.ChannelBackward:  {0, 0, 0, 1, 0, 0},
		feature.ChannelField:     {0, 0, 0, 1, 0, 0},
		// (8, -6) half samples are (4, -3) pixels; the field vectors give
		// (3, 2) and (0, -1) half samples, (1.5, 1) and (0, -0.5) pixels.
		feature.ChannelForwardX:   {0, 0, 4.0 / 12, 1.5 / 9.5, 0, 0},
		feature.ChannelForwardY:   {0, 0, -3.0 / 11, 1.0 / 9, 0, 0},
		feature.ChannelBackwardX:  {0, 0, 0, 0, 0, 0},
		feature.ChannelBackwardY:  {0, 0, 0, -0.5 / 8.5, 0, 0},
		feature.ChannelVectorDiff: {0, 0, 0, 7.5 / 15.5, 0, 0},
		// 40000 bits count as 32767.
		feature.ChannelBits:      {0, log101 / 16, 4.0 / 16, 15.0 / 16, 0, 0},
		feature.ChannelQuantiser: {0, 6.0 / 31, 6.0 / 31, 0, 0, 0},
		// 13.37 and 1000.3 round to 13.3671875 and 1000.5.
		feature.ChannelSrcMotion: {13.3671875 / 21.3671875, 0, 0, 0.2, 0, 1000.5 / 1008.5},
		feature.ChannelSrcIntra:  {0, 1, 0.5, 0, 0, 0},
		feature.ChannelSrcLost:   {0.5, 0, 0, 0, 0, 1},
		feature.ChannelSrcDamage: {1, 0, 0.5, 1, 0, 0.5},
		feature.ChannelPropValue: {0.60009765625, 0, third, 0.25, 0, 1},
	}
	for c := range feature.Channels {
		for i := range 6 {
			assert.InDelta(t, want[c][i], x[c*6+i], 1e-7, "channel %s, macroblock %d", feature.ChannelNames[c], i)
		}
	}
	wantScalars := [feature.Scalars]float64{
		0, 0, 1,
		2.0 / 6, 4.0 / 6,
		1, 0,
		3.0 / 8, 2.0 / 8,
		1, 1,
		1.0 / 4,
		(log101 + 4 + 15 + 0) / 4 / 16,
		6.0 / 31,
		1,
		0.5,
		(0.60009765625 + third + 0.25 + 1) / 6,
	}
	for i := range feature.Scalars {
		assert.InDelta(t, wantScalars[i], s[i], 1e-7, "scalar %s", feature.ScalarNames[i])
	}
}

func TestCompute_Scalars(t *testing.T) {
	t.Parallel()

	allLost := func() (g *grid.Grid, o *state.Output) {
		g, o = example()
		for i := range g.MBs {
			g.MBs[i] = grid.MB{Lost: true}
			o.Lost[i] = true
		}
		g.Quantiser = []uint8{0, 0}
		o.Distance = [2]int{-state.MaxDistance, 0}
		return
	}
	testcases := []struct {
		name    string
		grid    func() (g *grid.Grid, o *state.Output)
		picture feature.Picture
		want    map[int]float32
	}{
		{
			name: "I picture with unknown activity", grid: example,
			picture: feature.Picture{CodingType: m2vsyntax.PictureI},
			want:    map[int]float32{feature.ScalarI: 1, feature.ScalarP: 0, feature.ScalarB: 0, feature.ScalarActivity: 0, feature.ScalarActivityKnown: 0},
		},
		{
			name: "P picture", grid: example,
			picture: feature.Picture{CodingType: m2vsyntax.PictureP, Activity: 1, ActivityKnown: true},
			want:    map[int]float32{feature.ScalarI: 0, feature.ScalarP: 1, feature.ScalarB: 0, feature.ScalarActivity: 1.0 / 8, feature.ScalarActivityKnown: 1},
		},
		{
			name: "nothing intact", grid: allLost,
			picture: feature.Picture{CodingType: m2vsyntax.PictureP},
			want: map[int]float32{
				feature.ScalarLost: 1, feature.ScalarIntra: 0, feature.ScalarBits: 0, feature.ScalarQuantiser: 0,
				feature.ScalarDistanceForward: 127.0 / 8,
			},
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			g, o := tc.grid()
			x := make([]float32, feature.Channels*6)
			s := make([]float32, feature.Scalars)
			assert.NoError(t, feature.Compute(g, o, tc.picture, x, s))
			for i, v := range tc.want {
				assert.Equal(t, v, s[i], feature.ScalarNames[i])
			}
		})
	}
}

func TestCompute_Field(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name       string
		prediction m2vsyntax.Prediction
		want       float32
	}{
		{name: "frame", prediction: m2vsyntax.FramePrediction},
		{name: "field", prediction: m2vsyntax.FieldPrediction, want: 1},
		{name: "dual prime", prediction: m2vsyntax.DualPrime, want: 1},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			g := &grid.Grid{Width: 1, Height: 1, MBs: []grid.MB{{Forward: true, Prediction: tc.prediction}}, Quantiser: []uint8{1}, Intact: 1}
			o := &state.Output{
				Lost: []bool{false}, Reach: []bool{false}, Frac: []float32{0}, Max: []float32{0}, Score: []float32{0},
				SrcMotion: []float32{0}, SrcIntra: []float32{0}, SrcLost: []float32{0}, SrcDamage: []float32{0}, PropValue: []float32{0},
			}
			x := make([]float32, feature.Channels)
			assert.NoError(t, feature.Compute(g, o, feature.Picture{CodingType: m2vsyntax.PictureP}, x, make([]float32, feature.Scalars)))
			assert.Equal(t, tc.want, x[feature.ChannelField])
		})
	}
}

func TestCompute_Size(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name     string
		change   func(g *grid.Grid, o *state.Output)
		channels int
		scalars  int
	}{
		{name: "short channel buffer", change: func(g *grid.Grid, o *state.Output) {}, channels: feature.Channels - 1, scalars: feature.Scalars},
		{name: "short scalar buffer", change: func(g *grid.Grid, o *state.Output) {}, channels: feature.Channels, scalars: feature.Scalars - 1},
		{name: "grid", change: func(g *grid.Grid, o *state.Output) { g.MBs = g.MBs[:5] }, channels: feature.Channels, scalars: feature.Scalars},
		{name: "quantiser", change: func(g *grid.Grid, o *state.Output) { g.Quantiser = nil }, channels: feature.Channels, scalars: feature.Scalars},
		{name: "output", change: func(g *grid.Grid, o *state.Output) { o.PropValue = nil }, channels: feature.Channels, scalars: feature.Scalars},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			g, o := example()
			tc.change(g, o)
			err := feature.Compute(g, o, feature.Picture{}, make([]float32, tc.channels*6), make([]float32, tc.scalars))
			assert.ErrorIs(t, err, feature.ErrSize)
		})
	}
}

func TestNames(t *testing.T) {
	t.Parallel()

	assert.Equal(t, "prop_value", feature.ChannelNames[feature.ChannelPropValue])
	assert.Equal(t, "quant", feature.ChannelNames[feature.ChannelQuantiser])
	assert.Equal(t, "prop_value_mean", feature.ScalarNames[feature.ScalarPropValue])
	assert.Equal(t, "src_unknown", feature.ScalarNames[feature.ScalarSrcUnknown])
	assert.Equal(t, feature.Channels-1, feature.ChannelPropValue)
	assert.Equal(t, feature.Scalars-1, feature.ScalarPropValue)
}
