package feature_test

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/internal/feature"
	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
)

func TestLayouts(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name               string
		layout             feature.Layout
		schema             int
		channels, scalars  int
		nonRecurrent       [2]int
		pixelOffsets       [2]int
		firstPix, lastName string
	}{
		{
			name: "A", layout: feature.LayoutA, schema: 1, channels: 22, scalars: 17,
			nonRecurrent: [2]int{21, 16}, pixelOffsets: [2]int{21, 16}, lastName: "prop_value",
		},
		{
			name: "B", layout: feature.LayoutB, schema: 2, channels: 35, scalars: 21,
			nonRecurrent: [2]int{34, 20}, pixelOffsets: [2]int{21, 16}, firstPix: "b_max", lastName: "prop_value",
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			l := tc.layout
			assert.Equal(t, tc.schema, l.Schema)
			assert.Equal(t, tc.channels, l.Channels)
			assert.Equal(t, tc.scalars, l.Scalars)
			c, s := l.NonRecurrent()
			assert.Equal(t, tc.nonRecurrent, [2]int{c, s})
			assert.Equal(t, tc.pixelOffsets, [2]int{l.PixelChannelOffset(), l.PixelScalarOffset()})
			channels, scalars := l.ChannelNames(), l.ScalarNames()
			assert.Len(t, channels, l.Channels)
			assert.Len(t, scalars, l.Scalars)
			assert.Equal(t, tc.lastName, channels[len(channels)-1])
			assert.Equal(t, "prop_value_mean", scalars[len(scalars)-1])
			assert.Equal(t, feature.ChannelNames[:21], channels[:21])
			assert.Equal(t, feature.ScalarNames[:16], scalars[:16])
			if tc.firstPix != "" {
				assert.Equal(t, tc.firstPix, channels[l.PixelChannelOffset()])
				assert.Equal(t, pixel.ChannelNames[:], channels[21:34])
				assert.Equal(t, pixel.ScalarNames[:], scalars[16:20])
			}
		})
	}
}

func TestAssemble(t *testing.T) {
	t.Parallel()

	const n = 2
	// Every value tells where it comes from: base channel c of macroblock i
	// is 100c+i, pixel channel c is 1000+100c+i; scalars likewise.
	base := make([]float32, feature.Channels*n)
	for i := range base {
		base[i] = float32(100*(i/n) + i%n)
	}
	baseScalars := make([]float32, feature.Scalars)
	for i := range baseScalars {
		baseScalars[i] = float32(i)
	}
	pix := make([]float32, pixel.Channels*n)
	for i := range pix {
		pix[i] = float32(1000 + 100*(i/n) + i%n)
	}
	pixScalars := []float32{1000, 1001, 1002, 1003}
	l := feature.LayoutB
	testcases := []struct {
		name      string
		recurrent bool
	}{
		{name: "recurrent", recurrent: true},
		{name: "not recurrent"},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			channels, scalars := l.NonRecurrent()
			if tc.recurrent {
				channels, scalars = l.Channels, l.Scalars
			}
			x := make([]float32, channels*n)
			s := make([]float32, scalars)
			assert.NoError(t, l.Assemble(x, s, base, baseScalars, pix, pixScalars, n, tc.recurrent))
			assert.Equal(t, base[:21*n], x[:21*n])
			assert.Equal(t, pix, x[21*n:34*n])
			assert.Equal(t, baseScalars[:16], s[:16])
			assert.Equal(t, pixScalars, s[16:20])
			if tc.recurrent {
				assert.Equal(t, []float32{2100, 2101}, x[34*n:])
				assert.Equal(t, float32(16), s[20])
			}
		})
	}
	// Model A takes the base as it is.
	x := make([]float32, feature.Channels*n)
	s := make([]float32, feature.Scalars)
	assert.NoError(t, feature.LayoutA.Assemble(x, s, base, baseScalars, nil, nil, n, true))
	assert.Equal(t, base, x)
	assert.Equal(t, baseScalars, s)
}

func TestAssembleErrors(t *testing.T) {
	t.Parallel()

	const n = 3
	l := feature.LayoutB
	good := func() [6][]float32 {
		return [6][]float32{
			make([]float32, l.Channels*n), make([]float32, l.Scalars),
			make([]float32, feature.Channels*n), make([]float32, feature.Scalars),
			make([]float32, pixel.Channels*n), make([]float32, pixel.Scalars),
		}
	}
	for k := range 6 {
		b := good()
		b[k] = b[k][:len(b[k])-1]
		assert.ErrorIs(t, l.Assemble(b[0], b[1], b[2], b[3], b[4], b[5], n, true), feature.ErrLayout, "buffer %d", k)
	}
	b := good()
	assert.ErrorIs(t, l.Assemble(b[0], b[1], b[2], b[3], b[4], b[5], n, false), feature.ErrLayout)
	assert.ErrorIs(t, l.Assemble(nil, b[1], nil, b[3], nil, b[5], -1, true), feature.ErrLayout)
	assert.NoError(t, l.Assemble(b[0], b[1], b[2], b[3], b[4], b[5], n, true))
}
