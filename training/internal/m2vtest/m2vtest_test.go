package m2vtest_test

import (
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/training/internal/m2vtest"
)

// picture returns the syntax of a frame picture of the given type, 4
// macroblocks wide, with f_code 3 in all directions.
func picture(t m2vsyntax.PictureCodingType) (p m2vsyntax.Picture) {
	p = m2vsyntax.Picture{
		CodingType:   t,
		Structure:    m2vsyntax.FramePicture,
		FCode:        [2][2]uint8{{3, 3}, {3, 3}},
		ChromaFormat: m2vsyntax.Chroma420,
		MBWidth:      4,
	}
	return
}

func TestSlice(t *testing.T) {
	t.Parallel()

	field := m2vtest.MB{Forward: true, Prediction: m2vsyntax.FieldPrediction}
	field.Vectors[0][m2vsyntax.Forward] = m2vsyntax.MotionVector{X: 3, Y: -2}
	field.Vectors[1][m2vsyntax.Forward] = m2vsyntax.MotionVector{X: -1, Y: 5}
	field.FieldSelect[0][m2vsyntax.Forward] = 1
	testcases := []struct {
		name    string
		picture m2vsyntax.Picture
		column  int
		mbs     []m2vtest.MB
		// want lists per macroblock: column, intra, skipped, forward,
		// backward and the forward and backward frame vectors.
		want []m2vsyntax.Macroblock
	}{
		{
			name:    "intra",
			picture: picture(m2vsyntax.PictureI),
			mbs:     []m2vtest.MB{m2vtest.Intra, m2vtest.Intra, m2vtest.Intra, m2vtest.Intra},
			want: []m2vsyntax.Macroblock{
				{Column: 0, Intra: true}, {Column: 1, Intra: true}, {Column: 2, Intra: true}, {Column: 3, Intra: true},
			},
		},
		{
			name:    "P with skipped macroblocks",
			picture: picture(m2vsyntax.PictureP),
			column:  0,
			mbs:     []m2vtest.MB{m2vtest.Frame(m2vtest.MV(2, 4), nil), m2vtest.Skip, m2vtest.Skip, m2vtest.Frame(m2vtest.MV(-7, 1), nil)},
			want: []m2vsyntax.Macroblock{
				{Column: 0, MotionForward: true, Vectors: [2][2]m2vsyntax.MotionVector{{{X: 2, Y: 4}}}},
				{Column: 1, Skipped: true, MotionForward: true},
				{Column: 2, Skipped: true, MotionForward: true},
				{Column: 3, MotionForward: true, Vectors: [2][2]m2vsyntax.MotionVector{{{X: -7, Y: 1}}}},
			},
		},
		{
			name:    "B starting in a later column",
			picture: picture(m2vsyntax.PictureB),
			column:  1,
			mbs:     []m2vtest.MB{m2vtest.Frame(m2vtest.MV(1, 1), m2vtest.MV(-1, -1)), m2vtest.Frame(nil, m2vtest.MV(5, 0)), m2vtest.Intra},
			want: []m2vsyntax.Macroblock{
				{Column: 1, MotionForward: true, MotionBackward: true, Vectors: [2][2]m2vsyntax.MotionVector{{{X: 1, Y: 1}, {X: -1, Y: -1}}}},
				{Column: 2, MotionBackward: true, Vectors: [2][2]m2vsyntax.MotionVector{{{}, {X: 5, Y: 0}}}},
				{Column: 3, Intra: true},
			},
		},
		{
			name:    "field prediction",
			picture: picture(m2vsyntax.PictureP),
			mbs:     []m2vtest.MB{field},
			want: []m2vsyntax.Macroblock{
				{Column: 0, MotionForward: true, Vectors: field.Vectors, FieldSelect: field.FieldSelect},
			},
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			var s m2vsyntax.Slice
			err := s.Parse(m2vtest.Slice(tc.picture, 5, tc.column, tc.mbs...), tc.picture)
			assert.NoError(t, err)
			if !assert.Len(t, s.Macroblocks, len(tc.want)) {
				return
			}
			for i, want := range tc.want {
				got := s.Macroblocks[i]
				assert.Equal(t, want.Column, got.Column, i)
				assert.Equal(t, want.Intra, got.Intra, i)
				assert.Equal(t, want.Skipped, got.Skipped, i)
				assert.Equal(t, want.MotionForward, got.MotionForward, i)
				assert.Equal(t, want.MotionBackward, got.MotionBackward, i)
				assert.Equal(t, want.Vectors, got.Vectors, i)
				assert.Equal(t, want.FieldSelect, got.FieldSelect, i)
			}
		})
	}
}

func TestSlicePanics(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name string
		mbs  []m2vtest.MB
	}{
		{name: "leading skipped macroblock", mbs: []m2vtest.MB{m2vtest.Skip, m2vtest.Intra}},
		{name: "trailing skipped macroblock", mbs: []m2vtest.MB{m2vtest.Intra, m2vtest.Skip}},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			assert.Panics(t, func() { m2vtest.Slice(picture(m2vsyntax.PictureP), 1, 0, tc.mbs...) })
		})
	}
}
