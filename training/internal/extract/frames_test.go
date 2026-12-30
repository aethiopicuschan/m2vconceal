package extract_test

import (
	"bytes"
	"errors"
	"slices"
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
	"github.com/aethiopicuschan/m2vconceal/training/internal/extract"
	"github.com/aethiopicuschan/m2vconceal/training/internal/m2vtest"
)

// fakeFrames gives frames of 64 by 64 samples, which fit the pictures of 4
// by 4 macroblocks of the synthetic streams, whose first sample is the
// temporal_reference. It records the time stamps asked for.
type fakeFrames struct {
	// missing holds the temporal_references without a frame, fail the
	// time stamp at which Frame fails (0 for none).
	missing []int
	fail    int64
	// asked holds the temporal_references asked for, in order.
	asked []int
}

// errFrames is the error of fakeFrames.
var errFrames = errors.New("no frames")

// Frame returns the frame of the picture presented at pts.
func (f *fakeFrames) Frame(t int64) (frame *pixel.Frame, err error) {
	tr := int((t - base) / period)
	f.asked = append(f.asked, tr)
	if t == f.fail {
		err = errFrames
		return
	}
	if slices.Contains(f.missing, tr) {
		return
	}
	frame = &pixel.Frame{Width: 64, Height: 64, Y: make([]byte, 64*64), Cb: make([]byte, 32*32), Cr: make([]byte, 32*32), YStride: 64, CStride: 32}
	frame.Y[0] = byte(tr)
	return
}

// visit is what Visit saw of a picture: the temporal_references of the
// frames (-1 for none).
type visit struct {
	// frame, a1 and a2 are those of the picture and its anchors.
	frame, a1, a2 int
}

// marker returns the first sample of a frame, or -1 for nil.
func marker(f *pixel.Frame) (v int) {
	v = -1
	if f != nil {
		v = int(f.Y[0])
	}
	return
}

func TestFrames(t *testing.T) {
	t.Parallel()

	// P8 is a pair of field pictures, which is skipped as one picture.
	fieldP := syntax(m2vsyntax.PictureP)
	fieldP.Structure = m2vsyntax.TopField
	skipped := gop()
	skipped[6].es = append(
		m2vtest.PictureHeader(m2vtest.Picture{TemporalReference: 8, Syntax: fieldP}),
		m2vtest.PictureHeader(m2vtest.Picture{TemporalReference: 8, Syntax: fieldP})...,
	)
	// B6 has no time stamp.
	noPTS := gop()
	noPTS[7].pts = -1
	testcases := []struct {
		name      string
		units     []unit
		missing   []int
		ambiguous map[int]bool
		asked     []int
		visits    []visit
		counts    extract.Counts
	}{
		{
			// The leading B pictures are not displayed; their frames are
			// not asked for.
			name:   "group of pictures",
			units:  gop(),
			asked:  []int{2, 5, 3, 4, 8, 6, 7},
			visits: []visit{{2, -1, -1}, {-1, 2, -1}, {-1, 2, -1}, {5, 2, -1}, {3, 5, 2}, {4, 5, 2}, {8, 5, 2}, {6, 8, 5}, {7, 8, 5}},
			counts: extract.Counts{FramesPaired: 7, AnchorsWithFrames: 3},
		},
		{
			name:    "missing frame",
			units:   gop(),
			missing: []int{5},
			asked:   []int{2, 5, 3, 4, 8, 6, 7},
			visits:  []visit{{2, -1, -1}, {-1, 2, -1}, {-1, 2, -1}, {-1, 2, -1}, {3, -1, 2}, {4, -1, 2}, {8, -1, 2}, {6, 8, -1}, {7, 8, -1}},
			counts:  extract.Counts{FramesPaired: 6, FramesMissing: 1, AnchorsWithFrames: 2},
		},
		{
			// The frame of P5 is asked for, but not used.
			name:      "ambiguous time stamp",
			units:     gop(),
			ambiguous: map[int]bool{3: true},
			asked:     []int{2, 5, 3, 4, 8, 6, 7},
			visits:    []visit{{2, -1, -1}, {-1, 2, -1}, {-1, 2, -1}, {-1, 2, -1}, {3, -1, 2}, {4, -1, 2}, {8, -1, 2}, {6, 8, -1}, {7, 8, -1}},
			counts:    extract.Counts{FramesPaired: 6, FramesAmbiguous: 1, AnchorsWithFrames: 2},
		},
		{
			name:   "skipped anchor",
			units:  skipped,
			asked:  []int{2, 5, 3, 4, 8, 6, 7},
			visits: []visit{{2, -1, -1}, {-1, 2, -1}, {-1, 2, -1}, {5, 2, -1}, {3, 5, 2}, {4, 5, 2}, {6, 8, 5}, {7, 8, 5}},
			counts: extract.Counts{FramesPaired: 7, AnchorsWithFrames: 3},
		},
		{
			name:    "skipped anchor without a frame",
			units:   skipped,
			missing: []int{8},
			asked:   []int{2, 5, 3, 4, 8, 6, 7},
			visits:  []visit{{2, -1, -1}, {-1, 2, -1}, {-1, 2, -1}, {5, 2, -1}, {3, 5, 2}, {4, 5, 2}, {6, -1, 5}, {7, -1, 5}},
			counts:  extract.Counts{FramesPaired: 6, FramesMissing: 1, AnchorsWithFrames: 2},
		},
		{
			name:   "unknown time stamp",
			units:  noPTS,
			asked:  []int{2, 5, 3, 4, 8, 7},
			visits: []visit{{2, -1, -1}, {-1, 2, -1}, {-1, 2, -1}, {5, 2, -1}, {3, 5, 2}, {4, 5, 2}, {8, 5, 2}, {-1, 8, 5}, {7, 8, 5}},
			counts: extract.Counts{FramesPaired: 6, FramesMissing: 1, AnchorsWithFrames: 3},
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			data, _ := transport(tc.units...)
			source := &fakeFrames{missing: tc.missing}
			var visits []visit
			counts, err := extract.Run(bytes.NewReader(data), nil, extract.Options{
				PID:       -1,
				Frames:    source,
				Ambiguous: tc.ambiguous,
				Visit: func(p *extract.Picture) (err error) {
					visits = append(visits, visit{marker(p.Frame), marker(p.Anchors[0]), marker(p.Anchors[1])})
					return
				},
			})
			if !assert.NoError(t, err) {
				return
			}
			assert.Equal(t, tc.asked, source.asked)
			assert.Equal(t, tc.visits, visits)
			got := extract.Counts{
				FramesPaired: counts.FramesPaired, FramesMissing: counts.FramesMissing,
				FramesAmbiguous: counts.FramesAmbiguous, AnchorsWithFrames: counts.AnchorsWithFrames,
			}
			assert.Equal(t, tc.counts, got)
		})
	}
}

func TestFramesErrors(t *testing.T) {
	t.Parallel()

	fieldP := syntax(m2vsyntax.PictureP)
	fieldP.Structure = m2vsyntax.TopField
	skipped := gop()
	skipped[6].es = append(
		m2vtest.PictureHeader(m2vtest.Picture{TemporalReference: 8, Syntax: fieldP}),
		m2vtest.PictureHeader(m2vtest.Picture{TemporalReference: 8, Syntax: fieldP})...,
	)
	data, _ := transport(skipped...)
	// An error of the frames ends Run, for a picture stepped with and for a
	// skipped one.
	for _, tr := range []int{5, 8} {
		_, err := extract.Run(bytes.NewReader(data), nil, extract.Options{PID: -1, Frames: &fakeFrames{fail: pts(tr)}})
		assert.ErrorIs(t, err, errFrames)
	}
}

func TestPrepareFrames(t *testing.T) {
	t.Parallel()

	// With frames, the ambiguous time stamps are found as with values.
	units := gop()
	units[6].pts = pts(5)
	data, _ := transport(units...)
	options := extract.Options{PID: -1, Frames: &fakeFrames{}}
	reader := bytes.NewReader(data)
	assert.NoError(t, options.PrepareValues(reader))
	assert.Equal(t, map[int]bool{3: true, 6: true}, options.Ambiguous)
	counts, err := extract.Run(reader, nil, options)
	assert.NoError(t, err)
	assert.Equal(t, 2, counts.FramesAmbiguous)
}
