package m2vtest_test

import (
	"bytes"
	"io"
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
	"github.com/aethiopicuschan/m2vconceal/training/internal/frames"
	"github.com/aethiopicuschan/m2vconceal/training/internal/m2vtest"
)

func TestFrames(t *testing.T) {
	t.Parallel()

	s := m2vtest.Synthetic{Seed: 3, GOPs: 2, Anchors: 2, Width: 4, Height: 2}
	_, pts := m2vtest.Synthesize(s)
	data := m2vtest.Frames(s, pts)
	assert.Equal(t, data, m2vtest.Frames(s, pts))
	r := frames.NewReader(bytes.NewReader(data))
	var f pixel.Frame
	var got []int64
	for {
		t0, err := r.Next(&f)
		if err == io.EOF {
			break
		}
		if !assert.NoError(t, err) {
			return
		}
		assert.True(t, f.Fits(4, 2))
		got = append(got, t0)
	}
	// Display order.
	assert.Len(t, got, len(pts))
	assert.IsNonDecreasing(t, got)
	// Frames differ from picture to picture.
	a, b := m2vtest.DecodedFrame(32, 32, 1), m2vtest.DecodedFrame(32, 32, 2)
	assert.NotEqual(t, a.Y, b.Y)
	assert.Equal(t, a.Y, m2vtest.DecodedFrame(32, 32, 1).Y)
}
