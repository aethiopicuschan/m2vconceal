package state_test

import (
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
	"github.com/aethiopicuschan/m2vconceal/internal/state"
)

// picture returns a picture of 2 by 1 macroblocks presented at frame n: an
// intra coded I picture, or a P or B picture predicted with zero vectors.
func picture(t m2vsyntax.PictureCodingType, n int64) (p state.Picture) {
	mb := grid.MB{Intra: true}
	switch t {
	case m2vsyntax.PictureP:
		mb = still
	case m2vsyntax.PictureB:
		mb = stillBoth
	}
	p = state.Picture{Grid: uniform(2, 1, mb), CodingType: t, PTS: at(n), DTS: -1, FramePeriod: period}
	return
}

// frameOf returns a packed frame of a picture of 2 by 1 macroblocks, 32 by
// 16 samples, whose samples are all v.
func frameOf(v byte) (f *pixel.Frame) {
	f = &pixel.Frame{Width: 32, Height: 16, YStride: 32, CStride: 16}
	f.Y = make([]byte, 32*16)
	f.Cb = make([]byte, 16*8)
	f.Cr = make([]byte, 16*8)
	for _, plane := range [][]byte{f.Y, f.Cb, f.Cr} {
		for i := range plane {
			plane[i] = v
		}
	}
	return
}

// sample returns the first luminance sample of f, or -1 for nil.
func sample(f *pixel.Frame) (v int) {
	v = -1
	if f != nil {
		v = int(f.Y[0])
	}
	return
}

// frameStep is a call to the tracker and what it should report.
type frameStep struct {
	// call is "step", "skip", "skipframe", "reset" or "setframe".
	call string
	// coding and n give the picture of step, and anchor that of Skip.
	coding m2vsyntax.PictureCodingType
	n      int64
	anchor state.Anchor
	// frame is the value of the frame of setframe and skipframe, 0 for
	// nil.
	frame byte
	// ok is what setframe and skipframe report.
	ok bool
	// a1 and a2 are the first samples of Frames after the call, -1 for
	// nil.
	a1, a2 int
}

func TestFrames(t *testing.T) {
	t.Parallel()

	I, P, B := m2vsyntax.PictureI, m2vsyntax.PictureP, m2vsyntax.PictureB
	testcases := []struct {
		name  string
		steps []frameStep
	}{
		{
			name: "anchors move on",
			steps: []frameStep{
				{call: "step", coding: I, n: 2, a1: -1, a2: -1},
				{call: "setframe", frame: 10, ok: true, a1: -1, a2: -1},
				{call: "step", coding: B, n: 0, a1: 10, a2: -1},
				{call: "setframe", frame: 99, a1: 10, a2: -1},
				{call: "step", coding: P, n: 5, a1: 10, a2: -1},
				{call: "setframe", frame: 20, ok: true, a1: 10, a2: -1},
				{call: "step", coding: B, n: 3, a1: 20, a2: 10},
				{call: "step", coding: P, n: 8, a1: 20, a2: 10},
				// The frame of the new anchor does not overwrite A2 of the
				// picture just stepped.
				{call: "setframe", frame: 30, ok: true, a1: 20, a2: 10},
				{call: "step", coding: B, n: 6, a1: 30, a2: 20},
				{call: "step", coding: P, n: 11, a1: 30, a2: 20},
				{call: "setframe", frame: 40, ok: true, a1: 30, a2: 20},
				{call: "step", coding: I, n: 14, a1: 40, a2: 30},
				{call: "setframe", frame: 50, ok: true, a1: 40, a2: 30},
				{call: "step", coding: B, n: 12, a1: 50, a2: 40},
			},
		},
		{
			name: "anchor without a frame",
			steps: []frameStep{
				{call: "step", coding: I, n: 2, a1: -1, a2: -1},
				{call: "setframe", frame: 10, ok: true, a1: -1, a2: -1},
				{call: "step", coding: P, n: 5, a1: 10, a2: -1},
				{call: "step", coding: B, n: 3, a1: -1, a2: 10},
				{call: "step", coding: P, n: 8, a1: -1, a2: 10},
				{call: "setframe", frame: 30, ok: true, a1: -1, a2: 10},
				{call: "step", coding: B, n: 6, a1: 30, a2: -1},
			},
		},
		{
			name: "frames that cannot be stored",
			steps: []frameStep{
				{call: "step", coding: I, n: 2, a1: -1, a2: -1},
				// 0 is nil.
				{call: "setframe", frame: 0, a1: -1, a2: -1},
				{call: "setframe", frame: 1, ok: true, a1: -1, a2: -1},
				{call: "skip", anchor: state.AnchorNo, a1: -1, a2: -1},
				{call: "setframe", frame: 2, a1: -1, a2: -1},
				{call: "step", coding: P, n: 5, a1: 1, a2: -1},
				{call: "reset", a1: -1, a2: -1},
				{call: "setframe", frame: 3, a1: -1, a2: -1},
				{call: "step", coding: P, n: 8, a1: -1, a2: -1},
			},
		},
		{
			name: "skipped anchors",
			steps: []frameStep{
				{call: "step", coding: I, n: 2, a1: -1, a2: -1},
				{call: "setframe", frame: 10, ok: true, a1: -1, a2: -1},
				{call: "skipframe", anchor: state.AnchorYes, n: 5, frame: 20, ok: true, a1: -1, a2: -1},
				{call: "step", coding: B, n: 3, a1: 20, a2: 10},
				{call: "skipframe", anchor: state.AnchorUnknown, n: 8, frame: 0, a1: -1, a2: -1},
				{call: "step", coding: B, n: 6, a1: -1, a2: 20},
				{call: "skipframe", anchor: state.AnchorNo, n: 7, frame: 25, a1: -1, a2: -1},
				{call: "step", coding: B, n: 7, a1: -1, a2: 20},
				{call: "skip", anchor: state.AnchorYes, n: 11, a1: -1, a2: -1},
				{call: "step", coding: P, n: 14, a1: -1, a2: -1},
				{call: "setframe", frame: 40, ok: true, a1: -1, a2: -1},
				{call: "skipframe", anchor: state.AnchorYes, n: 17, frame: 50, ok: true, a1: -1, a2: -1},
				{call: "step", coding: P, n: 20, a1: 50, a2: 40},
			},
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			tracker := state.New()
			for k, s := range tc.steps {
				var f *pixel.Frame
				if s.frame != 0 {
					f = frameOf(s.frame)
				}
				switch s.call {
				case "step":
					tracker.Step(picture(s.coding, s.n))
				case "skip":
					tracker.Skip(at(s.n), -1, s.anchor)
				case "skipframe":
					assert.Equal(t, s.ok, tracker.SkipFrame(at(s.n), -1, s.anchor, f), "call %d", k)
				case "reset":
					tracker.Reset()
				case "setframe":
					assert.Equal(t, s.ok, tracker.SetFrame(f), "call %d", k)
				}
				a1, a2 := tracker.Frames()
				assert.Equal(t, [2]int{s.a1, s.a2}, [2]int{sample(a1), sample(a2)}, "call %d", k)
			}
		})
	}
}

func TestSetFrameSize(t *testing.T) {
	t.Parallel()

	// A frame of 1 by 1 macroblocks does not fit a picture of 2 by 1, nor
	// does one that is not valid.
	small := &pixel.Frame{Width: 16, Height: 16, Y: make([]byte, 256), Cb: make([]byte, 64), Cr: make([]byte, 64), YStride: 16, CStride: 8}
	broken := frameOf(1)
	broken.Y = broken.Y[:10]
	tracker := state.New()
	tracker.Step(picture(m2vsyntax.PictureI, 2))
	assert.False(t, tracker.SetFrame(small))
	assert.False(t, tracker.SetFrame(broken))
	assert.False(t, tracker.SkipFrame(at(5), -1, state.AnchorYes, broken))
	// A skipped picture has no known size: any valid frame is stored.
	assert.True(t, tracker.SkipFrame(at(5), -1, state.AnchorYes, small))
	tracker.Step(picture(m2vsyntax.PictureP, 8))
	a1, a2 := tracker.Frames()
	assert.Equal(t, 16, a1.Width)
	assert.Nil(t, a2)
}

func TestSetFrameCopies(t *testing.T) {
	t.Parallel()

	tracker := state.New()
	tracker.Step(picture(m2vsyntax.PictureI, 2))
	f := frameOf(7)
	f.YStride, f.CStride = 32, 16
	assert.True(t, tracker.SetFrame(f))
	// The tracker keeps a copy: changing the frame of the caller does not
	// change it.
	f.Y[0], f.Cb[0], f.Cr[0] = 1, 2, 3
	tracker.Step(picture(m2vsyntax.PictureP, 5))
	a1, _ := tracker.Frames()
	assert.Equal(t, byte(7), a1.Y[0])
	assert.Equal(t, byte(7), a1.Cb[0])
	assert.Equal(t, byte(7), a1.Cr[0])
	assert.NotZero(t, a1.ID)
}

func TestSetFrameBuffers(t *testing.T) {
	// No t.Parallel: testing.AllocsPerRun needs a sequential test.
	tracker := state.New()
	buffers := map[*pixel.Frame]bool{}
	n := int64(2)
	for range 10 {
		tracker.Step(picture(m2vsyntax.PictureP, n))
		n += 3
		assert.True(t, tracker.SetFrame(frameOf(byte(n))))
		tracker.Step(picture(m2vsyntax.PictureB, n-4))
		a1, a2 := tracker.Frames()
		buffers[a1] = true
		if a2 != nil {
			buffers[a2] = true
		}
	}
	// The anchors take turns with three buffers.
	assert.Len(t, buffers, 3)
	tracker.Step(picture(m2vsyntax.PictureP, n))
	f := frameOf(1)
	allocs := testing.AllocsPerRun(10, func() {
		tracker.SetFrame(f)
	})
	assert.Zero(t, allocs)
}
