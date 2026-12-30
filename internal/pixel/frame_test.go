package pixel_test

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
)

func TestFrameValid(t *testing.T) {
	t.Parallel()

	good := func() *pixel.Frame {
		return &pixel.Frame{Width: 4, Height: 2, Y: make([]byte, 10), Cb: make([]byte, 2), Cr: make([]byte, 2), YStride: 6, CStride: 3}
	}
	testcases := []struct {
		name   string
		change func(f *pixel.Frame) *pixel.Frame
		want   bool
	}{
		{name: "valid", change: func(f *pixel.Frame) *pixel.Frame { return f }, want: true},
		{name: "nil", change: func(*pixel.Frame) *pixel.Frame { return nil }},
		{name: "odd width", change: func(f *pixel.Frame) *pixel.Frame { f.Width = 3; return f }},
		{name: "odd height", change: func(f *pixel.Frame) *pixel.Frame { f.Height = 3; return f }},
		{name: "no width", change: func(f *pixel.Frame) *pixel.Frame { f.Width = 0; return f }},
		{name: "no height", change: func(f *pixel.Frame) *pixel.Frame { f.Height = 0; return f }},
		{name: "narrow luminance stride", change: func(f *pixel.Frame) *pixel.Frame { f.YStride = 3; return f }},
		{name: "narrow chrominance stride", change: func(f *pixel.Frame) *pixel.Frame { f.CStride = 1; return f }},
		{name: "short Y", change: func(f *pixel.Frame) *pixel.Frame { f.Y = f.Y[:9]; return f }},
		{name: "short Cb", change: func(f *pixel.Frame) *pixel.Frame { f.Cb = f.Cb[:1]; return f }},
		{name: "short Cr", change: func(f *pixel.Frame) *pixel.Frame { f.Cr = nil; return f }},
		{name: "huge luminance stride", change: func(f *pixel.Frame) *pixel.Frame { f.YStride = 1 << 62; return f }},
		{name: "huge chrominance stride", change: func(f *pixel.Frame) *pixel.Frame {
			f.Height, f.Y, f.CStride = 4, make([]byte, 22), 1<<62
			return f
		}},
		{name: "huge height", change: func(f *pixel.Frame) *pixel.Frame { f.Height = 1 << 62; return f }},
		{name: "huge width", change: func(f *pixel.Frame) *pixel.Frame {
			f.Width = 1 << 62
			f.YStride = 1 << 62
			f.CStride = 1 << 61
			return f
		}},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			assert.Equal(t, tc.want, tc.change(good()).Valid())
		})
	}
}

func TestFrameFits(t *testing.T) {
	t.Parallel()

	frame := func(w, h int) *pixel.Frame {
		return &pixel.Frame{Width: w, Height: h, Y: make([]byte, w*h), Cb: make([]byte, w*h/4), Cr: make([]byte, w*h/4), YStride: w, CStride: w / 2}
	}
	testcases := []struct {
		name          string
		frame         *pixel.Frame
		width, height int
		want          bool
	}{
		{name: "1080 lines", frame: frame(1440, 1080), width: 90, height: 68, want: true},
		{name: "1088 lines", frame: frame(1440, 1088), width: 90, height: 68, want: true},
		{name: "one line in the last row", frame: frame(32, 18), width: 2, height: 2, want: true},
		{name: "empty last row", frame: frame(32, 16), width: 2, height: 2},
		{name: "too many lines", frame: frame(32, 34), width: 2, height: 2},
		{name: "other width", frame: frame(48, 32), width: 2, height: 2},
		{name: "empty grid", frame: frame(32, 32), width: 0, height: 0},
		{name: "nil", width: 2, height: 2},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			assert.Equal(t, tc.want, tc.frame.Fits(tc.width, tc.height))
		})
	}
}

func TestFrameCopyFrom(t *testing.T) {
	t.Parallel()

	src := newFrame(32, 4, func(x, y int) byte { return byte(x + 32*y) }, func(x, y int) byte { return byte(x - y) }, func(x, y int) byte { return byte(3 * x * y) })
	var f pixel.Frame
	assert.True(t, f.CopyFrom(src))
	assert.NotZero(t, f.ID)
	assert.Equal(t, 32, f.YStride)
	assert.Equal(t, 16, f.CStride)
	for y := range 4 {
		assert.Equal(t, src.Y[y*src.YStride:y*src.YStride+32], f.Y[y*32:(y+1)*32])
	}
	for y := range 2 {
		assert.Equal(t, src.Cb[y*src.CStride:y*src.CStride+16], f.Cb[y*16:(y+1)*16])
		assert.Equal(t, src.Cr[y*src.CStride:y*src.CStride+16], f.Cr[y*16:(y+1)*16])
	}
	// A copy of a packed frame is the same, with a new ID.
	id := f.ID
	var g pixel.Frame
	assert.True(t, g.CopyFrom(&f))
	assert.Equal(t, f.Y, g.Y)
	assert.Equal(t, f.Cr, g.Cr)
	assert.NotEqual(t, id, g.ID)
	// An invalid frame is not copied.
	before := g
	assert.False(t, g.CopyFrom(&pixel.Frame{Width: 2}))
	assert.Equal(t, before, g)
}

func TestFrameCopyFromAllocations(t *testing.T) {
	// No t.Parallel: testing.AllocsPerRun needs a sequential test.
	src := newFrame(64, 32, constant(1), constant(2), constant(3))
	var f pixel.Frame
	f.CopyFrom(src)
	allocs := testing.AllocsPerRun(10, func() {
		f.CopyFrom(src)
	})
	assert.Zero(t, allocs)
}

func TestReady(t *testing.T) {
	t.Parallel()

	frame := func(h int) *pixel.Frame {
		return &pixel.Frame{Width: 32, Height: h, Y: make([]byte, 32*h), Cb: make([]byte, 8*h), Cr: make([]byte, 8*h), YStride: 32, CStride: 16}
	}
	a, b, c := frame(32), frame(32), frame(30)
	assert.True(t, pixel.Ready(a, b, a, 2, 2))
	assert.False(t, pixel.Ready(a, nil, b, 2, 2))
	assert.False(t, pixel.Ready(a, b, c, 2, 2))
	assert.False(t, pixel.Ready(a, c, b, 2, 2))
	assert.True(t, pixel.Ready(c, c, c, 2, 2))
	assert.False(t, pixel.Ready(a, b, a, 2, 3))
}
