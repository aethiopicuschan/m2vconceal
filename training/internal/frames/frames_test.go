package frames_test

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
	"github.com/aethiopicuschan/m2vconceal/training/internal/frames"
)

// frame returns a frame of w by h samples with strides wider than its
// planes, whose samples are v plus their index in the plane.
func frame(w int, h int, v byte) (f *pixel.Frame) {
	f = &pixel.Frame{Width: w, Height: h, YStride: w + 2, CStride: w/2 + 1}
	f.Y = make([]byte, f.YStride*h)
	f.Cb = make([]byte, f.CStride*h/2)
	f.Cr = make([]byte, f.CStride*h/2)
	for i := range f.Y {
		f.Y[i] = v + byte(i)
	}
	for i := range f.Cb {
		f.Cb[i] = v + byte(2*i)
		f.Cr[i] = v + byte(3*i)
	}
	return
}

// samePixels reports whether two frames have the same size and samples.
func samePixels(t *testing.T, want *pixel.Frame, got *pixel.Frame) {
	t.Helper()
	if !assert.Equal(t, [2]int{want.Width, want.Height}, [2]int{got.Width, got.Height}) {
		return
	}
	for y := range want.Height {
		assert.Equal(t, want.Y[y*want.YStride:y*want.YStride+want.Width], got.Y[y*got.YStride:y*got.YStride+got.Width])
	}
	for y := range want.Height / 2 {
		w := want.Width / 2
		assert.Equal(t, want.Cb[y*want.CStride:y*want.CStride+w], got.Cb[y*got.CStride:y*got.CStride+w])
		assert.Equal(t, want.Cr[y*want.CStride:y*want.CStride+w], got.Cr[y*got.CStride:y*got.CStride+w])
	}
}

func TestRoundTrip(t *testing.T) {
	t.Parallel()

	var b bytes.Buffer
	w := frames.NewWriter(&b)
	written := []*pixel.Frame{frame(4, 2, 1), frame(8, 6, 50), frame(2, 2, 200)}
	stamps := []int64{90000, -1, 1<<33 - 1}
	for k, f := range written {
		assert.NoError(t, w.Write(stamps[k], f))
	}
	assert.NoError(t, w.Close())
	// The magic, then 16 bytes of header and 1.5 bytes per sample.
	assert.Equal(t, 8+3*16+(8+48+4)*3/2, b.Len())
	assert.Equal(t, frames.Magic, b.String()[:8])
	r := frames.NewReader(&b)
	var f pixel.Frame
	for k, want := range written {
		pts, err := r.Next(&f)
		assert.NoError(t, err)
		assert.Equal(t, stamps[k], pts)
		assert.Equal(t, f.Width, f.YStride)
		assert.Equal(t, f.Width/2, f.CStride)
		assert.Zero(t, f.ID)
		samePixels(t, want, &f)
	}
	_, err := r.Next(&f)
	assert.Equal(t, io.EOF, err)
}

func TestEmptyStream(t *testing.T) {
	t.Parallel()

	var b bytes.Buffer
	w := frames.NewWriter(&b)
	assert.NoError(t, w.Close())
	assert.NoError(t, w.Close())
	assert.Equal(t, frames.Magic, b.String())
	_, err := frames.NewReader(&b).Next(&pixel.Frame{})
	assert.Equal(t, io.EOF, err)
}

// record returns the bytes of a record with the given header and samples.
func record(pts int64, w int32, h int32, samples int) (b []byte) {
	b = binary.LittleEndian.AppendUint64(nil, uint64(pts))
	b = binary.LittleEndian.AppendUint32(b, uint32(w))
	b = binary.LittleEndian.AppendUint32(b, uint32(h))
	b = append(b, make([]byte, samples)...)
	return
}

func TestReaderErrors(t *testing.T) {
	t.Parallel()

	magic := []byte(frames.Magic)
	testcases := []struct {
		name string
		data []byte
		want error
	}{
		{name: "empty", data: nil, want: frames.ErrMagic},
		{name: "other magic", data: []byte("M2VCFRM2"), want: frames.ErrMagic},
		{name: "short magic", data: []byte("M2V"), want: frames.ErrMagic},
		{name: "short header", data: append(magic, 1, 2, 3), want: frames.ErrRecord},
		{name: "odd width", data: append(magic, record(0, 3, 2, 9)...), want: frames.ErrRecord},
		{name: "odd height", data: append(magic, record(0, 2, 3, 9)...), want: frames.ErrRecord},
		{name: "no width", data: append(magic, record(0, 0, 2, 0)...), want: frames.ErrRecord},
		{name: "negative height", data: append(magic, record(0, 2, -2, 0)...), want: frames.ErrRecord},
		{name: "too wide", data: append(magic, record(0, frames.MaxSize+2, 2, 0)...), want: frames.ErrRecord},
		{name: "too high", data: append(magic, record(0, 2, frames.MaxSize+2, 0)...), want: frames.ErrRecord},
		{name: "invalid time stamp", data: append(magic, record(-2, 2, 2, 6)...), want: frames.ErrRecord},
		{name: "truncated luminance", data: append(magic, record(0, 4, 2, 7)...), want: frames.ErrRecord},
		{name: "truncated chrominance", data: append(magic, record(0, 4, 2, 11)...), want: frames.ErrRecord},
		{name: "fine", data: append(magic, record(0, 4, 2, 12)...)},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			_, err := frames.NewReader(bytes.NewReader(tc.data)).Next(&pixel.Frame{})
			if tc.want == nil {
				assert.NoError(t, err)
				return
			}
			assert.ErrorIs(t, err, tc.want)
		})
	}
}

// failing is a writer that fails after n bytes.
type failing struct {
	// n is the number of bytes it still takes.
	n int
}

// errFailing is the error of failing.
var errFailing = errors.New("failing writer")

// Write takes up to n bytes.
func (f *failing) Write(p []byte) (n int, err error) {
	if len(p) > f.n {
		n, f.n, err = f.n, 0, errFailing
		return
	}
	f.n -= len(p)
	n = len(p)
	return
}

func TestWriterErrors(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name  string
		limit int
		pts   int64
		frame *pixel.Frame
		want  error
	}{
		{name: "invalid frame", limit: 1000, frame: &pixel.Frame{Width: 2}, want: frames.ErrRecord},
		{name: "too large", limit: 1000, frame: &pixel.Frame{Width: frames.MaxSize + 2, Height: 2}, want: frames.ErrRecord},
		{name: "invalid time stamp", limit: 1000, pts: -2, frame: frame(2, 2, 0), want: frames.ErrRecord},
		{name: "magic", limit: 4, frame: frame(2, 2, 0), want: errFailing},
		{name: "header", limit: 10, frame: frame(2, 2, 0), want: errFailing},
		{name: "luminance", limit: 25, frame: frame(2, 2, 0), want: errFailing},
		{name: "chrominance", limit: 29, frame: frame(2, 2, 0), want: errFailing},
		{name: "fine", limit: 30, frame: frame(2, 2, 0)},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			err := frames.NewWriter(&failing{n: tc.limit}).Write(tc.pts, tc.frame)
			if tc.want == nil {
				assert.NoError(t, err)
				return
			}
			assert.ErrorIs(t, err, tc.want)
		})
	}
}
