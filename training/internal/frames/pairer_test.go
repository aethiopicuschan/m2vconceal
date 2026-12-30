package frames_test

import (
	"bytes"
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/training/internal/frames"
)

// period is the frame period at 29.97 frames per second.
const period = 3003

// stream returns a stream of frames of 4 by 2 samples presented at the
// given frame numbers (times period, -1 for an unknown time stamp, in
// output order), whose first sample is the frame number.
func stream(t *testing.T, numbers ...int64) (b *bytes.Buffer) {
	t.Helper()
	b = &bytes.Buffer{}
	w := frames.NewWriter(b)
	for _, n := range numbers {
		pts := int64(-1)
		if n >= 0 {
			pts = n * period
		}
		f := frame(4, 2, 0)
		f.Y[0] = byte(n)
		assert.NoError(t, w.Write(pts, f))
	}
	assert.NoError(t, w.Close())
	return
}

// ask is a request of a Pairer for a frame.
type ask struct {
	// n is the frame number asked for, -1 for an unknown time stamp.
	n int64
	// found reports that a frame is expected.
	found bool
}

func TestPairer(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name    string
		output  []int64
		options frames.Options
		asks    []ask
		counts  frames.Counts
	}{
		{
			// Two B pictures between the reference pictures: decode order
			// I2 B0 B1 P5 B3 B4 P8 B6 B7, output in display order.
			name:   "display order",
			output: []int64{0, 1, 2, 3, 4, 5, 6, 7, 8},
			asks:   []ask{{2, true}, {0, true}, {1, true}, {5, true}, {3, true}, {4, true}, {8, true}, {6, true}, {7, true}},
			counts: frames.Counts{Read: 9, Paired: 9, MaxBuffered: 3},
		},
		{
			// The decoder drops the leading B pictures of an open group of
			// pictures: they get no frame, after 4 later frames were read.
			name:    "leading B pictures",
			output:  []int64{2, 3, 4, 5, 6, 7, 8},
			options: frames.Options{Lead: 4},
			asks:    []ask{{2, true}, {0, false}, {1, false}, {5, true}, {3, true}, {4, true}, {8, true}, {6, true}, {7, true}},
			counts:  frames.Counts{Read: 7, Paired: 7, Missing: 2, MaxBuffered: 4},
		},
		{
			// After a lost P picture, the I picture before it comes out after
			// the B pictures that follow it in decode order.
			name:   "out of order",
			output: []int64{1, 2, 0, 6, 4, 5},
			asks:   []ask{{0, true}, {1, true}, {2, true}, {6, true}, {4, true}, {5, true}},
			counts: frames.Counts{Read: 6, Paired: 6, MaxBuffered: 3},
		},
		{
			name:   "end of stream",
			output: []int64{0, 1},
			asks:   []ask{{1, true}, {0, true}, {3, false}, {2, false}},
			counts: frames.Counts{Read: 2, Paired: 2, Missing: 2, MaxBuffered: 2},
		},
		{
			name:   "unknown time stamps",
			output: []int64{-1, 0, -1, 1},
			asks:   []ask{{-1, false}, {0, true}, {1, true}},
			counts: frames.Counts{Read: 4, NoPTS: 2, Paired: 2, Missing: 1, MaxBuffered: 1},
		},
		{
			// Frames with the same time stamp go out in the order read.
			name:   "repeated time stamp",
			output: []int64{3, 3, 4},
			asks:   []ask{{3, true}, {3, true}, {3, false}, {4, true}},
			counts: frames.Counts{Read: 3, Paired: 3, Missing: 1, MaxBuffered: 1},
		},
		{
			// Frames that no picture asks for are dropped once a picture
			// presented more than Window after them asks.
			name:    "frames nobody asks for",
			output:  []int64{0, 1, 2, 3, 4, 5, 6},
			options: frames.Options{Window: 2 * period},
			asks:    []ask{{1, true}, {3, true}, {4, true}, {5, true}, {6, true}},
			counts:  frames.Counts{Read: 7, Paired: 5, Dropped: 2, MaxBuffered: 2},
		},
		{
			// The decoder outputs frames of pictures in front of the first
			// one asked for, more than the buffer holds: they are dropped
			// as they are read.
			name:    "frames before the first picture",
			output:  []int64{0, 1, 2, 3, 4, 5, 18, 19, 20, 21},
			options: frames.Options{Window: 2 * period, Capacity: 3, Lead: 1},
			asks:    []ask{{20, true}, {18, true}, {19, true}, {21, true}},
			counts:  frames.Counts{Read: 10, Paired: 4, Dropped: 6, MaxBuffered: 3},
		},
		{
			name:    "fewer frames ahead",
			output:  []int64{2, 3, 4, 5},
			options: frames.Options{Lead: 1},
			asks:    []ask{{0, false}, {1, false}, {2, true}, {3, true}},
			counts:  frames.Counts{Read: 2, Paired: 2, Missing: 2, MaxBuffered: 1},
		},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			p := frames.NewPairer(stream(t, tc.output...), tc.options)
			for _, a := range tc.asks {
				pts := int64(-1)
				if a.n >= 0 {
					pts = a.n * period
				}
				f, err := p.Frame(pts)
				assert.NoError(t, err)
				if !a.found {
					assert.Nil(t, f, "frame %d", a.n)
					continue
				}
				if assert.NotNil(t, f, "frame %d", a.n) {
					assert.Equal(t, byte(a.n), f.Y[0])
				}
			}
			assert.Equal(t, tc.counts, p.Counts())
		})
	}
}

func TestPairerWrap(t *testing.T) {
	t.Parallel()

	// The time stamps wrap at 33 bits: frames before the wrap are presented
	// before those after it.
	var b bytes.Buffer
	w := frames.NewWriter(&b)
	for _, pts := range []int64{1<<33 - 2*period, 1<<33 - period, period} {
		f := frame(4, 2, 0)
		f.Y[0] = byte(pts / period)
		assert.NoError(t, w.Write(pts, f))
	}
	p := frames.NewPairer(&b, frames.Options{Lead: 1})
	f, err := p.Frame(1<<33 - period)
	assert.NoError(t, err)
	assert.NotNil(t, f)
	// One frame after the wrap is later than 0, which has none.
	f, err = p.Frame(0)
	assert.NoError(t, err)
	assert.Nil(t, f)
	f, err = p.Frame(1<<33 - 2*period)
	assert.NoError(t, err)
	assert.NotNil(t, f)
}

func TestPairerErrors(t *testing.T) {
	t.Parallel()

	// No frame is presented after the one asked for, and the buffer fills
	// up.
	p := frames.NewPairer(stream(t, 0, 1, 2, 3, 4, 5), frames.Options{Lead: 2, Capacity: 3})
	_, err := p.Frame(6 * period)
	assert.ErrorIs(t, err, frames.ErrBuffer)
	// A Capacity that does not exceed Lead is raised to Lead+1, so that a
	// picture whose frame is missing does not fail.
	p = frames.NewPairer(stream(t, 2, 3, 4, 5, 6), frames.Options{Lead: 4, Capacity: 1})
	f, err := p.Frame(0)
	assert.NoError(t, err)
	assert.Nil(t, f)
	// An invalid stream.
	p = frames.NewPairer(bytes.NewReader([]byte("nothing")), frames.Options{})
	_, err = p.Frame(0)
	assert.ErrorIs(t, err, frames.ErrMagic)
	assert.ErrorIs(t, p.Drain(), frames.ErrMagic)
}

func TestPairerDrain(t *testing.T) {
	t.Parallel()

	p := frames.NewPairer(stream(t, 0, 1, 2, -1, 3, 4), frames.Options{})
	f, err := p.Frame(1 * period)
	assert.NoError(t, err)
	assert.NotNil(t, f)
	assert.NoError(t, p.Drain())
	assert.Equal(t, frames.Counts{Read: 6, NoPTS: 1, Paired: 1, Left: 4, MaxBuffered: 2}, p.Counts())
	// The stream has ended.
	f, err = p.Frame(4 * period)
	assert.NoError(t, err)
	assert.Nil(t, f)
	assert.NoError(t, p.Drain())
}

func TestPairerAllocations(t *testing.T) {
	// No t.Parallel: testing.AllocsPerRun needs a sequential test.
	var b bytes.Buffer
	w := frames.NewWriter(&b)
	f := frame(64, 32, 0)
	const count = 300
	// Display order of I/P pictures with two B pictures between them.
	for n := range int64(count) {
		assert.NoError(t, w.Write(n*period, f))
	}
	p := frames.NewPairer(&b, frames.Options{})
	decode := func(k int) (n int64) {
		// Decode order: 2 0 1 5 3 4 ...
		group, i := int64(k/3), k%3
		n = 3*group + 2
		if i > 0 {
			n = 3*group + int64(i) - 1
		}
		return
	}
	k := 0
	next := func() {
		got, err := p.Frame(decode(k) * period)
		assert.NoError(t, err)
		assert.NotNil(t, got)
		k++
	}
	for range 30 {
		next()
	}
	allocs := testing.AllocsPerRun(100, next)
	assert.Zero(t, allocs)
}

func TestCountsCheck(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name      string
		counts    frames.Counts
		minPaired float64
		fails     bool
	}{
		{name: "all paired", counts: frames.Counts{Read: 10, Paired: 10}, minPaired: frames.DefaultMinPaired},
		{name: "exactly the least fraction", counts: frames.Counts{Read: 10, Paired: 9, Missing: 1}, minPaired: frames.DefaultMinPaired},
		{name: "too few paired", counts: frames.Counts{Read: 10, Paired: 8, Missing: 2}, minPaired: frames.DefaultMinPaired, fails: true},
		{name: "time stamps that never match", counts: frames.Counts{Read: 10, Missing: 10, Dropped: 10}, minPaired: frames.DefaultMinPaired, fails: true},
		{name: "no frames read", counts: frames.Counts{Missing: 3}, minPaired: frames.DefaultMinPaired, fails: true},
		{name: "never asked", counts: frames.Counts{Read: 10, Left: 10}, minPaired: frames.DefaultMinPaired},
		{name: "check off", counts: frames.Counts{Read: 10, Missing: 10}},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			err := tc.counts.Check(tc.minPaired)
			if !tc.fails {
				assert.NoError(t, err)
				return
			}
			assert.ErrorIs(t, err, frames.ErrPairing)
		})
	}
}
