package pixel_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/internal/f16"
	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
)

// newFrame returns a frame of w by h luminance samples whose samples are
// given by functions of the position, with strides wider than the planes.
// The ID is 0.
func newFrame(w int, h int, luma func(x, y int) byte, cb func(x, y int) byte, cr func(x, y int) byte) (f *pixel.Frame) {
	f = &pixel.Frame{Width: w, Height: h, YStride: w + 3, CStride: w/2 + 5}
	f.Y = make([]byte, f.YStride*h)
	f.Cb = make([]byte, f.CStride*h/2)
	f.Cr = make([]byte, f.CStride*h/2)
	for y := range h {
		for x := range w {
			f.Y[y*f.YStride+x] = luma(x, y)
		}
	}
	for y := range h / 2 {
		for x := range w / 2 {
			f.Cb[y*f.CStride+x] = cb(x, y)
			f.Cr[y*f.CStride+x] = cr(x, y)
		}
	}
	return
}

// constant returns a function that is v everywhere.
func constant(v byte) (f func(x, y int) byte) {
	f = func(int, int) byte { return v }
	return
}

// split returns a function that is left for x < at and right else.
func split(at int, left byte, right byte) (f func(x, y int) byte) {
	f = func(x, _ int) byte {
		if x < at {
			return left
		}
		return right
	}
	return
}

// randomFrame returns a frame of random samples, smooth in places, so that
// all features vary.
func randomFrame(r *rand.Rand, w int, h int) (f *pixel.Frame) {
	noise := func(x, y int) byte {
		if (x/16+y/16)%3 == 0 {
			return byte(100 + x%7 + y%5)
		}
		return byte(r.IntN(256))
	}
	f = newFrame(w, h, noise, noise, noise)
	return
}

// raw computes the raw features of a picture.
func raw(t *testing.T, cur, a1, a2 *pixel.Frame, width int, height int, bands int) (x []float32, s []float32) {
	t.Helper()
	c := pixel.New(pixel.Options{Bands: bands, Raw: true})
	defer c.Close()
	x = make([]float32, pixel.Channels*width*height)
	s = make([]float32, pixel.Scalars)
	assert.NoError(t, c.Compute(cur, a1, a2, width, height, x, s))
	return
}

// channel returns channel c of x for n macroblocks.
func channel(x []float32, c int, n int) (v []float32) {
	v = x[c*n : (c+1)*n]
	return
}

func TestComputeHandValues(t *testing.T) {
	t.Parallel()

	// A picture of 2 by 2 macroblocks whose luminance steps from 100 to 140
	// at the vertical edge between the columns, and whose Cb steps from 50
	// to 60 there. A1 is 100 everywhere (Cb 50), A2 120 (Cb 52); Cr is 128
	// everywhere.
	cur := newFrame(32, 32, split(16, 100, 140), split(8, 50, 60), constant(128))
	a1 := newFrame(32, 32, constant(100), constant(50), constant(128))
	a2 := newFrame(32, 32, constant(120), constant(52), constant(128))
	x, s := raw(t, cur, a1, a2, 2, 2, 1)
	n := 4
	want := map[int][]float32{
		// The vertical edge: Bd 40, In and Out 0, so the step is 40 and the
		// relative step 40/2. The horizontal edges are flat.
		pixel.ChannelStep:    {40, 40, 40, 40},
		pixel.ChannelStepRel: {20, 20, 20, 20},
		// Cb steps by 10 and Cr by 0: their mean is 5.
		pixel.ChannelStepChroma: {5, 5, 5, 5},
		pixel.ChannelLogVar:     {0, 0, 0, 0},
		// The left macroblocks have one difference of 40 per line out of 16.
		pixel.ChannelGradX:        {2.5, 0, 2.5, 0},
		pixel.ChannelGradY:        {0, 0, 0, 0},
		pixel.ChannelDiffA1:       {0, 40, 0, 40},
		pixel.ChannelDiffA2:       {20, 20, 20, 20},
		pixel.ChannelDiffA1Chroma: {0, 5, 0, 5},
		pixel.ChannelAnchors:      {20, 20, 20, 20},
		// Cb differs by 2, Cr by 0.
		pixel.ChannelAnchorsChroma: {1, 1, 1, 1},
		pixel.ChannelComb:          {0, 0, 0, 0},
		pixel.ChannelCombRel:       {0, 0, 0, 0},
	}
	for c, values := range want {
		assert.Equal(t, values, channel(x, c, n), pixel.ChannelNames[c])
	}
	// Half of the samples move from bin 12 to bin 17 against A1; all of
	// them from bin 12 to bin 15 between the anchors.
	assert.Equal(t, []float32{20, 20, 1, 2}, s)
}

func TestComputeInterlaced(t *testing.T) {
	t.Parallel()

	// One macroblock whose even lines are 0 and odd lines 100: the lines of
	// one field are equal, the lines next to each other differ by 100.
	comb := func(_, y int) byte { return byte(100 * (y % 2)) }
	cur := newFrame(16, 16, comb, constant(0), constant(0))
	x, _ := raw(t, cur, cur, cur, 1, 1, 1)
	// The mean is 50, the mean square 5000.
	assert.Equal(t, float32(math.Log1p(2500)), x[pixel.ChannelLogVar])
	assert.Equal(t, float32(0), x[pixel.ChannelGradX])
	assert.Equal(t, float32(0), x[pixel.ChannelGradY])
	assert.Equal(t, float32(100), x[pixel.ChannelComb])
	assert.Equal(t, float32(50), x[pixel.ChannelCombRel])
	// A single macroblock has no edge.
	assert.Equal(t, float32(0), x[pixel.ChannelStep])
	assert.Equal(t, float32(0), x[pixel.ChannelStepRel])
}

func TestComputeHorizontalEdge(t *testing.T) {
	t.Parallel()

	// A column of 2 macroblocks: the top one 0, the bottom one 80 on its
	// visible lines, of which there are 16, 8 or 2.
	testcases := []struct {
		name     string
		lines    int
		step     float32
		rel      float32
		gy, comb float32
	}{
		// Bd is 80 for both fields, In and Out are 0.
		{name: "full", lines: 32, step: 80, rel: 40},
		{name: "1080-like last row", lines: 24, step: 80, rel: 40},
		// The lines below the edge are not visible: In counts 0.
		{name: "two lines", lines: 18, step: 80, rel: 40},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			luma := func(_, y int) byte {
				if y >= 16 {
					return 80
				}
				return 0
			}
			chroma := func(_, y int) byte {
				if y >= 8 {
					return 40
				}
				return 0
			}
			cur := newFrame(16, tc.lines, luma, chroma, chroma)
			x, _ := raw(t, cur, cur, cur, 1, 2, 1)
			assert.Equal(t, []float32{tc.step, tc.step}, channel(x, pixel.ChannelStep, 2))
			assert.Equal(t, []float32{tc.rel, tc.rel}, channel(x, pixel.ChannelStepRel, 2))
			assert.Equal(t, []float32{40, 40}, channel(x, pixel.ChannelStepChroma, 2))
			// The top macroblock sees the step in its last two lines of the
			// same field (2 of 16 lines), and in its last line next to the
			// edge (1 of 16).
			assert.Equal(t, float32(10), x[pixel.ChannelGradY*2])
			assert.Equal(t, float32(5-10), x[pixel.ChannelComb*2])
			// The bottom macroblock has no difference within it.
			assert.Equal(t, float32(0), x[pixel.ChannelGradY*2+1])
		})
	}
}

func TestComputeTransform(t *testing.T) {
	t.Parallel()

	cur := newFrame(32, 32, split(16, 100, 140), split(8, 50, 60), constant(128))
	a1 := newFrame(32, 32, constant(100), constant(50), constant(128))
	a2 := newFrame(32, 32, constant(120), constant(52), constant(128))
	rx, rs := raw(t, cur, a1, a2, 2, 2, 1)
	c := pixel.New(pixel.Options{})
	x := make([]float32, pixel.Channels*4)
	s := make([]float32, pixel.Scalars)
	assert.NoError(t, c.Compute(cur, a1, a2, 2, 2, x, s))
	for i, v := range rx {
		want := v
		if pixel.Transformed[i/4] {
			want = float32(math.Copysign(math.Log1p(math.Abs(float64(v))), float64(v)))
		}
		assert.Equal(t, f16.Round(want), x[i], "value %d", i)
	}
	for k, v := range rs {
		assert.Equal(t, f16.Round(float32(math.Log1p(float64(v)))), s[k])
	}
	// A negative step stays negative: the middle macroblock of 3 by 3 has
	// equal samples across its edges and differences next to them.
	ridge := func(x, y int) byte {
		if x%16 == 15 || x%16 == 0 || y%16 >= 14 || y%16 <= 1 {
			return 60
		}
		return 0
	}
	steps := newFrame(48, 48, ridge, constant(0), constant(0))
	x = make([]float32, pixel.Channels*9)
	assert.NoError(t, c.Compute(steps, steps, steps, 3, 3, x, s))
	rx, _ = raw(t, steps, steps, steps, 3, 3, 1)
	// The vertical edges: Bd 0, In and Out 60 on 12 of 16 lines.
	assert.Equal(t, float32(-45), rx[4])
	assert.Equal(t, f16.Round(-float32(math.Log1p(45))), x[4])
}

// reference computes the raw features naively from their definitions, one
// macroblock and one edge at a time.
func reference(cur, a1, a2 *pixel.Frame, width int, height int) (x []float32, s []float32) {
	n := width * height
	x = make([]float32, pixel.Channels*n)
	s = make([]float32, pixel.Scalars)
	type plane struct {
		data         []byte
		stride, w, h int
		size         int
	}
	at := func(p plane, x, y int) int32 { return int32(p.data[y*p.stride+x]) }
	planes := func(f *pixel.Frame) [3]plane {
		return [3]plane{
			{data: f.Y, stride: f.YStride, w: f.Width, h: f.Height, size: 16},
			{data: f.Cb, stride: f.CStride, w: f.Width / 2, h: f.Height / 2, size: 8},
			{data: f.Cr, stride: f.CStride, w: f.Width / 2, h: f.Height / 2, size: 8},
		}
	}
	pc, p1, p2 := planes(cur), planes(a1), planes(a2)
	abs := func(v int32) int32 { return max(v, -v) }
	// bm returns the mean of f over the entries of block (q, r) of p for
	// which ok holds.
	bm := func(p plane, q, r int, ok func(x, y int) bool, f func(x, y int) int32) float32 {
		var sum, count int32
		for y := r * p.size; y < min((r+1)*p.size, p.h); y++ {
			for x := q * p.size; x < (q+1)*p.size; x++ {
				if ok(x, y) {
					sum += f(x, y)
					count++
				}
			}
		}
		if count == 0 {
			return 0
		}
		return float32(sum) / float32(count)
	}
	all := func(int, int) bool { return true }
	// step returns the step and relative step of the vertical edge left of
	// block (q, r), or of the horizontal edge above it.
	step := func(p plane, q, r int, vertical bool) (float32, float32) {
		var bd, in, out float32
		if vertical {
			x0 := q * p.size
			var sb, si, so, count int32
			for y := r * p.size; y < min((r+1)*p.size, p.h); y++ {
				sb += abs(at(p, x0, y) - at(p, x0-1, y))
				si += abs(at(p, x0+1, y) - at(p, x0, y))
				so += abs(at(p, x0-1, y) - at(p, x0-2, y))
				count++
			}
			bd, in, out = float32(sb)/float32(count), float32(si)/float32(count), float32(so)/float32(count)
		} else {
			y0 := r * p.size
			term := func(ya, yb int) (float32, bool) {
				if ya >= p.h || yb >= p.h {
					return 0, false
				}
				var sum int32
				for x := q * p.size; x < (q+1)*p.size; x++ {
					sum += abs(at(p, x, ya) - at(p, x, yb))
				}
				return float32(sum), true
			}
			avg := func(d int) float32 {
				var sum float32
				var count int
				for k := range 2 {
					if v, ok := term(y0+d+k, y0+d-2+k); ok {
						sum += v
						count++
					}
				}
				if count == 0 {
					return 0
				}
				return sum / float32(count*p.size)
			}
			bd, in, out = avg(0), avg(2), avg(-2)
		}
		around := 0.5 * (in + out)
		return bd - around, bd / (around + 2)
	}
	hist := func(p plane) (h [32]float64) {
		for y := range p.h {
			for x := range p.w {
				h[at(p, x, y)>>3]++
			}
		}
		return
	}
	var sumA1, sumAA float64
	for r := range height {
		for q := range width {
			i := r*width + q
			var steps, chroma [4]float32
			var rel float32
			edges := [4][3]int{{q, r, 0}, {q, r + 1, 0}, {q, r, 1}, {q + 1, r, 1}}
			for k, e := range edges {
				if e[0] == 0 && e[2] == 1 || e[0] == width || e[1] == 0 && e[2] == 0 || e[1] == height {
					continue
				}
				var rl float32
				steps[k], rl = step(pc[0], e[0], e[1], e[2] == 1)
				rel = max(rel, rl)
				su, _ := step(pc[1], e[0], e[1], e[2] == 1)
				sv, _ := step(pc[2], e[0], e[1], e[2] == 1)
				chroma[k] = (su + sv) / 2
			}
			y := pc[0]
			value := func(x, yy int) int32 { return at(y, x, yy) }
			m1 := bm(y, q, r, all, value)
			m2 := bm(y, q, r, all, func(x, yy int) int32 { return value(x, yy) * value(x, yy) })
			gy := bm(y, q, r, func(_, yy int) bool { return yy+2 < y.h }, func(x, yy int) int32 { return abs(value(x, yy+2) - value(x, yy)) })
			in := bm(y, q, r, func(_, yy int) bool { return yy+1 < y.h }, func(x, yy int) int32 { return abs(value(x, yy+1) - value(x, yy)) })
			diff := func(a, b plane) func(x, yy int) int32 {
				return func(x, yy int) int32 { return abs(at(a, x, yy) - at(b, x, yy)) }
			}
			v := [pixel.Channels]float32{
				max(steps[0], steps[1], steps[2], steps[3]),
				rel,
				max(chroma[0], chroma[1], chroma[2], chroma[3]),
				float32(math.Log1p(float64(max(m2-float32(m1*m1), 0)))),
				bm(y, q, r, func(x, _ int) bool { return x+1 < y.w }, func(x, yy int) int32 { return abs(value(x+1, yy) - value(x, yy)) }),
				gy,
				bm(y, q, r, all, diff(pc[0], p1[0])),
				bm(y, q, r, all, diff(pc[0], p2[0])),
				0.5 * (bm(pc[1], q, r, all, diff(pc[1], p1[1])) + bm(pc[2], q, r, all, diff(pc[2], p1[2]))),
				bm(y, q, r, all, diff(p1[0], p2[0])),
				0.5 * (bm(pc[1], q, r, all, diff(p1[1], p2[1])) + bm(pc[2], q, r, all, diff(p1[2], p2[2]))),
				in - gy,
				in / (gy + 2),
			}
			for c := range v {
				x[c*n+i] = v[c]
			}
			sumA1 += float64(v[pixel.ChannelDiffA1])
			sumAA += float64(v[pixel.ChannelAnchors])
		}
	}
	l1 := func(a, b [32]float64) (d float64) {
		size := float64(cur.Width * cur.Height)
		for k := range a {
			d += math.Abs(a[k]/size - b[k]/size)
		}
		return
	}
	hc, h1, h2 := hist(pc[0]), hist(p1[0]), hist(p2[0])
	s[0], s[1] = float32(sumA1/float64(n)), float32(sumAA/float64(n))
	s[2], s[3] = float32(l1(hc, h1)), float32(l1(h1, h2))
	return
}

func TestComputeReference(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name          string
		width, height int
		lines         int
		bands         int
	}{
		{name: "full rows", width: 4, height: 3, lines: 48, bands: 1},
		{name: "8 lines in the last row", width: 5, height: 4, lines: 56, bands: 2},
		{name: "2 lines in the last row", width: 3, height: 3, lines: 34, bands: 3},
		{name: "6 lines in the last row", width: 2, height: 2, lines: 22, bands: 1},
		{name: "more bands than rows", width: 3, height: 2, lines: 32, bands: 8},
		{name: "one column", width: 1, height: 3, lines: 40, bands: 2},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			r := rand.New(rand.NewPCG(uint64(tc.lines), uint64(tc.width)))
			w := 16 * tc.width
			cur, a1, a2 := randomFrame(r, w, tc.lines), randomFrame(r, w, tc.lines), randomFrame(r, w, tc.lines)
			x, s := raw(t, cur, a1, a2, tc.width, tc.height, tc.bands)
			wx, ws := reference(cur, a1, a2, tc.width, tc.height)
			assert.InDeltaSlice(t, wx, x, 1e-4)
			assert.InDeltaSlice(t, ws, s, 1e-6)
			for i, v := range x {
				// The arithmetic follows the reference operation by
				// operation, so the values are equal but for the order of
				// a few float32 operations.
				assert.InDelta(t, wx[i], v, 1e-5*max(1, math.Abs(float64(v))), "channel %s, macroblock %d", pixel.ChannelNames[i/(tc.width*tc.height)], i%(tc.width*tc.height))
			}
		})
	}
}

func TestComputeBands(t *testing.T) {
	t.Parallel()

	r := rand.New(rand.NewPCG(1, 2))
	cur, a1, a2 := randomFrame(r, 64, 120), randomFrame(r, 64, 120), randomFrame(r, 64, 120)
	x1, s1 := raw(t, cur, a1, a2, 4, 8, 1)
	for _, bands := range []int{0, 2, 3, 8, 20} {
		c := pixel.New(pixel.Options{Bands: bands})
		x := make([]float32, len(x1))
		s := make([]float32, len(s1))
		assert.NoError(t, c.Compute(cur, a1, a2, 4, 8, x, s))
		c.Close()
		c.Close()
		// After Close it runs on the calling goroutine.
		y := make([]float32, len(x1))
		assert.NoError(t, c.Compute(cur, a1, a2, 4, 8, y, s))
		assert.Equal(t, x, y)
		rx, rs := raw(t, cur, a1, a2, 4, 8, bands)
		assert.Equal(t, x1, rx, "bands %d", bands)
		assert.Equal(t, s1, rs)
	}
}

func TestComputeCache(t *testing.T) {
	t.Parallel()

	r := rand.New(rand.NewPCG(3, 4))
	frames := make([]*pixel.Frame, 4)
	for k := range frames {
		frames[k] = &pixel.Frame{}
		assert.True(t, frames[k].CopyFrom(randomFrame(r, 32, 32)))
	}
	cur := randomFrame(r, 32, 32)
	c := pixel.New(pixel.Options{Raw: true})
	compute := func(cur, a1, a2 *pixel.Frame) (x []float32, s []float32) {
		x = make([]float32, pixel.Channels*4)
		s = make([]float32, pixel.Scalars)
		assert.NoError(t, c.Compute(cur, a1, a2, 2, 2, x, s))
		return
	}
	check := func(cur, a1, a2 *pixel.Frame) {
		x, s := compute(cur, a1, a2)
		wx, ws := reference(cur, a1, a2, 2, 2)
		assert.InDeltaSlice(t, wx, x, 1e-4)
		assert.InDeltaSlice(t, ws, s, 1e-6)
	}
	// The anchors move on one at a time, as a tracker moves them, and
	// change places; the frame of the caller has no ID.
	check(cur, frames[0], frames[1])
	check(cur, frames[0], frames[1])
	check(cur, frames[2], frames[0])
	check(frames[3], frames[2], frames[0])
	check(cur, frames[1], frames[0])
	check(cur, frames[1], frames[1])
	check(cur, cur, frames[1])
	check(cur, frames[3], cur)
	// What depends only on the anchors is cached by their IDs: a change of
	// their content without a new ID goes unnoticed.
	x0, s0 := compute(cur, frames[2], frames[3])
	frames[3].Y[0] ^= 0xFF
	frames[3].Cb[0] ^= 0xFF
	x1, s1 := compute(cur, frames[2], frames[3])
	assert.Equal(t, channel(x0, pixel.ChannelAnchors, 4), channel(x1, pixel.ChannelAnchors, 4))
	assert.Equal(t, channel(x0, pixel.ChannelAnchorsChroma, 4), channel(x1, pixel.ChannelAnchorsChroma, 4))
	assert.Equal(t, s0[pixel.ScalarHistAnchors], s1[pixel.ScalarHistAnchors])
	assert.NotEqual(t, channel(x0, pixel.ChannelDiffA2, 4), channel(x1, pixel.ChannelDiffA2, 4))
	// A grid of another size starts afresh.
	big := []*pixel.Frame{{}, {}}
	for _, f := range big {
		f.CopyFrom(randomFrame(r, 32, 48))
	}
	x := make([]float32, pixel.Channels*6)
	assert.NoError(t, c.Compute(randomFrame(r, 32, 48), big[0], big[1], 2, 3, x, make([]float32, pixel.Scalars)))
	check(cur, frames[2], frames[3])
}

func TestComputeErrors(t *testing.T) {
	t.Parallel()

	ok := newFrame(32, 32, constant(1), constant(2), constant(3))
	short := newFrame(32, 24, constant(1), constant(2), constant(3))
	n := pixel.Channels * 4
	testcases := []struct {
		name          string
		cur, a1, a2   *pixel.Frame
		width, height int
		x, s          int
		want          error
	}{
		{name: "fine", cur: ok, a1: ok, a2: ok, width: 2, height: 2, x: n, s: pixel.Scalars},
		{name: "no frame", cur: ok, a1: nil, a2: ok, width: 2, height: 2, x: n, s: pixel.Scalars, want: pixel.ErrFrame},
		{name: "other width", cur: ok, a1: ok, a2: ok, width: 3, height: 2, x: pixel.Channels * 6, s: pixel.Scalars, want: pixel.ErrFrame},
		{name: "other heights", cur: ok, a1: short, a2: ok, width: 2, height: 2, x: n, s: pixel.Scalars, want: pixel.ErrFrame},
		{name: "channels", cur: ok, a1: ok, a2: ok, width: 2, height: 2, x: n - 1, s: pixel.Scalars, want: pixel.ErrSize},
		{name: "scalars", cur: ok, a1: ok, a2: ok, width: 2, height: 2, x: n, s: 3, want: pixel.ErrSize},
		{name: "empty grid", cur: ok, a1: ok, a2: ok, width: 0, height: 2, x: 0, s: pixel.Scalars, want: pixel.ErrSize},
		{name: "huge grid", cur: ok, a1: ok, a2: ok, width: 1 << 20, height: 1 << 20, x: 0, s: pixel.Scalars, want: pixel.ErrSize},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			c := pixel.New(pixel.Options{})
			x := make([]float32, tc.x)
			s := make([]float32, tc.s)
			err := c.Compute(tc.cur, tc.a1, tc.a2, tc.width, tc.height, x, s)
			if tc.want == nil {
				assert.NoError(t, err)
				return
			}
			assert.ErrorIs(t, err, tc.want)
			assert.Equal(t, make([]float32, tc.x), x)
		})
	}
}

func TestComputeAllocations(t *testing.T) {
	// No t.Parallel: testing.AllocsPerRun needs a sequential test.

	r := rand.New(rand.NewPCG(5, 6))
	anchors := []*pixel.Frame{{}, {}, {}}
	for _, f := range anchors {
		f.CopyFrom(randomFrame(r, 64, 64))
	}
	cur := randomFrame(r, 64, 64)
	for _, bands := range []int{1, 3} {
		c := pixel.New(pixel.Options{Bands: bands})
		x := make([]float32, pixel.Channels*16)
		s := make([]float32, pixel.Scalars)
		k := 0
		allocs := testing.AllocsPerRun(20, func() {
			// The anchors move on as at every anchor of a stream.
			k++
			assert.NoError(t, c.Compute(cur, anchors[k%3], anchors[(k+1)%3], 4, 4, x, s))
		})
		assert.Zero(t, allocs, "bands %d", bands)
		c.Close()
	}
}

func TestNames(t *testing.T) {
	t.Parallel()

	assert.Equal(t, "b_max", pixel.ChannelNames[pixel.ChannelStep])
	assert.Equal(t, "comb_rel", pixel.ChannelNames[pixel.ChannelCombRel])
	assert.Equal(t, "g_hist_aa", pixel.ScalarNames[pixel.ScalarHistAnchors])
	assert.False(t, pixel.Transformed[pixel.ChannelLogVar])
}
