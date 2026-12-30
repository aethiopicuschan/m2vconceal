// Package pixel computes the per-macroblock and per-picture features of the
// decoded frames that model B takes besides the features of model A: how
// strong the steps at the macroblock edges are, the texture inside each
// macroblock, how much the picture differs from the two reference pictures
// (anchors) before it, and how much those differ from each other.
//
// The features are computed only here, in Go, both by the Estimator and by
// the training tools (training/cmd/m2vcdata writes them to pix.npz), so that
// training and inference see the same values by construction.
//
// # Frames and anchors
//
// A Frame is a decoded 8-bit 4:2:0 frame with both fields interleaved, as
// FFmpeg outputs it. Compute takes the frame of the current picture and the
// frames of its anchors A1 and A2: A1 is the last I or P picture before the
// picture in decode order and A2 the one before A1. For a B picture A1 is
// its backward and A2 its forward reference picture; for a P picture A1 is
// its forward reference picture; for an I picture A1 is the previous
// anchor. These are the two reference pictures that internal/state holds
// before the picture is stepped (Tracker.Frames).
//
// The size of a frame must match the macroblock grid of the picture
// (Frame.Fits). Only its visible lines are used: the last macroblock row of
// a 1080-line picture has 8 luminance and 4 chrominance lines.
//
// # Definitions
//
// bm16(X) is the mean of X over the entries whose (top-left) sample lies in
// the macroblock and in the picture, bm8 the same over the 8x8 chrominance
// block of the macroblock; the mean of no entries is 0. Y, U and V are the
// planes of the current frame and Y1, U1, V1, Y2, U2, V2 those of A1 and A2.
//
// The step of an edge between two macroblocks compares the difference
// across it with the differences next to it. For a vertical edge at x0 =
// 16q: Bd = |Y[y,x0]-Y[y,x0-1]|, In = |Y[y,x0+1]-Y[y,x0]| and Out =
// |Y[y,x0-1]-Y[y,x0-2]|, each averaged over the visible lines of the
// macroblock row. For a horizontal edge at y0 = 16r the lines compared are
// of the same field (2 apart): Bd = mean over p = 0, 1 of
// |Y[y0+p]-Y[y0-2+p]|, In of |Y[y0+2+p]-Y[y0+p]| and Out of
// |Y[y0-2+p]-Y[y0-4+p]|, averaged over the 16 columns. A term whose lines
// are not all visible is left out of the mean over p (in a 1080-line
// picture every term is visible); with no term left the mean is 0. The step
// is Bd-(In+Out)/2 and the relative step Bd/((In+Out)/2+2). The chrominance
// planes have the same edges with 8 instead of 16.
//
// Channel order, see the Channel constants:
//
//	b_max     greatest step over the 4 edges of the macroblock; an edge on the border of the picture counts 0
//	b_rel     greatest relative step over the edges, at least 0
//	bc_max    b_max of the chrominance planes, the steps of U and V averaged per edge
//	v_logvar  log1p(bm16(Y²) - bm16(Y)²), the variance of Y at least 0
//	v_gx      bm16(|Y[y,x+1]-Y[y,x]|)
//	v_gy      bm16(|Y[y+2,x]-Y[y,x]|), the same field
//	c_dA1     bm16(|Y-Y1|)
//	c_dA2     bm16(|Y-Y2|)
//	c_dA1c    (bm8(|U-U1|) + bm8(|V-V1|))/2
//	aa        bm16(|Y1-Y2|)
//	aa_c      (bm8(|U1-U2|) + bm8(|V1-V2|))/2
//	comb      bm16(|Y[y+1,x]-Y[y,x]|) - v_gy
//	comb_rel  bm16(|Y[y+1,x]-Y[y,x]|) / (v_gy+2)
//
// Scalars: g_dA1 and g_aa are the means of c_dA1 and aa over all
// macroblocks; g_hist is the L1 distance between the 32-bin histograms of
// Y>>3 of the current frame and of A1, each divided by the number of
// samples, and g_hist_aa the same for A1 and A2.
//
// The arithmetic follows the reference implementation of the probe
// (NumPy, float32) operation by operation, so that the values agree with it
// up to float32 rounding: sums of samples are exact integers, a mean is the
// float32 quotient of the sum and the count, and the arithmetic after it is
// in float32. The means of the scalars are computed in float64.
//
// # Output
//
// Every value except v_logvar, which is a logarithm already, is passed
// through the signed log1p, sign(x)*log1p(|x|) (Transformed tells which),
// and then every value is rounded to half precision (internal/f16), as the
// training data stores it, so that storage and inference see the same
// inputs. Options.Raw leaves both out, for checks against the reference.
//
// aa, aa_c and the histograms of the anchors depend only on A1 and A2. A
// Computer caches them by the IDs of the frames (Frame.ID), so that they are
// computed once per new anchor when the frames are copies made by
// Frame.CopyFrom, as those of internal/state are.
package pixel

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/aethiopicuschan/m2vconceal/internal/f16"
)

// Schema is the version of the pixel features. It changes whenever a
// definition or the order changes.
const Schema = 1

const (
	// Channels is the number of per-macroblock channels.
	Channels = 13
	// Scalars is the number of per-picture scalars.
	Scalars = 4
)

// The per-macroblock channels, in the order of the output. See the package
// documentation for their definitions.
const (
	// ChannelStep is b_max.
	ChannelStep = iota
	// ChannelStepRel is b_rel.
	ChannelStepRel
	// ChannelStepChroma is bc_max.
	ChannelStepChroma
	// ChannelLogVar is v_logvar.
	ChannelLogVar
	// ChannelGradX is v_gx.
	ChannelGradX
	// ChannelGradY is v_gy.
	ChannelGradY
	// ChannelDiffA1 is c_dA1.
	ChannelDiffA1
	// ChannelDiffA2 is c_dA2.
	ChannelDiffA2
	// ChannelDiffA1Chroma is c_dA1c.
	ChannelDiffA1Chroma
	// ChannelAnchors is aa.
	ChannelAnchors
	// ChannelAnchorsChroma is aa_c.
	ChannelAnchorsChroma
	// ChannelComb is comb.
	ChannelComb
	// ChannelCombRel is comb_rel.
	ChannelCombRel
)

// The per-picture scalars, in the order of the output.
const (
	// ScalarDiffA1 is g_dA1.
	ScalarDiffA1 = iota
	// ScalarAnchors is g_aa.
	ScalarAnchors
	// ScalarHist is g_hist.
	ScalarHist
	// ScalarHistAnchors is g_hist_aa.
	ScalarHistAnchors
)

// ChannelNames are the names of the channels, as the training tools name
// them.
var ChannelNames = [Channels]string{
	"b_max", "b_rel", "bc_max", "v_logvar", "v_gx", "v_gy",
	"c_dA1", "c_dA2", "c_dA1c", "aa", "aa_c", "comb", "comb_rel",
}

// ScalarNames are the names of the scalars, as the training tools name
// them.
var ScalarNames = [Scalars]string{"g_dA1", "g_aa", "g_hist", "g_hist_aa"}

// Transformed tells by channel whether the output is the signed log1p of
// the value. Every channel but v_logvar is; every scalar is.
var Transformed = [Channels]bool{
	true, true, true, false, true, true,
	true, true, true, true, true, true, true,
}

var (
	// ErrFrame reports a frame that is missing or does not fit the grid.
	ErrFrame = errors.New("pixel: missing frame or frame of the wrong size")
	// ErrSize reports buffers or a grid of the wrong size.
	ErrSize = errors.New("pixel: buffer of the wrong size")
)

// Options configures a Computer.
type Options struct {
	// Bands is the number of row bands that Compute splits a picture into
	// and computes in parallel, at least 1. With more than 1, the Computer
	// runs Bands-1 worker goroutines until Close. The results do not
	// depend on it.
	Bands int
	// Raw leaves out the signed log1p and the rounding to half precision,
	// for checks against the reference implementation.
	Raw bool
}

// Computer computes the pixel features of pictures. It keeps its buffers
// and the features of the last pair of anchors between calls, so that
// Compute does not allocate once the grid stops growing. It is not safe for
// concurrent use.
type Computer struct {
	// engine holds the buffers and the state of a call.
	engine *engine
	// pool runs the bands other than the first; nil with one band.
	pool *pool
	// cleanup stops the pool when the Computer becomes unreachable.
	cleanup runtime.Cleanup
}

// pool is a set of worker goroutines, one per band after the first.
type pool struct {
	// jobs sends each worker the phase of its band to compute.
	jobs []chan phase
	// done receives one value per finished band of a worker.
	done chan struct{}
	// once guards stopping the workers.
	once sync.Once
	// exited counts the workers that have not returned yet.
	exited sync.WaitGroup
}

// phase is a step of the computation of a band. The bands of a picture
// compute their sums, then, once all are done, their values, since the
// values of a macroblock depend on the sums of the edge below it, which
// belong to the next row.
type phase int

const (
	// phaseSums adds up the samples of the rows of the band.
	phaseSums phase = iota
	// phaseValues computes the values of the rows of the band.
	phaseValues
)

// sums holds the integer sums of a macroblock over the current frame.
type sums struct {
	// y and y2 are the sums of Y and Y².
	y, y2 int32
	// d1 and d2 are the sums of |Y-Y1| and |Y-Y2|.
	d1, d2 int32
	// gx, gy and in are the sums of the horizontal, same-field vertical and
	// next-line vertical differences.
	gx, gy, in int32
	// u1 and v1 are the sums of |U-U1| and |V-V1|.
	u1, v1 int32
}

// anchorSums holds the sums of a macroblock over the difference of the
// anchors: |Y1-Y2|, |U1-U2| and |V1-V2|.
type anchorSums struct {
	// y, u and v are the sums of the planes.
	y, u, v int32
}

// edgeSums holds the sums of the three differences of an edge over its
// lines or columns.
type edgeSums struct {
	// border, in and out are the sums of Bd, In and Out.
	border, in, out int32
	// nb, ni and no are the numbers of terms averaged per line or column:
	// 1 for a vertical edge, up to 2 for a horizontal one.
	nb, ni, no int32
}

// edge is the step and the relative step of an edge.
type edge struct {
	// step is Bd-(In+Out)/2 and rel is Bd/((In+Out)/2+2).
	step, rel float32
}

// histogram counts the samples of a plane by their value >> 3.
type histogram [32]int64

// cachedHistogram is the histogram of a frame by its ID.
type cachedHistogram struct {
	// id is the ID of the frame, 0 if the entry is empty.
	id uint64
	// h is its histogram of Y>>3.
	h histogram
}

// engine is the part of a Computer that the workers use. It never refers
// to the Computer, so that an unreachable Computer can stop its workers.
type engine struct {
	// raw is Options.Raw.
	raw bool
	// bands is the number of bands of the current call.
	bands int
	// width and height are the size of the grid in macroblocks, n their
	// product.
	width, height, n int
	// cur, a1 and a2 are the frames of the current call.
	cur, a1, a2 *Frame
	// sums holds the sums of every macroblock of the current frame.
	sums []sums
	// anchors holds the sums of every macroblock of |A1-A2|; anchorKey
	// holds the IDs of A1 and A2 they belong to, with zeros if they are not
	// cached; anchorSize is the grid they were computed for.
	anchors    []anchorSums
	anchorKey  [2]uint64
	anchorSize [2]int
	// needAnchors reports that the current call computes anchors.
	needAnchors bool
	// vertical and horizontal hold the sums of the left and the top edge of
	// every macroblock, for Y, U and V; the edges on the border are unused.
	vertical, horizontal [3][]edgeSums
	// histograms holds the histograms of the current frame, A1 and A2
	// computed by each band; need tells which of A1 and A2 the current call
	// computes.
	histograms [][3]histogram
	need       [2]bool
	// cache holds the histograms of the last two anchors.
	cache [2]cachedHistogram
	// x is the output of the current call; rowSums holds the sums of c_dA1
	// and aa over each macroblock row, which finish adds up in the order of
	// the rows, so that the scalars do not depend on the bands.
	x       []float32
	rowSums [][2]float64
}

// New returns a Computer with the given options.
func New(o Options) (c *Computer) {
	bands := max(o.Bands, 1)
	e := &engine{raw: o.Raw, histograms: make([][3]histogram, bands)}
	c = &Computer{engine: e}
	if bands > 1 {
		p := &pool{done: make(chan struct{}, bands-1)}
		for band := 1; band < bands; band++ {
			jobs := make(chan phase)
			p.jobs = append(p.jobs, jobs)
			p.exited.Go(func() {
				e.work(jobs, p.done, band)
			})
		}
		c.pool = p
		c.cleanup = runtime.AddCleanup(c, (*pool).stop, p)
	}
	return
}

// stop ends the workers.
func (p *pool) stop() {
	p.once.Do(func() {
		for _, jobs := range p.jobs {
			close(jobs)
		}
	})
}

// work computes the phase of band that jobs sends, until jobs is closed.
func (e *engine) work(jobs chan phase, done chan struct{}, band int) {
	for ph := range jobs {
		e.band(band, ph)
		done <- struct{}{}
	}
}

// Close stops the worker goroutines and waits until they have returned. The
// Computer stays usable and runs on the calling goroutine only.
func (c *Computer) Close() {
	if c.pool != nil {
		c.cleanup.Stop()
		c.pool.stop()
		c.pool.exited.Wait()
		c.pool = nil
	}
}

// Compute computes the features of a picture of width by height
// macroblocks from its frame cur and the frames a1 and a2 of its anchors
// A1 and A2 (see the package documentation). It writes the channels to x,
// channel by channel and row by row within a channel
// (x[(c*height+row)*width+column]), and the scalars to s. x must hold
// Channels*width*height values and s Scalars values; every value is
// written.
//
// It returns an error that wraps ErrSize if a buffer or the grid has the
// wrong size, and one that wraps ErrFrame if the frames are not Ready: a
// frame is nil or does not fit the grid (Frame.Fits), or the three differ
// in size. x and s are unchanged then. It never retains the frames.
func (c *Computer) Compute(cur *Frame, a1 *Frame, a2 *Frame, width int, height int, x []float32, s []float32) (err error) {
	if err = check(cur, a1, a2, width, height, len(x), len(s)); err != nil {
		return
	}
	e := c.engine
	e.prepare(cur, a1, a2, width, height)
	e.x = x
	bands := 1
	if c.pool != nil {
		bands = min(len(c.pool.jobs)+1, height)
	}
	e.bands = bands
	for _, ph := range [...]phase{phaseSums, phaseValues} {
		if ph == phaseValues {
			e.mergeHistograms()
		}
		for band := 1; band < bands; band++ {
			c.pool.jobs[band-1] <- ph
		}
		e.band(0, ph)
		for range bands - 1 {
			<-c.pool.done
		}
	}
	e.finish(s)
	e.cur, e.a1, e.a2, e.x = nil, nil, nil, nil
	return
}

// check returns an error if the frames or the buffers do not fit the grid.
func check(cur *Frame, a1 *Frame, a2 *Frame, width int, height int, xLen int, sLen int) (err error) {
	switch {
	case width < 1 || height < 1 || width > math.MaxInt32/16/height/16:
		err = errors.Join(ErrSize, fmt.Errorf("grid of %dx%d macroblocks", width, height))
	case xLen != Channels*width*height || sLen != Scalars:
		err = errors.Join(ErrSize, fmt.Errorf("%d channel values and %d scalars for %dx%d macroblocks", xLen, sLen, width, height))
	case !Ready(cur, a1, a2, width, height):
		err = errors.Join(ErrFrame, fmt.Errorf("frames that do not fit a grid of %dx%d macroblocks or each other", width, height))
	}
	return
}

// prepare sets up the buffers and the caches for a call.
func (e *engine) prepare(cur *Frame, a1 *Frame, a2 *Frame, width int, height int) {
	e.cur, e.a1, e.a2 = cur, a1, a2
	e.width, e.height, e.n = width, height, width*height
	e.sums = grow(e.sums, e.n)
	e.rowSums = grow(e.rowSums, height)
	for p := range e.vertical {
		e.vertical[p] = grow(e.vertical[p], e.n)
		e.horizontal[p] = grow(e.horizontal[p], e.n)
	}
	size := [2]int{width, height}
	key := [2]uint64{a1.ID, a2.ID}
	e.needAnchors = key[0] == 0 || key[1] == 0 || key != e.anchorKey || size != e.anchorSize
	if e.needAnchors {
		e.anchors = grow(e.anchors, e.n)
		e.anchorKey, e.anchorSize = [2]uint64{}, size
	}
	for k, f := range [2]*Frame{a1, a2} {
		e.need[k] = e.lookup(f.ID) < 0
	}
}

// lookup returns the index of the cached histogram of the frame with the
// given ID, or -1.
func (e *engine) lookup(id uint64) (index int) {
	index = -1
	for k := range e.cache {
		if id != 0 && e.cache[k].id == id {
			index = k
		}
	}
	return
}

// grow returns s with length n, reallocated if its capacity is smaller.
func grow[T any](s []T, n int) (out []T) {
	if cap(s) < n {
		s = make([]T, n)
	}
	out = s[:n]
	return
}

// band computes a phase of the macroblock rows of band b.
func (e *engine) band(b int, ph phase) {
	r0, r1 := b*e.height/e.bands, (b+1)*e.height/e.bands
	if ph == phaseValues {
		for r := r0; r < r1; r++ {
			e.valueRow(r)
		}
		return
	}
	e.histograms[b] = [3]histogram{}
	for r := r0; r < r1; r++ {
		e.luma(r, &e.histograms[b])
		e.chroma(r)
		for p := range e.horizontal {
			e.edgeRow(p, r)
		}
	}
}

// absDiff returns |a-b|.
func absDiff(a int32, b int32) (d int32) {
	d = a - b
	m := d >> 31
	d = d ^ m - m
	return
}

// row returns line y of a plane of the given width and stride.
func row(plane []byte, stride int, width int, y int) (r []byte) {
	r = plane[y*stride : y*stride+width]
	return
}

// luma adds up the luminance of macroblock row r: the sums of the
// macroblocks, the vertical edges and the histograms h.
func (e *engine) luma(r int, h *[3]histogram) {
	cur, a1, a2 := e.cur, e.a1, e.a2
	w, lines := cur.Width, cur.Height
	sums := e.sums[r*e.width : (r+1)*e.width]
	clear(sums)
	var anchors []anchorSums
	if e.needAnchors {
		anchors = e.anchors[r*e.width : (r+1)*e.width]
		clear(anchors)
	}
	vertical := e.vertical[0][r*e.width : (r+1)*e.width]
	clear(vertical)
	for y := 16 * r; y < min(16*r+16, lines); y++ {
		c := row(cur.Y, cur.YStride, w, y)
		p1 := row(a1.Y, a1.YStride, w, y)
		p2 := row(a2.Y, a2.YStride, w, y)
		var next, second []byte
		if y+1 < lines {
			next = row(cur.Y, cur.YStride, w, y+1)
		}
		if y+2 < lines {
			second = row(cur.Y, cur.YStride, w, y+2)
		}
		for q := range sums {
			x := 16 * q
			cs, s1, s2 := c[x:x+16], p1[x:x+16], p2[x:x+16]
			s := &sums[q]
			var sy, sy2, d1, d2, gx int32
			for i := range 16 {
				v := int32(cs[i])
				sy += v
				sy2 += v * v
				d1 += absDiff(v, int32(s1[i]))
				d2 += absDiff(v, int32(s2[i]))
				h[0][cs[i]>>3]++
			}
			for i := range 15 {
				gx += absDiff(int32(cs[i+1]), int32(cs[i]))
			}
			if x+16 < w {
				gx += absDiff(int32(c[x+16]), int32(c[x+15]))
			}
			s.y += sy
			s.y2 += sy2
			s.d1 += d1
			s.d2 += d2
			s.gx += gx
			if next != nil {
				s.in += sumAbsDiff(next[x:x+16], cs)
			}
			if second != nil {
				s.gy += sumAbsDiff(second[x:x+16], cs)
			}
			if anchors != nil {
				anchors[q].y += sumAbsDiff(s1, s2)
			}
		}
		e.histogram(h, p1, p2)
		verticalRow(c, 16, vertical)
	}
}

// histogram adds the lines p1 of A1 and p2 of A2 to their histograms if the
// current call computes them.
func (e *engine) histogram(h *[3]histogram, p1 []byte, p2 []byte) {
	for k, line := range [2][]byte{p1, p2} {
		if e.need[k] {
			for _, v := range line {
				h[1+k][v>>3]++
			}
		}
	}
}

// sumAbsDiff returns the sum of |a[i]-b[i]| over the 8 or 16 samples of b.
func sumAbsDiff(a []byte, b []byte) (sum int32) {
	a = a[:len(b)]
	for i := range b {
		sum += absDiff(int32(a[i]), int32(b[i]))
	}
	return
}

// verticalRow adds the differences of the vertical edges of a line of a
// plane with blocks of size samples to the sums of the left edges of the
// macroblocks of its row.
func verticalRow(c []byte, size int, sums []edgeSums) {
	for q := 1; q < len(sums); q++ {
		x := size * q
		s := &sums[q]
		s.border += absDiff(int32(c[x]), int32(c[x-1]))
		s.in += absDiff(int32(c[x+1]), int32(c[x]))
		s.out += absDiff(int32(c[x-1]), int32(c[x-2]))
		s.nb, s.ni, s.no = 1, 1, 1
	}
}

// chroma adds up the chrominance of macroblock row r: the sums of the
// macroblocks and the vertical edges.
func (e *engine) chroma(r int) {
	cur, a1, a2 := e.cur, e.a1, e.a2
	w, lines := cur.Width/2, cur.Height/2
	sums := e.sums[r*e.width : (r+1)*e.width]
	var anchors []anchorSums
	if e.needAnchors {
		anchors = e.anchors[r*e.width : (r+1)*e.width]
	}
	vu := e.vertical[1][r*e.width : (r+1)*e.width]
	vv := e.vertical[2][r*e.width : (r+1)*e.width]
	clear(vu)
	clear(vv)
	for y := 8 * r; y < min(8*r+8, lines); y++ {
		u := row(cur.Cb, cur.CStride, w, y)
		v := row(cur.Cr, cur.CStride, w, y)
		u1 := row(a1.Cb, a1.CStride, w, y)
		v1 := row(a1.Cr, a1.CStride, w, y)
		for q := range sums {
			x := 8 * q
			sums[q].u1 += sumAbsDiff(u1[x:x+8], u[x:x+8])
			sums[q].v1 += sumAbsDiff(v1[x:x+8], v[x:x+8])
		}
		if anchors != nil {
			u2 := row(a2.Cb, a2.CStride, w, y)
			v2 := row(a2.Cr, a2.CStride, w, y)
			for q := range anchors {
				x := 8 * q
				anchors[q].u += sumAbsDiff(u2[x:x+8], u1[x:x+8])
				anchors[q].v += sumAbsDiff(v2[x:x+8], v1[x:x+8])
			}
		}
		verticalRow(u, 8, vu)
		verticalRow(v, 8, vv)
	}
}

// edgeRow adds up the horizontal edges at the top of macroblock row r of
// plane p (0 Y, 1 U, 2 V). Row 0 has none.
func (e *engine) edgeRow(p int, r int) {
	sums := e.horizontal[p][r*e.width : (r+1)*e.width]
	clear(sums)
	if r == 0 {
		return
	}
	f := e.cur
	plane, stride, w, lines, size := f.Y, f.YStride, f.Width, f.Height, 16
	switch p {
	case 1:
		plane, stride, w, lines, size = f.Cb, f.CStride, f.Width/2, f.Height/2, 8
	case 2:
		plane, stride, w, lines, size = f.Cr, f.CStride, f.Width/2, f.Height/2, 8
	}
	line := func(y int) (l []byte) {
		if y < lines {
			l = row(plane, stride, w, y)
		}
		return
	}
	y0 := size * r
	for k := range 2 {
		// The lines above the edge are always visible, since r >= 1 and
		// size >= 8.
		above2, above, at, below := line(y0-4+k), line(y0-2+k), line(y0+k), line(y0+2+k)
		for q := range sums {
			x := size * q
			s := &sums[q]
			s.out += sumAbsDiff(above2[x:x+size], above[x:x+size])
			s.no++
			if at == nil {
				continue
			}
			s.border += sumAbsDiff(above[x:x+size], at[x:x+size])
			s.nb++
			if below != nil {
				s.in += sumAbsDiff(at[x:x+size], below[x:x+size])
				s.ni++
			}
		}
	}
	for q := range sums {
		// The sums cover size columns per term.
		s := &sums[q]
		s.nb, s.ni, s.no = s.nb*int32(size), s.ni*int32(size), s.no*int32(size)
	}
}

// mean returns sum/count in float32, or 0 if count is 0, as the reference
// divides by max(count, 1).
func mean(sum int32, count int) (m float32) {
	if count > 0 {
		m = float32(sum) / float32(count)
	}
	return
}

// step returns the step of an edge from its sums, with rows lines for a
// vertical edge (whose counts are 1 per line) or the counts of the sums for
// a horizontal one.
func (s edgeSums) step(rows int) (e edge) {
	border := mean(s.border, int(s.nb)*rows)
	in := mean(s.in, int(s.ni)*rows)
	out := mean(s.out, int(s.no)*rows)
	around := float32(0.5) * (in + out)
	e.step = border - around
	e.rel = border / (around + 2)
	return
}

// edges returns the steps of the four edges of macroblock (q, r) of plane p
// in the order top, bottom, left, right, from macroblock rows of rows lines
// in the plane. An edge on the border of the picture has a step and a
// relative step of 0, as the reference initialises the steps of all four
// edges with 0.
func (e *engine) edges(p int, q int, r int, rows int) (edges [4]edge) {
	i := r*e.width + q
	if r > 0 {
		edges[0] = e.horizontal[p][i].step(1)
	}
	if r+1 < e.height {
		edges[1] = e.horizontal[p][i+e.width].step(1)
	}
	if q > 0 {
		edges[2] = e.vertical[p][i].step(rows)
	}
	if q+1 < e.width {
		edges[3] = e.vertical[p][i+1].step(rows)
	}
	return
}

// mergeHistograms adds up the histograms of the bands into those of band
// 0 and completes or caches the histograms of the anchors, once the sums
// are done.
func (e *engine) mergeHistograms() {
	hist := &e.histograms[0]
	for b := 1; b < e.bands; b++ {
		for k := range hist {
			for v := range hist[k] {
				hist[k][v] += e.histograms[b][k][v]
			}
		}
	}
	e.cacheHistograms(hist)
}

// valueRow computes the features of the macroblocks of row r from the
// sums, writes them to the output and sums c_dA1 and aa over the row.
func (e *engine) valueRow(r int) {
	lines, chromaLines := e.cur.Height, e.cur.Height/2
	rows, chromaRows := min(16, lines-16*r), min(8, chromaLines-8*r)
	var sum [2]float64
	for q := range e.width {
		i := r*e.width + q
		v := e.values(&e.sums[i], &e.anchors[i], q, r, rows, chromaRows)
		sum[0] += float64(v[ChannelDiffA1])
		sum[1] += float64(v[ChannelAnchors])
		for c, value := range v {
			e.x[c*e.n+i] = e.output(value, Transformed[c])
		}
	}
	e.rowSums[r] = sum
}

// finish computes the scalars and writes them to s, once the values are
// done.
func (e *engine) finish(s []float32) {
	if e.needAnchors && e.a1.ID != 0 && e.a2.ID != 0 {
		e.anchorKey = [2]uint64{e.a1.ID, e.a2.ID}
	}
	var sumA1, sumAA float64
	for _, sum := range e.rowSums[:e.height] {
		sumA1 += sum[0]
		sumAA += sum[1]
	}
	hist := &e.histograms[0]
	n := float64(e.n)
	samples := float64(e.cur.Width * e.cur.Height)
	g := [Scalars]float32{
		float32(sumA1 / n),
		float32(sumAA / n),
		distance(&hist[0], &hist[1], samples),
		distance(&hist[1], &hist[2], samples),
	}
	for k, value := range g {
		s[k] = e.output(value, true)
	}
}

// values returns the raw channels of macroblock (q, r) from its sums and
// counts.
func (e *engine) values(sm *sums, an *anchorSums, q int, r int, rows int, chromaRows int) (v [Channels]float32) {
	count, chromaCount := 16*rows, 8*chromaRows
	gxCount := 16 * rows
	if q+1 == e.width {
		// The last column has no right neighbour.
		gxCount = 15 * rows
	}
	lines := e.cur.Height
	gyCount := 16 * max(min(16, lines-2-16*r), 0)
	inCount := 16 * max(min(16, lines-1-16*r), 0)
	luma := e.edges(0, q, r, rows)
	u, cv := e.edges(1, q, r, chromaRows), e.edges(2, q, r, chromaRows)
	var steps, chroma [4]float32
	var rel float32
	for k := range luma {
		steps[k] = luma[k].step
		chroma[k] = (u[k].step + cv[k].step) / 2
		rel = max(rel, luma[k].rel)
	}
	step := max(steps[0], steps[1], steps[2], steps[3])
	chromaStep := max(chroma[0], chroma[1], chroma[2], chroma[3])
	m1 := mean(sm.y, count)
	variance := mean(sm.y2, count) - float32(m1*m1)
	gy := mean(sm.gy, gyCount)
	in := mean(sm.in, inCount)
	v = [Channels]float32{
		ChannelStep:          step,
		ChannelStepRel:       rel,
		ChannelStepChroma:    chromaStep,
		ChannelLogVar:        float32(math.Log1p(float64(max(variance, 0)))),
		ChannelGradX:         mean(sm.gx, gxCount),
		ChannelGradY:         gy,
		ChannelDiffA1:        mean(sm.d1, count),
		ChannelDiffA2:        mean(sm.d2, count),
		ChannelDiffA1Chroma:  float32(0.5) * (mean(sm.u1, chromaCount) + mean(sm.v1, chromaCount)),
		ChannelAnchors:       mean(an.y, count),
		ChannelAnchorsChroma: float32(0.5) * (mean(an.u, chromaCount) + mean(an.v, chromaCount)),
		ChannelComb:          in - gy,
		ChannelCombRel:       in / (gy + 2),
	}
	return
}

// output returns a value as Compute writes it: transformed with the signed
// log1p if transform is true, and rounded to half precision, unless the
// engine is raw.
func (e *engine) output(v float32, transform bool) (out float32) {
	out = v
	if e.raw {
		return
	}
	if transform {
		out = float32(math.Copysign(math.Log1p(math.Abs(float64(v))), float64(v)))
	}
	out = f16.Round(out)
	return
}

// cacheHistograms completes the histograms of A1 and A2 in hist from the
// cache, or stores those computed by the call in it.
func (e *engine) cacheHistograms(hist *[3]histogram) {
	frames := [2]*Frame{e.a1, e.a2}
	for k, f := range frames {
		if !e.need[k] {
			hist[1+k] = e.cache[e.lookup(f.ID)].h
		}
	}
	for k, f := range frames {
		if !e.need[k] || f.ID == 0 || e.lookup(f.ID) >= 0 {
			continue
		}
		// Replace an entry that belongs to neither anchor.
		slot := 0
		if other := frames[1-k].ID; other != 0 && e.cache[0].id == other {
			slot = 1
		}
		e.cache[slot] = cachedHistogram{id: f.ID, h: hist[1+k]}
	}
}

// distance returns the L1 distance between two histograms of the given
// number of samples, each divided by it.
func distance(a *histogram, b *histogram, samples float64) (d float32) {
	sum := 0.0
	for v := range a {
		sum += math.Abs(float64(a[v])/samples - float64(b[v])/samples)
	}
	d = float32(sum)
	return
}
