package nn

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"
)

// Model runs the network of a Weights on macroblock grids of any size. It
// keeps its buffers between calls, so that Forward does not allocate once
// the grid stops growing. With more than one band it splits each grid into
// row bands and runs them on a pool of worker goroutines that lives as long
// as the Model; Close stops them early. A Model is not safe for concurrent
// use.
type Model struct {
	// engine holds the parameters, the buffers and the state of a call.
	engine *engine
	// pool runs the bands other than the first; nil with one band.
	pool *pool
	// cleanup stops the pool when the Model becomes unreachable.
	cleanup runtime.Cleanup
}

// engine is the part of a Model that the workers use. It never refers to
// the Model, so that an unreachable Model can stop its workers.
type engine struct {
	// cin, scalars and width are the hyperparameters Cin, S and C.
	cin, scalars, width int
	// dilations holds the dilation of each block.
	dilations []int
	// film1, film1Bias, film2 and film2Bias are the FiLM layers as in
	// Weights.
	film1, film1Bias, film2, film2Bias []float32
	// stemT is the stem weight transposed to [Cin,C]; stemBias its bias.
	stemT, stemBias []float32
	// depthwise and depthwiseBias hold the taps and biases of each block.
	depthwise, depthwiseBias [][]float32
	// pointwiseT holds the pointwise weight of each block transposed to
	// [C,C] with the input channel first; pointwiseBias its bias.
	pointwiseT, pointwiseBias [][]float32
	// headH and headR are the head weights of h and of the row means;
	// headBias is its bias.
	headH, headR []float32
	headBias     float32

	// hidden holds the hidden units of the FiLM network for a call, and film
	// its output: gamma in the first C values, beta in the others.
	hidden, film []float32
	// foldT and foldBias are the stem with FiLM folded in for a call.
	foldT, foldBias []float32
	// h holds the activations of two buffers that alternate between
	// blocks; u holds the depthwise output of a block. Each has room for
	// C planes of the largest grid seen.
	h [2][]float32
	u []float32
	// zero is a row of zeros as wide as the widest grid seen.
	zero []float32

	// height and gridWidth are the size of the grid of the current call,
	// and n = height*gridWidth.
	height, gridWidth, n int
	// bands is the number of bands of the current call.
	bands int
	// x, mask and out are the arguments of Forward.
	x    []float32
	mask []bool
	out  []float32
	// logits reports that out receives z instead of p.
	logits bool
}

// pool is a set of worker goroutines, one per band after the first.
type pool struct {
	// jobs sends a phase number to each worker.
	jobs []chan int
	// done receives one value per finished phase of a worker.
	done chan struct{}
	// once guards stopping the workers.
	once sync.Once
	// exited counts the workers that have not returned yet.
	exited sync.WaitGroup
}

// New returns a Model of w that splits each grid into up to bands row bands
// (at least 1) running in parallel. The Model shares the slices of w, which
// must not change afterwards.
func New(w *Weights, bands int) (m *Model) {
	h := &w.Header
	c := h.Width
	e := &engine{
		cin: h.Channels, scalars: h.Scalars, width: c,
		dilations: h.Dilations,
		film1:     w.FilmWeight1, film1Bias: w.FilmBias1,
		film2: w.FilmWeight2, film2Bias: w.FilmBias2,
		stemT: transpose(w.StemWeight, c, h.Channels), stemBias: w.StemBias,
		headH: w.HeadWeight[:c], headR: w.HeadWeight[c : 2*c], headBias: w.HeadBias[0],
		hidden: make([]float32, FilmHidden), film: make([]float32, 2*c),
		foldT: make([]float32, h.Channels*c), foldBias: make([]float32, c),
	}
	for _, b := range w.Blocks {
		e.depthwise = append(e.depthwise, b.DepthwiseWeight)
		e.depthwiseBias = append(e.depthwiseBias, b.DepthwiseBias)
		e.pointwiseT = append(e.pointwiseT, transpose(b.PointwiseWeight, c, c))
		e.pointwiseBias = append(e.pointwiseBias, b.PointwiseBias)
	}
	m = &Model{engine: e}
	if bands > 1 {
		p := &pool{done: make(chan struct{}, bands-1)}
		for band := 1; band < bands; band++ {
			jobs := make(chan int)
			p.jobs = append(p.jobs, jobs)
			p.exited.Go(func() {
				e.work(jobs, p.done, band)
			})
		}
		m.pool = p
		m.cleanup = runtime.AddCleanup(m, (*pool).stop, p)
	}
	return
}

// transpose returns the rows x cols matrix a transposed.
func transpose(a []float32, rows int, cols int) (t []float32) {
	t = make([]float32, rows*cols)
	for r := range rows {
		for c := range cols {
			t[c*rows+r] = a[r*cols+c]
		}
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

// work runs the phases sent on jobs for band until jobs is closed.
func (e *engine) work(jobs chan int, done chan struct{}, band int) {
	for phase := range jobs {
		e.phase(phase, band)
		done <- struct{}{}
	}
}

// Close stops the worker goroutines and waits until they have returned. The
// Model stays usable and runs on the calling goroutine only.
func (m *Model) Close() {
	if m.pool != nil {
		m.cleanup.Stop()
		m.pool.stop()
		m.pool.exited.Wait()
		m.pool = nil
	}
}

// Forward computes the output probabilities p of a grid of height x width
// macroblocks into out [H*W]. x holds the Cin input channels [Cin,H,W] and s
// the S scalars; out is 0 where mask (nil for none) is false.
func (m *Model) Forward(height int, width int, x []float32, s []float32, mask []bool, out []float32) (err error) {
	err = m.run(height, width, x, s, mask, out, false)
	return
}

// run computes p, or the logits z if logits is true.
func (m *Model) run(height int, width int, x []float32, s []float32, mask []bool, out []float32, logits bool) (err error) {
	e := m.engine
	if err = e.check(height, width, x, s, mask, out); err != nil {
		return
	}
	e.prepare(height, width, s)
	e.x, e.mask, e.out, e.logits = x, mask, out, logits
	bands := 1
	if m.pool != nil {
		bands = min(len(m.pool.jobs)+1, height)
	}
	e.bands = bands
	for phase := range len(e.dilations) + 1 {
		for band := 1; band < bands; band++ {
			m.pool.jobs[band-1] <- phase
		}
		e.phase(phase, 0)
		for range bands - 1 {
			<-m.pool.done
		}
	}
	e.x, e.mask, e.out = nil, nil, nil
	return
}

// check checks the sizes of the arguments of Forward.
func (e *engine) check(height int, width int, x []float32, s []float32, mask []bool, out []float32) (err error) {
	if height < 1 || width < 1 || height > math.MaxInt32/width/max(e.cin, e.width) {
		err = errors.Join(ErrInput, fmt.Errorf("grid of %dx%d macroblocks", width, height))
		return
	}
	n := height * width
	switch {
	case len(x) != e.cin*n:
		err = fmt.Errorf("%d input values, want %d", len(x), e.cin*n)
	case len(s) != e.scalars:
		err = fmt.Errorf("%d scalars, want %d", len(s), e.scalars)
	case mask != nil && len(mask) != n:
		err = fmt.Errorf("mask of %d values, want %d", len(mask), n)
	case len(out) != n:
		err = fmt.Errorf("output of %d values, want %d", len(out), n)
	}
	if err != nil {
		err = errors.Join(ErrInput, err)
	}
	return
}

// prepare sizes the buffers for a grid and runs the FiLM network on s,
// folding its result into the stem.
func (e *engine) prepare(height int, width int, s []float32) {
	e.height, e.gridWidth, e.n = height, width, height*width
	size := e.width * e.n
	if cap(e.u) < size {
		e.u = make([]float32, size)
		e.h[0] = make([]float32, size)
		e.h[1] = make([]float32, size)
	}
	e.u, e.h[0], e.h[1] = e.u[:size], e.h[0][:size], e.h[1][:size]
	if cap(e.zero) < width {
		e.zero = make([]float32, width)
	}
	e.zero = e.zero[:width]
	for k := range FilmHidden {
		a := e.film1Bias[k]
		row := e.film1[k*e.scalars : (k+1)*e.scalars]
		for i, v := range s {
			a += row[i] * v
		}
		e.hidden[k] = relu(a)
	}
	for o := range e.film {
		a := e.film2Bias[o]
		row := e.film2[o*FilmHidden : (o+1)*FilmHidden]
		for k, v := range e.hidden {
			a += row[k] * v
		}
		e.film[o] = a
	}
	c := e.width
	gamma, beta := e.film[:c], e.film[c:]
	for o := range c {
		scale := 1 + gamma[o]
		e.foldBias[o] = e.stemBias[o]*scale + beta[o]
		for i := range e.cin {
			e.foldT[i*c+o] = e.stemT[i*c+o] * scale
		}
	}
}

// rows returns the rows [y0, y1) of band.
func (e *engine) rows(band int) (y0 int, y1 int) {
	y0, y1 = band*e.height/e.bands, (band+1)*e.height/e.bands
	return
}

// phase runs a phase of the network on the rows of band. Phase 0 is the
// stem; phase k > 0 is block k-1, and the last phase also runs the head.
// Phases depend on the rows of other bands, so all bands finish a phase
// before the next begins.
func (e *engine) phase(phase int, band int) {
	y0, y1 := e.rows(band)
	n, w := e.n, e.gridWidth
	j0, j1 := y0*w, y1*w
	if phase == 0 {
		conv1x1(e.h[0], e.x, nil, e.foldT, e.foldBias, n, e.cin, e.width, j0, j1)
		return
	}
	k := phase - 1
	src, dst := e.h[k%2], e.h[(k+1)%2]
	d := e.dilations[k]
	taps, bias := e.depthwise[k], e.depthwiseBias[k]
	for c := range e.width {
		depthwise(e.u[c*n:c*n+n], src[c*n:c*n+n], taps[9*c:9*c+9], bias[c], e.zero, e.height, w, d, y0, y1)
	}
	conv1x1(dst, e.u, src, e.pointwiseT[k], e.pointwiseBias[k], n, e.width, e.width, j0, j1)
	if phase == len(e.dilations) {
		e.head(dst, y0, y1)
	}
}

// head computes the output of the rows [y0, y1) from the final activations
// h.
func (e *engine) head(h []float32, y0 int, y1 int) {
	n, w := e.n, e.gridWidth
	width := float32(w)
	for y := y0; y < y1; y++ {
		out := e.out[y*w : y*w+w]
		// The row means enter z as one term per row.
		t := e.headBias
		for c, r := range e.headR {
			row := h[c*n+y*w : c*n+y*w+w]
			var sum float32
			for _, v := range row {
				sum += v
			}
			t += r * (sum / width)
		}
		for x := range out {
			out[x] = t
		}
		for c, hw := range e.headH {
			row := h[c*n+y*w : c*n+y*w+w]
			for x, v := range row {
				out[x] += hw * v
			}
		}
		if e.logits {
			continue
		}
		for x, z := range out {
			if e.mask != nil && !e.mask[y*w+x] {
				out[x] = 0
				continue
			}
			out[x] = float32(1 / (1 + math.Exp(-float64(z))))
		}
	}
}
