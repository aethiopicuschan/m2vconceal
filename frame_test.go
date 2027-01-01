package m2vconceal_test

import (
	"bytes"
	"errors"
	"math/rand/v2"
	"os"
	"strconv"
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/aethiopicuschan/m2vconceal"
	"github.com/aethiopicuschan/m2vconceal/internal/f16"
	"github.com/aethiopicuschan/m2vconceal/internal/feature"
	"github.com/aethiopicuschan/m2vconceal/internal/inspect"
	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
)

// decoded returns a synthetic decoded frame of width by height samples:
// a gradient that depends on seed with noise on top. Each row of a plane is
// followed by pad bytes of 0xEE.
func decoded(width int, height int, seed uint64, pad int) (f *m2vconceal.Frame) {
	rng := rand.New(rand.NewPCG(seed, 0x6672616d65))
	plane := func(w int, h int, stride int) (b []byte) {
		b = bytes.Repeat([]byte{0xEE}, stride*h)
		for y := range h {
			for x := range w {
				b[y*stride+x] = byte(x*3 + y*int(seed%5+1) + int(seed)*29 + rng.IntN(32))
			}
		}
		return
	}
	f = &m2vconceal.Frame{Width: width, Height: height, YStride: width + pad, CStride: width/2 + pad}
	f.Y = plane(width, height, f.YStride)
	f.Cb = plane(width/2, height/2, f.CStride)
	f.Cr = plane(width/2, height/2, f.CStride)
	return
}

// fits returns a decoded frame of a picture of width by height macroblocks
// with all lines visible.
func fits(width int, height int, seed uint64) (f *m2vconceal.Frame) {
	f = decoded(16*width, 16*height, seed, 0)
	return
}

// fstep is a call of the test sequences with frames.
type fstep struct {
	// shot is the picture to estimate, with frame, its decoded frame (nil
	// for none); plain passes it to Estimate instead of EstimateFrame.
	shot  shot
	frame *m2vconceal.Frame
	plain bool
	// skip passes a picture of the frame skipFrame to SkipFrame with
	// anchor and frame.
	skip      bool
	skipFrame int
	anchor    m2vconceal.Anchor
	// reset calls Reset.
	reset bool
	// model and displayed are what the result must tell.
	model     m2vconceal.Model
	displayed bool
}

// runFrames passes the steps to e and checks the index, the model and the
// threshold of each result, given the thresholds of models A and B, and
// that Visible is 0 outside Reach and in (0, 1) inside it.
func runFrames(t *testing.T, e *m2vconceal.Estimator, width int, height int, steps []fstep, thresholds [2]float32) {
	t.Helper()
	index := 0
	for i, s := range steps {
		switch {
		case s.reset:
			e.Reset()
			index = 0
			continue
		case s.skip:
			e.SkipFrame(base+int64(s.skipFrame)*period, base+int64(s.skipFrame-3)*period, s.anchor, s.frame)
			index++
			continue
		}
		var r m2vconceal.Result
		var err error
		if s.plain {
			r, err = e.Estimate(s.shot.picture(width, height))
		} else {
			r, err = e.EstimateFrame(s.shot.picture(width, height), s.frame)
		}
		require.NoError(t, err, "step %d", i)
		assert.Equal(t, index, r.Index, "index of step %d", i)
		index++
		assert.Equal(t, s.displayed, r.Displayed, "displayed of step %d", i)
		assert.Equal(t, s.model, r.Model, "model of step %d", i)
		assert.Equal(t, thresholds[s.model], r.Threshold, "threshold of step %d", i)
		for j, v := range r.Visible.Values {
			if r.Reach.Values[j] == 0 || !r.Displayed {
				assert.Zero(t, v, "visible outside reach, step %d, macroblock %d", i, j)
				continue
			}
			assert.Greater(t, v, float32(0), "step %d, macroblock %d", i, j)
			assert.Less(t, v, float32(1), "step %d, macroblock %d", i, j)
		}
	}
}

func TestEstimateFrame_Models(t *testing.T) {
	t.Parallel()

	const width, height = 5, 4
	lost := func(s shot, rows ...int) (out shot) {
		out = s
		out.lost = rows
		return
	}
	i0 := shot{t: m2vsyntax.PictureI, frame: 0, dts: -1, lost: []int{1}}
	p3 := shot{t: m2vsyntax.PictureP, frame: 3, dts: 0, lost: []int{2}}
	b1 := shot{t: m2vsyntax.PictureB, frame: 1, dts: -1, lost: []int{3}}
	b2 := shot{t: m2vsyntax.PictureB, frame: 2, dts: -1}
	p6 := shot{t: m2vsyntax.PictureP, frame: 6, dts: 3, lost: []int{0}}
	b4 := shot{t: m2vsyntax.PictureB, frame: 4, dts: -1}
	p9 := shot{t: m2vsyntax.PictureP, frame: 9, dts: 6, lost: []int{3}}
	p12 := shot{t: m2vsyntax.PictureP, frame: 12, dts: 9, lost: []int{1}}
	f := func(seed uint64) (fr *m2vconceal.Frame) {
		fr = fits(width, height, seed)
		return
	}
	short := decoded(16*width, 16*height-8, 7, 0)
	tooShort := decoded(16*width, 16*height-16, 7, 0)
	wide := decoded(16*width+16, 16*height, 7, 0)
	odd := decoded(16*width, 16*height-1, 7, 0)
	truncated := f(7)
	truncated.Cr = truncated.Cr[:len(truncated.Cr)-1]
	huge := f(7)
	huge.YStride = 1 << 62
	const a, b = m2vconceal.ModelA, m2vconceal.ModelB
	testcases := []struct {
		name string
		// withoutB uses an Estimator without model B.
		withoutB bool
		steps    []fstep
	}{
		{
			name: "model B runs once both reference pictures have frames",
			steps: []fstep{
				{shot: i0, frame: f(1), model: a, displayed: true},
				{shot: p3, frame: f(2), model: a, displayed: true},
				{shot: b1, frame: f(3), model: b, displayed: true},
				{shot: b2, frame: f(4), model: b, displayed: true},
				{shot: p6, frame: f(5), model: b, displayed: true},
				{shot: b4, frame: f(6), model: b, displayed: true},
			},
		},
		{
			name:     "without model B every result is model A",
			withoutB: true,
			steps: []fstep{
				{shot: i0, frame: f(1), model: a, displayed: true},
				{shot: p3, frame: f(2), model: a, displayed: true},
				{shot: b1, frame: f(3), model: a, displayed: true},
				{shot: p6, frame: f(5), model: a, displayed: true},
				{skip: true, skipFrame: 9, anchor: m2vconceal.AnchorYes, frame: f(6)},
				{shot: b4, frame: f(6), model: a, displayed: true},
			},
		},
		{
			name: "a picture without a frame is model A",
			steps: []fstep{
				{shot: i0, frame: f(1), model: a, displayed: true},
				{shot: p3, frame: f(2), model: a, displayed: true},
				{shot: b1, model: a, displayed: true},
				{shot: b2, frame: f(4), model: b, displayed: true},
			},
		},
		{
			name: "frame of 8 lines fewer than the rows is used",
			steps: []fstep{
				{shot: i0, frame: short, model: a, displayed: true},
				{shot: p3, frame: short, model: a, displayed: true},
				{shot: b1, frame: short, model: b, displayed: true},
				{shot: b2, frame: f(4), model: a, displayed: true},
			},
		},
		{
			name: "frames that do not fit are missing",
			steps: []fstep{
				{shot: i0, frame: f(1), model: a, displayed: true},
				{shot: p3, frame: wide, model: a, displayed: true},
				{shot: b1, frame: f(3), model: a, displayed: true},
				{shot: p6, frame: tooShort, model: a, displayed: true},
				{shot: p9, frame: odd, model: a, displayed: true},
				{shot: p12, frame: truncated, model: a, displayed: true},
				{shot: shot{t: m2vsyntax.PictureP, frame: 15, dts: 12}, frame: f(8), model: a, displayed: true},
				{shot: shot{t: m2vsyntax.PictureP, frame: 18, dts: 15}, frame: f(9), model: a, displayed: true},
				{shot: shot{t: m2vsyntax.PictureB, frame: 16, dts: -1, lost: []int{2}}, frame: f(10), model: b, displayed: true},
			},
		},
		{
			name: "frames whose strides overflow are missing",
			steps: []fstep{
				{shot: i0, frame: f(1), model: a, displayed: true},
				{shot: p3, frame: huge, model: a, displayed: true},
				{shot: b1, frame: f(3), model: a, displayed: true},
				{skip: true, skipFrame: 6, anchor: m2vconceal.AnchorYes, frame: huge},
				{shot: b4, frame: f(6), model: a, displayed: true},
			},
		},
		{
			name: "a reference picture passed to Estimate has no frame",
			steps: []fstep{
				{shot: i0, frame: f(1), model: a, displayed: true},
				{shot: p3, frame: f(2), plain: true, model: a, displayed: true},
				{shot: b1, frame: f(3), model: a, displayed: true},
				{shot: p6, frame: f(5), model: a, displayed: true},
				{shot: b4, frame: f(6), model: a, displayed: true},
				{shot: p9, frame: f(7), model: a, displayed: true},
				{shot: p12, frame: f(8), model: b, displayed: true},
			},
		},
		{
			name: "leading B picture is not displayed",
			steps: []fstep{
				{shot: b1, frame: f(3), model: a},
				{shot: i0, frame: f(1), model: a, displayed: true},
			},
		},
		{
			name: "picture without intact slices is not displayed and keeps no frame",
			steps: []fstep{
				{shot: i0, frame: f(1), model: a, displayed: true},
				{shot: p3, frame: f(2), model: a, displayed: true},
				{shot: lost(p6, 0, 1, 2, 3), frame: f(5), model: a},
				{shot: p9, frame: f(7), model: b, displayed: true},
			},
		},
		{
			name: "undamaged picture names model B",
			steps: []fstep{
				{shot: lost(i0), frame: f(1), model: a, displayed: true},
				{shot: lost(p3), frame: f(2), model: a, displayed: true},
				{shot: b2, frame: f(4), model: b, displayed: true},
			},
		},
		{
			name: "SkipFrame gives a skipped reference picture its frame",
			steps: []fstep{
				{shot: i0, frame: f(1), model: a, displayed: true},
				{skip: true, skipFrame: 3, anchor: m2vconceal.AnchorYes, frame: f(2)},
				{shot: b1, frame: f(3), model: b, displayed: true},
				{shot: b2, model: a, displayed: true},
			},
		},
		{
			name: "SkipFrame of a picture of unknown type takes it as a reference picture",
			steps: []fstep{
				{shot: i0, frame: f(1), model: a, displayed: true},
				{skip: true, skipFrame: 3, anchor: m2vconceal.AnchorUnknown, frame: f(2)},
				{shot: b1, frame: f(3), model: b, displayed: true},
			},
		},
		{
			name: "SkipFrame without a frame",
			steps: []fstep{
				{shot: i0, frame: f(1), model: a, displayed: true},
				{shot: p3, frame: f(2), model: a, displayed: true},
				{skip: true, skipFrame: 6, anchor: m2vconceal.AnchorYes},
				{shot: b4, frame: f(6), model: a, displayed: true},
			},
		},
		{
			name: "SkipFrame of a B picture keeps the reference pictures",
			steps: []fstep{
				{shot: i0, frame: f(1), model: a, displayed: true},
				{shot: p3, frame: f(2), model: a, displayed: true},
				{skip: true, skipFrame: 1, anchor: m2vconceal.AnchorNo, frame: f(3)},
				{shot: b2, frame: f(4), model: b, displayed: true},
			},
		},
		{
			name: "SkipFrame of a frame that does not fit",
			steps: []fstep{
				{shot: i0, frame: f(1), model: a, displayed: true},
				{skip: true, skipFrame: 3, anchor: m2vconceal.AnchorYes, frame: wide},
				{shot: b1, frame: f(3), model: a, displayed: true},
			},
		},
		{
			name: "Reset forgets the frames",
			steps: []fstep{
				{shot: i0, frame: f(1), model: a, displayed: true},
				{shot: p3, frame: f(2), model: a, displayed: true},
				{reset: true},
				{shot: p6, frame: f(5), model: a, displayed: true},
				{shot: b4, frame: f(6), model: a, displayed: true},
				{shot: p9, frame: f(7), model: a, displayed: true},
				{shot: p12, frame: f(8), model: b, displayed: true},
			},
		},
	}
	for _, tc := range testcases {
		for _, m := range []model{plainB, recurrentB} {
			t.Run(tc.name+"/"+strconv.Itoa(m.channels), func(t *testing.T) {
				t.Parallel()

				e := plain.estimatorB(m)
				if tc.withoutB {
					e = plain.estimator()
				}
				runFrames(t, e, width, height, tc.steps, [2]float32{float32(plain.threshold), float32(m.threshold)})
			})
		}
	}
}

// frameSequence returns a sequence I P B B P B P of width by height
// macroblocks with lost rows and vectors, and a frame for each picture.
func frameSequence(width int, height int) (shots []shot, frames []*m2vconceal.Frame) {
	shots = append(sequence(width, height), shot{t: m2vsyntax.PictureP, frame: 9, dts: 6, lost: []int{1}})
	for i := range shots {
		frames = append(frames, fits(width, height, uint64(i+1)))
	}
	return
}

// estimateFrames estimates the pictures with their frames and returns the
// results.
func estimateFrames(e *m2vconceal.Estimator, width int, height int, shots []shot, frames []*m2vconceal.Frame) (results []m2vconceal.Result, err error) {
	for i, s := range shots {
		var r m2vconceal.Result
		if r, err = e.EstimateFrame(s.picture(width, height), frames[i]); err != nil {
			return
		}
		results = append(results, r)
	}
	return
}

func TestEstimateFrame_FallbackIsModelA(t *testing.T) {
	t.Parallel()

	const width, height = 9, 6
	shots, frames := frameSequence(width, height)
	want, err := estimateAll(plain.estimator(), width, height, shots)
	require.NoError(t, err)
	got, err := estimateFrames(plain.estimatorB(plainB), width, height, shots, frames)
	require.NoError(t, err)
	models := 0
	for i := range want {
		if got[i].Model == m2vconceal.ModelB {
			models++
			assert.NotEqual(t, want[i].Visible, got[i].Visible, "picture %d", i)
			want[i].Visible, want[i].Model, want[i].Threshold = got[i].Visible, got[i].Model, got[i].Threshold
		}
		assert.Equal(t, want[i], got[i], "picture %d", i)
	}
	assert.Equal(t, 5, models)
	// Without model B, the frames change nothing.
	got, err = estimateFrames(plain.estimator(), width, height, shots, frames)
	require.NoError(t, err)
	want, err = estimateAll(plain.estimator(), width, height, shots)
	require.NoError(t, err)
	assert.Equal(t, want, got)
}

func TestEstimateFrame_Input(t *testing.T) {
	t.Parallel()

	const width, height = 7, 5
	n := width * height
	shots, frames := frameSequence(width, height)
	type capture struct {
		modelB bool
		x, s   []float32
	}
	record := func(e *m2vconceal.Estimator) (inputs *[]capture) {
		inputs = &[]capture{}
		inspect.Attach(e, func(in *inspect.Input) {
			*inputs = append(*inputs, capture{modelB: in.ModelB, x: append([]float32(nil), in.X...), s: append([]float32(nil), in.S...)})
		})
		return
	}
	e := recurrent.estimatorB(recurrentB)
	got := record(e)
	results, err := estimateFrames(e, width, height, shots, frames)
	require.NoError(t, err)
	// Model A alone sees the same features of schema 1 as long as the
	// values it propagates are its own, up to the first reference picture
	// that model B estimates.
	a := recurrent.estimator()
	want := record(a)
	_, err = estimateAll(a, width, height, shots)
	require.NoError(t, err)
	require.Len(t, *got, len(shots))
	require.Len(t, *want, len(shots))
	layout := feature.LayoutB
	pixels := pixel.New(pixel.Options{})
	px, ps := make([]float32, pixel.Channels*n), make([]float32, pixel.Scalars)
	// The reference pictures in front of each picture: I0, P3 and P6 are at
	// 0, 1 and 4.
	anchors := [][2]int{{-1, -1}, {0, -1}, {1, 0}, {1, 0}, {1, 0}, {4, 1}, {4, 1}}
	propagated := false
	for i, in := range *got {
		r := results[i]
		assert.Equal(t, r.Model == m2vconceal.ModelB, in.modelB, "picture %d", i)
		w := (*want)[i]
		ct := shots[i].t
		anchor := ct == m2vsyntax.PictureP || ct == m2vsyntax.PictureI
		if !in.modelB {
			require.False(t, propagated)
			assert.Equal(t, w.x, in.x, "picture %d", i)
			assert.Equal(t, w.s, in.s, "picture %d", i)
			continue
		}
		require.Len(t, in.x, layout.Channels*n)
		require.Len(t, in.s, layout.Scalars)
		// The features of schema 1 but the propagated values do not depend
		// on the values.
		assert.Equal(t, w.x[:layout.BaseChannels*n], in.x[:layout.BaseChannels*n], "picture %d", i)
		assert.Equal(t, w.s[:layout.BaseScalars], in.s[:layout.BaseScalars], "picture %d", i)
		pf := func(k int) (p *pixel.Frame) {
			f := frames[k]
			p = &pixel.Frame{Width: f.Width, Height: f.Height, Y: f.Y, Cb: f.Cb, Cr: f.Cr, YStride: f.YStride, CStride: f.CStride}
			return
		}
		k := anchors[i]
		require.NoError(t, pixels.Compute(pf(i), pf(k[0]), pf(k[1]), width, height, px, ps))
		off := layout.PixelChannelOffset() * n
		assert.Equal(t, px, in.x[off:off+pixel.Channels*n], "picture %d", i)
		assert.Equal(t, ps, in.s[layout.PixelScalarOffset():layout.PixelScalarOffset()+pixel.Scalars], "picture %d", i)
		// The recurrent tail is that of schema 1, the same as for model A
		// alone until model B set the values of a reference picture.
		tail := in.x[(layout.Channels-1)*n:]
		if propagated {
			assert.NotEqual(t, w.x[feature.ChannelPropValue*n:], tail, "picture %d", i)
		} else {
			assert.Equal(t, w.x[feature.ChannelPropValue*n:], tail, "picture %d", i)
			assert.Equal(t, w.s[feature.Scalars-1], in.s[layout.Scalars-1], "picture %d", i)
		}
		propagated = propagated || anchor
	}
	assert.True(t, propagated)
}

func TestEstimateFrame_Recurrent(t *testing.T) {
	t.Parallel()

	const width, height = 5, 4
	n := width * height
	i0 := shot{t: m2vsyntax.PictureI, frame: 0, dts: -1, lost: []int{1}}
	p3 := shot{t: m2vsyntax.PictureP, frame: 3, dts: 0, lost: []int{2}}
	p6 := shot{t: m2vsyntax.PictureP, frame: 6, dts: 3, lost: []int{0}}
	p9 := shot{t: m2vsyntax.PictureP, frame: 9, dts: 6, lost: []int{3}}
	testcases := []struct {
		name string
		a, b model
		// frame9 gives the last picture a frame, so that model B runs.
		frame9 bool
		// channel is the channel of the propagated values in the input of
		// the last picture; -1 if the model that runs takes none.
		channel int
	}{
		{name: "model B propagates its own values", a: plain, b: recurrentB, frame9: true, channel: feature.LayoutB.Channels - 1},
		{name: "model A takes the values of model B", a: recurrent, b: plainB, channel: feature.ChannelPropValue},
		{name: "both recurrent", a: recurrent, b: recurrentB, frame9: true, channel: feature.LayoutB.Channels - 1},
		{name: "neither recurrent", a: plain, b: plainB, frame9: true, channel: -1},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			e := tc.a.estimatorB(tc.b)
			var last inspect.Input
			inspect.Attach(e, func(in *inspect.Input) {
				last = *in
				last.X = append([]float32(nil), in.X...)
			})
			for k, s := range []shot{i0, p3} {
				_, err := e.EstimateFrame(s.picture(width, height), fits(width, height, uint64(k+1)))
				require.NoError(t, err)
			}
			r6, err := e.EstimateFrame(p6.picture(width, height), fits(width, height, 3))
			require.NoError(t, err)
			require.Equal(t, m2vconceal.ModelB, r6.Model)
			var f9 *m2vconceal.Frame
			if tc.frame9 {
				f9 = fits(width, height, 4)
			}
			r9, err := e.EstimateFrame(p9.picture(width, height), f9)
			require.NoError(t, err)
			assert.Equal(t, tc.frame9, r9.Model == m2vconceal.ModelB)
			assert.Equal(t, tc.frame9, last.ModelB)
			if tc.channel < 0 {
				return
			}
			// P9 predicts with zero vectors from P6, so each macroblock in
			// reach carries the value of P6 at its position.
			prop := last.X[tc.channel*n : (tc.channel+1)*n]
			for i := range n {
				want := f16.Round(r6.Visible.Values[i])
				if r9.Reach.Values[i] == 0 {
					want = 0
				}
				assert.Equal(t, want, prop[i], "macroblock %d", i)
			}
		})
	}
}

func TestEstimateFrame_CopiesFrames(t *testing.T) {
	t.Parallel()

	const width, height = 9, 6
	shots, frames := frameSequence(width, height)
	want, err := estimateFrames(plain.estimatorB(recurrentB), width, height, shots, frames)
	require.NoError(t, err)
	// Frames with padded rows give the same results, and the Estimator
	// keeps none of them: each is overwritten after its call.
	e := plain.estimatorB(recurrentB)
	for i, s := range shots {
		f := frames[i]
		padded := decoded(f.Width, f.Height, uint64(i+1), 5)
		r, err := e.EstimateFrame(s.picture(width, height), padded)
		require.NoError(t, err)
		assert.Equal(t, want[i], r, "picture %d", i)
		for _, plane := range [][]byte{padded.Y, padded.Cb, padded.Cr} {
			clear(plane)
		}
	}
}

func TestEstimateFrame_Parallelism(t *testing.T) {
	t.Parallel()

	const width, height = 11, 14
	shots, frames := frameSequence(width, height)
	for _, m := range []model{plainB, recurrentB} {
		want, err := estimateFrames(recurrent.estimatorB(m), width, height, shots, frames)
		require.NoError(t, err)
		for _, n := range []int{2, 4, 200} {
			t.Run(strconv.Itoa(m.channels)+"/"+strconv.Itoa(n), func(t *testing.T) {
				t.Parallel()

				got, err := estimateFrames(recurrent.estimatorB(m, m2vconceal.WithParallelism(n)), width, height, shots, frames)
				require.NoError(t, err)
				assert.Equal(t, want, got)
			})
		}
	}
}

func TestEstimateFrame_Errors(t *testing.T) {
	t.Parallel()

	const width, height = 5, 4
	e := plain.estimatorB(plainB)
	i0 := shot{t: m2vsyntax.PictureI, frame: 0, dts: -1, lost: []int{1}}
	_, err := e.EstimateFrame(i0.picture(width, height), fits(width, height, 1))
	require.NoError(t, err)
	// An invalid or unsupported picture leaves the Estimator unchanged and
	// its frame is not kept.
	p3 := shot{t: m2vsyntax.PictureP, frame: 3, dts: 0, lost: []int{2}}
	bad := p3.picture(width, height)
	bad.TemporalReference = -1
	r, err := e.EstimateFrame(bad, fits(width, height, 2))
	assert.ErrorIs(t, err, m2vconceal.ErrInvalidPicture)
	assert.Equal(t, m2vconceal.Result{}, r)
	field := p3.picture(width, height)
	field.Syntax.Structure = m2vsyntax.TopField
	_, err = e.EstimateFrame(field, fits(width, height, 2))
	assert.ErrorIs(t, err, m2vconceal.ErrUnsupported)
	_, err = e.EstimateFrame(nil, fits(width, height, 2))
	assert.ErrorIs(t, err, m2vconceal.ErrInvalidPicture)
	r, err = e.EstimateFrame(shot{t: m2vsyntax.PictureB, frame: 1, dts: -1, lost: []int{0}}.picture(width, height), fits(width, height, 3))
	require.NoError(t, err)
	assert.Equal(t, 1, r.Index)
	// The B picture has only one reference picture with a frame.
	assert.Equal(t, m2vconceal.ModelA, r.Model)
}

func TestModel_String(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		model m2vconceal.Model
		want  string
	}{
		{model: m2vconceal.ModelA, want: "A"},
		{model: m2vconceal.ModelB, want: "B"},
		{model: 7, want: "Model(7)"},
	}
	for _, tc := range testcases {
		t.Run(tc.want, func(t *testing.T) {
			t.Parallel()

			assert.Equal(t, tc.want, tc.model.String())
		})
	}
}

// BenchmarkEstimateFrame measures EstimateFrame on damaged P pictures of
// 1440x1080 (90 by 68 macroblocks), each with its decoded frame, after an
// intact I and P picture with frames, with the random weights of
// testdata/nn/c24-90x68.m2vcnn for model A and testdata/nn/b24-9x7.m2vcnn
// for model B (C=24, six blocks, 35 channels, 21 scalars), on one goroutine
// and in four row bands. Every iteration is a further P picture, which
// model B estimates from the frames of the two P pictures before it: it
// computes the pixel features, the anchor features of a new pair of
// reference pictures included, runs the network and copies the frame, as
// for every P picture of a stream. It reports the time per picture and the
// projection for 81,000 pictures (45 minutes at 29.97 frames per second).
func BenchmarkEstimateFrame(b *testing.B) {
	const width, height = 90, 68
	weightsA, err := os.ReadFile("testdata/nn/c24-90x68.m2vcnn")
	if err != nil {
		b.Fatal(err)
	}
	weightsB, err := os.ReadFile("testdata/nn/b24-9x7.m2vcnn")
	if err != nil {
		b.Fatal(err)
	}
	moving := func(column int, row int) (m mb) {
		m = frame(mv(int16(column%9-4), int16(row%5-2)), nil)
		switch {
		case column%4 == 1 && column < width-1:
			m = skip
		case column%4 == 2:
			m = field(*mv(3, -1), 1, *mv(-2, 2), 0)
		case column%17 == 5:
			m = intra
		}
		return
	}
	i := shot{t: m2vsyntax.PictureI, frame: 0, dts: -1}.picture(width, height)
	p := shot{t: m2vsyntax.PictureP, frame: 3, dts: 0, lost: []int{20, 21, 22, 40, 41, 50}, mb: moving}.picture(width, height)
	p.PTS, p.DTS = -1, -1
	var frames [3]*m2vconceal.Frame
	for k := range frames {
		frames[k] = decoded(16*width, 16*height-8, uint64(k+1), 0)
	}
	for _, n := range []int{1, 4} {
		b.Run("parallelism="+strconv.Itoa(n), func(b *testing.B) {
			e, err := m2vconceal.New(m2vconceal.WithWeights(bytes.NewReader(weightsA)), m2vconceal.WithFrameWeights(bytes.NewReader(weightsB)), m2vconceal.WithParallelism(n))
			if err != nil {
				b.Fatal(err)
			}
			if _, err = e.EstimateFrame(i, frames[0]); err != nil {
				b.Fatal(err)
			}
			// The first P pictures size the buffers.
			for k := range 3 {
				if _, err = e.EstimateFrame(p, frames[k%3]); err != nil {
					b.Fatal(err)
				}
			}
			k := 0
			b.ReportAllocs()
			for b.Loop() {
				r, err := e.EstimateFrame(p, frames[k%3])
				if err != nil {
					b.Fatal(err)
				}
				if r.Model != m2vconceal.ModelB {
					b.Fatal(errors.New("model B did not run"))
				}
				k++
			}
			seconds := b.Elapsed().Seconds() / float64(b.N)
			b.ReportMetric(seconds*1e3, "ms/picture")
			b.ReportMetric(seconds*81000/60, "min/81k-pictures")
		})
	}
}

func TestEstimateFrame_QuietPath(t *testing.T) {
	t.Parallel()

	// Intact pictures in front of damage, so that the quiet path keeps the
	// frames of reference pictures that model B then needs.
	const width, height = 9, 6
	shots := []shot{
		{t: m2vsyntax.PictureI, frame: 0, dts: -1},
		{t: m2vsyntax.PictureP, frame: 3, dts: 0, mb: drift},
		{t: m2vsyntax.PictureB, frame: 1, dts: -1},
		{t: m2vsyntax.PictureB, frame: 2, dts: -1},
		{t: m2vsyntax.PictureP, frame: 6, dts: 3, lost: []int{1}, mb: drift},
		{t: m2vsyntax.PictureB, frame: 4, dts: -1},
		{t: m2vsyntax.PictureI, frame: 9, dts: 6},
		{t: m2vsyntax.PictureB, frame: 7, dts: -1, lost: []int{4}},
		{t: m2vsyntax.PictureP, frame: 12, dts: 9, mb: drift},
		{t: m2vsyntax.PictureB, frame: 10, dts: -1},
		{t: m2vsyntax.PictureP, frame: 15, dts: 12, lost: []int{0, 5}},
	}
	var frames []*m2vconceal.Frame
	for i := range shots {
		frames = append(frames, fits(width, height, uint64(i+1)))
	}
	for _, m := range []model{plainB, recurrentB} {
		t.Run(strconv.Itoa(m.channels), func(t *testing.T) {
			t.Parallel()

			thorough := recurrent.estimatorB(m)
			m2vconceal.SetThorough(thorough, true)
			want, err := estimateFrames(thorough, width, height, shots, frames)
			require.NoError(t, err)
			got, err := estimateFrames(recurrent.estimatorB(m), width, height, shots, frames)
			require.NoError(t, err)
			assert.Equal(t, want, got)
			ran := 0
			for _, r := range got {
				if r.Model == m2vconceal.ModelB && r.Visible.Values != nil {
					ran++
				}
			}
			assert.Positive(t, ran, "model B ran")
		})
	}
}
